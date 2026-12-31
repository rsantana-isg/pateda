"""PPO for the hybrid (categorical + Gaussian) action space of :mod:`pateda.rl.hybrid`.

One shared MLP trunk feeds nine categorical heads (model, bn_learner, K, mpc, sel_type,
sel_strength, weighting, elitism, restart) and a Gaussian head over the four continuous
parameters (state-dependent mean, state-independent log-std).  The joint log-probability is the
sum of the categorical log-probabilities (gated heads masked as in the factored agent) and of the
Gaussian log-probabilities of the *active* continuous dimensions (inactive dimensions do not
influence the generation, so they must not receive policy gradient).  The continuous sample is
stored un-clipped; the environment clips it to ``[-1, 1]``.
"""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

from pateda.rl.agent import RunningMeanStd
from pateda.rl.factored_agent import _force_default, _isin
from pateda.rl.hybrid import (BOLTZMANN_IDX, HYB_HEAD_SIZES, HYB_MODEL_GATES, HYB_SELTYPE_GATES,
                              H_MODEL, H_SELTYPE, H_WEIGHTING, MNFDA_IDX, N_CONT, N_DISCRETE)

N_FLAT = N_DISCRETE + N_CONT


def _apply_gates(logits, model_idx, seltype_idx):
    for h, allowed in HYB_MODEL_GATES:
        logits[h] = _force_default(logits[h], ~_isin(model_idx, allowed))
    for h, allowed in HYB_SELTYPE_GATES:
        logits[h] = _force_default(logits[h], ~_isin(seltype_idx, allowed))
    return logits


def _cont_mask(model_idx, weighting_idx):
    """(B, 4) float mask of the continuous dimensions that matter for the discrete choice."""
    B = model_idx.shape[0]
    m = torch.ones(B, N_CONT, device=model_idx.device)
    m[:, 2] = (weighting_idx == BOLTZMANN_IDX).float()
    m[:, 3] = (model_idx == MNFDA_IDX).float()
    return m


class HybridActorCritic(nn.Module):
    def __init__(self, obs_dim, hidden=(256, 256), init_log_std=-0.5):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(d, s) for s in HYB_HEAD_SIZES])
        self.mean = nn.Linear(d, N_CONT)
        self.log_std = nn.Parameter(torch.full((N_CONT,), float(init_log_std)))
        self.v = nn.Linear(d, 1)

    def forward(self, x):
        h = self.body(x)
        return [head(h) for head in self.heads], self.mean(h), self.v(h).squeeze(-1)


class HybridPPO:
    def __init__(self, env, hidden=(256, 256), lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=8,
                 minibatch=256, ent_coef=0.02, vf_coef=0.5, seed=0, device="cpu"):
        self.obs_dim = env.observation_space.shape[0]
        torch.manual_seed(seed)
        self.net = HybridActorCritic(self.obs_dim, hidden).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.mb, self.ent_coef, self.vf_coef = epochs, minibatch, ent_coef, vf_coef
        self.device = device
        self.rms = RunningMeanStd(self.obs_dim)
        self.hist = {"ep_ret": [], "ep_normbest": []}
        self.n_flat = N_FLAT

    # ---- policy evaluation --------------------------------------------------
    def _eval(self, obs_t, act_t):
        """(logp, entropy, value) of stored flat actions (discrete ints as floats + raw Gaussian)."""
        logits, mean, value = self.net(obs_t)
        d = act_t[:, :N_DISCRETE].long()
        u = act_t[:, N_DISCRETE:]
        logits = _apply_gates(logits, d[:, H_MODEL], d[:, H_SELTYPE])
        logp = torch.zeros(obs_t.shape[0], device=obs_t.device)
        ent = torch.zeros_like(logp)
        for i in range(N_DISCRETE):
            dist = torch.distributions.Categorical(logits=logits[i])
            logp = logp + dist.log_prob(d[:, i])
            ent = ent + dist.entropy()
        mask = _cont_mask(d[:, H_MODEL], d[:, H_WEIGHTING])
        g = torch.distributions.Normal(mean, self.net.log_std.exp().expand_as(mean))
        logp = logp + (g.log_prob(u) * mask).sum(-1)
        ent = ent + (g.entropy() * mask).sum(-1)
        return logp, ent, value

    def _pol_batch(self, obs_np, sample=True):
        o = torch.as_tensor(self.rms.norm(obs_np), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, mean, value = self.net(o)

            def pick(l):
                return (torch.distributions.Categorical(logits=l).sample()
                        if sample else l.argmax(-1))
            a_model, a_seltype = pick(logits[H_MODEL]), pick(logits[H_SELTYPE])
            logits = _apply_gates(logits, a_model, a_seltype)
            acts = []
            for i in range(N_DISCRETE):
                acts.append(a_model if i == H_MODEL else a_seltype if i == H_SELTYPE
                            else pick(logits[i]))
            d = torch.stack(acts, dim=1)
            std = self.net.log_std.exp().expand_as(mean)
            u = mean + std * torch.randn_like(mean) if sample else mean
            flat = torch.cat([d.float(), u], dim=1)
            logp, _, _ = self._eval(o, flat)
        return flat.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()

    # ---- collection / GAE / update (same scheme as the factored agent) -------
    def collect_vec(self, vec, n_iters):
        K = vec.k
        if not hasattr(self, "_vobs") or self._vobs is None:
            self._vobs, _ = vec.reset()
            self._vret = np.zeros(K)
        O = np.zeros((n_iters, K, self.obs_dim), np.float32)
        A = np.zeros((n_iters, K, N_FLAT), np.float32)
        LP = np.zeros((n_iters, K), np.float32)
        V = np.zeros((n_iters, K), np.float32)
        R = np.zeros((n_iters, K), np.float32)
        D = np.zeros((n_iters, K), bool)
        for t in range(n_iters):
            self.rms.update(self._vobs)
            a, lp, v = self._pol_batch(self._vobs, sample=True)
            nobs, rew, done, info = vec.step([a[j] for j in range(K)])
            O[t], A[t], LP[t], V[t], R[t], D[t] = self._vobs, a, lp, v, rew, done
            self._vret += rew
            for j in range(K):
                if done[j]:
                    self.hist["ep_ret"].append(float(self._vret[j]))
                    self.hist["ep_normbest"].append(info[j].get("norm_best", np.nan))
                    self._vret[j] = 0.0
            self._vobs = nobs
        _, _, last_v = self._pol_batch(self._vobs, sample=True)
        return O, A, LP, V, R, D, last_v

    def _gae(self, R, V, D, last_v):
        n, K = R.shape
        adv, gae = np.zeros_like(R), np.zeros(K)
        for t in reversed(range(n)):
            nextv = last_v if t == n - 1 else V[t + 1]
            nonterm = 1.0 - D[t].astype(float)
            gae = R[t] + self.gamma * nextv * nonterm - V[t] + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv, adv + V

    def update(self, batch):
        O, A, LP, V, R, D, last_v = batch
        adv, ret = self._gae(R, V, D, last_v)
        obs, act = O.reshape(-1, self.obs_dim), A.reshape(-1, N_FLAT)
        adv = adv.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        T = lambda x: torch.as_tensor(x, dtype=torch.float32, device=self.device)
        obs_t, act_t = T(self.rms.norm(obs)), T(act)
        lp_old, adv_t, ret_t = T(LP.reshape(-1)), T(adv), T(ret.reshape(-1))
        n = len(act)
        rng = getattr(self, "_np_rng", None)
        if rng is None:
            rng = self._np_rng = np.random.default_rng(0)
        for _ in range(self.epochs):
            perm = rng.permutation(n)
            for i in range(0, n, self.mb):
                idx = perm[i:i + self.mb]
                logp, ent, v = self._eval(obs_t[idx], act_t[idx])
                ratio = torch.exp(logp - lp_old[idx])
                a = adv_t[idx]
                loss = (-torch.min(ratio * a, torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a).mean()
                        + self.vf_coef * ((v - ret_t[idx]) ** 2).mean() - self.ent_coef * ent.mean())
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

    def train_vec(self, vec, total_steps, iters_per_batch=32, verbose=True):
        steps = 0
        while steps < total_steps:
            self.update(self.collect_vec(vec, iters_per_batch))
            steps += iters_per_batch * vec.k
            if verbose:
                k = min(40, len(self.hist["ep_ret"]))
                print(f"  steps={steps:6d}  ep_ret(last{k})="
                      f"{np.mean(self.hist['ep_ret'][-k:]) if k else float('nan'):.3f}  "
                      f"norm_best={np.nanmean(self.hist['ep_normbest'][-k:]) if k else float('nan'):.3f}",
                      flush=True)
        return self

    def policy(self, greedy=True):
        return HybridPolicy(self, greedy=greedy)

    def save(self, path):
        torch.save({"net": self.net.state_dict(),
                    "rms": (self.rms.mean, self.rms.var, self.rms.count)}, path)


class HybridPolicy:
    """``act(obs) -> flat action [9 discrete, 4 continuous]`` (the policy protocol of ``pateda.rl``)."""

    def __init__(self, ppo, greedy=True):
        self.ppo, self.greedy = ppo, greedy

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        a, _, _ = self.ppo._pol_batch(np.asarray(obs)[None, :], sample=not self.greedy)
        return a[0]

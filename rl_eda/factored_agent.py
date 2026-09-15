"""Phase 7 -- PPO for the factored (multi-head) action space (Reading A).

One shared MLP trunk feeds one categorical head per component
(model, mpc, weighting, replacement).  The joint policy factorises,
log pi(a|s) = sum_i log pi_i(a_i|s), so a single scalar advantage updates every
head independently (Reading A) while the shared trunk carries information about
good complete configurations.  The mpc head is autoregressively masked on the
sampled model (validity), the RL analogue of the pipeline grammar's typing.
Vectorised rollout collection (K CPUs) as in rl_eda.agent.
"""
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

from rl_eda.agent import RunningMeanStd
from rl_eda.factored import (HEAD_SIZES, MODEL_GATES, SELTYPE_GATES,
                             H_MODEL, H_SELTYPE)


def _isin(x, allowed):
    t = torch.tensor(sorted(allowed), device=x.device)
    return (x.unsqueeze(1) == t).any(1)


def _force_default(logit, inactive):
    """For rows where the head is inactive, force the choice to index 0."""
    if bool(inactive.any()):
        add = torch.zeros_like(logit)
        add[inactive, 1:] = -1e9
        return logit + add
    return logit


def _apply_gates(logits, model_idx, seltype_idx):
    """Mask gated heads: {bn_learner,K,mpc} on the model, sel_strength on sel_type."""
    for h, allowed in MODEL_GATES:
        logits[h] = _force_default(logits[h], ~_isin(model_idx, allowed))
    for h, allowed in SELTYPE_GATES:
        logits[h] = _force_default(logits[h], ~_isin(seltype_idx, allowed))
    return logits


class MultiHeadActorCritic(nn.Module):
    def __init__(self, obs_dim, head_sizes, hidden=(256, 256)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(d, s) for s in head_sizes])
        self.v = nn.Linear(d, 1)

    def forward(self, x):
        h = self.body(x)
        return [head(h) for head in self.heads], self.v(h).squeeze(-1)


def _mask_mpc(logits_mpc, model_idx):
    """Set the mpc=on logit to -inf for models that do not support MPC."""
    allowed = (model_idx.unsqueeze(1) == _MPC_IDX.to(model_idx.device)).any(1)
    add = torch.zeros_like(logits_mpc)
    add[:, 1] = torch.where(allowed, torch.zeros_like(allowed, dtype=logits_mpc.dtype),
                            torch.full_like(allowed, -1e9, dtype=logits_mpc.dtype))
    return logits_mpc + add


class FactoredPPO:
    def __init__(self, env, hidden=(256, 256), lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=8, minibatch=256, ent_coef=0.02, vf_coef=0.5,
                 seed=0, device="cpu"):
        self.obs_dim = env.observation_space.shape[0]
        self.head_sizes = list(HEAD_SIZES)
        self.n_heads = len(self.head_sizes)
        torch.manual_seed(seed)
        self.hidden = tuple(hidden)
        self.net = MultiHeadActorCritic(self.obs_dim, self.head_sizes, hidden).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.mb, self.ent_coef, self.vf_coef = epochs, minibatch, ent_coef, vf_coef
        self.device = device
        self.rms = RunningMeanStd(self.obs_dim)
        self.hist = {"ep_ret": [], "ep_normbest": []}

    # ---- policy evaluation with masking -----------------------------------
    def _eval(self, obs_t, act_t):
        """Evaluate given actions: (logp, entropy, value); gated heads masked on
        the taken model (act_t[:,H_MODEL]) and sel_type (act_t[:,H_SELTYPE])."""
        logits, value = self.net(obs_t)
        logits = _apply_gates(logits, act_t[:, H_MODEL], act_t[:, H_SELTYPE])
        B = obs_t.shape[0]
        logp = torch.zeros(B, device=obs_t.device)
        ent = torch.zeros(B, device=obs_t.device)
        for i in range(self.n_heads):
            dist = torch.distributions.Categorical(logits=logits[i])
            logp = logp + dist.log_prob(act_t[:, i])
            ent = ent + dist.entropy()
        return logp, ent, value

    def _pol_batch(self, obs_np, sample=True):
        o = torch.as_tensor(self.rms.norm(obs_np), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, value = self.net(o)

            def pick(l):
                return (torch.distributions.Categorical(logits=l).sample()
                        if sample else l.argmax(-1))
            # sample the two conditioning heads first, then mask the gated heads.
            a_model = pick(logits[H_MODEL])
            a_seltype = pick(logits[H_SELTYPE])
            logits = _apply_gates(logits, a_model, a_seltype)
            B = o.shape[0]
            acts, logp = [], torch.zeros(B, device=self.device)
            for i in range(self.n_heads):
                ai = a_model if i == H_MODEL else (a_seltype if i == H_SELTYPE else pick(logits[i]))
                logp = logp + torch.distributions.Categorical(logits=logits[i]).log_prob(ai)
                acts.append(ai)
            acts = torch.stack(acts, dim=1)
        return acts.cpu().numpy(), logp.cpu().numpy(), value.cpu().numpy()

    # ---- vectorised collection --------------------------------------------
    def collect_vec(self, vec, n_iters):
        K = vec.k
        if not hasattr(self, "_vobs") or self._vobs is None:
            self._vobs, _ = vec.reset()
            self._vret = np.zeros(K)
        O = np.zeros((n_iters, K, self.obs_dim), np.float32)
        A = np.zeros((n_iters, K, self.n_heads), np.int64)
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
        adv = np.zeros_like(R)
        gae = np.zeros(K)
        for t in reversed(range(n)):
            nextv = last_v if t == n - 1 else V[t + 1]
            nonterm = 1.0 - D[t].astype(float)
            delta = R[t] + self.gamma * nextv * nonterm - V[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv, adv + V

    def update(self, batch):
        O, A, LP, V, R, D, last_v = batch
        adv, ret = self._gae(R, V, D, last_v)
        obs = O.reshape(-1, self.obs_dim)
        act = A.reshape(-1, self.n_heads)
        logp_old = LP.reshape(-1)
        adv = adv.reshape(-1); ret = ret.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        obs_t = torch.as_tensor(self.rms.norm(obs), dtype=torch.float32, device=self.device)
        act_t = torch.as_tensor(act, dtype=torch.long, device=self.device)
        logp_old_t = torch.as_tensor(logp_old, dtype=torch.float32, device=self.device)
        adv_t = torch.as_tensor(adv, dtype=torch.float32, device=self.device)
        ret_t = torch.as_tensor(ret, dtype=torch.float32, device=self.device)
        n = len(act)
        for _ in range(self.epochs):
            perm = np.random.permutation(n)
            for i in range(0, n, self.mb):
                idx = perm[i:i + self.mb]
                logp, ent, v = self._eval(obs_t[idx], act_t[idx])
                ratio = torch.exp(logp - logp_old_t[idx])
                a = adv_t[idx]
                l1 = ratio * a
                l2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a
                loss = (-torch.min(l1, l2).mean()
                        + self.vf_coef * ((v - ret_t[idx]) ** 2).mean()
                        - self.ent_coef * ent.mean())
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

    def train_vec(self, vec, total_steps, iters_per_batch=32, verbose=True):
        steps, it = 0, 0
        while steps < total_steps:
            self.update(self.collect_vec(vec, iters_per_batch))
            steps += iters_per_batch * vec.k
            it += 1
            if verbose:
                k = min(40, len(self.hist["ep_ret"]))
                mret = np.mean(self.hist["ep_ret"][-k:]) if k else np.nan
                mnb = np.nanmean(self.hist["ep_normbest"][-k:]) if k else np.nan
                print(f"  steps={steps:6d}  ep_ret(last{k})={mret:.3f}  "
                      f"norm_best={mnb:.3f}", flush=True)
        return self

    def policy(self, greedy=True):
        return FactoredPolicy(self, greedy=greedy)

    def save(self, path):
        torch.save({"net": self.net.state_dict(),
                    "rms": (self.rms.mean, self.rms.var, self.rms.count)}, path)


class FactoredPolicy:
    def __init__(self, ppo, greedy=True):
        self.ppo, self.greedy = ppo, greedy

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        a, _, _ = self.ppo._pol_batch(np.asarray(obs)[None, :], sample=not self.greedy)
        return a[0]

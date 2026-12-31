"""PPO for the hybrid (categorical + Gaussian) action space of :mod:`pateda.rl.hybrid`.

One shared MLP trunk feeds nine categorical heads (model, bn_learner, K, mpc, sel_type,
sel_strength, weighting, elitism, restart) and a Gaussian head over the four continuous
parameters (state-dependent mean, state-independent log-std).  The joint log-probability is the
sum of the categorical log-probabilities (gated heads masked as in the factored agent) and of the
Gaussian log-probabilities of the *active* continuous dimensions (inactive dimensions do not
influence the generation, so they must not receive policy gradient).  The continuous sample is
stored un-clipped; the environment clips it to ``[-1, 1]``.
"""
from dataclasses import dataclass
from typing import Callable, FrozenSet, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)

from pateda.rl.agent import RunningMeanStd
from pateda.rl.factored_agent import _force_default, _isin
from pateda.rl.hybrid import (BOLTZMANN_IDX, HYB_HEAD_SIZES, HYB_MODEL_GATES, HYB_SELTYPE_GATES,
                              H_MODEL, H_SELTYPE, H_WEIGHTING, MNFDA_IDX, N_CONT, N_DISCRETE)

N_FLAT = N_DISCRETE + N_CONT


@dataclass
class HybridSpec:
    """Shape of a hybrid action space the PPO can learn: categorical head sizes, number of
    continuous parameters, the gates that disable a head depending on another head's value
    (``(target, controller, allowed controller values)``) and the mask of the continuous
    dimensions that matter for a discrete choice.  The default spec is the 9 + 4 space of
    :mod:`pateda.rl.hybrid`; :mod:`pateda.rl.hybrid_ops` defines the operator-coverage one."""
    head_sizes: Sequence[int]
    n_cont: int
    gates: Sequence[Tuple[int, int, FrozenSet[int]]]
    cont_mask: Callable          # (d: LongTensor (B, n_discrete)) -> FloatTensor (B, n_cont)

    @property
    def n_discrete(self) -> int:
        return len(self.head_sizes)

    @property
    def n_flat(self) -> int:
        return self.n_discrete + self.n_cont

    @property
    def controllers(self) -> List[int]:
        return sorted({c for _, c, _ in self.gates})


def _default_cont_mask(d):
    B = d.shape[0]
    m = torch.ones(B, N_CONT, device=d.device)
    m[:, 2] = (d[:, H_WEIGHTING] == BOLTZMANN_IDX).float()
    m[:, 3] = (d[:, H_MODEL] == MNFDA_IDX).float()
    return m


def _cont_mask(model_idx, weighting_idx):
    """(B, 4) float mask of the continuous dimensions that matter for the discrete choice
    (kept for callers that only have the model and weighting indices)."""
    B = model_idx.shape[0]
    m = torch.ones(B, N_CONT, device=model_idx.device)
    m[:, 2] = (weighting_idx == BOLTZMANN_IDX).float()
    m[:, 3] = (model_idx == MNFDA_IDX).float()
    return m


DEFAULT_SPEC = HybridSpec(
    head_sizes=list(HYB_HEAD_SIZES), n_cont=N_CONT,
    gates=[(h, H_MODEL, a) for h, a in HYB_MODEL_GATES]
    + [(h, H_SELTYPE, a) for h, a in HYB_SELTYPE_GATES],
    cont_mask=_default_cont_mask)


def _apply_gates(logits, d, spec=DEFAULT_SPEC):
    """Force the gated heads to their default where the controlling head disables them
    (``d`` needs valid values only in the controller columns)."""
    for target, ctrl, allowed in spec.gates:
        logits[target] = _force_default(logits[target], ~_isin(d[:, ctrl], allowed))
    return logits


class HybridActorCritic(nn.Module):
    def __init__(self, obs_dim, hidden=(256, 256), init_log_std=-0.5, spec=DEFAULT_SPEC):
        super().__init__()
        n_cont = spec.n_cont
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.body = nn.Sequential(*layers)
        self.heads = nn.ModuleList([nn.Linear(d, s) for s in spec.head_sizes])
        self.mean = nn.Linear(d, n_cont)
        self.log_std = nn.Parameter(torch.full((n_cont,), float(init_log_std)))
        self.v = nn.Linear(d, 1)

    def forward(self, x):
        h = self.body(x)
        return [head(h) for head in self.heads], self.mean(h), self.v(h).squeeze(-1)


class HybridPPO:
    def __init__(self, env, hidden=(256, 256), lr=3e-4, gamma=0.99, lam=0.95, clip=0.2, epochs=8,
                 minibatch=256, ent_coef=0.02, vf_coef=0.5, seed=0, device="cpu",
                 spec=DEFAULT_SPEC):
        self.spec = spec
        act_sp = getattr(env, "action_space", None)
        if hasattr(act_sp, "spaces") and "discrete" in act_sp.spaces and "continuous" in act_sp.spaces:
            env_disc = list(act_sp.spaces["discrete"].nvec)
            env_cont = int(act_sp.spaces["continuous"].shape[0])
            if env_disc != list(spec.head_sizes) or env_cont != int(spec.n_cont):
                raise ValueError(
                    f"env action space (discrete={env_disc}, cont={env_cont}) does not match "
                    f"HybridSpec (head_sizes={list(spec.head_sizes)}, n_cont={spec.n_cont})"
                )
        self.obs_dim = env.observation_space.shape[0]
        torch.manual_seed(seed)
        self.net = HybridActorCritic(self.obs_dim, hidden, spec=spec).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.mb, self.ent_coef, self.vf_coef = epochs, minibatch, ent_coef, vf_coef
        self.device = device
        self.rms = RunningMeanStd(self.obs_dim)
        self.hist = {"ep_ret": [], "ep_normbest": []}
        self.n_flat = spec.n_flat

    # ---- policy evaluation --------------------------------------------------
    def _eval(self, obs_t, act_t):
        """(logp, entropy, value) of stored flat actions (discrete ints as floats + raw Gaussian)."""
        logits, mean, value = self.net(obs_t)
        nd = self.spec.n_discrete
        d = act_t[:, :nd].long()
        u = act_t[:, nd:]
        logits = _apply_gates(logits, d, self.spec)
        logp = torch.zeros(obs_t.shape[0], device=obs_t.device)
        ent = torch.zeros_like(logp)
        for i in range(nd):
            dist = torch.distributions.Categorical(logits=logits[i])
            logp = logp + dist.log_prob(d[:, i])
            ent = ent + dist.entropy()
        mask = self.spec.cont_mask(d)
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
            nd = self.spec.n_discrete
            # Sample controllers in topological order so chained gates (A -> B -> C) work
            sampled: dict = {}
            d_cur = torch.zeros(o.shape[0], nd, dtype=torch.long, device=o.device)
            targets = {t for t, _, _ in self.spec.gates}
            remaining_ctrls = list(self.spec.controllers)
            cur_logits = list(logits)
            while remaining_ctrls:
                ready = [c for c in remaining_ctrls
                         if c not in targets or all(ctrl in sampled for t, ctrl, _ in self.spec.gates if t == c)]
                if not ready:
                    ready = list(remaining_ctrls)
                for c in ready:
                    sampled[c] = pick(cur_logits[c])
                    d_cur[:, c] = sampled[c]
                    remaining_ctrls.remove(c)
                for target, ctrl, allowed in self.spec.gates:
                    if ctrl in sampled and target not in sampled:
                        cur_logits[target] = _force_default(logits[target], ~_isin(d_cur[:, ctrl], allowed))
            acts = [sampled[i] if i in sampled else pick(cur_logits[i]) for i in range(nd)]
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
        A = np.zeros((n_iters, K, self.spec.n_flat), np.float32)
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
        obs, act = O.reshape(-1, self.obs_dim), A.reshape(-1, self.spec.n_flat)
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

    def load(self, path):
        """Restore the weights and the observation normaliser written by :meth:`save` (the
        PPO must have been built with the same observation size, hidden sizes and spec)."""
        ck = torch.load(path, map_location=self.device, weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.rms.mean, self.rms.var, self.rms.count = ck["rms"]
        return self


class HybridPolicy:
    """``act(obs) -> flat action [9 discrete, 4 continuous]`` (the policy protocol of ``pateda.rl``)."""

    def __init__(self, ppo, greedy=True):
        self.ppo, self.greedy = ppo, greedy

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        a, _, _ = self.ppo._pol_batch(np.asarray(obs)[None, :], sample=not self.greedy)
        return a[0]

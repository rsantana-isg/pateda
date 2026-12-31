"""Phase 5 -- a compact PPO agent (PyTorch) for the discrete EDAEnv.

Self-contained (torch only, already a project dependency); avoids adding
stable-baselines3 / a gymnasium-version conflict.  Discrete actions, an MLP
actor-critic, GAE(lambda), a clipped surrogate objective, running observation
normalisation.  Trains on one env (single fixed instance for the Phase-5 sanity,
or domain-randomised instances for Phase 6) and exposes a Policy adapter usable
by ``pateda.rl.baselines`` for evaluation and transfer tests.
"""
from typing import Callable
import numpy as np
import torch
import torch.nn as nn

torch.set_num_threads(1)   # avoid thread oversubscription with parallel envs/eval


class RunningMeanStd:
    def __init__(self, shape):
        self.mean = np.zeros(shape, np.float64)
        self.var = np.ones(shape, np.float64)
        self.count = 1e-4

    def update(self, x):
        x = np.asarray(x, np.float64)
        bmean, bvar, bn = x.mean(0), x.var(0), x.shape[0]
        delta = bmean - self.mean
        tot = self.count + bn
        self.mean += delta * bn / tot
        m_a = self.var * self.count
        m_b = bvar * bn
        self.var = (m_a + m_b + delta**2 * self.count * bn / tot) / tot
        self.count = tot

    def norm(self, x):
        return (np.asarray(x, np.float64) - self.mean) / np.sqrt(self.var + 1e-8)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, n_act, hidden=(64, 64)):
        super().__init__()
        layers, d = [], obs_dim
        for h in hidden:
            layers += [nn.Linear(d, h), nn.Tanh()]
            d = h
        self.body = nn.Sequential(*layers)
        self.pi = nn.Linear(d, n_act)
        self.v = nn.Linear(d, 1)

    def forward(self, x):
        h = self.body(x)
        return self.pi(h), self.v(h).squeeze(-1)


class PPO:
    def __init__(self, env, hidden=(64, 64), lr=3e-4, gamma=0.99, lam=0.95,
                 clip=0.2, epochs=8, minibatch=64, ent_coef=0.01, vf_coef=0.5,
                 seed=0, device="cpu"):
        self.env = env
        self.obs_dim = env.observation_space.shape[0]
        self.n_act = env.action_space.n
        torch.manual_seed(seed)
        self.hidden = tuple(hidden)
        self.net = ActorCritic(self.obs_dim, self.n_act, hidden).to(device)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.gamma, self.lam, self.clip = gamma, lam, clip
        self.epochs, self.mb, self.ent_coef, self.vf_coef = epochs, minibatch, ent_coef, vf_coef
        self.device = device
        self.rms = RunningMeanStd(self.obs_dim)
        self.hist = {"ep_ret": [], "ep_normbest": []}

    def _pol(self, obs_np, sample=True):
        o = torch.as_tensor(self.rms.norm(obs_np), dtype=torch.float32, device=self.device)
        logits, val = self.net(o.unsqueeze(0))
        dist = torch.distributions.Categorical(logits=logits)
        a = dist.sample() if sample else logits.argmax(-1)
        return int(a.item()), float(dist.log_prob(a).item()), float(val.item())

    def collect(self, n_steps):
        obs_b, act_b, logp_b, val_b, rew_b, done_b = [], [], [], [], [], []
        if not hasattr(self, "_obs") or self._obs is None:
            self._obs, self._info = self.env.reset()
            self._ep_ret = 0.0
        for _ in range(n_steps):
            self.rms.update(self._obs[None, :])
            a, logp, v = self._pol(self._obs, sample=True)
            nobs, r, done, trunc, info = self.env.step(a)
            obs_b.append(self._obs); act_b.append(a); logp_b.append(logp)
            val_b.append(v); rew_b.append(r); done_b.append(done)
            self._ep_ret += r
            self._obs = nobs
            if done:
                self.hist["ep_ret"].append(self._ep_ret)
                self.hist["ep_normbest"].append(info.get("norm_best", np.nan))
                self._ep_ret = 0.0
                self._obs, self._info = self.env.reset()
        _, _, last_v = self._pol(self._obs, sample=True)
        return (np.array(obs_b, np.float32), np.array(act_b), np.array(logp_b, np.float32),
                np.array(val_b, np.float32), np.array(rew_b, np.float32),
                np.array(done_b), last_v)

    def _gae(self, rew, val, done, last_v):
        adv = np.zeros_like(rew)
        gae = 0.0
        for t in reversed(range(len(rew))):
            nextv = last_v if t == len(rew) - 1 else val[t + 1]
            nonterm = 1.0 - float(done[t])
            delta = rew[t] + self.gamma * nextv * nonterm - val[t]
            gae = delta + self.gamma * self.lam * nonterm * gae
            adv[t] = gae
        return adv, adv + val

    def _optimize(self, obs, act, logp_old, adv, ret):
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
                logits, v = self.net(obs_t[idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act_t[idx])
                ratio = torch.exp(logp - logp_old_t[idx])
                a = adv_t[idx]
                l1 = ratio * a
                l2 = torch.clamp(ratio, 1 - self.clip, 1 + self.clip) * a
                pi_loss = -torch.min(l1, l2).mean()
                v_loss = ((v - ret_t[idx]) ** 2).mean()
                ent = dist.entropy().mean()
                loss = pi_loss + self.vf_coef * v_loss - self.ent_coef * ent
                self.opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), 0.5)
                self.opt.step()

    def update(self, batch):
        obs, act, logp_old, val, rew, done, last_v = batch
        adv, ret = self._gae(rew, val, done, last_v)
        self._optimize(obs, act, logp_old, adv, ret)

    # ------------------------------------------------------------ vectorised
    def _pol_batch(self, obs_np, sample=True):
        o = torch.as_tensor(self.rms.norm(obs_np), dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, val = self.net(o)
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample() if sample else logits.argmax(-1)
            lp = dist.log_prob(a)
        return a.cpu().numpy(), lp.cpu().numpy(), val.cpu().numpy()

    def collect_vec(self, vec, n_iters):
        K = vec.k
        if not hasattr(self, "_vobs") or self._vobs is None:
            self._vobs, _ = vec.reset()
            self._vret = np.zeros(K)
        O = np.zeros((n_iters, K, self.obs_dim), np.float32)
        A = np.zeros((n_iters, K), np.int64)
        LP = np.zeros((n_iters, K), np.float32)
        V = np.zeros((n_iters, K), np.float32)
        R = np.zeros((n_iters, K), np.float32)
        D = np.zeros((n_iters, K), bool)
        for t in range(n_iters):
            self.rms.update(self._vobs)
            a, lp, v = self._pol_batch(self._vobs, sample=True)
            nobs, rew, done, info = vec.step(a)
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

    def _gae_vec(self, R, V, D, last_v):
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

    def update_vec(self, batch):
        O, A, LP, V, R, D, last_v = batch
        adv, ret = self._gae_vec(R, V, D, last_v)
        self._optimize(O.reshape(-1, self.obs_dim), A.reshape(-1),
                       LP.reshape(-1), adv.reshape(-1), ret.reshape(-1))

    def train_vec(self, vec, total_steps, iters_per_batch=48, log_every=1,
                  verbose=True):
        steps, it = 0, 0
        while steps < total_steps:
            self.update_vec(self.collect_vec(vec, iters_per_batch))
            steps += iters_per_batch * vec.k
            it += 1
            if verbose and it % log_every == 0:
                k = min(40, len(self.hist["ep_ret"]))
                mret = np.mean(self.hist["ep_ret"][-k:]) if k else np.nan
                mnb = np.nanmean(self.hist["ep_normbest"][-k:]) if k else np.nan
                print(f"  steps={steps:6d}  ep_ret(last{k})={mret:.3f}  "
                      f"norm_best={mnb:.3f}", flush=True)
        return self

    def train(self, total_steps, rollout=1024, log_every=1, verbose=True):
        steps = 0
        it = 0
        while steps < total_steps:
            batch = self.collect(rollout)
            self.update(batch)
            steps += rollout
            it += 1
            if verbose and it % log_every == 0:
                k = min(20, len(self.hist["ep_ret"]))
                mret = np.mean(self.hist["ep_ret"][-k:]) if k else np.nan
                mnb = np.nanmean(self.hist["ep_normbest"][-k:]) if k else np.nan
                print(f"  steps={steps:6d}  ep_ret(last{k})={mret:.3f}  "
                      f"norm_best={mnb:.3f}", flush=True)
        return self

    def policy(self, greedy=True):
        return TorchPolicy(self, greedy=greedy)

    def save(self, path):
        torch.save({"net": self.net.state_dict(),
                    "rms": (self.rms.mean, self.rms.var, self.rms.count)}, path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ck["net"])
        self.rms.mean, self.rms.var, self.rms.count = ck["rms"]
        return self


class TorchPolicy:
    """Adapter so a trained PPO plugs into pateda.rl.baselines.rollout/evaluate."""
    def __init__(self, ppo: PPO, greedy=True):
        self.ppo = ppo
        self.greedy = greedy

    def reset(self):
        pass

    def act(self, obs, last_reward=None):
        a, _, _ = self.ppo._pol(obs, sample=not self.greedy)
        return a

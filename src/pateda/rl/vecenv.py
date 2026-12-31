"""Multiprocessing vectorised EDAEnv -- run K environments in K worker processes
so rollout collection (the training bottleneck: each step is a full EDA
generation) uses K CPUs.  The main process does the cheap batched policy forward
(torch) and only sends actions; the workers do the expensive pateda work.  Each
worker owns its own instance sampler (seeded distinctly) => domain randomisation
across workers.  Auto-resets on episode end.
"""
import multiprocessing as mp
import numpy as np

from pateda.rl.env import EDAEnv


def _worker(remote, env_kwargs, seed, env_cls=None):
    kw = dict(env_kwargs)
    kw["instance_seed"] = seed
    env = (env_cls or EDAEnv)(**kw)
    obs, info = env.reset()
    try:
        while True:
            cmd, data = remote.recv()
            if cmd == "step":
                obs, r, done, trunc, info = env.step(data)
                if done:
                    obs, _ = env.reset()          # auto-reset; done flag zeroes bootstrap
                remote.send((obs, r, done, info))
            elif cmd == "reset":
                obs, info = env.reset()
                remote.send((obs, info))
            elif cmd == "obs":
                remote.send(obs)
            elif cmd == "spaces":
                remote.send((env.observation_space, env.action_space))
            elif cmd == "close":
                remote.close()
                break
    except (EOFError, KeyboardInterrupt):
        pass


class VecEDAEnv:
    def __init__(self, k, env_kwargs, seed=0, start_method="fork", env_cls=None):
        self.k = int(k)
        ctx = mp.get_context(start_method)
        self.remotes, work = zip(*[ctx.Pipe() for _ in range(self.k)])
        self.procs = []
        for i, wr in enumerate(work):
            p = ctx.Process(target=_worker, args=(wr, env_kwargs, seed + 1 + i, env_cls),
                            daemon=True)
            p.start()
            self.procs.append(p)
        self.remotes[0].send(("spaces", None))
        self.observation_space, self.action_space = self.remotes[0].recv()

    def reset(self):
        for r in self.remotes:
            r.send(("reset", None))
        outs = [r.recv() for r in self.remotes]
        return np.array([o[0] for o in outs], dtype=np.float32), [o[1] for o in outs]

    def current_obs(self):
        for r in self.remotes:
            r.send(("obs", None))
        return np.array([r.recv() for r in self.remotes], dtype=np.float32)

    def step(self, actions):
        for r, a in zip(self.remotes, actions):
            r.send(("step", a))          # a may be an int (Discrete) or array (MultiDiscrete)
        outs = [r.recv() for r in self.remotes]
        obs = np.array([o[0] for o in outs], dtype=np.float32)
        rew = np.array([o[1] for o in outs], dtype=np.float32)
        done = np.array([o[2] for o in outs], dtype=bool)
        info = [o[3] for o in outs]
        return obs, rew, done, info

    def close(self):
        for r in self.remotes:
            try:
                r.send(("close", None))
            except Exception:
                pass
        for p in self.procs:
            p.join(timeout=1)
        for p in self.procs:            # force-terminate any that ignored "close"
            if p.is_alive():
                p.terminate()
        for p in self.procs:
            p.join(timeout=1)
            if p.is_alive():
                p.kill()

"""Preference-conditioned control: a quality-time trade-off front (change request R4).

The reward of :class:`~pateda.rl.env.EDAEnv` can charge wall-clock time (``time_coef`` = lambda,
cost per second).  A policy trained for one lambda gives one point of the quality-time trade-off;
:func:`with_preference` builds an env class whose observation carries lambda, so a *single*
policy is trained over a range of lambdas (lambda is redrawn at every reset, or fixed through
``reset(options={"lambda": value})``) and :func:`lambda_sweep` then traces the front by running
the conditioned policy at a grid of lambdas.  :func:`pareto_front` filters the points.
"""
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from gymnasium import spaces


_PREF_CLASSES: Dict[type, type] = {}


def _build_preference_subclass(env_cls):
    if env_cls in _PREF_CLASSES:
        return _PREF_CLASSES[env_cls]

    class PreferenceEnv(env_cls):
        def __init__(self, lam_max: float = 0.05, lam_fixed: Optional[float] = None, **kwargs):
            if float(lam_max) <= 0.0:
                raise ValueError(f"lam_max must be > 0, got {lam_max!r}")
            super().__init__(**kwargs)
            self.lam_max = float(lam_max)
            self.lam_fixed = lam_fixed
            self.lam = 0.0
            sp = self.observation_space
            self.observation_space = spaces.Box(low=-np.inf, high=np.inf, dtype=np.float32,
                                                shape=(sp.shape[0] + 1,))
            inst_seed = kwargs.get("instance_seed")
            self._lam_rng = np.random.default_rng((int(inst_seed) if inst_seed is not None else 0) + 7919)

        def _with_lam(self, obs):
            return np.concatenate([obs, [self.lam / self.lam_max]]).astype(np.float32)

        def reset(self, *, seed=None, options=None):
            if seed is not None:
                self._lam_rng = np.random.default_rng(seed + 7919)
            opt = dict(options or {})
            lam = opt.pop("lambda", None)
            self.lam = float(lam if lam is not None
                             else self.lam_fixed if self.lam_fixed is not None
                             else self._lam_rng.uniform(0.0, self.lam_max))
            self.time_coef = self.lam
            obs, info = super().reset(seed=seed, options=opt or None)
            info["lambda"] = self.lam
            return self._with_lam(obs), info

        def step(self, action):
            obs, r, done, trunc, info = super().step(action)
            info["lambda"] = self.lam
            return self._with_lam(obs), r, done, trunc, info

    PreferenceEnv.__name__ = f"Preference{env_cls.__name__}"
    PreferenceEnv.__qualname__ = PreferenceEnv.__name__
    _PREF_CLASSES[env_cls] = PreferenceEnv
    return PreferenceEnv


class _PreferenceEnvFactory:
    """Picklable callable constructor for a preference-conditioned subclass of ``env_cls``.

    Works across ``multiprocessing`` ``spawn``/``forkserver`` workers (such as ``VecEDAEnv``)
    because the factory itself is a top-level class carrying only ``env_cls``.
    """

    def __init__(self, env_cls):
        self.env_cls = env_cls
        self.__name__ = f"Preference{env_cls.__name__}"

    def __call__(self, lam_max: float = 0.05, lam_fixed: Optional[float] = None, **kwargs):
        return _build_preference_subclass(self.env_cls)(lam_max=lam_max, lam_fixed=lam_fixed, **kwargs)

    def __eq__(self, other):
        return isinstance(other, _PreferenceEnvFactory) and self.env_cls is other.env_cls

    def __hash__(self):
        return hash((_PreferenceEnvFactory, self.env_cls))


def with_preference(env_cls):
    """Constructor for a subclass of ``env_cls`` whose observation is ``[descriptors, lambda / lam_max]``.

    Extra constructor arguments: ``lam_max`` (upper end of the sampled range, seconds^-1) and
    ``lam_fixed`` (always use this lambda).  ``reset(options={"lambda": v})`` overrides both.
    """
    return _PreferenceEnvFactory(env_cls)


def run_episode(env, policy, seed: Optional[int] = None, options=None) -> Dict[str, float]:
    """One episode with ``policy.act(obs)``: final normalised best, total generation time,
    evaluations and the return."""
    obs, info = env.reset(seed=seed, options=options)
    if hasattr(policy, "reset"):
        policy.reset()
    ret, t, last = 0.0, 0.0, {}
    done, trunc = False, False
    while not (done or trunc):
        obs, r, done, trunc, last = env.step(policy.act(obs))
        ret += r
        t += float(last.get("gen_time", 0.0))
    return {"quality": float(last.get("norm_best", float("nan"))), "time": t,
            "evals": float(last.get("evals", 0)), "return": ret}


def lambda_sweep(env_factory: Callable[[], object], policy, lambdas: Sequence[float],
                 n_episodes: int = 5, seed: int = 0) -> List[Dict[str, float]]:
    """Run the preference-conditioned ``policy`` at every lambda of ``lambdas``.

    ``env_factory()`` returns an env built with :func:`with_preference`.  Every lambda uses the
    same ``n_episodes`` seeds (paired comparison).  Returns one dict per lambda with the mean
    ``quality`` (final normalised best), ``time`` (seconds of generation time) and ``evals``.
    """
    env = env_factory()
    rows = []
    for lam in lambdas:
        eps = [run_episode(env, policy, seed=seed + k, options={"lambda": float(lam)})
               for k in range(n_episodes)]
        rows.append({"lambda": float(lam),
                     **{k: float(np.nanmean([e[k] for e in eps])) for k in ("quality", "time", "evals")}})
    return rows


def pareto_front(points: Sequence[Dict[str, float]]) -> List[Dict[str, float]]:
    """Non-dominated points (maximise ``quality``, minimise ``time``), sorted by time."""
    pts = [p for p in points
           if np.isfinite(p.get("quality", float("nan"))) and np.isfinite(p.get("time", float("nan")))]
    front = [p for p in pts
             if not any(q is not p and q["quality"] >= p["quality"] and q["time"] <= p["time"]
                        and (q["quality"] > p["quality"] or q["time"] < p["time"]) for q in pts)]
    return sorted(front, key=lambda p: p["time"])

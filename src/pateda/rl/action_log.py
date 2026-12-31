"""Action logging and analysis of RL operator control (change request R5).

:class:`ActionLogEnv` wraps any env of :mod:`pateda.rl` and records, for every generation of
every run, the action, the operator indicators it implies (model, restart, MPC, guided hill
climbing, de-duplication, partial sampling, ...), the phase of the run, the problem family and
the progress; records can be streamed to a JSON-lines file.  :func:`action_frequencies` turns a
log into operator-usage frequencies by run phase and by function family, the table behind
statements such as "the policy restarts late and only on deceptive families".

The indicator vocabulary follows the hybrid spaces of :mod:`pateda.rl.hybrid` (9 + 4 heads) and
:mod:`pateda.rl.hybrid_ops` (12 + 6 heads); for any other action the raw action is logged.
"""
import json
from collections import defaultdict
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np


def describe_action(action) -> Dict[str, Any]:
    """Operator indicators of a hybrid action (flat vector or ``{"discrete","continuous"}``):
    ``{head name: value}`` with model / selection / weighting names spelled out and the boolean
    operator switches as 0 / 1.  Unknown shapes give ``{"raw": [...]}``."""
    from pateda.rl import factored as F
    from pateda.rl import hybrid as H
    from pateda.rl import hybrid_ops as O
    theta_vals = None
    if isinstance(action, dict):
        if "discrete" not in action:
            return {"raw": {k: np.asarray(v).ravel().tolist() for k, v in action.items()}}
        d = np.asarray(action["discrete"], dtype=int).ravel()
        if "theta" in action:
            theta_vals = [float(x) for x in np.asarray(action["theta"], dtype=float).ravel()]
    else:
        arr = np.asarray(action, dtype=float).ravel()
        if arr.size == H.N_DISCRETE + H.N_CONT:
            d = arr[:H.N_DISCRETE].astype(int)
        elif arr.size == O.N_DISC + O.N_CONT_OPS:
            d = arr[:O.N_DISC].astype(int)
        else:
            return {"raw": [float(x) for x in arr]}
    names = O.OPS_HEAD_NAMES if d.size == O.N_DISC else H.HYB_HEAD_NAMES if d.size == H.N_DISCRETE else None
    if names is None:
        out: Dict[str, Any] = {"raw": [int(x) for x in d]}
        if theta_vals is not None:
            out["theta"] = theta_vals
        return out
    try:
        base = H.sanitize_discrete(d[:H.N_DISCRETE])
        if d.size == O.N_DISC:
            for i in range(H.N_DISCRETE, O.N_DISC):
                if int(d[i]) not in (0, 1):
                    raise ValueError("ops head out of range")
            sanitized = base + [int(x) for x in d[H.N_DISCRETE:]]
        else:
            sanitized = base
    except ValueError:
        return {"raw": [int(x) for x in d]}
    out = dict(zip(names, sanitized))
    out["model"] = F.MODELS[sanitized[H.H_MODEL]]
    out["sel_type"] = F.SEL_TYPES[sanitized[H.H_SELTYPE]]
    out["weighting"] = F.WEIGHTING[sanitized[H.H_WEIGHTING]]
    out["restart"] = H.RESTART_MODES[sanitized[H.H_RESTART]]
    out["restart_on"] = int(sanitized[H.H_RESTART] > 0)
    return out


class ActionLogEnv:
    """Transparent wrapper recording every step.

    Parameters
    ----------
    env : an ``EDAEnv`` (or subclass).
    path : optional JSON-lines file; records are appended as they are produced.
    run_prefix : prefix of the run ids (``<prefix><episode number>``).
    family_fn : ``fid -> family name`` (default: the suite names for suite ids, else ``fid<k>``).
    """

    def __init__(self, env, path: Optional[str] = None, run_prefix: str = "run",
                 family_fn=None):
        self.env = env
        self.path = path
        self.run_prefix = run_prefix
        self.family_fn = family_fn
        self.records: List[Dict[str, Any]] = []
        self.episode = -1
        self._family = "?"
        self._dim = None
        self._step = 0

    def __getattr__(self, name):                     # observation_space, action_space, ...
        return getattr(self.env, name)

    def _family_name(self, fid) -> str:
        if self.family_fn is not None:
            return str(self.family_fn(fid))
        try:
            from pateda.rl.suite import SuiteProblemFactory, family_of
            if isinstance(getattr(self.env, "problem_factory", None), SuiteProblemFactory):
                return family_of(fid)
        except Exception:
            pass
        return f"fid{fid}"

    def reset(self, **kw):
        obs, info = self.env.reset(**kw)
        self.episode += 1
        self._step = 0
        self._family = self._family_name(info.get("fid"))
        self._dim = info.get("dim")
        return obs, info

    def step(self, action):
        prev_evals = float(getattr(self.env, "evals", 0))
        obs, reward, done, trunc, info = self.env.step(action)
        T = max(int(getattr(self.env, "budget", 1)), 1)
        phase = self._step / T
        eb = getattr(self.env, "eval_budget", None)
        if eb is not None and float(eb) > 0.0:
            phase = max(phase, prev_evals / float(eb))
        phase = float(min(max(phase, 0.0), 1.0))
        rec = {"run": f"{self.run_prefix}{self.episode}", "gen": self._step,
               "phase": phase, "family": self._family, "dim": self._dim,
               "action": describe_action(action), "reward": float(reward),
               "norm_best": info.get("norm_best"), "evals": info.get("evals"),
               "failed": bool(info.get("failed", False)), "done": bool(done)}
        self._step += 1
        self.records.append(rec)
        if self.path:
            with open(self.path, "a") as fh:
                fh.write(json.dumps(rec, default=lambda o: o.item() if hasattr(o, "item") else str(o))
                         + "\n")
        return obs, reward, done, trunc, info


def load_action_log(path: str) -> List[Dict[str, Any]]:
    """Read a JSON-lines action log."""
    with open(path) as fh:
        return [json.loads(line) for line in fh if line.strip()]


def action_frequencies(records: Iterable[Dict[str, Any]], indicator: str = "restart_on",
                       by: Sequence[str] = ("phase", "family"), n_phase: int = 3
                       ) -> Dict[Any, Dict[Any, float]]:
    """Frequency of each value of ``indicator`` (a key of the logged action description) within
    each group, groups being the cross product of ``by``: ``"phase"`` (``n_phase`` equal bins of
    the run, labelled ``0 .. n_phase-1``), ``"family"`` and/or ``"run"``.

    Returns ``{group key: {indicator value: share}}`` where the group key is a tuple in ``by``
    order (a scalar for a single grouping).  Failed generations are included (the policy chose
    them).  Frequencies of a group sum to 1.
    """
    counts: Dict[Any, Dict[Any, int]] = defaultdict(lambda: defaultdict(int))
    for r in records:
        a = r["action"]
        if indicator not in a:
            continue
        key = []
        for g in by:
            if g == "phase":
                key.append(min(int(r["phase"] * n_phase), n_phase - 1))
            else:
                key.append(r[g])
        key = key[0] if len(key) == 1 else tuple(key)
        counts[key][a[indicator]] += 1
    return {k: {v: c / sum(vs.values()) for v, c in sorted(vs.items(), key=lambda x: str(x[0]))}
            for k, vs in sorted(counts.items(), key=lambda x: str(x[0]))}


def operator_usage(records: Iterable[Dict[str, Any]], indicators: Sequence[str] = (
        "restart_on", "guided_hc", "dedupe", "partial", "mpc"), n_phase: int = 3
        ) -> List[Dict[str, Any]]:
    """Share of generations in which each 0/1 indicator is on, per (phase, family): one row per
    group with a column per indicator present in the log."""
    recs = list(records)
    rows = {}
    for r in recs:
        key = (min(int(r["phase"] * n_phase), n_phase - 1), r["family"])
        row = rows.setdefault(key, {"phase": key[0], "family": key[1], "n": 0,
                                    **{i: 0 for i in indicators}})
        row["n"] += 1
        for i in indicators:
            row[i] += int(bool(r["action"].get(i, 0)))
    out = []
    for key in sorted(rows, key=str):
        row = rows[key]
        out.append({**row, **{i: row[i] / row["n"] for i in indicators}})
    return out

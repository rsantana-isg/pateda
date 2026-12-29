"""
analyze_pbo_jts.py -- load the JTS experiments (E1a..E8) into one run-level table.

Reads every IOH folder of results/pbo_jts_all/ (tag_f<fid>_dim<n>_p<pop>_c<cap>_i<inst>_s<seed>),
parses the config tag, assigns each cell to the experiments of slurm/launch_pbo_jts_experiments.py
that requested it (a cell can belong to several), and writes

    <out>/all_runs.csv     one row per run (columns of ROADMAP_New_Algs.md 4.1 plus exps, fmax, success flags)
    <out>/trace_runs.csv   one row per run summarising jts_trace.json (generation of the best, MPC statistics)

fmax of (function, dimension) = maximum best_y over this table AND the older JT table
results/pbo_scaffold_cross_strategy/all_runs.csv (same IOH instance 1), so successes are comparable
across reports.  Analytic optima (OneMax, ...) are asserted where known.

Usage:  python3 scripts/analyze_pbo_jts.py [results_dir] [out_dir]
"""
from __future__ import annotations

import glob
import json
import os
import re
import sys
from multiprocessing import Pool

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
sys.path.insert(0, os.path.join(_ROOT, "slurm"))
from pateda.algorithms.jts import parse_tag  # noqa: E402

DEFAULT_IN = os.path.join(_ROOT, "results", "pbo_jts_all")
DEFAULT_OUT = os.path.join(_ROOT, "results", "pbo_jts_report")
LOCAL_AL = os.path.join(_ROOT, "results", "pbo_jts_local_align")   # supplementary local AL.0 runs (not cluster)
OLD_RUNS = os.path.join(_ROOT, "results", "pbo_scaffold_cross_strategy", "all_runs.csv")
DIR_RE = re.compile(r"^(?P<tag>jts-.+)_f(?P<fid>\d+)_dim(?P<dim>\d+)_p(?P<pop>\d+)_c(?P<cap>\d+)"
                    r"_i(?P<inst>\d+)_s(?P<seed>\d+)$")


def _read_folder(path):
    d = os.path.basename(path)
    m = DIR_RE.match(d)
    if not m:
        return [], []
    js = glob.glob(os.path.join(path, "IOHprofiler_f*.json"))
    if not js:
        return [], []
    J = json.load(open(js[0]))
    runs = J["scenarios"][0]["runs"]
    rows = []
    for i, r in enumerate(runs):
        rows.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]),
                         cap=int(m["cap"]), instance=int(m["inst"]), block=int(m["seed"]), run_idx=i,
                         best_y=float(r["best"]["y"]), first_hit_evals=int(r["best"]["evals"]),
                         total_evals=int(r.get("evals", 0)), local=path.startswith(LOCAL_AL)))
    trows = []
    tp = os.path.join(path, "jts_trace.json")
    if os.path.exists(tp):
        T = json.load(open(tp))
        for rk, rr in T.get("runs", {}).items():
            tr = rr.get("trace", [])
            if not tr:
                continue
            best = np.array([t["best"] for t in tr], dtype=float)
            nmpc = np.array([t.get("n_mpc") or 0 for t in tr], dtype=float)
            mf = np.array([np.nan if t.get("mpc_fit") is None else t["mpc_fit"] for t in tr], dtype=float)
            gbest = int(np.argmax(best >= best.max()))
            beats = np.flatnonzero(mf[1:] > best[:-1]) + 1 if len(mf) > 1 else []
            ks = [t["k"] for t in tr if t.get("k") is not None]
            rhos = [t["rho"] for t in tr if t.get("rho") is not None]
            trows.append(dict(tag=m["tag"], function_id=int(m["fid"]), dimension=int(m["dim"]), pop=int(m["pop"]),
                              cap=int(m["cap"]), instance=int(m["inst"]), block=int(m["seed"]), run_idx=int(rk) - 1,
                              gens=len(tr), gen_best=gbest, best=float(best.max()),
                              mpc_beats_best=int(len(beats)), mpc_first_beat=int(beats[0]) if len(beats) else -1,
                              mpc_gen_frac=float(len(beats) / max(1, len(tr) - 1)),
                              k_last=ks[-1] if ks else np.nan, k_max=max(ks) if ks else np.nan,
                              rho_last=rhos[-1] if rhos else np.nan))
    return rows, trows


def experiments_of_cells():
    """cell key (tag, fid, dim, pop, cap, instance, block) -> sorted list of experiments requesting it."""
    import importlib.util
    # PBO_LAUNCHER: launcher file (relative to slurm/) defining the experiments of the folders being read
    launcher = os.environ.get("PBO_LAUNCHER", "launch_pbo_jts_experiments.py")
    spec = importlib.util.spec_from_file_location("launch_jts", os.path.join(_ROOT, "slurm", launcher))
    L = importlib.util.module_from_spec(spec)
    sys.argv = ["x"]
    spec.loader.exec_module(L)
    L = getattr(L, "L", L)             # wrapper launchers expose the base module as L
    a = L.parse_args()
    a.exp = "all"
    out = {}
    for exp in L.EXPERIMENTS:
        for j in L.build_jobs_one(a, exp, "x"):
            key = (j["tag"], j["fid"], j["dim"], j["pop"], j["cap"], j["instance"], j["seed"])
            out.setdefault(key, set()).add(exp)
    return {k: sorted(v) for k, v in out.items()}


LEGACY_TAR = os.path.join(_ROOT, "results", "pbo_combined_data_cluster.tar.gz")
LEGACY_DIR = os.path.join(_ROOT, "results", "pbo_selected_data")
LEG_RE = re.compile(r"^(.+?)__(FP|BZ|RTS)_f(\d+)_dim(\d+)_s(\d+)$")


def _legacy_rows(name, blob):
    m = LEG_RE.match(name)
    if not m:
        return []
    alg, sel, f, dim, s = m.groups()
    try:
        runs = json.loads(blob)["scenarios"][0]["runs"]
    except Exception:
        return []
    return [dict(alg=alg, sel=sel, function_id=int(f), dimension=int(dim), seed=int(s), run=i,
                 best_y=float(r["best"]["y"]), first_hit_evals=int(r["best"]["evals"]),
                 total_evals=int(r.get("evals", 0))) for i, r in enumerate(runs)]


def load_legacy():
    """Legacy EDA runs (10 200 / 20 400 evaluation budget) from the archived cluster data."""
    import tarfile
    rows = []
    if os.path.exists(LEGACY_TAR):
        with tarfile.open(LEGACY_TAR) as tf:
            for mem in tf:
                if mem.isfile() and re.search(r"/IOHprofiler_f\d+_[^/]*\.json$", mem.name):
                    rows += _legacy_rows(mem.name.split("/")[-2], tf.extractfile(mem).read())
    if os.path.isdir(LEGACY_DIR):
        for d in os.listdir(LEGACY_DIR):
            for j in glob.glob(os.path.join(LEGACY_DIR, d, "IOHprofiler_f*.json")):
                rows += _legacy_rows(d, open(j).read())
    df = pd.DataFrame(rows).drop_duplicates(["alg", "sel", "function_id", "dimension", "seed", "run"])
    return df


ANALYTIC = {1: lambda n: n, 4: lambda n: n // 2, 5: lambda n: n * 0.9 // 1}


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    out = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_OUT
    os.makedirs(out, exist_ok=True)
    folders = [os.path.join(src, d) for d in sorted(os.listdir(src)) if DIR_RE.match(d)]
    n_cluster = len(folders)
    if os.path.isdir(LOCAL_AL) and src == DEFAULT_IN:
        folders += [os.path.join(LOCAL_AL, d) for d in sorted(os.listdir(LOCAL_AL)) if DIR_RE.match(d)]
    print(f"{n_cluster} cluster folders in {src}, {len(folders) - n_cluster} local AL folders")
    with Pool(14) as p:
        res = p.map(_read_folder, folders, chunksize=40)
    rows = [r for rr, _ in res for r in rr]
    trows = [r for _, tt in res for r in tt]
    df = pd.DataFrame(rows)
    tdf = pd.DataFrame(trows)
    print(f"{len(df)} runs, {len(tdf)} traces")

    cfg = {t: parse_tag(t) for t in df["tag"].unique()}
    for fld in ("learner", "g_alpha", "sampler", "k_blocks", "mpc", "replacement", "weighting", "tw_k", "rho",
                "rho_sched", "rho_g", "restart", "order_prior", "ascent", "align"):
        df[fld] = df["tag"].map(lambda t: getattr(cfg[t], fld))
    df["pop_mult"] = (df["pop"] // df["dimension"]).astype(int)

    emap = experiments_of_cells()
    df["exps"] = [",".join(emap.get((t, f, d, p, c, i, b), ["?"])) if a else "LOCAL-AL"
                  for t, f, d, p, c, i, b, a in zip(df["tag"], df["function_id"], df["dimension"], df["pop"],
                                                    df["cap"], df["instance"], df["block"], ~df["local"])]   # LOCAL-AL = supplementary local folders only
    n_unknown = int((df["exps"] == "?").sum())
    print(f"runs whose cell is in no launcher experiment: {n_unknown}")

    # fmax over the new runs and the older JT runs (instance 1 only)
    fm = df[(df["instance"] == 1) & (df["exps"] != "LOCAL-AL")].groupby(["function_id", "dimension"])["best_y"].max()
    if os.path.exists(OLD_RUNS):
        old = pd.read_csv(OLD_RUNS, usecols=["function_id", "dimension", "best_y"])
        fm = pd.concat([fm, old.groupby(["function_id", "dimension"])["best_y"].max()], axis=1).max(axis=1)
    # PBO_FMAX_EXTRA: comma-separated run tables (function_id, dimension, best_y) whose maxima also enter fmax,
    # so that success is measured against the same best-known fitness as an earlier report
    for extra in [e for e in os.environ.get("PBO_FMAX_EXTRA", "").split(",") if e]:
        ex = pd.read_csv(extra, usecols=["function_id", "dimension", "best_y"])
        fm = pd.concat([fm, ex.groupby(["function_id", "dimension"])["best_y"].max()], axis=1).max(axis=1)
    fm.name = "fmax"
    df = df.merge(fm.reset_index(), on=["function_id", "dimension"], how="left")
    # other IOH instances have different optima: success there is relative to their own best
    n_over = int(((df["exps"] == "LOCAL-AL") & (df["best_y"] > df["fmax"])).sum())
    print(f"local AL runs above the cluster fmax: {n_over}")
    for k, g in df[df["instance"] != 1].groupby(["function_id", "dimension", "instance"]):
        df.loc[g.index, "fmax"] = g["best_y"].max()
    for fid, fn in ANALYTIC.items():
        if fid == 5:
            continue
        sub = df[(df["function_id"] == fid) & (df["instance"] == 1)]
        for n, g in sub.groupby("dimension"):
            assert g["fmax"].iloc[0] == fn(n), (fid, n, g["fmax"].iloc[0], fn(n))
    df["reached_best"] = np.isclose(df["best_y"], df["fmax"])
    df["first_hit_evals"] = df["first_hit_evals"].where(df["reached_best"], np.nan)
    df.drop(columns=["local"]).to_csv(os.path.join(out, "all_runs.csv"), index=False)
    tdf.to_csv(os.path.join(out, "trace_runs.csv"), index=False)
    leg = load_legacy()
    leg = leg.merge(fm.reset_index(), on=["function_id", "dimension"], how="left")
    leg["reached_best"] = np.isclose(leg["best_y"], leg["fmax"])
    leg["first_hit_evals"] = leg["first_hit_evals"].where(leg["reached_best"], np.nan)
    leg.to_csv(os.path.join(out, "legacy_runs.csv"), index=False)
    print(f"{len(leg)} legacy runs, {leg['alg'].nunique()} algorithms")
    print(df.groupby(["dimension"])["reached_best"].agg(["mean", "count"]))
    print("written", os.path.join(out, "all_runs.csv"))


if __name__ == "__main__":
    main()

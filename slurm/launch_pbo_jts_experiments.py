#!/usr/bin/env python3
"""
Generate sbatch commands for the JTS experiments (ROADMAP_New_Algs.md, Phase 3).

All experiment grids live in the EXPERIMENTS table below so they can be reviewed in one place.
Every cell is (tag, dim, pop_mult | pop_abs, cap, instance); each job runs 5 seeds
(seed blocks 1 and 6 by default = 10 runs per cell; E7 uses blocks 11,16,21,26).

Usage:
    python3 slurm/launch_pbo_jts_experiments.py > experiments.txt     # ALL experiments, no parameters
    python3 slurm/launch_pbo_jts_experiments.py --summary            # counts and CPU-hours of all
    python3 slurm/launch_pbo_jts_experiments.py --exp E1a --summary
    python3 slurm/launch_pbo_jts_experiments.py --exp E1a --part 1/3 | bash
    python3 slurm/launch_pbo_jts_experiments.py --exp E2 --learner nmi --dims 64 --fids 2,3,7
    python3 slurm/launch_pbo_jts_experiments.py --exp E1b --tags TAG1,TAG2,...   (survivors of E1a)

Experiments that depend on earlier results take the survivors as options
(--learner, --base-tag, --best-hybrid, --best-kscale, --tags); defaults are the roadmap's
a-priori choices, so --summary works before any result exists.

Jobs already complete (IOH JSON with 5 runs) or already queued/running (SLURM job name
jts_<hash of the parameters>, read with squeue) are NOT listed again, by default; use
--no-skip-existing to list everything.

All jobs are submitted at once; the SLURM queue decides how many run (--part i/N is optional).
Legacy reference re-runs (MKEDA/MNFDA/UMDA) are NOT launched from here (legacy scripts).
"""
import argparse
import hashlib
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "src"))
from pateda.algorithms.jts import JTSConfig, format_tag  # noqa: E402

D15 = [2, 3, 7, 11, 12, 14, 15, 16, 17, 18, 19, 22, 23, 24, 25]
EASY5 = [1, 4, 6, 13, 21]
ALL25 = list(range(1, 26))
N_RUNS = 5
OUT_BASE = "results"
LEGACY_GENS = 101  # legacy budget: pop * (100 generations + initial population)

# Empirically calibrated cost model from E9/E10 benchmark data (Table 9 of report).
# Scales with dimension and population multiplier (pm = pop / 10n), eliminating the 37% undercount.
def sec_per_run(cfg, dim, pop, cap):
    gens = cap / pop
    pm = max(1.0, pop / (10.0 * dim))
    base = 0.0016 * dim * (pm ** 0.95)
    m = cfg.mpc_m
    mpc = 0.0 if m <= 1 else (0.001 * dim * m if cfg.mpc_kind == "kmpc" else 0.00017 * dim * m)
    if cfg.sampler == "full":
        base *= 0.85
    return 1.25 * gens * (base + mpc)


def T(**kw):
    return format_tag(JTSConfig(**kw))


REF0 = lambda L="sparse_gtest": T(learner=L, sampler="full", mpc="none", replacement="trunc")
REF1 = lambda L="direct": T(learner=L, sampler="part", mpc="single", replacement="por")
REF2 = T(learner="accumnmi_gtest", sampler="full", mpc="none", replacement="trunc")


def cell(tag, dim, pop_mult, cap=None, instance=1, fids=None, blocks=(1, 6)):
    return dict(tag=tag, dim=dim, pop_mult=pop_mult, cap=cap, instance=instance, fids=fids,
                blocks=blocks)


def exp_E1a(a):
    cells = []
    for L in ("sparse_gtest", "nmi"):
        for S in ("full", "part"):
            for M in ("none", "single"):
                for R in ("trunc", "por"):
                    for pm in (10, 50):
                        cells.append(cell(T(learner=L, sampler=S, mpc=M, replacement=R), 64, pm))
    return D15, cells


def exp_E1b(a):
    tags = a.tags or [REF0(), REF1(a.learner)]
    return D15, [cell(t, 100, pm) for t in tags for pm in (10, 50)]


def exp_E2(a):
    L = a.learner
    tags = []
    for rho in (0.25, 0.5, 0.75):
        for k in ("1", "2"):
            tags.append(T(learner=L, sampler="hyb", rho=rho, k_blocks=k))
    for g in (3, 5):
        tags.append(T(learner=L, sampler="hyb", rho=1.0, rho_sched="stagn", rho_g=g,
                      rho_decay=0.5, k_blocks="1"))
    for k in ("2", "4", "8", "auto16", "adaptive"):
        tags.append(T(learner=L, sampler="part", k_blocks=k))
    return D15, [cell(t, d, pm) for t in tags for d in a.dims_or((64, 100)) for pm in (10, 50)]


E3_CAPS = {16: 50_000, 64: 200_000, 100: 500_000}
E3_POPS = (2, 3, 5, 10, 25, 50)


def exp_E3(a):
    tags = [REF0(a.learner), REF1(a.learner), a.best_hybrid or T(learner=a.learner, sampler="hyb", rho=0.5),
            a.best_kscale or T(learner=a.learner, sampler="part", k_blocks="auto16")]
    dims = a.dims_or((64,)) if not a.all_dims else (16, 64, 100)
    return D15 + EASY5, [cell(t, d, pm, cap=E3_CAPS[d]) for t in tags for d in dims for pm in E3_POPS]


def exp_E4(a):
    tags = []
    for m in (1, 3, 5, 10):
        for kind in ("kmpc", "clamp"):
            if m == 1 and kind == "clamp":
                continue
            tags.append(T(learner=a.learner, sampler="part", mpc="single" if m == 1 else f"m{m}{kind}"))
    for frac in (0.05, 0.10):
        tags.append(T(learner="diag_clean", sampler="part", ascent=frac))
    tags.append(T(learner="nmi", sampler="part"))
    return D15, [cell(t, d, pm) for t in tags for d in a.dims_or((64, 100)) for pm in (10, 50)]


def exp_E5(a):
    tags = []
    for ga in (0.01, 0.05, 0.2, 1.0):
        tags.append(T(learner=a.learner, g_alpha=ga, sampler="full", mpc="single", replacement="trunc"))
        tags.append(T(learner=a.learner, g_alpha=ga, sampler="part", mpc="single", replacement="por"))
        tags.append(a.best_hybrid and a.best_hybrid.replace("-A.0.01", f"-A.{ga:g}")
                    or T(learner=a.learner, g_alpha=ga, sampler="hyb", rho=0.5))
    return D15, [cell(t, d, pm) for t in tags for d in a.dims_or((64, 100)) for pm in (10, 50)]


def exp_E6(a):
    base = a.base_tag or REF1(a.learner)
    from pateda.algorithms.jts import parse_tag
    from dataclasses import replace
    b = parse_tag(base)
    var = []
    for w in ("prop", "boltz1", "boltz3"):
        for r in ("por", "rts"):
            var.append(replace(b, weighting=w, replacement=r))
    var.append(replace(b, restart="conv"))
    for k in (4, 5):
        var.append(replace(b, tw_k=k))
    var.append(replace(b, order_prior=2))
    tags = sorted({format_tag(c) for c in var} | {base})
    return D15, [cell(t, d, a.pop_mult) for t in tags for d in a.dims_or((64, 100))]


def exp_E7(a):
    tags = a.tags or [REF0(a.learner), REF1(a.learner)]
    cells = []
    for t in tags + [REF0("sparse_gtest"), REF1("direct")]:
        for d in (16, 64, 100):
            cells.append(cell(t, d, a.pop_mult, blocks=(11, 16, 21, 26)))
            cells.append(cell(t, d, a.pop_mult, cap=E3_CAPS[d], blocks=(11, 16, 21, 26)))
    seen, out = set(), []
    for c in cells:
        key = (c["tag"], c["dim"], c["pop_mult"], c["cap"])
        if key not in seen:
            seen.add(key)
            out.append(c)
    return ALL25, out


def exp_E8(a):
    tags = a.tags or [REF0(a.learner), REF1(a.learner)]
    return [1, 2, 3, 7, 11, 14, 17, 19, 23, 24], [cell(t, 64, a.pop_mult, instance=i, blocks=(1,))
                                                    for t in tags for i in (1, 2, 3)]


# ---- E9 / E10: screened-scaffold pipeline (docs/trap5_jt_screening_study.pdf, Sec. 5.2) ----
# Pipeline: archive seeding (1-flip HC + random; pop = 10n/50n -> m = 5/25), hybrid sampling:
# 90% partial rows with a per-solution k ~ power-law over maximal cliques (K_max = n_cliques // 10)
# + 10% full-BN rows placed in the worst slots (they replace the worst solutions if better);
# the MPC is evaluated only if new and takes the very worst slot; parent-offspring replacement;
# Boltzmann beta = 1.5 weights.  Variant A: whole population, SEL.1.  Variant B: top half,
# SEL.0.5, the whole population still being the parents.  Cap: the earlier grid's 101 * pop.
# Learners (all with the mpc_feedback scaffold freeze): 3 screeners (random null, G-test,
# MinLink) + 3 overlapping-AP candidate extractors (softmax-fuzzy, margin, exemplar-kNN),
# each in two scaffold forms (graph = Direct Scaffold Graph, ktree = Screened k-Tree), plus
# the unscreened direct / sparse_gtest k-tree scaffolds as controls under the same pipeline.
SCREENERS = ("rand", "gtest", "minlink", "apsoft", "apmargin", "apknn")
SCR_FB = [f"scr_{s}_{f}_fb" for s in SCREENERS for f in ("graph", "ktree")]
SCR_CONTROLS = ["direct", "sparse_gtest"]


def PIPE(learner, sel=1.0, **kw):
    base = dict(learner=learner, sampler="hyb", rho=0.1, full_at="worst", mpc="worst",
                replacement="por", weighting="boltz1.5", sel=sel, init="arch", kmode="pow")
    base.update(kw)
    return T(**base)


def exp_E9(a):
    tags = [PIPE(L, sel) for L in SCR_FB + SCR_CONTROLS for sel in (1.0, 0.5)]
    return ALL25, [cell(t, d, pm, blocks=(11,)) for t in tags      # one block = 5 seeds (11-15)
                   for d in a.dims_or((16, 64, 100)) for pm in (10, 50)]


def exp_E10(a):
    L = a.learner if a.learner.startswith("scr_") else "scr_rand_ktree_fb"
    var = [PIPE(L), PIPE(L, kmode="fixed"), PIPE(L, kmode="geo"), PIPE(L, kmode="poi"),
           PIPE(L, kmode="rank"), PIPE(L, kmode="slot"), PIPE(L, init="rand"),
           PIPE(L, ties=1), PIPE(L, cs="uniform"), PIPE(L, cs="entropy"),
           PIPE(L, mpc="single"), PIPE(L, mpc="none"), PIPE(L[:-3]),      # no MPC feedback
           PIPE(L + "_bic"),                                              # restricted greedy fit
           PIPE(L, sampler="part", rho=0.0),                              # no full-sampling fraction
           PIPE(L, rho=0.05), PIPE(L, rho=0.2), PIPE(L, full_at="rand")]  # fraction / placement
    return D15, [cell(t, d, pm, blocks=(1,)) for t in var                # 5 seeds (1-5)
                 for d in a.dims_or((64,)) for pm in (10, 50)]


EXPERIMENTS = {"E1a": exp_E1a, "E1b": exp_E1b, "E2": exp_E2, "E3": exp_E3, "E4": exp_E4,
               "E5": exp_E5, "E6": exp_E6, "E7": exp_E7, "E8": exp_E8, "E9": exp_E9, "E10": exp_E10}


def parse_int_list(s):
    out = []
    for p in s.split(","):
        p = p.strip()
        if "-" in p:
            lo, hi = p.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif p:
            out.append(int(p))
    return out


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="all", choices=sorted(EXPERIMENTS) + ["all"],
                    help="experiment (default: all = E1a..E8 in one list, duplicates removed, "
                         "one shared out-root)")
    ap.add_argument("--dims", default=None, help="restrict/override dimensions, e.g. 64,100")
    ap.add_argument("--fids", default=None, help="restrict functions, e.g. '2,3,7' or '1-5'")
    ap.add_argument("--learner", default="sparse_gtest", help="best learner of E1 (E1b,E2-E8)")
    ap.add_argument("--base-tag", default=None, help="best config (E4,E6)")
    ap.add_argument("--best-hybrid", default=None, help="best hybrid tag of E2 (E3,E5)")
    ap.add_argument("--best-kscale", default=None, help="best KScale tag of E2 (E3)")
    ap.add_argument("--tags", default=None, help="comma-separated tags (survivors) for E1b,E7,E8")
    ap.add_argument("--pop-mult", type=int, default=10, help="pop multiplier for E6-E8")
    ap.add_argument("--all-dims", action="store_true", help="E3: all of n=16,64,100 (default n=64 only)")
    ap.add_argument("--out-root", default=None, help=f"default {OUT_BASE}/pbo_jts_<EXP>")
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True,
                    help="(default on) omit jobs whose IOH folder is complete or that are already "
                         "queued/running in SLURM; --no-skip-existing lists every job")
    ap.add_argument("--part", default=None, help="i/N: print only slice i (1-based) of N")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    a.tags = [t.strip() for t in a.tags.split(",")] if a.tags else None
    dims = parse_int_list(a.dims) if a.dims else None
    a.dims_or = lambda default: dims if dims else list(default)
    return a


def build_jobs_one(a, exp, out_root):
    fids, cells = EXPERIMENTS[exp](a)
    if a.fids:
        fids = parse_int_list(a.fids)
    if a.dims and exp in ("E1a", "E1b", "E7", "E8"):
        keep = set(parse_int_list(a.dims))
        cells = [c for c in cells if c["dim"] in keep]
    jobs = []
    for c in cells:
        pop = c["pop_mult"] * c["dim"]
        cap = c["cap"] or LEGACY_GENS * pop
        for f in c["fids"] or fids:
            for b in c["blocks"]:
                jobs.append(dict(seed=b, tag=c["tag"], fid=f, dim=c["dim"], pop=pop, cap=cap,
                                 instance=c["instance"], out_root=out_root, exp=exp))
    return jobs


def build_jobs(a):
    """Jobs of one experiment, or of all of them (shared out-root, duplicates removed)."""
    if a.exp != "all":
        out_root = a.out_root or os.path.join(OUT_BASE, f"pbo_jts_{a.exp}")
        return build_jobs_one(a, a.exp, out_root), out_root
    out_root = a.out_root or os.path.join(OUT_BASE, "pbo_jts_all")
    seen, jobs = set(), []
    for exp in EXPERIMENTS:
        for j in build_jobs_one(a, exp, out_root):
            key = (j["tag"], j["fid"], j["dim"], j["pop"], j["cap"], j["instance"], j["seed"])
            if key not in seen:
                seen.add(key)
                jobs.append(j)
    return jobs, out_root


def done(j):
    folder = os.path.join(j["out_root"],
                          f"{j['tag']}_f{j['fid']}_dim{j['dim']}_p{j['pop']}_c{j['cap']}"
                          f"_i{j['instance']}_s{j['seed']}")
    if not os.path.isdir(folder):
        return False
    import json
    for f in os.listdir(folder):
        if f.startswith("IOHprofiler_f") and f.endswith(".json"):
            try:
                with open(os.path.join(folder, f)) as fh:
                    d = json.load(fh)
                if sum(len(sc.get("runs", [])) for sc in d.get("scenarios", [])) >= N_RUNS:
                    return True
            except (OSError, ValueError):
                pass
    return False


def job_name(j):
    key = f"{j['tag']}|{j['fid']}|{j['dim']}|{j['pop']}|{j['cap']}|{j['instance']}|{j['seed']}|{j['out_root']}"
    return "jts_" + hashlib.sha1(key.encode()).hexdigest()[:10]


def queued_names():
    """Names of this user's pending/running SLURM jobs (empty set if squeue is unavailable)."""
    try:
        out = subprocess.run(["squeue", "-h", "-u", os.environ.get("USER", ""), "-o", "%j"],
                             capture_output=True, text=True, timeout=30).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    return set(out.split())


def main():
    a = parse_args()
    jobs, out_root = build_jobs(a)
    n_all = len(jobs)
    n_done = n_queued = 0
    if a.skip_existing:
        queued = queued_names()
        pending = []
        for j in jobs:
            if done(j):
                n_done += 1
            elif job_name(j) in queued:
                n_queued += 1
            else:
                pending.append(j)
        jobs = pending
        print(f"# grid {n_all}: {n_done} already complete, {n_queued} already queued/running, "
              f"{len(jobs)} to submit", file=sys.stderr)
    from pateda.algorithms.jts import parse_tag
    if a.summary:
        hours = sum(N_RUNS * sec_per_run(parse_tag(j["tag"]), j["dim"], j["pop"], j["cap"]) for j in jobs) / 3600
        tags = sorted({j["tag"] for j in jobs})
        print(f"JTS experiment {a.exp}")
        if a.exp == "all":
            from collections import Counter
            cnt = Counter(j["exp"] for j in jobs)
            print("  jobs per experiment (after removing duplicates already counted by an earlier one): "
                  + ", ".join(f"{e}={cnt[e]}" for e in EXPERIMENTS))
        print(f"  configs ({len(tags)}):")
        for t in tags:
            print(f"    {t}")
        print(f"  dims:               {sorted({j['dim'] for j in jobs})}")
        print(f"  functions ({len({j['fid'] for j in jobs})}):  {sorted({j['fid'] for j in jobs})}")
        print(f"  pops:               {sorted({j['pop'] for j in jobs})}")
        print(f"  caps:               {sorted({j['cap'] for j in jobs})[:8]}{' ...' if len({j['cap'] for j in jobs}) > 8 else ''}")
        print(f"  instances:          {sorted({j['instance'] for j in jobs})}")
        print(f"  seed blocks:        {sorted({j['seed'] for j in jobs})} ({N_RUNS} runs each)")
        print(f"  out root:           {out_root}")
        print(f"  jobs (grid / to submit): {n_all} / {len(jobs)}  "
              f"({n_done} complete, {n_queued} queued)")
        print(f"  est. CPU-hours:     {hours:.1f}  (rough cost model x2 margin)")
        return
    if a.part:
        i, n = (int(x) for x in a.part.split("/"))
        size = -(-len(jobs) // n)
        jobs = jobs[(i - 1) * size: i * size]
    try:
        for j in jobs:
            print(f"sbatch -J {job_name(j)} slurm/slurm_pbo_jts.sh {j['seed']} {N_RUNS} {j['tag']} {j['fid']} "
                  f"{j['dim']} {j['pop']} {j['cap']} {j['instance']} {j['out_root']}")
    except BrokenPipeError:
        pass


if __name__ == "__main__":
    main()

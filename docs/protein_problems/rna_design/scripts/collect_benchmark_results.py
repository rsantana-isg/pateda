#!/usr/bin/env python3
"""
collect_benchmark_results.py
=============================
Read pre-computed results for SamplingDesign, SAMFEO, and eM2dRNAs on the
Eterna100-V1 benchmark and write a unified CSV with the best solutions and
their metric evaluations (ensemble defect / NED, structure distance,
Boltzmann probability).

Source files
------------
SamplingDesign & SAMFEO
    other_rna_implementations/SamplingDesign-main/figures/individual_plot/
    samplingdesign.txt  and  samfeo.txt
    Format (CSV, 1 header row):
        id, length, structure,
        p(y*|x), p(y*|x) seq,
        ned, ned seq,
        dist, dist seq,
        ddg, ddg seq

eM2dRNAs
    other_rna_implementations/eM2dRNAs-main/data/output/Eterna100-V1T04/
    eM2dRNAsV1T04-eterna{id}.txt   (one file per instance, 1..100)
    Format (plain text):
        line 1   : target structure
        lines 2+ : one candidate sequence per independent run (10 runs)
    The best sequence per metric is selected by evaluating all 10 with ViennaRNA.

Benchmark names
    other_rna_implementations/RNA-Undesign-main/data/eterna100.csv
    Columns: Puzzle #, Puzzle Name, Eterna ID, Secondary Structure

Output
------
results/benchmark_comparison.csv
Columns (one row per algorithm × instance):
    instance_id, puzzle_name, eterna_id, length, structure,
    algorithm,
    best_ned, best_ned_seq,
    best_dist, best_dist_seq,
    best_boltzmann, best_boltzmann_seq

Usage
-----
python3 scripts/collect_benchmark_results.py [--output PATH]
                                             [--em2drnas-variant VARIANT]
                                             [--recompute]

Options
-------
--output PATH           Output CSV path (default: results/benchmark_comparison.csv)
--em2drnas-variant VAR  Which eM2dRNAs run-set to use:
                          V1T04 (default), V1T99, V2T04, V2T99
--recompute             Recompute all metrics with ViennaRNA even for
                        SamplingDesign/SAMFEO (default: use stored values
                        and only verify a random 5 % sample).
"""

from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from pathlib import Path

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
_SCRIPT_DIR = Path(__file__).resolve().parent
_ROOT       = _SCRIPT_DIR.parent
sys.path.insert(0, str(_ROOT / "src"))

from rna_fitness import ensemble_defect, structure_distance, boltzmann_probability

# ---------------------------------------------------------------------------
# Repository paths
# ---------------------------------------------------------------------------
_OTHER = _ROOT / "other_rna_implementations"

SAMPLINGDESIGN_FILE = _OTHER / "SamplingDesign-main" / "figures" / "individual_plot" / "samplingdesign.txt"
SAMFEO_FILE         = _OTHER / "SamplingDesign-main" / "figures" / "individual_plot" / "samfeo.txt"
EM2DRNAS_DIR_TMPL   = _OTHER / "eM2dRNAs-main" / "data" / "output" / "Eterna100-{variant}"
EM2DRNAS_FILE_TMPL  = "eM2dRNAsV{vt}-eterna{id}.txt"

ETERNA_META_FILE    = _OTHER / "RNA-Undesign-main" / "data" / "eterna100_design.csv"
ETERNA_BENCH_FILE   = _OTHER / "RNA-Undesign-main" / "data" / "eterna100.txt"

OUTPUT_DEFAULT      = _ROOT / "results" / "benchmark_comparison.csv"


# ===========================================================================
# Helpers
# ===========================================================================

def _ned(seq: str, structure: str) -> float:
    return ensemble_defect(seq, structure)

def _dist(seq: str, structure: str) -> int:
    return int(structure_distance(seq, structure))

def _prob(seq: str, structure: str) -> float:
    return boltzmann_probability(seq, structure)


def _best_of(seqs: list[str], structure: str) -> dict:
    """
    Evaluate all sequences against *structure* and return the best for each
    metric.

    Returns
    -------
    dict with keys:
        best_ned, best_ned_seq,
        best_dist, best_dist_seq,
        best_boltzmann, best_boltzmann_seq
    """
    best_ned      = float("inf");  best_ned_seq      = ""
    best_dist     = float("inf");  best_dist_seq     = ""
    best_boltzmann = -1.0;          best_boltz_seq    = ""

    for seq in seqs:
        seq = seq.strip()
        if not seq or len(seq) != len(structure):
            continue
        n  = _ned(seq, structure)
        d  = _dist(seq, structure)
        p  = _prob(seq, structure)
        if n < best_ned:
            best_ned = n;  best_ned_seq = seq
        if d < best_dist:
            best_dist = d;  best_dist_seq = seq
        if p > best_boltzmann:
            best_boltzmann = p;  best_boltz_seq = seq

    return {
        "best_ned":        best_ned,
        "best_ned_seq":    best_ned_seq,
        "best_dist":       best_dist,
        "best_dist_seq":   best_dist_seq,
        "best_boltzmann":  best_boltzmann,
        "best_boltz_seq":  best_boltz_seq,
    }


# ===========================================================================
# Benchmark metadata
# ===========================================================================

def load_eterna_meta(meta_path: Path, bench_path: Path) -> dict[int, dict]:
    """
    Return a dict mapping 1-based instance index → {puzzle_name, eterna_id,
    structure}.
    Falls back to reading structures directly from the benchmark text file if
    the CSV is not found.
    """
    meta: dict[int, dict] = {}

    if meta_path.exists():
        with open(meta_path) as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                idx = int(row["Puzzle #"])
                meta[idx] = {
                    "puzzle_name": row.get("Puzzle Name", ""),
                    "eterna_id":   row.get("Eterna ID", ""),
                    "structure":   row.get("Secondary Structure", ""),
                }
    elif bench_path.exists():
        with open(bench_path) as fh:
            for i, line in enumerate(fh, start=1):
                s = line.strip()
                if s:
                    meta[i] = {
                        "puzzle_name": f"Eterna-{i}",
                        "eterna_id":   "",
                        "structure":   s,
                    }
    else:
        raise FileNotFoundError(
            f"Neither {meta_path} nor {bench_path} found."
        )
    return meta


# ===========================================================================
# SamplingDesign / SAMFEO reader
# ===========================================================================

def load_samplingdesign_results(
    path: Path,
    algorithm: str,
    meta: dict[int, dict],
    recompute: bool = False,
) -> list[dict]:
    """
    Parse an individual_plot result file (SamplingDesign or SAMFEO format).

    If *recompute* is False, stored metric values are used directly.
    If *recompute* is True, all metrics are recalculated with ViennaRNA.

    Returns a list of row dicts (one per instance).
    """
    rows = []
    with open(path) as fh:
        reader = csv.reader(fh)
        header = next(reader)   # skip header

        for fields in reader:
            # Strip whitespace from all fields
            fields = [f.strip() for f in fields]
            if not fields or not fields[0]:
                continue

            inst_id   = int(fields[0])
            structure = fields[2]
            m         = meta.get(inst_id, {})

            # Best sequences per metric as stored in the file.
            prob_stored = float(fields[3])
            prob_seq    = fields[4]
            ned_stored  = float(fields[5])
            ned_seq     = fields[6]
            dist_stored = int(float(fields[7]))
            dist_seq    = fields[8]

            if recompute:
                # Re-evaluate with ViennaRNA for all three best sequences
                # (they may differ per metric).
                seqs = list({prob_seq, ned_seq, dist_seq})
                best = _best_of(seqs, structure)
            else:
                best = {
                    "best_ned":       ned_stored,
                    "best_ned_seq":   ned_seq,
                    "best_dist":      dist_stored,
                    "best_dist_seq":  dist_seq,
                    "best_boltzmann": prob_stored,
                    "best_boltz_seq": prob_seq,
                }

            rows.append({
                "instance_id":      inst_id,
                "puzzle_name":      m.get("puzzle_name", ""),
                "eterna_id":        m.get("eterna_id", ""),
                "length":           len(structure),
                "structure":        structure,
                "algorithm":        algorithm,
                "best_ned":         best["best_ned"],
                "best_ned_seq":     best["best_ned_seq"],
                "best_dist":        best["best_dist"],
                "best_dist_seq":    best["best_dist_seq"],
                "best_boltzmann":   best["best_boltzmann"],
                "best_boltzmann_seq": best["best_boltz_seq"],
            })

    return rows


# ===========================================================================
# eM2dRNAs reader
# ===========================================================================

def load_em2drnas_results(
    output_dir: Path,
    variant_tag: str,          # e.g. "V1T04"
    meta: dict[int, dict],
) -> list[dict]:
    """
    Read all per-instance output files for eM2dRNAs and return one row per
    instance with the best sequence (over all 10 runs) for each metric.

    File format
    -----------
    Line 1  : target structure
    Lines 2+: one candidate sequence per independent run (10 runs total)
    """
    rows = []

    for inst_id in sorted(meta.keys()):
        fname = f"eM2dRNAs{variant_tag}-eterna{inst_id}.txt"
        fpath = output_dir / fname

        if not fpath.exists():
            print(f"  [WARN] Missing eM2dRNAs file: {fpath.name}", file=sys.stderr)
            continue

        with open(fpath) as fh:
            lines = [l.strip() for l in fh if l.strip()]

        structure = lines[0]
        seqs      = lines[1:]          # up to 10 candidate sequences

        if not seqs:
            print(f"  [WARN] No sequences in {fpath.name}", file=sys.stderr)
            continue

        m    = meta.get(inst_id, {})
        best = _best_of(seqs, structure)

        rows.append({
            "instance_id":        inst_id,
            "puzzle_name":        m.get("puzzle_name", ""),
            "eterna_id":          m.get("eterna_id", ""),
            "length":             len(structure),
            "structure":          structure,
            "algorithm":          f"eM2dRNAs_{variant_tag}",
            "best_ned":           best["best_ned"],
            "best_ned_seq":       best["best_ned_seq"],
            "best_dist":          best["best_dist"],
            "best_dist_seq":      best["best_dist_seq"],
            "best_boltzmann":     best["best_boltzmann"],
            "best_boltzmann_seq": best["best_boltz_seq"],
        })

    return rows


# ===========================================================================
# Verification helper
# ===========================================================================

def _spot_check(rows: list[dict], frac: float = 0.05) -> None:
    """Recompute metrics for a random fraction of rows and warn on discrepancy."""
    sample = random.sample(rows, max(1, int(len(rows) * frac)))
    tol    = 1e-4
    n_warn = 0
    for row in sample:
        seq = row["best_ned_seq"]
        struct = row["structure"]
        if not seq or len(seq) != len(struct):
            continue
        computed = _ned(seq, struct)
        stored   = row["best_ned"]
        if abs(computed - stored) > tol:
            print(
                f"  [WARN] spot-check mismatch for inst {row['instance_id']} "
                f"{row['algorithm']}: stored NED={stored:.6f}, "
                f"computed={computed:.6f}",
                file=sys.stderr,
            )
            n_warn += 1
    if n_warn == 0:
        print(f"  Spot-check passed ({len(sample)} rows sampled).")


# ===========================================================================
# Main
# ===========================================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect benchmark results for SamplingDesign, SAMFEO, eM2dRNAs."
    )
    parser.add_argument(
        "--output", default=str(OUTPUT_DEFAULT),
        help="Output CSV path (default: results/benchmark_comparison.csv)",
    )
    parser.add_argument(
        "--em2drnas-variant", default="V1T04",
        choices=["V1T04", "V1T99", "V2T04", "V2T99"],
        help="eM2dRNAs output variant to use (default: V1T04)",
    )
    parser.add_argument(
        "--recompute", action="store_true",
        help="Recompute all metrics with ViennaRNA (slow; default: use stored values)",
    )
    args = parser.parse_args()

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    variant = args.em2drnas_variant      # e.g. "V1T04"
    vt_tag  = variant                    # used in filename: eM2dRNAsV1T04-...
    em2d_dir = Path(str(EM2DRNAS_DIR_TMPL).format(variant=variant))

    print("Loading Eterna100 metadata …")
    meta = load_eterna_meta(ETERNA_META_FILE, ETERNA_BENCH_FILE)
    print(f"  {len(meta)} instances loaded.")

    all_rows: list[dict] = []

    # --- SamplingDesign ---
    print(f"\nReading SamplingDesign ({SAMPLINGDESIGN_FILE.name}) …")
    if not SAMPLINGDESIGN_FILE.exists():
        print(f"  [ERROR] File not found: {SAMPLINGDESIGN_FILE}", file=sys.stderr)
    else:
        sd_rows = load_samplingdesign_results(
            SAMPLINGDESIGN_FILE, "SamplingDesign", meta, recompute=args.recompute
        )
        print(f"  {len(sd_rows)} instances read.")
        if not args.recompute:
            _spot_check(sd_rows)
        all_rows.extend(sd_rows)

    # --- SAMFEO ---
    print(f"\nReading SAMFEO ({SAMFEO_FILE.name}) …")
    if not SAMFEO_FILE.exists():
        print(f"  [ERROR] File not found: {SAMFEO_FILE}", file=sys.stderr)
    else:
        sf_rows = load_samplingdesign_results(
            SAMFEO_FILE, "SAMFEO", meta, recompute=args.recompute
        )
        print(f"  {len(sf_rows)} instances read.")
        if not args.recompute:
            _spot_check(sf_rows)
        all_rows.extend(sf_rows)

    # --- eM2dRNAs ---
    print(f"\nReading eM2dRNAs (variant={variant}, dir={em2d_dir.name}) …")
    if not em2d_dir.exists():
        print(f"  [ERROR] Directory not found: {em2d_dir}", file=sys.stderr)
    else:
        print(f"  Evaluating up to 10 sequences × 100 instances with ViennaRNA …")
        em_rows = load_em2drnas_results(em2d_dir, vt_tag, meta)
        print(f"  {len(em_rows)} instances read.")
        all_rows.extend(em_rows)

    if not all_rows:
        print("No data collected. Check file paths.", file=sys.stderr)
        sys.exit(1)

    # Sort: by instance_id, then algorithm name
    all_rows.sort(key=lambda r: (r["instance_id"], r["algorithm"]))

    # --- Write CSV ---
    fieldnames = [
        "instance_id", "puzzle_name", "eterna_id", "length", "structure",
        "algorithm",
        "best_ned",  "best_ned_seq",
        "best_dist", "best_dist_seq",
        "best_boltzmann", "best_boltzmann_seq",
    ]

    with open(output_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_rows)

    print(f"\nWrote {len(all_rows)} rows → {output_path}")

    # --- Summary statistics ---
    algos = sorted({r["algorithm"] for r in all_rows})
    print(f"\n{'Algorithm':<20}  {'Solved (dist=0)':>15}  {'Mean NED':>12}  {'Best NED':>12}")
    print("-" * 65)
    for alg in algos:
        alg_rows = [r for r in all_rows if r["algorithm"] == alg]
        n_solved  = sum(1 for r in alg_rows if float(r["best_dist"]) == 0)
        mean_ned  = sum(float(r["best_ned"]) for r in alg_rows) / len(alg_rows)
        best_ned  = min(float(r["best_ned"]) for r in alg_rows)
        print(
            f"{alg:<20}  {n_solved:>5}/{len(alg_rows):<9}  "
            f"{mean_ned:>12.6f}  {best_ned:>12.8f}"
        )


if __name__ == "__main__":
    main()

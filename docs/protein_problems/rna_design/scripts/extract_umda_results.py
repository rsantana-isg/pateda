#!/usr/bin/env python3
"""
extract_umda_results.py
=======================
Aggregate unified UMDA RNA design .dat outputs into a single CSV file.

Expected filename pattern:
  results_unified_EDA_RNA_<obj>_<inst>_<pop>_<gen>_<alg>_<alpha>_<trunc>_<rep>_<init>_e<elitism>_<seed>.dat

This script parses:
  - Run parameters encoded in the filename.
  - Best-solution summary and METRIC_* lines from file contents.

Usage
-----
python3 scripts/extract_umda_results.py \
    --input-dir /path/to/results/root \
    --output /path/to/UMDA_results.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path


RESULT_PREFIX = "results_unified_EDA_RNA_"
RESULT_SUFFIX = ".dat"
REPRESENTATIONS = {"full", "reduced"}


GEN_RE = re.compile(r"\[Gen\s+(\d+)\]\s+New best")
FLOAT_RE = re.compile(r"[-+]?(?:\d+\.\d*|\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def parse_filename(path: Path) -> dict:
    """Parse run parameters from a unified UMDA result filename.

    Expected schema:
      results_unified_EDA_RNA_<obj>_<inst>_<pop>_<gen>_<alg>_<alpha>_<trunc>_<rep>_<init>_e<elitism>_<seed>.dat

    Parsing is done from the right to support values containing underscores
    (e.g., algorithm names or init strategies such as epsilon_targeted).
    Returns a dictionary with all decoded run parameters.
    """
    name = path.name
    if not (name.startswith(RESULT_PREFIX) and name.endswith(RESULT_SUFFIX)):
        raise ValueError(f"Unexpected filename format: {name}")

    body = name[len(RESULT_PREFIX) : -len(RESULT_SUFFIX)]
    parts = body.split("_")
    if len(parts) < 11:
        raise ValueError(f"Filename has too few components: {name}")

    # Right-based parsing to support init_strategy values with underscores
    # and algorithm names that may include underscores.
    seed_str = parts[-1]
    elitism_token = parts[-2]

    rep_idx = None
    for i in range(len(parts) - 3, -1, -1):
        if parts[i] in REPRESENTATIONS:
            rep_idx = i
            break
    if rep_idx is None:
        raise ValueError(f"Could not identify representation in: {name}")
    if rep_idx < 7:
        raise ValueError(f"Filename does not match expected schema: {name}")

    obj_func = parts[0]
    instance = int(parts[1])
    pop_size = int(parts[2])
    n_gen = int(parts[3])

    algorithm = "_".join(parts[4 : rep_idx - 2])
    if not algorithm:
        raise ValueError(f"Could not identify algorithm in: {name}")
    alpha = float(parts[rep_idx - 2])
    truncation = float(parts[rep_idx - 1])
    representation = parts[rep_idx]
    init_strategy = "_".join(parts[rep_idx + 1 : -2])
    if not init_strategy:
        raise ValueError(f"Could not identify init strategy in: {name}")

    if not elitism_token.startswith("e"):
        raise ValueError(f"Could not parse elitism token '{elitism_token}' in: {name}")
    elitism = int(elitism_token[1:])
    seed = int(seed_str)

    return {
        "obj_func": obj_func,
        "instance": instance,
        "pop_size": pop_size,
        "n_gen": n_gen,
        "algorithm": algorithm,
        "alpha": alpha,
        "truncation": truncation,
        "representation": representation,
        "init_strategy": init_strategy,
        "elitism": elitism,
        "seed": seed,
    }


def _extract_first_float(text: str) -> float | None:
    """Return the first float found in *text*, or None if not present."""
    m = FLOAT_RE.search(text)
    return float(m.group(0)) if m else None


def parse_file_contents(path: Path) -> dict:
    """Extract best-run summary fields and METRIC_* values from a .dat file.

    Parsed keys:
      best_sequence, best_fitness, best_generation, time_seconds, status,
      METRIC_NED, METRIC_DIST, METRIC_BOLTZMANN.
    """
    best_generation = None
    best_sequence = None
    best_fitness = None
    time_seconds = None
    status = None
    metric_ned = None
    metric_dist = None
    metric_boltzmann = None

    with path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue

            m = GEN_RE.search(line)
            if m:
                best_generation = int(m.group(1))
                continue

            if line.startswith("Best sequence:"):
                best_sequence = line.split(":", 1)[1].strip() or None
            elif line.startswith("Best fitness:"):
                best_fitness = _extract_first_float(line)
            elif line.startswith("Time (s):"):
                time_seconds = _extract_first_float(line)
            elif line.startswith("Status:"):
                status = line.split(":", 1)[1].strip() or None
            elif line.startswith("METRIC_NED:"):
                metric_ned = _extract_first_float(line)
            elif line.startswith("METRIC_DIST:"):
                metric_dist = _extract_first_float(line)
            elif line.startswith("METRIC_BOLTZMANN:"):
                metric_boltzmann = _extract_first_float(line)

    return {
        "best_sequence": best_sequence,
        "best_fitness": best_fitness,
        "best_generation": best_generation,
        "time_seconds": time_seconds,
        "status": status,
        "METRIC_NED": metric_ned,
        "METRIC_DIST": metric_dist,
        "METRIC_BOLTZMANN": metric_boltzmann,
    }


def find_result_files(input_dir: Path) -> list[Path]:
    """Recursively find unified UMDA result files under *input_dir*."""
    return sorted(input_dir.rglob(f"{RESULT_PREFIX}*{RESULT_SUFFIX}"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Aggregate unified UMDA RNA .dat files into a single CSV."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("."),
        help="Directory to scan recursively for result .dat files (default: current directory).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("UMDA_results.csv"),
        help="Output CSV path (default: UMDA_results.csv).",
    )
    args = parser.parse_args()

    input_dir = args.input_dir.resolve()
    output_path = args.output.resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory not found: {input_dir}")

    files = find_result_files(input_dir)
    if not files:
        raise FileNotFoundError(
            f"No files matching '{RESULT_PREFIX}*{RESULT_SUFFIX}' found under {input_dir}"
        )

    rows = []
    skipped = 0
    for path in files:
        try:
            row = parse_filename(path)
            row.update(parse_file_contents(path))
            row["result_file"] = str(path)
            rows.append(row)
        except (ValueError, OSError) as exc:
            skipped += 1
            print(f"[WARN] Skipping {path}: {exc}", file=sys.stderr)

    if not rows:
        raise RuntimeError("No valid result files could be parsed.")

    rows.sort(
        key=lambda r: (
            r["algorithm"],
            r["representation"],
            r["init_strategy"],
            r["instance"],
            r["seed"],
        )
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "obj_func",
        "instance",
        "pop_size",
        "n_gen",
        "algorithm",
        "alpha",
        "truncation",
        "representation",
        "init_strategy",
        "elitism",
        "seed",
        "best_sequence",
        "best_fitness",
        "best_generation",
        "time_seconds",
        "status",
        "METRIC_NED",
        "METRIC_DIST",
        "METRIC_BOLTZMANN",
        "result_file",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Parsed rows      : {len(rows)}")
    print(f"Skipped files    : {skipped}")
    print(f"Output CSV       : {output_path}")


if __name__ == "__main__":
    main()

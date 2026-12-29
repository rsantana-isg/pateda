#!/usr/bin/env python3
"""Aggregate results/pom_cycle1/<stage>/*.json into a table.
Usage: analyze_pom_cycle1.py STAGE   -> prints and writes results/pom_cycle1/<stage>_summary.csv
Success rate at budgets 10n/25n/50n/100n comes from `first_hit` (the runs are anytime)."""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

stage = sys.argv[1]
root = os.path.join(os.path.dirname(__file__), "..", "results", "pom_cycle1")
rows = [json.load(open(f)) for f in glob.glob(os.path.join(root, stage, "*.json"))]
df = pd.DataFrame(rows)
for b in (10, 25, 50, 100):
    df[f"succ{b}"] = df.success & (df.first_hit <= b * df.n)
df["fh_succ"] = df.first_hit.where(df.success)
df["cell"] = df.problem + "_n" + df.n.astype(str)
g = df.groupby(["cell", "tag"]).agg(
    runs=("seed", "count"), succ10=("succ10", "mean"), succ25=("succ25", "mean"),
    succ50=("succ50", "mean"), succ100=("succ100", "mean"),
    first_hit=("fh_succ", "median"), gap=("gap_ratio", "mean"),
    edge_rec=("edge_recall", "mean"), edge_prec=("edge_precision", "mean"),
    shX=("share_X", "mean"), shS=("share_S", "mean"), shP=("share_P", "mean"), shM=("share_M", "mean"),
    rho=("prequential_rho", "mean"), t=("time_s", "mean")).reset_index()
g.to_csv(os.path.join(root, f"{stage}_summary.csv"), index=False)
pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_colwidth", 80)
short = g.copy()
short["tag"] = short.tag.str.replace("pom-ALG.", "", regex=False).str.replace("p1-SD.", "", regex=False)
print(short.round(3).to_string(index=False))

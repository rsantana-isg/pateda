#!/usr/bin/env python3
"""Single POM run.  Usage:
    run_pom.py SEED TAG PROBLEM N CAP_MULT [OUT_DIR]
e.g. run_pom.py 1 pom-ALG.p1-W.boltz trap5 60 100 results/pom_cycle1
The budget is CAP_MULT*N evaluations.  Writes one JSON file named after all parameters
(skipped if it exists) and prints the configuration and the result summary."""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pateda.pom import build_pom, make_problem, parse_tag  # noqa: E402


def out_name(tag, problem, n, cap_mult, seed):
    return f"{tag}_{problem}_n{n}_b{cap_mult}_s{seed}.json"


def run_one(seed, tag, problem, n, cap_mult, out_dir=None, verbose=True):
    path = None
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        path = os.path.join(out_dir, out_name(tag, problem, n, cap_mult, seed))
        if os.path.exists(path):
            if verbose:
                print(f"exists, skipping: {path}")
            return json.load(open(path))
    parse_tag(tag)
    prob = make_problem(problem, n, seed)
    if verbose:
        print(f"Seed:             {seed}")
        print(f"Algorithm:        {tag}")
        print(f"Problem:          {problem}")
        print(f"Variables:        {n}")
        print(f"Evaluation cap:   {cap_mult * n} ({cap_mult} x n)")
        print(f"Optimum:          {prob.optimum}")
    opt = build_pom(tag, prob, cap_mult * n, seed)
    res = opt.run()
    res["cap_mult"] = cap_mult
    res["curve"] = [[int(a), float(b)] for a, b in opt.store.curve]
    if verbose:
        print(f"Best:             {res['best_f']} (found at eval {res['first_hit']}) success={res['success']}")
        print(f"Edges:            found={res['edges_found']} true={res['edges_true']} "
              f"recall={res['edge_recall']:.2f} precision={res['edge_precision']:.2f}")
        print(f"Tag shares:       X={res['share_X']:.2f} S={res['share_S']:.2f} "
              f"P={res['share_P']:.2f} M={res['share_M']:.2f} multi={res['share_multi']:.2f}")
    if path:
        json.dump(res, open(path, "w"))
    return res


if __name__ == "__main__":
    if len(sys.argv) < 6:
        print(__doc__)
        sys.exit(1)
    s, tg, pr, nn, cm = int(sys.argv[1]), sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
    run_one(s, tg, pr, nn, cm, sys.argv[6] if len(sys.argv) > 6 else None)

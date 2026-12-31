"""Before/after benchmark script for R1 (HBOA/DT/DG), R2 (MTED), and R3 (BN/chain/tree EDAs).

Compares accelerated paths against pure-Python fallbacks / pre-acceleration
references on fixed Trap-5 selected populations and reports seconds per
generation and speedup ratios.
"""
import time
import numpy as np

from bayes_nets import _native
from pateda.functions.discrete_binary.toy_functions import trap_n
from pateda.learning.hboa import LearnHBOA, LearnHBOALight
from pateda.learning.mixture_trees import LearnMixtureTrees
from pateda.sampling.mixture_trees import SampleMixtureTrees
from pateda.learning.ebna import LearnEBNA
from pateda.learning.boa import LearnBOA
from pateda.learning.lfda import LearnLFDA
from pateda.learning.bn_extra import LearnSARTRE, LearnBINOTEARS, LearnPCBN, LearnHSARTRE, LearnHBINOTEARS
from pateda.learning.mimic import LearnMIMIC
from pateda.learning.tree import LearnTreeModel
from pateda.learning.bmda import LearnBMDA
from pateda.learning.markov import LearnMarkovChain
from pateda.learning.mnfda import LearnMNFDA
from pateda.learning.dtsl import LearnDTSL
from pateda.learning.utils.conversions import find_acc_card, num_convert_card


def make_trap_selected(n_vars: int, pop_size: int = 200, sel_ratio: float = 0.5, seed: int = 42):
    rng = np.random.default_rng(seed)
    pop = rng.integers(0, 2, size=(pop_size, n_vars))
    for b in range(0, n_vars - 4, 5):
        m1 = rng.random(pop_size) < 0.35
        pop[m1, b:b + 5] = 1
        m0 = (~m1) & (rng.random(pop_size) < 0.35)
        pop[m0, b:b + 5] = 0
    fit = np.array([float(trap_n(row, 5)) for row in pop])
    idx = np.argsort(fit)[::-1][:int(pop_size * sel_ratio)]
    return pop[idx], fit[idx], np.full(n_vars, 2, dtype=int)


def _time_fn(fn, repeats=1):
    t0 = time.perf_counter()
    res = None
    for _ in range(repeats):
        res = fn()
    return (time.perf_counter() - t0) / repeats, res


def _ref_mted_em_time(n_vars=40, n_sel=100, k=5, em_iter=10):
    """Time the pre-acceleration per-row Python EM loop on the same trees."""
    pop, fit, card = make_trap_selected(n_vars, pop_size=n_sel * 2)
    learner = LearnMixtureTrees(n_components=k, weight_learning="uniform", random_seed=0)
    model = learner.learn(0, n_vars, card, pop, fit)

    def ref_lik(cliques, tables):
        ll = np.zeros(len(pop))
        for c in range(len(tables)):
            no, nn = int(cliques[c, 0]), int(cliques[c, 1])
            tab = tables[c]
            ov = cliques[c, 2:2 + no].astype(int) if no > 0 else np.array([], dtype=int)
            nv = cliques[c, 2 + no:2 + no + nn].astype(int)
            n_acc = find_acc_card(nn, card[nv]) if nn > 0 else None
            for s in range(len(pop)):
                row = pop[s]
                if no == 0:
                    idx = num_convert_card(row[nv], nn, n_acc)
                    prob = tab[idx] if idx < len(tab) else 1e-10
                else:
                    o_acc = find_acc_card(no, card[ov])
                    oi = num_convert_card(row[ov], no, o_acc)
                    ni = num_convert_card(row[nv], nn, n_acc)
                    prob = tab[oi, ni] if oi < tab.shape[0] and ni < tab.shape[1] else 1e-10
                ll[s] += np.log(max(prob, 1e-10))
        return np.exp(ll)

    t0 = time.perf_counter()
    w = np.ones(k) / k
    for _ in range(em_iter):
        resp = np.zeros((len(pop), k))
        for j in range(k):
            resp[:, j] = w[j] * ref_lik(model.structure[j], model.parameters["components"][j])
        resp /= np.maximum(resp.sum(axis=1, keepdims=True), 1e-10)
        w = resp.sum(axis=0) / len(pop)
    return time.perf_counter() - t0


def main():
    print(f"bayes_nets native enabled: {_native.HAVE_NATIVE}")
    print("\n=== R1: HBOA / DT / DG variants (n=30, N_sel=100, Trap-5) ===")
    pop30, fit30, card30 = make_trap_selected(30, pop_size=200)
    r1_specs = [
        ("HBOA (DG)", lambda: LearnHBOA(max_parents=6, local_structure="dg")),
        ("HBOA (DT)", lambda: LearnHBOA(max_parents=6, local_structure="dt")),
        ("HBOA_Light_A1 (DT)", lambda: LearnHBOALight(method="dt", local_structure="dt", max_parents=6, fast_local_scoring=True)),
        ("HBOA_Light_A2 (MI-10 DG)", lambda: LearnHBOALight(method="dg", candidate_parents="mi:10", max_parents=6)),
        ("HBOA_Light_A3 (fast DG)", lambda: LearnHBOALight(method="dg", fast_local_scoring=True, max_parents=6)),
        ("HBOA_Light_A4 (MDL+L32)", lambda: LearnHBOALight(method="dg", max_leaves=32, split_score="mdl", max_parents=6)),
        ("HBOA_Light_A5 (NDG)", lambda: LearnHBOALight(method="dg_ndg", max_parents=6)),
        ("HSARTRE", lambda: LearnHSARTRE(max_parents=6)),
        ("HBINOTEARS", lambda: LearnHBINOTEARS(max_parents=6)),
    ]
    print(f"  {'Variant':30s} {'After (s/gen)':>14s}")
    for name, mk in r1_specs:
        dt, _ = _time_fn(lambda m=mk: m().learn(0, 30, card30, pop30, fit30))
        print(f"  {name:30s} {dt:14.4f}")

    print("\n=== R2: Mixture-of-Trees (MTED, n=40, N_sel=100, K=5) ===")
    pop40, fit40, card40 = make_trap_selected(40, pop_size=200)
    ref_em = _ref_mted_em_time(40, 100, 5, 10)
    dt_em, m_em = _time_fn(lambda: LearnMixtureTrees(n_components=5, weight_learning="em", em_iterations=10, random_seed=0).learn(0, 40, card40, pop40, fit40), repeats=3)
    dt_em_pa, _ = _time_fn(lambda: LearnMixtureTrees(n_components=5, weight_learning="em", em_iterations=10, use_priors=True, use_adaptive=True, random_seed=0).learn(0, 40, card40, pop40, fit40), repeats=3)
    dt_fit, _ = _time_fn(lambda: LearnMixtureTrees(n_components=5, weight_learning="fitness_proportional", random_seed=0).learn(0, 40, card40, pop40, fit40), repeats=3)
    dt_samp, _ = _time_fn(lambda: SampleMixtureTrees(200).sample(40, m_em, card40, rng=np.random.default_rng(0)), repeats=5)
    print(f"  {'MTED EM (ref loop vs accel)':34s}: {ref_em:.4f} s -> {dt_em:.4f} s ({ref_em / dt_em:.1f}x)")
    print(f"  {'MTED EM+prior+adaptive':34s}: {dt_em_pa:.4f} s/gen")
    print(f"  {'MTED fitness_proportional':34s}: {dt_fit:.4f} s/gen")
    print(f"  {'MTED sample (N=200)':34s}: {dt_samp:.4f} s/gen")

    print("\n=== R3: Remaining BN, chain, tree EDAs (n=60, N_sel=100, Trap-5) ===")
    pop60, fit60, card60 = make_trap_selected(60, pop_size=200)
    r3_specs = [
        ("EBNA_BIC (greedy)", lambda: LearnEBNA(max_parents=3, score_metric="bic")),
        ("EBNA_K2", lambda: LearnEBNA(max_parents=3, score_metric="k2")),
        ("EBNA_K2+pen", lambda: LearnEBNA(max_parents=3, score_metric="k2_pen")),
        ("EBNA_PC", lambda: LearnEBNA(max_parents=3, score_metric="pc")),
        ("PCBN (stable_pc, k=3)", lambda: LearnPCBN(max_cond_set_size=3, max_parents=4)),
        ("BOA (k2, max_p=3)", lambda: LearnBOA(max_parents=3, score_metric="k2")),
        ("LFDA (bic, max_p=4)", lambda: LearnLFDA(max_parents=4, score="bic")),
        ("LFDA (bic_bits, max_p=4)", lambda: LearnLFDA(max_parents=4, score="bic_bits")),
        ("SARTRE", lambda: LearnSARTRE(max_parents=4)),
        ("BINOTEARS", lambda: LearnBINOTEARS(max_parents=4)),
        ("MIMIC", lambda: LearnMIMIC()),
        ("BMDA", lambda: LearnBMDA()),
        ("TreeEDA", lambda: LearnTreeModel()),
        ("MKEDA (k=2)", lambda: LearnMarkovChain(k=2)),
        ("MNFDA", lambda: LearnMNFDA()),
        ("DTSL", lambda: LearnDTSL(max_clique_size=5)),
    ]
    print(f"  {'Algorithm':30s} {'After (s/gen)':>14s}")
    for name, mk in r3_specs:
        dt, _ = _time_fn(lambda m=mk: m().learn(0, 60, card60, pop60, fit60))
        print(f"  {name:30s} {dt:14.4f}")

    # Warm-start EBNA_BIC gen 1
    l_ws = LearnEBNA(max_parents=3, score_metric="bic", warm_start=True)
    l_ws.learn(0, 60, card60, pop60, fit60)
    dt_ws, _ = _time_fn(lambda: l_ws.learn(1, 60, card60, pop60, fit60))
    print(f"  {'EBNA_BIC (warm_start gen1)':30s} {dt_ws:14.4f}")

    print("\n=== R3 large-n check (n=100..200, N_sel=100, Trap-5) ===")
    pop200, fit200, card200 = make_trap_selected(200, pop_size=200)
    for label, nc, mk in [
        ("MIMIC (n=200)", 200, lambda: LearnMIMIC()),
        ("BMDA (n=200)", 200, lambda: LearnBMDA()),
        ("TreeEDA (n=200)", 200, lambda: LearnTreeModel()),
        ("MKEDA k=2 (n=200)", 200, lambda: LearnMarkovChain(k=2)),
        ("MNFDA (n=200)", 200, lambda: LearnMNFDA()),
        ("SARTRE (n=100)", 100, lambda: LearnSARTRE(max_parents=4)),
    ]:
        dt, _ = _time_fn(lambda m=mk, n_=nc: m().learn(0, n_, card200[:n_], pop200[:, :n_], fit200))
        print(f"  {label:30s} {dt:14.4f}")


if __name__ == "__main__":
    main()

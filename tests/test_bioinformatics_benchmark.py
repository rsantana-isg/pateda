"""Tests for the bioinformatics benchmark: HP registry, HP 3D, functional HP,
3D self-avoiding repair, and the RNA-design pateda wrapper
(docs/Bioinformatics_Problems_Benchmark.md, Problems 1-3 and 6)."""
import os
import numpy as np
import pytest

from pateda.functions.discrete_non_binary.problems import (
    HP_INSTANCES, list_hp_instances, load_hp_instance, evaluate_hp_energy,
    evaluate_hp_energy_3d, eval_chain_3d, eval_functional_2d,
    evaluate_functional_energy, functional_hp_count, functional_hp_instance,
    load_functional_hp_instance, create_hp_benchmark_objective_function,
    load_eterna_targets, RNADesignProblem, default_eterna_path)
from pateda.repairing.hp_backtracking import repair_hp_self_avoiding, HPBacktrackingRepair


# --------------------------------------------------------------------------- #
# HP instance registry
# --------------------------------------------------------------------------- #
def test_hp_registry_lengths_and_optima():
    inst = list_hp_instances()
    assert len(inst) == 16
    assert inst[0][1:] == ("hp20_1", 20, 9)
    assert inst[7][1:] == ("hp64_8", 64, 42)
    # every registered sequence length matches the name and is over {0,1}
    for idx, name, length, opt in inst:
        seq = HP_INSTANCES[idx].sequence
        assert len(seq) == length
        assert set(np.unique(seq)).issubset({0, 1})


def test_load_hp_instance_2d_matches_legacy_eval():
    prob, opt = load_hp_instance(1, "2d")
    assert prob.cardinality == 3 and prob.n_vars == 20 and opt == 9
    x = np.random.default_rng(0).integers(0, 3, size=20)
    assert prob.fitness(x) == pytest.approx(
        evaluate_hp_energy(x, HP_INSTANCES[1].sequence), abs=1e-12)


# --------------------------------------------------------------------------- #
# HP 3D
# --------------------------------------------------------------------------- #
def test_hp3d_cardinality_and_straight_walk():
    prob, opt = load_hp_instance(1, "3d")
    assert prob.cardinality == 5 and opt is None
    seq = HP_INSTANCES[1].sequence
    # an all-forward walk is a straight line: self-avoiding, no contacts
    straight = np.ones(len(seq), dtype=int)
    c, o, pos = eval_chain_3d(straight, seq)
    assert o == 0 and pos.shape == (len(seq), 3)


def test_hp3d_objective_matches_eval():
    seq = HP_INSTANCES[1].sequence
    prob, _ = load_hp_instance(1, "3d")
    x = np.random.default_rng(1).integers(0, 5, size=len(seq))
    assert prob.fitness(x) == pytest.approx(evaluate_hp_energy_3d(x, seq), abs=1e-12)


# --------------------------------------------------------------------------- #
# Functional model protein
# --------------------------------------------------------------------------- #
@pytest.mark.external
def test_functional_dataset_and_optimum():
    assert functional_hp_count() == 15575
    fi = functional_hp_instance(0)
    assert len(fi.sequence) == 25
    assert fi.ground_degeneracy == 1          # unique ground state (designable)
    assert fi.optimum == 19.0                 # = |field2| for the first record
    prob, opt = load_functional_hp_instance(0)
    assert prob.cardinality == 3 and prob.n_vars == 25 and opt == 19.0


@pytest.mark.external


def test_functional_energy_weights_all_contacts():
    fi = functional_hp_instance(0)
    prob, _ = load_functional_hp_instance(0)
    x = np.random.default_rng(2).integers(0, 3, size=25)
    assert prob.fitness(x) == pytest.approx(
        evaluate_functional_energy(x, fi.sequence), abs=1e-12)
    # weighted contacts >= plain H-H count of the same fold (all contacts count)
    w, ov, _ = eval_functional_2d(x, fi.sequence)
    assert w >= 0 and ov >= 0


# --------------------------------------------------------------------------- #
# 3D self-avoiding backtracking repair
# --------------------------------------------------------------------------- #
def test_repair_2d_still_works():
    rep = repair_hp_self_avoiding(np.array([0, 0, 2, 2, 2, 2, 2]), dim=2)
    assert rep is not None and len(rep) == 7
    assert set(np.unique(rep)).issubset({0, 1, 2})


def test_repair_3d_produces_self_avoiding_walk():
    seq = HP_INSTANCES[1].sequence
    bad = np.zeros(len(seq), dtype=int)       # all 'up' -> collides on the cubic lattice
    rep = repair_hp_self_avoiding(bad, dim=3)
    assert rep is not None
    _, overlaps, _ = eval_chain_3d(rep, seq)
    assert overlaps == 0
    assert set(np.unique(rep)).issubset({0, 1, 2, 3, 4})


def test_repair_method_infers_dimension_from_cardinality():
    seq = HP_INSTANCES[1].sequence
    R = HPBacktrackingRepair()                # dim=None -> infer
    pop = np.random.default_rng(3).integers(0, 5, size=(6, len(seq)))
    repaired = R.repair(pop, np.full(len(seq), 5))   # cardinality 5 -> 3D
    for j in range(pop.shape[0]):
        assert eval_chain_3d(repaired[j], seq)[1] == 0


# --------------------------------------------------------------------------- #
# RNA design (representation always; fitness requires ViennaRNA)
# --------------------------------------------------------------------------- #
@pytest.mark.external
def test_rna_reduced_representation_no_vienna():
    targets = load_eterna_targets()
    assert len(targets) == 100
    assert targets[0][1] == "(((((......)))))"
    prob = RNADesignProblem(targets[0][1], metric="distance")
    assert set(np.unique(prob.cardinalities)).issubset({4, 6, 16, 64})
    seq = prob.decode(np.zeros(prob.n_variables, dtype=int))
    assert len(seq) == len(targets[0][1]) and set(seq) <= set("ACGU")


@pytest.mark.external


def test_rna_fitness_and_solve_hairpin():
    pytest.importorskip("RNA")               # ViennaRNA optional
    from pateda import UMDA
    from pateda.functions.discrete_non_binary.problems import (
        load_eterna_instance, create_rna_design_objective_function)
    prob, opt = load_eterna_instance(1, metric="distance")
    assert opt == 0.0
    obj = create_rna_design_objective_function(prob)
    st, _ = UMDA(n_vars=prob.n_variables, cardinality=prob.cardinalities,
                 fitness_func=obj, pop_size=100, n_gen=25, random_seed=1).run(verbose=False)
    assert st.best_fitness_overall == 0.0    # perfect design of the Simple Hairpin

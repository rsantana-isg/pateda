"""SamplePartialFDA batched over individuals vs its legacy per-individual loop (Phase 1b, §2.3).

The legacy loop is reproduced here as the reference.  The batched sampler must give the same
*distribution* (random streams differ) for every template pattern -- all variables free, some
fixed, multi-variable cliques with and without overlap -- keep fixed values untouched, and fail the
same way on a mis-ordered model.
"""
import itertools

import numpy as np
import pytest

from pateda.core.models import FactorizedModel
from pateda.learning.utils.conversions import find_acc_card, index_convert_card, num_convert_card
from pateda.sampling.partial import SamplePartialFDA


def legacy_partial_fda(cliques, tables, cardinality, templates, rng):
    """The per-individual loop that SamplePartialFDA used before it was batched."""
    n_samples, n_vars = templates.shape
    new_pop = np.full((n_samples, n_vars), -1, dtype=int)
    fixed = ~np.isnan(templates)
    new_pop[fixed] = templates[fixed].astype(int)
    for c in range(cliques.shape[0]):
        n_overlap, n_new = int(cliques[c, 0]), int(cliques[c, 1])
        overlap_vars = cliques[c, 2:2 + n_overlap].astype(int) if n_overlap else np.array([], dtype=int)
        new_vars = cliques[c, 2 + n_overlap:2 + n_overlap + n_new].astype(int)
        table = tables[c]
        new_card = cardinality[new_vars]
        new_acc = find_acc_card(n_new, new_card)
        ov_acc = find_acc_card(n_overlap, cardinality[overlap_vars]) if n_overlap else np.array([], dtype=int)
        for j in range(n_samples):
            nanp = new_pop[j, new_vars] == -1
            if not nanp.any():
                continue
            if n_overlap:
                ov = new_pop[j, overlap_vars]
                if (ov == -1).any():
                    continue
                joint = table[num_convert_card(ov, n_overlap, ov_acc), :].copy()
            else:
                joint = table.ravel().copy()
            if nanp.all():
                p = joint / joint.sum() if joint.sum() > 0 else np.ones(len(joint)) / len(joint)
                idx = min(int(np.searchsorted(np.cumsum(p), rng.random())), len(p) - 1)
                new_pop[j, new_vars] = index_convert_card(idx, n_new, new_acc)
            else:
                tensor = joint.reshape(tuple(new_card), order="F")
                sl = [slice(None)] * n_new
                for pos in np.where(~nanp)[0]:
                    sl[pos] = int(new_pop[j, new_vars[pos]])
                marg = tensor[tuple(sl)].ravel(order="F")
                marg = marg / marg.sum() if marg.sum() > 0 else np.ones(len(marg)) / len(marg)
                idx = min(int(np.searchsorted(np.cumsum(marg), rng.random())), len(marg) - 1)
                nv = new_vars[nanp]
                new_pop[j, nv] = index_convert_card(idx, len(nv), find_acc_card(len(nv), cardinality[nv]))
    return new_pop


def _model(seed=0):
    """5 variables, cardinalities (2, 3, 2, 2, 3); cliques: root pair, overlap->pair, overlap->single."""
    rng = np.random.default_rng(seed)
    card = np.array([2, 3, 2, 2, 3])
    cliques = np.array([[0, 2, 0, 1, 0],       # {0,1} root (6 cells)
                        [1, 2, 1, 2, 3],       # 1 -> {2,3}  (3 x 4)
                        [1, 1, 3, 4, 0]])      # 3 -> {4}    (2 x 3)
    def rows(shape):
        t = rng.random(shape) + 0.05
        return t / t.sum(axis=-1, keepdims=True)
    tables = [rows((1, 6)), rows((3, 4)), rows((2, 3))]
    return cliques, tables, card


def _empirical(pop, card, cols):
    stride = np.cumprod([1] + [int(card[c]) for c in cols[:-1]])
    code = (pop[:, cols] * stride).sum(axis=1)
    size = int(np.prod([card[c] for c in cols]))
    return np.bincount(code, minlength=size) / len(pop)


def _tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def _sample(cliques, tables, card, templates, seed):
    model = FactorizedModel(structure=cliques, parameters=tables)
    s = SamplePartialFDA(n_samples=len(templates))
    return s.sample(len(card), model, card, aux_pop=templates, rng=np.random.default_rng(seed))


PATTERNS = {
    "all_free": [],
    "root_var_fixed": [0],
    "overlap_fixed": [1],
    "one_of_pair_fixed": [2],
    "leaf_fixed": [4],
    "mixed": [0, 3],
    "all_fixed": [0, 1, 2, 3, 4],
}


@pytest.mark.parametrize("name", list(PATTERNS))
def test_same_distribution_as_the_legacy_loop(name):
    cliques, tables, card = _model()
    N = 30000
    base = np.random.default_rng(1).integers(0, card, (N, 5)).astype(float)
    templates = np.full((N, 5), np.nan)
    for v in PATTERNS[name]:
        templates[:, v] = base[:, v]
    new = _sample(cliques, tables, card, templates, 2)
    old = legacy_partial_fda(cliques, tables, card, templates, np.random.default_rng(3))
    for v in PATTERNS[name]:                                  # fixed values are never touched
        assert np.array_equal(new[:, v], templates[:, v].astype(int))
    assert new.min() >= 0 and (new < card[None, :]).all()
    free = [v for v in range(5) if v not in PATTERNS[name]]
    if free:
        # joint law of the free variables, conditioned on nothing (templates are iid uniform)
        assert _tv(_empirical(new, card, free), _empirical(old, card, free)) < 0.03


def test_conditional_given_fixed_values_matches_the_table_restriction():
    """Fixing variable 2 of the pair {2,3}: 3 must follow p(3 | 2, parent) restricted to the cell."""
    cliques, tables, card = _model(seed=4)
    N = 40000
    templates = np.full((N, 5), np.nan)
    templates[:, 1] = 2                                       # overlap value fixed
    templates[:, 2] = 1                                       # one new variable of clique 1 fixed
    new = _sample(cliques, tables, card, templates, 5)
    # clique 1 table row for overlap (var 1) = 2, restricted to x2 = 1: cells (x2=1, x3=0/1)
    row = tables[1][2]                                        # index = x2 + 2*x3 (first variable fastest)
    p = np.array([row[1 + 2 * 0], row[1 + 2 * 1]])
    p = p / p.sum()
    emp = np.bincount(new[:, 3], minlength=2) / N
    assert abs(emp[1] - p[1]) < 0.01


def test_shapes_validation_and_ordering_errors_are_preserved():
    cliques, tables, card = _model()
    model = FactorizedModel(structure=cliques, parameters=tables)
    s = SamplePartialFDA(n_samples=7)
    assert s.sample(5, model, card, rng=np.random.default_rng(0)).shape == (7, 5)        # no template
    assert s.sample(5, model, card, aux_pop=np.array([0, np.nan, np.nan, np.nan, np.nan]),
                    rng=np.random.default_rng(0)).shape == (7, 5)                         # one template
    with pytest.raises(ValueError):
        s.sample(5, model, card, aux_pop=np.zeros((3, 5)), rng=np.random.default_rng(0))
    with pytest.raises(TypeError):
        s.sample(5, "not a model", card, rng=np.random.default_rng(0))
    # a clique whose overlap is produced *later* leaves variables unassigned -> RuntimeError
    bad = np.array([[1, 1, 3, 4, 0], [0, 2, 0, 1, 0], [1, 2, 1, 2, 3]])
    bad_tables = [tables[2], tables[0], tables[1]]
    with pytest.raises(RuntimeError):
        SamplePartialFDA(n_samples=5).sample(5, FactorizedModel(structure=bad, parameters=bad_tables), card,
                                             rng=np.random.default_rng(0))


def test_matches_full_sampling_when_nothing_is_fixed():
    from pateda.sampling.fda import SampleFDA
    cliques, tables, card = _model(seed=6)
    model = FactorizedModel(structure=cliques, parameters=tables)
    N = 30000
    a = SamplePartialFDA(n_samples=N).sample(5, model, card, rng=np.random.default_rng(1))
    b = SampleFDA(n_samples=N).sample(5, model, card, rng=np.random.default_rng(2))
    cols = [0, 1, 2, 3, 4]
    assert _tv(_empirical(a, card, cols), _empirical(b, card, cols)) < 0.05


def test_speed_is_much_better_than_the_legacy_loop():
    import time
    cliques, tables, card = _model()
    templates = np.full((2000, 5), np.nan)
    t0 = time.perf_counter()
    _sample(cliques, tables, card, templates, 1)
    t_new = time.perf_counter() - t0
    t0 = time.perf_counter()
    legacy_partial_fda(cliques, tables, card, templates, np.random.default_rng(1))
    t_old = time.perf_counter() - t0
    assert t_new < t_old


def test_zero_mass_fallback_out_of_range_and_rounding_edge():
    cliques = np.array([[0, 2, 0, 1]])
    # Mass only when x0 == 0; zero mass when x0 == 1 -> uniform over (1, 0) and (1, 1)
    tables = [np.array([[0.3, 0.0, 0.7, 0.0]])]
    card = np.array([2, 2])
    model = FactorizedModel(structure=cliques, parameters=tables)
    tpl = np.tile(np.array([1.0, np.nan]), (20000, 1))
    out = SamplePartialFDA(20000).sample(2, model, card, aux_pop=tpl, rng=np.random.default_rng(0))
    assert (out[:, 0] == 1).all()
    assert abs(out[:, 1].mean() - 0.5) < 0.02

    # Out-of-range fixed template value must raise ValueError instead of silent NaN
    with pytest.raises(ValueError):
        SamplePartialFDA(1).sample(2, model, card, aux_pop=np.array([[5.0, np.nan]]),
                                   rng=np.random.default_rng(0))

    # Trailing zero-weight cell must never be selected even if rng.random() is near 1.0
    # and cumsum(W / tot)[-1] rounds slightly below 1.0 (e.g. [0.1, 0.2, 0.3, 0.0])
    tables_r = [np.array([[0.1, 0.2, 0.3, 0.0]])]
    model_r = FactorizedModel(structure=cliques, parameters=tables_r)

    class _EdgeRng:
        def random(self, size):
            return np.full(size, np.nextafter(1.0, 0.0))

    out_r = SamplePartialFDA(5).sample(2, model_r, card, aux_pop=np.full((5, 2), np.nan), rng=_EdgeRng())
    # Cell 3 is (x0=1, x1=1), which has 0.0 probability and must never be drawn
    assert not np.any((out_r[:, 0] == 1) & (out_r[:, 1] == 1))

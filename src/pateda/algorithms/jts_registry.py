"""Canonical learner registry of the JTS family.

``CANONICAL[name] = (mode, kwargs)`` where ``mode`` is the substring-dispatched mode of
:class:`~pateda.learning.scaffold_variants.LearnScaffoldAdaptive` and ``kwargs`` are
extra :class:`~pateda.learning.jts_learner.LearnScaffoldJTS` options.  ``probe_factor``
(if present) means ``active_probe_budget = probe_factor * n_vars``.

``ALIASES`` maps legacy ``jt_scaffold_*`` names to the canonical learner they are
(proven or by construction) equivalent to.  Aliases resolve with a warning; the legacy
classes stay importable and unchanged.  Entries are filled from
``results/pbo_jts_phase0/duplicate_audit.csv`` (``scripts/audit_jt_duplicate_variants.py``).
"""
import warnings

CANONICAL = {
    "direct": ("direct", {}),
    "sparse_gtest": ("sparse_gtest", {}),
    "nmi": ("nmi", {}),
    "nmi_gtest": ("nmi_gtest", {}),
    "accumbp": ("accumbp", {}),
    "accumbp_gtest": ("accumbp_gtest", {}),
    "accumnmi_gtest": ("accumnmi_gtest", {}),
    "diag_clean": ("diag_clean", {}),
    "rand": ("rand", {"random_scaffold": True}),
    # Post-selection candidate screening (docs/trap5_jt_screening_study.pdf, Sec. 5.2):
    # scr_<screener>_<form>; form "graph" = Direct Scaffold Graph, "ktree" = Screened k-Tree.
    "scr_rand_graph": ("direct", {"screening": "random", "screen_form": "graph"}),
    "scr_gtest_graph": ("direct", {"screening": "gtest", "screen_form": "graph"}),
    "scr_minlink_graph": ("direct", {"screening": "minlink", "screen_form": "graph"}),
    "scr_rand_ktree": ("direct", {"screening": "random", "screen_form": "ktree"}),
    "scr_gtest_ktree": ("direct", {"screening": "gtest", "screen_form": "ktree"}),
    "scr_minlink_ktree": ("direct", {"screening": "minlink", "screen_form": "ktree"}),
    # Overlapping Affinity Propagation candidate extractors (learning/overlapping_ap.py):
    # apsoft = Algorithm 1 (softmax-fuzzy), apmargin = Algorithm 2, apknn = Algorithm 3.
    "scr_apsoft_graph": ("direct", {"screening": "ap_softmax", "screen_form": "graph"}),
    "scr_apmargin_graph": ("direct", {"screening": "ap_margin", "screen_form": "graph"}),
    "scr_apknn_graph": ("direct", {"screening": "ap_knn", "screen_form": "graph"}),
    "scr_apsoft_ktree": ("direct", {"screening": "ap_softmax", "screen_form": "ktree"}),
    "scr_apmargin_ktree": ("direct", {"screening": "ap_margin", "screen_form": "ktree"}),
    "scr_apknn_ktree": ("direct", {"screening": "ap_knn", "screen_form": "ktree"}),
    "fb_direct": ("mpc_feedback", {}),
    "fb_sparse_gtest": ("sparse_gtest_mpc_feedback", {}),
    "fb_accumbp_gtest": ("accumbp_gtest_mpc_feedback", {}),
    # Kept for tests only; excluded from every experiment grid: the probe budget (2n in total)
    # is spent in generation 0, before any MPC exists, so wiring changes nothing (audit 2026-10-06).
    "probe_mpc": ("mpc_probe", {"probe_factor": 2}),
    # MN-EDA (Kikuchi) variant: not a scaffold learner; build_jts dispatches on this name to
    # algorithms/jts_kikuchi.py (the entry only makes the tag valid).
    "kikuchi": ("direct", {}),
    # TriModel ensemble variant: build_jts dispatches on this name to algorithms/jts_tri_model.py
    "tri_model": ("direct", {}),
    # TriScaffold multi-temperature variant: build_jts dispatches on this name to algorithms/jts_tri_scaffold.py
    "tri_scaffold": ("direct", {}),
}

# Screened scaffolds with MPC feedback: the scaffold is frozen while the MPC fitness keeps
# improving and refreshed after >= 2 stagnant generations (mode "mpc_feedback").
for _name in [n for n in list(CANONICAL) if n.startswith("scr_")]:
    CANONICAL[_name + "_fb"] = ("mpc_feedback", dict(CANONICAL[_name][1]))

# Restricted-greedy-fit flavour: the same six screened scaffolds, but the BN structure is
# searched (BIC, bayes_nets.fit) inside the screened scaffold instead of taken from it.
for _name in [n for n in list(CANONICAL) if n.startswith("scr_")]:
    _mode, _kw = CANONICAL[_name]
    CANONICAL[_name + "_bic"] = (_mode, {**_kw, "fit_method": "bic"})

ALIASES = {
    "jt_scaffold_direct": "direct",
    "jt_scaffold_sparse_gtest": "sparse_gtest",
    "jt_scaffold_nmi": "nmi",
    "jt_scaffold_nmi_gtest": "nmi_gtest",
    "jt_scaffold_accumbp": "accumbp",
    "jt_scaffold_accumbp_gtest": "accumbp_gtest",
    "jt_scaffold_accumnmi_gtest": "accumnmi_gtest",
    # diag_clean: legacy class kept importable, but the canonical one is the counted redesign.
    "jt_scaffold_diag_clean": "diag_clean",
    # identical call sequence to `direct` in S0 and S1 (mpc_feedback is inert in the legacy code)
    "jt_scaffold_mpc_feedback": "direct",
}

# Audit 2026-10-06 (results/pbo_jts_phase0/duplicate_equivalence_S{0,1}.txt, n=32 pop=320 15 gens,
# f1/7/19/24 x seeds 1-3): legacy active_probe_dyn == mpc_probe (S0 and S1); mpc_clique_gom ==
# sparse_gtest in S0 only (differs in S1: MPC-wrapper quirk); lt, flt, epoch, omnibus,
# mpc_diagnosed_accumbp, accumbp_probe, active_probe are distinct but excluded from the grids.
# The wired fb_* learners differ from their non-feedback bases in S1 and are identical in S0
# (no MPC there), as expected.

LEARNERS_NEEDING_ASCENT = {"diag_clean"}


def resolve_learner(name: str) -> str:
    """Return the canonical learner name for ``name`` (warning on aliases)."""
    key = name.strip().lower()
    if key in CANONICAL:
        return key
    if key in ALIASES:
        warnings.warn(f"learner alias {name!r} -> {ALIASES[key]!r}", stacklevel=2)
        return ALIASES[key]
    raise ValueError(f"unknown learner {name!r}; canonical: {sorted(CANONICAL)}")

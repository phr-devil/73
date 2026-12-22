"""pytest wrappers around the five acceptance suites.

Each suite returns a plain dict (``ok`` / ``checks`` / ``metrics``), so the same
code backs both ``run_acceptance.py`` and this file -- there is no second
implementation to drift out of sync.
"""

from gcglobal.acceptance import (
    acceptance_constant_cylinder,
    acceptance_negative_cycle,
    acceptance_oblique_bend,
    benchmark_scaling,
    compare_schemes,
)


def test_oblique_nonuniform_bend_covers_truth():
    """37 deg oblique, non-uniform, M=12 -- unique C with *no* alignment option."""
    r = acceptance_oblique_bend()
    assert r["ok"], r["failures"]
    assert r["checks"]["C_single_component_without_alignment"]
    assert r["metrics"]["audit"]["covered"] == r["metrics"]["M"] ** 2
    assert r["metrics"]["C_components"] == 1


def test_constant_cylinder_reports_two_honest_components():
    r = acceptance_constant_cylinder()
    assert r["ok"], r["failures"]
    m = r["metrics"]
    assert len(m["components"]) == 2
    assert m["components"][0][0] <= m["q_B"] <= m["components"][0][1]
    assert m["components"][1][0] <= m["q_A"] <= m["components"][1][1]
    assert m["separation"] > 0.9 * m["branch_gap"] - 2e-3


def test_scaling_benchmark_is_millisecond_core_and_quartic_reference():
    r = benchmark_scaling(repeats=1, Ms=(4, 8, 12, 16))
    assert r["ok"], r["checks"]
    assert r["exponents"]["bellman_ford"] is not None


def test_negative_cycle_degrades_gracefully():
    r = acceptance_negative_cycle()
    assert r["ok"], r["failures"]
    assert r["metrics"]["abstain"]["status"] == "MODEL_FALSIFIED"
    assert r["metrics"]["relax"]["status"] == "MODEL_FALSIFIED"
    # the isotropic control must NOT be falsified: the model refuses
    # non-integrability, not large curvature
    assert r["metrics"]["control"]["status"] == "CERTIFIED"


def test_scheme_A_vs_B_comparison():
    r = compare_schemes()
    assert r["ok"], r["failures"]
    assert r["checks"]["both_certified"] and r["checks"]["both_single_component"]
    assert r["checks"]["B_budget_tighter"]
    assert r["checks"]["C_width_same"]
    assert r["ratio"]["w_mean_A_over_B"] > 1.5

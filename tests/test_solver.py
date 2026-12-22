"""End-to-end tests through :class:`GCSolver` for all three C-space outcomes.

There is no branch-selection option any more: which spectral branch carries the
amplitude is decided by the C-space intersection of module 3, never by a
declared reference axis.  Every option below is either physical
(``delta_tot``, ``policy``) or an a-priori regularity modulus (``c2`` / ``c3``)
coming from :func:`gcglobal.calibrate` on a **clean** frame.
"""

from __future__ import annotations

import numpy as np
import pytest

from gcglobal import (
    GCSolver,
    NegativeCycleError,
    SolveOptions,
    TensorField,
    add_codazzi_null,
    calibrate,
    inject_defect,
    make_cylinder,
    make_scenario,
    verify,
)

M = 8
DELTA = 3e-4


def _base():
    return make_scenario(M=M, delta_tot=DELTA, seed=3)


def _clean_moduli() -> dict:
    """Calibrate on a clean frame -- never on the frame under test.

    A non-integrable patch inflates its own truncation proxy, which would widen
    every budget and let the defect absorb itself; that is exactly how a solver
    stops being falsifiable.
    """
    return calibrate(_base().field)


def _opt(scn, moduli=None, **kw):
    cal = _clean_moduli() if moduli is None else moduli
    base = dict(
        delta_tot=scn.delta_tot,
        kernel=scn.G0,
        coordinates=(scn.X, scn.Y),
        c2=cal["c2"],
        c3=cal["c3"],
    )
    base.update(kw)
    return SolveOptions(**base)


# ---------------------------------------------------------------- SINGLE_COMPONENT
def test_clean_field_is_certified_with_a_single_component():
    scn = _base()
    res = GCSolver(scn.fresh_field(), _opt(scn)).solve()

    assert res.status == "CERTIFIED"
    assert res.c_status == "SINGLE_COMPONENT"
    assert len(res.c_set) == 1
    assert not res.abstained_nodes

    c = res.c_interval()
    assert c[0] <= float(scn.q_true[0]) <= c[1]
    assert verify(scn, res)["ok"]


def test_single_component_needs_no_alignment_assumption():
    """The removed ``'aligned'`` heuristic is replaced by the intersection.

    Both spectral branches are genuinely 2-D heterogeneous here (``iso`` and
    ``dev`` both vary), so a per-branch transport formula would have kept both
    alive and forced an axis guess.  The single component-level drift keeps only
    the branch whose spatial variation matches the drift integral.
    """
    scn = _base()
    res = GCSolver(scn.fresh_field(), _opt(scn)).solve()

    assert "branch_selection" not in SolveOptions.__dataclass_fields__
    assert "branch_alignment" not in res.diagnostics
    assert res.diagnostics["c_components"] == 1
    assert res.diagnostics["n_branch_intervals"] >= M * M  # both branches offered
    # ... and yet exactly one survives
    assert res.c_status == "SINGLE_COMPONENT"


# ---------------------------------------------------- AMBIGUOUS_BRANCHES
def test_constant_cylinder_is_honestly_ambiguous():
    """Constant curvature: both branches are spatially constant, both survive.

    The honest output is two *separate* components, one around each spectral
    value -- not a guess at which one is the model object.
    """
    scn = make_cylinder(M=M, delta_tot=DELTA)
    res = GCSolver(scn.fresh_field(), _opt(scn)).solve()

    assert res.status == "AMBIGUOUS_BRANCHES"
    assert res.c_status == "AMBIGUOUS_BRANCHES"
    comps = res.c_components()
    assert len(comps) == 2

    q_a = float(scn.meta["q_A"])
    q_b = float(scn.meta["q_B"])
    assert comps[0][0] <= q_b <= comps[0][1]  # low component holds q_B
    assert comps[1][0] <= q_a <= comps[1][1]  # high component holds q_A
    assert comps[0][1] < comps[1][0]  # exactly separated, no overlap
    assert comps[1][0] - comps[0][1] > 0.28

    # each component is the data interval itself: 2 * delta wide
    for lo, hi in comps:
        assert hi - lo <= 2.0 * DELTA * (1.0 + 1e-6)


def test_ambiguous_envelopes_still_cover_the_truth():
    scn = make_cylinder(M=M, delta_tot=DELTA)
    res = GCSolver(scn.fresh_field(), _opt(scn)).solve()
    audit = verify(scn, res, check_force=False)
    assert audit["covered"] == audit["n_certified"] == M * M


# ------------------------------------------------------------ INFEASIBLE
def test_spectrally_impossible_field_is_infeasible_not_guessed():
    """A Codazzi-null perturbation moves the spectrum, not the drift.

    Every edge budget is bit-for-bit unchanged (so no negative cycle can exist),
    yet no single constant explains the shifted eigenvalues.  The honest answer
    is ``INFEASIBLE`` plus a located culprit -- never a silent branch flip.
    """
    base = _base()
    scn = add_codazzi_null(base, amplitude=0.25)
    res = GCSolver(scn.fresh_field(), _opt(scn)).solve()

    assert res.status == "INFEASIBLE"
    assert res.c_status == "INFEASIBLE"
    assert res.diagnostics["conflict_node"] is not None
    assert len(res.c_set) == 0
    assert not res.falsified  # no cycle was needed to reach the verdict


# ------------------------------------------------------- negative cycles
def test_raise_policy_surfaces_the_cycle():
    base = _base()
    scn = inject_defect(base, center=(0.92, 0.92), radius=0.15, amp=2.2, rot_deg=70.0)
    with pytest.raises(NegativeCycleError) as ei:
        GCSolver(scn.fresh_field(), _opt(scn, policy="raise")).solve()
    assert ei.value.cycle.weight < 0


def test_abstain_policy_falsifies_and_localises():
    base = _base()
    scn = inject_defect(base, center=(0.92, 0.92), radius=0.15, amp=2.2, rot_deg=70.0)
    res = GCSolver(scn.fresh_field(), _opt(scn, policy="abstain")).solve()

    assert res.status == "MODEL_FALSIFIED"
    assert res.falsified
    # the cut is local: the healthy bulk survives, the corner is abstained
    assert 0 < len(res.abstained_nodes) < M * M
    rows = [u // M for u in res.abstained_nodes]
    cols = [u % M for u in res.abstained_nodes]
    assert min(rows) >= M // 2 and min(cols) >= M // 2  # corner defect only


def test_isotropic_defect_is_not_falsified():
    """The control: large but *integrable* curvature must pass.

    ``iso * I`` always contributes a gradient, so the patch stays exactly
    Codazzi.  Falsifying it would mean the model rejects big curvature, not
    non-integrability.
    """
    base = _base()
    scn = inject_defect(base, mode="isotropic", center=(0.92, 0.92), radius=0.15, amp=2.0)
    res = GCSolver(scn.fresh_field(), _opt(scn)).solve()

    assert res.status == "CERTIFIED"
    assert res.c_status == "SINGLE_COMPONENT"
    assert not res.falsified
    assert not res.abstained_nodes


# -------------------------------------------------------- module-1 corners
def test_zero_branch_is_kept_and_clipped_at_zero():
    """An eigenvalue inside the pad around 0 survives, clipped to [0, delta]."""
    n = 4
    f = TensorField(
        np.full((n, n), 2.0),
        np.zeros((n, n)),
        np.zeros((n, n)),
        delta_tot=1e-3,
    )
    row = f.q_sets()[0]
    assert len(row) == 2
    assert row[0][0] == 0
    assert float(row[0][1]) <= 1e-3 + 1e-9


def test_strictly_negative_branch_is_dropped():
    n = 4
    f = TensorField(
        np.full((n, n), 2.0),
        np.zeros((n, n)),
        np.full((n, n), -1.0),
        delta_tot=1e-3,
    )
    row = f.q_sets()[0]
    # the -1 branch never reaches the non-negative axis -> not offered at all
    assert len(row) == 1
    assert float(row[0][0]) > 1.9
    assert f.gate.ok


def test_projected_branch_of_a_compressed_node_still_passes_the_gate():
    """``lam_1 < 0 < lam_2`` must not trip the exact gate.

    Regression for the enclosure/projection ordering.  The gate verifies that the
    *outward bracket* encloses ``lam_k``; truncating that bracket at ``0`` cannot
    lose a non-negative eigenvalue, so the projection is sound without a second
    gate.  Gating *after* the clamp would instead demand an eigenvalue inside
    ``[0, hi_1]``, which a negative ``lam_1`` cannot supply -- the failure mode
    that real shell increments (compression on ~63 of 64 nodes) expose and that a
    non-negative synthetic field can never reach.
    """
    n = 4
    lam1, lam2, delta = -3e-4, 5e-4, 1e-3
    f = TensorField(
        np.full((n, n), lam1), np.zeros((n, n)), np.full((n, n), lam2), delta_tot=delta
    )
    assert f.gate.ok
    assert f.gate.n_failed == 0
    assert f.gate.n_merged_failed == 0
    # the widening margin is measured on the raw bracket, so it stays positive
    assert f.gate.min_pad_margin > 0.0
    row = f.q_sets()[0]
    # lam_2 - lam_1 = 8e-4 <= 2 delta -> the two clamped brackets merge
    assert len(row) == 1
    assert float(row[0][0]) == 0.0
    assert float(row[0][1]) >= lam2 + 0.5 * delta


def test_projected_q_tot_covers_the_amplitude_of_a_rank_one_field():
    """Soundness of the projection: ``q = max(0, lam_2)`` stays inside ``Q_tot``."""
    rng = np.random.default_rng(7)
    n = 6
    theta = rng.uniform(-np.pi / 2, np.pi / 2, size=(n, n))
    lam2 = rng.uniform(0.0, 4e-3, size=(n, n))
    lam1 = -rng.uniform(0.0, 2e-4, size=(n, n))
    delta = 1e-4
    f = TensorField.from_principal(lam1, lam2, theta, delta_tot=delta)
    assert f.gate.ok
    q_true = np.clip(lam2, 0.0, None).ravel()
    tol = 1e-18
    for row, q in zip(f.q_sets(), q_true):
        assert any(float(lo) - tol <= q <= float(hi) + tol for lo, hi in row), (q, row)

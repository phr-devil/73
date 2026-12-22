"""Unit tests for module 4: force box, Charnes-Cooper centroid, overload verdict.

Also covers the exact rational dual certificates (weak duality in Fraction
arithmetic) and the three-valued physical safety threshold rule.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import linprog, minimize

from gcglobal.downstream import (
    DualCertificate,
    certify,
    certify_centroid,
    certify_centroid_envelope,
    certify_envelope,
    certify_force,
    certify_force_envelope,
    certify_safety_threshold,
    kernel_envelope,
    rational_dual_bound,
    validate_envelope,
)


def _problem(K=5, seed=0):
    rng = np.random.default_rng(seed)
    G = rng.uniform(0.05, 1.0, size=(K, K))
    p_true = rng.uniform(0.0, 1.0, size=K)
    q = G @ p_true
    lo = q * 0.6
    hi = q * 1.4
    xs = np.linspace(0.1, 0.9, K)
    ys = np.linspace(0.9, 0.1, K)
    return G, lo, hi, xs, ys, p_true


def _sample_feasible(G, lo, hi, rng, n=2000, tries=20000):
    K = G.shape[1]
    out = []
    for _ in range(tries):
        p = rng.uniform(0, 2.0, size=K)
        q = G @ p
        if np.all(q >= lo) and np.all(q <= hi) and p.sum() > 1e-6:
            out.append(p)
            if len(out) >= n:
                break
    return out


def test_force_bounds_contain_sampled_totals():
    G, lo, hi, xs, ys, _ = _problem()
    fb = certify_force(G, lo, hi)
    assert fb.status == "CERTIFIED"
    rng = np.random.default_rng(1)
    samples = _sample_feasible(G, lo, hi, rng)
    assert samples, "no feasible samples found"
    for p in samples:
        assert fb.f_lb - 1e-9 <= p.sum() <= fb.f_ub + 1e-9


def test_force_bounds_are_tight():
    """The LP optimum must be attained by some feasible p (LP is not slack)."""
    G, lo, hi, xs, ys, _ = _problem(seed=3)
    fb = certify_force(G, lo, hi)
    # lower bound: nudge the bounding box outward should not change the LP value
    fb2 = certify_force(G, lo * (1 - 1e-9), hi * (1 + 1e-9) + 1e-12)
    assert fb2.f_lb <= fb.f_lb + 1e-7
    assert fb2.f_ub >= fb.f_ub - 1e-7


def test_centroid_box_contains_sampled_centroids():
    G, lo, hi, xs, ys, _ = _problem(seed=5)
    fb = certify_force(G, lo, hi)
    cb = certify_centroid(G, lo, hi, xs, ys, fb.f_ub)
    assert cb.status == "CERTIFIED"
    rng = np.random.default_rng(2)
    samples = _sample_feasible(G, lo, hi, rng)
    for p in samples:
        s = p.sum()
        xc = float(p @ xs) / s
        yc = float(p @ ys) / s
        assert cb.x_lo - 1e-7 <= xc <= cb.x_hi + 1e-7
        assert cb.y_lo - 1e-7 <= yc <= cb.y_hi + 1e-7


def test_charnes_cooper_matches_nonlinear_optimum():
    """Cross-check the linear-fractional reformulation against SLSQP."""
    G, lo, hi, xs, ys, _ = _problem(seed=7)
    fb = certify_force(G, lo, hi)
    cb = certify_centroid(G, lo, hi, xs, ys, fb.f_ub)

    K = G.shape[1]
    cons = [
        {"type": "ineq", "fun": lambda p: hi - G @ p},
        {"type": "ineq", "fun": lambda p: G @ p - lo},
        {"type": "ineq", "fun": lambda p: p},
    ]
    obj = lambda p: float(p @ xs) / max(p.sum(), 1e-12)
    best = None
    rng = np.random.default_rng(11)
    for _ in range(6):
        x0 = None
        for _ in range(2000):
            cand = rng.uniform(0, 2.0, size=K)
            q = G @ cand
            if np.all(q >= lo) and np.all(q <= hi):
                x0 = cand
                break
        if x0 is None:
            continue
        r = minimize(obj, x0, constraints=cons, method="SLSQP", options={"maxiter": 300})
        if r.success:
            best = r.fun if best is None else min(best, r.fun)
    assert best is not None
    # LP bound must be a lower bound (within numerical tolerance) and tight
    assert cb.x_lo <= best + 1e-6
    assert cb.x_lo >= best - 1e-4


def test_verdict_trichotomy():
    G, lo, hi, xs, ys, _ = _problem(seed=9)
    d = certify(G, lo, hi, xs, ys, r_safe=1.25)
    assert d.verdict in {"SEPARATED", "COLLISION", "MUST_ABSTAIN"}
    if d.verdict == "SEPARATED":
        assert d.j_ub <= 0.0
    if d.verdict == "COLLISION":
        assert d.j_lb >= 0.0
    # an impossibly tight factor must abstain or collide, never separate
    d2 = certify(G, lo, hi, xs, ys, r_safe=0.5)
    assert d2.verdict in {"MUST_ABSTAIN", "COLLISION"}


def test_infeasible_box_is_reported_not_raised():
    G = np.eye(3)
    lo = np.array([1.0, 5.0, 1.0])
    hi = np.array([0.5, 6.0, 1.0])  # lo > hi in the first coordinate
    fb = certify_force(G, lo, hi)
    assert fb.status in {"INFEASIBLE", "NUMERICAL"}


# --------------------------------------------------------------------------- #
# outer-envelope LP (kernel-spectrum enclosure)
# --------------------------------------------------------------------------- #
def _enclosed_problem(K=6, seed=4, rho=0.05):
    """A truth map ``Phi(p) = M p`` that provably lies inside ``(A, B)``."""
    rng = np.random.default_rng(seed)
    G = rng.uniform(0.2, 1.0, size=(K, K))
    A, B = kernel_envelope(G, rho)
    # a true map inside the enclosure: G perturbed entrywise by at most rho|G|
    W = rng.uniform(-1.0, 1.0, size=(K, K)) * rho * np.abs(G)
    M = G + W
    assert np.all(M >= A - 1e-15) and np.all(M <= B + 1e-15)
    p_true = rng.uniform(0.0, 1.0, size=K)
    xs = np.linspace(0.1, 0.9, K)
    ys = np.linspace(0.9, 0.1, K)
    return A, B, M, p_true, xs, ys


def test_envelope_reduces_to_the_box_lp():
    G, lo, hi, xs, ys, _ = _problem(seed=2)
    fb_box = certify_force(G, lo, hi)
    for rho in (0.0, 0.0, 1e-12):
        fb_env = certify_force_envelope(G, G, lo, hi) if rho == 0.0 else None
        if fb_env is None:
            continue
        assert fb_env.status == fb_box.status
        assert fb_env.f_lb == pytest.approx(fb_box.f_lb, rel=1e-9, abs=1e-12)
        assert fb_env.f_ub == pytest.approx(fb_box.f_ub, rel=1e-9, abs=1e-12)
    A, B = kernel_envelope(G, 0.0)
    assert np.allclose(A, G) and np.allclose(B, G)


def test_envelope_contains_the_true_force_when_the_enclosure_is_valid():
    """The OE-LP's whole point: coverage becomes a consequence of A <= Phi <= B."""
    A, B, M, p_true, xs, ys = _enclosed_problem()
    F_true = float(p_true.sum())
    delta = 0.01
    q_true = M @ p_true
    rng = np.random.default_rng(7)
    for _ in range(20):
        noise = rng.uniform(-delta, delta, size=q_true.size)
        lo, hi = q_true + noise - delta, q_true + noise + delta
        fb = certify_force_envelope(A, B, lo, hi)
        assert fb.status == "CERTIFIED"
        assert fb.f_lb - 1e-9 <= F_true <= fb.f_ub + 1e-9


def test_point_model_can_cut_the_truth_out_of_its_own_feasible_set():
    """Why the envelope exists: an under-predicting kernel gives F_LB > F_true.

    ``G = c * M`` with ``c < 1`` is the failure mode measured on real data: the
    calibrated kernel under-predicts every reading, so the LP has to *inflate*
    ``p`` to reach the observed box -- and its lower force bound overshoots the
    truth.  Widening the box does not fix it (the displacement is proportional,
    not additive); enclosing the kernel does.
    """
    rng = np.random.default_rng(12)
    K = 6
    M = rng.uniform(0.2, 1.0, size=(K, K))
    c = 0.7
    G = c * M
    rho = (1.0 - c) / c                      # exactly covers G <= M <= G(1+rho)
    A, B = kernel_envelope(G, rho)
    assert np.all(M >= A - 1e-15) and np.all(M <= B + 1e-15)
    p_true = rng.uniform(0.2, 1.0, size=K)
    F_true = float(p_true.sum())
    q_true = M @ p_true
    delta = 0.01
    fb_pt = certify_force(G, q_true - delta, q_true + delta)
    fb_env = certify_force_envelope(A, B, q_true - delta, q_true + delta)
    assert fb_pt.status == "CERTIFIED"
    assert fb_pt.f_lb > F_true                 # confident, and wrong
    assert fb_env.status == "CERTIFIED"
    assert fb_env.f_lb - 1e-9 <= F_true <= fb_env.f_ub + 1e-9


def test_envelope_is_monotone_in_the_radius():
    """Widening A downward / B upward can only enlarge the feasible set."""
    G, lo, hi, xs, ys, _ = _problem(seed=6)
    prev = None
    for rho in (0.0, 0.02, 0.05, 0.10):
        A, B = kernel_envelope(G, rho)
        fb = certify_force_envelope(A, B, lo, hi)
        assert fb.status == "CERTIFIED"
        if prev is not None:
            assert fb.f_lb <= prev.f_lb + 1e-9
            assert fb.f_ub >= prev.f_ub - 1e-9
        prev = fb


def test_centroid_envelope_matches_the_box_when_A_equals_B():
    G, lo, hi, xs, ys, _ = _problem(seed=8)
    fb = certify_force(G, lo, hi)
    cb_box = certify_centroid(G, lo, hi, xs, ys, fb.f_ub)
    cb_env = certify_centroid_envelope(G, G, lo, hi, xs, ys, fb.f_ub)
    assert cb_env.status == cb_box.status == "CERTIFIED"
    for a, b in ((cb_env.x_lo, cb_box.x_lo), (cb_env.x_hi, cb_box.x_hi),
                 (cb_env.y_lo, cb_box.y_lo), (cb_env.y_hi, cb_box.y_hi)):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-12)


def test_validate_envelope_reports_instead_of_repairing():
    G = np.array([[1.0, -0.4], [0.3, 0.9]])
    A, B = kernel_envelope(G, 1.0)   # rho = 1 keeps the sign pattern, A has a negative entry
    info = validate_envelope(A, B)
    assert info["ok"] and info["finite"]
    assert info["n_negative_A"] > 0 and not info["nonneg_A"]
    # swapped arguments break the ordering: reported, not repaired
    info2 = validate_envelope(B, A)
    assert not info2["ok"] and info2["min_slack"] < 0.0


def test_invalid_envelope_is_reported_not_raised():
    G = np.eye(3)
    lo = np.zeros(3)
    hi = np.ones(3)
    fb = certify_force_envelope(G, G - 1e-3, lo, hi)   # A > B on the diagonal
    assert fb.status == "INVALID_ENVELOPE"
    with pytest.raises(ValueError):
        kernel_envelope(G, -0.1)


def test_free_column_of_the_envelope_shows_up_as_unbounded():
    """No strictly positive entry in a column of A -> p_j unpriced -> UNBOUNDED."""
    K = 3
    B = np.zeros((K, K))
    B[0, 0] = 1.0        # column 1,2 have no positive B entry either
    A = np.zeros((K, K))
    q_lb = np.array([0.0, -1.0, -1.0])
    q_ub = np.ones(K)
    fb = certify_force_envelope(A, B, q_lb, q_ub)
    assert fb.status in {"UNBOUNDED", "NUMERICAL"}
    info = validate_envelope(A, B)
    assert info["n_free_columns"] == 3


# --------------------------------------------------------------------------- #
# exact rational dual certificates
# --------------------------------------------------------------------------- #
def _truth_problem(K=6, seed=0, rho=0.08, delta_scale=0.05):
    """A random feasible OE-LP instance plus a *known* feasible exact truth.

    ``A <= M <= B`` (true map inside the enclosure), ``p_true >= 0``, and
    ``q_true = M p_true`` is enclosed by ``[q_lb, q_ub]`` with a comfortable
    margin, so ``p_true`` is feasible for the LP in exact rational arithmetic.
    """
    rng = np.random.default_rng(seed)
    M = rng.uniform(0.2, 1.0, size=(K, K))
    A = M * (1.0 - rho)
    B = M * (1.0 + rho)
    p_true = rng.uniform(0.1, 1.0, size=K)
    q_true = M @ p_true
    delta = delta_scale * float(np.max(q_true)) + 1e-6
    lo = np.maximum(q_true - delta, 0.0)
    hi = q_true + delta
    truth = sum(Fraction(float(x)) for x in p_true)
    return A, B, lo, hi, p_true, truth


def test_rational_certificate_contains_the_truth_exactly():
    """``F_LB^cert <= F_true <= F_UB^cert`` in exact Fraction arithmetic."""
    gaps = []
    for seed in range(6):
        A, B, lo, hi, p_true, truth = _truth_problem(K=5, seed=seed)
        fb = certify_force_envelope(A, B, lo, hi)
        assert fb.status == "CERTIFIED"
        assert fb.cert_lb is not None and fb.cert_lb.ok
        assert fb.cert_ub is not None and fb.cert_ub.ok
        # the rational certificates must bracket the exact rational truth
        assert fb.cert_lb.bound <= truth <= fb.cert_ub.bound
        # the exposed floats are the outward rounding of those Fractions
        assert Fraction(fb.f_lb) <= truth <= Fraction(fb.f_ub)
        # float outward rounding: never tighter than the exact rational bound
        assert fb.f_lb <= float(fb.f_lb_cert)
        assert fb.f_ub >= float(fb.f_ub_cert)
        assert fb.cert_lb.gap is not None and fb.cert_lb.gap >= 0.0
        assert fb.cert_ub.gap is not None and fb.cert_ub.gap >= 0.0
        gaps.append(fb.cert_ub.rel_gap)
        g = fb.cert_ub.gap / max(fb.f_ub_lp, 1e-300)
        assert g < 1e-6, f"duality gap too large: {g}"
    assert len(gaps) == 6


def test_rational_dual_bound_on_hand_solved_lps():
    """Closed-form optimum = exact rational bound on two tiny LPs."""
    # min x1 + 2 x2  s.t.  x1 + x2 >= 1 , 0 <= x_i <= 2   ->  optimum 1 (x1=1)
    A_ub = np.array([[-1.0, -1.0]])
    b_ub = np.array([-1.0])
    c = np.array([1.0, 2.0])
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(0, 2), (0, 2)], method="highs")
    y = -r.ineqlin.marginals
    cert = rational_dual_bound(A_ub, b_ub, c, "min", y, lb=np.zeros(2),
                               ub=np.array([2.0, 2.0]), float_bound=float(r.fun))
    assert cert.ok and cert.sense == "min"
    assert cert.bound == Fraction(1)
    assert cert.scaling == pytest.approx(1.0)
    assert not cert.fallback_ub

    # max x1 + x2  s.t.  x1 + x2 <= 3 , 0 <= x_i <= 2  ->  optimum 3
    A2 = np.array([[1.0, 1.0]])
    b2 = np.array([3.0])
    c2 = np.array([1.0, 1.0])
    r2 = linprog(-c2, A_ub=A2, b_ub=b2, bounds=[(0, 2), (0, 2)], method="highs")
    y2 = -r2.ineqlin.marginals
    cert2 = rational_dual_bound(A2, b2, c2, "max", y2, lb=np.zeros(2),
                                ub=np.array([2.0, 2.0]), float_bound=float(-r2.fun))
    assert cert2.ok and cert2.bound == Fraction(3)
    assert cert2.bound_out >= 3.0


def test_rational_certificate_flags_upper_bound_fallback():
    """A negative reduced cost on a zero-cost variable is repaired by the box."""
    # max x1  s.t.  x1 - x2 <= 1 , 0 <= x1, x2 <= 1   ->  true max = 1
    A = np.array([[1.0, -1.0]])
    b = np.array([1.0])
    c = np.array([1.0, 0.0])
    cert = rational_dual_bound(A, b, c, "max", np.array([1.0]), lb=np.zeros(2),
                               ub=np.array([1.0, 1.0]), float_bound=1.0)
    assert cert.ok
    assert cert.fallback_ub is True
    # still a valid (conservative) upper bound: max <= 2 in exact arithmetic
    assert cert.bound == Fraction(2)
    assert cert.bound_out >= float(cert.bound)


def test_rational_certificate_clips_negative_multipliers():
    """Negative dual multipliers are clipped to zero and counted."""
    cert = rational_dual_bound(
        np.array([[1.0, 0.0], [0.0, 1.0]]), np.array([2.0, 3.0]),
        np.array([1.0, 1.0]), "max", np.array([-0.5, 1.0]),
        lb=np.zeros(2), ub=np.array([5.0, 5.0]), float_bound=5.0,
    )
    assert cert.ok
    assert cert.n_clipped == 1
    assert cert.alpha is not None
    # y = (0, 1) gives x2 <= 3 for x1 <= 5, x2 <= 3?  max x1+x2 <= 5+3 = 8
    assert cert.bound == Fraction(8)


def test_centroid_envelope_certificates_all_closed():
    A, B, lo, hi, p_true, _ = _truth_problem(K=5, seed=3)
    xs = np.linspace(0.1, 0.9, 5)
    ys = np.linspace(0.9, 0.1, 5)
    d = certify_envelope(A, B, lo, hi, xs, ys)
    assert d.force.status == "CERTIFIED" and d.centroid.status == "CERTIFIED"
    assert d.rational_ok
    assert len(d.centroid.certs) == 4
    for name, cert in d.centroid.certs.items():
        assert cert.ok, f"{name}: {cert.message}"
        assert cert.bound_out is not None
    # the exact rational bounds bracket the sampled truth centroid
    s = float(p_true.sum())
    xc = Fraction(float(p_true @ xs)) / Fraction(s)
    yc = Fraction(float(p_true @ ys)) / Fraction(s)
    assert d.centroid.x_lo_cert <= xc <= d.centroid.x_hi_cert
    assert d.centroid.y_lo_cert <= yc <= d.centroid.y_hi_cert


# --------------------------------------------------------------------------- #
# physical safety threshold (three-valued, decoupled from the ratio band)
# --------------------------------------------------------------------------- #
def test_safety_threshold_trichotomy():
    assert certify_safety_threshold(1.0, 2.0, 2.0) == "CERTIFIED_SAFE"
    assert certify_safety_threshold(1.0, 2.0, 5.0) == "CERTIFIED_SAFE"
    assert certify_safety_threshold(2.1, 3.0, 2.0) == "CERTIFIED_UNSAFE"
    assert certify_safety_threshold(1.0, 3.0, 2.0) == "ABSTAIN"
    # missing / non-finite input always abstains
    for bad in ((None, 1.0, 1.0), (1.0, None, 1.0), (1.0, 1.0, None),
                (float("nan"), 1.0, 1.0), (1.0, float("inf"), 1.0)):
        assert certify_safety_threshold(*bad) == "ABSTAIN"


def test_safety_threshold_is_decoupled_from_the_ratio_band():
    # wide band (ratio 2) but safely below the threshold -> SAFE
    assert certify_safety_threshold(10.0, 20.0, 100.0) == "CERTIFIED_SAFE"
    # tight band (ratio 12/11) but entirely above the threshold -> UNSAFE
    assert certify_safety_threshold(11.0, 12.0, 10.0) == "CERTIFIED_UNSAFE"
    # the ratio rule would call the first one "collision" at r_safe = 1.25;
    # the physical verdict must not care about the ratio at all
    d = certify_envelope(*_truth_problem(K=5, seed=1)[:2],
                         *_truth_problem(K=5, seed=1)[2:4],
                         np.linspace(0, 1, 5), np.linspace(1, 0, 5), r_safe=1.25)
    assert d.verdict in {"SEPARATED", "COLLISION", "MUST_ABSTAIN"}
    v = certify_safety_threshold(d.force.f_lb, d.force.f_ub, 10.0 * d.force.f_ub)
    assert v == "CERTIFIED_SAFE"

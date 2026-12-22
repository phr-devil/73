"""Unit tests for the joint outer-envelope LP (correlation-preserving module 4)."""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from gcglobal.downstream import certify_force_envelope
from gcglobal.jointlp import joint_force_lp, solve_joint_force


def _grid_instance(n_side=4, K=6, seed=0, delta_frac=0.02, w_frac=0.005):
    """A feasible instance: ``q_true = G p_true`` satisfies every graph arc."""
    rng = np.random.default_rng(seed)
    n = n_side * n_side
    G = rng.uniform(0.1, 1.0, size=(n, K))
    p_true = rng.uniform(0.1, 1.0, size=K)
    q_true = G @ p_true

    eu, ev = [], []
    for i in range(n_side):
        for j in range(n_side):
            u = i * n_side + j
            if j + 1 < n_side:
                eu.append(u)
                ev.append(u + 1)
            if i + 1 < n_side:
                eu.append(u)
                ev.append(u + n_side)
    eu = np.asarray(eu, dtype=int)
    ev = np.asarray(ev, dtype=int)
    drift = q_true[ev] - q_true[eu]
    w = np.full(eu.size, w_frac * float(np.max(q_true)) + 1e-6)

    delta = delta_frac * float(np.max(q_true))
    lo = np.maximum(q_true - delta, 0.0)
    hi = q_true + delta
    truth = sum(Fraction(float(x)) for x in p_true)
    return dict(G=G, p_true=p_true, q_true=q_true, eu=eu, ev=ev, drift=drift,
                w=w, lo=lo, hi=hi, truth=truth, K=K, n=n)


def test_joint_lp_shape_and_certified_bracket():
    inst = _grid_instance()
    res = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                            inst["lo"], inst["hi"], inst["G"], inst["G"])
    assert res.status == "CERTIFIED"
    assert res.n_nodes == inst["n"] and res.n_loads == inst["K"]
    E = inst["eu"].size
    assert res.n_vars == inst["n"] + inst["K"]
    assert res.n_rows == 2 * E + 2 * inst["n"]
    assert res.cert_lb is not None and res.cert_lb.ok
    assert res.cert_ub is not None and res.cert_ub.ok
    assert res.f_lb_cert <= inst["truth"] <= res.f_ub_cert
    assert res.f_lb <= float(inst["truth"]) <= res.f_ub
    assert res.f_lb <= res.f_lb_lp + 1e-12
    assert res.f_ub >= res.f_ub_lp - 1e-12
    assert res.f_lb_cert <= res.f_lb_lp


def test_joint_lp_reduces_to_the_box_lp_when_graph_is_inactive():
    inst = _grid_instance(seed=2)
    res_loose = solve_joint_force(inst["drift"], inst["w"] * 1e6, inst["eu"], inst["ev"],
                                  inst["lo"], inst["hi"], inst["G"], inst["G"], certify=False)
    fb = certify_force_envelope(inst["G"], inst["G"], inst["lo"], inst["hi"])
    assert res_loose.status == "CERTIFIED"
    assert res_loose.f_lb_lp == pytest.approx(fb.f_lb_lp, rel=1e-9, abs=1e-12)
    assert res_loose.f_ub_lp == pytest.approx(fb.f_ub_lp, rel=1e-9, abs=1e-12)


def test_joint_lp_graph_constraints_can_only_shrink_the_box():
    inst = _grid_instance(seed=3)
    tight = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                              inst["lo"], inst["hi"], inst["G"], inst["G"], certify=False)
    loose = solve_joint_force(inst["drift"], inst["w"] * 1e6, inst["eu"], inst["ev"],
                              inst["lo"], inst["hi"], inst["G"], inst["G"], certify=False)
    assert tight.f_lb_lp >= loose.f_lb_lp - 1e-12
    assert tight.f_ub_lp <= loose.f_ub_lp + 1e-12


def test_joint_lp_anchor_pins_one_node_and_keeps_coverage():
    inst = _grid_instance(seed=4)
    u0 = int(np.argmin(inst["q_true"]))
    res = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                            inst["lo"], inst["hi"], inst["G"], inst["G"],
                            anchor_node=u0, anchor_value=float(inst["q_true"][u0]))
    assert res.status == "CERTIFIED"
    assert res.f_lb_cert <= inst["truth"] <= res.f_ub_cert
    # pinning a node cannot widen the feasible set
    base = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                             inst["lo"], inst["hi"], inst["G"], inst["G"], certify=False)
    assert res.f_lb_lp >= base.f_lb_lp - 1e-12
    assert res.f_ub_lp <= base.f_ub_lp + 1e-12


def test_joint_lp_zero_anchor_is_infeasible_with_a_positive_kernel():
    """``q(u_ref) = 0`` forces ``p = 0`` when ``G > 0`` and the lower bracket > 0."""
    inst = _grid_instance(seed=5)
    assert np.all(inst["lo"] > 0.0)          # some amplitude must be present
    res = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                            inst["lo"], inst["hi"], inst["G"], inst["G"],
                            anchor_node=0, anchor_value=0.0, certify=False)
    assert res.status == "INFEASIBLE"


def test_joint_lp_reports_infeasible_bracket_and_bad_anchor():
    inst = _grid_instance(seed=6)
    lo = inst["lo"].copy()
    hi = inst["hi"].copy()
    hi[0] = lo[0] - 1.0
    res = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                            lo, hi, inst["G"], inst["G"], certify=False)
    assert res.status == "INFEASIBLE"
    res2 = solve_joint_force(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                             inst["lo"], inst["hi"], inst["G"], inst["G"],
                             anchor_node=1, anchor_value=1e6, certify=False)
    assert res2.status == "INFEASIBLE"


def test_joint_force_lp_assembly_bounds():
    inst = _grid_instance(n_side=3, K=4, seed=7)
    lp = joint_force_lp(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                        inst["lo"], inst["hi"], inst["G"], inst["G"])
    n, K = inst["n"], inst["K"]
    assert lp["A_ub"].shape == (lp["n_rows"], n + K)
    assert lp["c"].shape == (n + K,)
    assert np.allclose(lp["c"][:n], 0.0) and np.allclose(lp["c"][n:], 1.0)
    assert np.all(np.asarray(lp["lb"])[:n] == inst["lo"])
    assert np.all(np.asarray(lp["ub"])[:n] == inst["hi"])
    with pytest.raises(ValueError):
        joint_force_lp(inst["drift"][:-1], inst["w"], inst["eu"], inst["ev"],
                       inst["lo"], inst["hi"], inst["G"], inst["G"])
    with pytest.raises(ValueError):
        joint_force_lp(inst["drift"], inst["w"], inst["eu"], inst["ev"],
                       inst["lo"], inst["hi"], inst["G"], inst["G"],
                       anchor_node=n + 5)

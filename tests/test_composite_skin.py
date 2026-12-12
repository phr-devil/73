"""Self-audit of the composite electronic-skin benchmark.

These tests do not check that GC-Global works -- that is the benchmark's job.
They check that the *specimen* is what it claims to be: that the layer really
preserves normal force, that its strain is a linear functional of the load, that
the composite kernel is non-negative and free of free columns, that the kernel
reproduces the nonlinear reading to within the documented gap, and that the
non-isometry budget of Proposition 2 can only widen the Codazzi graph.
"""

from __future__ import annotations

import numpy as np
import pytest

from benchmarks.composite_generator import calibrate_composite, composite_spec
from benchmarks.composite_skin_fem import CompositeSkin, CompositeSpec
from benchmarks.fem_generator import (
    _geometry,
    _press_field,
    _spec,
    _target_scale,
    background_curvature,
)
from benchmarks.shell_fem import ShellSpec
from gcglobal.codazzi import build_edge_graph, noniso_edge_budget
from gcglobal.tensors import TensorField


def _nominal(key="A"):
    spec = _spec(key)
    shell, Xf, Yf = _geometry(spec)
    b0 = background_curvature(spec.kind, Xf, Yf, spec.params, mod=1.0, sign=+1.0)
    skin = CompositeSkin(composite_spec(key), *b0)
    p = _press_field([(0.5, 0.5, 1.0, 0.10)], skin.xy)
    p /= p.max()
    target_w = spec.w_over_t * shell.thickness
    p_scale, _w = _target_scale(spec, skin.plate.spec, b0, [(0.5, 0.5, 1.0, 0.10)], target_w)
    return skin, p, p_scale


def test_spreading_kernel_preserves_total_normal_force():
    skin, p, _s = _nominal()
    assert np.allclose(skin.W.sum(axis=1), 1.0, atol=1e-12)
    assert np.allclose(skin.W.sum(axis=0), 1.0, atol=1e-12)
    # doubly stochastic <=> the layer redistributes force but never creates it
    assert float((skin.W @ p).sum()) == pytest.approx(float(p.sum()), rel=1e-12)
    # the layer spreads, it does not concentrate: the peak must not increase
    assert np.max(skin.W @ p) <= np.max(p) + 1e-12


def test_layer_tensor_is_exactly_linear_in_the_load():
    skin, p, _s = _nominal()
    rng = np.random.default_rng(3)
    a, b = rng.uniform(0, 1, size=p.size), rng.uniform(0, 1, size=p.size)
    lhs = skin.skin_tensor(a + b)
    rhs = skin.skin_tensor(a) + skin.skin_tensor(b)
    assert np.allclose(lhs, rhs, rtol=1e-12, atol=1e-18)


def test_deviatoric_part_is_traceless_and_bounded():
    """The layer tensor splits into ``iso * I + dev * (fixed axis)``."""
    skin, p, _s = _nominal()
    Y = skin.skin_tensor(p)  # layer only: the plate contributes its own trace
    iso = (skin.T_iso @ p)
    dev = (skin.T_dev @ p)
    assert np.allclose(Y[..., 0] + Y[..., 2], 2.0 * iso.reshape(skin.M_obs, skin.M_obs),
                       rtol=1e-12), "the deviatoric part must be traceless"
    # the axis is fixed by the microstructure, not by the load
    assert np.allclose(Y[..., 1], dev.reshape(Y[..., 1].shape) * skin.sin2, rtol=1e-12,
                       atol=1e-18)
    # 5--10 % anisotropy at the patch core, and never comparable to the isotropic part
    peak = int(np.argmax(iso))
    frac = dev[peak] / iso[peak]
    assert 0.05 <= frac <= 0.10, f"declared anisotropy fraction is 7 %, got {frac:.3f}"
    core = iso > 0.05 * iso.max()
    assert float(np.max((dev / np.maximum(iso, 1e-300))[core])) < 0.5
    assert float(np.max(np.abs(dev)) / np.max(np.abs(iso))) <= frac + 1e-9


def test_zero_load_gives_zero_reading_and_positive_eigenvalues_at_the_core():
    skin, p, p_scale = _nominal()
    sol0 = skin.solve(np.zeros(skin.n_obs))
    assert np.max(np.abs(skin.observe(sol0))) == pytest.approx(0.0, abs=1e-18)

    sol = skin.solve(p * p_scale)
    lam = skin.eigenvalues(sol)
    q = skin.observe(sol)
    assert np.allclose(q, lam[..., 1], atol=1e-18)
    assert np.all(lam[..., 0] <= lam[..., 1] + 1e-18)
    # the sensing layer makes the increment positive definite in the patch core:
    # this is what makes a non-trivial F_LB possible at all
    assert float(np.max(lam[..., 0])) > 0.0


def test_composite_kernel_is_nonnegative_and_has_no_free_column():
    skin, _p, p_scale = _nominal()
    G = skin.compliance_kernel(0.02 * p_scale)
    assert G.shape == (skin.n_obs, skin.n_obs)
    assert float(np.min(G)) >= -1e-12 * float(np.max(np.abs(G)))
    assert np.all(np.any(G > 0.0, axis=0)), "a zero column would leave the max-force LP unbounded"


def test_kernel_reproduces_the_nonlinear_reading_to_the_model_gap():
    skin, p, p_scale = _nominal()
    G = skin.compliance_kernel(0.02 * p_scale)
    sol = skin.solve(p * p_scale)
    q = skin.observe(sol).reshape(-1)
    resid = float(np.max(np.abs(q - G @ (p * p_scale))))
    assert resid < 0.02 * float(np.max(q)), f"kernel/nonlinear mismatch {resid} too large"


def test_stress_stiffening_scales_with_the_curvature_magnitude():
    """A more strongly curved plate must get a *stiffer* film, not a re-scaled one.

    The sign is the physics: the bonded film carries a membrane prestress that
    grows with curvature, so its compliance ``c_iso * m(x)`` must *fall* as
    ``|b0|`` rises.  A ``+kappa_c`` modulation would be stress softening and
    would silently invert this ordering.
    """
    spec = _spec("A")
    shell, Xf, Yf = _geometry(spec)
    cs = composite_spec("A")
    mods = (0.7, 1.0, 1.4)
    means = []
    for m in mods:
        sk = CompositeSkin(cs, *background_curvature(spec.kind, Xf, Yf, spec.params,
                                                     mod=m, sign=1.0))
        means.append(float(np.mean(sk.mod_field)))
        assert np.min(sk.mod_field) > 0.2 - 1e-12
        assert abs(means[-1] - 1.0) < 0.25
    assert means[0] > means[1] > means[2], "higher curvature must mean lower compliance"
    # and the modulation is a genuine model error: it is not a constant rescaling
    assert means[1] == pytest.approx(1.0, abs=1e-12), "the nominal frame must be the reference"


def test_layer_compliance_is_a_family_constant():
    """Two specimens of the family share the layer material, not the plate stiffness.

    ``c_iso`` *and* ``c_dev`` are family constants: both are derived once on the
    nominal geometry and travel with the spec.  Recomputing ``c_dev`` per
    specimen lets the 7 % anisotropy fraction drift with that specimen's own
    curvature field (measured 6.36e5 vs 6.59e5 before this was fixed).
    """
    spec = _spec("A")
    shell, Xf, Yf = _geometry(spec)
    cs = composite_spec("A")
    a = CompositeSkin(cs, *background_curvature(spec.kind, Xf, Yf, spec.params, mod=0.6, sign=1.0))
    b = CompositeSkin(cs, *background_curvature(spec.kind, Xf, Yf, spec.params, mod=1.4, sign=1.0))
    assert a.c_iso == pytest.approx(b.c_iso, rel=1e-15)
    assert a.c_dev == pytest.approx(b.c_dev, rel=1e-15)
    assert a.T_dev[0, 0] == pytest.approx(b.T_dev[0, 0], rel=1e-15)
    # the *plate* compliance, by contrast, must depend on the specimen
    assert not np.allclose(a._plate_linear_read(np.ones(a.n_obs)),
                           b._plate_linear_read(np.ones(b.n_obs)), rtol=1e-6)


def test_plate_only_spec_still_builds():
    """``layer_gain = 0`` must degrade gracefully to the bare plate."""
    spec = _spec("A")
    shell, Xf, Yf = _geometry(spec)
    b0 = background_curvature(spec.kind, Xf, Yf, spec.params)
    cs = CompositeSpec(plate=ShellSpec(M=shell.M, M_obs=shell.M_obs, zeta=+2e-3),
                       layer_gain=0.0, dev_frac=0.0)
    skin = CompositeSkin(cs, *b0)
    assert skin.c_iso == pytest.approx(0.0, abs=1e-18)
    G = skin.compliance_kernel(0.02)
    assert G.shape == (skin.n_obs, skin.n_obs)


# --------------------------------------------------------------------------- #
# Proposition 2: the non-isometry edge budget
# --------------------------------------------------------------------------- #
def _field(M=10, seed=0):
    rng = np.random.default_rng(seed)
    Y = [rng.normal(size=(M, M)) * 3e-3 for _ in range(3)]
    return TensorField(Y[0], Y[1], Y[2], delta_tot=6.8e-4, h=1.0 / (M - 1))


def test_noniso_budget_vanishes_for_an_isometric_reference():
    f = _field()
    dw = noniso_edge_budget(f, eps_stretch=0.0, kappa_max=12.0, zeta=-2e-3)
    assert np.all(dw == 0.0)


def test_noniso_budget_only_widens_the_graph():
    from benchmarks.shell_fem import ShellFEM  # noqa: F401  (import order parity)

    f = _field()
    g0 = build_edge_graph(f, 6.8e-4)
    for eps, k in ((0.005, 12.0), (0.02, 20.0), (0.04, -20.0)):
        dw = noniso_edge_budget(f, eps_stretch=eps, kappa_max=k, zeta=-2e-3)
        assert np.all(dw >= 0.0)
        g = build_edge_graph(f, 6.8e-4, w_extra=dw)
        assert np.all(g.w >= g0.w - 1e-18)
        assert g.w_extra == pytest.approx(float(np.mean(dw)))
    with pytest.raises(ValueError):
        build_edge_graph(f, 6.8e-4, w_extra=-np.ones(f.M * (f.M - 1) * 2))


def test_noniso_budget_grows_with_the_prestrain():
    f = _field()
    lo = noniso_edge_budget(f, 0.005, 12.0, -2e-3)
    hi = noniso_edge_budget(f, 0.02, 12.0, -2e-3)
    assert np.all(hi >= lo - 1e-18)
    assert float(np.mean(hi)) > float(np.mean(lo))


def test_prop2_budget_formula():
    from benchmarks.run_prop2_sweep import prop2_budget

    zeta, eps, k = -2e-3, 0.02, -20.0
    expect = 6.8e-4 + eps + abs(zeta) * np.sqrt(20.0) * (1 + 2 * eps)
    assert prop2_budget(6.8e-4, eps, k, zeta) == pytest.approx(expect)
    # the sign of the curvature cannot matter, only its magnitude
    assert prop2_budget(6.8e-4, eps, -20.0, zeta) == pytest.approx(prop2_budget(6.8e-4, eps, 20.0, zeta))


def test_composite_calibration_is_sound_by_construction():
    cal = calibrate_composite("A")
    assert cal.G0.shape == (cal.G0.shape[1], cal.G0.shape[1])
    assert float(np.min(cal.G0)) >= 0.0
    assert cal.meta["delta_over_qmax"] > 0.0
    # the radius has to be charged on the domain, not on the nominal frames
    assert cal.meta["domain_over_clean"] > 1.0
    assert cal.meta["lambda1_over_qmax"] > 0.0

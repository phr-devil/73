"""Samples of the composite electronic-skin benchmark, one protocol for all methods.

The sampling loop mirrors :func:`benchmarks.fem_generator.generate_samples`
(same regimes, same poses, same seeds, same amplitude normalisation) and differs
in exactly one thing: the specimen is
:class:`benchmarks.composite_skin_fem.CompositeSkin` (backplate + soft layer)
instead of the bare shell.  All three regimes keep their physical content --
A isometric variable curvature with the "convex crest cancels the press"
adversarial pose, B sign-changing wave, C non-isometric stretch.

Calibration is the same discipline as the bare-shell benchmark, and it is
calibrated **only on clean frames of the regime**, never on the sample or the
test split:

* ``G0`` -- ``dq/dp`` of the composite at zero load on the nominal geometry;
* ``delta_tot`` -- ``1.5 x`` the largest ``|q_FEM - G0 p|`` over 12 clean frames
  plus ``3 sigma`` of the transducer noise;
* ``c2/c3`` -- the Codazzi truncation moduli of the clean nominal frame.

The composite kernel is non-negative *by construction* (the soft layer dominates
and every entry of ``W``, ``W2`` is positive), so ``rectify`` is not needed and
``G0 p`` superposes exactly for the layer part -- the measured model gap then
comes entirely from the backplate's nonlinearity, which enters with weight
``plate_weight``.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import numpy as np

from benchmarks.composite_skin_fem import CompositeSkin, CompositeSpec
from benchmarks.fem_generator import (
    REGIMES,
    Calibration,
    Sample,
    _amplitude,
    _geometry,
    _linear_solution,
    _normalise,
    _noisy_tensor,
    _press_field,
    _spec,
    _target_scale,
    background_curvature,
    make_poses,
)
from benchmarks.shell_fem import ShellSpec

__all__ = ["composite_spec", "calibrate_composite", "generate_composite_samples", "COMPOSITE_NOTE"]

COMPOSITE_NOTE = "backplate (zeta=+t/2) + soft elastomer layer (layer_gain=3, dev=7%)"


@lru_cache(maxsize=None)
def composite_spec(key: str = "A") -> CompositeSpec:
    """Plate + layer parameters of the regime's *family*.

    ``c_iso``, ``c_dev`` and ``b_ref`` are derived once, on the nominal geometry
    of the regime, and then travel with the spec.  Every specimen of the family
    shares the same layer material; only its curvature pattern (``mod``,
    ``sign``) and its prestrain differ.  Deriving the layer stiffness per
    specimen instead would make a softer plate produce a softer elastomer -- a
    2.4x reading inflation on ``mod = 0.62``, measured before this was fixed --
    and would make the 7 % anisotropy fraction drift with the specimen's own
    curvature field.
    """
    spec = _spec(key)
    shell, Xf, Yf = _geometry(spec)
    plate = ShellSpec(
        M=shell.M,
        M_obs=shell.M_obs,
        eps_stretch=shell.eps_stretch,
        zeta=+abs(shell.zeta),  # the layer is bonded to the *loaded* face
    )
    cs = CompositeSpec(plate=plate)
    b0_nom = background_curvature(spec.kind, Xf, Yf, spec.params, mod=1.0, sign=+1.0)
    nominal = CompositeSkin(cs, *b0_nom)
    return replace(cs, c_iso=float(nominal.c_iso), c_dev=float(nominal.c_dev),
                   b_ref=float(nominal.b_ref))


def _skin(key: str, b0, cspec: Optional[CompositeSpec] = None) -> CompositeSkin:
    cs = cspec if cspec is not None else composite_spec(key)
    return CompositeSkin(cs, *b0)


def domain_gap(
    key: str,
    G0: np.ndarray,
    q_target: float,
    xy: Tuple[np.ndarray, np.ndarray],
    cspec: CompositeSpec,
    n_pose: int = 12,
    amps=(0.5, 1.0, 1.5, 2.5),
    seed_off: int = 8100,
) -> Tuple[float, List[float]]:
    """Largest ``|q_FEM - G0 p|`` over the *declared operating domain*.

    Calibrating the radius on "clean nominal frames" alone is the exact mistake
    that produced a silent 26.7 % miss in the gauge ablation: a clean frame is
    one ``mod = 1`` specimen at one amplitude, while the deployment population
    spans ``mod in [0.6, 1.4]``, both curvature signs, four amplitudes and 1--3
    presses.  The measured kernel error over that population is 1--2 orders of
    magnitude larger than over the nominal frames, so the radius has to be
    measured over the population.  This is still offline calibration: no test
    sample contributes, and the amplitude domain is declared before the run.
    """
    spec = _spec(key)
    _shell, Xf, Yf = _geometry(spec)
    out: List[float] = []
    for j in range(n_pose):
        rng = np.random.default_rng(spec.seed + seed_off + j)
        k = int(rng.integers(1, 4))
        poses = [
            (
                float(rng.uniform(0.02, 0.98)),
                float(rng.uniform(0.02, 0.98)),
                float(rng.uniform(0.5, 1.0)),
                float(rng.uniform(0.05, 0.30)),
            )
            for _ in range(k)
        ]
        mod = float(rng.uniform(0.6, 1.4))
        sign = 1.0
        if spec.kind == "cap_saddle" and rng.random() < 0.5:
            sign = -1.0
        eps = spec.eps_stretch
        if spec.kind == "cap_saddle":
            eps = spec.eps_stretch * float(rng.uniform(0.5, 1.6))
        local = replace(cspec, plate=replace(cspec.plate, eps_stretch=eps))
        b0 = background_curvature(spec.kind, Xf, Yf, spec.params, mod=mod, sign=sign)
        skin = CompositeSkin(local, *b0)
        p0 = _press_field(poses, xy)
        for amp in amps:
            p = _normalise(p0, G0, q_target) * float(amp)
            sol = skin.solve(p)
            q_fem = skin.observe(sol).reshape(-1)
            out.append(float(np.abs(q_fem - G0 @ p).max()))
    return float(np.max(out)), out


def calibrate_composite(key: str, cspec: Optional[CompositeSpec] = None) -> Calibration:
    """Offline calibration of ``(G0, delta_tot, C2, C3)`` on clean frames only."""
    from gcglobal.codazzi import calibrate as codazzi_calibrate
    from gcglobal.tensors import TensorField

    spec = _spec(key)
    cs = cspec if cspec is not None else composite_spec(key)
    shell, Xf, Yf = _geometry(spec)
    b0_nom = background_curvature(spec.kind, Xf, Yf, spec.params, mod=1.0, sign=+1.0)
    nom = _skin(key, b0_nom, cs)
    xy = nom.xy

    nominal_poses = [(0.5, 0.5, 1.0, 0.10)]
    p_unit = _press_field(nominal_poses, xy)
    p_unit /= max(p_unit.max(), 1e-30)
    target_w = spec.w_over_t * shell.thickness
    p_scale, w_achieved = _target_scale(spec, nom.plate.spec, b0_nom, nominal_poses, target_w)

    G0 = nom.compliance_kernel(load_scale=0.02 * p_scale, rectify=False)
    q_target = float(np.max(G0 @ (p_unit * p_scale)))

    residuals, sup_resid = [], 0.0
    fields = []
    n_cal = 12
    for k in range(n_cal):
        rk = np.random.default_rng(spec.seed + 100 + k)
        poses = make_poses(spec.kind, rk, spec.M, (1, 2), (0.06, 0.14))
        p = _normalise(_press_field(poses, xy), G0, q_target)
        sol = nom.solve(p)
        q_fem = nom.observe(sol).reshape(-1)
        residuals.append(float(np.abs(q_fem - G0 @ p).max()))
        dY = nom.tensor_increment(sol)
        fields.append(TensorField(dY[..., 0], dY[..., 1], dY[..., 2],
                                  delta_tot=1e-12, h=nom.h))
        if k < 4:
            sup_resid = max(sup_resid, float(
                np.abs(nom.observe(_skin_linear(nom, p)).reshape(-1) - G0 @ p).max()))
    model_gap_clean = float(np.max(residuals))
    # The radius is charged on the declared operating domain, not on the clean
    # nominal frames (see :func:`domain_gap`).  ``model_gap_clean`` is kept for
    # the diagnostics: the ratio between the two is the exposure gap that made
    # the nominal-only radius unsound.
    model_gap, domain_resid = domain_gap(key, G0, q_target, xy, cs)
    noise_sigma = 0.003 * max(q_target, 1e-300)
    delta_tot = 1.5 * model_gap + 3.0 * noise_sigma

    sol_nom = nom.solve(p_unit * p_scale)
    dY = nom.tensor_increment(sol_nom)
    field = TensorField(dY[..., 0], dY[..., 1], dY[..., 2], delta_tot=delta_tot, h=nom.h)
    cal_cz = codazzi_calibrate(field)
    from gcglobal.codazzi import build_edge_graph

    curl = build_edge_graph(field, delta_tot=delta_tot, scheme="A", c2=1.0, c3=1.0)

    q_obs = nom.observe(sol_nom)
    lam = nom.eigenvalues(sol_nom)
    bracket = (float(np.min(q_obs)), float(np.max(q_obs)))

    return Calibration(
        G0=G0,
        delta_tot=float(delta_tot),
        noise_sigma=float(noise_sigma),
        c2=float(cal_cz["c2"]),
        c3=float(cal_cz["c3"]),
        p_scale=float(p_scale),
        model_gap=model_gap,
        noise_floor=float(noise_sigma),
        w_over_t_achieved=float(w_achieved / shell.thickness),
        curl_report=curl.tolerance_report(),
        eigen_bracket=bracket,
        q_target=float(q_target),
        xy=xy,
        meta={
            "codazzi": cal_cz,
            "poses": nominal_poses,
            "flat_kernel_ratio": float("nan"),
            "clean_residuals": residuals,
            "model_gap_clean": model_gap_clean,
            "model_gap_clean_over_qmax": model_gap_clean / max(q_target, 1e-300),
            "domain_residual_max": model_gap,
            "domain_frames": len(domain_resid),
            "domain_over_clean": model_gap / max(model_gap_clean, 1e-300),
            "delta_over_gap": delta_tot / max(model_gap, 1e-300),
            "superposition_defect": sup_resid,
            "superposition_over_gap": sup_resid / max(model_gap, 1e-300),
            "kernel_negative_fraction": float(np.mean(G0 < 0.0)),
            "kernel_min": float(np.min(G0)),
            "delta_over_qmax": delta_tot / max(bracket[1], 1e-300),
            "lambda1_over_qmax": float(np.max(lam[..., 0]) / max(bracket[1], 1e-300)),
            "layer_gain": float(cs.layer_gain),
            "dev_frac": float(cs.dev_frac),
            "plate_weight": float(cs.plate_weight),
            "h_layer": float(cs.h_layer),
            "M_fem": nom.M,
            "M_obs": nom.M_obs,
            "n_obs": int(xy[0].size),
            "note": COMPOSITE_NOTE,
        },
    )


def _skin_linear(skin: CompositeSkin, p: np.ndarray):
    """One plate solve on the zero-load tangent, composite reading attached."""
    from benchmarks.shell_fem import ShellSolution

    sol = _linear_solution(skin.plate, skin.W @ p)
    sol.applied = p
    return sol


def generate_composite_samples(
    key: str,
    cal: Optional[Calibration] = None,
    cspec: Optional[CompositeSpec] = None,
    verbose: bool = False,
) -> Tuple[List[Sample], Calibration]:
    """Same split/seeds/poses as the bare-shell benchmark, composite specimen."""
    spec = _spec(key)
    if cal is None:
        cal = calibrate_composite(key, cspec)
    cs = cspec if cspec is not None else composite_spec(key)
    shell, Xf, Yf = _geometry(spec)
    xy = cal.xy
    params = spec.params

    n_train_random = int(round(0.6 * spec.n_random))
    samples: List[Sample] = []
    for idx in range(spec.n_random + spec.n_adversarial + spec.n_calib):
        calib = idx >= spec.n_random + spec.n_adversarial
        adv = spec.n_random <= idx < spec.n_random + spec.n_adversarial
        if calib:
            j = idx - spec.n_random - spec.n_adversarial
            seed = spec.seed + 3000 + j
            rng = np.random.default_rng(seed)
            poses = make_poses(spec.kind, rng, spec.M, (1, 2), (0.06, 0.14))
            mod = float(rng.uniform(0.95, 1.05))
            sign = +1.0
            split = "calib"
        elif adv:
            j = idx - spec.n_random
            seed = spec.seed + 9000 + j
            rng = np.random.default_rng(seed)
            poses = make_poses(spec.kind, rng, spec.M, (1, 2), (0.06, 0.14),
                               adversarial=True, index=j)
            mod = float(rng.uniform(0.85, 1.15))
            sign = +1.0
            if spec.kind == "cap_saddle":
                sign = +1.0 if (j % 2 == 0) else -1.0
            split = "test"
        else:
            seed = spec.seed + 500 + idx
            rng = np.random.default_rng(seed)
            poses = make_poses(spec.kind, rng, spec.M, (1, 2), (0.06, 0.14))
            mod = float(rng.uniform(0.6, 1.4))
            sign = +1.0
            if spec.kind == "cap_saddle" and rng.random() < 0.5:
                sign = -1.0
            split = "train" if idx < n_train_random else "test"

        eps = spec.eps_stretch
        if spec.kind == "cap_saddle" and not adv and not calib:
            eps = spec.eps_stretch * float(rng.uniform(0.5, 1.6))
        local_cs = replace(cs, plate=replace(cs.plate, eps_stretch=eps))
        b0 = background_curvature(spec.kind, Xf, Yf, params, mod=mod, sign=sign)

        p = _press_field(poses, xy)
        p = _normalise(p, cal.G0, cal.q_target)

        skin = CompositeSkin(local_cs, *b0)
        sol = skin.solve(p)
        q_clean = skin.observe(sol)
        lam = skin.eigenvalues(sol)
        Yd = skin.tensor_increment(sol)

        Y11, Y12, Y22 = _noisy_tensor(Yd, cal.noise_sigma, rng)
        q_noisy = _amplitude(Y11, Y12, Y22)
        model_resid = float(np.abs(q_clean.reshape(-1) - cal.G0 @ p).max())

        samples.append(
            Sample(
                regime=key,
                split=split,
                adversarial=adv,
                seed=int(seed),
                Y11=Y11,
                Y12=Y12,
                Y22=Y22,
                q_clean=q_clean,
                p_true=p,
                G0=cal.G0,
                b0=b0,
                xy=xy,
                meta={
                    "kind": spec.kind,
                    "poses": list(poses),
                    "curvature_mod": mod,
                    "curvature_sign": sign,
                    "eps_stretch": eps,
                    "w_over_t": float(np.abs(sol.q[2::6]).max() / local_cs.plate.thickness),
                    "newton_iters": sol.iterations,
                    "newton_converged": sol.converged,
                    "model_residual": model_resid,
                    "model_residual_over_delta": model_resid / cal.delta_tot,
                    "q_noisy_max": float(q_noisy.max()),
                    "q_clean_max": float(q_clean.max()),
                    "n_contact_nodes": int(p.size),
                    # the diagnostic that decides whether F_LB can be > 0 at all:
                    # the smaller eigenvalue of the increment, relative to the
                    # peak amplitude and to the radius.
                    "lambda1_max": float(lam[..., 0].max()),
                    "lambda1_over_qmax": float(lam[..., 0].max() / max(q_clean.max(), 1e-300)),
                    "lambda1_over_delta": float(lam[..., 0].max() / max(cal.delta_tot, 1e-300)),
                    "composite": True,
                },
            )
        )
        if verbose:
            print(f"    [{key}] {idx:3d} split={split:5s} adv={int(adv)} "
                  f"resid/delta={samples[-1].meta['model_residual_over_delta']:.2f} "
                  f"lam1/delta={samples[-1].meta['lambda1_over_delta']:.2f}")
    return samples, cal

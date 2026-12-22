"""Joint-LP bandwidth diagnosis and the "minimal extra information" hierarchy.

The layered pipeline (modules 1-3 + the downstream outer-envelope LP) reduces
the amplitude field to *independent* per-node intervals ``[q_lb(u), q_ub(u)]``
before the force LP ever runs.  Box hulls discard correlations, so the natural
suspect for the 6-9x ``F_UB/F_LB`` bands measured on the composite skin in
``benchmarks/composite_raw_results.csv`` is the layering itself.  This script
separates the two hypotheses on the *same* 30 test frames of the composite
regimes A and B (``M = 8``, 64 nodes, scheme ``A``, identical calibration):

``layered``
    the current baseline: module 1 spectral brackets -> module 2 Codazzi graph
    envelope -> module 3 C-space intersection and back-substituted intervals ->
    two-matrix OE-LP (``A = B = G0``; the calibrated radius ``delta_tot``
    already absorbs the declared-domain model gap, so the degenerate envelope
    is the calibrated point model).  This is exactly what ``GCSolver`` returns.

``joint``
    one LP over ``(q, p)``: the graph difference constraints act on the same
    ``q`` that the kernel maps from ``p``,

        min / max  sum_k p_k
        s.t.  q_v - q_u <= d_e + w_e   (both arcs of every grid edge)
              q_u in [L_u - delta_tot, R_u + delta_tot]   (module-1 branch bracket)
              q = G0 p ,  p >= 0

    with exact rational dual certificates on both bounds
    (:func:`gcglobal.jointlp.solve_joint_force`).  If the layered box hull were
    the bottleneck, this LP would be strictly tighter.

``anchor``
    the joint LP plus one anchor at the least-loaded corner.  The literal
    reading of "unloaded corner: q(u_ref) = 0" is tested as ``anchor_zero``
    and recorded; on this specimen it is *infeasible* because the spreading
    kernel is strictly positive (``min G0 = 0.046``), so every admissible load
    produces a strictly positive amplitude at every node.  The model-consistent
    realisation of the same one-node anchor is ``anchor``: pin the corner to
    its measured amplitude (one exact single-node reading, error < 0.1
    ``delta_tot`` at the least-loaded corner).  The gauge ("constant cylinder")
    effect is recorded on the same rows: the C-interval of module 3 and the
    mean node-bracket shrink when C is pinned by ``q(root) = 0``.

``bilayer``
    a different sensor: symmetric surfaces ``zeta = +-h`` (``h = t/2``).  The
    mean reading cancels the linear curvature term ``-zeta b`` of the shell
    kinematics; the averaged channel is calibrated on its own zero-load kernel
    and its own declared-domain radius ``delta_b`` and certified directly by an
    OE-LP (no Codazzi graph needed).

Outputs (new files; every existing benchmark CSV stays untouched):
    benchmarks/joint_lp_diagnostic.csv          per-frame rows
    benchmarks/joint_lp_diagnostic_summary.csv  per (regime, scheme) aggregates

Run: ``python -m benchmarks.joint_lp_diagnostic``
"""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as sla

from benchmarks.composite_generator import (
    calibrate_composite,
    composite_spec,
    generate_composite_samples,
)
from benchmarks.composite_skin_fem import CompositeSkin
from benchmarks.fem_generator import (
    _geometry,
    _noisy_tensor,
    _normalise,
    _press_field,
    _spec,
    background_curvature,
)
from benchmarks.shell_fem import ShellSolution
from gcglobal import GCSolver, SolveOptions
from gcglobal.codazzi import build_edge_graph
from gcglobal.dcs import envelopes
from gcglobal.downstream import certify_force_envelope
from gcglobal.jointlp import solve_joint_force
from gcglobal.tensors import TensorField

HERE = os.path.dirname(os.path.abspath(__file__))

SCHEMES = ("layered", "joint", "anchor", "bilayer")

FIELDS = [
    "regime", "scheme", "sample_index", "adversarial", "seed", "F_true",
    "status", "F_lb", "F_ub", "F_lb_lp", "F_ub_lp",
    "F_lb_cert_ok", "F_ub_cert_ok", "ratio", "width_rel", "covered",
    "F_lb_positive",
    "lp_ms", "cert_ms", "ms",
    "gap_lb", "rel_gap_lb", "gap_ub", "rel_gap_ub",
    "scale_lb", "scale_ub", "fallback_lb", "fallback_ub",
    "n_vars", "n_rows",
    "anchor_node", "anchor_value", "anchor_q_over_delta",
    "anchor_zero_status",
    "gauge_c_width", "gauge_c_anchor_width", "gauge_bracket_shrink",
    "delta_tot", "delta_over_qmax",
    "delta_b", "delta_b_over_qmax", "bilayer_domain_gap", "qbar_max",
]

SUMMARY_FIELDS = [
    "regime", "scheme", "n_frames", "n_certified", "certified_rate", "n_covered",
    "coverage", "n_F_lb_pos", "median_ratio", "min_ratio", "max_ratio",
    "median_width_rel", "mean_width_rel",
    "median_ms", "median_lp_ms", "median_cert_ms",
    "rational_ok_rate", "median_abs_gap", "median_rel_gap", "note",
]


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _peak_of(Y: np.ndarray) -> np.ndarray:
    """Rectified peak eigenvalue of a (M, M, 3) symmetric tensor field."""
    A = np.stack(
        [np.stack([Y[..., 0], Y[..., 1]], axis=-1),
         np.stack([Y[..., 1], Y[..., 2]], axis=-1)],
        axis=-2,
    )
    return np.clip(np.linalg.eigvalsh(A)[..., 1], 0.0, None)


def _outward(lo, hi) -> Tuple[float, float]:
    """Float bounds that never round inward from an exact Fraction bracket."""
    return math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)


def _q_bounds(field: TensorField, res, M: int) -> Tuple[np.ndarray, np.ndarray]:
    """Single-point branch bracket per node, as outward floats.

    On the composite specimen every node carries exactly one live branch
    (verified below); if a node ever had two, the branch intersecting the
    solver's back-substituted interval is selected so the joint LP starts from
    the same disambiguated branch state as the layered baseline.
    """
    q_sets = field.q_sets(0)
    qlo, qhi, _ = res.q_arrays
    qlo = qlo.ravel()
    qhi = qhi.ravel()
    n = M * M
    lo = np.empty(n)
    hi = np.empty(n)
    for u in range(n):
        ivs = q_sets[u]
        if len(ivs) == 1:
            a, b = ivs[0]
            lo[u], hi[u] = _outward(a, b)
            continue
        # select the branch whose bracket overlaps the layered interval
        best = None
        for a, b in ivs:
            fa, fb = _outward(a, b)
            if fa <= qhi[u] and fb >= qlo[u]:
                best = (fa, fb)
                break
        if best is None:
            fa = min(_outward(a, b)[0] for a, b in ivs)
            fb = max(_outward(a, b)[1] for a, b in ivs)
            best = (fa, fb)
        lo[u], hi[u] = best
    return lo, hi


def _gauge_diagnostics(field: TensorField, graph, res, lo: np.ndarray, hi: np.ndarray) -> Dict[str, float]:
    """Module-3 gauge ("constant cylinder") numbers and the anchor effect on it.

    ``q_u = C + [L(u), U(u)]``: the C interval is what module 3 solves for.
    Pinning one node, ``q(root) = 0``, turns ``C`` into a point, which is the
    most favourable possible "1 anchor" for the gauge mode.  We report the
    C-interval width before / after and the mean relative shrink of the node
    bracket widths under that pin.
    """
    M = field.M
    n = M * M
    root = 0
    arcs = []
    for e in range(graph.n_edges):
        u, v = int(graph.eu[e]), int(graph.ev[e])
        d = float(graph.drift[e])
        we = float(graph.w[e])
        arcs.append((u, v, d + we, e))
        arcs.append((v, u, -d + we, e))
    env = envelopes(n, arcs, root, w_max=float(np.max(graph.w)), pad_ulps=16.0)
    L = np.array([np.nan if x is None else float(x) for x in env.L])
    U = np.array([np.nan if x is None else float(x) for x in env.U])

    c_lo, c_hi = float(res.c_set[0][0]), float(res.c_set[0][1])
    a_lo, a_hi = -U[root], -L[root]
    n_lo, n_hi = max(c_lo, a_lo), min(c_hi, a_hi)
    if n_lo > n_hi or not np.all(np.isfinite(L)):
        return {"gauge_c_width": c_hi - c_lo, "gauge_c_anchor_width": float("nan"),
                "gauge_bracket_shrink": float("nan")}
    wide = hi - lo
    shrunk = np.empty(n)
    for u in range(n):
        nl = max(lo[u], n_lo + L[u], 0.0)
        nh = min(hi[u], n_hi + U[u])
        shrunk[u] = max(nh - nl, 0.0)
    ratio = np.where(wide > 0, shrunk / np.maximum(wide, 1e-300), 1.0)
    return {
        "gauge_c_width": float(c_hi - c_lo),
        "gauge_c_anchor_width": float(n_hi - n_lo),
        "gauge_bracket_shrink": float(np.mean(ratio)),
    }


# --------------------------------------------------------------------------- #
# bilayer differential channel
# --------------------------------------------------------------------------- #
def _make_bilayer(spec, b0):
    z = abs(spec.plate.zeta)
    sp = replace(spec, plate=replace(spec.plate, zeta=+z))
    sm = replace(spec, plate=replace(spec.plate, zeta=-z))
    return CompositeSkin(sp, *b0), CompositeSkin(sm, *b0), z


def _bilayer_obs(skin_p: CompositeSkin, skin_m: CompositeSkin, sol: ShellSolution, p: np.ndarray):
    """Symmetric (mean) and antisymmetric (half-difference) tensors at +-h."""
    sol_m = ShellSolution(q=sol.q, p=sol.p, iterations=sol.iterations,
                          residual=sol.residual, converged=sol.converged)
    Yp = skin_p.tensor_increment(sol, p=p)
    Ym = skin_m.tensor_increment(sol_m, p=p)
    return 0.5 * (Yp + Ym), 0.5 * (Yp - Ym)


def _bilayer_kernel(skin_p: CompositeSkin, skin_m: CompositeSkin, s: float = 1.0) -> np.ndarray:
    """Zero-load tangent of the mean-channel amplitude ``qbar = peak((Y+ + Y-)/2)``."""
    pl = skin_p.plate
    free = pl.free
    Kff = pl.linear_stiffness()[np.ix_(free, free)]
    inv = sla.solve(Kff, np.eye(len(free)), assume_a="pos")
    n = skin_p.n_obs
    G = np.zeros((n, n))
    for k in range(n):
        f = np.zeros(skin_p.ndof)
        f[pl.p_index] = s * skin_p.W[:, k]
        q = np.zeros(skin_p.ndof)
        q[free] = inv @ f[free]
        sol = ShellSolution(q=q, p=s * skin_p.W[:, k], iterations=0, residual=0.0,
                            converged=True)
        e = np.zeros(n)
        e[k] = s
        Yp = skin_p.spec.plate_weight * pl.tensor_increment(sol, diffuse=True, linear=True) + skin_p.skin_tensor(e)
        Ym = skin_m.spec.plate_weight * skin_m.plate.tensor_increment(sol, diffuse=True, linear=True) + skin_m.skin_tensor(e)
        G[:, k] = _peak_of(0.5 * (Yp + Ym)).reshape(-1) / s
    return G


def prepare_bilayer(key: str, cal) -> Dict[str, object]:
    """Calibrate the mean-channel kernel and its declared-domain radius."""
    spec = composite_spec(key)
    sp_reg = _spec(key)
    _, Xf, Yf = _geometry(sp_reg)
    b0 = background_curvature(sp_reg.kind, Xf, Yf, sp_reg.params, mod=1.0, sign=1.0)
    skp, skm, z = _make_bilayer(spec, b0)
    Gb = _bilayer_kernel(skp, skm)

    xy = cal.xy
    gap_max = 0.0
    n_frames = 0
    for j in range(12):  # identical declared operating domain as composite_generator.domain_gap
        rng = np.random.default_rng(sp_reg.seed + 8100 + j)
        k = int(rng.integers(1, 4))
        poses = [
            (float(rng.uniform(0.02, 0.98)), float(rng.uniform(0.02, 0.98)),
             float(rng.uniform(0.5, 1.0)), float(rng.uniform(0.05, 0.30)))
            for _ in range(k)
        ]
        mod = float(rng.uniform(0.6, 1.4))
        sign = 1.0
        if sp_reg.kind == "cap_saddle" and rng.random() < 0.5:
            sign = -1.0
        eps = sp_reg.eps_stretch
        if sp_reg.kind == "cap_saddle":
            eps = sp_reg.eps_stretch * float(rng.uniform(0.5, 1.6))
        local = replace(spec, plate=replace(spec.plate, eps_stretch=eps))
        b0j = background_curvature(sp_reg.kind, Xf, Yf, sp_reg.params, mod=mod, sign=sign)
        skpj, skmj, _ = _make_bilayer(local, b0j)
        p0 = _press_field(poses, xy)
        for amp in (0.5, 1.0, 1.5, 2.5):
            p = _normalise(p0, cal.G0, cal.q_target) * float(amp)
            sol = skpj.solve(p)
            Yavg, _ = _bilayer_obs(skpj, skmj, sol, p)
            qb = _peak_of(Yavg).reshape(-1)
            gap_max = max(gap_max, float(np.abs(qb - Gb @ p).max()))
            n_frames += 1
    delta_b = 1.5 * gap_max + 3.0 * cal.noise_sigma
    return {
        "spec": spec,
        "Gb": Gb,
        "z": float(z),
        "gap": float(gap_max),
        "delta_b": float(delta_b),
        "g_nframes": n_frames * 1,  # number of domain frames
        "delta_ratio": float(delta_b / cal.delta_tot),
    }


def bilayer_frame(smp, bil: Dict[str, object], cal) -> Dict[str, object]:
    spec = bil["spec"]
    Gb = bil["Gb"]
    delta_b = float(bil["delta_b"])
    local = replace(spec, plate=replace(spec.plate, eps_stretch=smp.meta["eps_stretch"]))
    skp, skm, _ = _make_bilayer(local, smp.b0)
    sol = skp.solve(smp.p_true)
    Yavg, Ydif = _bilayer_obs(skp, skm, sol, smp.p_true)

    rng = np.random.default_rng(int(smp.seed) + 999)
    a = _noisy_tensor(Yavg, cal.noise_sigma, rng)
    b = _noisy_tensor(Yavg, cal.noise_sigma, rng)
    Yn = np.stack([0.5 * (a[i] + b[i]) for i in range(3)], axis=-1)

    t0 = time.perf_counter()
    qb = _peak_of(Yn).reshape(-1)
    qlo = np.clip(qb - delta_b, 0.0, None)
    qhi = qb + delta_b
    fb = certify_force_envelope(Gb, Gb, qlo, qhi)
    ms = (time.perf_counter() - t0) * 1e3
    return {
        "fb": fb,
        "ms": float(ms),
        "qbar_max": float(qb.max()),
        "delta_b_over_qmax": float(delta_b / max(float(qb.max()), 1e-300)),
        "Ydif_peak": float(_peak_of(Ydif).max()),
    }


# --------------------------------------------------------------------------- #
# per-frame, per-scheme evaluation
# --------------------------------------------------------------------------- #
def _base_row(smp, idx: int, key: str, scheme: str, cal) -> Dict[str, object]:
    return {
        "regime": key,
        "scheme": scheme,
        "sample_index": idx,
        "adversarial": bool(smp.adversarial),
        "seed": int(smp.seed),
        "F_true": float(smp.F_true),
        "delta_tot": float(cal.delta_tot),
        "delta_over_qmax": float(cal.meta["delta_over_qmax"]),
    }


def _score_row(row: Dict[str, object], F_lb, F_ub, F_true: float) -> None:
    row["F_lb"] = F_lb
    row["F_ub"] = F_ub
    if F_lb is None or F_ub is None:
        row["status"] = row.get("status") or "NO_BOUNDS"
        return
    row["ratio"] = (F_ub / F_lb) if F_lb > 0 else None
    row["width_rel"] = (F_ub - F_lb) / max(F_true, 1e-300)
    row["covered"] = bool(F_lb <= F_true <= F_ub)
    row["F_lb_positive"] = bool(F_lb > 0.0)


def _cert_fields(row: Dict[str, object], cert_lo, cert_hi, prefix: str = "") -> None:
    if cert_lo is not None:
        row[f"gap{prefix}_lb"] = cert_lo.gap
        row[f"rel_gap{prefix}_lb"] = cert_lo.rel_gap
        row[f"scale{prefix}_lb"] = cert_lo.scaling
        row[f"fallback{prefix}_lb"] = bool(cert_lo.fallback_ub)
    if cert_hi is not None:
        row[f"gap{prefix}_ub"] = cert_hi.gap
        row[f"rel_gap{prefix}_ub"] = cert_hi.rel_gap
        row[f"scale{prefix}_ub"] = cert_hi.scaling
        row[f"fallback{prefix}_ub"] = bool(cert_hi.fallback_ub)


def run_regime(key: str, verbose: bool = True) -> List[Dict[str, object]]:
    cal = calibrate_composite(key)
    samples, cal = generate_composite_samples(key, cal)
    test = [s for s in samples if s.split == "test"]
    if verbose:
        print(f"[{key}] test={len(test)} delta={cal.delta_tot:.4g} "
              f"delta/qmax={cal.meta['delta_over_qmax']:.3f}")

    bil = prepare_bilayer(key, cal)
    if verbose:
        print(f"[{key}] bilayer: gap={bil['gap']:.4g} delta_b={bil['delta_b']:.4g} "
              f"delta_b/delta={bil['delta_ratio']:.4f}")

    rows: List[Dict[str, object]] = []
    for idx, smp in enumerate(test):
        M = smp.Y11.shape[0]
        field = TensorField(smp.Y11, smp.Y12, smp.Y22,
                            delta_tot=cal.delta_tot, h=1.0 / (M - 1))

        # ---------- layered baseline (modules 1-4, the current solver) ------
        t0 = time.perf_counter()
        res = GCSolver(
            field,
            SolveOptions(
                delta_tot=cal.delta_tot, kernel=cal.G0, coordinates=smp.xy,
                c2=cal.c2, c3=cal.c3, scheme="A", policy="abstain", r_safe=1.25,
            ),
        ).solve()
        ms_layered = (time.perf_counter() - t0) * 1e3
        fb = res.downstream.force
        row = _base_row(smp, idx, key, "layered", cal)
        row["status"] = res.status
        row["F_lb_lp"] = fb.f_lb_lp
        row["F_ub_lp"] = fb.f_ub_lp
        row["F_lb_cert_ok"] = bool(fb.cert_lb is not None and fb.cert_lb.ok)
        row["F_ub_cert_ok"] = bool(fb.cert_ub is not None and fb.cert_ub.ok)
        row["ms"] = float(ms_layered)
        row["lp_ms"] = float(res.timings.get("module4_ms", float("nan")))
        row["cert_ms"] = None
        _cert_fields(row, fb.cert_lb, fb.cert_ub)
        _score_row(row, fb.f_lb, fb.f_ub, float(smp.F_true))
        rows.append(row)

        # ---------- joint LP ------------------------------------------------
        graph = build_edge_graph(field, cal.delta_tot, scheme="A", c2=cal.c2, c3=cal.c3)
        lo, hi = _q_bounds(field, res, M)
        t0 = time.perf_counter()
        jr = solve_joint_force(graph.drift, graph.w, graph.eu, graph.ev,
                               lo, hi, cal.G0, cal.G0, certify=True)
        ms_joint = (time.perf_counter() - t0) * 1e3
        row = _base_row(smp, idx, key, "joint", cal)
        row["status"] = jr.status
        row["F_lb_lp"] = jr.f_lb_lp
        row["F_ub_lp"] = jr.f_ub_lp
        row["F_lb_cert_ok"] = bool(jr.cert_lb is not None and jr.cert_lb.ok)
        row["F_ub_cert_ok"] = bool(jr.cert_ub is not None and jr.cert_ub.ok)
        row["lp_ms"] = float(jr.lp_ms)
        row["cert_ms"] = float(jr.cert_ms)
        row["n_vars"] = int(jr.n_vars)
        row["n_rows"] = int(jr.n_rows)
        row["ms"] = float(ms_joint)
        _cert_fields(row, jr.cert_lb, jr.cert_ub)
        _score_row(row, jr.f_lb, jr.f_ub, float(smp.F_true))
        rows.append(row)

        # ---------- single-layer + 1 anchor --------------------------------
        q_obs = _peak_of(np.stack([smp.Y11, smp.Y12, smp.Y22], axis=-1)).ravel()
        corners = [0, M - 1, M * (M - 1), M * M - 1]
        anc = int(min(corners, key=lambda u: q_obs[u]))
        anc_val = float(q_obs[anc])
        t0 = time.perf_counter()
        ar = solve_joint_force(graph.drift, graph.w, graph.eu, graph.ev,
                               lo, hi, cal.G0, cal.G0,
                               anchor_node=anc, anchor_value=anc_val, certify=True)
        ms_anchor = (time.perf_counter() - t0) * 1e3
        zr = solve_joint_force(graph.drift, graph.w, graph.eu, graph.ev,
                               lo, hi, cal.G0, cal.G0,
                               anchor_node=anc, anchor_value=0.0, certify=False)
        gauge = _gauge_diagnostics(field, graph, res, lo, hi)
        row = _base_row(smp, idx, key, "anchor", cal)
        row["status"] = ar.status
        row["F_lb_lp"] = ar.f_lb_lp
        row["F_ub_lp"] = ar.f_ub_lp
        row["F_lb_cert_ok"] = bool(ar.cert_lb is not None and ar.cert_lb.ok)
        row["F_ub_cert_ok"] = bool(ar.cert_ub is not None and ar.cert_ub.ok)
        row["lp_ms"] = float(ar.lp_ms)
        row["cert_ms"] = float(ar.cert_ms)
        row["n_vars"] = int(ar.n_vars)
        row["n_rows"] = int(ar.n_rows)
        row["ms"] = float(ms_anchor)
        row["anchor_node"] = anc
        row["anchor_value"] = anc_val
        row["anchor_q_over_delta"] = float(anc_val / max(cal.delta_tot, 1e-300))
        row["anchor_zero_status"] = zr.status
        row.update(gauge)
        _cert_fields(row, ar.cert_lb, ar.cert_ub)
        _score_row(row, ar.f_lb, ar.f_ub, float(smp.F_true))
        rows.append(row)

        # ---------- bilayer differential -----------------------------------
        bf = bilayer_frame(smp, bil, cal)
        fbo = bf["fb"]
        row = _base_row(smp, idx, key, "bilayer", cal)
        row["status"] = fbo.status
        row["F_lb_lp"] = fbo.f_lb_lp
        row["F_ub_lp"] = fbo.f_ub_lp
        row["F_lb_cert_ok"] = bool(fbo.cert_lb is not None and fbo.cert_lb.ok)
        row["F_ub_cert_ok"] = bool(fbo.cert_ub is not None and fbo.cert_ub.ok)
        row["ms"] = float(bf["ms"])
        row["delta_b"] = float(bil["delta_b"])
        row["delta_b_over_qmax"] = float(bf["delta_b_over_qmax"])
        row["bilayer_domain_gap"] = float(bil["gap"])
        row["qbar_max"] = float(bf["qbar_max"])
        _cert_fields(row, fbo.cert_lb, fbo.cert_ub)
        _score_row(row, fbo.f_lb, fbo.f_ub, float(smp.F_true))
        rows.append(row)

        if verbose and (idx % 10 == 9 or idx == len(test) - 1):
            def _r(s):
                sub = [x for x in rows if x["scheme"] == s and x["sample_index"] == idx][0]
                return "N/A" if not sub.get("ratio") else f"{sub['ratio']:.2f}"
            print(f"    [{key}] {idx + 1:2d}/{len(test)} ratio: layered {_r('layered')} "
                  f"joint {_r('joint')} anchor {_r('anchor')} bilayer {_r('bilayer')} "
                  f"anchor_zero={zr.status}")
    return rows


# --------------------------------------------------------------------------- #
# summary
# --------------------------------------------------------------------------- #
def _median(vals: Sequence[float]) -> Optional[float]:
    v = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.median(v)) if v else None


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    keys = []
    for r in rows:
        k = (r["regime"], r["scheme"])
        if k not in keys:
            keys.append(k)
    for regime, scheme in keys:
        sub = [r for r in rows if r["regime"] == regime and r["scheme"] == scheme]
        n = len(sub)
        cert = [r for r in sub if r.get("status") == "CERTIFIED" and r.get("F_lb") is not None]
        ratios = [r["ratio"] for r in cert if r.get("ratio")]
        widths = [r["width_rel"] for r in cert if r.get("width_rel") is not None]
        covered = sum(1 for r in cert if r.get("covered"))
        pos = sum(1 for r in cert if r.get("F_lb_positive"))
        lp = _median([r.get("lp_ms") for r in cert])
        cm = _median([r.get("cert_ms") for r in cert])
        ms = _median([r.get("ms") for r in sub])
        gaps = [abs(r["gap_ub"]) for r in cert if r.get("gap_ub") is not None]
        rels = [r["rel_gap_ub"] for r in cert if r.get("rel_gap_ub") is not None]
        rat_ok = sum(
            1 for r in cert
            if r.get("F_lb_cert_ok") and r.get("F_ub_cert_ok")
        )
        out.append({
            "regime": regime,
            "scheme": scheme,
            "n_frames": n,
            "n_covered": covered,
            "coverage": (covered / len(cert)) if cert else None,
            "n_certified": len(cert),
            "certified_rate": (len(cert) / n) if n else None,
            "n_F_lb_pos": pos,
            "median_ratio": _median(ratios),
            "min_ratio": min(ratios) if ratios else None,
            "max_ratio": max(ratios) if ratios else None,
            "median_width_rel": _median(widths),
            "mean_width_rel": float(np.mean(widths)) if widths else None,
            "median_ms": ms,
            "median_lp_ms": lp,
            "median_cert_ms": cm,
            "rational_ok_rate": (rat_ok / len(cert)) if cert else None,
            "median_abs_gap": _median(gaps),
            "median_rel_gap": _median(rels),
            "note": _note(scheme),
        })
    return out


def _note(scheme: str) -> str:
    if scheme == "layered":
        return "M1-M3 intervals + OE-LP (A=B=G0); module4 ms included in ms"
    if scheme == "joint":
        return "single LP (q,p): graph arcs + spectral brackets + q=G0 p; rational certs"
    if scheme == "anchor":
        return "joint LP + 1 corner pinned at its measured amplitude; literal q=0 infeasible (see anchor_zero_status)"
    if scheme == "bilayer":
        return "mean of zeta=+-t/2 surfaces (linear curvature term cancelled), own kernel + radius, direct OE-LP"
    return ""


def _write(path: str, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    print("wrote", path, f"({len(rows)} rows)")


def main(regimes: Sequence[str] = ("A", "B")) -> None:
    all_rows: List[Dict[str, object]] = []
    for key in regimes:
        all_rows.extend(run_regime(key))
    summary = summarize(all_rows)
    _write(os.path.join(HERE, "joint_lp_diagnostic.csv"), all_rows, FIELDS)
    _write(os.path.join(HERE, "joint_lp_diagnostic_summary.csv"), summary, SUMMARY_FIELDS)

    print("\n=== Joint-LP bandwidth diagnosis (test split, median) ===")
    print(f"{'regime':6s}{'scheme':9s}{'cov':>6s}{'F>0':>5s}{'med_ratio':>10s}"
          f"{'min':>7s}{'max':>7s}{'width':>8s}{'ms':>8s}{'lp_ms':>7s}{'cert_ms':>8s}")
    f = lambda v, fmt="{:.2f}": "  NA  " if v is None else fmt.format(v)
    for s in summary:
        print(f"{s['regime']:6s}{s['scheme']:9s}{f(s['coverage']):>6s}{s['n_F_lb_pos']:>5d}"
              f"{f(s['median_ratio']):>10s}{f(s['min_ratio']):>7s}{f(s['max_ratio']):>7s}"
              f"{f(s['median_width_rel']):>8s}{f(s['median_ms'], '{:.0f}'):>8s}"
              f"{f(s['median_lp_ms'], '{:.1f}'):>7s}{f(s['median_cert_ms'], '{:.0f}'):>8s}")

    print("\n=== anchor detail ===")
    for key in regimes:
        sub = [r for r in all_rows if r["regime"] == key and r["scheme"] == "anchor"]
        zs: Dict[str, int] = {}
        for r in sub:
            zs[str(r.get("anchor_zero_status"))] = zs.get(str(r.get("anchor_zero_status")), 0) + 1
        print(f"[{key}] literal q(anchor)=0 status: {zs}; "
              f"anchor q_obs/delta max={max(r['anchor_q_over_delta'] for r in sub):.3f}; "
              f"gauge C width med={np.median([r['gauge_c_width'] for r in sub]):.4g} "
              f"-> anchored {np.median([r['gauge_c_anchor_width'] for r in sub]):.4g}, "
              f"mean bracket shrink={np.mean([r['gauge_bracket_shrink'] for r in sub]):.4f}")


if __name__ == "__main__":
    main()

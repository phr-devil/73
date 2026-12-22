"""Six-method fair geometry ablation on the 3D solid hyperelastic bilayer benchmark.

Every method sees the *same* test frames (noisy top-skin Green--Lagrange
increment tensor on the fixed ``8 x 8`` sensor grid), the *same* offline
calibration (``G0, delta_tot, c2, c3`` from :mod:`benchmarks.fem3d.problem`) and
the *same* truth (the applied contact load ``F_true = sum(p)``).

Methods
-------
``no_geom``      No-Geom Robust LP: scalar amplitude field ``q = max(lam_max,0)``
                 with a calibrated additive error radius ``delta_tot``; robust
                 LP ``q - delta <= G0 p <= q + delta``, ``p >= 0`` with exact
                 rational dual certificates (:func:`certify_force_envelope`).

                 SCOPE / FAIRNESS NOTE (phase 4 audit): ``delta_tot`` is a
                 *scalar-amplitude* radius calibrated on 12 near-nominal frames
                 (b mod 0.95-1.05).  ``no_geom`` applies it to the scalar peak
                 ``q`` -- consistent with that calibration.  ``gauss_only`` /
                 ``gc_global`` apply the *same numeric* delta to each tensor
                 component Y11/Y12/Y22 and propagate through the 2x2 spectrum
                 (``TensorField.q_sets``); this pushes more node lower bounds
                 to 0 and widens ``F_LB``.  Hence the two families use different
                 uncertainty *sets*, not different geometry strength; the
                 ``F_UB/F_LB`` ratios are NOT directly comparable across them.
                 See handoff doc section 9.  Also, delta is calibrated on
                 near-nominal curvature and does NOT cover the full test-domain
                 curvature spread (regime B: 16% of frames exceed delta, up to
                 4x) -- a shared calibration limitation of all six methods.
``gauss_only``   Gauss-Only: exact single-point dual-spectrum set (both
                 eigenvalues of the 2x2 tensor, rational outward brackets,
                 module 1 of ``gcglobal``) but **no** cross-node Codazzi graph --
                 the per-node interval hull is fed to the same OE-LP.
``gc_global``    GC-Global (single-layer): full pipeline, module 1 spectral set ->
                 module 2 Codazzi edge graph -> module 3 C-space intersection and
                 back-substitution -> module 4 OE-LP force envelope.
``gc_anchor``    GC-Global + far-field anchor: the joint LP over ``(q, p)`` with
                 the graph arcs, the module-1 brackets and one mechanically
                 isolated sensor (least-loaded grid corner) pinned at its
                 measured amplitude.
``bilayer_diff`` Bilayer Differential: the *difference* of the two faces of the
                 sensing layer ``E_top - E_interface`` (the common membrane /
                 Poisson mode cancels, the through-thickness gradient remains);
                 own calibrated kernel ``Gb`` and own radius ``delta_b``; OE-LP.
``nls``          Non-negative least squares inversion of ``G0`` with a
                 Gauss--Newton (delta-method) 95 % interval.
``mlp_cf``       MLP (2 hidden layers, tanh) on the raw tensor field trained on
                 the shared offline calibration pool only, with a 4-fold
                 cross-conformal 95 % interval on ``log F``.

Outputs
-------
``benchmarks/fem3d/fem3d_ablation_raw.csv``      per frame x method rows
``benchmarks/fem3d/fem3d_ablation_summary.csv``  per regime x method summary
``benchmarks/fem3d/fem3d_safety_curve.csv``      physical safety threshold sweep

Run: ``python -m benchmarks.fem3d.ablation``
"""

from __future__ import annotations

import csv
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear
from sklearn.neural_network import MLPRegressor

from gcglobal import GCSolver, SolveOptions
from gcglobal.codazzi import build_edge_graph
from gcglobal.downstream import certify_force_envelope, certify_safety_threshold
from gcglobal.jointlp import solve_joint_force
from gcglobal.tensors import TensorField

from .problem import (
    NX_BENCH,
    SENSOR_H,
    Calibration3D,
    Sample3D,
    load_regime,
    peak_amplitude,
)

HERE = os.path.dirname(os.path.abspath(__file__))
R_SAFE = 1.25
Z95 = 1.959963984540054
THRESHOLD_RATIOS = (0.5, 0.8, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)

METHODS = ("no_geom", "gauss_only", "gc_global", "gc_anchor", "bilayer_diff",
           "nls", "mlp_cf")
LABELS = {
    "no_geom": "No-Geom Robust LP",
    "gauss_only": "Gauss-Only",
    "gc_global": "GC-Global (Single-Layer)",
    "gc_anchor": "GC-Global+Far-Field Anchor",
    "bilayer_diff": "Bilayer Differential",
    "nls": "NLS",
    "mlp_cf": "MLP-Conformal",
}


# --------------------------------------------------------------------------- #
# small helpers
# --------------------------------------------------------------------------- #
def _field(smp: Sample3D, cal: Calibration3D) -> TensorField:
    return TensorField(smp.Y11, smp.Y12, smp.Y22, delta_tot=cal.delta_tot, h=SENSOR_H)


def _outward(lo, hi) -> Tuple[float, float]:
    return math.nextafter(float(lo), -math.inf), math.nextafter(float(hi), math.inf)


def _q_bounds(field: TensorField, res, M: int, q_obs: np.ndarray = None,
              delta: float = 0.0) -> Tuple[np.ndarray, np.ndarray, int]:
    """Per-node single-branch bracket (module-1 set, disambiguated as in module 3).

    A node whose module-1 spectral set is empty (no admissible eigenvalue pair
    inside the sensor box) falls back to the robust scalar bracket
    ``[q - delta, q + delta]``; the number of such nodes is returned so the
    fallback is visible in the raw CSV.
    """
    q_sets = field.q_sets(0)
    qlo, qhi, _ = res.q_arrays
    qlo = qlo.ravel()
    qhi = qhi.ravel()
    n = M * M
    lo = np.empty(n)
    hi = np.empty(n)
    n_fallback = 0
    for u in range(n):
        ivs = q_sets[u]
        if len(ivs) == 0:
            n_fallback += 1
            q = float(q_obs[u]) if q_obs is not None else 0.0
            lo[u], hi[u] = max(q - float(delta), 0.0), q + float(delta)
            continue
        if len(ivs) == 1:
            a, b = ivs[0]
            lo[u], hi[u] = _outward(a, b)
            continue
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
    return lo, hi, n_fallback


def _obs_tensor(smp: Sample3D) -> np.ndarray:
    return np.stack([smp.Y11, smp.Y12, smp.Y22], axis=-1)


def _obs_q(smp: Sample3D) -> np.ndarray:
    return peak_amplitude(_obs_tensor(smp)).reshape(-1)


# --------------------------------------------------------------------------- #
# method: No-Geom Robust LP
# --------------------------------------------------------------------------- #
def run_no_geom(smp: Sample3D, cal: Calibration3D) -> Dict[str, object]:
    t0 = time.perf_counter()
    q = _obs_q(smp)
    qlo = np.clip(q - cal.delta_tot, 0.0, None)
    qhi = q + cal.delta_tot
    fb = certify_force_envelope(cal.G0, cal.G0, qlo, qhi)
    ms = (time.perf_counter() - t0) * 1e3
    return {
        "status": fb.status, "F_lb": fb.f_lb, "F_ub": fb.f_ub,
        "cert_ok": bool(fb.cert_lb is not None and fb.cert_ub is not None
                        and fb.cert_lb.ok and fb.cert_ub.ok),
        "ms": ms, "core_ms": None, "verdict": None,
    }


# --------------------------------------------------------------------------- #
# method: Gauss-Only (single-point dual spectrum, no graph)
# --------------------------------------------------------------------------- #
def run_gauss_only(smp: Sample3D, cal: Calibration3D) -> Dict[str, object]:
    field = _field(smp, cal)
    t0 = time.perf_counter()
    sets = field.q_sets()
    n = field.n_nodes
    lo = np.zeros(n)
    hi = np.zeros(n)
    empty = 0
    two_branch = 0
    for u in range(n):
        ivs = sets[u]
        if not ivs:
            empty += 1
            continue
        if len(ivs) > 1:
            two_branch += 1
        a = min(float(iv[0]) for iv in ivs)
        b = max(float(iv[1]) for iv in ivs)
        lo[u], hi[u] = _outward(a, b)
    if empty:
        return {"status": "INFEASIBLE", "F_lb": None, "F_ub": None,
                "cert_ok": False, "ms": (time.perf_counter() - t0) * 1e3,
                "core_ms": None, "verdict": None, "empty_nodes": empty,
                "two_branch_nodes": two_branch}
    fb = certify_force_envelope(cal.G0, cal.G0, lo, hi)
    ms = (time.perf_counter() - t0) * 1e3
    return {
        "status": fb.status, "F_lb": fb.f_lb, "F_ub": fb.f_ub,
        "cert_ok": bool(fb.cert_lb is not None and fb.cert_ub is not None
                        and fb.cert_lb.ok and fb.cert_ub.ok),
        "ms": ms, "core_ms": None, "verdict": None,
        "empty_nodes": empty, "two_branch_nodes": two_branch,
    }


# --------------------------------------------------------------------------- #
# methods: GC-Global and GC-Global + far-field anchor
# --------------------------------------------------------------------------- #
def run_gc(smp: Sample3D, cal: Calibration3D) -> Tuple[Dict[str, object], Dict[str, object]]:
    field = _field(smp, cal)
    M = field.M
    t0 = time.perf_counter()
    res = GCSolver(
        field,
        SolveOptions(delta_tot=cal.delta_tot, kernel=cal.G0, coordinates=smp.xy,
                     c2=cal.c2, c3=cal.c3, scheme="A", policy="abstain", r_safe=R_SAFE),
    ).solve()
    ms_gc = (time.perf_counter() - t0) * 1e3
    fb = res.downstream.force if res.downstream is not None else None
    out_gc: Dict[str, object] = {
        "status": res.status,
        "c_status": res.c_status,
        "F_lb": None if fb is None else fb.f_lb,
        "F_ub": None if fb is None else fb.f_ub,
        "cert_ok": bool(fb is not None and fb.cert_lb is not None and fb.cert_ub is not None
                        and fb.cert_lb.ok and fb.cert_ub.ok),
        "ms": ms_gc, "core_ms": res.core_ms,
        "verdict": None if res.downstream is None else res.downstream.verdict,
        "n_certified_nodes": int(sum(1 for c in res.node_certs if c.status == "CERTIFIED")),
        "n_abstained_nodes": len(res.abstained_nodes),
    }

    # ---- + far-field anchor (joint LP with one isolated corner pinned)
    graph = build_edge_graph(field, cal.delta_tot, scheme="A", c2=cal.c2, c3=cal.c3)
    q_obs = _obs_q(smp)
    lo, hi, n_fallback = _q_bounds(field, res, M, q_obs=q_obs, delta=cal.delta_tot)
    corners = [0, M - 1, M * (M - 1), M * M - 1]
    anc = int(min(corners, key=lambda u: q_obs[u]))
    t0 = time.perf_counter()
    jr = solve_joint_force(graph.drift, graph.w, graph.eu, graph.ev, lo, hi,
                           cal.G0, cal.G0, anchor_node=anc,
                           anchor_value=float(q_obs[anc]), certify=True)
    ms_j = (time.perf_counter() - t0) * 1e3
    out_an: Dict[str, object] = {
        "status": jr.status,
        "F_lb": jr.f_lb, "F_ub": jr.f_ub,
        "cert_ok": bool(jr.cert_lb is not None and jr.cert_ub is not None
                        and jr.cert_lb.ok and jr.cert_ub.ok),
        "ms": ms_gc + ms_j, "core_ms": None, "verdict": "JOINT_ANCHOR",
        "anchor_node": anc, "anchor_value": float(q_obs[anc]),
        "lp_ms": float(jr.lp_ms), "cert_ms": float(jr.cert_ms),
        "q_fallback_nodes": int(n_fallback),
    }
    return out_gc, out_an


# --------------------------------------------------------------------------- #
# method: bilayer differential channel
# --------------------------------------------------------------------------- #
def run_bilayer(smp: Sample3D, cal: Calibration3D) -> Dict[str, object]:
    t0 = time.perf_counter()
    Yd = np.stack([smp.Qb11, smp.Qb12, smp.Qb22], axis=-1)
    qd = peak_amplitude(Yd).reshape(-1)
    qlo = np.clip(qd - cal.delta_b, 0.0, None)
    qhi = qd + cal.delta_b
    fb = certify_force_envelope(cal.Gb, cal.Gb, qlo, qhi)
    ms = (time.perf_counter() - t0) * 1e3
    return {
        "status": fb.status, "F_lb": fb.f_lb, "F_ub": fb.f_ub,
        "cert_ok": bool(fb.cert_lb is not None and fb.cert_ub is not None
                        and fb.cert_lb.ok and fb.cert_ub.ok),
        "ms": ms, "core_ms": None, "verdict": "BILAYER_OE_LP",
        "qbar_max": float(qd.max()),
    }


# --------------------------------------------------------------------------- #
# method: NLS + delta-method interval
# --------------------------------------------------------------------------- #
def run_nls(smp: Sample3D, cal: Calibration3D) -> Dict[str, object]:
    G, q = cal.G0, _obs_q(smp)
    n, k = G.shape
    t0 = time.perf_counter()
    sol = lsq_linear(G, q, bounds=(0.0, np.inf), method="bvls", tol=1e-12)
    p_hat = np.maximum(sol.x, 0.0)
    res = G @ p_hat - q
    dof = max(n - k, 1)
    sigma2 = float(res @ res) / dof
    act = p_hat > 1e-15
    cov_F = np.nan
    if act.any():
        Ga = G[:, act]
        try:
            C = np.linalg.pinv(Ga.T @ Ga) * sigma2
        except np.linalg.LinAlgError:
            C = None
        if C is not None:
            cov_F = float(np.ones(act.sum()) @ C @ np.ones(act.sum()))
    F = float(p_hat.sum())
    sF = Z95 * float(np.sqrt(max(cov_F, 0.0))) if np.isfinite(cov_F) else 0.0
    ms = (time.perf_counter() - t0) * 1e3
    xs, ys = smp.xy
    return {
        "status": "POINT", "F_lb": max(F - sF, 0.0), "F_ub": F + sF,
        "F_mid": F, "cert_ok": None, "ms": ms, "core_ms": None, "verdict": "POINT",
        "sigma_rel": sF / max(F, 1e-300),
    }


# --------------------------------------------------------------------------- #
# method: MLP-Conformal
# --------------------------------------------------------------------------- #
@dataclass
class MLPModel:
    net: MLPRegressor
    bands: Dict[float, np.ndarray] = field(default_factory=dict)
    resid_std: np.ndarray = None
    n_fit: int = 0
    n_cal: int = 0
    note: str = ""

    def predict(self, smp: Sample3D) -> Tuple[float, float, float]:
        out = self.net.predict(_features(smp).reshape(1, -1))[0]
        return float(np.exp(out[0])), float(out[1]), float(out[2])


def _features(smp: Sample3D) -> np.ndarray:
    return np.concatenate([smp.Y11.ravel(), smp.Y12.ravel(), smp.Y22.ravel()])


def _targets(smp: Sample3D) -> np.ndarray:
    xc, yc = smp.centroid_true
    return np.array([np.log(max(smp.F_true, 1e-300)), xc, yc])


def _fit_mlp(X: np.ndarray, Y: np.ndarray, seed: int) -> MLPRegressor:
    net = MLPRegressor(hidden_layer_sizes=(64, 32), activation="tanh", solver="adam",
                       learning_rate_init=3e-3, max_iter=3000, random_state=seed,
                       early_stopping=False, tol=1e-9)
    net.fit(X, Y)
    return net


def _conformal_quantile(abs_resid: np.ndarray, level: float) -> np.ndarray:
    n = abs_resid.shape[0]
    k = min(int(np.ceil((n + 1) * level)), n)
    return np.sort(abs_resid, axis=0)[k - 1]


def build_mlp_cf(pool: Sequence[Sample3D], seed: int = 20261212) -> MLPModel:
    """4-fold cross-conformal MLP on the shared offline calibration pool only."""
    X = np.stack([_features(s) for s in pool])
    Y = np.stack([_targets(s) for s in pool])
    K = 4
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    oof = np.zeros_like(Y)
    for f in range(K):
        te = idx[f::K]
        tr = np.setdiff1d(idx, te)
        net = _fit_mlp(X[tr], Y[tr], seed + 10 + f)
        oof[te] = Y[te] - net.predict(X[te])
    net_full = _fit_mlp(X, Y, seed + 3)
    abs_oof = np.abs(oof)
    return MLPModel(net=net_full, resid_std=np.std(oof, axis=0),
                    bands={0.95: _conformal_quantile(abs_oof, 0.95),
                           0.99: _conformal_quantile(abs_oof, 0.99)},
                    n_fit=len(X), n_cal=len(X), note=f"{K}-fold cross-conformal")


def run_mlp(smp: Sample3D, model: MLPModel, level: float = 0.95) -> Dict[str, object]:
    t0 = time.perf_counter()
    F, xc, yc = model.predict(smp)
    q = model.bands[level]
    F_lo, F_hi = F * float(np.exp(-q[0])), F * float(np.exp(q[0]))
    ms = (time.perf_counter() - t0) * 1e3
    return {
        "status": "POINT", "F_lb": float(max(F_lo, 0.0)), "F_ub": float(max(F_hi, F_lo)),
        "F_mid": float(F), "cert_ok": None, "ms": ms, "core_ms": None,
        "verdict": "CONFORMAL", "n_fit": model.n_fit, "n_cal": model.n_cal,
    }


# --------------------------------------------------------------------------- #
# scoring / statistics
# --------------------------------------------------------------------------- #
RAW_FIELDS = [
    "regime", "method", "method_label", "sample_index", "adversarial", "seed", "tag",
    "F_true", "xc_true", "yc_true", "F_safe_design",
    "w_over_t", "q_clean_max", "model_residual_over_delta",
    "status", "verdict", "F_lb", "F_ub", "F_mid",
    "covered", "F_err_rel", "F_width_rel", "ratio", "cert_ok",
    "safe_decision", "truly_unsafe", "false_safe",
    "ms", "core_ms", "q_fallback_nodes",
]

SUMMARY_FIELDS = [
    "regime", "method", "method_label", "n_test", "n_adv",
    "n_interval", "coverage_n", "n_covered", "coverage", "coverage_ci_lo", "coverage_ci_hi",
    "coverage_random_n", "coverage_random", "coverage_adv_n", "coverage_adv",
    "n_ratio", "median_ratio", "median_ratio_ci_lo", "median_ratio_ci_hi",
    "median_width_rel", "mean_width_rel",
    "F_safe_design", "n_accept_safe", "accept_rate", "n_truly_unsafe",
    "n_false_safe", "false_safe_rate", "n_truly_safe", "false_alarm_rate",
    "abstain_rate", "certified_rate", "rational_ok_rate",
    "median_ms", "median_core_ms", "note",
]

CURVE_FIELDS = [
    "regime", "method", "method_label", "F_safe_over_F_true", "n_frames",
    "n_accept_safe", "n_certified_unsafe", "n_abstain",
    "accept_rate", "unsafe_detect_rate", "abstain_rate", "false_safe_rate",
    "n_truly_unsafe", "n_false_safe", "n_truly_safe", "false_alarm_rate", "note",
]


def _wilson(k: int, n: int, z: float = Z95) -> Tuple[Optional[float], Optional[float]]:
    if n <= 0:
        return None, None
    p = k / n
    den = 1.0 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, mid - half), min(1.0, mid + half)


def _boot_median_ci(vals: Sequence[float], seed: int = 12345, n_boot: int = 1000,
                   level: float = 0.95):
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if v.size == 0:
        return None, None
    if v.size == 1:
        return float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    med = np.median(rng.choice(v, size=(n_boot, v.size), replace=True), axis=1)
    lo = float(np.quantile(med, (1 - level) / 2))
    hi = float(np.quantile(med, 1 - (1 - level) / 2))
    return lo, hi


def _safe_decision(F_lb, F_ub, F_safe) -> str:
    if F_lb is None or F_ub is None:
        return "NO_INTERVAL"
    return certify_safety_threshold(float(F_lb), float(F_ub), float(F_safe))


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def evaluate_regime(key: str, nx: int = NX_BENCH, verbose: bool = True):
    cal, samples = load_regime(key, nx)
    pool = [s for s in samples if s.split == "calib"]
    test = [s for s in samples if s.split == "test"]
    model = build_mlp_cf(pool, seed=20261212 + ord(key))
    F_safe_design = float(cal.meta.get("F_nominal", 0.0))
    if verbose:
        print(f"[{key}] test={len(test)} (adv={sum(1 for s in test if s.adversarial)}) "
              f"pool={len(pool)} F_safe_design={F_safe_design:.4g} "
              f"F_true med={np.median([s.F_true for s in test]):.4g} "
              f"delta/qmax={cal.meta['delta_over_qmax']:.3f} "
              f"delta_b/qb={cal.meta['delta_b_over_qmax_b']:.3f}")

    rows: List[Dict[str, object]] = []
    for idx, smp in enumerate(test):
        gc_out, an_out = run_gc(smp, cal)
        preds = {
            "no_geom": run_no_geom(smp, cal),
            "gauss_only": run_gauss_only(smp, cal),
            "gc_global": gc_out,
            "gc_anchor": an_out,
            "bilayer_diff": run_bilayer(smp, cal),
            "nls": run_nls(smp, cal),
            "mlp_cf": run_mlp(smp, model, level=0.95),
        }
        xc, yc = smp.centroid_true
        F_true = smp.F_true
        for name in METHODS:
            m = preds[name]
            F_lb, F_ub = m.get("F_lb"), m.get("F_ub")
            covered = None
            if F_lb is not None and F_ub is not None:
                covered = bool(F_lb - 1e-30 <= F_true <= F_ub * (1 + 1e-12))
            decision = _safe_decision(F_lb, F_ub, F_safe_design)
            row = {
                "regime": key, "method": name, "method_label": LABELS[name],
                "sample_index": idx, "adversarial": bool(smp.adversarial),
                "seed": int(smp.seed), "tag": smp.meta.get("tag"),
                "F_true": F_true, "xc_true": xc, "yc_true": yc,
                "F_safe_design": F_safe_design,
                "w_over_t": smp.meta.get("w_over_t"),
                "q_clean_max": smp.meta.get("q_clean_max"),
                "model_residual_over_delta": smp.meta.get("model_residual_over_delta"),
                "status": m.get("status"), "verdict": m.get("verdict"),
                "F_lb": F_lb, "F_ub": F_ub, "F_mid": m.get("F_mid"),
                "covered": covered,
                "F_err_rel": None if m.get("F_mid") is None else float(
                    (float(m["F_mid"]) - F_true) / max(F_true, 1e-300)),
                "F_width_rel": None if (F_lb is None or F_ub is None) else float(
                    (F_ub - F_lb) / max(F_true, 1e-300)),
                "ratio": None if (F_lb is None or F_ub is None or F_lb <= 0) else float(F_ub / F_lb),
                "cert_ok": m.get("cert_ok"),
                "safe_decision": decision,
                "truly_unsafe": bool(F_true > F_safe_design),
                "false_safe": bool(decision == "CERTIFIED_SAFE" and F_true > F_safe_design),
                "ms": m.get("ms"), "core_ms": m.get("core_ms"),
                "anchor_node": m.get("anchor_node"),
                "anchor_value": m.get("anchor_value"),
                "two_branch_nodes": m.get("two_branch_nodes"),
                "q_fallback_nodes": m.get("q_fallback_nodes"),
                "sigma_rel": m.get("sigma_rel"),
            }
            rows.append(row)
        if verbose and (idx % 20 == 19 or idx == len(test) - 1):
            tail = rows[-len(METHODS):]
            rat = " ".join("{:.2f}".format(r["ratio"]) if r["ratio"] else "NA" for r in tail)
            print(f"    [{key}] {idx+1:3d}/{len(test)} ratio: {rat}")
    return rows, cal, test


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    keys: List[Tuple[str, str]] = []
    for r in rows:
        k = (r["regime"], r["method"])
        if k not in keys:
            keys.append(k)
    for regime, method in keys:
        sub = [r for r in rows if r["regime"] == regime and r["method"] == method]
        n = len(sub)
        with_iv = [r for r in sub if r["F_lb"] is not None and r["F_ub"] is not None]
        cov = [r["covered"] for r in with_iv if r["covered"] is not None]
        k_cov = int(sum(1 for c in cov if c))
        ci_lo, ci_hi = _wilson(k_cov, len(cov))
        cov_rnd = [r["covered"] for r in with_iv
                   if r["covered"] is not None and not r["adversarial"]]
        cov_adv = [r["covered"] for r in with_iv
                   if r["covered"] is not None and r["adversarial"]]
        ratios = [r["ratio"] for r in with_iv if r["ratio"] is not None]
        r_lo, r_hi = _boot_median_ci(ratios)
        widths = [r["F_width_rel"] for r in with_iv if r["F_width_rel"] is not None]
        acc = [r for r in sub if r["safe_decision"] == "CERTIFIED_SAFE"]
        truly_unsafe = [r for r in sub if r["truly_unsafe"]]
        truly_safe = [r for r in sub if not r["truly_unsafe"]]
        n_fs = sum(1 for r in acc if r["false_safe"])
        n_uns_cert = sum(1 for r in sub if r["safe_decision"] == "CERTIFIED_UNSAFE")
        n_abs = sum(1 for r in sub if r["safe_decision"] == "ABSTAIN")
        n_unsafe_det = sum(1 for r in truly_unsafe if r["safe_decision"] == "CERTIFIED_UNSAFE")
        n_false_alarm = sum(1 for r in truly_safe if r["safe_decision"] == "CERTIFIED_UNSAFE")
        ms = [r["ms"] for r in sub if r.get("ms") is not None]
        core = [r["core_ms"] for r in sub if r.get("core_ms") is not None]
        cert = [r["cert_ok"] for r in with_iv if r.get("cert_ok") is not None]
        out.append({
            "regime": regime, "method": method, "method_label": LABELS[method],
            "n_test": n, "n_adv": sum(1 for r in sub if r["adversarial"]),
            "n_interval": len(with_iv), "coverage_n": len(cov),
            "n_covered": k_cov,
            "coverage": (k_cov / len(cov)) if cov else None,
            "coverage_ci_lo": ci_lo, "coverage_ci_hi": ci_hi,
            "coverage_random_n": len(cov_rnd),
            "coverage_random": (sum(1 for c in cov_rnd if c) / len(cov_rnd)) if cov_rnd else None,
            "coverage_adv_n": len(cov_adv),
            "coverage_adv": (sum(1 for c in cov_adv if c) / len(cov_adv)) if cov_adv else None,
            "n_ratio": len(ratios),
            "median_ratio": float(np.median(ratios)) if ratios else None,
            "median_ratio_ci_lo": r_lo, "median_ratio_ci_hi": r_hi,
            "median_width_rel": float(np.median(widths)) if widths else None,
            "mean_width_rel": float(np.mean(widths)) if widths else None,
            "F_safe_design": sub[0]["F_safe_design"] if sub else None,
            "n_accept_safe": len(acc),
            "accept_rate": len(acc) / n if n else None,
            "n_truly_unsafe": len(truly_unsafe),
            "n_false_safe": n_fs,
            "false_safe_rate": (n_fs / len(acc)) if acc else None,
            "n_truly_safe": len(truly_safe),
            "false_alarm_rate": (n_false_alarm / len(truly_safe)) if truly_safe else None,
            "abstain_rate": n_abs / n if n else None,
            "certified_rate": len(with_iv) / n if n else None,
            "rational_ok_rate": (sum(1 for c in cert if c) / len(cert)) if cert else None,
            "median_ms": float(np.median(ms)) if ms else None,
            "median_core_ms": float(np.median(core)) if core else None,
            "note": f"unsafe_detect={n_unsafe_det}/{len(truly_unsafe)}",
        })
    return out


def safety_curve(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    keys: List[Tuple[str, str]] = []
    for r in rows:
        k = (r["regime"], r["method"])
        if k not in keys:
            keys.append(k)
    for regime, method in keys:
        sub = [r for r in rows if r["regime"] == regime and r["method"] == method]
        n_frames = len(sub)
        for s in THRESHOLD_RATIOS:
            n_accept = n_unsafe = n_abstain = 0
            n_truly_unsafe = n_false_safe = n_truly_safe = 0
            for r in sub:
                f_true = float(r["F_true"])
                f_safe = s * f_true
                v = _safe_decision(r["F_lb"], r["F_ub"], f_safe)
                truly_unsafe = f_true > f_safe
                if truly_unsafe:
                    n_truly_unsafe += 1
                else:
                    n_truly_safe += 1
                if v == "CERTIFIED_SAFE":
                    n_accept += 1
                    if truly_unsafe:
                        n_false_safe += 1
                elif v == "CERTIFIED_UNSAFE":
                    n_unsafe += 1
                else:
                    n_abstain += 1
            note = ""
            if n_accept == 0:
                note = "no CERTIFIED_SAFE decisions; false-safe rate undefined (N/A)"
            out.append({
                "regime": regime, "method": method, "method_label": LABELS[method],
                "F_safe_over_F_true": s, "n_frames": n_frames,
                "n_accept_safe": n_accept, "n_certified_unsafe": n_unsafe,
                "n_abstain": n_abstain,
                "accept_rate": n_accept / n_frames,
                "unsafe_detect_rate": (n_unsafe / n_truly_unsafe) if n_truly_unsafe else "N/A",
                "abstain_rate": n_abstain / n_frames,
                "false_safe_rate": (n_false_safe / n_accept) if n_accept else "N/A",
                "n_truly_unsafe": n_truly_unsafe, "n_false_safe": n_false_safe,
                "n_truly_safe": n_truly_safe,
                "false_alarm_rate": (n_unsafe / n_truly_safe) if n_truly_safe else "N/A",
                "note": note,
            })
    return out


def _write(path: str, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in fields})
    print("wrote", path, f"({len(rows)} rows)")


def main(regimes: Sequence[str] = ("A", "B", "C"), nx: int = NX_BENCH) -> None:
    all_rows: List[Dict[str, object]] = []
    for key in regimes:
        rows, cal, test = evaluate_regime(key, nx)
        all_rows.extend(rows)
    summary = summarize(all_rows)
    curve = safety_curve(all_rows)
    _write(os.path.join(HERE, "fem3d_ablation_raw.csv"), all_rows, RAW_FIELDS)
    _write(os.path.join(HERE, "fem3d_ablation_summary.csv"), summary, SUMMARY_FIELDS)
    _write(os.path.join(HERE, "fem3d_safety_curve.csv"), curve, CURVE_FIELDS)

    print("\n=== 3D solid bilayer: fair geometry ablation (test split) ===")
    hdr = (f"{'regime':6s}{'method':13s}{'cov':>7s}{'CI95':>15s}{'F_UB/F_LB':>10s}"
           f"{'width':>8s}{'accept':>7s}{'falseSafe':>10s}{'abstain':>8s}{'ms':>8s}")
    print(hdr)
    for r in summary:
        def f(v, fmt="{:.3f}"):
            return "  NA  " if v is None else fmt.format(v)
        ci = f"[{f(r['coverage_ci_lo'],'{:.2f}')},{f(r['coverage_ci_hi'],'{:.2f}')}]"
        print(f"{r['regime']:6s}{r['method']:13s}{f(r['coverage']):>7s}{ci:>15s}"
              f"{f(r['median_ratio'],'{:.2f}'):>10s}{f(r['median_width_rel'],'{:.2f}'):>8s}"
              f"{f(r['accept_rate']):>7s}{f(r['false_safe_rate']):>10s}"
              f"{f(r['abstain_rate']):>8s}{f(r['median_ms'],'{:.1f}'):>8s}")
    print("\n=== physical safety threshold scan (selected) ===")
    for r in curve:
        if r["F_safe_over_F_true"] in (0.8, 1.0, 1.5, 2.0, 5.0):
            def g(v):
                return v if isinstance(v, str) else "{:.3f}".format(v)
            print(f"{r['regime']:3s}{r['method']:13s}s={r['F_safe_over_F_true']:>4.1f} "
                  f"acc={g(r['accept_rate'])} detect={g(r['unsafe_detect_rate'])} "
                  f"abs={g(r['abstain_rate'])} fs={g(r['false_safe_rate'])}")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="A,B,C")
    ap.add_argument("--nx", type=int, default=NX_BENCH)
    a = ap.parse_args()
    main(tuple(a.regimes.split(",")), nx=a.nx)

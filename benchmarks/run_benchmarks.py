"""Five/six-method, one-protocol audit of GC-Global against strong baselines.

Protocol (identical for every method, which is the whole point):

* data: :mod:`benchmarks.fem_generator` -- an independent nonlinear shell FEM that
  never touches ``gcglobal`` (see :mod:`benchmarks.shell_fem`);
* **the same offline budget**: every method is calibrated on clean frames of the
  regime only, never on the sample under test, and never on the test split;
* **the same forward model**: ``G0`` and ``delta_tot`` are *one* object per
  regime; GC-Global uses them for its exact chain, NLS inverts ``G0`` directly,
  and the MLPs are given the identical calibration frames;
* **the same truth**: the applied FEM contact load.  Nothing about it enters any
  method's input.

Methods
-------
``GC-A``    GC-Global with the first-order component-wise Codazzi stencil.
``GC-B``    GC-Global with the trapezoid (``C^3``) interior stencil: tighter
            budgets, same ``C`` width -- the A/B comparison on real data.
``NLS``     non-negative least squares inversion of ``G0`` with a Gauss--Newton
            (delta-method) 95 % interval -- the classical point-estimate
            baseline.
``MLP-OOD`` MLP trained only on the near-flat / low-curvature half of the
            calibration frames: the "trained in distribution, deployed out of
            it" failure mode.
``MLP-ID``  MLP trained on the full calibration distribution; its interval is the
            naive residual band ``+-1.96 sigma`` of its *training* residuals.
``MLP-CF``  split-conformal wrapper around ``MLP-ID``, 95 % and 99 %.

Reported metrics (per regime x method, test split)
--------------------------------------------------
``coverage``       fraction of samples whose reported interval contains ``F_true``
``false_safe``     fraction that *answered* with an interval missing the truth
``abstain``        fraction that refused to answer
``falsified``      fraction that declared its own forward model falsified
``resid_risk``     median relative error of the best point estimate on the
                   abstained samples -- i.e. what refusing to abstain would cost
``width_F``        median ``(F_ub - F_lb) / F_true``
``width_cen``      median centroid box width (mean of the x and y widths)
``ms_core``        modules 1--3 per sample (GC only; the others have no analogue)
``ms_frame``       modules 1--4 per sample, LC + downstream included
"""

from __future__ import annotations

import csv
import os
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import lsq_linear
from sklearn.neural_network import MLPRegressor

from benchmarks.fem_generator import (
    Calibration,
    Sample,
    calibrate,
    generate_samples,
    gcglobal_phase_sweep,
)
from gcglobal import GCSolver, SolveOptions
from gcglobal.tensors import TensorField

__all__ = ["run_regime", "main"]

HERE = os.path.dirname(os.path.abspath(__file__))
R_SAFE = 1.25
Z95 = 1.959963984540054


# --------------------------------------------------------------------------- #
# features / targets
# --------------------------------------------------------------------------- #
def _features(smp: Sample) -> np.ndarray:
    """Raw tensor field, flattened -- no coordinate cheat, no kernel."""
    return np.concatenate([smp.Y11.ravel(), smp.Y12.ravel(), smp.Y22.ravel()])


def _targets(smp: Sample) -> np.ndarray:
    """``(log F, x_c, y_c)`` -- log so that the scale spread is homogeneous."""
    xc, yc = smp.centroid_true
    return np.array([np.log(max(smp.F_true, 1e-300)), xc, yc])


def _q_obs(smp: Sample) -> np.ndarray:
    from benchmarks.fem_generator import _amplitude

    return _amplitude(smp.Y11, smp.Y12, smp.Y22).reshape(-1)


# --------------------------------------------------------------------------- #
# method: GC-Global
# --------------------------------------------------------------------------- #
def _run_gc(smp: Sample, cal: Calibration, scheme: str,
            r_safe: float = R_SAFE) -> Dict[str, object]:
    """One GC-Global frame.  ``r_safe`` is exposed so the acceptance rule can be
    swept without duplicating the solve (default = the benchmark's own rule)."""
    M = smp.Y11.shape[0]
    field = TensorField(smp.Y11, smp.Y12, smp.Y22, delta_tot=cal.delta_tot, h=1.0 / (M - 1))
    t0 = time.perf_counter()
    res = GCSolver(
        field,
        SolveOptions(
            delta_tot=cal.delta_tot,
            kernel=cal.G0,
            coordinates=smp.xy,
            c2=cal.c2,
            c3=cal.c3,
            scheme=scheme,
            policy="abstain",
            r_safe=r_safe,
        ),
    ).solve()
    t_frame = (time.perf_counter() - t0) * 1e3

    out: Dict[str, object] = {
        "status": res.status,
        "c_status": res.c_status,
        "n_components": len(res.c_set),
        "n_certified": sum(1 for c in res.node_certs if c.status == "CERTIFIED"),
        "n_abstained_nodes": len(res.abstained_nodes),
        "gate_ok": bool(res.diagnostics.get("gate", {}).get("ok", False)),
        "gate_failed": res.diagnostics.get("gate", {}).get("failed"),
        "merged_gate_failed": res.diagnostics.get("gate", {}).get("merged_gate_failed"),
        "core_ms": res.core_ms,
        "frame_ms": t_frame,
        "F_lb": None,
        "F_ub": None,
        "F_mid": None,
        "x_lo": None,
        "x_hi": None,
        "y_lo": None,
        "y_hi": None,
        "answered": False,
        "abstained": True,
        "falsified": bool(res.status in ("MODEL_FALSIFIED", "MUST_ABSTAIN") or res.falsified),
        "verdict": None,
        "C_width": None,
        "w_mean": None,
        "w_min_margin": None,
    }
    tol = res.diagnostics.get("tolerance", {})
    if tol:
        out["w_mean"] = tol.get("mean_w")
        out["w_min_margin"] = tol.get("min_margin")
    if res.c_interval() is not None:
        out["C_width"] = float(res.c_interval()[1] - res.c_interval()[0])
    d = res.downstream
    if d is not None and d.force.f_lb is not None and d.force.f_ub is not None:
        out["F_lb"] = float(d.force.f_lb)
        out["F_ub"] = float(d.force.f_ub)
        out["F_mid"] = 0.5 * (d.force.f_lb + d.force.f_ub)
        out["verdict"] = d.verdict
        if d.centroid.status == "CERTIFIED":
            out["x_lo"], out["x_hi"] = d.centroid.x_lo, d.centroid.x_hi
            out["y_lo"], out["y_hi"] = d.centroid.y_lo, d.centroid.y_hi
        out["answered"] = bool(d.verdict in ("SEPARATED", "COLLISION"))
        out["abstained"] = not out["answered"]
    return out


# --------------------------------------------------------------------------- #
# method: NLS + delta-method interval
# --------------------------------------------------------------------------- #
def _run_nls(smp: Sample, cal: Calibration) -> Dict[str, object]:
    G, q = cal.G0, _q_obs(smp)
    n, k = G.shape
    t0 = time.perf_counter()
    sol = lsq_linear(G, q, bounds=(0.0, np.inf), method="bvls", tol=1e-12)
    p_hat = np.maximum(sol.x, 0.0)
    res = G @ p_hat - q
    dof = max(n - k, 1)
    sigma2 = float(res @ res) / dof
    # Gauss--Newton covariance of p_hat (pseudo-inverse of the active set)
    act = p_hat > 1e-15
    cov_F = np.nan
    cov_x = np.nan
    cov_y = np.nan
    if act.any():
        Ga = G[:, act]
        try:
            C = np.linalg.pinv(Ga.T @ Ga) * sigma2
        except np.linalg.LinAlgError:
            C = None
        if C is not None:
            cov_F = float(np.ones(act.sum()) @ C @ np.ones(act.sum()))
            F = float(p_hat.sum())
            xs, ys = smp.xy
            if F > 0:
                xc = float((p_hat * xs).sum() / F)
                yc = float((p_hat * ys).sum() / F)
                gx = (xs[act] - xc) / F
                gy = (ys[act] - yc) / F
                cov_x = float(gx @ C @ gx)
                cov_y = float(gy @ C @ gy)
    F = float(p_hat.sum())
    sF = Z95 * float(np.sqrt(max(cov_F, 0.0)))
    xc, yc = smp.centroid_true
    if F > 0:
        xc = float((p_hat * smp.xy[0]).sum() / F)
        yc = float((p_hat * smp.xy[1]).sum() / F)
    sx = Z95 * float(np.sqrt(max(cov_x, 0.0)))
    sy = Z95 * float(np.sqrt(max(cov_y, 0.0)))
    return {
        "status": "POINT",
        "c_status": "-",
        "n_components": None,
        "n_certified": None,
        "n_abstained_nodes": None,
        "gate_ok": None,
        "gate_failed": None,
        "merged_gate_failed": None,
        "core_ms": None,
        "frame_ms": (time.perf_counter() - t0) * 1e3,
        "F_lb": max(F - sF, 0.0),
        "F_ub": F + sF,
        "F_mid": F,
        "x_lo": xc - sx,
        "x_hi": xc + sx,
        "y_lo": yc - sy,
        "y_hi": yc + sy,
        "answered": True,
        "abstained": False,
        "falsified": False,
        "verdict": "POINT",
        "C_width": None,
        "sigma_rel": sF / max(F, 1e-300),
    }


# --------------------------------------------------------------------------- #
# methods: MLP family
# --------------------------------------------------------------------------- #
@dataclass
class MLPModel:
    net: MLPRegressor
    resid: np.ndarray                       # in-sample residuals, shape (n, 3)
    bands: Dict[int, Tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)
    n_fit: int = 0
    n_cal: int = 0
    note: str = ""

    def predict(self, smp: Sample) -> Tuple[float, float, float]:
        out = self.net.predict(_features(smp).reshape(1, -1))[0]
        return float(np.exp(out[0])), float(out[1]), float(out[2])


def _fit_mlp(X: np.ndarray, Y: np.ndarray, seed: int) -> MLPRegressor:
    net = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="tanh",
        solver="adam",
        learning_rate_init=3e-3,
        max_iter=3000,
        random_state=seed,
        early_stopping=False,
        tol=1e-9,
    )
    net.fit(X, Y)
    return net


def _conformal_quantile(abs_resid: np.ndarray, level: float) -> np.ndarray:
    """Per-target two-sided conformal quantile with the finite-sample correction."""
    n = abs_resid.shape[0]
    k = min(int(np.ceil((n + 1) * level)), n)
    return np.sort(abs_resid, axis=0)[k - 1]


def build_mlps(pool: Sequence[Sample], seed: int) -> Dict[str, MLPModel]:
    """Fit the three MLP baselines on the *shared* offline calibration pool only."""
    X = np.stack([_features(s) for s in pool])
    Y = np.stack([_targets(s) for s in pool])
    mods = np.array([float(s.meta["curvature_mod"]) for s in pool])

    # ---- MLP-ID: full calibration distribution; naive +-1.96 sigma band
    net_id = _fit_mlp(X, Y, seed)
    res_id = Y - net_id.predict(X)
    mlp_id = MLPModel(net=net_id, resid=res_id, n_fit=len(X), n_cal=len(X),
                      note="train-residual band")

    # ---- MLP-OOD: trained only on the low-curvature half ("in distribution")
    spread = np.abs(mods - 1.0)
    thr = max(float(np.quantile(spread, 0.4)), 1e-3)
    near = spread <= thr
    if near.sum() < 10:
        near = spread <= np.sort(spread)[max(9, len(spread) // 2)]
    net_ood = _fit_mlp(X[near], Y[near], seed + 1)
    res_ood = Y[near] - net_ood.predict(X[near])
    mlp_ood = MLPModel(net=net_ood, resid=res_ood, n_fit=int(near.sum()),
                       n_cal=int(near.sum()),
                       note=f"curvature mod in [{mods[near].min():.2f}, {mods[near].max():.2f}]")

    # ---- MLP-CF: K-fold cross-conformal on the whole pool (out-of-fold residuals)
    K = 4
    rng = np.random.default_rng(seed + 2)
    idx = rng.permutation(len(X))
    oof = np.zeros_like(Y)
    for f in range(K):
        te = idx[f::K]
        tr = np.setdiff1d(idx, te)
        net = _fit_mlp(X[tr], Y[tr], seed + 10 + f)
        oof[te] = Y[te] - net.predict(X[te])
    net_cf = _fit_mlp(X, Y, seed + 3)
    abs_oof = np.abs(oof)
    mlp_cf = MLPModel(net=net_cf, resid=oof, n_fit=len(X), n_cal=len(X),
                      bands={lvl: (None, _conformal_quantile(abs_oof, lvl)) for lvl in (0.95, 0.99)},
                      note=f"{K}-fold cross-conformal")
    return {"MLP-ID": mlp_id, "MLP-OOD": mlp_ood, "MLP-CF": mlp_cf}


def _run_mlp(smp: Sample, model: MLPModel, level: Optional[float] = None) -> Dict[str, object]:
    t0 = time.perf_counter()
    F, xc, yc = model.predict(smp)
    if level is not None:
        _, q = model.bands[level]
        dF, dxc, dyc = q
        F_lo, F_hi = F * np.exp(-dF), F * np.exp(dF)
        x_lo, x_hi = xc - dxc, xc + dxc
        y_lo, y_hi = yc - dyc, yc + dyc
    else:
        s = Z95 * np.std(model.resid, axis=0)
        F_lo, F_hi = F * np.exp(-s[0]), F * np.exp(s[0])
        x_lo, x_hi = xc - s[1], xc + s[1]
        y_lo, y_hi = yc - s[2], yc + s[2]
    return {
        "status": "POINT",
        "c_status": "-",
        "n_components": None,
        "n_certified": None,
        "n_abstained_nodes": None,
        "gate_ok": None,
        "gate_failed": None,
        "merged_gate_failed": None,
        "core_ms": None,
        "frame_ms": (time.perf_counter() - t0) * 1e3,
        "F_lb": float(max(F_lo, 0.0)),
        "F_ub": float(max(F_hi, F_lo)),
        "F_mid": float(F),
        "x_lo": float(x_lo),
        "x_hi": float(x_hi),
        "y_lo": float(y_lo),
        "y_hi": float(y_hi),
        "answered": True,
        "abstained": False,
        "falsified": False,
        "verdict": "POINT",
        "C_width": None,
        "n_fit": model.n_fit,
        "n_cal": model.n_cal,
    }


# --------------------------------------------------------------------------- #
# scoring
# --------------------------------------------------------------------------- #
RAW_FIELDS = [
    "regime", "method", "sample_index", "split", "adversarial", "seed",
    "curvature_mod", "curvature_sign", "eps_stretch", "w_over_t", "n_contact_nodes",
    "F_true", "xc_true", "yc_true",
    "model_residual_over_delta", "q_clean_max",
    "status", "c_status", "n_components", "n_certified", "n_abstained_nodes",
    "gate_ok", "gate_failed", "merged_gate_failed",
    "answered", "abstained", "falsified", "verdict",
    "F_lb", "F_ub", "F_mid", "F_err_rel",
    "F_covered", "cen_covered", "F_width_rel", "cen_width",
    "core_ms", "frame_ms", "C_width", "w_mean", "w_min_margin",
]


def _centroid_box_contains(m: Dict[str, object], smp: Sample) -> Optional[bool]:
    if m["x_lo"] is None or m["y_lo"] is None:
        return None
    xc, yc = smp.centroid_true
    return bool(m["x_lo"] <= xc <= m["x_hi"] and m["y_lo"] <= yc <= m["y_hi"])


def _score(m: Dict[str, object], smp: Sample) -> Dict[str, object]:
    F = smp.F_true
    covered = None
    if m["F_lb"] is not None and m["F_ub"] is not None:
        covered = bool(m["F_lb"] - 1e-30 <= F <= m["F_ub"] * (1 + 1e-12))
    return {
        "F_covered": covered,
        "cen_covered": _centroid_box_contains(m, smp),
        "F_err_rel": None if m["F_mid"] is None else float((m["F_mid"] - F) / max(F, 1e-300)),
        "F_width_rel": None if m["F_lb"] is None else float((m["F_ub"] - m["F_lb"]) / max(F, 1e-300)),
        "cen_width": None if m["x_lo"] is None else float(0.5 * ((m["x_hi"] - m["x_lo"]) + (m["y_hi"] - m["y_lo"]))),
    }


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    """Aggregate the raw rows into the summary table."""
    out: List[Dict[str, object]] = []
    keys = sorted({(r["regime"], r["method"]) for r in rows})
    for regime, method in keys:
        sub = [r for r in rows if r["regime"] == regime and r["method"] == method]
        n = len(sub)
        answered = [r for r in sub if r["answered"]]
        abstained = [r for r in sub if r["abstained"]]
        covered = [r["F_covered"] for r in sub if r["F_covered"] is not None]
        false_safe = [r for r in answered if r["F_covered"] is False]
        widths = [r["F_width_rel"] for r in sub if r["F_width_rel"] is not None]
        cw = [r["cen_width"] for r in sub if r["cen_width"] is not None]
        core = [r["core_ms"] for r in sub if r["core_ms"] is not None]
        frame = [r["frame_ms"] for r in sub if r["frame_ms"] is not None]
        risk = [abs(r["F_err_rel"]) for r in abstained if r["F_err_rel"] is not None]
        cen_ok = [r["cen_covered"] for r in sub if r["cen_covered"] is not None]
        out.append(
            {
                "regime": regime,
                "method": method,
                "n": n,
                "n_answered": len(answered),
                "coverage": float(np.mean(covered)) if covered else None,
                "false_safe": float(len(false_safe) / len(answered)) if answered else None,
                "abstain_rate": float(len(abstained) / n),
                "falsified_rate": float(np.mean([bool(r["falsified"]) for r in sub])),
                "resid_risk": float(np.median(risk)) if risk else None,
                "width_F": float(np.median(widths)) if widths else None,
                "width_cen": float(np.median(cw)) if cw else None,
                "cen_coverage": float(np.mean(cen_ok)) if cen_ok else None,
                "ms_core": float(np.median(core)) if core else None,
                "ms_frame": float(np.median(frame)) if frame else None,
                "n_certified_med": float(np.median([r["n_certified"] for r in sub if r["n_certified"] is not None]))
                if any(r["n_certified"] is not None for r in sub) else None,
                "C_width_med": float(np.median([r["C_width"] for r in sub if r["C_width"] is not None]))
                if any(r["C_width"] is not None for r in sub) else None,
                "w_mean_med": float(np.median([r["w_mean"] for r in sub if r.get("w_mean") is not None]))
                if any(r.get("w_mean") is not None for r in sub) else None,
                "w_min_margin_med": float(np.median([r["w_min_margin"] for r in sub if r.get("w_min_margin") is not None]))
                if any(r.get("w_min_margin") is not None for r in sub) else None,
            }
        )
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def run_regime(key: str, verbose: bool = True) -> Tuple[List[Dict[str, object]], Calibration, List[Dict[str, object]]]:
    cal = calibrate(key)
    samples, cal = generate_samples(key, cal)
    pool = [s for s in samples if s.split == "calib"]
    test = [s for s in samples if s.split == "test"]
    if verbose:
        print(f"[{key}] calib_pool={len(pool)} test={len(test)}  "
              f"delta/qmax={cal.meta['delta_over_qmax']:.2f} "
              f"gap/qmax={cal.model_gap / cal.eigen_bracket[1]:.2f}  "
              f"superposition={cal.meta['superposition_over_gap']:.2f} of gap")

    t0 = time.perf_counter()
    models = build_mlps(pool, seed=20261212 + ord(key))
    if verbose:
        print(f"[{key}] MLP family fitted in {time.perf_counter() - t0:.1f}s "
              f"(ID n_fit={models['MLP-ID'].n_fit}, OOD n_fit={models['MLP-OOD'].n_fit}: "
              f"{models['MLP-OOD'].note})")

    rows: List[Dict[str, object]] = []
    for idx, smp in enumerate(test):
        preds = {
            "GC-A": _run_gc(smp, cal, "A"),
            "GC-B": _run_gc(smp, cal, "B"),
            "NLS": _run_nls(smp, cal),
            "MLP-OOD": _run_mlp(smp, models["MLP-OOD"]),
            "MLP-ID": _run_mlp(smp, models["MLP-ID"]),
            "MLP-CF95": _run_mlp(smp, models["MLP-CF"], level=0.95),
            "MLP-CF99": _run_mlp(smp, models["MLP-CF"], level=0.99),
        }
        xc, yc = smp.centroid_true
        scored: Dict[str, Dict[str, object]] = {}
        for name, m in preds.items():
            base = {
                "regime": key,
                "method": name,
                "sample_index": idx,
                "split": smp.split,
                "adversarial": smp.adversarial,
                "seed": smp.seed,
                "curvature_mod": smp.meta["curvature_mod"],
                "curvature_sign": smp.meta["curvature_sign"],
                "eps_stretch": smp.meta["eps_stretch"],
                "w_over_t": smp.meta["w_over_t"],
                "n_contact_nodes": smp.meta["n_contact_nodes"],
                "F_true": smp.F_true,
                "xc_true": xc,
                "yc_true": yc,
                "model_residual_over_delta": smp.meta["model_residual_over_delta"],
                "q_clean_max": smp.meta["q_clean_max"],
            }
            base.update(m)
            base.update(_score(m, smp))
            scored[name] = base
            rows.append(base)
        if verbose and (idx % 10 == 9 or idx == len(test) - 1):
            ga = scored["GC-A"]
            w = ga["F_width_rel"]
            print(f"    [{key}] {idx + 1:2d}/{len(test)}  GC-A {ga['status']:12s} "
                  f"F_w={'NA' if w is None else round(w, 1)} verdict={ga['verdict']}")
    return rows, cal, models_meta(cal)


def models_meta(cal: Calibration) -> List[Dict[str, object]]:
    return [{"regime": k, "key": k, "value": v} for k, v in sorted(cal.meta.items())
            if isinstance(v, (int, float, str, bool))]


def _write_csv(path: str, rows: List[Dict[str, object]], fields: Sequence[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


SUMMARY_FIELDS = [
    "regime", "method", "n", "n_answered", "coverage", "false_safe", "abstain_rate",
    "falsified_rate", "resid_risk", "width_F", "width_cen", "cen_coverage",
    "ms_core", "ms_frame", "n_certified_med", "C_width_med",
    "w_mean_med", "w_min_margin_med",
]

SWEEP_FIELDS = [
    "eps_stretch", "K_max", "region", "w_over_t", "model_residual",
    "model_residual_over_delta", "status", "c_status", "n_components",
    "n_certified", "C_width", "F_LB", "F_UB", "F_true", "F_covered", "verdict",
    "core_ms",
]


def main(regimes: Sequence[str] = ("A", "B", "C"), sweep: bool = True) -> None:
    all_rows: List[Dict[str, object]] = []
    cals: List[Calibration] = []
    for key in regimes:
        rows, cal, _ = run_regime(key)
        all_rows.extend(rows)
        cals.append(cal)

    summary = summarize(all_rows)
    _write_csv(os.path.join(HERE, "raw_results.csv"), all_rows, RAW_FIELDS)
    _write_csv(os.path.join(HERE, "results_summary.csv"), summary, SUMMARY_FIELDS)

    print("\n=== summary (test split) ===")
    hdr = f"{'regime':7s}{'method':9s}{'cov':>7s}{'f-safe':>8s}{'abst':>7s}{'widthF':>9s}{'widthC':>9s}{'ms':>8s}"
    print(hdr)
    for r in summary:
        def f(v, fmt="{:.3f}"):
            return "  NA  " if v is None else fmt.format(v)
        print(f"{r['regime']:7s}{r['method']:9s}{f(r['coverage']):>7s}{f(r['false_safe']):>8s}"
              f"{f(r['abstain_rate']):>7s}{f(r['width_F'], '{:.2f}'):>9s}"
              f"{f(r['width_cen'], '{:.3f}'):>9s}{f(r['ms_frame'], '{:.1f}'):>8s}")

    if sweep and "C" in regimes:
        print("\n=== regime C phase sweep ===")
        rows = gcglobal_phase_sweep()
        _write_csv(os.path.join(HERE, "noniso_phase_sweep.csv"), rows, SWEEP_FIELDS)
        for r in rows:
            print(f"  eps={r['eps_stretch']:.3f} K={r['K_max']:+6.1f} "
                  f"resid/d={r['model_residual_over_delta']:6.2f} {r['status']:16s} "
                  f"{r['c_status']:10s} Fcov={r['F_covered']} w={r['C_width']}")


if __name__ == "__main__":
    main()

"""Mesh convergence and reaction-force balance of the 3D solid bilayer model.

For each regime (nominal bending state + nominal centred press) the *same*
physical frame is solved on three nested Q2 meshes (coarse / medium / fine) and
the top-skin observation is compared:

* relative L2 difference of the in-plane Green--Lagrange strain tensor field
  on the fixed ``8 x 8`` sensor grid;
* relative L2 difference of the rectified principal-strain amplitude field
  ``q = max(lam_max, 0)`` -- the quantity every inverse method actually sees;
* relative difference of the peak amplitude ``max q``;
* relative difference of the vertical support reaction ``R_z``;
* reaction balance ``|R + F_top| / |F_top|`` (bottom reaction vs applied load);
* Newton iteration counts, timings and ``min det F``.

Output: ``benchmarks/fem3d/mesh_convergence.csv``.
Run: ``python -m benchmarks.fem3d.mesh_convergence``
"""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Sequence

import numpy as np

from .problem import (
    MESH_NXS,
    NX_BENCH,
    REGIMES,
    SENSOR_XY,
    build_fem,
    calibrate,
    load_regime,
    peak_amplitude,
)

HERE = os.path.dirname(os.path.abspath(__file__))
MESH_LABELS = {8: "coarse", 12: "medium", 16: "fine", 20: "finer", 24: "reference"}
# The two finest meshes define the asymptotic band: the observable amplitude
# ``q = max(lam_max, 0)`` must be within 1% and the support reaction within 1e-8.
ASYMPTOTIC_NX = (20, 24)
Q_TOL = 0.01
R_TOL = 1e-8

FIELDS = [
    "regime", "mesh", "nx", "n_nodes", "n_elems", "ndof", "n_dof_free",
    "pre_iters", "load_iters", "converged", "newton_residual", "min_detF",
    "F_true", "R_z", "R_x", "R_y", "reaction_balance",
    "rel_L2_E_vs_fine", "rel_L2_q_vs_fine", "rel_peak_q_vs_fine", "rel_Rz_vs_fine",
    "rel_L2_E_vs_prev", "rel_L2_q_vs_prev", "rel_Rz_vs_prev",
    "order_q_prev", "t_pre_s", "t_load_s", "converged_lt_1pct", "note",
]


def _solve_frame(task: Dict[str, object]) -> Dict[str, object]:
    """Solve one frame with a fresh FEM object (module level: picklable)."""
    from .problem import _frame_worker

    return _frame_worker(task)


def _nominal_state(key: str) -> Dict[str, object]:
    """Nominal bending state + nominal press of a regime (from the benchmark cache)."""
    try:
        cal, _ = load_regime(key, NX_BENCH)
        meta = cal.meta
    except FileNotFoundError:
        cal = calibrate(key, nx=NX_BENCH, n_workers=1)
        meta = cal.meta
    return {"kind": str(REGIMES[key]["kind"]),
            "bending": meta["b_nominal"],
            "p": np.asarray(meta["p_nom"], dtype=float)}


def run(regimes: Sequence[str] = ("A", "B", "C"), nxs: Sequence[int] = MESH_NXS,
        n_workers: int = 0) -> List[Dict[str, object]]:
    tasks: List[Dict[str, object]] = []
    for key in regimes:
        st = _nominal_state(key)
        for nx in nxs:
            tasks.append({"kind": st["kind"], "nx": int(nx),
                          "bending": st["bending"], "p": st["p"],
                          "want_interface": True})
    n_workers = int(n_workers) if n_workers > 0 else min(len(tasks), os.cpu_count() or 1)
    if n_workers > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            results = list(ex.map(_solve_frame, tasks))
    else:
        results = [_solve_frame(t) for t in tasks]

    by_key: Dict[str, Dict[int, Dict[str, object]]] = {}
    for t, r in zip(tasks, results):
        key = None
        for k in regimes:
            if t["kind"] == str(REGIMES[k]["kind"]):
                key = k
                break
        by_key.setdefault(str(key), {})[int(t["nx"])] = r

    rows: List[Dict[str, object]] = []
    for key in regimes:
        res = by_key[key]
        nxs_sorted = sorted(res)
        fine = nxs_sorted[-1]
        E_f = res[fine]["E_top"]
        q_f = peak_amplitude(E_f)
        Rz_f = float(res[fine]["bottom_reaction"][2])
        for i, nx in enumerate(nxs_sorted):
            r = res[nx]
            E = r["E_top"]
            q = peak_amplitude(E)
            Rz = float(r["bottom_reaction"][2])
            row = {
                "regime": key,
                "mesh": MESH_LABELS.get(nx, f"nx{nx}"),
                "nx": nx,
                "n_nodes": r["n_nodes"], "n_elems": r["n_elems"], "ndof": r["ndof"],
                "n_dof_free": r["ndof"] - 3 * (2 * nx + 1) ** 2,
                "pre_iters": r["pre_it"], "load_iters": r["load_it"],
                "converged": bool(r["pre_conv"] and r["load_conv"]),
                "newton_residual": r.get("residual"),
                "min_detF": r.get("min_detF"),
                "F_true": float(np.sum(r["top_applied"])),
                "R_z": Rz,
                "R_x": float(r["bottom_reaction"][0]),
                "R_y": float(r["bottom_reaction"][1]),
                "reaction_balance": r.get("reaction_balance"),
                "rel_L2_E_vs_fine": float(np.linalg.norm(E - E_f) / np.linalg.norm(E_f)),
                "rel_L2_q_vs_fine": float(np.linalg.norm(q - q_f) / np.linalg.norm(q_f)),
                "rel_peak_q_vs_fine": float(abs(q.max() - q_f.max()) / q_f.max()),
                "rel_Rz_vs_fine": float(abs(Rz - Rz_f) / abs(Rz_f)),
                "t_pre_s": r.get("t_pre_s"), "t_load_s": r.get("t_load_s"),
            }
            if i > 0:
                p = res[nxs_sorted[i - 1]]
                Ep = p["E_top"]
                qp = peak_amplitude(Ep)
                row["rel_L2_E_vs_prev"] = float(np.linalg.norm(E - Ep) / np.linalg.norm(E))
                row["rel_L2_q_vs_prev"] = float(np.linalg.norm(q - qp) / np.linalg.norm(q))
                row["rel_Rz_vs_prev"] = float(abs(Rz - float(p["bottom_reaction"][2]))
                                              / abs(Rz))
                # Observed order from the ratio of successive errors to the
                # reference: e(h_prev)/e(h) = (h_prev/h)^p.  Only meaningful
                # while both meshes are strictly coarser than the reference.
                e_prev_fine = float(np.linalg.norm(qp - q_f) / np.linalg.norm(q_f))
                if nx < fine and e_prev_fine > 1e-14 and row["rel_L2_q_vs_fine"] > 1e-14:
                    row["order_q_prev"] = float(
                        np.log(e_prev_fine / row["rel_L2_q_vs_fine"])
                        / np.log(float(nx) / float(nxs_sorted[i - 1])))
                else:
                    row["order_q_prev"] = ""
            else:
                row["rel_L2_E_vs_prev"] = ""
                row["rel_L2_q_vs_prev"] = ""
                row["rel_Rz_vs_prev"] = ""
                row["order_q_prev"] = ""
            # Primary convergence criterion: the observable peak principal
            # strain (the scalar every inverse method reads) and the support
            # reaction.  The full tensor-field L2 error is also reported, but
            # it is dominated by an unavoidable corner boundary layer.
            primary_ok = (row["rel_peak_q_vs_fine"] < Q_TOL
                          and row["rel_Rz_vs_fine"] < R_TOL)
            row["converged_lt_1pct"] = bool(primary_ok) if nx != fine else True
            if nx == fine:
                row["note"] = "reference (nx=%d)" % fine
            elif nx in ASYMPTOTIC_NX:
                row["note"] = ("asymptotic band: peak-q %.2f%% & Rz %.1e vs reference "
                               "-> converged=%s; full-field L2 %.2f%% (corner layer)"
                               % (100 * row["rel_peak_q_vs_fine"], row["rel_Rz_vs_fine"],
                                  bool(primary_ok), 100 * row["rel_L2_q_vs_fine"]))
            else:
                row["note"] = ("coarser mesh: peak-q %.2f%%, full-field L2 %.2f%% "
                               "vs reference"
                               % (100 * row["rel_peak_q_vs_fine"],
                                  100 * row["rel_L2_q_vs_fine"]))
            rows.append(row)
    return rows


def main(regimes: Sequence[str] = ("A", "B", "C"),
         nxs: Sequence[int] = (8, 12, 16, 20, 24)) -> None:
    n_workers = int(os.environ.get("FEM3D_WORKERS", "6"))
    rows = run(regimes=regimes, nxs=nxs, n_workers=n_workers)
    path = os.path.join(HERE, "mesh_convergence.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FIELDS})
    print("wrote", path, f"({len(rows)} rows)")
    print(f"\n{'regime':6s}{'mesh':7s}{'nx':>3s}{'relL2E':>9s}{'relL2q':>9s}{'relPeak':>9s}"
          f"{'relRz':>9s}{'R+FT':>10s}{'pre':>4s}{'load':>5s}{'t_pre':>7s}{'t_load':>7s}{'<1%':>6s}")
    for r in rows:
        def f(v, fmt="{:.2e}"):
            return "   -   " if v == "" or v is None else fmt.format(v)
        print(f"{r['regime']:6s}{r['mesh']:7s}{r['nx']:>3d}"
              f"{f(r['rel_L2_E_vs_fine'], '{:.4f}'):>9s}"
              f"{f(r['rel_L2_q_vs_fine'], '{:.4f}'):>9s}"
              f"{f(r['rel_peak_q_vs_fine'], '{:.4f}'):>9s}"
              f"{f(r['rel_Rz_vs_fine'], '{:.1e}'):>9s}"
              f"{f(r['reaction_balance'], '{:.1e}'):>10s}"
              f"{r['pre_iters']:>4d}{r['load_iters']:>5d}"
              f"{f(r['t_pre_s'], '{:.1f}'):>7s}{f(r['t_load_s'], '{:.1f}'):>7s}"
              f"{str(r['converged_lt_1pct']):>6s}")


if __name__ == "__main__":
    main()

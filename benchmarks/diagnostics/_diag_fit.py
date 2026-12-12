"""Does a least-squares fit of G0 (clean frames only) beat the tangent? (temp)"""
from __future__ import annotations

import numpy as np

from benchmarks.fem_generator import _geometry, _press_field, _spec, background_curvature, make_poses
from benchmarks.shell_fem import ShellFEM


def run(key: str, m_cal: int = 96, m_test: int = 24, ridge: float = 1e-6) -> None:
    spec = _spec(key)
    shell, Xf, Yf = _geometry(spec)
    b0 = background_curvature(spec.kind, Xf, Yf, spec.params, mod=1.0, sign=1.0)
    fem = ShellFEM(shell, *b0)
    xy = fem.obs_xy
    n = xy[0].size

    # operating point scale: reuse the linear solve for a centred unit press
    p_unit = _press_field([(0.5, 0.5, 1.0, 0.10)], xy)
    p_unit /= p_unit.max()
    import scipy.linalg as sla
    free = fem.free
    K = fem.linear_stiffness()
    f = np.zeros(fem.ndof)
    f[fem.p_index] = p_unit
    q = np.zeros(fem.ndof)
    q[free] = sla.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
    w_lin = np.abs(q[2::6]).max()
    p_scale = (spec.w_over_t * shell.thickness) / max(w_lin, 1e-300)
    G_tan = fem.compliance_kernel(load_scale=0.02 * p_scale)

    rng = np.random.default_rng(spec.seed + 7)
    P, Q = [], []
    for i in range(m_cal + m_test):
        poses = make_poses(spec.kind, rng, spec.M, (1, 2), (0.06, 0.14))
        p = _press_field(poses, xy)
        p *= p_scale / max(p.max(), 1e-30)
        sol = fem.solve(p)
        P.append(p)
        Q.append(fem.observe(sol).reshape(-1))
    P = np.stack(P, axis=1)
    Q = np.stack(Q, axis=1)
    Pc, Qc = P[:, :m_cal], Q[:, :m_cal]
    Pt, Qt = P[:, m_cal:], Q[:, m_cal:]

    # ridge least squares: min ||Qc - G Pc||^2  ->  G = Qc Pc^T (Pc Pc^T + ridge*I)^-1
    G_fit = Qc @ Pc.T @ sla.solve(Pc @ Pc.T + ridge * np.eye(n), np.eye(n), assume_a="pos")

    qmax = float(Q.max())
    for tag, G in (("tangent", G_tan), ("lsq", G_fit)):
        e_cal = np.abs(Qc - G @ Pc).max() / qmax
        e_test = np.abs(Qt - G @ Pt).max() / qmax
        print(f"{key} {tag:8s}: train rel={e_cal:.3f}  heldout rel={e_test:.3f}  "
              f"neg_frac={np.mean(G < 0):.3f}")
    # blend: constrained nonneg lsq by clipping
    G_nn = np.maximum(G_fit, 0.0)
    print(f"{key} lsq+clip : heldout rel={np.abs(Qt - G_nn @ Pt).max() / qmax:.3f}  neg=0.000")


if __name__ == "__main__":
    for k in ("A", "B"):
        run(k)

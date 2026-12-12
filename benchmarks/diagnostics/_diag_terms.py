"""Decompose the model gap term by term at the peak node (temp script)."""
from __future__ import annotations

import numpy as np

from benchmarks.fem_generator import (_geometry, _press_field, _spec,
                                      background_curvature, make_poses)
from benchmarks.shell_fem import ShellFEM


def run(key: str) -> None:
    spec = _spec(key)
    shell, Xf, Yf = _geometry(spec)
    b0 = background_curvature(spec.kind, Xf, Yf, spec.params, mod=1.0, sign=1.0)
    fem = ShellFEM(shell, *b0)
    xy = fem.obs_xy
    p_unit = _press_field([(0.5, 0.5, 1.0, 0.10)], xy)
    p_unit /= p_unit.max()
    import scipy.linalg as sla
    free = fem.free
    K = fem.linear_stiffness()
    f = np.zeros(fem.ndof)
    f[fem.p_index] = p_unit
    q = np.zeros(fem.ndof)
    q[free] = sla.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
    p_scale = (spec.w_over_t * shell.thickness) / max(np.abs(q[2::6]).max(), 1e-300)

    poses = make_poses(spec.kind, np.random.default_rng(spec.seed + 100), spec.M, (1, 2), (0.06, 0.14))
    p = _press_field(poses, xy)
    p *= p_scale / max(p.max(), 1e-30)
    sol = fem.solve(p)
    qf = fem.observe(sol, linear=False).ravel()
    ql = fem.observe(sol, linear=True).ravel()
    Gp = fem.compliance_kernel(load_scale=0.02 * p_scale) @ p
    qmax = qf.max()
    print(f"=== {key}  p_scale={p_scale:.3e}  w/t={np.abs(sol.dof(2)).max()/shell.thickness:.3f}  "
          f"qmax={qmax:.3e}  newton={sol.iterations} conv={sol.converged}")
    print(f"    |qf-ql| max={np.abs(qf - ql).max():.3e} ({np.abs(qf-ql).max()/qmax:.3f} qmax)")
    print(f"    |Gp-ql| max={np.abs(Gp - ql).max():.3e} ({np.abs(Gp-ql).max()/qmax:.3f} qmax)")
    print(f"    |Gp-qf| max={np.abs(Gp - qf).max():.3e} ({np.abs(Gp-qf).max()/qmax:.3f} qmax)")

    # term-by-term at the peak node
    E, kap = fem.strain_curvature_fields(sol.q, linear=False)
    i, j = np.unravel_index(np.argmax(qf), (shell.M_obs, shell.M_obs))
    z = shell.zeta
    print(f"    peak node ({i},{j}): E=({E[i,j,0]:.3e},{E[i,j,1]:.3e},{E[i,j,2]:.3e}) "
          f"kap=({kap[i,j,0]:.3e},{kap[i,j,1]:.3e},{kap[i,j,2]:.3e})")
    print(f"       zeta*kappa_11={z*kap[i,j,0]:.3e}   zeta^2*b0*kap~{z*z*12*kap[i,j,0]:.3e}")
    # membrane quadratic magnitude
    wx = np.einsum("egi,ei->eg", fem.Wx, sol.q[fem.elem_dofs])
    print(f"       max |w_x|={np.abs(wx).max():.3e}   half w_x^2 max={0.5*np.max(wx**2):.3e}")
    print(f"       interpolated nodal E_11 max={np.abs(E[...,0]).max():.3e}")
    err = np.abs(Gp - qf)
    k = np.argmax(err)
    print(f"    worst node {np.unravel_index(k, qf.shape)}: qf={qf.ravel()[k]:.3e} "
          f"Gp={Gp[k]:.3e} err={err.ravel()[k]:.3e}  |qf| median={np.median(np.abs(qf)):.3e}")


if __name__ == "__main__":
    for kk in ("A", "B"):
        run(kk)

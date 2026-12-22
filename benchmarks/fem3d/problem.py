"""3D solid hyperelastic bilayer benchmark: specimen, regimes, calibration, samples.

Independent physical target for :mod:`gcglobal`: every observation used by every
method is produced by the 27-node quadratic (Q2) 3D finite-strain solid solver of
:mod:`benchmarks.fem3d.solid_fem_q2`, which knows nothing about shallow shells,
Gauss--Codazzi integrability or the rational dual certificates downstream.

Specimen
--------
A rectangular bilayer block ``[0,1] x [0,1] x [-t_b, t_s]``:

* backing (bottom) layer: stiff, nearly inextensible, compressible Neo-Hookean,
  ``E_b = 100``, ``nu_b = 0.30``, thickness ``t_b = 0.04`` (2 Q2 elements);
* sensing skin (top): soft compressible Neo-Hookean elastomer, ``E_s = 1``,
  ``nu_s = 0.35``, thickness ``t_s = 0.10`` (3 Q2 elements).

Both layers are *fully 3D* finite-strain solids: the skin develops a real
through-thickness Poisson expansion and thickness shear under the normal contact
pressure, which is exactly what a shallow-shell membrane model cannot represent.

Boundary / loading
------------------
* bottom face (``z = -t_b``): the large-deflection Kirchhoff-type bending field
  ``u_z = w(x,y)``, ``u_x = -(z - z_n) w_x``, ``u_y = -(z - z_n) w_y`` is
  prescribed (``z_n`` = elastic neutral plane of the bilayer), optionally plus a
  smooth in-plane prestretch ``eps_x psi(x)``, ``eps_y psi(y)``.  The bubble
  shapes ``phi(t) = 64 t^3 (1-t)^3`` and their Legendre modulations vanish with
  first and second derivatives on the boundary, so the prescribed data are
  boundary-compatible (no artificial clamped/free edge singularity);
* top face: smooth Gaussian normal-traction patches on the fixed ``8 x 8``
  contact grid (``p_k >= 0``), applied as consistent nodal forces whose total is
  exactly ``sum(p) = F_true``; all other faces traction-free.

Observation
-----------
At the top skin Gauss points the exact 3D Green--Lagrange strain tensor
``E = 0.5 (F^T F - I)`` is evaluated, its in-plane ``2x2`` block is extrapolated
to the top-surface nodes and quadratically interpolated at the fixed ``8 x 8``
sensor grid ``[0.2, 0.8]^2`` (spacing ``h = 0.6/7``).  The increment relative to
the pre-bent reference state is the observation ``Y_{ij}``.

Regimes (``p`` = contact pressure, ``b`` = background bending)
--------------------------------------------------------------
``A`` variable-curvature bending: random 3x3 bubble-mode combination (curvature
      magnitude and principal axis vary in space) under 1--3 localized presses.
``B`` sign-changing wave: bubble-modulated ``cos(2 pi f x + phi)`` bending whose
      curvature changes sign along ``x``.
``C`` cylindrical bending ``w = w(x)`` plus a non-isometric in-plane prestretch
      ``eps_x != eps_y`` (breaks the shallow-shell isometry assumption).

Offline calibration (never touches a test frame)
------------------------------------------------
``G0``       ``dq/dp`` of the scalar reading ``q = max(lam_max(E), 0)`` at the
             nominal pre-bent state of the regime.  The reading of a *sum* of
             loads is not additive (``lam_max`` is convex), so a rectified
             per-column kernel ``sum_k p_k max(lam_max(R_k), 0)`` over-predicts
             the truth by 25--30 % of the peak.  ``G0`` is therefore the
             non-negative least-squares additive surrogate ``G0 >= 0`` fitted on
             the linearised response tensors ``R_k`` over a declared design
             population of positive contact loads (:func:`design_loads`); the
             residual non-additivity is charged to ``delta_tot``;
``delta_tot``  ``1.5 x`` the largest model gap ``|q_FEM - G0 p|`` on 12 clean
             calibration frames (bending amplitude ``mod in [0.95, 1.05]``,
             random poses of the declared family) ``+ 3 x`` the sensor noise
             radius (0.3 % of the linear peak amplitude);
``c2, c3``   Codazzi truncation moduli from :func:`gcglobal.codazzi.calibrate`
             on a clean nominal frame;
``Gb, delta_b`` the same for the *bilayer differential* channel
             ``E_top - E_interface`` (the two faces of the sensing layer).
"""

from __future__ import annotations

import os
import pickle
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .solid_fem_q2 import SolidFEMQ2, SolidSpecQ2, inplane_principal

HERE = os.path.dirname(os.path.abspath(__file__))

# --------------------------------------------------------------------------- #
# fixed discretisation of the inverse problem
# --------------------------------------------------------------------------- #
M_SENSOR = 8
SENSOR_LO = 0.2
SENSOR_G = np.linspace(SENSOR_LO, 1.0 - SENSOR_LO, M_SENSOR)
_SX, _SY = np.meshgrid(SENSOR_G, SENSOR_G, indexing="xy")
SENSOR_XY: Tuple[np.ndarray, np.ndarray] = (_SX.ravel(), _SY.ravel())
SENSOR_H = float(SENSOR_G[1] - SENSOR_G[0])
M_CONTACT = 8

# --------------------------------------------------------------------------- #
# specimen
# --------------------------------------------------------------------------- #
SPECIMEN: Dict[str, float] = dict(
    t_back=0.04, nz_back=2, E_back=100.0, nu_back=0.30,
    t_skin=0.10, nz_skin=3, E_skin=1.0, nu_skin=0.35,
    load_basis_sigma=0.14,
)
#: mesh resolution of the benchmark samples (medium mesh of the convergence study)
NX_BENCH = 12
#: coarse ... fine meshes of ``mesh_convergence.py``
MESH_NXS = (8, 12, 16)

Q_TARGET = 0.012      # peak linear amplitude the operating point is normalised to
R_NOISE = 0.003       # transducer noise radius as a fraction of the peak amplitude
N_CAL_FRAMES = 12     # clean frames that set the model gap / Codazzi moduli

REGIMES: Dict[str, Dict[str, object]] = {
    "A": dict(name="A_variable_curvature_bend", kind="bend", A=0.020,
              n_random=80, n_adversarial=20, n_calib=40, seed=20270301),
    "B": dict(name="B_sign_changing_wave", kind="wave", A=0.018, f=1.15,
              n_random=80, n_adversarial=20, n_calib=40, seed=20270302),
    "C": dict(name="C_cylindrical_non_isometric_stretch", kind="cyl_stretch",
              A=0.020, eps=0.008,
              n_random=80, n_adversarial=20, n_calib=40, seed=20270303),
}


# --------------------------------------------------------------------------- #
# smooth boundary-compatible bending shapes
# --------------------------------------------------------------------------- #
def _phi(t):
    """Bubble ``64 t^3 (1-t)^3``: value 1 at 1/2, ``phi = phi' = phi'' = 0`` at 0,1."""
    t = np.asarray(t, dtype=float)
    return 64.0 * t ** 3 * (1.0 - t) ** 3


def _dphi(t):
    t = np.asarray(t, dtype=float)
    return 64.0 * (3.0 * t ** 2 - 12.0 * t ** 3 + 15.0 * t ** 4 - 6.0 * t ** 5)


def _psi(t):
    """``int_0^t phi``: smooth membrane displacement with ``psi' = phi``."""
    t = np.asarray(t, dtype=float)
    return 16.0 * t ** 4 - 38.4 * t ** 5 + 32.0 * t ** 6 - (64.0 / 7.0) * t ** 7


def _ubasis(t, k: int):
    """1D bubble modulation ``u_k`` and its derivative (k = 0,1,2)."""
    t = np.asarray(t, dtype=float)
    if k == 0:
        return _phi(t), _dphi(t)
    if k == 1:
        return _phi(t) * (2.0 * t - 1.0), _dphi(t) * (2.0 * t - 1.0) + 2.0 * _phi(t)
    p = 6.0 * t * t - 6.0 * t + 1.0
    dp = 12.0 * t - 6.0
    return _phi(t) * p, _dphi(t) * p + _phi(t) * dp


def bending_field(kind: str, x, y, b: Dict[str, object]):
    """Background bending field ``(w, w_x, w_y, ux_mem, uy_mem)`` of a regime.

    ``ux_mem``/``uy_mem`` are the smooth non-isometric membrane displacements
    (only regime C; ``None`` otherwise).
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if kind == "bend":
        A = float(b["A"])
        C = np.asarray(b["C"], dtype=float).reshape(3, 3)
        ux = [_ubasis(x, k) for k in range(3)]
        uy = [_ubasis(y, k) for k in range(3)]
        w = np.zeros_like(x)
        wx = np.zeros_like(x)
        wy = np.zeros_like(x)
        for m in range(3):
            for n in range(3):
                c = float(C[m, n])
                if c == 0.0:
                    continue
                w += c * ux[m][0] * uy[n][0]
                wx += c * ux[m][1] * uy[n][0]
                wy += c * ux[m][0] * uy[n][1]
        return A * w, A * wx, A * wy, None, None
    if kind == "wave":
        A = float(b["A"])
        f = float(b["f"])
        ph = float(b["ph"])
        bb = float(b["b"])
        om = 2.0 * np.pi * f
        cx = np.cos(om * x + ph)
        sx = np.sin(om * x + ph)
        px, dpx = _phi(x), _dphi(x)
        py, dpy = _phi(y), _dphi(y)
        ux0 = px * cx
        dux0 = dpx * cx - om * px * sx
        ly = 6.0 * y * y - 6.0 * y + 1.0
        dly = 12.0 * y - 6.0
        w = A * (ux0 * py + bb * px * py * ly)
        wx = A * (dux0 * py + bb * dpx * py * ly)
        wy = A * (ux0 * dpy + bb * px * (dpy * ly + py * dly))
        return w, wx, wy, None, None
    if kind == "cyl_stretch":
        A = float(b["A"])
        cy = float(b["cy"])
        ex = float(b["eps_x"])
        ey = float(b["eps_y"])
        px, dpx = _phi(x), _dphi(x)
        py, dpy = _phi(y), _dphi(y)
        w = A * px * (1.0 + cy * py)
        wx = A * dpx * (1.0 + cy * py)
        wy = A * px * cy * dpy
        return w, wx, wy, ex * _psi(x), ey * _psi(y)
    raise ValueError(f"unknown bending kind {kind!r}")


def _rescale_bend(b: Dict[str, object], A: float) -> Dict[str, object]:
    """Scale a ``bend``-kind shape so that ``max|w| = A``."""
    g = np.linspace(0.02, 0.98, 41)
    Xg, Yg = np.meshgrid(g, g, indexing="xy")
    w, _, _, _, _ = bending_field("bend", Xg, Yg, dict(b, A=1.0))
    m = float(np.max(np.abs(w)))
    return {"A": float(A) / max(m, 1e-12), "C": list(b["C"]) if not isinstance(b["C"], list) else b["C"]}


def nominal_bending(key: str) -> Dict[str, object]:
    """Nominal (declared-domain centre) bending field of a regime."""
    cfg = REGIMES[key]
    kind = str(cfg["kind"])
    A = float(cfg["A"])
    if kind == "bend":
        C = np.zeros((3, 3))
        C[0, 0] = 1.0
        C[1, 0] = 0.30
        C[0, 2] = -0.20
        return _rescale_bend({"C": C.ravel().tolist()}, A)
    if kind == "wave":
        return {"A": A, "f": float(cfg["f"]), "ph": 0.0, "b": 0.2}
    ex = float(cfg["eps"])
    return {"A": A, "cy": 0.15, "eps_x": ex, "eps_y": -0.35 * ex}


def _adversarial_bending(kind: str, index: int, A: float) -> Dict[str, object]:
    j = int(index) % 8
    if kind == "bend":
        table = [
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],      # pure symmetric dome
            [[1.0, 0.90, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],     # strongly tilted axis
            [[1.0, 0.0, 0.0], [0.0, 0.55, 0.0], [0.0, 0.0, 0.0]],     # strong saddle
            [[1.0, 0.0, 0.6], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],      # high-order x modulation
            [[1.0, -0.7, 0.0], [0.0, 0.45, 0.0], [0.0, 0.0, 0.0]],    # reversed tilt + saddle
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.55]],     # high-order y modulation
            [[1.0, 0.5, -0.4], [0.0, 0.3, 0.0], [0.0, 0.0, 0.0]],     # mixed
            [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],      # dome (over-amplitude below)
        ]
        amp = 1.55 if j in (0, 6, 7) else 1.0
        return _rescale_bend({"C": np.asarray(table[j], float).ravel().tolist()}, A * amp)
    if kind == "wave":
        table = [
            dict(f=1.40, ph=0.0, b=0.2),       # faster wave
            dict(f=1.15, ph=0.55, b=0.2),      # phase-shifted wave
            dict(f=1.15, ph=0.0, b=0.45),
            dict(f=1.35, ph=0.35, b=0.05),
            dict(f=1.00, ph=-0.40, b=0.35),
            dict(f=1.30, ph=-0.30, b=0.0),
            dict(f=1.25, ph=0.40, b=0.45),
            dict(f=1.15, ph=0.0, b=0.2),
        ]
        b = dict(table[j])
        amp = 1.5 if j in (0, 2, 7) else 1.0
        b["A"] = A * amp
        return b
    table = [
        dict(cy=0.0, r=3.0),      # almost pure cylinder, very anisotropic stretch
        dict(cy=0.35, r=2.2),
        dict(cy=-0.35, r=0.3),
        dict(cy=0.5, r=3.2),
        dict(cy=-0.5, r=0.0),
        dict(cy=0.25, r=1.8),
        dict(cy=-0.25, r=2.6),
        dict(cy=0.15, r=1.0),
    ]
    t = table[j]
    ex = float(REGIMES["C"]["eps"]) * 1.6 * float(t["r"])
    return {"A": A * (1.45 if j in (0, 3) else 1.0), "cy": float(t["cy"]),
            "eps_x": ex, "eps_y": -0.35 * ex}


def sample_bending(key: str, rng: np.random.Generator, mod: float = 1.0,
                   adversarial: bool = False, index: int = 0) -> Dict[str, object]:
    """Draw a bending field of the regime (adversarial: hand-designed extremes)."""
    cfg = REGIMES[key]
    kind = str(cfg["kind"])
    A = float(cfg["A"]) * float(mod)
    if adversarial:
        return _adversarial_bending(kind, index, A)
    if kind == "bend":
        C = np.zeros((3, 3))
        C[0, 0] = 1.0
        C[1, 0] = rng.uniform(-0.55, 0.55)
        C[0, 1] = rng.uniform(-0.55, 0.55)
        C[2, 0] = rng.uniform(-0.35, 0.35)
        C[0, 2] = rng.uniform(-0.35, 0.35)
        C[1, 1] = rng.uniform(-0.40, 0.40)
        C[2, 1] = rng.uniform(-0.25, 0.25)
        C[1, 2] = rng.uniform(-0.25, 0.25)
        C[2, 2] = rng.uniform(-0.20, 0.20)
        return _rescale_bend({"C": C.ravel().tolist()}, A)
    if kind == "wave":
        f0 = float(cfg["f"])
        return {"A": A, "f": f0 * float(1.0 + rng.uniform(-0.08, 0.08)),
                "ph": float(rng.uniform(-0.25, 0.25)),
                "b": float(0.2 + rng.uniform(-0.12, 0.12))}
    ex = float(cfg["eps"]) * float(mod) * float(rng.uniform(0.7, 1.3))
    return {"A": A, "cy": float(rng.uniform(-0.15, 0.15)),
            "eps_x": ex, "eps_y": -0.35 * ex}


# --------------------------------------------------------------------------- #
# contact pressure poses
# --------------------------------------------------------------------------- #
def press_field(poses: Sequence[Tuple[float, float, float, float]],
                xy: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    X, Y = xy
    p = np.zeros(X.size)
    for x, y, a, s in poses:
        r2 = (X - x) ** 2 + (Y - y) ** 2
        p += a * np.exp(-r2 / (2.0 * s * s))
    return p


def make_poses(kind: str, rng: np.random.Generator,
               sigma: Tuple[float, float] = (0.10, 0.22),
               n_press: Tuple[int, int] = (1, 3),
               adversarial: bool = False, index: int = 0) -> List[Tuple[float, float, float, float]]:
    """Press poses as ``(x, y, amplitude, sigma)`` tuples on the contact grid."""
    if not adversarial:
        k = int(rng.integers(n_press[0], n_press[1] + 1))
        return [
            (float(rng.uniform(0.22, 0.78)), float(rng.uniform(0.22, 0.78)),
             float(rng.uniform(0.5, 1.0)), float(rng.uniform(*sigma)))
            for _ in range(k)
        ]
    extreme = [
        [(0.50, 0.50, 1.0, 0.06)],                                   # narrow centre spike
        [(0.50, 0.50, 1.0, 0.34)],                                   # near-uniform wide patch
        [(0.27, 0.27, 1.0, 0.12)],                                   # near-corner patch
        [(0.73, 0.73, 1.0, 0.12)],                                   # opposite corner
        [(0.50, 0.50, 1.75, 0.14)],                                  # overloaded
        [(0.30, 0.50, 1.0, 0.12), (0.70, 0.50, 1.0, 0.12)],          # symmetric pair
        [(0.50, 0.26, 1.0, 0.09), (0.50, 0.74, 0.6, 0.18)],          # asymmetric two-patch
        [(0.26, 0.50, 1.0, 0.14)],                                   # one-sided
        [(0.50, 0.50, 0.45, 0.14)],                                  # weak press
        [(0.34, 0.66, 1.0, 0.09), (0.66, 0.34, 1.0, 0.09),
         (0.50, 0.50, 0.8, 0.20)],                                   # three patches
    ]
    return list(extreme[int(index) % len(extreme)])


# --------------------------------------------------------------------------- #
# FEM plumbing
# --------------------------------------------------------------------------- #
def neutral_z(spec: SolidSpecQ2) -> float:
    """Elastic neutral plane (modulus-weighted centroid) of the layering."""
    if spec.symmetric_bilayer:
        total = 2.0 * spec.t_skin + spec.t_back
        layers = [(spec.t_skin, spec.E_skin), (spec.t_back, spec.E_back),
                  (spec.t_skin, spec.E_skin)]
        z0 = -0.5 * total
    else:
        layers = [(spec.t_back, spec.E_back), (spec.t_skin, spec.E_skin)]
        z0 = -spec.t_back
    num = 0.0
    den = 0.0
    z = z0
    for t, E in layers:
        num += E * t * (z + 0.5 * t)
        den += E * t
        z += t
    return num / den


def build_fem(nx: int, symmetric: bool = False) -> SolidFEMQ2:
    spec = SolidSpecQ2(nx=int(nx), ny=int(nx), symmetric_bilayer=bool(symmetric),
                       n_load_steps=1, **SPECIMEN)
    return SolidFEMQ2(spec)


def bottom_bc(fem: SolidFEMQ2, kind: str, b: Dict[str, object]) -> np.ndarray:
    """Prescribed bottom-face displacement ``(n_bottom, 3)`` of a bending state."""
    bn = fem.bottom_nodes
    w, wx, wy, ux, uy = bending_field(kind, fem.X[bn, 0], fem.X[bn, 1], b)
    zc = neutral_z(fem.spec)
    z = fem.X[bn, 2]
    u = np.empty((bn.size, 3), dtype=float)
    u[:, 0] = -(z - zc) * wx + (0.0 if ux is None else ux)
    u[:, 1] = -(z - zc) * wy + (0.0 if uy is None else uy)
    u[:, 2] = w
    return u


def peak_amplitude(E: np.ndarray) -> np.ndarray:
    """Rectified peak principal Green--Lagrange strain of a ``(..., 3)`` field."""
    lam = inplane_principal(E[..., 0], E[..., 1], E[..., 2])
    return np.clip(lam[..., 1], 0.0, None)


def _noisy_tensor(Y: np.ndarray, sigma: float, rng: np.random.Generator):
    """Add symmetric transducer noise to the three in-plane tensor components."""
    M = Y.shape[0]
    A = rng.normal(size=(M, M, 2, 2)) * float(sigma)
    A = 0.5 * (A + np.swapaxes(A, -1, -2))
    return (Y[..., 0] + A[..., 0, 0], Y[..., 1] + A[..., 0, 1], Y[..., 2] + A[..., 1, 1])


def _normalise(p: np.ndarray, G0: np.ndarray, q_target: float) -> np.ndarray:
    """Scale a press field so that the *linear kernel* predicts ``q_target``."""
    a = float(np.max(G0 @ p)) if p.size else 0.0
    return p * (float(q_target) / max(a, 1e-300))


# --------------------------------------------------------------------------- #
# calibrated linear observation operator
# --------------------------------------------------------------------------- #
def design_loads(seed: int = 20270301, n_random: int = 256) -> np.ndarray:
    """Positive design loads (unit total force) used to fit the linear operator.

    The scalar reading ``q = max(lam_max(E), 0)`` of a *sum* of contact loads is
    **not** additive in the loads: ``lam_max`` is convex, so the rectified
    per-column response ``sum_k p_k max(lam_max(R_k), 0)`` systematically
    over-predicts the true reading (measured here: 24--30 % of the peak).  The
    calibrated operator ``G0 >= 0`` is therefore the *non-negative least-squares*
    additive surrogate of the reading over a declared design population of
    positive loads, which is exactly the object module 4 assumes (``q = G0 p``,
    ``G0 >= 0``); the residual non-additivity is charged to ``delta_tot``.
    """
    K = M_CONTACT * M_CONTACT
    rng = np.random.default_rng(int(seed))
    rows = [np.eye(K)]                     # single-basis probes
    for _ in range(int(n_random)):
        g = rng.gamma(0.7, 1.0, size=K)
        rows.append(g / max(g.sum(), 1e-300))
    return np.vstack(rows)


def fit_kernel(response: np.ndarray, loads: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:
    """Non-negative least-squares additive kernel of a linearised tensor response.

    ``response`` has shape ``(K, n_sensor, 3)`` (strain per unit load basis
    column) and ``loads`` shape ``(S, K)``.  Returns ``(G, diag)`` with
    ``G[i, k] >= 0`` minimising ``sum_s (G[i] . p_s - q_i(p_s))^2``.
    """
    from scipy.optimize import nnls

    R = np.asarray(response, dtype=float)
    K, N, _ = R.shape
    P = np.asarray(loads, dtype=float)
    T = np.tensordot(P, R, axes=(1, 0))            # (S, N, 3)
    q = peak_amplitude(T).reshape(P.shape[0], N)
    G = np.empty((N, K), dtype=float)
    res = np.empty(N, dtype=float)
    for i in range(N):
        g, r = nnls(P, q[:, i])
        G[i] = g
        res[i] = r
    diag = {
        "fit_max_abs": float(np.max(np.abs(G @ P.T - q.T))),
        "fit_mean_abs": float(np.mean(np.abs(G @ P.T - q.T))),
        "fit_rel_sup": float(np.max(np.abs(G @ P.T - q.T)) / max(float(q.max()), 1e-300)),
        "zero_fraction": float(np.mean(G <= 1e-14)),
    }
    return G, diag


# --------------------------------------------------------------------------- #
# worker (runs the 3D solid solve of one frame)
# --------------------------------------------------------------------------- #
def _frame_worker(task: Dict[str, object]) -> Dict[str, object]:
    kind = str(task["kind"])
    nx = int(task["nx"])
    fem = build_fem(nx)
    b = task["bending"]
    ub = bottom_bc(fem, kind, b)
    t0 = time.perf_counter()
    pre = fem.solve(ub, np.zeros((fem.n_nodes, 3)),
                    n_steps=int(task.get("n_bend_steps", 1)))
    t1 = time.perf_counter()
    p = np.asarray(task["p"], dtype=float)
    out: Dict[str, object] = {
        "pre_it": int(pre.iterations), "pre_conv": bool(pre.converged),
        "n_nodes": int(fem.n_nodes), "n_elems": int(fem.n_elems), "ndof": int(fem.ndof),
        "sensor_xy": SENSOR_XY,
    }
    if task.get("solve_load", True):
        sol = fem.solve(ub, fem.contact_force(p), u0=pre.u,
                        n_steps=int(task.get("n_load_steps", 1)))
        t2 = time.perf_counter()
        E = fem.observe(sol.u, pre.u, xy=SENSOR_XY, plane="top")
        out.update({
            "E_top": E,
            "load_it": int(sol.iterations), "load_conv": bool(sol.converged),
            "residual": float(sol.residual), "min_detF": float(sol.min_detF),
            "bottom_reaction": np.asarray(sol.bottom_reaction, dtype=float),
            "top_applied": np.asarray(sol.top_applied, dtype=float),
            "reaction_balance": float(abs(
                np.sum(sol.bottom_reaction) + np.sum(sol.top_applied))
                / max(abs(np.sum(sol.top_applied)), 1e-300)),
            "wmax": float(np.max(np.abs(sol.u[:, 2]))),
            "t_pre_s": float(t1 - t0), "t_load_s": float(t2 - t1),
        })
        if task.get("want_interface", False):
            out["E_int"] = fem.observe(sol.u, pre.u, xy=SENSOR_XY, plane="interface")
    return out


# --------------------------------------------------------------------------- #
# samples / calibration containers
# --------------------------------------------------------------------------- #
@dataclass
class Sample3D:
    regime: str
    split: str                     # 'test' | 'calib'
    adversarial: bool
    seed: int
    Y11: np.ndarray                # noisy observation tensor (M_SENSOR, M_SENSOR)
    Y12: np.ndarray
    Y22: np.ndarray
    q_clean: np.ndarray            # noise-free peak amplitude field
    p_true: np.ndarray             # applied contact load on the contact grid
    Qb11: np.ndarray = None        # noisy bilayer differential tensor
    Qb12: np.ndarray = None
    Qb22: np.ndarray = None
    qb_clean: np.ndarray = None    # noise-free differential peak amplitude
    xy: Tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (SENSOR_XY[0], SENSOR_XY[1]))
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def F_true(self) -> float:
        return float(self.p_true.sum())

    @property
    def centroid_true(self) -> Tuple[float, float]:
        s = self.F_true
        if s <= 0.0:
            return (float("nan"), float("nan"))
        X, Y = SENSOR_XY if self.xy is None else self.xy
        return (float((self.p_true * X).sum() / s), float((self.p_true * Y).sum() / s))

    @property
    def G0(self) -> np.ndarray:
        return self.meta["G0"]


@dataclass
class Calibration3D:
    G0: np.ndarray                 # (n_sensor, K) rectified linear amplitude kernel
    delta_tot: float
    noise_sigma: float
    c2: float
    c3: float
    q_target: float
    model_gap: float
    Gb: np.ndarray = None          # bilayer differential kernel
    delta_b: float = 0.0
    noise_sigma_b: float = 0.0
    q_target_b: float = 0.0
    channel_sign_b: float = 1.0
    xy: Tuple[np.ndarray, np.ndarray] = field(
        default_factory=lambda: (SENSOR_XY[0], SENSOR_XY[1]))
    meta: Dict[str, object] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #
def _clean_frames(key: str, nx: int, G0: np.ndarray) -> List[Dict[str, object]]:
    """Benign clean frames (near-nominal geometry) of the declared domain."""
    spec = REGIMES[key]
    kind = str(spec["kind"])
    tasks: List[Dict[str, object]] = []
    for k in range(N_CAL_FRAMES):
        rng = np.random.default_rng(int(spec["seed"]) + 100 + k)
        b = sample_bending(key, rng, mod=float(rng.uniform(0.95, 1.05)))
        poses = make_poses(kind, rng, sigma=(0.11, 0.20), n_press=(1, 2))
        p = _normalise(press_field(poses, SENSOR_XY), G0, Q_TARGET)
        tasks.append({"kind": kind, "nx": nx, "bending": b, "p": p,
                      "want_interface": True, "meta": {"poses": list(poses), "bending": b}})
    return tasks


def _run_pool(tasks: Sequence[Dict[str, object]], n_workers: int) -> List[Dict[str, object]]:
    from concurrent.futures import ProcessPoolExecutor

    if n_workers <= 1:
        return [_frame_worker(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=int(n_workers)) as ex:
        return list(ex.map(_frame_worker, tasks))


def calibrate(key: str, nx: int = NX_BENCH, n_workers: int = 1) -> Calibration3D:
    """Offline calibration of ``(G0, delta_tot, c2, c3, Gb, delta_b)``."""
    from gcglobal.codazzi import calibrate as codazzi_calibrate
    from gcglobal.tensors import TensorField

    cfg = REGIMES[key]
    kind = str(cfg["kind"])
    fem = build_fem(nx)
    b_nom = nominal_bending(key)
    ub = bottom_bc(fem, kind, b_nom)
    pre = fem.solve(ub, np.zeros((fem.n_nodes, 3)), n_steps=1)
    if not pre.converged:
        pre = fem.solve(ub, np.zeros((fem.n_nodes, 3)), n_steps=3)

    # ---- linear response tensors of the unit contact loads on the nominal tangent
    K = M_CONTACT * M_CONTACT
    N = M_SENSOR * M_SENSOR
    unit_forces = np.zeros((fem.n_nodes, 3, K))
    unit_forces[:, 2, :] = -fem.load_basis
    resp = np.asarray(fem.linearized_strain_response(pre.u, unit_forces, xy=SENSOR_XY,
                                                     plane="top")).reshape(K, N, 3)
    resp_int = np.asarray(fem.linearized_strain_response(pre.u, unit_forces, xy=SENSOR_XY,
                                                         plane="interface")).reshape(K, N, 3)
    loads_design = design_loads()
    G0, fit_diag = fit_kernel(resp, loads_design)

    # ---- nominal operating point (centred press, amplitude set by G0 only)
    nom_poses = [(0.5, 0.5, 1.0, 0.13)]
    p_nom = _normalise(press_field(nom_poses, SENSOR_XY), G0, Q_TARGET)
    q_target = float(np.max(G0 @ p_nom))

    # ---- clean calibration frames: model gap, superposition defect, Codazzi
    tasks = _clean_frames(key, nx, G0)
    tasks.insert(0, {"kind": kind, "nx": nx, "bending": b_nom, "p": p_nom,
                     "want_interface": True, "meta": "nominal"})
    # linearised response to the nominal load on the nominal tangent
    dE_lin = np.tensordot(p_nom, resp, axes=(0, 0))
    q_lin = peak_amplitude(dE_lin).reshape(-1)
    sup_defect = float(np.max(np.abs(q_lin - G0 @ p_nom)))

    results = _run_pool(tasks, n_workers)
    for r, t in zip(results, tasks):
        r["p"] = np.asarray(t["p"], dtype=float)
        r["poses"] = t["meta"]["poses"] if isinstance(t["meta"], dict) else nom_poses

    nom = results[0]
    E_nom = nom["E_top"]
    q_nom_fem = peak_amplitude(E_nom)
    resid = []
    for r in results:
        qf = peak_amplitude(r["E_top"]).reshape(-1)
        resid.append(float(np.max(np.abs(qf - G0 @ r["p"]))))
    model_gap = float(np.max(resid))
    noise_sigma = R_NOISE * q_target
    delta_tot = 1.5 * model_gap + 3.0 * noise_sigma

    # ---- Codazzi truncation moduli on the clean nominal frame
    field = TensorField(E_nom[..., 0], E_nom[..., 1], E_nom[..., 2],
                        delta_tot=delta_tot, h=SENSOR_H)
    cz = codazzi_calibrate(field)
    q_sets = field.q_sets()

    # ---- bilayer differential channel: E_top - E_interface
    sign_b = 1.0
    D_nom = E_nom - nom["E_int"]
    qd_nom = peak_amplitude(sign_b * D_nom)
    # kernel of the differential channel (same calibrated NNLS additive operator)
    Gb, fit_diag_b = fit_kernel(sign_b * (resp - resp_int), loads_design)
    q_target_b = float(np.max(Gb @ p_nom))
    resid_b = []
    for r in results:
        qd = peak_amplitude(sign_b * (r["E_top"] - r["E_int"])).reshape(-1)
        resid_b.append(float(np.max(np.abs(qd - Gb @ r["p"]))))
    gap_b = float(np.max(resid_b))
    noise_sigma_b = R_NOISE * max(q_target_b, 1e-300)
    delta_b = 1.5 * gap_b + 3.0 * noise_sigma_b
    # diagnostics on branch structure of the observed tensor field
    n_two = int(sum(1 for s in q_sets if len(s) == 2))
    widths = [float(s[-1][1] - s[0][0]) for s in q_sets if len(s) > 0]

    meta = {
        "kind": kind, "nx": int(nx),
        "n_nodes": int(fem.n_nodes), "n_elems": int(fem.n_elems), "ndof": int(fem.ndof),
        "b_nominal": b_nom, "p_nom": p_nom.tolist(), "F_nominal": float(p_nom.sum()),
        "q_target": q_target, "q_nom_fem_max": float(q_nom_fem.max()),
        "model_gap": model_gap, "delta_tot": float(delta_tot),
        "noise_sigma": float(noise_sigma),
        "delta_over_qmax": float(delta_tot / max(float(q_nom_fem.max()), 1e-300)),
        "superposition_defect": sup_defect,
        "kernel_fit": fit_diag, "kernel_fit_b": fit_diag_b,
        "kernel_max": float(G0.max()), "kernel_nnz_fraction": float(1.0 - fit_diag["zero_fraction"]),
        "clean_residuals": resid,
        "codazzi": cz, "c2": float(cz["c2"]), "c3": float(cz["c3"]),
        "n_two_branch_nodes": n_two,
        "median_q_width": float(np.median(widths)) if widths else float("nan"),
        "q_nom_max": float(q_nom_fem.max()), "q_nom_min": float(q_nom_fem.min()),
        "sign_b": float(sign_b),
        "q_target_b": q_target_b, "gap_b": gap_b, "delta_b": float(delta_b),
        "delta_b_over_qmax_b": float(delta_b / max(q_target_b, 1e-300)),
        "qd_nom_max": float(qd_nom.max()),
        "residual_balance_pre": float(abs(
            np.sum(pre.bottom_reaction) + np.sum(pre.top_applied))),
    }
    return Calibration3D(
        G0=G0, delta_tot=float(delta_tot), noise_sigma=float(noise_sigma),
        c2=float(cz["c2"]), c3=float(cz["c3"]), q_target=q_target,
        model_gap=model_gap, Gb=Gb, delta_b=float(delta_b),
        noise_sigma_b=float(noise_sigma_b), q_target_b=q_target_b,
        channel_sign_b=float(sign_b), xy=SENSOR_XY, meta=meta,
    )


# --------------------------------------------------------------------------- #
# sample generation
# --------------------------------------------------------------------------- #
def generate_samples(key: str, cal: Calibration3D, nx: int = NX_BENCH,
                     n_workers: int = 1, verbose: bool = False):
    """Test split (``n_random`` + ``n_adversarial``) and calibration pool."""
    cfg = REGIMES[key]
    kind = str(cfg["kind"])
    n_random = int(cfg["n_random"])
    n_adv = int(cfg["n_adversarial"])
    n_calib = int(cfg["n_calib"])
    tasks: List[Dict[str, object]] = []
    plan: List[Dict[str, object]] = []

    for idx in range(n_random + n_adv + n_calib):
        amp = 1.0
        if idx < n_random:
            split, adv = "test", False
            seed = int(cfg["seed"]) + 500 + idx
            rng = np.random.default_rng(seed)
            mod = float(rng.uniform(0.6, 1.4))
            b = sample_bending(key, rng, mod=mod)
            poses = make_poses(kind, rng)
            tag = "random"
        elif idx < n_random + n_adv:
            split, adv = "test", True
            j = idx - n_random
            seed = int(cfg["seed"]) + 9000 + j
            rng = np.random.default_rng(seed)
            mod = float(rng.uniform(0.85, 1.20))
            b = sample_bending(key, rng, mod=mod, adversarial=True, index=j)
            poses = make_poses(kind, rng, adversarial=True, index=j)
            tag = "adversarial"
            # exposures outside the nominal operating point: overloaded press (index 4)
            # and weak press (index 8) are kept at their physical amplitude, every other
            # frame is normalised so G0 predicts q_target.
            if j % 10 == 4:
                amp = 1.55
            elif j % 10 == 8:
                amp = 0.50
        else:
            split, adv = "calib", False
            j = idx - n_random - n_adv
            seed = int(cfg["seed"]) + 3000 + j
            rng = np.random.default_rng(seed)
            mod = float(rng.uniform(0.95, 1.05))
            b = sample_bending(key, rng, mod=mod)
            poses = make_poses(kind, rng, sigma=(0.11, 0.20), n_press=(1, 2))
            tag = "calib"
        p = _normalise(press_field(poses, SENSOR_XY), cal.G0, cal.q_target * amp)
        tasks.append({"kind": kind, "nx": nx, "bending": b, "p": p, "want_interface": True})
        plan.append({"split": split, "adversarial": adv, "seed": seed,
                     "poses": [list(map(float, q)) for q in poses], "bending": b,
                     "tag": tag, "p": p, "amp": amp})

    t0 = time.perf_counter()
    results = _run_pool(tasks, n_workers)
    if verbose:
        print(f"  [{key}] {len(tasks)} frames solved in {time.perf_counter()-t0:.1f}s")

    samples: List[Sample3D] = []
    for idx, (pl, r) in enumerate(zip(plan, results)):
        p = pl["p"]
        E = r["E_top"]
        rng = np.random.default_rng(int(pl["seed"]) + 77)
        Y11, Y12, Y22 = _noisy_tensor(E, cal.noise_sigma, rng)
        q_clean = peak_amplitude(E)
        q_clean_flat = q_clean.reshape(-1)
        D = cal.channel_sign_b * (E - r["E_int"])
        qb_clean = peak_amplitude(D)
        Qb11, Qb12, Qb22 = _noisy_tensor(D, cal.noise_sigma_b, rng)
        resid = float(np.max(np.abs(q_clean_flat - cal.G0 @ p)))
        meta = {
            "kind": kind, "tag": pl["tag"], "poses": pl["poses"],
            "bending": pl["bending"], "amp": float(pl.get("amp", 1.0)),
            "w_over_t": float(r["wmax"] / (SPECIMEN["t_back"] + SPECIMEN["t_skin"])),
            "pre_it": r["pre_it"], "load_it": r["load_it"],
            "pre_conv": r["pre_conv"], "load_conv": r["load_conv"],
            "newton_residual": r["residual"], "min_detF": r["min_detF"],
            "model_residual": resid, "model_residual_over_delta": resid / cal.delta_tot,
            "bottom_reaction": r["bottom_reaction"].tolist(),
            "top_applied": r["top_applied"].tolist(),
            "reaction_balance": r["reaction_balance"],
            "q_clean_max": float(q_clean.max()),
            "q_noisy_max": float(peak_amplitude(np.stack([Y11, Y12, Y22], -1)).max()),
            "qb_clean_max": float(qb_clean.max()),
            "t_pre_s": r["t_pre_s"], "t_load_s": r["t_load_s"],
            "n_contact_nodes": int(p.size), "G0": cal.G0,
        }
        samples.append(Sample3D(
            regime=key, split=pl["split"], adversarial=bool(pl["adversarial"]),
            seed=int(pl["seed"]), Y11=Y11, Y12=Y12, Y22=Y22, q_clean=q_clean,
            p_true=p, Qb11=Qb11, Qb12=Qb12, Qb22=Qb22, qb_clean=qb_clean,
            xy=SENSOR_XY, meta=meta,
        ))
    return samples


# --------------------------------------------------------------------------- #
# cache
# --------------------------------------------------------------------------- #
CACHE_DIR = os.path.join(HERE, "cache")


def cache_path(key: str, nx: int = NX_BENCH) -> str:
    return os.path.join(CACHE_DIR, f"regime_{key}_nx{int(nx)}.pkl")


def build_regime(key: str, nx: int = NX_BENCH, n_workers: int = 1,
                 verbose: bool = True, save: bool = True):
    t0 = time.perf_counter()
    cal = calibrate(key, nx=nx, n_workers=n_workers)
    if verbose:
        m = cal.meta
        print(f"[{key}] calibrate nx={nx}: gap={cal.model_gap:.4g} delta={cal.delta_tot:.4g} "
              f"(delta/qmax={m['delta_over_qmax']:.3f}) c2={cal.c2:.4g} c3={cal.c3:.4g} "
              f"two-branch nodes={m['n_two_branch_nodes']}/64 sign_b={cal.channel_sign_b:+.0f} "
              f"delta_b={cal.delta_b:.4g} [{time.perf_counter()-t0:.1f}s]")
    samples = generate_samples(key, cal, nx=nx, n_workers=n_workers, verbose=verbose)
    if save:
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cache_path(key, nx), "wb") as fh:
            pickle.dump({"cal": cal, "samples": samples}, fh)
        if verbose:
            print(f"[{key}] wrote {cache_path(key, nx)} ({len(samples)} samples, "
                  f"{time.perf_counter()-t0:.1f}s)")
    return cal, samples


def load_regime(key: str, nx: int = NX_BENCH):
    with open(cache_path(key, nx), "rb") as fh:
        d = pickle.load(fh)
    return d["cal"], d["samples"]


def main(regimes: Sequence[str] = ("A", "B", "C"), nx: int = NX_BENCH,
         n_workers: int = 1) -> None:
    for key in regimes:
        build_regime(key, nx=nx, n_workers=n_workers)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--regimes", default="A,B,C")
    ap.add_argument("--nx", type=int, default=NX_BENCH)
    ap.add_argument("--workers", type=int, default=1)
    a = ap.parse_args()
    main(tuple(a.regimes.split(",")), nx=a.nx, n_workers=a.workers)

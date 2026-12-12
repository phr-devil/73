"""Synthetic generators for the acceptance tests.

Ground truth is always constructed *forward* and *exactly Codazzi-consistent*:

    Y = iso * I + dev * m m^T ,      m = (cos 37 deg, sin 37 deg)

Both eigenvalues are then exact -- ``iso`` and ``iso + dev`` -- and

    d_h -> dq/dx ,  d_v -> dq/dy      with q = iso + dev ,

because ``iso * I`` contributes ``grad(iso)`` (a gradient, hence
integrability-neutral) and ``dev * m m^T`` contributes ``grad(dev)`` as long as
``dev`` varies only along the ruling ``u = (-sin 37 deg, cos 37 deg)``, i.e. as
long as ``grad(dev)`` is perpendicular to ``m``.  Those are exactly the
component-level Codazzi identities of module 2, so the generator and the solver
share one definition of "legal" -- no eigen-transport convention in between.

``q_true`` is pushed through a non-local elastic kernel ``q = G0 p``, ``p >= 0``
(two concurrent press points on a pedestal), so module 4 has a truth to certify.
``iso`` is then the *umbilic* part and ``dev`` the *deviatoric* deviator; both
vary over the grid, so the second spectral branch is genuinely 2-D heterogeneous
and can only be discarded by the intersection of module 3 -- never by an
alignment assumption.

``make_cylinder`` produces the opposite regime (constant curvature everywhere):
both spectral branches are spatially constant, both stay globally admissible,
and the honest answer is ``AMBIGUOUS_BRANCHES``.
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

from .tensors import TensorField

__all__ = [
    "Scenario",
    "grid",
    "gaussian_kernel",
    "press_field",
    "make_scenario",
    "make_cylinder",
    "inject_defect",
    "add_codazzi_null",
]


def grid(M: int) -> Tuple[np.ndarray, np.ndarray]:
    g = np.arange(M) / (M - 1)
    return np.meshgrid(g, g, indexing="xy")


def gaussian_kernel(X: np.ndarray, Y: np.ndarray, sigma: float, gain: float = 1.0) -> np.ndarray:
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    d2 = ((pts[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
    return gain * np.exp(-d2 / (2.0 * sigma * sigma))


def press_field(
    X: np.ndarray,
    Y: np.ndarray,
    points: Sequence[Tuple[float, float, float, float]],
) -> np.ndarray:
    """Sum of Gaussian pressure footprints ``(x, y, amplitude, width)``."""
    p = np.zeros(X.size)
    for cx, cy, amp, wid in points:
        r2 = (X.ravel() - cx) ** 2 + (Y.ravel() - cy) ** 2
        p += amp * np.exp(-r2 / (2.0 * wid * wid))
    return p


@dataclass
class Scenario:
    M: int
    delta_tot: float
    X: np.ndarray
    Y: np.ndarray
    G0: Optional[np.ndarray]
    p_true: np.ndarray
    q_true: np.ndarray  # the amplitude truth = the larger eigenvalue
    lam1: np.ndarray  # smaller eigenvalue  (= iso)
    lam2: np.ndarray  # larger eigenvalue   (= iso + dev = q_true)
    theta: np.ndarray
    field: TensorField
    iso: np.ndarray
    dev: np.ndarray
    meta: Dict[str, object] = dc_field(default_factory=dict)

    # ------------------------------------------------------------------ truth
    @property
    def h(self) -> float:
        return float(self.field.h)

    @property
    def f_true(self) -> float:
        return float(self.p_true.sum())

    @property
    def centroid_true(self) -> Tuple[float, float]:
        s = float(self.p_true.sum())
        if s <= 0.0:
            return (float("nan"), float("nan"))
        xs = self.X.ravel()
        ys = self.Y.ravel()
        return (float((self.p_true * xs).sum() / s), float((self.p_true * ys).sum() / s))

    def j_true(self, r_safe: float) -> float:
        return self.f_true - r_safe * self.f_true

    def fresh_field(self) -> TensorField:
        """A cache-cold :class:`TensorField` over the same observations.

        Needed for honest timing: the rational ``Q_tot`` construction is cached
        on the field object, so reusing it would hide module 1 behind the cache.
        """
        return TensorField(
            self.field.Y11, self.field.Y12, self.field.Y22, self.delta_tot, self.field.h
        )


def _assemble(
    iso: np.ndarray,
    dev: np.ndarray,
    theta: np.ndarray,
    delta_tot: float,
    h: float,
    noise_level: float,
    rng: np.random.Generator,
) -> TensorField:
    base = TensorField.from_isotropic_deviatoric(iso, dev, theta, delta_tot=delta_tot, h=h)
    if noise_level <= 0.0:
        return base

    M = iso.shape[0]
    A = rng.uniform(-1.0, 1.0, size=(M, M, 2, 2))
    A = 0.5 * (A + np.swapaxes(A, -1, -2))
    spec = np.abs(np.linalg.eigvalsh(A)).max(axis=-1)
    scale = np.where(spec > 1e-12, noise_level / np.maximum(spec, 1e-12), 0.0)
    N = A * scale[..., None, None]

    return TensorField(
        base.Y11 + N[..., 0, 0],
        base.Y12 + N[..., 0, 1],
        base.Y22 + N[..., 1, 1],
        delta_tot=delta_tot,
        h=h,
    )


def _ruling_profile(X: np.ndarray, Y: np.ndarray, theta_deg: float) -> np.ndarray:
    """Normalised coordinate along the ruling ``u = (-sin th, cos th)`` in [0, 1]."""
    th = np.deg2rad(theta_deg)
    ux, uy = -np.sin(th), np.cos(th)
    s = ux * X + uy * Y
    lo, hi = float(s.min()), float(s.max())
    return (s - lo) / (hi - lo)


def make_scenario(
    M: int = 12,
    delta_tot: float = 3e-4,
    sigma_kernel: float = 0.30,
    presses: Sequence[Tuple[float, float, float, float]] = (
        (0.34, 0.40, 1.0, 0.11),
        (0.68, 0.63, 0.8, 0.09),
    ),
    background: Tuple[float, float, float, float] = (0.5, 0.5, 0.55, 0.90),
    theta_deg: float = 37.0,
    dev_base: float = 0.10,
    dev_amp: float = 0.34,
    q_min_target: float = 0.55,
    noise_frac: float = 0.2,
    seed: int = 7,
) -> Scenario:
    """Oblique (37 deg) non-uniformly bent developable patch under a two-point press.

    ``theta_deg = 37`` keeps ``Y12 = dev sin(37) cos(37)`` non-zero at *every*
    node; ``dev`` varies along the ruling so the field is exactly Codazzi with
    potential ``q = iso + dev``; both eigenvalues vary over the grid, so the
    second branch is heterogeneous and the unique ``C`` must come out of the
    intersection alone.
    """
    rng = np.random.default_rng(seed)
    X, Y = grid(M)
    h = float(X[0, 1] - X[0, 0])

    G0 = gaussian_kernel(X, Y, sigma_kernel)
    p_raw = press_field(X, Y, list(presses) + [background])
    q_raw = G0 @ p_raw
    alpha = q_min_target / float(q_raw.min())
    p_true = p_raw * alpha
    q = (q_raw * alpha).reshape(M, M)

    t = _ruling_profile(X, Y, theta_deg)
    dev = dev_base + dev_amp * (t + 0.15 * np.sin(2.0 * np.pi * t))
    iso = q - dev
    if float(iso.min()) <= 0.0:
        raise ValueError(
            "iso must stay positive: raise q_min_target or lower dev_base/dev_amp"
        )

    theta = np.full_like(X, np.deg2rad(theta_deg))
    field = _assemble(iso, dev, theta, delta_tot, h, noise_frac * delta_tot, rng)

    return Scenario(
        M=M,
        delta_tot=delta_tot,
        X=X,
        Y=Y,
        G0=G0,
        p_true=p_true,
        q_true=q.ravel().copy(),
        lam1=iso,
        lam2=q,
        theta=theta,
        field=field,
        iso=iso,
        dev=dev,
        meta={
            "sigma_kernel": sigma_kernel,
            "theta_deg": theta_deg,
            "noise_frac": noise_frac,
            "q_range": (float(q.min()), float(q.max())),
            "iso_range": (float(iso.min()), float(iso.max())),
            "dev_range": (float(dev.min()), float(dev.max())),
            "codazzi_exact": True,
        },
    )


def make_cylinder(
    M: int = 12,
    delta_tot: float = 3e-4,
    q_a: float = 0.42,
    q_b: float = 0.13,
    theta_deg: float = 37.0,
    seed: int = 13,
) -> Scenario:
    """Constant-curvature cylinder: two spatially constant spectral branches.

    Both branches are globally admissible, so the honest output is
    ``AMBIGUOUS_BRANCHES`` with two exactly separated components around
    ``q_A = q_a`` and ``q_B = q_b``.  No kernel is involved (``G0 = None``):
    this scenario certifies the C-space trichotomy, not the downstream task.
    """
    if not (q_a > q_b > 0.0):
        raise ValueError("need q_a > q_b > 0")
    rng = np.random.default_rng(seed)
    X, Y = grid(M)
    h = float(X[0, 1] - X[0, 0])
    iso = np.full_like(X, float(q_b))
    dev = np.full_like(X, float(q_a) - float(q_b))
    theta = np.full_like(X, np.deg2rad(theta_deg))
    field = _assemble(iso, dev, theta, delta_tot, h, 0.0, rng)
    return Scenario(
        M=M,
        delta_tot=delta_tot,
        X=X,
        Y=Y,
        G0=None,
        p_true=np.zeros(M * M),
        q_true=np.full(M * M, float(q_a)),
        lam1=iso,
        lam2=np.full_like(X, float(q_a)),
        theta=theta,
        field=field,
        iso=iso,
        dev=dev,
        meta={
            "theta_deg": theta_deg,
            "q_A": float(q_a),
            "q_B": float(q_b),
            "codazzi_exact": True,
            "constant_curvature": True,
        },
    )


def inject_defect(
    scn: Scenario,
    mode: str = "deviatoric",
    center: Tuple[float, float] = (0.86, 0.86),
    radius: float = 0.15,
    amp: float = 2.2,
    rot_deg: float = 60.0,
    noise_frac: float = 0.2,
    seed: int = 11,
) -> Scenario:
    """Inject a local non-isometric distortion.

    ``mode='deviatoric'`` (the falsifying one) amplifies ``dev`` and rotates its
    axis by ``rot_deg`` inside the patch.  Both acts make ``grad(dev)`` leave the
    ruling direction, so the component-level Codazzi drift stops being a
    gradient: the plaquette circulation blows past its budget and the solver must
    localise a negative cycle there.

    ``mode='isotropic'`` (the control) perturbs only ``iso``, which is *free* --
    ``iso * I`` always contributes a gradient -- so the patch stays exactly
    Codazzi and must **not** be falsified.  That contrast is the point: the model
    refuses non-integrability, not large curvature.
    """
    if mode not in ("deviatoric", "isotropic"):
        raise ValueError("mode must be 'deviatoric' or 'isotropic'")
    rng = np.random.default_rng(seed)
    X, Y = scn.X, scn.Y
    cx, cy = center
    r2 = (X - cx) ** 2 + (Y - cy) ** 2
    w = np.exp(-r2 / (2.0 * radius * radius))

    iso = scn.iso.copy()
    dev = scn.dev.copy()
    theta = scn.theta.copy()

    if mode == "deviatoric":
        dev = dev * (1.0 + (amp - 1.0) * w)
        theta = theta + np.deg2rad(rot_deg) * w
    else:
        iso = iso * (1.0 + (amp - 1.0) * w)

    field = _assemble(iso, dev, theta, scn.delta_tot, scn.field.h, noise_frac * scn.delta_tot, rng)
    q_true = (iso + dev).ravel().copy()

    meta = dict(scn.meta)
    meta.update(
        {"defect": {"mode": mode, "center": center, "radius": radius, "amp": amp, "rot_deg": rot_deg}}
    )
    return Scenario(
        M=scn.M,
        delta_tot=scn.delta_tot,
        X=X,
        Y=Y,
        G0=scn.G0,
        p_true=scn.p_true,
        q_true=q_true,
        lam1=iso,
        lam2=np.asarray(iso + dev).reshape(X.shape),
        theta=theta,
        field=field,
        iso=iso,
        dev=dev,
        meta=meta,
    )


def add_codazzi_null(
    scn: Scenario,
    amplitude: float = 0.25,
    center: Tuple[float, float] = (0.55, 0.55),
    radius: float = 0.22,
) -> Scenario:
    """Add a **Codazzi-null** perturbation: shifts the spectrum, not the drift.

    With ``d`` the scheme-A stencil of module 2 (``axis=1`` is ``x``, ``axis=0``
    is ``y``), the two component-level Codazzi identities read

        D_h = d_x K22 - d_y K12 = 0 ,        D_v = d_y K11 - d_x K12 = 0 .

    Taking ``K12 = psi`` and accumulating *exclusively* along the transverse
    direction,

        K22[., j+1] = K22[., j] + d_y psi[., j]          (zero at j = 0)
        K11[i+1, .] = K11[i, .] + d_x psi[i, .]          (zero at i = 0)

    makes both identities hold **exactly** (discrete telescoping, no truncation
    error), so every edge drift -- and therefore every edge budget -- is left
    bit-for-bit untouched while the observed eigenvalues move by ``~amplitude``.
    The result is the one situation the model cannot absorb: a smooth,
    cycle-free, spectrally impossible observation -> ``INFEASIBLE`` with a
    localised culprit.  Used by the trichotomy tests.
    """
    from .codazzi import _fwd  # local import: only test data needs this

    M = scn.M
    X, Y = scn.X, scn.Y
    r2 = (X - center[0]) ** 2 + (Y - center[1]) ** 2
    psi = amplitude * np.exp(-r2 / (2.0 * radius * radius))

    d_y = _fwd(psi, 0)  # increment in the row direction
    d_x = _fwd(psi, 1)  # increment in the column direction

    # exclusive prefix sums: the edge (j -> j+1) must see the increment at j,
    # not the running total (an inclusive cumsum would be off by one node).
    k22 = np.zeros_like(psi)
    k22[:, 1:] = np.cumsum(d_y[:, :-1], axis=1)
    k11 = np.zeros_like(psi)
    k11[1:, :] = np.cumsum(d_x[:-1, :], axis=0)

    Y11 = scn.field.Y11 + k11
    Y12 = scn.field.Y12 + psi
    Y22 = scn.field.Y22 + k22
    field = TensorField(Y11, Y12, Y22, scn.delta_tot, scn.field.h)
    lam = np.linalg.eigvalsh(field.stacked())

    meta = dict(scn.meta)
    meta.update({"codazzi_null": {"amplitude": amplitude, "center": center, "radius": radius}})
    return Scenario(
        M=M,
        delta_tot=scn.delta_tot,
        X=X,
        Y=Y,
        G0=scn.G0,
        p_true=scn.p_true,
        q_true=lam[..., 1].ravel().copy(),
        lam1=lam[..., 0],
        lam2=lam[..., 1],
        theta=scn.theta,
        field=field,
        iso=scn.iso,
        dev=scn.dev,
        meta=meta,
    )

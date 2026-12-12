"""Three benchmark regimes, sampled from the independent nonlinear shell FEM.

Design rules (they are what keeps the benchmark free of the *inverse crime*):

1. the data come from :mod:`benchmarks.shell_fem`, a nonlinear finite-strain
   solver that never touches ``gcglobal``;
2. the forward model handed to *every* method (``G0``, ``delta_tot``, ``C2``,
   ``C3``) is calibrated **only on clean/nominal frames of the regime** -- a
   flat, unloaded calibration frame for ``G0``, a clean nominal frame for the
   Codazzi moduli -- and never on the sample under test;
3. the truth (``F``, centroid) is the applied nodal load of the FEM, not
   anything the solver can see.

Regimes
-------
``A``  isometric variable curvature (amplitude *and* axis vary) under 1--3
       point/small-patch presses; the adversarial poses include a single press
       sitting exactly on a convex crest, where local curvature stiffening
       cancels the press and the linear kernel over-predicts the amplitude.
``B``  a sign-changing wave (``cos`` in ``x``) with curvature inflection lines;
       this is where scheme A and scheme B of the Codazzi stencil are compared
       on real data (the stencil's ``O(h^2)`` vs ``O(h^3)`` truncation differs
       most where the curvature crosses zero).
``C``  non-isometric hyperelastic stretch: spherical cap / saddle with a
       prescribed in-plane prestrain ``eps_stretch``; used for the
       ``CERTIFIED -> ABSTAIN -> FALSIFIED`` phase sweep in
       :func:`gcglobal_phase_sweep`.

Each regime yields ``n_random`` randomised samples plus ``n_adversarial``
hand-designed extreme poses; all seeds are recorded with every sample.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from benchmarks.shell_fem import ShellFEM, ShellSolution, ShellSpec

__all__ = [
    "REGIMES",
    "RegimeSpec",
    "Sample",
    "background_curvature",
    "make_poses",
    "calibrate",
    "generate_samples",
    "gcglobal_phase_sweep",
]

# --------------------------------------------------------------------------- #
# regime definitions
# --------------------------------------------------------------------------- #
REGIMES: Dict[str, Dict[str, object]] = {
    "A": dict(
        name="A_isometric_variable_bend",
        kind="iso_bend",
        M=8,
        #: background curvature amplitude / axis
        kA=12.0,
        theta0_deg=20.0,
        theta_sweep_deg=35.0,
        k_var=0.45,
        #: operating point, in units of the shell thickness
        w_over_t=0.04,
        eps_stretch=0.0,
        n_press=(1, 3),
        press_sigma=(0.06, 0.16),
        n_random=50,
        n_adversarial=10,
        n_calib=40,
        seed=20261212,
    ),
    "B": dict(
        name="B_sign_changing_wave",
        kind="wave",
        M=8,
        kB=10.0,
        freq=1.25,
        theta0_deg=25.0,
        w_over_t=0.06,
        eps_stretch=0.0,
        n_press=(1, 2),
        press_sigma=(0.06, 0.14),
        n_random=50,
        n_adversarial=10,
        n_calib=40,
        seed=20261213,
    ),
    "C": dict(
        name="C_non_isometric_stretch",
        kind="cap_saddle",
        M=8,
        kC=14.0,
        eps_stretch=0.006,
        w_over_t=0.30,
        n_press=(1, 2),
        press_sigma=(0.05, 0.12),
        n_random=50,
        n_adversarial=10,
        n_calib=40,
        seed=20261214,
    ),
}


@dataclass
class RegimeSpec:
    key: str
    name: str
    kind: str
    M: int
    w_over_t: float
    eps_stretch: float
    n_random: int
    n_adversarial: int
    n_calib: int
    seed: int
    params: Dict[str, float] = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return self.M * self.M


def _spec(key: str) -> RegimeSpec:
    cfg = dict(REGIMES[key])
    kind = str(cfg.pop("kind"))
    name = str(cfg.pop("name"))
    M = int(cfg.pop("M"))
    w = float(cfg.pop("w_over_t"))
    eps = float(cfg.pop("eps_stretch", 0.0))
    nr = int(cfg.pop("n_random"))
    na = int(cfg.pop("n_adversarial"))
    nc = int(cfg.pop("n_calib", 0))
    sd = int(cfg.pop("seed"))
    cfg.pop("n_press", None)
    cfg.pop("press_sigma", None)
    params = {k: float(v) for k, v in cfg.items() if isinstance(v, (int, float))}
    return RegimeSpec(key=key, name=name, kind=kind, M=M, w_over_t=w, eps_stretch=eps,
                      n_random=nr, n_adversarial=na, n_calib=nc, seed=sd, params=params)


# --------------------------------------------------------------------------- #
# background curvature of the reference configuration
# --------------------------------------------------------------------------- #
def background_curvature(kind: str, X: np.ndarray, Y: np.ndarray,
                         params: Dict[str, float], mod: float = 1.0,
                         sign: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``b0 = k * m m^T`` (or an isotropic cap) on the reference surface."""
    if kind == "iso_bend":
        k = sign * mod * float(params["kA"]) * (
            1.0 - float(params["k_var"]) + float(params["k_var"]) * np.cos(2 * np.pi * X)
        )
        th = np.deg2rad(float(params["theta0_deg"]) + float(params["theta_sweep_deg"]) * X)
        c, s = np.cos(th), np.sin(th)
        return k * c * c, k * c * s, k * s * s
    if kind == "wave":
        k = sign * mod * float(params["kB"]) * np.cos(2 * np.pi * float(params["freq"]) * X)
        th = np.full_like(X, np.deg2rad(float(params["theta0_deg"])))
        c, s = np.cos(th), np.sin(th)
        return k * c * c, k * c * s, k * s * s
    if kind == "cap_saddle":
        # mod > 0: spherical cap (K > 0); sign = -1: saddle (K < 0)
        amp = sign * mod * float(params["kC"])
        return amp * np.ones_like(X), np.zeros_like(X), amp * np.ones_like(X)
    raise ValueError(f"unknown background kind {kind!r}")


def make_poses(kind: str, rng: np.random.Generator, M: int,
               n_press: Tuple[int, int], sigma: Tuple[float, float],
               adversarial: bool = False, index: int = 0) -> List[Tuple[float, float, float, float]]:
    """Press poses as ``(x, y, amplitude, sigma)`` tuples (amplitude normalised later)."""
    if not adversarial:
        k = int(rng.integers(n_press[0], n_press[1] + 1))
        out = []
        for _ in range(k):
            x = float(rng.uniform(0.1, 0.9))
            y = float(rng.uniform(0.1, 0.9))
            a = float(rng.uniform(0.5, 1.0))
            s = float(rng.uniform(*sigma))
            out.append((x, y, a, s))
        return out

    # hand-designed extremes: the operator gets a pose it was never calibrated on
    extreme = {
        "iso_bend": [
            [(0.0, 0.5, 1.0, 0.10)],          # ridge at maximum convexity
            [(0.5, 0.5, 1.0, 0.16)],          # flat-ish region, wide patch
            [(0.5, 0.5, 1.0, 0.06)],          # single-node-like spike at centre
            [(0.02, 0.02, 1.0, 0.10)],        # corner: finite-boundary effect
            [(0.98, 0.5, 1.0, 0.10)],          # opposite edge
            [(0.0, 0.5, 1.0, 0.10), (1.0, 0.5, 0.8, 0.10)],   # two curvature extremes
            [(0.25, 0.75, 1.0, 0.14), (0.75, 0.25, 0.9, 0.14)],  # anti-symmetric pair
            [(0.5, 0.5, 1.0, 0.30)],          # nearly uniform load
            [(0.05, 0.95, 1.0, 0.08)],        # opposite corner
            [(0.5, 0.5, 1.6, 0.10)],          # 60 % overload at the centre
        ],
        "wave": [
            [(0.0, 0.5, 1.0, 0.10)],          # crest
            [(0.2, 0.5, 1.0, 0.10)],          # inflection line (+->0)
            [(0.6, 0.5, 1.0, 0.10)],          # inflection line (0->-)
            [(0.4, 0.5, 1.0, 0.10)],          # trough
            [(0.0, 0.5, 1.0, 0.10), (0.4, 0.5, 1.0, 0.10)],   # crest + trough: sign flip
            [(0.2, 0.5, 1.0, 0.14), (0.6, 0.5, 1.0, 0.14)],
            [(0.5, 0.02, 1.0, 0.08)],         # boundary, weakest diffusion
            [(0.5, 0.5, 1.6, 0.12)],          # overload
            [(0.8, 0.8, 1.0, 0.18)],          # wide patch across inflection
            [(0.99, 0.99, 1.0, 0.06)],        # corner spike
        ],
        "cap_saddle": [
            [(0.5, 0.5, 1.0, 0.10)],          # apex: maximum membrane stiffening
            [(0.05, 0.05, 1.0, 0.10)],        # rim: membrane boundary layer
            [(0.5, 0.5, 1.0, 0.16)],          # wide patch at the apex
            [(0.5, 0.5, 1.6, 0.10)],          # overload
            [(0.25, 0.5, 1.0, 0.10), (0.75, 0.5, 1.0, 0.10)],
            [(0.5, 0.98, 1.0, 0.08)],
            [(0.02, 0.5, 1.0, 0.12)],
            [(0.5, 0.5, 1.0, 0.05)],          # spike
            [(0.9, 0.1, 1.0, 0.10)],
            [(0.5, 0.5, 2.2, 0.10)],          # 120 % overload
        ],
    }[kind]
    return list(extreme[index % len(extreme)])


def _press_field(poses: Sequence[Tuple[float, float, float, float]],
                 xy: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """Gaussian press patches sampled at the contact nodes ``xy``."""
    X, Y = xy
    p = np.zeros(X.size)
    for x, y, a, s in poses:
        r2 = (X - x) ** 2 + (Y - y) ** 2
        p += a * np.exp(-r2 / (2.0 * s * s))
    return p


# --------------------------------------------------------------------------- #
# samples
# --------------------------------------------------------------------------- #
@dataclass
class Sample:
    regime: str
    split: str                # 'train' | 'test'
    adversarial: bool
    seed: int
    Y11: np.ndarray           # noisy observation tensor (M_obs, M_obs)
    Y12: np.ndarray
    Y22: np.ndarray
    q_clean: np.ndarray       # noise-free amplitude field (diagnostics only)
    p_true: np.ndarray        # applied contact load (truth, on the contact grid)
    G0: np.ndarray            # linear forward model (n_obs, n_obs)
    b0: Tuple[np.ndarray, np.ndarray, np.ndarray]
    xy: Tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (np.zeros(0), np.zeros(0)))
    meta: Dict[str, object] = field(default_factory=dict)

    @property
    def F_true(self) -> float:
        return float(self.p_true.sum())

    @property
    def centroid_true(self) -> Tuple[float, float]:
        s = self.F_true
        if s <= 0.0:
            return (float("nan"), float("nan"))
        X, Y = self.xy
        return (float((self.p_true * X).sum() / s), float((self.p_true * Y).sum() / s))


@dataclass
class Calibration:
    G0: np.ndarray
    delta_tot: float
    noise_sigma: float
    c2: float
    c3: float
    p_scale: float
    model_gap: float           # max |q_FEM - G0 p| on the clean calibration frames
    noise_floor: float         # the pure measurement part of delta_tot
    w_over_t_achieved: float
    curl_report: Dict[str, float]
    eigen_bracket: Tuple[float, float]
    q_target: float = 0.0       # common operating point (model peak amplitude)
    xy: Tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (np.zeros(0), np.zeros(0)))
    meta: Dict[str, object] = field(default_factory=dict)


def _geometry(spec: RegimeSpec) -> Tuple[ShellSpec, np.ndarray, np.ndarray]:
    """Specimen + the full-grid coordinate arrays (one element boundary layer)."""
    shell = ShellSpec(M=spec.M + 2, M_obs=spec.M, eps_stretch=spec.eps_stretch)
    g = np.arange(shell.M) * shell.h
    X, Y = np.meshgrid(g, g, indexing="xy")
    return shell, X, Y


def _solve_pose(spec: RegimeSpec, b0, p: np.ndarray, shell: ShellSpec,
                q0: Optional[np.ndarray] = None) -> Tuple[ShellFEM, ShellSolution]:
    fem = ShellFEM(shell, *b0)
    sol = fem.solve(p, q0=q0)
    return fem, sol


def _target_scale(spec: RegimeSpec, shell: ShellSpec, b0, poses,
                  target_w: float) -> Tuple[float, float]:
    """Load scale that puts the peak deflection at ``target_w`` (2 fixed-point passes)."""
    fem = ShellFEM(shell, *b0)
    p_unit = _press_field(poses, fem.obs_xy)
    p_unit = p_unit / max(p_unit.max(), 1e-30)
    free = fem.free
    # linear estimate
    import scipy.linalg as sla
    K = fem.linear_stiffness()
    f = np.zeros(fem.ndof)
    f[fem.p_index] = p_unit
    q = np.zeros(fem.ndof)
    q[free] = sla.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
    w_lin = np.abs(q[2::6]).max()
    scale = target_w / max(w_lin, 1e-300)
    for _ in range(2):
        sol = fem.solve(p_unit * scale)
        w = np.abs(sol.dof(2)).max()
        if w <= 0:
            break
        scale *= target_w / w
    sol = fem.solve(p_unit * scale)
    return float(scale), float(np.abs(sol.dof(2)).max())


def _normalise(p: np.ndarray, G0: np.ndarray, q_target: float) -> np.ndarray:
    """Scale a press field so the *linear kernel* predicts the target peak amplitude.

    Only the calibrated kernel enters, never the truth: this is an exposure
    setting, not oracle information.
    """
    a = float(np.max(G0 @ p)) if p.size else 0.0
    return p * (q_target / max(a, 1e-300))


def calibrate(key: str) -> Calibration:
    """Offline calibration of ``(G0, delta_tot, C2, C3)`` on clean frames only.

    * ``G0`` -- ``dq/dp`` at zero load on the **nominal geometry** of the regime
      (a curved shell's linear stiffness already contains the ``-b0 w`` shallow
      shell coupling, so a *flat* calibration frame would mis-price the specimen;
      that mistake is measured and reported as ``flat_kernel_ratio``);
    * ``delta_tot`` -- ``1.5 x`` the largest ``|q_FEM - G0 p|`` observed on four
      *clean* frames of the same nominal geometry: the honest model/observation
      radius, never tuned on a test sample;
    * ``C2/C3`` -- from :func:`gcglobal.codazzi.calibrate` on the clean nominal
      frame, i.e. the stencil's truncation modulus, not a defect absorber.

    ``meta["superposition"]`` records how much of the gap is *not* nonlinearity
    but the loss of superposition in the scalarised observation (``lam_max`` of a
    sum is not the sum of ``lam_max``).  It is measured, not assumed: the same
    clean frame is solved linearly on the calibration tangent and compared with
    ``G0 p``.
    """
    from gcglobal.codazzi import calibrate as codazzi_calibrate
    from gcglobal.tensors import TensorField

    spec = _spec(key)
    params = spec.params
    shell, Xf, Yf = _geometry(spec)

    # ---- nominal geometry: the specimen the kernel is calibrated on
    b0_nom = background_curvature(spec.kind, Xf, Yf, params, mod=1.0, sign=+1.0)
    nom_fem = ShellFEM(shell, *b0_nom)
    xy = nom_fem.obs_xy

    # ---- operating point: a centred press scaled to the prescribed deflection
    nominal_poses = [(0.5, 0.5, 1.0, 0.10)]
    p_unit = _press_field(nominal_poses, xy)
    p_unit /= max(p_unit.max(), 1e-30)
    target_w = spec.w_over_t * shell.thickness
    p_scale, w_achieved = _target_scale(spec, shell, b0_nom, nominal_poses, target_w)

    # ---- linear kernel on the nominal (curved) geometry.
    # ``rectify=True`` keeps ``G0 >= 0``, which is module 4's premise (and what
    # makes the downstream LP bounded); its price is measured below as the
    # superposition defect and charged to ``delta_tot``.
    G0 = nom_fem.compliance_kernel(load_scale=0.02 * p_scale, rectify=True)
    # diagnostic: what a flat-frame kernel would have produced
    flat = ShellFEM(shell, np.zeros_like(Xf), np.zeros_like(Xf), np.zeros_like(Xf))
    G0_flat = flat.compliance_kernel(load_scale=0.02 * p_scale, rectify=True)
    flat_ratio = float(np.max(np.abs(G0_flat)) / max(np.max(np.abs(G0)), 1e-300))

    # ---- clean calibration frames: different benign poses, same nominal geometry.
    # Twelve frames, not four: the maximum gap over four draws under-estimates the
    # model error badly (measured: 0.34 qmax on 4 frames vs 0.49 on fresh ones),
    # and an under-estimated radius is exactly the kind of quiet unsoundness the
    # benchmark exists to expose.
    # Operating point of the *whole* benchmark: every frame -- calibration and
    # test alike -- is normalised so that the linear kernel predicts the same peak
    # amplitude ``q_target``.  Only ``G0`` enters this normalisation, never the
    # truth, so it is not oracle information; without it the radius would be
    # calibrated at one exposure and applied at another, and an absolute
    # ``delta_tot`` would be inflated by the amplitude mismatch alone.
    q_target = float(np.max(G0 @ (p_unit * p_scale)))
    residuals = []
    fields = []
    sup_resid = 0.0
    n_cal = 12
    for k in range(n_cal):
        rk = np.random.default_rng(spec.seed + 100 + k)
        poses = make_poses(spec.kind, rk, spec.M, (1, 2), (0.06, 0.14))
        p = _press_field(poses, xy)
        p = _normalise(p, G0, q_target)
        sol = nom_fem.solve(p)
        q_fem = nom_fem.observe(sol).reshape(-1)
        residuals.append(float(np.abs(q_fem - G0 @ p).max()))
        dY = nom_fem.tensor_increment(sol)
        fields.append(TensorField(dY[..., 0], dY[..., 1], dY[..., 2], delta_tot=1e-12,
                                  h=shell.h))
        if k < 4:
            sup_resid = max(sup_resid, float(
                np.abs(nom_fem.observe(_linear_solution(nom_fem, p)).reshape(-1)
                       - G0 @ p).max()))
    model_gap = float(np.max(residuals))

    # Observation radius, calibrated on clean frames only:
    #   delta_tot = 1.5 * (measured model gap) + 3 * (sensor noise radius)
    # The first term is the part of the radius that no amount of averaging can
    # remove (linear kernel vs. nonlinear continuum); the second is the physical
    # transducer noise, set at 0.3 % of the peak amplitude.
    noise_sigma = 0.003 * max(q_target, 1e-300)
    delta_tot = 1.5 * model_gap + 3.0 * noise_sigma

    # ---- Codazzi moduli C2/C3 from the clean nominal frame
    p_nom = p_unit * p_scale
    sol = nom_fem.solve(p_nom)
    dY = nom_fem.tensor_increment(sol)
    field = TensorField(dY[..., 0], dY[..., 1], dY[..., 2], delta_tot=delta_tot, h=shell.h)
    cal_cz = codazzi_calibrate(field)

    q_obs = nom_fem.observe(sol)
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
        curl_report=_curl_report(field, spec.M),
        eigen_bracket=bracket,
        q_target=float(q_target),
        xy=xy,
        meta={
            "codazzi": cal_cz,
            "poses": nominal_poses,
            "flat_kernel_ratio": flat_ratio,
            "clean_residuals": residuals,
            "delta_over_gap": delta_tot / max(model_gap, 1e-300),
            "superposition_defect": sup_resid,
            "superposition_over_gap": sup_resid / max(model_gap, 1e-300),
            "kernel_negative_fraction": float(np.mean(G0 < 0.0)),
            "delta_over_qmax": delta_tot / max(bracket[1], 1e-300),
            "M_fem": shell.M,
            "M_obs": shell.M_obs,
            "n_obs": int(xy[0].size),
        },
    )


def _linear_solution(fem: ShellFEM, p: np.ndarray) -> ShellSolution:
    """One linear solve on the zero-load tangent (kernel-consistency probe)."""
    import scipy.linalg as sla

    free = fem.free
    K = fem.linear_stiffness()
    f = np.zeros(fem.ndof)
    f[fem.p_index] = p
    q = np.zeros(fem.ndof)
    q[free] = sla.solve(K[np.ix_(free, free)], f[free], assume_a="pos")
    return ShellSolution(q=q, p=p, iterations=1, residual=0.0, converged=True)


def _curl_report(field, M: int) -> Dict[str, float]:
    """Discrete Codazzi circulation of a ``TensorField`` (max and budget)."""
    from gcglobal.codazzi import build_edge_graph

    g = build_edge_graph(field, delta_tot=field.delta_tot, scheme="A", c2=1.0, c3=1.0)
    return g.tolerance_report()


def _noisy_tensor(Y: np.ndarray, sigma: float,
                  rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add symmetric measurement noise to the observed tensor components."""
    M = Y.shape[0]
    A = rng.normal(size=(M, M, 2, 2)) * sigma
    A = 0.5 * (A + np.swapaxes(A, -1, -2))
    return (Y[..., 0] + A[..., 0, 0], Y[..., 1] + A[..., 0, 1], Y[..., 2] + A[..., 1, 1])


def generate_samples(key: str, cal: Optional[Calibration] = None,
                     verbose: bool = False) -> Tuple[List[Sample], Calibration]:
    """Produce ``n_random`` randomised + ``n_adversarial`` extreme samples."""
    spec = _spec(key)
    if cal is None:
        cal = calibrate(key)
    params = spec.params
    shell, Xf, Yf = _geometry(spec)
    xy = cal.xy
    if xy[0].size == 0:
        xy = ShellFEM(shell, np.zeros_like(Xf), np.zeros_like(Xf), np.zeros_like(Xf)).obs_xy

    n_train_random = int(round(0.6 * spec.n_random))
    samples: List[Sample] = []
    for idx in range(spec.n_random + spec.n_adversarial + spec.n_calib):
        adv = spec.n_random <= idx < spec.n_random + spec.n_adversarial
        calib = idx >= spec.n_random + spec.n_adversarial
        if calib:
            # shared offline calibration pool: clean frames, near-nominal
            # geometry, benign poses.  Every method gets exactly these.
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
        local_shell = ShellSpec(M=spec.M + 2, M_obs=spec.M, eps_stretch=eps)
        b0 = background_curvature(spec.kind, Xf, Yf, params, mod=mod, sign=sign)

        p = _press_field(poses, xy)
        p = _normalise(p, cal.G0, cal.q_target)

        fem, sol = _solve_pose(spec, b0, p, local_shell)
        q_clean = fem.observe(sol)
        Yd = fem.tensor_increment(sol)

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
                    "w_over_t": float(np.abs(sol.dof(2)).max() / local_shell.thickness),
                    "newton_iters": sol.iterations,
                    "newton_converged": sol.converged,
                    "model_residual": model_resid,
                    "model_residual_over_delta": model_resid / cal.delta_tot,
                    "q_noisy_max": float(q_noisy.max()),
                    "q_clean_max": float(q_clean.max()),
                    "n_contact_nodes": int(p.size),
                },
            )
        )
        if verbose:
            print(f"    [{key}] {idx:3d} split={split:5s} adv={int(adv)} "
                  f"F={p.sum():.3e} w/t={samples[-1].meta['w_over_t']:.2f} "
                  f"resid/delta={samples[-1].meta['model_residual_over_delta']:.2f}")

    return samples, cal


def _amplitude(Y11, Y12, Y22) -> np.ndarray:
    A = np.stack([np.stack([Y11, Y12], -1), np.stack([Y12, Y22], -1)], -2)
    lam = np.linalg.eigvalsh(A)
    return np.clip(lam[..., 1], 0.0, None)


# --------------------------------------------------------------------------- #
# regime C phase sweep
# --------------------------------------------------------------------------- #
def gcglobal_phase_sweep(M: int = 8, eps_grid: Sequence[float] = (0.0, 0.002, 0.005, 0.01, 0.02, 0.04),
                         k_grid: Sequence[float] = (-20.0, -12.0, -6.0, 0.0, 6.0, 12.0, 20.0),
                         seed: int = 20261214) -> List[Dict[str, object]]:
    """Sweep ``(eps_stretch, K_max)`` and record the GC-Global verdict transition.

    Each point is a *single-frame* experiment on the nominal pose; the returned
    rows carry everything :mod:`benchmarks.run_benchmarks` needs to write
    ``noniso_phase_sweep.csv``.
    """
    from gcglobal import GCSolver, SolveOptions
    from gcglobal.tensors import TensorField

    rows: List[Dict[str, object]] = []
    cal = calibrate("C")
    spec_c = _spec("C")
    shell = ShellSpec(M=M + 2, M_obs=M)
    g = np.arange(shell.M) * shell.h
    Xf, Yf = np.meshgrid(g, g, indexing="xy")
    probe = ShellFEM(shell, np.zeros_like(Xf), np.zeros_like(Xf), np.zeros_like(Xf))
    xy = probe.obs_xy
    p_unit = _press_field([(0.5, 0.5, 1.0, 0.10)], xy)
    p_unit /= p_unit.max()

    for eps in eps_grid:
        for kk in k_grid:
            local = ShellSpec(M=shell.M, M_obs=M, eps_stretch=float(eps))
            # cap for K > 0, saddle for K < 0
            amp = abs(float(kk))
            b0 = (amp * np.ones_like(Xf), np.zeros_like(Xf), amp * np.ones_like(Xf))
            if kk < 0:
                b0 = (amp * np.ones_like(Xf), np.zeros_like(Xf), -amp * np.ones_like(Xf))
            target_w = 0.30 * shell.thickness
            p_scale, w = _target_scale(spec_c, local, b0, [(0.5, 0.5, 1.0, 0.10)], target_w)
            p = p_unit * p_scale
            fem, sol = _solve_pose(spec_c, b0, p, local)
            Yd = fem.tensor_increment(sol)
            q_clean = fem.observe(sol)
            model_resid = float(np.abs(q_clean.reshape(-1) - cal.G0 @ p).max())

            field = TensorField(Yd[..., 0], Yd[..., 1], Yd[..., 2],
                                delta_tot=cal.delta_tot, h=shell.h)
            res = GCSolver(
                field,
                SolveOptions(delta_tot=cal.delta_tot, kernel=cal.G0,
                             coordinates=xy, c2=cal.c2, c3=cal.c3,
                             policy="abstain", r_safe=1.25),
            ).solve()

            f_ok = None
            if res.downstream is not None and res.downstream.force.f_lb is not None:
                f_ok = bool(res.downstream.force.f_lb - 1e-30 <= p.sum() <= res.downstream.force.f_ub + 1e-30)
            rows.append(
                {
                    "eps_stretch": float(eps),
                    "K_max": float(kk),
                    "region": float(kk * kk) * (1 if kk >= 0 else -1),
                    "w_over_t": float(np.abs(sol.dof(2)).max() / shell.thickness),
                    "model_residual": model_resid,
                    "model_residual_over_delta": model_resid / cal.delta_tot,
                    "status": res.status,
                    "c_status": res.c_status,
                    "n_components": len(res.c_set),
                    "n_certified": int(sum(1 for c in res.node_certs if c.status == "CERTIFIED")),
                    "C_width": None if res.c_interval() is None else float(res.c_interval()[1] - res.c_interval()[0]),
                    "F_LB": None if res.downstream is None else res.downstream.force.f_lb,
                    "F_UB": None if res.downstream is None else res.downstream.force.f_ub,
                    "F_true": float(p.sum()),
                    "F_covered": f_ok,
                    "verdict": None if res.downstream is None else res.downstream.verdict,
                    "core_ms": res.core_ms,
                }
            )
    return rows

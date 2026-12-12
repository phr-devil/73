"""Composite flexible electronic-skin FEM -- backplate + soft elastomer sensing layer.

Why a second specimen
---------------------
A *single* thin shell under a point press answers with a highly anisotropic
local bending curvature: the increment ``Delta Y = E^(zeta)|loaded -
E^(zeta)|unloaded`` is close to rank one, with the small eigenvalue pinned by
``-zeta b0`` and therefore *independent of the load*.  Module 1's enclosure then
contains ``0`` at almost every node, ``F_LB = 0``, and no nontrivial
certification is possible -- a geometric fact of the specimen, not a defect of
the solver (measured on all three regimes of
:mod:`benchmarks.fem_generator`).

A real tactile skin is not a bare shell.  It is a **composite**: a stiff,
non-stretchable backplate that carries the unknown isometric bend, plus a soft
elastomer layer that (i) spreads the contact pressure before it reaches the
plate and (ii) is itself the transducer -- its own in-plane Poisson expansion
is what the sensing elements read.  Both effects are modelled here, from
continuum mechanics, without reusing anything from ``gcglobal``:

* **load spreading** -- the normal traction ``p`` applied on the outer surface is
  transmitted to the plate as ``q = W p`` with ``W`` a symmetric doubly
  stochastic kernel of width ~ the layer thickness.  Doubly stochastic means
  ``sum(q) = sum(p)``: the layer redistributes, never creates, normal force.
* **Poisson expansion of the layer** -- a thin soft layer under a localised
  normal pressure is, in the patch core, close to a uniaxial *stress* state
  (``sigma_zz = -p``, lateral traction free within ~ one thickness of the patch
  edge), so its in-plane strain is the isotropic biaxial tension
  ``eps_xx = eps_yy = nu_eff p / E_eff``.  Two corrections are kept explicitly:

  - **anisotropy** -- a 5--10 % deviatoric part oriented along a fixed
    microstructure axis ``theta`` (a *fixed* axis, which is what a real
    transducer array has: the anisotropy comes from the material, not from the
    load),
  - **stress stiffening** -- the layer compliance is modulated by the local
    background curvature of the plate, ``m(x) = 1 - kappa_c (|b0(x)| / b_ref - 1)``:
    a film bonded to a curved substrate carries a membrane prestress that grows
    with the curvature, so it is *stiffer* -- smaller compliance -- where the
    plate bends more.  The sign matters: the modulation is a genuine *model
    error* for any kernel calibrated on the nominal geometry, and ``-kappa_c`` is
    the direction the physics requires (``+kappa_c`` would be stress
    *softening*, which is the opposite of what a prestretched film does).

* **backplate strain** -- the plate's own parallel-surface strain at
  ``zeta = +t/2`` (the interface the layer is bonded to), from
  :class:`benchmarks.shell_fem.ShellFEM`, weight ``w_plate``.

The observation is therefore

    Delta Y = w_plate * Delta Y_plate(q)  +  Delta Y_skin(p)
    Delta Y_skin = (iso + dev * cos 2theta) e_x e_x
                 + (dev * sin 2theta)      (e_x e_y + e_y e_x)
                 + (iso - dev * cos 2theta) e_y e_y
    iso = c_iso * m(x) (W p)_x ,   dev = c_dev (W2 p)_x  >= 0

with eigenvalues ``iso +- dev``.  Two consequences matter:

1. both eigenvalues are **positive** in the patch core, so the certified
   amplitude box has a strictly positive lower end -- which is what makes
   ``F_LB > 0`` attainable at all;
2. since ``iso`` and ``dev`` are *linear* in ``p`` and ``dev >= 0``, the
   scalarisation ``lam_max = iso + dev`` is linear too.  The only nonlinearity
   left is the backplate (weight ``w_plate``), which is why the model gap -- and
   with it ``delta`` -- collapses relative to the bare-shell case.

``c_iso`` is fixed at construction from a *design* ratio ``layer_gain``: the
soft layer's peak strain is ``layer_gain`` times the backplate's for the
reference press.  That is a property of the specimen (a soft layer is a more
compliant transducer than a stiff plate), not a parameter fitted to any method.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import numpy as np
import scipy.linalg as sla

from benchmarks.shell_fem import ShellFEM, ShellSolution, ShellSpec

__all__ = ["CompositeSpec", "CompositeSkin"]


@dataclass
class CompositeSpec:
    """Backplate + sensing layer of the composite specimen."""

    #: the backplate: same nonlinear shell solver, observed at ``zeta = +t/2``
    plate: ShellSpec = field(default_factory=lambda: ShellSpec(zeta=+2.0e-3))
    #: thickness of the soft layer, in the same nondimensional span units as the
    #: plate (0.06 on a unit patch = 0.6 mm on a 10 mm skin)
    h_layer: float = 0.06
    #: peak layer strain / peak plate strain for the reference press
    layer_gain: float = 3.0
    #: deviatoric amplitude as a fraction of the isotropic part (5--10 %)
    dev_frac: float = 0.07
    #: orientation of the microstructure anisotropy
    dev_deg: float = 30.0
    #: relative curvature modulation of the layer compliance (stress stiffening:
    #: more curvature -> membrane prestress -> *less* compliance)
    curv_coupling: float = 0.15
    #: weight of the backplate strain in the composite reading
    plate_weight: float = 0.35
    #: width of the load-spreading kernel, in grid steps
    spread_cells: float = 1.0
    #: width of the deviatoric kernel, in grid steps (microstructure scale)
    dev_cells: float = 1.8
    #: Layer compliance ``c_iso`` (pressure -> isotropic strain), the deviatoric
    #: compliance ``c_dev`` (pressure -> deviatoric strain) and the reference
    #: curvature scale ``b_ref``.  All three are *material/family constants*: they
    #: are derived once on the nominal geometry and then shared by every specimen.
    #: Deriving them per specimen would tie the layer stiffness to the plate
    #: stiffness of that specimen, which is physically wrong (a softer plate does
    #: not soften the elastomer) and was measured to inflate the reading by 2.4x
    #: on a ``mod = 0.62`` frame.  ``c_dev`` leaks the same disease through
    #: ``iso_ref``, which carries the specimen's own ``mod`` field.
    c_iso: Optional[float] = None
    c_dev: Optional[float] = None
    b_ref: Optional[float] = None


def _dist2(xy: Tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    X, Y = xy
    return (X[:, None] - X[None, :]) ** 2 + (Y[:, None] - Y[None, :]) ** 2


def _doubly_stochastic(K: np.ndarray, iters: int = 60) -> np.ndarray:
    """Sinkhorn scaling to row *and* column sums of one.

    Only a doubly stochastic ``W`` preserves the total normal force,
    ``sum(W p) = sum(p)``; a merely row-normalised kernel would silently create
    load near the boundary and the benchmark's ``F_true`` would stop being the
    force the plate actually feels.
    """
    W = np.array(K, dtype=float, copy=True)
    for _ in range(iters):
        W /= np.maximum(W.sum(axis=1, keepdims=True), 1e-300)
        W /= np.maximum(W.sum(axis=0, keepdims=True), 1e-300)
    return 0.5 * (W + W.T)


class CompositeSkin:
    """Backplate ``ShellFEM`` + soft elastomer layer, one observation map."""

    def __init__(self, spec: CompositeSpec, b0_11: np.ndarray, b0_12: np.ndarray,
                 b0_22: np.ndarray):
        self.spec = spec
        self.plate = ShellFEM(spec.plate, b0_11, b0_12, b0_22)
        self.M = self.plate.M
        self.M_obs = self.plate.M_obs
        self.n_obs = self.plate.n_obs
        self.ndof = self.plate.ndof
        self.free = self.plate.free
        self.p_index = self.plate.p_index
        self.xy = self.plate.obs_xy
        self.b0 = self.plate.b0
        self.h = self.plate.h

        h = self.h
        d2 = _dist2(self.xy)
        W = _doubly_stochastic(np.exp(-d2 / (2.0 * (spec.spread_cells * h) ** 2)))
        W2 = _doubly_stochastic(np.exp(-d2 / (2.0 * (spec.dev_cells * h) ** 2)))
        self.W = W
        self.W2 = W2

        # ---- curvature modulation (stress stiffening of the layer).
        # The layer lives on the *contact* grid, so the background curvature is
        # taken on the interior nodes (the plate's own observation window).  The
        # modulation is *relative to the family's nominal curvature scale*, so a
        # frame with ``mod = 1.4`` really is a stiffer film: stress stiffening is
        # proportional to the curvature magnitude, not to its standardized
        # pattern (which is identical for every ``mod``).  The sign is minus:
        # more curvature -> more membrane prestress -> smaller compliance.
        off, o = self.plate.obs_off, self.M_obs
        b0_obs = tuple(a[off:off + o, off:off + o] for a in self.b0)
        b_abs = np.sqrt(b0_obs[0] ** 2 + 2.0 * b0_obs[1] ** 2 + b0_obs[2] ** 2)
        self.b_abs = b_abs
        self.b_ref = float(np.mean(b_abs)) if spec.b_ref is None else float(spec.b_ref)
        self.mod_field = 1.0 - spec.curv_coupling * (b_abs / max(self.b_ref, 1e-300) - 1.0)
        self.mod_field = np.maximum(self.mod_field, 0.2)  # a film cannot go negative
        self.mod = self.mod_field.reshape(-1)

        # ---- layer compliance c_iso from the design ratio ``layer_gain``
        p_ref = np.exp(-((self.xy[0] - 0.5) ** 2 + (self.xy[1] - 0.5) ** 2) / (2 * 0.10**2))
        p_ref /= p_ref.max()
        plate_amp = float(np.max(self._plate_linear_read(p_ref)))
        layer_amp = float(np.max(self.mod * (W @ p_ref)))
        self.c_iso = (
            spec.layer_gain * plate_amp / max(layer_amp, 1e-300)
            if spec.c_iso is None else float(spec.c_iso)
        )

        # ---- deviatoric scale: 5--10 % of the isotropic part at the reference
        # press.  A family constant, like ``c_iso``: ``iso_ref`` must be taken on
        # the *nominal* modulation, otherwise the anisotropy fraction silently
        # changes from specimen to specimen (measured: c_dev 6.36e5 vs 6.59e5 on
        # two frames of the same family, i.e. the same material behaving as two).
        if spec.c_dev is None:
            dev_ref = float(np.max(W2 @ p_ref))
            iso_ref = float(np.max(self.mod * (W @ p_ref))) * self.c_iso
            self.c_dev = spec.dev_frac * iso_ref / max(dev_ref, 1e-300)
        else:
            self.c_dev = float(spec.c_dev)

        th = np.deg2rad(spec.dev_deg)
        self.cos2, self.sin2 = float(np.cos(2 * th)), float(np.sin(2 * th))

        # ---- assembled (n_obs, n_obs) operators: exactly linear in p
        self.T_iso = (self.c_iso * self.mod)[:, None] * W
        self.T_dev = self.c_dev * W2

    # ------------------------------------------------------------------ helpers
    def _plate_linear_read(self, p: np.ndarray, load_scale: float = 1.0) -> np.ndarray:
        """Plate peak strain predicted by the zero-load tangent (linearised)."""
        free = self.free
        Kff = self.plate.linear_stiffness()[np.ix_(free, free)]
        f = np.zeros(self.ndof)
        f[self.p_index] = np.asarray(p, dtype=float)
        q = np.zeros(self.ndof)
        q[free] = sla.solve(Kff, f[free], assume_a="pos")
        sol = ShellSolution(q=q, p=np.zeros(self.n_obs), iterations=0, residual=0.0,
                            converged=True)
        Y = self.plate.tensor_increment(sol, diffuse=True, linear=True)
        return self._peak(Y) / load_scale

    @staticmethod
    def _peak(Y: np.ndarray) -> np.ndarray:
        lam = np.linalg.eigvalsh(
            np.stack([np.stack([Y[..., 0], Y[..., 1]], axis=-1),
                      np.stack([Y[..., 1], Y[..., 2]], axis=-1)], axis=-2)
        )
        return lam[..., 1]

    # ------------------------------------------------------------------- solve
    def solve(self, p: np.ndarray) -> ShellSolution:
        """Solve the backplate for the *spread* load; the layer is parallel."""
        p = np.asarray(p, dtype=float)
        if p.shape != (self.n_obs,):
            raise ValueError(f"load must be ({self.n_obs},), i.e. on the observation grid")
        q = self.W @ p
        sol = self.plate.solve(q)
        # the plate sees the *spread* load; the layer sees the applied one, so
        # the solution carries both (``sol.p`` stays the plate load, which keeps
        # every ShellFEM invariant intact).
        sol.applied = p
        return sol

    # --------------------------------------------------------------- observation
    def skin_tensor(self, p: np.ndarray) -> np.ndarray:
        """Layer strain at the interface, ``(M_obs, M_obs, 3)``, exactly linear in p."""
        iso = self.T_iso @ p
        dev = self.T_dev @ p
        out = np.empty((self.n_obs, 3))
        out[:, 0] = iso + dev * self.cos2
        out[:, 1] = dev * self.sin2
        out[:, 2] = iso - dev * self.cos2
        return out.reshape(self.M_obs, self.M_obs, 3)

    def tensor_increment(self, sol: ShellSolution, p: Optional[np.ndarray] = None,
                         linear: bool = False) -> np.ndarray:
        """``Delta Y = w_plate * Delta Y_plate + Delta Y_skin`` on the contact grid."""
        if p is None:
            p = getattr(sol, "applied", None)
            if p is None:
                raise ValueError("pass p: the plate solution stores the *spread* load, "
                                 "not the applied contact load")
        Yp = self.plate.tensor_increment(sol, diffuse=True, linear=linear)
        return self.spec.plate_weight * Yp + self.skin_tensor(p)

    def observe(self, sol: ShellSolution, p: Optional[np.ndarray] = None,
                rectify: bool = True) -> np.ndarray:
        Y = self.tensor_increment(sol, p=p)
        peak = self._peak(Y)
        return np.clip(peak, 0.0, None) if rectify else peak

    def eigenvalues(self, sol: ShellSolution, p: Optional[np.ndarray] = None) -> np.ndarray:
        Y = self.tensor_increment(sol, p=p)
        lam = np.linalg.eigvalsh(
            np.stack([np.stack([Y[..., 0], Y[..., 1]], axis=-1),
                      np.stack([Y[..., 1], Y[..., 2]], axis=-1)], axis=-2)
        )
        return lam  # (..., 2), ascending

    # ------------------------------------------------------- linear calibration
    def compliance_kernel(self, load_scale: float = 1.0, rectify: bool = False) -> np.ndarray:
        """``dq/dp`` at zero load of the *composite*, ``(n_obs, n_obs)``.

        One shared factorisation of the plate tangent, one back-substitution per
        column, plus the analytic layer columns.  The column is the response to a
        unit load on contact node ``k``: the plate sees ``W[:, k]`` and the layer
        sees ``e_k``.
        """
        free = self.free
        Kff = self.plate.linear_stiffness()[np.ix_(free, free)]
        inv = sla.solve(Kff, np.eye(len(free)), assume_a="pos")

        n, s = self.n_obs, float(load_scale)
        G = np.zeros((n, n))
        for k in range(n):
            f = np.zeros(self.ndof)
            f[self.p_index] = s * self.W[:, k]
            q = np.zeros(self.ndof)
            q[free] = inv @ f[free]
            sol = ShellSolution(q=q, p=s * self.W[:, k], iterations=0, residual=0.0,
                               converged=True)
            Yp = self.plate.tensor_increment(sol, diffuse=True, linear=True)
            e = np.zeros(n)
            e[k] = s  # same load magnitude as the plate column, so the division by
            #           ``s`` below is a genuine per-unit-load derivative for both
            Y = self.spec.plate_weight * Yp + self.skin_tensor(e)
            peak = self._peak(Y).reshape(-1)
            G[:, k] = (np.clip(peak, 0.0, None) if rectify else peak) / s
        return G

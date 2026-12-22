"""``GC-Global`` -- global certification solver for non-diagonal 2x2 tensor fields.

Public API
----------
``TensorField``            module 1: observations, ``eigvalsh`` front end, exact Q_tot
``build_edge_graph``       component-level Codazzi difference-constraint graph
``calibrate``              data-driven ``(c2, c3)`` moduli for the truncation budget
``GCSolver`` / ``solve``   the four-module pipeline
``certify``                module 4 in isolation (force + centroid LPs, exact dual certs)
``certify_safety_threshold`` three-valued physical safety decision vs a load limit
``solve_joint_force``      module 4 variant keeping the graph and the kernel on one q
``make_scenario``          synthetic oblique-field generator with known truth
``make_cylinder``          constant-curvature generator -> ``AMBIGUOUS_BRANCHES``
``add_codazzi_null``       Codazzi-null perturbation -> ``INFEASIBLE``
``verify``                 independent rational audit of a result
"""

from .codazzi import EdgeGraph, build_edge_graph, calibrate, truncation_gap
from .dcs import NegativeCycle, envelopes, spfa
from .downstream import (
    DownstreamResult,
    DualCertificate,
    certify,
    certify_centroid_envelope,
    certify_envelope,
    certify_force_envelope,
    certify_safety_threshold,
    kernel_envelope,
    rational_dual_bound,
    validate_envelope,
)
from .exact import (
    brackets_overlap,
    characteristic_poly,
    eigen_bounds,
    has_eigenvalue_in_interval,
    merged_branch_gate,
    rat_down,
    rat_up,
    sqrt_bounds,
)
from .globalc import GlobalConstant, back_substitute, project_to_constant
from .jointlp import JointLPResult, joint_force_lp, solve_joint_force
from .intervals import IntervalSet, intersect_families
from .solver import GCSolver, NegativeCycleError, NodeCert, SolveOptions, SolveResult
from .synthetic import (
    Scenario,
    add_codazzi_null,
    inject_defect,
    make_cylinder,
    make_scenario,
)
from .tensors import TensorField
from .verify import summarize, verify

__all__ = [
    "TensorField",
    "EdgeGraph",
    "build_edge_graph",
    "calibrate",
    "truncation_gap",
    "GCSolver",
    "SolveOptions",
    "SolveResult",
    "NodeCert",
    "NegativeCycleError",
    "NegativeCycle",
    "spfa",
    "envelopes",
    "certify",
    "DownstreamResult",
    "kernel_envelope",
    "validate_envelope",
    "certify_force_envelope",
    "certify_centroid_envelope",
    "certify_envelope",
    "DualCertificate",
    "rational_dual_bound",
    "certify_safety_threshold",
    "JointLPResult",
    "joint_force_lp",
    "solve_joint_force",
    "GlobalConstant",
    "project_to_constant",
    "back_substitute",
    "intersect_families",
    "IntervalSet",
    "eigen_bounds",
    "has_eigenvalue_in_interval",
    "characteristic_poly",
    "merged_branch_gate",
    "brackets_overlap",
    "rat_down",
    "rat_up",
    "sqrt_bounds",
    "make_scenario",
    "make_cylinder",
    "inject_defect",
    "add_codazzi_null",
    "Scenario",
    "verify",
    "summarize",
]

__version__ = "1.2.0"

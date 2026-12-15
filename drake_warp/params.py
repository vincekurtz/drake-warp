import math
from ctypes import c_float
from dataclasses import dataclass
from numbers import Integral, Real

import warp as wp

PHYSICAL_PARAMETERS = (
    "contact_stiffness",
    "contact_dissipation",
    "contact_stiction_tolerance",
    "contact_mu_dynamic_ratio",
    "contact_friction_fallback",
    "beta",
    "contact_sigma",
    "joint_friction_sigma",
)


def require_finite_float32(value: Real, name: str) -> None:
    """Reject a scalar that becomes nonfinite or zero in float32.

    Ordinary float32 rounding is allowed. Zero itself is allowed; callers that
    need a positive value check that separately.

    Args:
        value: The host scalar to check.
        name: The parameter name used in the error message.

    Raises:
        ValueError: `value` is a bool or not real, overflows float32, or is
            nonzero but rounds to zero in float32.
    """
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")
    try:
        value32 = c_float(float(value)).value
    except OverflowError:
        value32 = math.inf
    if not math.isfinite(value32) or (value != 0 and value32 == 0):
        raise ValueError(
            f"{name} must be finite and preserve nonzero values when "
            f"converted to float32, got {value!r}."
        )


@dataclass(frozen=True, kw_only=True)
class DrakeParams:
    """Solver parameters for the :class:`SolverDrake` physics engine.

    Real-valued settings must be finite in float32 and must not round from a
    nonzero value to zero. Contact-law and constraint regularization fields
    also accept a float32 Warp array of shape (1,) on the model device.
    The solver reads its live value. In-place edits must preserve the field's
    documented range.
    """

    # ---- Contact law ---------------------------------------------------

    use_shape_materials: bool = False
    """Use per-shape stiffness, dissipation and friction overrides.

    Stiffness comes from Newton's `shape_material_ke` [N/m] and dissipation from
    the registered `drake:contact_dissipation` attribute [s/m]. The optional
    `drake:friction_dynamic` attribute overrides `contact_mu_dynamic_ratio` per
    shape. Newton's `shape_material_kd` [N·s/m] is not Hunt-Crossley dissipation
    and is never read.
    """

    contact_stiffness: float | wp.array = 1.0e5
    """Default point-contact stiffness k_s [N/m].

    Higher values reduce penetration but make the problem stiffer and
    potentially harder to solve.
    """

    contact_dissipation: float | wp.array = 10.0
    """Default Hunt-Crossley dissipation d [s/m].

    Increasing dissipation reduces rebound.
    """

    contact_stiction_tolerance: float | wp.array = 1.0e-4
    """Stiction velocity v_s [m/s] of regularized friction.

    Tangential slip below about v_s is treated as stiction, so bodies in
    stiction creep relative to each other at up to about v_s.
    """

    contact_mu_dynamic_ratio: float | wp.array = 1.0
    """Default ratio μ_d / μ_s [-] of dynamic to static friction, in (0, 1].

    The static coefficient μ_s is the model's `shape_material_mu`. The
    dynamic coefficient defaults to this ratio times μ_s; opt-in per-shape
    attributes may override it.
    """

    contact_friction_fallback: float | wp.array = 0.1
    """Friction coefficient μ [-] for a contact without a material."""

    # ---- Constraint regularization -------------------------------------

    beta: float | wp.array = 0.1
    """Near-rigid stabilization β [-]; must be positive.

    Limits, mimic couplers and loop closures use the relaxation time
    τ_d = β·max(h, 1e-4 s)/π. Smaller β increases stiffness and can
    worsen the conditioning of the Hessian.
    """

    contact_sigma: float | wp.array = 1.0e-3
    """Contact friction regularization σ [-]; must be positive.

    Friction is regularized by R_t = σ·w, where w approximates the contact's
    inverse inertia. Higher values make the problem easier to solve, at the cost
    of more sliding during heavy impacts.
    """

    joint_friction_sigma: float | wp.array = 1.0e-3
    """Joint friction regularization σ [-]; must be positive.

    The regularization is R = σ/A_ii. Larger values increase creep in stiction.
    """

    hessian_jacobi_shift: float = 1.0e-6
    """Constant added to the Jacobi-scaled Hessian diagonal [-].

    Larger values avoid failed factorizations on stiff problems but bias the
    direction toward steepest descent, which slows convergence.
    """

    # ---- Newton convergence ---------------------------------------------

    newton_max_iterations: int = 100
    """Maximum Newton iterations per step [-]."""

    newton_tolerance: float = 1e-5
    """Relative Newton convergence tolerance ε [-]."""

    require_stationarity: bool = False
    """Converge only on the scaled gradient criterion ‖D ∇ℓ‖ ≤ θ.

    Without it, a small Newton decrement or step can also end the solve.
    Backward then differentiates the accepted velocity as if it were
    stationary. A recorded step factors S H S + ε_H I at the accepted
    velocity after its Newton loop, and backward solves once with that
    factor, with no residual check, refinement, or refactoring.

    With it, backward also checks ‖D ∇ℓ‖ ≤ θ, reporting
    `GradientStatus.EXCESSIVE_RESIDUAL` where it fails, and solves with the
    exact Hessian at the accepted velocity, refining or refactoring as
    needed. A step that reaches the float32 floor after a passing Newton
    decrement still converges, as `SolveStatus.CONVERGED_TO_PRECISION`, and
    is differentiated.
    """

    # ---- Exact line search ------------------------------------------------

    line_search_max_iterations: int = 100
    """Maximum line-search iterations per Newton step [-]."""

    line_search_alpha_max: float = 1.0
    """Largest step length α the line search may return [-]."""

    line_search_tolerance: float = 1.0e-5
    """Convergence tolerance for exact line-search [-]."""

    # ---- Newton-direction linear solve ------------------------------------

    cholesky_block_size: int | None = None
    """Tile width of the blocked dense Cholesky [-], in [1, 64].

    `None` chooses it from the per-world DOF count. Widths need not be
    powers of two.
    """

    # ---- Capacity ----------------------------------------------------------

    max_rigid_contacts: int | None = None
    """Per-world rigid-contact budget [-]; `None` sizes it from the model."""

    def __post_init__(self) -> None:
        if not isinstance(self.require_stationarity, bool):
            raise ValueError("require_stationarity must be a bool.")
        if not isinstance(self.use_shape_materials, bool):
            raise ValueError("use_shape_materials must be a bool.")
        positive_fields = (
            "contact_stiffness",
            "contact_stiction_tolerance",
            "contact_sigma",
            "newton_tolerance",
            "line_search_tolerance",
            "line_search_alpha_max",
            "beta",
            "joint_friction_sigma",
        )
        nonnegative_fields = (
            "contact_dissipation",
            "contact_friction_fallback",
            "hessian_jacobi_shift",
        )
        for name in (
            *positive_fields,
            *nonnegative_fields,
            "contact_mu_dynamic_ratio",
        ):
            value = getattr(self, name)
            if name in PHYSICAL_PARAMETERS and isinstance(value, wp.array):
                if value.shape != (1,) or value.dtype != wp.float32:
                    raise ValueError(
                        f"{name} requires a float32 array of shape (1,)."
                    )
                value = float(value.numpy()[0])
            require_finite_float32(value, name)
            if name in positive_fields and value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value!r}.")
            if name in nonnegative_fields and value < 0.0:
                raise ValueError(f"{name} must be non-negative, got {value!r}.")
            if name == "contact_mu_dynamic_ratio" and not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1], got {value!r}.")

        for name in (
            "newton_max_iterations",
            "line_search_max_iterations",
            "max_rigid_contacts",
            "cholesky_block_size",
        ):
            value = getattr(self, name)
            if value is None and name in (
                "max_rigid_contacts",
                "cholesky_block_size",
            ):
                continue
            if (
                isinstance(value, bool)
                or not isinstance(value, Integral)
                or value <= 0
            ):
                raise ValueError(
                    f"{name} must be a positive integer, got {value!r}."
                )
        if (
            self.cholesky_block_size is not None
            and self.cholesky_block_size > 64
        ):
            raise ValueError(
                "cholesky_block_size must be in [1, 64], got "
                f"{self.cholesky_block_size!r}."
            )


__all__ = ["DrakeParams"]

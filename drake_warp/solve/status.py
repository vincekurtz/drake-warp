"""Per-environment outcome codes of the Newton solve."""

from enum import IntEnum


class SolveStatus(IntEnum):
    """Final outcome of one environment's solve, stored in `ls_status`.

    `DrakeSolveResult.ls_status` holds one code per environment. CONVERGED
    and CONVERGED_TO_PRECISION always accompany `converged_env == 1`, and
    convergence overrides any earlier line-search error. Other outcomes return
    the last accepted iterate, or the initial velocity if the solver
    accepted no step.
    """

    CONVERGED = 0
    """The gradient, Newton-decrement, or step-size criterion passed."""
    CONVERGED_TO_PRECISION = 1
    """The gradient criterion was required but float32 could not meet it.

    Only with `require_stationarity=True`. The last step fell to the
    float32 floor, where rounding can keep the gradient criterion out of
    reach. It followed a Newton direction whose decrement was within
    tolerance, and the exact line search lowered ℓ along it, so the
    decrement bounds the accepted iterate's error. Backward treats it as
    stationary.
    """
    REJECTED_DIRECTION = -2
    """The direction was not descending, or no step α > 0 was found."""
    STAGNATION = -3
    """The step fell to float32 resolution before any criterion passed.

    With `require_stationarity=True`, this excludes the steps that end as
    CONVERGED_TO_PRECISION.
    """
    NEWTON_ITERATION_LIMIT = -4
    """`newton_max_iterations` was reached without convergence."""
    LINE_SEARCH_ITERATION_LIMIT = -5
    """The last line search hit its iteration limit.

    A positive step that lowered ℓ is still committed.
    """


class GradientStatus(IntEnum):
    """Per-world result of the most recent backward seed on a recorded step.

    Non-negative codes mark a valid gradient and name the stage of the
    adjoint solve H λ = ∂L/∂v that met its tolerance. Negative codes mark an
    invalid gradient; a seeded world's pullback is then NaN.
    """

    REUSED = 0
    """One solve with the forward Cholesky factor.

    With `require_stationarity=True`, it met the residual tolerance against
    the exact H without correction. Without it, the forward step factored
    S H S + ε_H I at the accepted velocity for this solve, which is accepted
    without a residual check. A later backward pass through a step that was
    REFACTORED reuses that fresh, unshifted factor and also reports REUSED.
    """
    REFINED_ONCE = 1
    """The forward factor needed one correction against the exact H.

    Only with `require_stationarity=True`.
    """
    REFINED_TWICE = 2
    """The forward factor needed two corrections against the exact H.

    Only with `require_stationarity=True`.
    """
    REFACTORED = 3
    """H was assembled at the accepted velocity and factored afresh.

    With `require_stationarity=True`, after the forward factor missed the
    tolerance or was unusable. Without it, only where the forward solve at
    the accepted velocity was unusable, which includes a world with
    ∇ℓ(v) = 0 exactly, such as one at rest without forces.
    """
    ZERO_RHS = 4
    """No dynamic DOF received a seed; the pullback is zero."""
    EXCESSIVE_RESIDUAL = -1
    """‖D ∇ℓ(v)‖ > θ at the accepted velocity.

    Only with `require_stationarity=True`, and never for a solve that
    converged to float32 precision (`SolveStatus.CONVERGED_TO_PRECISION`).
    """
    ADJOINT_SOLVE_FAILED = -2
    """The adjoint solve failed.

    With `require_stationarity=True`, H λ = ∂L/∂v missed its tolerance even
    with a fresh factor. Without it, the single solve was not finite.
    """
    UNSUPPORTED_REACTION = -3
    """A reaction observable was seeded where it is not supported."""
    FORWARD_SOLVE_FAILED = -4
    """The forward solve did not converge."""
    PENDING = -5
    """Backward has not reached this step since it was recorded."""
    NONFINITE_SEED = -6
    """The incoming seed ∂L/∂v is not finite.

    Usually passed down from a later recorded step whose gradient is
    invalid. That step reports the cause with another negative code.
    """

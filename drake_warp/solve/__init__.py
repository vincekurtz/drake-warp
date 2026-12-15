"""Minimize ℓ(v) = ½ vᵀA v - rᵀv + Σ_c ℓ_c(v_c) with damped Newton steps.

This package assembles the objective, computes the search direction, runs
the line search, and tests convergence, independently for each environment.

Gradient and Hessian. With j = Σ_c J_cᵀ γ_c the generalized constraint
impulse [N·s or N·m·s],

    ∇ℓ(v) = A v - r - j,       H = A + Σ_c J_cᵀ G_c J_c.

Body-pair rows contribute J_cᵀ G_c J_c through each slot's 6x6 G_c, stored
as 3x3 blocks in [linear; angular] order:

    G_c = [[G_vv, G_wvᵀ], [G_wv, G_ww]].

DOF rows contribute a diagonal (`dof_hdiag`) plus, for clique rows, the
off-diagonal entries of J_cᵀ G_c J_c.

Search direction. With S = diag(H)^(-1/2) and diagonal shift
ε_H = `hessian_jacobi_shift`,

    (S H S + ε_H I) y = -S ∇ℓ,    Δv = S y.

If y is not finite or Δv is not a descent direction (∇ℓᵀΔv ≥ 0), the
diagonal fallback Δv = -S² ∇ℓ is used instead.

Line search. Along φ(α) = ℓ(v + α Δv), the momentum part is quadratic,

    φ_A'(α) = (A v - r)ᵀΔv + α ΔvᵀA Δv,

and the constraint part is re-evaluated at each trial α. The search finds
the root of φ'(α) / (-φ'(0)) on [0, α_max], where φ'(0) = ∇ℓᵀΔv < 0.

Convergence. ε = `newton_tolerance` is scaled by the momentum magnitudes of
the current iterate, all weighted by D = diag(A)^(-1/2) [sqrt(J)]:

    m = max(‖D r‖, ‖D A v‖),         s = max(m, ‖D j‖),
    θ = ε (‖D⁻¹ 𝟙‖ + s),             θ_Δ = ε m.

A world converges when ‖D ∇ℓ‖ ≤ θ. After an accepted step it also tests
the Newton decrement sqrt(-∇ℓᵀΔv) ≤ θ for a Newton direction, and the
step-size bound max(1, α) ‖D⁻¹ Δv‖ ≤ θ_Δ for any descent direction.
Here 𝟙 is a velocity of 1 m/s or 1 rad/s on each DOF, giving
‖D⁻¹ 𝟙‖ = sqrt(Σᵢ A_ii). This term sets an absolute velocity scale near
rest. The step-size bound uses only the relative momentum scale m.
With `require_stationarity=True`,
only the scaled gradient criterion declares convergence, except at the
float32 floor. A step ‖D⁻¹ α Δv‖ ≤ 8·eps32·m has reached float32 resolution,
where rounding can keep the gradient criterion out of reach. If it followed
a Newton direction whose decrement passed, the line search lowered ℓ from an
iterate within θ of the minimizer in the H norm, so the solve converges to
precision (`SolveStatus.CONVERGED_TO_PRECISION`).
"""

from drake_warp.solve.loop import DrakeConvexSolve, DrakeSolveResult
from drake_warp.solve.status import SolveStatus

__all__ = ["DrakeConvexSolve", "DrakeSolveResult", "SolveStatus"]

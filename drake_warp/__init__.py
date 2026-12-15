"""Rigid-body simulation with ICF contact, using Newton models.

`SolverDrake` reads an input Newton `State` and writes an output `State`.
`DrakeParams` configures its contact model and numerical solve.

Notation
--------
Docstrings use the notation of README.md ("Solver Details"): step n, time
step h, generalized positions q and velocities v, objective ℓ(v), momentum
operator A, momentum input r, bias k, constraint velocity v_c = J_c v + b_c,
impulse γ_c, curvature G_c, Hessian H, Jacobi scaling S, momentum weight D,
search direction Δv and step length α. Code spells Greek symbols in ASCII
(`gamma`, `Gamma`, `alpha`, `dt` for h).

Subscripts and indices:

    q_n, v_n     input-state values at step n.
    v_k          the k-th Newton iterate.
    i, j         generalized DOF indices; A_ii is a diagonal entry of A.

For dynamic tree DOFs with implicit joint damping,

    A = M + diag(armature) + h·diag(damping)       [kg, kg·m², kg·m]
    r = A v_n - h k,   k = diag(damping) v_n - τ    [N·s, N·m·s]

M(q) is the physical generalized mass matrix and τ(q_n, v_n) the generalized
force from gravity, applied joint forces and body wrenches, minus Coriolis
and centrifugal terms. Loop-closure dummy DOFs get A_ii = 1 + armature,
r_i = 0, and no force or damping, so they stay at zero velocity.

Frames and spatial vectors use Drake monogram notation:

    W            the world frame.
    A, B         two bodies (A is the world when a pair is anchored).
    Bo, Bcm      the origin and center of mass of body B.
    p_PQ_E       position from point P to point Q, expressed in frame E [m].
    R_AB, X_AB   rotation and rigid transform of frame B in frame A.
    V_AB_E       spatial velocity of frame B measured in A, expressed in E.
                 V_WBcm_W is B's velocity at its COM. Newton's `body_qd`.
    Γ_Bp_E       spatial impulse on body B applied at point p, in E.

Spatial vectors are ordered [linear; angular] (Newton's convention; Drake
uses [angular; linear]). Velocities are [m/s; rad/s], impulses
[N·s; N·m·s]. Moving the reference point from P to Q by r = p_PQ uses

    Φ(r) = [[I, -[r]×], [0, I]],   V_Q = Φ(r) V_P,   Γ_P = Φ(r)ᵀ Γ_Q,

and a 6x6 Hessian shifts as Φᵀ G Φ. [r]× is the cross-product matrix of r.

Newton fields keep their names: `body_q` is X_WB, `body_com` is p_BoBcm_B,
`body_qd` is V_WBcm_W and `body_inertia` is B's rotational inertia about
Bcm, expressed in B.

Batching. Newton replicates one model over E equal "worlds", called
environments (envs) here. Array shapes are written [E, ...] for
per-environment data; a flat index over all environments is env·N + i
for N items per environment. Physical state arrays are float32.
"""

from drake_warp.hydroelastic import HydroelasticConfig, HydroelasticPipeline
from drake_warp.params import DrakeParams
from drake_warp.solve.status import GradientStatus, SolveStatus
from drake_warp.solver import SolverDrake

__all__ = [
    "DrakeParams",
    "GradientStatus",
    "HydroelasticConfig",
    "HydroelasticPipeline",
    "SolveStatus",
    "SolverDrake",
]

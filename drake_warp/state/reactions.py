"""Body accelerations (`body_qdd`) and joint reactions (`body_parent_f`).

Both are optional Newton observables, computed after the solve by one
Newton-Euler pass. Spatial vectors are [linear; angular], at each body's
COM, expressed in W. For each body B,

    v̇ = (v_{n+1} - v_n) / h
    a_B = a_bias,B + J_B v̇                               [m/s²; rad/s²]
    F_own,B = I_B a_B + [0; ω × I_BBcm_W ω] - m_B g_B
              - F_ext,B - Σ_s Γ_B,s / h                    [N; N·m]
    F_parent,B = Σ_{b ∈ subtree(B)} Φ(p_BcmXcm_W)ᵀ F_own,b

where X is body b. a_bias,B is the velocity-product acceleration from free
motion; I_B is B's 6x6 spatial inertia about Bcm in W, with rotational
block I_BBcm_W; ω is B's angular velocity; g_B = g (1 - gravcomp) is the
compensated gravity; F_ext,B is the applied body wrench (`body_f`); and
Γ_B,s is the impulse body-pair slot s applies to B at Bcm (contact and loop
closures). Φᵀ moves each subtree wrench from its COM to Bcm.

`body_qdd` = a_B is the classical COM acceleration, so a body in free fall
reports +g. `body_parent_f` = F_parent,B is the wrench B's inbound joint
transmits from its parent, so a body resting on a fixed support reports
-m_B g. Joint actuation and armature do not appear in F_own: actuation is
internal to the joint and acts through v̇.

Unsupported bodies report NaN and a false `SolverDrake.body_reaction_supported`
entry: kinematic bodies, and every body under a root whose `joint_X_p` has
been animated since the last reset, because the prescribed-root
acceleration is not modeled.

This stage must run before `FreeMotion.forward_kinematics(state_out)`,
which overwrites `joint_S_s` and `body_a_s`.
"""

from __future__ import annotations

import warp as wp
from newton import BodyFlags

from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.dynamics.free_motion import FreeMotion
from drake_warp.dynamics.prescribed import PrescribedRootMotion
from drake_warp.math.arrays import zero_many
from drake_warp.math.scalar import ScalarInput, scalar_input, scalar_value
from drake_warp.math.spatial import (
    dynamic_bias_force_com_world,
    gravity_force_com_world,
    shift_force,
    shift_velocity,
)
from drake_warp.solve import DrakeSolveResult

wp.set_module_options({"enable_backward": False})


# The ancestor walk is a function so that Warp's adjoint replays it as a
# unit. Inlined in the kernel, its derivatives are lost (see
# `test_force_observations`).
@wp.func
def _acceleration(
    joint: int,
    X_WB: wp.transform,
    body: int,
    joint_child: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_a_bias_s: wp.array[wp.spatial_vector],
    v0: wp.array[wp.float32],
    v1: wp.array[wp.float32],
    inv_dt: wp.float32,
) -> wp.spatial_vector:
    p_body = wp.transform_point(X_WB, body_com[body])

    a = body_a_bias_s[body]
    walk = joint
    while walk != -1:
        col_body = joint_child[walk]
        p_col_body = p_body - wp.transform_point(
            body_q[col_body], body_com[col_body]
        )
        dof_start = joint_qd_start[walk]
        dof_end = joint_qd_start[walk + 1]
        for dof in range(dof_start, dof_end):
            qdd = (v1[dof] - v0[dof]) * inv_dt
            a = a + shift_velocity(joint_S_s[dof], p_col_body) * qdd
        walk = joint_ancestor[walk]

    return a


@wp.kernel(enable_backward=True)
def _drake_body_accel_and_wrench(
    step_size: ScalarInput,
    joint_is_tree: wp.array[wp.int32],
    joint_child: wp.array[int],
    joint_ancestor: wp.array[int],
    joint_qd_start: wp.array[int],
    joint_S_s: wp.array[wp.spatial_vector],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_inertia: wp.array[wp.mat33],
    body_mass: wp.array[wp.float32],
    body_world: wp.array[wp.int32],
    gravity: wp.array[wp.vec3],
    body_gravcomp: wp.array[wp.float32],
    body_I_s: wp.array[wp.spatial_matrix],
    body_v_s: wp.array[wp.spatial_vector],
    body_a_bias_s: wp.array[wp.spatial_vector],
    body_f_ext_s: wp.array[wp.spatial_vector],
    v0: wp.array[wp.float32],
    v1: wp.array[wp.float32],
    body_qdd: wp.array[wp.spatial_vector],
    body_f_own: wp.array[wp.spatial_vector],
):
    """One thread per tree joint: a_B and F_own,B for its child body B.

    Computes a_B = a_bias,B + J_B v̇ with v̇ = (`v1` - `v0`) · `inv_dt` and
    F_own,B before body-pair impulses (see the module docstring). Column d of
    J_B is the motion subspace `joint_S_s[d]` shifted from its joint's child
    COM to Bcm, summed over the ancestor joints, so J_B is never formed. The
    solver's packed J is not used because it is only assembled for bodies in
    active body-pair slots.

    `body_qdd` and `body_f_own` may be None to skip either output.
    """
    inv_dt = 1.0 / scalar_value(step_size)
    joint = wp.tid()
    # A loop-closing joint is not a tree edge; its child's tree joint writes
    # this entry.
    if joint_is_tree[joint] == 0:
        return
    body = joint_child[joint]
    if body < 0:
        return

    X_WB = body_q[body]
    a = _acceleration(
        joint,
        X_WB,
        body,
        joint_child,
        joint_ancestor,
        joint_qd_start,
        joint_S_s,
        body_q,
        body_com,
        body_a_bias_s,
        v0,
        v1,
        inv_dt,
    )

    if body_qdd:
        body_qdd[body] = a

    if body_f_own:
        inertia = body_inertia[body]
        # Same effective gravity as free motion; the array's final entry is the
        # global world -1, reached by negative indexing.
        world_g = gravity[body_world[body]]
        if body_gravcomp:
            world_g = world_g * (1.0 - body_gravcomp[body])
        f = body_I_s[body] * a + dynamic_bias_force_com_world(
            X_WB, inertia, body_v_s[body]
        )
        f = f - gravity_force_com_world(body_mass[body], world_g)
        body_f_own[body] = f - body_f_ext_s[body]


@wp.kernel(enable_backward=True)
def _drake_subtract_body_pair_wrench(
    step_size: ScalarInput,
    pairs: BodyPairSlots,
    slot_Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    body_f_own: wp.array[wp.spatial_vector],
):
    """One thread per (env, slot): subtract body-pair wrenches from F_own.

    For an active slot with F = Γ_BBcm_W / h [N; N·m] on B, subtracts F from
    B's F_own. A receives -Φ(p_AcmBcm_W)ᵀ F at Acm, so Φ(p_AcmBcm_W)ᵀ F is
    added to A's F_own. An anchored A (index -1) is skipped. Atomic, since a
    body may belong to several slots.
    """
    inv_dt = 1.0 / scalar_value(step_size)
    env, slot = wp.tid()
    if slot >= pairs.num_slots:
        return
    if pairs.active[env, slot] == 0:
        return

    bodies_per_env = pairs.bodies_per_env
    f_B = slot_Gamma_BBcm_W[env, slot] * inv_dt
    bB = env * bodies_per_env + pairs.body_b_local[env, slot]
    wp.atomic_sub(body_f_own, bB, f_B)

    lbA = pairs.body_a_local[env, slot]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        # A's wrench is -f_B about A's COM; subtracting it from f_own is an add
        # of the shifted wrench.
        wp.atomic_add(
            body_f_own, bA, shift_force(f_B, -pairs.p_AcmBcm_W[env, slot])
        )


@wp.kernel(enable_backward=True)
def _drake_body_parent_f(
    joint_is_tree: wp.array[wp.int32],
    joint_child: wp.array[int],
    subtree_start: wp.array[int],
    subtree_joint: wp.array[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_f_own: wp.array[wp.spatial_vector],
    body_parent_f: wp.array[wp.spatial_vector],
):
    """One thread per tree joint: F_parent,B for its child body B.

    Sums F_own over B's subtree, each shifted to Bcm. This equals the
    backward recursion F_parent,B = F_own,B + Σ_children F_parent,child,
    but uses the free-motion subtree lists, so it needs no atomics and has
    a fixed summation order.
    """
    joint = wp.tid()
    # A loop closure transmits its wrench through its holonomic constraint;
    # its child's tree joint writes this entry.
    if joint_is_tree[joint] == 0:
        return
    body = joint_child[joint]
    if body < 0:
        return

    p_body = wp.transform_point(body_q[body], body_com[body])
    total = wp.spatial_vector(wp.vec3(), wp.vec3())
    for entry in range(subtree_start[joint], subtree_start[joint + 1]):
        member_body = joint_child[subtree_joint[entry]]
        if member_body >= 0:
            p_member = wp.transform_point(
                body_q[member_body], body_com[member_body]
            )
            total = total + shift_force(
                body_f_own[member_body], p_body - p_member
            )

    body_parent_f[body] = total


@wp.kernel
def _apply_reaction_support(
    body_flags: wp.array[int],
    body_root_joint: wp.array[int],
    root_motion_seen: wp.array[int],
    supported: wp.array[bool],
    body_qdd: wp.array[wp.spatial_vector],
    body_parent_f: wp.array[wp.spatial_vector],
):
    """One thread per body: set `supported` and NaN the outputs if not.

    A body is unsupported if it is kinematic or its root joint's `joint_X_p`
    has been animated since the last reset.
    """
    body = wp.tid()
    valid = (body_flags[body] & int(BodyFlags.KINEMATIC)) == 0
    root = body_root_joint[body]
    if root >= 0 and root_motion_seen[root] != 0:
        valid = False
    supported[body] = valid
    if not valid:
        invalid = wp.vec3(wp.nan, wp.nan, wp.nan)
        if body_qdd:
            body_qdd[body] = wp.spatial_vector(invalid, invalid)
        if body_parent_f:
            body_parent_f[body] = wp.spatial_vector(invalid, invalid)


class BodyReactions:
    """Computes the optional `body_qdd` and `body_parent_f` observables.

    Buffers are allocated at construction so that a first request inside a
    graph capture does not allocate.

    Args:
        free_motion: Source of kinematics, inertias, and bias terms.
        prescribed: Prescribed-root motion tracker, for support flags.
    """

    def __init__(
        self, free_motion: FreeMotion, prescribed: PrescribedRootMotion
    ):
        self.free_motion = free_motion
        self.model = free_motion.model
        self.prescribed = prescribed
        self.supported = wp.zeros(
            self.model.body_count, dtype=bool, device=self.model.device
        )
        # Each body's own Newton-Euler term before descendants are added.
        # `_drake_body_accel_and_wrench` assigns every entry that is read, so it
        # needs no clearing.
        self.body_f_own = wp.zeros(
            (int(self.model.body_count),),
            dtype=wp.spatial_vector,
            device=self.model.device,
        )

    def compute(
        self,
        body_qdd: wp.array | None,
        body_parent_f: wp.array | None,
        pairs: BodyPairSlots,
        solve_result: DrakeSolveResult,
        dt: float,
    ) -> None:
        """Write `body_qdd` and `body_parent_f`.

        Must run after `DrakeConvexSolve.solve()` and before
        `FreeMotion.forward_kinematics(state_out)`, which overwrites
        `joint_S_s` and `body_a_s`. Does nothing if both outputs are None or
        `dt` ≤ 0.

        Args:
            body_qdd: Per-body a_B [m/s²; rad/s²], or None to skip.
            body_parent_f: Per-body F_parent,B [N; N·m], or None to skip.
            pairs: Body-pair slot topology.
            solve_result: The solve's result, for v_{n+1} and Γ_BBcm_W.
            dt: Time step h [s].
        """
        if body_qdd is None and body_parent_f is None:
            return
        step_size = scalar_input(dt)

        model = self.model
        fm = self.free_motion

        # A body that is no joint's child is never written below, so the outputs
        # are cleared first. `zero_many` fuses the two clears into one launch.
        if body_qdd is not None and body_parent_f is not None:
            zero_many(body_qdd, body_parent_f)
        elif body_qdd is not None:
            body_qdd.zero_()
        else:
            body_parent_f.zero_()

        wp.launch(
            _drake_body_accel_and_wrench,
            dim=model.joint_count,
            inputs=[
                step_size,
                fm.joint_is_tree,
                model.joint_child,
                # Tree ancestors, not `model.joint_ancestor`: a loop closure
                # claims its child body, so Newton's array names the closure
                # as the parent of every tree joint below that body. See
                # `intake/tree.py::tree_joint_ancestor`.
                fm.joint_ancestor,
                model.joint_qd_start,
                fm.joint_S_s,
                fm.body_q,
                model.body_com,
                model.body_inertia,
                model.body_mass,
                model.body_world,
                model.gravity,
                fm.model_body_gravcomp,
                fm.body_I_s,
                fm.body_v_s,
                fm.body_a_s,
                fm.body_f_ext_s,
                fm.joint_qd_input,
                solve_result.v_flat,
                body_qdd,
                self.body_f_own if body_parent_f is not None else None,
            ],
            device=model.device,
        )

        if body_parent_f is not None:
            num_slots = int(pairs.num_slots)
            if num_slots > 0:
                wp.launch(
                    _drake_subtract_body_pair_wrench,
                    dim=(int(pairs.active.shape[0]), num_slots),
                    inputs=[
                        step_size,
                        pairs,
                        solve_result.slot_Gamma_BBcm_W,
                        self.body_f_own,
                    ],
                    device=model.device,
                )

            wp.launch(
                _drake_body_parent_f,
                dim=model.joint_count,
                inputs=[
                    fm.joint_is_tree,
                    model.joint_child,
                    fm.crb_subtree_start,
                    fm.crb_subtree_joint,
                    fm.body_q,
                    model.body_com,
                    self.body_f_own,
                    body_parent_f,
                ],
                device=model.device,
            )

        wp.launch(
            _apply_reaction_support,
            dim=model.body_count,
            inputs=[
                model.body_flags,
                self.prescribed.body_root_joint,
                self.prescribed.motion_seen,
                self.supported,
                body_qdd,
                body_parent_f,
            ],
            device=model.device,
        )


__all__ = ["BodyReactions"]

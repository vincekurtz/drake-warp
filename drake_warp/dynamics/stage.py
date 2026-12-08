"""`Dynamics`: the per-step momentum operator A, input r, and Jacobians J_B.

These are the non-constraint parts of the objective (see the package
docstring). Body Jacobians are assembled on demand: `compute()` skips them,
constraints mark the bodies they touch, and the caller then runs
`assemble_jacobian()` for just those bodies.
"""

import numpy as np
import warp as wp
from newton import JointType

from drake_warp.dynamics.free_motion import FreeMotion
from drake_warp.dynamics.matrix import (
    assemble_dof_diagonal,
    assemble_dynamics_matrix_multi_env,
)
from drake_warp.dynamics.prescribed import PrescribedRootMotion, add_spatial
from drake_warp.intake.maps import (
    Layout,
    body_dof_maps,
    refresh_kinematic_body_maps,
)
from drake_warp.intake.support import check_supported_topology

wp.set_module_options({"enable_backward": False})


@wp.struct
class DynamicsResult:
    """Views of the step's A, M, and J_B, owned by `Dynamics`.

    Valid until the next `compute()`. Shapes use E environments, N DOFs per
    environment, and B bodies per environment; a flat [E*N] or [E*B] index
    is env·N + i or env·B + b.
    """

    # [E, N, N]: dense A = M + diag(dof_diagonal). Units depend on the DOF
    # types of row and column (kg, kg·m, kg·m²).
    dynamics_matrix_env: wp.array3d[wp.float32]

    # M as flat row-major per-articulation blocks, owned by `FreeMotion`.
    mass_matrix: wp.array[wp.float32]
    # [E*N]: offset of each DOF row in mass_matrix; -1 for an off-tree DOF.
    dof_m_row_start: wp.array[int]
    # [E*N]: environment-local DOF where the owning M block starts.
    dof_block_start: wp.array[int]
    # [E*N]: block width; zero when no articulation owns the DOF.
    dof_block_rows: wp.array[int]
    # [E*N]: A_ii - M_ii, refreshed by compute(); see
    # `matrix.assemble_dof_diagonal`.
    dof_diagonal: wp.array[wp.float32]

    # FreeMotion owns six [linear; angular] entries per supported column,
    # mapping v to V_WBcm_W. jacobian_dof stores its global Newton DOF.
    body_jacobian: wp.array[wp.float32]
    jacobian_dof: wp.array[int]
    # [E*B]: first scalar offset and enclosing DOF interval width.
    # Kinematic bodies have an empty constraint view.
    body_src_row_start: wp.array[int]
    body_cols: wp.array[int]
    # [E*B]: first env-local DOF of the enclosing interval.
    body_local_dof_start: wp.array[int]
    # [E*B]: offset into jacobian_ranks or -1 for contiguous supports.
    # Within an interval, ranks map DOFs to packed columns (-1 for holes).
    body_lookup: wp.array[int]
    jacobian_ranks: wp.array[int]
    # [E*B]: sole world-rooted FREE joint index, or -1.
    body_free_joint: wp.array[int]

    # [num_joints]: alias of `model.joint_X_p`, X_PF per joint.
    joint_X_p: wp.array[wp.transform]

    # [E*B]: the full J_B layout, kinematic bodies included, used to form
    # body velocities V_WBcm_W = J_B v: first scalar offset and number
    # of actually stored columns.
    velocity_src_row_start: wp.array[int]
    body_nnz: wp.array[int]


@wp.func
def has_identity_jacobian(dyn: DynamicsResult, body: int) -> bool:
    """Whether J_B = I (6x6) for this body at the current anchor pose.

    True only for the child of a sole world-rooted FREE joint whose parent
    anchor X_WF has identity rotation (either quaternion sign). A FREE
    joint's velocities are expressed in F, so J_B = blockdiag(R_WF, R_WF);
    the anchor translation does not enter.
    """
    joint = dyn.body_free_joint[body]
    if joint < 0:
        return False
    q_WP = wp.transform_get_rotation(dyn.joint_X_p[joint])
    return (
        q_WP[0] == 0.0
        and q_WP[1] == 0.0
        and q_WP[2] == 0.0
        and wp.abs(q_WP[3]) == 1.0
    )


@wp.func
def dynamics_diag(
    dyn: DynamicsResult, env: int, dof_per_env: int, i: int
) -> wp.float32:
    """A_ii = M_ii + `dof_diagonal` for environment-local DOF i."""
    g = env * dof_per_env + i
    d = dyn.dof_diagonal[g]
    rows = dyn.dof_block_rows[g]
    if rows > 0:
        d += dyn.mass_matrix[
            dyn.dof_m_row_start[g] + (i - dyn.dof_block_start[g])
        ]
    return d


@wp.func
def dynamics_row_dot(
    dyn: DynamicsResult,
    env: int,
    dof_per_env: int,
    i: int,
    v: wp.array2d[wp.float32],
) -> wp.float32:
    """Row i of A v for one environment, in O(articulation DOFs).

    A is block diagonal per articulation, so (A v)_i sums only over the M
    block containing i, plus `dof_diagonal`·v_i.
    """
    g = env * dof_per_env + i
    acc = dyn.dof_diagonal[g] * v[env, i]
    rows = dyn.dof_block_rows[g]
    if rows > 0:
        base = dyn.dof_m_row_start[g]
        start = dyn.dof_block_start[g]
        for lj in range(rows):
            acc += dyn.mass_matrix[base + lj] * v[env, start + lj]
    return acc


#: (first env-local DOF, interval width, scalar offset in body_jacobian,
#: inverse lookup offset). Lookup -1 denotes contiguous DOFs; -2 denotes
#: the identity Jacobian of an unrotated free root.
BodySpan = wp.vec4i


@wp.func
def packed_column(dyn: DynamicsResult, span: BodySpan, col: int) -> int:
    """Packed column rank of env-local DOF col, or -1 outside support."""
    k = col - span[0]
    if k < 0 or k >= span[1]:
        return -1
    if span[3] >= 0:
        return dyn.jacobian_ranks[span[3] + k]
    return k


def _free_root_joints(model, free_motion, body_count: int, device) -> wp.array:
    """Map each body to its joint if it is a sole world-rooted FREE joint.

    Returns a [body_count] int array: the joint index, or -1. This is a
    topology map; `has_identity_jacobian` reads the live anchor pose.
    """
    flags = np.full(body_count, -1, dtype=np.int32)
    articulation_first = free_motion.tree_articulation_first_np
    articulation_joints = free_motion.tree_articulation_joints_np
    joint_type = model.joint_type.numpy()
    joint_parent = model.joint_parent.numpy()
    joint_child = model.joint_child.numpy()
    for art_idx in range(int(model.articulation_count)):
        first = int(articulation_first[art_idx])
        if int(articulation_joints[art_idx]) != 1:
            continue
        if int(joint_type[first]) != int(JointType.FREE):
            continue
        if int(joint_parent[first]) == -1:
            flags[int(joint_child[first])] = first
    return wp.array(flags, dtype=int, device=device)


class Dynamics:
    """Computes A, r, and J_B for a Newton model each step."""

    def __init__(self, model):
        """Validate `model` and allocate per-step buffers.

        Args:
            model: Newton model.

        Raises:
            ValueError: If `model` has no joint DOFs, unsupported topology,
                or unequal world blocks.
        """
        if int(model.joint_count) <= 0 or int(model.joint_dof_count) <= 0:
            raise ValueError("Dynamics requires articulated joint DOFs.")

        self.model = model
        self.device = model.device
        # Validate before allocating any solver stage: the topology check first,
        # so its specific refusals win over the generic world-layout one.
        check_supported_topology(model)
        self.layout = Layout.of(model)
        self.free_motion = FreeMotion(model)
        num_envs = self.layout.num_envs
        if (
            num_envs <= 0
            or self.layout.dof_count % num_envs != 0
            or self.layout.body_count % num_envs != 0
        ):
            raise ValueError(
                "Dynamics requires equal-sized contiguous world blocks "
                f"(num_envs={num_envs}, dof_count={self.layout.dof_count}, "
                f"body_count={self.layout.body_count})."
            )

        # Where each body's 6 x nv Jacobian block sits in the packed `J`, plus
        # the env/articulation maps the dynamics-matrix assembly uses.
        maps = body_dof_maps(model, self.free_motion, self.layout)
        self._body_dof_maps = maps
        self.body_src_row_start = maps.body_src_row_start
        self.body_local_dof_start = maps.body_local_dof_start
        self.body_cols = maps.body_cols
        self.velocity_src_row_start = maps.velocity_src_row_start
        self.velocity_cols = maps.velocity_cols
        self.max_articulations_per_env = maps.max_articulations_per_env
        self.env_articulation_ids = maps.env_articulation_ids
        self.env_articulation_count = maps.env_articulation_count
        self.articulation_local_dof_start = maps.articulation_local_dof_start

        self.body_free_joint = _free_root_joints(
            model, self.free_motion, self.layout.body_count, self.device
        )

        self.dof_m_row_start = maps.dof_m_row_start
        self.dof_block_start = maps.dof_block_start
        self.dof_block_rows = maps.dof_block_rows

        # Per-DOF diagonal of `A - M`, rewritten each step because its damping
        # term scales with dt.
        self.dof_diagonal = wp.zeros(
            (self.layout.dof_count,), dtype=wp.float32, device=self.device
        )
        # The dense `A`, scattered from the per-articulation `M` blocks each
        # step for the Hessian assembly.
        self.a_env = wp.zeros(
            (num_envs, self.layout.dof_per_env, self.layout.dof_per_env),
            dtype=wp.float32,
            device=self.device,
        )

        # The velocity a rewritten root `joint_X_p` implies for every body of
        # its articulation (see `prescribed.py`). Every world-rooted tree
        # root is differenced, FREE roots included; the offset is zero while
        # no root moves.
        self.prescribed = PrescribedRootMotion(model)
        self.body_velocity_offset = self.prescribed.body_offset

        # Lagged body spatial velocities V_WBcm_W_n = J v_n plus the
        # prescribed root offset, about the COM in W [m/s; rad/s],
        # [body_count].
        self.V_WBcm_W_n = wp.zeros(
            (self.layout.body_count,),
            dtype=wp.spatial_vector,
            device=self.device,
        )

    @property
    def r(self) -> wp.array:
        """Momentum input r = A v_n - h k, flat [E*N] in DOF order [N·s]."""
        return self.free_motion.free_motion_joint_r

    def compute(self, state_in, control, dt: float) -> None:
        """Compute r, M, and A at the input state; J_B is not built.

        Also forms the input body velocities `V_WBcm_W_n`, including any
        prescribed root motion. Call `assemble_jacobian` afterwards.

        Args:
            state_in: Input state; `joint_q`, `joint_qd` and `body_f` are read.
            control: Optional control; `joint_f` is read when present.
            dt: Time step h [s].
        """
        self.free_motion.compute(state_in, control, dt, assemble_jacobian=False)
        # Reads this step's forward kinematics from `body_q` and rewrites
        # `body_velocity_offset`; a no-op that leaves it zero when the model
        # has no world-rooted articulation.
        self.prescribed.compute(self.free_motion.body_q, dt)
        wp.launch(
            add_spatial,
            dim=self.layout.body_count,
            inputs=[
                self.free_motion.body_v_s,
                self.body_velocity_offset,
                self.V_WBcm_W_n,
            ],
            device=self.device,
        )
        wp.launch(
            assemble_dof_diagonal,
            dim=self.layout.dof_count,
            inputs=[
                self.model.joint_armature,
                self.model.joint_damping,
                self.free_motion.dof_off_tree,
                self.free_motion.dof_kinematic,
                float(dt),
                self.dof_diagonal,
            ],
            device=self.device,
        )
        wp.launch(
            assemble_dynamics_matrix_multi_env,
            dim=(
                self.layout.num_envs,
                self.layout.dof_per_env,
                self.layout.dof_per_env,
            ),
            inputs=[
                self.a_env,
                self.free_motion.M,
                self.dof_diagonal,
                self.free_motion.articulation_M_start,
                self.free_motion.articulation_M_rows,
                self.env_articulation_ids,
                self.env_articulation_count,
                self.articulation_local_dof_start,
                int(self.max_articulations_per_env),
                int(self.layout.dof_per_env),
            ],
            device=self.device,
        )

    def add_prescribed_velocity(self, body_qd: wp.array) -> None:
        """Add the prescribed root velocity to `body_qd` (V_WBcm_W) in place."""
        if not self.prescribed.active:
            return
        wp.launch(
            add_spatial,
            dim=self.layout.body_count,
            inputs=[body_qd, self.body_velocity_offset, body_qd],
            device=self.device,
        )

    def reset_prescribed_motion(
        self, world_mask: wp.array[bool] | None = None
    ) -> None:
        """Clear the `joint_X_p` history; see `PrescribedRootMotion.reset`."""
        self.prescribed.reset(world_mask)

    def refresh_kinematic_bodies(self) -> None:
        """Re-derive, in place, everything that depends on KINEMATIC flags.

        Updates the kinematic DOF mask (τ = 0 there), the Jacobian layout
        maps, and the prescribed-root set. Array identities and shapes are
        kept, so captured graphs stay valid. Synchronizes with the device;
        call from `notify_model_changed`, not per step.
        """
        self.free_motion.refresh_kinematic_dofs(self.model)
        refresh_kinematic_body_maps(self._body_dof_maps, self.model)
        self.prescribed.refresh()

    def assemble_jacobian(self, body_active: wp.array) -> None:
        """Build J_B for bodies with `body_active` = 1; call after `compute`.

        Blocks of other bodies are left stale.
        """
        self.free_motion.assemble_jacobian(body_active=body_active)

    def result(self) -> DynamicsResult:
        """This step's dynamics as a `DynamicsResult` struct.

        Built fresh on each call, since `free_motion.J` may be reallocated
        and a cached struct would silently keep the old buffer.
        """
        d = DynamicsResult()
        d.dynamics_matrix_env = self.a_env
        d.mass_matrix = self.free_motion.M
        d.dof_m_row_start = self.dof_m_row_start
        d.dof_block_start = self.dof_block_start
        d.dof_block_rows = self.dof_block_rows
        d.dof_diagonal = self.dof_diagonal
        d.body_lookup = self.free_motion.jacobian_lookup
        d.jacobian_ranks = self.free_motion.jacobian_ranks
        d.jacobian_dof = self.free_motion.jacobian_dof
        d.body_jacobian = self.free_motion.J
        d.body_src_row_start = self.body_src_row_start
        d.body_local_dof_start = self.body_local_dof_start
        d.body_cols = self.body_cols
        d.body_free_joint = self.body_free_joint
        d.joint_X_p = self.model.joint_X_p
        d.velocity_src_row_start = self.velocity_src_row_start
        d.body_nnz = self.free_motion.jacobian_nnz
        return d


__all__ = [
    "BodySpan",
    "Dynamics",
    "DynamicsResult",
    "dynamics_diag",
    "dynamics_row_dot",
    "packed_column",
]

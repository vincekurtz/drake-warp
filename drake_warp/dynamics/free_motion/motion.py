"""`FreeMotion`: the per-step dynamics passes and the buffers they own."""

from __future__ import annotations

import warp as wp
from newton import Control, State

from drake_warp.dynamics.free_motion.kernels_crb import (
    crb_accumulate,
    crb_assemble_mass_matrix,
    crb_body_composite_init,
)
from drake_warp.dynamics.free_motion.kernels_id import (
    assemble_free_motion_momentum_kernel,
    eval_rigid_body_dynamics_parallel,
    make_eval_rigid_id_tiled_articulations,
    make_eval_rigid_tau_no_drives_tiled,
    make_id_level,
    tau_level,
)
from drake_warp.dynamics.free_motion.kernels_jacobian import (
    eval_rigid_jacobian_columns,
    eval_rigid_jacobian_parallel,
)
from drake_warp.dynamics.free_motion.topology import FreeMotionTopologyMixin
from drake_warp.intake.field_readers import body_gravity_compensation
from drake_warp.intake.support import check_supported_topology
from drake_warp.math.arrays import copy_f32, copy_many, zero_many
from drake_warp.math.scalar import scalar_input
from drake_warp.math.tape import copy_array


class FreeMotion(FreeMotionTopologyMixin):
    """Computes M, τ, r, and J_B for a Newton model (see the package docs).

    Reads Newton `State` and `Control` directly. FREE and DISTANCE DOFs are
    [v_Bcm; ω] in the parent-anchor basis F.

    Outputs (flat over all environments):
        M: per-articulation row-major blocks of M [`M_size`].
        free_motion_joint_r: r in DOF order [`joint_dof_count`].
        J: packed body Jacobians (`kernels_jacobian.py`) [`J_size`].
        body_q, body_v_s: X_WB and V_WBcm_W at the input state.
    """

    def __init__(self, model):
        if int(model.joint_count) <= 0 or int(model.joint_dof_count) <= 0:
            raise ValueError(
                "FreeMotion requires a model with articulated joint DOFs."
            )
        check_supported_topology(model)

        self.model = model
        self._compute_loop_closures(model)
        self._compute_articulation_indices(model)
        self.rigid_tile_size = max(32, int(self.max_articulation_level_width))
        self._rigid_id_tiled = make_eval_rigid_id_tiled_articulations(
            int(self.rigid_tile_size)
        )
        self._rigid_tau_tiled = make_eval_rigid_tau_no_drives_tiled(
            int(self.rigid_tile_size)
        )
        self._build_dof_maps(model)
        self._allocate_buffers(model)

    @property
    def device(self):
        """The Warp device that owns the free-motion work buffers."""
        return self.model.device

    def recording_workspace(self, trace, *, reactions, jacobian):
        """Seat the private sweep buffers and register their reverse kernels.

        Args:
            trace: The step's `StepTrace`.
            reactions: Whether the step computes body reactions, which then
                need their own snapshot of the spatial inertias.
            jacobian: Whether the step records the Jacobian assembly; if not,
                its kernels are omitted and J is read in place.

        Returns:
            The `private_workspace` context for the overwritten buffers.
        """
        trace.borrow(
            self.tree_articulation_first,
            self.tree_articulation_joints,
            self.joint_ancestor,
            self.articulation_level_joint_index,
            self.articulation_J_start,
            self.articulation_M_start,
            self.articulation_M_rows,
            self.articulation_J_cols,
            self.articulation_dof_start,
            self.crb_subtree_start,
            self.crb_subtree_joint,
            self.dof_joint_index,
            self.joint_is_tree,
            self.joint_support_mask,
            self.dof_local_joint_slot,
        )
        if not reactions:
            trace.borrow(self.body_I_s)
        if not jacobian:
            trace.borrow(self.J)
            trace.omit(
                eval_rigid_jacobian_columns, eval_rigid_jacobian_parallel
            )
        for kernel in (self._rigid_id_tiled, self._rigid_tau_tiled):
            trace.record_with(kernel, self._record_sweep)
        names = [
            "joint_q_input",
            "joint_qd_input",
            "joint_f_input",
            "body_f_ext_s",
            "body_ft_s",
            "crb_mass",
            "crb_h",
            "crb_inertia",
        ]
        if not self.loop_closures:
            names.extend(
                ("crb_self_mass", "crb_self_h", "crb_self_inertia", "dof_S_ref")
            )
        return trace.private_workspace(self, names)

    def _record_sweep(self, record, kernel, dim, max_blocks, inputs, device):
        forward = kernel is self._rigid_id_tiled
        joint_ids, levels, width, *args = inputs
        # One thread per chain or one warp per branching tree. Wider
        # trees, shallow branches and branching CPU sweeps synchronize
        # by kernel launch, retaining their level-wise accumulation order.
        warp_sweep = device.is_cuda and 1 < width <= 32 and levels > 3
        count = levels if width == 1 or warp_sweep else 1
        lanes = 32 if warp_sweep else width
        for start in range(0, levels, count):
            level = start if forward else levels - 1 - start
            record(
                make_id_level(
                    self.revolute_only, self.model.joint_X_c.requires_grad
                )
                if forward
                else tau_level,
                (dim[0] if isinstance(dim, tuple) else dim, lanes),
                max_blocks,
                [joint_ids, levels, width, level, count, *args],
                [],
                device,
                32 if warp_sweep or width == 1 else 0,
            )

    def forward_kinematics(
        self, state: State, *, body_velocity=None, trace=None
    ) -> None:
        """Write `state.body_q`, `body_qd` from `joint_q`, `joint_qd`.

        Equivalent to `newton.eval_fk`, using the forward sweep. Overwrites
        the `joint_S_s` and `body_a_s` scratch, so it must run after anything
        that still reads them (see `SolverDrake.step`).

        Args:
            state: Newton state, updated in place.
            body_velocity: Optional [body_count] destination for V_WBcm_W
                [m/s; rad/s].
            trace: Recorder retaining the input-time scratch for backward.
        """
        if trace is not None:
            trace.new_version(self.joint_S_s, self.body_a_s)
        model = self.model
        wp.launch_tiled(
            self._rigid_id_tiled,
            dim=model.articulation_count,
            block_dim=int(self.rigid_tile_size),
            inputs=[
                self.articulation_level_joint_index,
                int(self.max_articulation_level_count),
                int(self.max_articulation_level_width),
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_q_start,
                model.joint_qd_start,
                state.joint_q,
                state.joint_qd,
                model.joint_axis,
                model.joint_dof_dim,
                state.body_q,
                model.body_com,
                model.joint_X_p,
                model.joint_X_c,
                self.joint_S_s,
                state.body_qd if body_velocity is None else body_velocity,
                self.body_a_s,
            ],
            device=model.device,
        )

    def assemble_jacobian(self, *, body_active=None) -> None:
        """Fill `self.J` with J_B for the selected bodies.

        Must run after `compute`, which writes `body_q` and `joint_S_s`.

        Args:
            body_active: Optional [body_count] int mask; only bodies with 1
                are built and the rest keep stale rows. None builds all.
        """
        model = self.model
        if body_active is None:
            body_active = self._all_bodies_active
        if self.support_masks_valid:
            wp.launch(
                eval_rigid_jacobian_columns,
                dim=(
                    model.articulation_count,
                    self.max_articulation_j_cols,
                    self.max_articulation_joint_count,
                ),
                inputs=[
                    self.tree_articulation_first,
                    self.tree_articulation_joints,
                    self.articulation_J_start,
                    model.joint_child,
                    model.joint_qd_start,
                    self.joint_support_mask,
                    self.dof_local_joint_slot,
                    self.joint_S_s,
                    self.body_q,
                    self.model.body_com,
                    body_active,
                ],
                outputs=[self.J],
                device=model.device,
            )
            return
        wp.launch(
            eval_rigid_jacobian_parallel,
            dim=(
                model.articulation_count,
                self.max_articulation_joint_count,
                6,
            ),
            inputs=[
                self.tree_articulation_first,
                self.tree_articulation_joints,
                self.articulation_J_start,
                self.joint_ancestor,
                model.joint_child,
                model.joint_qd_start,
                self.joint_S_s,
                self.body_q,
                self.model.body_com,
                body_active,
            ],
            outputs=[self.J],
            device=model.device,
        )

    def compute(
        self,
        state_in: State,
        control: Control | None,
        dt: float,
        *,
        assemble_jacobian: bool = True,
    ) -> None:
        """Compute kinematics, τ, M, and r = (M + diag(armature)) v_n + h τ.

        Results are left in this object's buffers (see the class docstring).

        Args:
            state_in: Input state; `joint_q`, `joint_qd` and `body_f` are read.
            control: Optional control; `joint_f` is read when present.
            dt: Time step h [s].
            assemble_jacobian: Whether to build J_B for every body. When
                False, the caller runs `assemble_jacobian` itself.
        """
        self._snapshot_inputs(state_in, control)
        self._compute_core(state_in, dt, assemble_jacobian=assemble_jacobian)

    def _allocate_buffers(self, model) -> None:
        """Allocate J, M, CRB scratch, and per-body buffers."""
        # The model's own array, not a copy, so that in-place randomization of
        # `gravcomp` is seen. `None` when the attribute is not registered.
        self.model_body_gravcomp = body_gravity_compensation(model)

        # Articulation-packed COM-referenced Jacobian. Articulation a's block is
        # `6 * joints_a` rows by `ndof_a` columns starting at
        # `articulation_J_start[a]`, stored column major: element (r, c) sits
        # at `+ c * 6 * joints_a + r`. Body b's six rows begin at
        # `body_src_row_start[b]` and step by `body_col_stride[b]` per column.
        # See `kernels_jacobian.py` for why the layout is column major.
        self.J = wp.zeros((self.J_size,), dtype=wp.float32, device=model.device)
        # Allocated up front so that no allocation lands inside a captured graph
        # capture.
        self._all_bodies_active = wp.full(
            (model.body_count,), 1, dtype=int, device=model.device
        )
        self.M = wp.zeros((self.M_size,), dtype=wp.float32, device=model.device)

        # Composite-rigid-body scratch. `crb_self_*` hold each joint's own body
        # inertia (mass, first moment, second moment) about its articulation's
        # reference point; `crb_*` hold the subtree composites gathered from
        # them (see `crb_accumulate`); `dof_S_ref` holds each dof's motion
        # subspace shifted to that point.
        self.crb_self_mass = wp.zeros(
            (model.joint_count,), dtype=wp.float32, device=model.device
        )
        self.crb_self_h = wp.zeros(
            (model.joint_count,), dtype=wp.vec3, device=model.device
        )
        self.crb_self_inertia = wp.zeros(
            (model.joint_count,), dtype=wp.mat33, device=model.device
        )
        self.crb_mass = wp.zeros(
            (model.joint_count,), dtype=wp.float32, device=model.device
        )
        self.crb_h = wp.zeros(
            (model.joint_count,), dtype=wp.vec3, device=model.device
        )
        self.crb_inertia = wp.zeros(
            (model.joint_count,), dtype=wp.mat33, device=model.device
        )
        self.dof_S_ref = wp.zeros(
            (model.joint_dof_count,),
            dtype=wp.spatial_vector,
            device=model.device,
        )

        self.joint_tau = wp.zeros(
            (model.joint_dof_count,), dtype=wp.float32, device=model.device
        )
        self.joint_S_s = wp.empty(
            (model.joint_dof_count,),
            dtype=wp.spatial_vector,
            device=model.device,
        )

        self.joint_q_input = wp.zeros(
            (model.joint_coord_count,), dtype=wp.float32, device=model.device
        )
        self.joint_qd_input = wp.zeros(
            (model.joint_dof_count,), dtype=wp.float32, device=model.device
        )
        self.joint_f_input = wp.zeros(
            (model.joint_dof_count,), dtype=wp.float32, device=model.device
        )
        # Inverse-dynamics residual `r = A v0 + dt * tau` in Newton dof order.
        self.free_motion_joint_r = wp.zeros(
            (model.joint_dof_count,), dtype=wp.float32, device=model.device
        )

        self.body_q = wp.empty(
            (model.body_count,), dtype=wp.transform, device=model.device
        )
        self.body_I_s = wp.empty(
            (model.body_count,), dtype=wp.spatial_matrix, device=model.device
        )
        # Zeroed, not empty: bodies that are no joint's child are never written
        # by the inverse-dynamics pass, and the lagged body velocity
        # `V_WBcm_W_n` is formed from this for every body.
        self.body_v_s = wp.zeros(
            (model.body_count,), dtype=wp.spatial_vector, device=model.device
        )
        self.body_a_s = wp.empty(
            (model.body_count,), dtype=wp.spatial_vector, device=model.device
        )
        self.body_f_s = wp.zeros(
            (model.body_count,), dtype=wp.spatial_vector, device=model.device
        )
        self.body_ft_s = wp.zeros(
            (model.body_count,), dtype=wp.spatial_vector, device=model.device
        )
        self.body_f_ext_s = wp.zeros(
            (model.body_count,), dtype=wp.spatial_vector, device=model.device
        )

    def _prepare_joint_q_input(self, state_in: State) -> None:
        """Copy `state_in.joint_q` into the tiled sweep's input buffer."""
        wp.launch(
            copy_f32,
            dim=self.model.joint_coord_count,
            inputs=[state_in.joint_q, self.joint_q_input],
            device=self.model.device,
        )

    def _launch_rigid_id(self, state_in: State) -> None:
        """Forward sweep, then each body's F_B."""
        model = self.model
        self._prepare_joint_q_input(state_in)
        rigid_id_inputs = [
            self.articulation_level_joint_index,
            int(self.max_articulation_level_count),
            int(self.max_articulation_level_width),
            model.joint_type,
            model.joint_parent,
            model.joint_child,
            model.joint_q_start,
            model.joint_qd_start,
            self.joint_q_input,
            self.joint_qd_input,
            self.model.joint_axis,
            model.joint_dof_dim,
            self.body_q,
            self.model.body_com,
            self.model.joint_X_p,
            self.model.joint_X_c,
            self.joint_S_s,
            self.body_v_s,
            self.body_a_s,
        ]
        wp.launch_tiled(
            self._rigid_id_tiled,
            dim=model.articulation_count,
            block_dim=int(self.rigid_tile_size),
            inputs=rigid_id_inputs,
            device=model.device,
        )
        self._launch_rigid_body_dynamics()

    def _launch_rigid_body_dynamics(self) -> None:
        """Launch `eval_rigid_body_dynamics_parallel`."""
        model = self.model
        wp.launch(
            eval_rigid_body_dynamics_parallel,
            dim=model.joint_count,
            inputs=[
                model.joint_child,
                self.model.body_inertia,
                self.model.body_mass,
                self.body_q,
                model.body_world,
                self.model.gravity,
                self.model_body_gravcomp,
                self.body_I_s,
                self.body_v_s,
                self.body_f_s,
                self.body_a_s,
            ],
            device=model.device,
        )

    def _assemble_articulation_matrices(
        self, *, assemble_jacobian: bool = True
    ) -> None:
        """CRB pass: per-body inertias, subtree sums, then M."""
        model = self.model
        self.M.zero_()
        if assemble_jacobian:
            self.assemble_jacobian()

        wp.launch(
            crb_body_composite_init,
            dim=(model.articulation_count, self.max_articulation_joint_count),
            inputs=[
                self.tree_articulation_first,
                self.tree_articulation_joints,
                model.joint_child,
                model.joint_qd_start,
                self.body_q,
                self.model.body_inertia,
                self.model.body_mass,
                self.model.body_com,
                self.joint_S_s,
            ],
            outputs=[
                self.crb_self_mass,
                self.crb_self_h,
                self.crb_self_inertia,
                self.dof_S_ref,
            ],
            device=model.device,
        )
        wp.launch(
            crb_accumulate,
            dim=model.joint_count,
            inputs=[
                self.crb_subtree_start,
                self.crb_subtree_joint,
                self.crb_self_mass,
                self.crb_self_h,
                self.crb_self_inertia,
            ],
            outputs=[self.crb_mass, self.crb_h, self.crb_inertia],
            device=model.device,
        )
        wp.launch(
            crb_assemble_mass_matrix,
            dim=(model.articulation_count, self.max_articulation_j_cols),
            inputs=[
                self.articulation_dof_start,
                self.articulation_J_cols,
                self.articulation_M_start,
                self.dof_joint_index,
                self.joint_ancestor,
                model.joint_qd_start,
                self.dof_S_ref,
                self.crb_mass,
                self.crb_h,
                self.crb_inertia,
            ],
            outputs=[self.M],
            device=model.device,
        )

    def _snapshot_inputs(self, state_in: State, control) -> None:
        """Copy v_n, `joint_f`, and `body_f` into the work buffers.

        Raises:
            TypeError: If `state_in.body_f` is not a spatial-vector array.
        """
        model = self.model

        # Both snapshots are `joint_dof_count` long and independent, so they
        # share one launch (`copy_many`).
        joint_f = None if control is None else getattr(control, "joint_f", None)
        if joint_f is None:
            self.joint_f_input.zero_()

        snapshots = []
        if state_in.joint_qd is not self.joint_qd_input:
            snapshots.append((state_in.joint_qd, self.joint_qd_input))
        if joint_f is not None and joint_f is not self.joint_f_input:
            snapshots.append((joint_f, self.joint_f_input))
        if len(snapshots) == 1:
            src, dst = snapshots[0]
            wp.launch(
                copy_f32,
                dim=model.joint_dof_count,
                inputs=[src, dst],
                device=model.device,
            )
        elif snapshots:
            copy_many(*snapshots)

        body_f = getattr(state_in, "body_f", None)
        if not int(model.body_count) or body_f is None:
            self.body_f_ext_s.zero_()
        elif body_f is self.body_f_ext_s:
            return
        elif body_f.dtype == wp.spatial_vector:
            copy_array(self.body_f_ext_s, body_f)
        else:
            raise TypeError("state.body_f must have dtype wp.spatial_vector.")

    def _compute_core(
        self,
        state_in: State,
        dt: float,
        *,
        assemble_jacobian: bool,
    ) -> None:
        """Run the sweeps, CRB, and r on the snapshotted inputs."""
        model = self.model
        # Both spatial force accumulators are cleared in one launch;
        # `_launch_rigid_id` overwrites `body_f_s` and never reads `body_ft_s`.
        zero_many(self.body_f_s, self.body_ft_s)
        self._launch_rigid_id(state_in)

        wp.launch_tiled(
            self._rigid_tau_tiled,
            dim=model.articulation_count,
            block_dim=int(self.rigid_tile_size),
            inputs=[
                self.articulation_level_joint_index,
                int(self.max_articulation_level_count),
                int(self.max_articulation_level_width),
                model.joint_type,
                model.joint_parent,
                model.joint_child,
                model.joint_qd_start,
                model.joint_dof_dim,
                self.joint_f_input,
                self.joint_S_s,
                self.body_q,
                self.model.body_com,
                self.body_f_s,
                self.body_f_ext_s,
                self.body_ft_s,
                self.joint_tau,
            ],
            device=model.device,
        )

        self._assemble_articulation_matrices(
            assemble_jacobian=assemble_jacobian
        )

        # Inverse-dynamics residual `r = A v0 + dt * tau` from `M` and `tau`.
        wp.launch(
            assemble_free_motion_momentum_kernel,
            dim=(model.articulation_count, int(self.max_articulation_j_cols)),
            inputs=[
                self.articulation_M_start,
                self.articulation_M_rows,
                self.articulation_dof_start,
                self.M,
                self.model.joint_armature,
                self.joint_qd_input,
                self.joint_tau,
                self.dof_kinematic,
                scalar_input(dt),
                self.free_motion_joint_r,
            ],
            device=model.device,
        )

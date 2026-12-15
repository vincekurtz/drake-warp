# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# The world-reset kernel is adapted from Newton's MuJoCo solver.

"""Newton solver interface for DrakeWarp.

`SolverDrake` coordinates the stages of a step: dynamics, constraint build,
convex solve, observables, and position integration.
"""

from __future__ import annotations

from dataclasses import dataclass

import warp as wp
from newton import Contacts, Control, Model, ModelFlags, State, StateFlags
from newton.solvers import SolverBase
from newton.solvers.experimental.coupled import CouplingInterface
from typing_extensions import override

from drake_warp._warp_internal import active_tape, use_tape
from drake_warp.constraints.base import BodyPairConstraintSet
from drake_warp.constraints.contact.constraint import ContactConstraint
from drake_warp.constraints.contact.material import (
    register_contact_attributes,
    resolve_shape_materials,
)
from drake_warp.constraints.dof.tendons import register_tendon_attributes
from drake_warp.constraints.holonomic import (
    BallConstraint,
    DistanceConstraint,
    HingeConstraint,
    UniversalConstraint,
    WeldConstraint,
)
from drake_warp.constraints.pairs import BodyPairBuildContext, BodyPairSlots
from drake_warp.dynamics.stage import Dynamics, DynamicsResult
from drake_warp.hydroelastic.attributes import register_hydroelastic_attributes
from drake_warp.intake.field_readers import resolve_joint_targets
from drake_warp.intake.support import (
    check_supported_body_properties,
    check_supported_constraints,
    check_supported_contacts,
    check_supported_drive_parameters,
    check_supported_model_features,
    check_supported_tendons,
)
from drake_warp.math.scalar import ScalarInput, scalar_input, scalar_value
from drake_warp.math.tape import copy_array
from drake_warp.params import (
    PHYSICAL_PARAMETERS,
    DrakeParams,
    require_finite_float32,
)
from drake_warp.solve import DrakeConvexSolve, DrakeSolveResult
from drake_warp.solve.recording import (
    DIFFERENTIABLE_INPUTS,
    StepTrace,
    gradient_outputs,
)
from drake_warp.state.integrate import integrate_positions
from drake_warp.state.joint_load import JointExternalForce
from drake_warp.state.reactions import BodyReactions

wp.set_module_options({"enable_backward": False})

# `notify_model_changed` flag groups. Flags that revalidate the
# model-feature checks:
_MODEL_FEATURE_FLAGS = int(
    ModelFlags.JOINT_PROPERTIES
    | ModelFlags.CONSTRAINT_PROPERTIES
    | ModelFlags.MODEL_PROPERTIES
)
# Flags that refresh the DOF constraint gates:
_DOF_GATE_FLAGS = int(
    ModelFlags.JOINT_DOF_PROPERTIES
    | ModelFlags.JOINT_DOF_FORCE_PROPERTIES
    | ModelFlags.ACTUATOR_PROPERTIES
    | ModelFlags.CONSTRAINT_PROPERTIES
)
# Flags that revalidate fixed tendons. Their values are read live, so these
# only validate.
_TENDON_FLAGS = int(ModelFlags.TENDON_PROPERTIES)
# Flags that revalidate spring rest coordinates, which are read live.
_REST_POSE_FLAGS = int(ModelFlags.JOINT_REFERENCE_POSE_PROPERTIES)
# Flags that recompute solver-derived data on the host, so they cannot be
# notified during graph capture. Every other flag only validates.
_HOST_REFRESH_FLAGS = _DOF_GATE_FLAGS | int(ModelFlags.BODY_PROPERTIES)


@wp.kernel(enable_backward=True)
def _drake_writeback_contact_forces(
    bodies_per_env: int,
    step_size: ScalarInput,
    env_pair_total: wp.array[int],
    pair_source_contact: wp.array2d[int],
    pair_patch: wp.array2d[int],
    pair_p_BcmC_W: wp.array2d[wp.vec3],
    pair_gamma_W: wp.array2d[wp.vec3],
    pairs: BodyPairSlots,
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    shape_body: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    out_force: wp.array[wp.spatial_vector],
):
    """Convert solved contact impulses to Newton's per-contact forces.

    One thread per (env, contact slot). The impulse γ [N·s] on body B at
    contact point C becomes the force f = γ/h [N], negated when Newton's
    body0 (the body of shape0) is the pair's body A. Writes the spatial
    force [f; p_0C_W × f] on body0 about its COM, expressed in W, to
    `out_force[contact]`. `step_size` holds h [s].
    """
    inv_dt = 1.0 / scalar_value(step_size)
    env, slot = wp.tid()
    if slot >= env_pair_total[env]:
        return
    tid = pair_source_contact[env, slot]
    if tid < 0:
        return

    gamma = pair_gamma_W[env, slot]

    p = pair_patch[env, slot]
    bB_local = pairs.body_b_local[env, p]
    bB = env * bodies_per_env + bB_local

    sh0 = rigid_contact_shape0[tid]
    b0 = int(-1)
    if sh0 >= 0:
        b0 = shape_body[sh0]
    lb0 = int(-1)
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env

    # gamma is the force on B from A; Newton stores the force on body0 (shape0's
    # body) by body1, so flip when body0 is the patch's A body.
    f = gamma
    if lb0 != bB_local:
        f = -gamma
    f = f * inv_dt

    x_C = (
        wp.transform_point(body_q[bB], body_com[bB]) + pair_p_BcmC_W[env, slot]
    )
    tau = wp.vec3(0.0, 0.0, 0.0)
    if b0 >= 0:
        com0 = wp.transform_point(body_q[b0], body_com[b0])
        tau = wp.cross(x_C - com0, f)

    out_force[tid] = wp.spatial_vector(f, tau)


# Adapted from the MuJoCo solver's world-reset kernel; see the module docstring.
@wp.kernel
def _drake_reset_worlds(
    coords_per_world: int,
    dofs_per_world: int,
    reset_joint_qd: int,
    world_mask: wp.array[wp.bool],
    default_joint_q: wp.array[wp.float32],
    default_joint_qd: wp.array[wp.float32],
    joint_q: wp.array[wp.float32],
    joint_qd: wp.array[wp.float32],
    v_warm: wp.array[wp.float32],
):
    """Reset joint state and the velocity warm-start in selected worlds.

    One thread per (world, i), where i spans the larger of the per-world
    coordinate and DOF counts. A null `world_mask` selects every world, a
    null `joint_q` keeps coordinates, and `reset_joint_qd = 0` keeps
    velocities. `v_warm` is set to the resulting `joint_qd`.
    """
    world, i = wp.tid()
    if world_mask and not world_mask[world]:
        return
    if joint_q and i < coords_per_world:
        qi = world * coords_per_world + i
        joint_q[qi] = default_joint_q[qi]
    if i < dofs_per_world:
        di = world * dofs_per_world + i
        qd = joint_qd[di]
        if reset_joint_qd != 0:
            qd = default_joint_qd[di]
            joint_qd[di] = qd
        v_warm[di] = qd


class SolverDrake(SolverBase, CouplingInterface):
    """A Drake-style rigid body dynamics solver for Newton models.

    Coupled entries accept routed forces and ADMM iteration restarts.
    Newton uses each endpoint body's mass and inertia for coupling weights.
    Proxy bodies are unsupported.

    `SolverDrake` implements Drake's lagged Irrotational Contact Fields (ICF)
    method, specialized for massively parallel GPU simulation. Each step freezes
    positions at q_n and solves a convex problem for the next-step generalized
    velocities

        v_{n+1} = argmin_v ℓ(v),

    where the convex cost ℓ accounts for rigid-body dynamics, frictional
    contact, joint limits, actuators, loop closures, and other constraints.
    Generalized positions are then advanced with semi-implicit Euler:

        q_{n+1} = q_n + h N(q_n) v_{n+1},

    where h is the time step and N(q_n) accounts for quaternion degrees of
    freedom.

    Example:

        SolverDrake.register_custom_attributes(builder)  # optional
        model = builder.finalize()
        solver = SolverDrake(model, config=DrakeParams())
        pipeline = newton.CollisionPipeline(model)
        contacts = pipeline.contacts()

        for _ in range(num_steps):
            pipeline.collide(state_0, contacts)
            solver.step(state_0, state_1, control, contacts, dt)
            state_0, state_1 = state_1, state_0
    """

    Config = DrakeParams
    """Alias for `DrakeParams`."""

    differentiable_inputs = DIFFERENTIABLE_INPUTS
    """Supported step input arrays grouped by owner."""

    @classmethod
    @override
    def register_custom_attributes(cls, builder) -> None:
        """Declare the `drake:` custom attributes on a model builder.

        These include per-shape contact materials (`drake:contact_dissipation`
        and `drake:friction_dynamic`), fixed tendons (`drake:fixed_tendon_*`),
        and hydroelastic shapes (`drake:hydroelastic_*`, read by
        `drake_warp.hydroelastic.HydroelasticPipeline`). Call this before
        adding shapes or tendons. Per-shape point-contact materials are read
        only when the solver is constructed with
        `DrakeParams(use_shape_materials=True)`.

        Args:
            builder: The Newton `ModelBuilder` to register attributes on.
        """
        register_contact_attributes(builder)
        register_tendon_attributes(builder)
        register_hydroelastic_attributes(builder)

    class ObservableKind(SolverBase.ObservableKind):
        """Newton's observable kinds plus `JOINT_EXTERNAL_F`."""

        JOINT_EXTERNAL_F = "joint_external_f"
        """External generalized force on each joint DOF."""

    @dataclass(eq=False)
    class Observables(SolverBase.Observables):
        """Newton's observable arrays plus `joint_external_f`."""

        joint_external_f: wp.array[wp.float32] | None = (
            SolverBase.Observables.field(  # noqa: RUF009
                dtype=wp.float32,
                frequency=Model.AttributeFrequency.JOINT_DOF,
            )
        )
        """Generalized force on each DOF from outside the joint [N or N·m],
        shape [joint_dof_count], averaged over the last step.

        f_ext includes gravity, Coriolis and centrifugal terms, applied body
        wrenches, and every constraint (contacts, limits, couplers, tendons,
        and loop closures), but not the DOF's own drive, joint friction, or
        passive spring:

            f_ext = (M + diag(armature)) (v − v_n) / h + diag(damping) v
                    − joint_f − γ_int / h,

        where γ_int is the impulse of the DOF's own drive, friction, and
        spring rows.
        This is the load transmitted through the joint, as used by
        load-dependent gearbox models. Kinematic and loop-closure dummy DOFs
        report zero.
        """

    SUPPORTED_OBSERVABLES = frozenset(
        {
            SolverBase.ObservableKind.BODY_QDD,
            SolverBase.ObservableKind.BODY_PARENT_F,
            SolverBase.ObservableKind.CONTACT_F,
            ObservableKind.JOINT_EXTERNAL_F,
        }
    )
    """Observables that `step` can compute.

    - `body_qdd`, `body_parent_f`: body accelerations and parent-joint
      wrenches, from a Newton-Euler pass over the solved step.
    - `contact_f`: each contact's impulse divided by h, as a spatial force
      on Newton's body0 (the body of shape0) about its COM, expressed in W.
    - `joint_external_f`: see `SolverDrake.Observables`.
    """

    def __init__(
        self,
        model: Model,
        *,
        config: DrakeParams | None = None,
    ):
        """Validate the model and allocate solver storage.

        Topology, world layout, and array identities are fixed for the
        lifetime of the solver. Other model properties are read live; see
        `notify_model_changed`.

        Args:
            model: Newton model with at least one joint DOF, on a CUDA or
                CPU device. The caller retains ownership of its arrays.
            config: Solver parameters. `None` uses `DrakeParams()`.

        Raises:
            ValueError: The model has no joint DOFs, or the configuration or
                world layout is invalid.
            TypeError: `config` is not a `DrakeParams`.
            NotImplementedError: The model uses an unsupported feature.
        """
        super().__init__(model)
        if int(model.joint_count) <= 0 or int(model.joint_dof_count) <= 0:
            raise ValueError(
                "SolverDrake requires a model with articulated joint DOFs."
            )
        if config is None:
            config = DrakeParams()
        if not isinstance(config, DrakeParams):
            raise TypeError(
                f"SolverDrake requires a DrakeParams, got "
                f"{type(config).__name__}."
            )
        check_supported_model_features(model)
        for name in PHYSICAL_PARAMETERS:
            field = getattr(config, name)
            if isinstance(field, wp.array) and field.device != model.device:
                raise ValueError(
                    f"{name} must be on the model device {model.device}."
                )
        self.config = config

        # `Dynamics` owns free motion, the Jacobian layout and the per-world
        # matrix `A`, which every constraint reads.
        self.dynamics = Dynamics(model)
        # The body-pair constraints of this model, folded into one payload and
        # one line-search function. A holonomic member reports `rows() == 0` on
        # a model without a constraint of its type and then costs no
        # launches. A new body-pair constraint type is one more entry here.
        self.body_pair_constraints = BodyPairConstraintSet(
            [
                WeldConstraint(self.dynamics, config=config),
                HingeConstraint(self.dynamics, config=config),
                BallConstraint(self.dynamics, config=config),
                UniversalConstraint(self.dynamics, config=config),
                DistanceConstraint(self.dynamics, config=config),
                ContactConstraint(self.dynamics, config=config),
            ],
            self.dynamics,
        )
        self.contact = self.body_pair_constraints["contact"]
        # The per-world contact budget the contact constraint resolved: the
        # config's number, or Newton's own per-world estimate when it is None.
        self.max_rigid_contacts = int(self.contact.max_rigid_contacts)
        self.weld = self.body_pair_constraints["weld"]
        self.hinge = self.body_pair_constraints["hinge"]
        self.ball = self.body_pair_constraints["ball"]
        self.universal = self.body_pair_constraints["universal"]
        self.distance = self.body_pair_constraints["distance"]
        self.free_motion = self.dynamics.free_motion
        self.convex_solve = DrakeConvexSolve(
            self.dynamics, self.body_pair_constraints, config=config
        )
        # The `body_qdd` / `body_parent_f` observables. Built unconditionally,
        # since a container may be allocated after construction; it owns one
        # per-body array and launches nothing unless a step asks for a reaction.
        self.body_reactions = BodyReactions(
            self.free_motion, self.dynamics.prescribed
        )
        # bool [body_count]: formulation applicability, updated only when
        # body reactions are requested; independent of solve convergence.
        self.body_reaction_supported = self.body_reactions.supported
        # The `joint_external_f` observable; launches only when requested.
        self.joint_external_force = JointExternalForce(
            self.free_motion, self.convex_solve.constraints
        )

        self._default_control = model.control(clone_variables=False)

        self.dof_count = int(model.joint_dof_count)
        self.num_envs = int(model.world_count)
        self.dof_per_env = self.dof_count // max(self.num_envs, 1)
        self.last_contacts: object | None = None
        self.last_dynamics_result: DynamicsResult | None = None
        self.last_gradient_status: wp.array | None = None
        self.last_solve_result: DrakeSolveResult | None = None
        # Result arrays are updated by graph replay; callers opt into host
        # synchronization by reading them with numpy().
        self._coupling_history = ()
        self.reset_runtime_state()

    @override
    def coupling_notify_iteration_restarts(self, enabled: bool) -> None:
        """Configure history storage for coupled iterations.

        Args:
            enabled: Whether the coupler may repeat a step from its input state.
        """
        roots = self.dynamics.prescribed
        self._coupling_anchor = None
        self._coupling_history = (
            tuple(
                (a, wp.clone(a))
                for a in (roots.prev_X_p, roots.primed, roots.motion_seen)
            )
            if enabled and roots.active
            else ()
        )

    @override
    def coupling_notify_input_state_update(
        self, state, flags, *, iteration_restart=False, dt=0.0
    ) -> None:
        """Synchronize solver history with the coupled input state.

        Args:
            state: Input state supplied by the coupler.
            flags: Newton state fields the coupler updated.
            iteration_restart: Whether the coupler restored its input state.
            dt: Time step [s], or zero during reset.
        """
        if iteration_restart and dt > 0.0 and self._coupling_history:
            self.dynamics.prescribed.recorded_anchor = self._coupling_anchor
            for live, saved in self._coupling_history:
                wp.copy(live, saved)
        if iteration_restart or int(flags) & int(StateFlags.JOINT_QD):
            wp.copy(self.convex_solve.v_flat, state.joint_qd)

    def reset_runtime_state(self) -> None:
        """Restore the solver's history to its just-constructed state.

        Sets the velocity warm start to `model.joint_qd`, clears the
        prescribed-root pose history, and drops references to previous
        results. No `State` is modified; use `reset` to reseed from a state.
        Call this after graph capture so that the steps run during capture
        do not affect the first replay.
        """
        self._coupling_anchor = None
        self.last_contacts = None
        self.last_dynamics_result = None
        self.last_gradient_status = None
        self.last_solve_result = None
        wp.copy(dest=self.convex_solve.v_flat, src=self.model.joint_qd)
        self.dynamics.reset_prescribed_motion()

    @override
    def reset(
        self,
        state: State,
        world_mask: wp.array | None = None,
        flags: StateFlags | int | None = None,
    ) -> None:
        """Reset joint state in selected worlds and reseed solver history.

        In each selected world, the joint fields chosen by `flags` are
        restored from the model defaults, the velocity warm start is set to
        the resulting `joint_qd`, and the prescribed-root pose history is
        cleared. Body kinematics are not updated; call `newton.eval_fk`
        before generating contacts.

        After writing a state externally, call
        `reset(state, flags=StateFlags.NONE)` before the next step so the
        stale warm start is discarded.

        Args:
            state: State whose `joint_q` and `joint_qd` may be reset.
            world_mask: Boolean device array of shape [world_count + 1].
                True selects a world; the last (global-world) entry is
                ignored. `None` selects every world.
            flags: `StateFlags.JOINT_Q` and/or `StateFlags.JOINT_QD` to
                restore from the model defaults. `None` means
                `StateFlags.ALL`, and `StateFlags.NONE` only reseeds solver
                history. Other flags are ignored.

        Raises:
            ValueError: `state` is `None` or `world_mask` has the wrong
                shape.
            TypeError: `world_mask` has an incompatible dtype.
        """
        if state is None:
            raise ValueError("'state' argument is required.")
        world_mask = self._normalize_reset_world_mask(world_mask)
        self.dynamics.reset_prescribed_motion(world_mask)

        model = self.model
        flags_value = int(StateFlags.ALL if flags is None else flags)
        joint_q = (
            state.joint_q if flags_value & int(StateFlags.JOINT_Q) else None
        )
        # The velocity is read whether or not it is reset, since the warm start
        # is re-seeded from it. A state without one uses the model defaults and
        # nothing is written back.
        joint_qd = state.joint_qd
        reset_qd = joint_qd is not None and bool(
            flags_value & int(StateFlags.JOINT_QD)
        )
        if joint_qd is None:
            joint_qd = model.joint_qd

        coords_per_world = int(model.joint_coord_count) // max(self.num_envs, 1)
        # One thread per (world, i) over the wider of the two per-world blocks.
        width = max(
            coords_per_world if joint_q is not None else 0, self.dof_per_env
        )
        wp.launch(
            _drake_reset_worlds,
            dim=(self.num_envs, width),
            inputs=[
                coords_per_world,
                self.dof_per_env,
                int(reset_qd),
                world_mask,
                model.joint_q,
                model.joint_qd,
                joint_q,
                joint_qd,
                self.convex_solve.v_flat,
            ],
            device=model.device,
        )

    @override
    def step(
        self,
        state_in: State,
        state_out: State,
        control: Control | None,
        contacts: Contacts | None,
        dt: float | wp.array,
        *,
        observables: SolverBase.Observables | None = None,
    ) -> None:
        """Advance the simulation by one time step.

        Solves for v_{n+1}, warm-started from the previous step's solution,
        then integrates q_{n+1} = q_n + h N(q_n) v_{n+1} and updates body
        poses and velocities. A failed solve does not raise; see
        `last_solve_result.ls_status`.

        On a Warp tape the backward pass differentiates the stationarity
        residual at the accepted velocity, holding contact identities fixed.
        Real-valued fields of supplied contacts can receive gradients.
        `differentiable_inputs` lists the supported input fields.
        After a recorded step, `last_gradient_status` holds an array of
        `GradientStatus` codes, one per world, updated by each backward pass.
        An unrecorded step sets the attribute to `None`.

        Args:
            state_in: State at step n: joint coordinates, velocities, and
                applied body forces.
            state_out: State to write step n + 1 to. Recorded steps require
                distinct input and output arrays. Forward-only steps may alias.
                Applied forces are not cleared.
            control: Joint targets, feedforward joint forces, and
                `control.drake` tendon targets. `None` uses the model's
                default control.
            contacts: Contacts generated at `state_in`. `None` disables
                contact for this step.
            dt: Positive finite time step h [s]. A host scalar is checked
                and is constant during capture. A float32 Warp array of shape
                (1,) on the model device can receive gradients. Its value is
                read on the device, never checked, so the caller must keep it
                positive and finite.
            observables: Optional container from `observables()` selecting
                quantities to compute. A requested `contact_f` is indexed
                like the `contacts` passed here, whose capacity must not
                exceed the one it was allocated for. Requested `body_qdd` and
                `body_parent_f` are also copied to the corresponding
                deprecated `state_out` attributes, if allocated. They are
                NaN where `body_reaction_supported` is False.

        Raises:
            ValueError: `dt` or an observable request is invalid, or a recorded
                step aliases the input and output states.
            NotImplementedError: Contacts use body-pair contact reduction.
        """
        self._validate_dt(dt)
        outer = active_tape()
        if outer is None:
            self._step(state_in, state_out, control, contacts, dt, observables)
            self.dynamics.prescribed.record_anchor(None)
            return
        outputs = gradient_outputs(state_out, observables, contacts)
        if not outputs:
            with use_tape(None):
                self._step(
                    state_in, state_out, control, contacts, dt, observables
                )
            self.dynamics.prescribed.record_anchor(outer)
            return
        control = self._default_control if control is None else control
        trace = StepTrace(
            self,
            state_in=state_in,
            state_out=state_out,
            control=control,
            contacts=contacts,
            dt=dt,
            observables=observables,
            outputs=outputs,
            outer=outer,
        )
        with (
            use_tape(trace),
            self.dynamics.recording_workspace(
                trace,
                reactions=trace.computes_reactions,
                jacobian=not trace.no_pairs or trace.has_forces,
            ),
        ):
            self._step(
                state_in, state_out, control, contacts, dt, observables, trace
            )
            trace.finish(outer)
        self.dynamics.prescribed.record_anchor(outer)
        self.last_gradient_status = trace.adjoint.status

    def _validate_dt(self, dt):
        if isinstance(dt, wp.array):
            if (
                dt.shape != (1,)
                or dt.dtype != wp.float32
                or dt.device != self.model.device
            ):
                raise ValueError(
                    "dt must be a (1,) float32 array on the model device."
                )
            return
        require_finite_float32(dt, "dt")
        if dt <= 0.0:
            raise ValueError(
                f"dt must be a finite positive real number [s], got {dt!r}."
            )

    def _step(
        self,
        state_in,
        state_out,
        control,
        contacts,
        dt,
        observables,
        trace=None,
    ):
        dt = scalar_input(dt)
        self.validate_observables(observables, contacts)
        check_supported_contacts(contacts)
        body_qdd = self._observable_or_state_array(
            observables, state_out, SolverBase.ObservableKind.BODY_QDD
        )
        body_parent_f = self._observable_or_state_array(
            observables, state_out, SolverBase.ObservableKind.BODY_PARENT_F
        )

        if control is None:
            control = self._default_control
        self.last_contacts = contacts
        target_q, target_qd = resolve_joint_targets(control)

        if self._coupling_history:
            self._coupling_anchor = self.dynamics.prescribed.recorded_anchor
            for live, saved in self._coupling_history:
                wp.copy(saved, live)
        self.dynamics.compute(state_in, control, dt)
        self.body_pair_constraints.build(
            BodyPairBuildContext(contacts=contacts, dt=dt)
        )
        dyn_result = self.dynamics.result(
            differentiate_anchor=trace is not None
            and self.model.joint_X_p.requires_grad
        )

        solve_result = self.convex_solve.solve(
            dyn_result,
            self.dynamics.r,
            dt,
            state=state_in,
            joint_target_q=target_q,
            joint_target_vel=target_qd,
            joint_act=getattr(control, "joint_act", None),
            tendon_target_pos=getattr(
                getattr(control, "drake", None), "fixed_tendon_target_pos", None
            ),
            tendon_target_vel=getattr(
                getattr(control, "drake", None), "fixed_tendon_target_vel", None
            ),
        )

        # Must run before `forward_kinematics`, which reuses `joint_S_s` /
        # `body_a_s` as scratch; the Newton-Euler recursion reads both.
        self.body_reactions.compute(
            body_qdd,
            body_parent_f,
            self.body_pair_constraints.slots,
            solve_result,
            dt,
        )
        self._mirror_state_attribute(state_out, "body_qdd", body_qdd)
        self._mirror_state_attribute(state_out, "body_parent_f", body_parent_f)
        if observables is not None and observables.is_requested(
            self.ObservableKind.JOINT_EXTERNAL_F
        ):
            self.joint_external_force.compute(
                observables.joint_external_f,
                dyn_result,
                solve_result,
                dt,
            )

        integrate_positions(
            self.model,
            state_in,
            state_out,
            solve_result.v_flat,
            self.free_motion.dof_kinematic,
            dt,
        )
        if trace is not None:
            trace.before_fk()
        # `body_qd` from forward kinematics is `J v`; a fixed base animated
        # through `joint_X_p` moves too, and its velocity is reported as well.
        # A recorded step adds out of place: the add's adjoint reads the
        # velocity from forward kinematics.
        body_qd = state_out.body_qd
        if trace is not None and self.dynamics.prescribed.active:
            body_qd = self.dynamics.fk_body_velocity
        self.free_motion.forward_kinematics(
            state_out, body_velocity=body_qd, trace=trace
        )
        self.dynamics.add_prescribed_velocity(body_qd, out=state_out.body_qd)

        self.last_gradient_status = None
        self.last_dynamics_result = dyn_result
        self.last_solve_result = solve_result

        if observables is not None and observables.is_requested(
            SolverBase.ObservableKind.CONTACT_F
        ):
            self._write_contact_forces(observables.contact_f, contacts, dt)
            legacy_force = getattr(contacts, "force", None)
            if (
                legacy_force is not None
                and legacy_force.ptr != observables.contact_f.ptr
            ):
                copy_array(
                    legacy_force, observables.contact_f, count=legacy_force.size
                )

    @staticmethod
    def _observable_or_state_array(
        observables: SolverBase.Observables | None, state_out: State, kind: str
    ) -> wp.array | None:
        """Return the requested observable array, else the deprecated state
        attribute of the same name, else `None`."""
        if observables is not None and observables.is_requested(kind):
            return getattr(observables, kind)
        # An extended attribute may be absent rather than None on a state built
        # before it was requested.
        return getattr(state_out, kind, None)

    @staticmethod
    def _mirror_state_attribute(
        state_out: State, name: str, source: wp.array | None
    ) -> None:
        """Copy an observable to the state's deprecated attribute, if any."""
        destination = getattr(state_out, name, None)
        if (
            source is not None
            and destination is not None
            and destination.ptr != source.ptr
        ):
            copy_array(destination, source)

    @override
    def notify_model_changed(self, flags: int) -> None:
        """Validate in-place model edits and refresh derived solver data.

        Most model values (mass, inertia, COM, gravity, armature, damping,
        friction, gains, coefficients, and joint anchors) are read from the
        model arrays every step, so their flags only validate. Edits must
        keep each array's identity; replacing an array, or changing
        topology, world layout, or collision filtering, requires a new
        solver.

        - `JOINT_PROPERTIES`, `CONSTRAINT_PROPERTIES`, `MODEL_PROPERTIES`:
          validate the supported model features.
        - `SHAPE_PROPERTIES`: validate per-shape contact materials.
        - `TENDON_PROPERTIES`: validate the `drake:` fixed tendons.
        - `JOINT_REFERENCE_POSE_PROPERTIES`: validate the spring rest
          coordinates `joint_rest_q`.
        - `JOINT_DOF_PROPERTIES`, `JOINT_DOF_FORCE_PROPERTIES`,
          `ACTUATOR_PROPERTIES`, `CONSTRAINT_PROPERTIES`: validate drives,
          joint friction and springs, position and velocity limits, mimics,
          and tendons, as construction does, then refresh which DOF
          constraints are active.
        - `BODY_PROPERTIES`: validate kinematic body roles, then refresh the
          DOF masks, Jacobian columns, contact roles, and root pose history.

        All validation completes before any solver data is changed. During
        graph capture, validation is skipped because it reads arrays to the
        host, and flags that refresh solver data raise.

        A changing root `joint_X_p` is treated as prescribed motion. Call
        `reset` after teleporting a root so that the jump is not read as a
        velocity.

        Args:
            flags: Bitwise combination of Newton `ModelFlags`.

        Raises:
            RuntimeError: A DOF or body flag is notified during graph
                capture.
            ValueError: Drive parameters or contact materials are invalid.
            NotImplementedError: The edit introduces an unsupported feature,
                such as a kinematic body on a dynamic tree, joint friction
                or stiffness on a FREE, BALL, DISTANCE, or loop-closing
                joint, or a position or velocity limit on a FREE, BALL, or
                tree DISTANCE joint.
        """
        flags = int(flags)
        if wp.get_device(self.model.device).is_capturing:
            # Validation reads model arrays to the host, which capture
            # forbids. Live arrays need no refresh, so skipping validation
            # is safe; a host-side refresh is not.
            if flags & _HOST_REFRESH_FLAGS:
                raise RuntimeError(
                    "SolverDrake.notify_model_changed: DOF, actuator, "
                    "constraint, and body property changes refresh solver "
                    "data on the host; notify them outside graph capture."
                )
            return
        if flags & _MODEL_FEATURE_FLAGS:
            check_supported_model_features(self.model)
        if flags & int(ModelFlags.SHAPE_PROPERTIES):
            resolve_shape_materials(self.model, self.config.use_shape_materials)
        if flags & int(ModelFlags.BODY_PROPERTIES):
            check_supported_body_properties(self.model)
        if flags & _TENDON_FLAGS:
            check_supported_tendons(self.model)
        if flags & _REST_POSE_FLAGS:
            check_supported_drive_parameters(self.model)
        if flags & _DOF_GATE_FLAGS:
            check_supported_constraints(self.model)
            self.convex_solve.refresh_dof_constraint_gates()
        if flags & int(ModelFlags.BODY_PROPERTIES):
            # Order matters: the patch roles read the refreshed constraint
            # view `dynamics.body_cols`.
            self.dynamics.refresh_kinematic_bodies()
            self.contact.refresh_kinematic_bodies()

    def _write_contact_forces(
        self, force: wp.array, contacts: Contacts, dt
    ) -> None:
        """Write the last step's contact forces to `force`, indexed like
        `contacts`. Contacts the solver did not retain get zero."""
        pr = self.contact.data
        sr = self.last_solve_result
        shape0 = getattr(contacts, "rigid_contact_shape0", None)
        force.zero_()
        if shape0 is None or sr is None or sr.pair_gamma_W is None:
            return
        wp.launch(
            _drake_writeback_contact_forces,
            dim=(self.num_envs, self.max_rigid_contacts),
            inputs=[
                int(self.contact.bodies_per_env),
                dt,
                pr.env_pair_total,
                pr.pair_source_contact,
                pr.pair_patch,
                pr.pair_p_BcmC_W,
                sr.pair_gamma_W,
                self.body_pair_constraints.slots,
                self.free_motion.body_q,
                self.model.body_com,
                self.model.shape_body,
                shape0,
                force,
            ],
            device=self.model.device,
        )


__all__ = ["SolverDrake"]

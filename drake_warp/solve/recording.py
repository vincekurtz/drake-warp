"""Timestep-owned Warp adjoints for preprocessing, stationarity, and readout.

A recorded step retains one version of each array read by its reverse kernels.
Newton and the line search run with recording suspended. Articulation sweeps
reverse each tree in dependency order, synchronizing siblings between levels.
"""

from contextlib import contextmanager
from functools import lru_cache
from types import MappingProxyType
from typing import Any

import warp as wp

from drake_warp._warp_internal import (
    is_float32_based,
    new_struct,
    struct_fields,
    use_tape,
)
from drake_warp.math.tape import RecordingTape
from drake_warp.params import PHYSICAL_PARAMETERS
from drake_warp.solve.adjoint import VelocityAdjoint
from drake_warp.solve.snapshots import Extent, flush_snapshots

wp.set_module_options({"enable_backward": False})


@wp.kernel(enable_backward=False)
def _accumulate(src: wp.array[Any], dst: wp.array[Any]):
    i = wp.tid()
    dst[i] += src[i]


@wp.kernel(enable_backward=False)
def _check_force_seed(seed: wp.array[float], present: wp.array[int]):
    if seed[wp.tid()] != 0.0:
        wp.atomic_max(present, 0, 1)


@wp.kernel
def _reject_unsupported(
    supported: wp.array[bool],
    seed: wp.array[wp.spatial_vector],
    bodies_per_world: int,
    invalid: wp.array[int],
):
    body = wp.tid()
    if not supported[body]:
        for i in range(6):
            if seed[body][i] != 0.0:
                wp.atomic_max(invalid, body // bodies_per_world, 1)


@wp.kernel
def _kinematic_velocity(
    kin: wp.array[int], seed: wp.array[float], dst: wp.array[float]
):
    i = wp.tid()
    if kin[i]:
        dst[i] += seed[i]


def _array_key(a):
    # Contiguous reshapes share the same logical element order. A strided
    # view can visit different elements at the same address and size.
    layout = None if a.is_contiguous else (a.shape, a.strides)
    grad = a.grad
    grad_layout = None if grad is None or grad.is_contiguous else grad.strides
    return (
        a.ptr,
        a.dtype,
        a.size,
        layout,
        grad.ptr if grad is not None else 0,
        grad_layout,
    )


DIFFERENTIABLE_INPUTS = MappingProxyType(
    {
        "config": PHYSICAL_PARAMETERS,
        "step": ("dt",),
        "state_in": ("joint_q", "joint_qd", "body_f"),
        "contacts": (
            "rigid_contact_point0",
            "rigid_contact_point1",
            "rigid_contact_normal",
            "rigid_contact_margin0",
            "rigid_contact_margin1",
            "rigid_contact_stiffness",
            "rigid_contact_dissipation",
        ),
        "control": (
            "joint_f",
            "joint_target_q",
            "joint_target_qd",
            "joint_act",
        ),
        "control.drake": ("fixed_tendon_target_pos", "fixed_tendon_target_vel"),
        "model": (
            "joint_axis",
            "joint_X_p",
            "joint_X_c",
            "body_mass",
            "body_com",
            "body_inertia",
            "gravity",
            "joint_armature",
            "joint_damping",
            "joint_target_ke",
            "joint_target_kd",
            "joint_stiffness",
            "joint_rest_q",
            "joint_friction",
            "joint_limit_lower",
            "joint_limit_upper",
            "joint_velocity_limit",
            "joint_effort_limit",
            "joint_mimic_coeffs",
            "shape_material_mu",
            "shape_material_ke",
        ),
        "model.mujoco": ("gravcomp",),
        "model.drake": (
            "contact_dissipation",
            "friction_dynamic",
            "fixed_tendon_joint_coef",
            "fixed_tendon_effort_limit",
            "fixed_tendon_damping",
            "fixed_tendon_target_ke",
            "fixed_tendon_target_kd",
        ),
    }
)


# Output fields written by a step's motion, and the reaction readouts that
# may also appear on `state_out`.
MOTION_FIELDS = ("joint_q", "joint_qd", "body_q", "body_qd", "body_f")
REACTION_FIELDS = ("body_parent_f", "body_qdd")


def _fields(obj, *names, require_grad=True):
    for name in names:
        a = getattr(obj, name, None)
        if (
            isinstance(a, wp.array)
            and a.size
            and (a.requires_grad or not require_grad)
        ):
            yield a


def gradient_outputs(state, observables, contacts):
    """Return the distinct gradient-bearing output arrays."""
    arrays = list(_fields(state, *MOTION_FIELDS, *REACTION_FIELDS))
    arrays.extend(
        _fields(observables, "contact_f", "joint_external_f", *REACTION_FIELDS)
    )
    if getattr(observables, "contact_f", None) is not None:
        arrays.extend(_fields(contacts, "force"))
    return list({a.ptr: a for a in arrays}.values())


@lru_cache(maxsize=32)
def _gradient_layout(specs):
    """Return aligned byte offsets for a sequence of typed arrays."""
    total = 0
    layout = []
    for i, (dtype, size) in enumerate(specs):
        if is_float32_based(dtype):
            layout.append((i, total))
            total += (size * wp.types.type_size_in_bytes(dtype) + 15) // 16 * 16
    return layout, total


class StepTrace(RecordingTape):
    """Record only kernels that participate in the timestep pullback."""

    def __init__(
        self,
        solver,
        *,
        state_in,
        state_out,
        control,
        contacts,
        dt,
        observables,
        outputs,
        outer,
    ):
        """Prepare to record one step whose `outputs` carry gradients.

        Raises:
            ValueError: The input and output states share storage.
        """
        super().__init__()
        input_ptrs = {
            a.ptr for a in _fields(state_in, *MOTION_FIELDS, require_grad=False)
        }
        if any(
            a.ptr in input_ptrs
            for a in _fields(state_out, *MOTION_FIELDS, require_grad=False)
        ):
            raise ValueError(
                "A recorded step requires distinct input and output states."
            )
        self.solver = solver
        self.values = {}
        self.reverse_kernels = {}
        self.omitted_kernels = set()
        self.owned = []
        self.snapshot_bytes = 0
        # Size the snapshot arena from the largest earlier recorded step. Each
        # live tape owns its arena; snapshots past its end allocate their own.
        capacity = solver.convex_solve.snapshot_capacity
        self.snapshot_storage = (
            wp.empty(capacity, dtype=wp.uint8, device=solver.model.device)
            if capacity
            else None
        )
        self.pending = []
        self.sources = []
        self.views = []
        self.structs = []
        self.dt = dt
        owners = {
            "step": self,
            "config": solver.config,
            "state_in": state_in,
            "contacts": contacts,
            "control": control,
            "control.drake": getattr(control, "drake", None),
            "model": solver.model,
            "model.mujoco": getattr(solver.model, "mujoco", None),
            "model.drake": getattr(solver.model, "drake", None),
        }
        self.inputs = [
            a
            for owner, fields in DIFFERENTIABLE_INPUTS.items()
            for a in _fields(owners[owner], *fields)
        ]
        # Prescribed-root motion differences against the previous recorded
        # step's anchor, whose gradient flows to that step's model input.
        self.previous_anchor = solver.dynamics.prescribed.previous_anchor(outer)
        if self.previous_anchor is not None:
            self.inputs.append(self.previous_anchor)
        self.outputs = outputs
        self.reactions = [
            *_fields(state_out, *REACTION_FIELDS),
            *_fields(observables, *REACTION_FIELDS),
        ]
        self.computes_reactions = any(
            getattr(obj, name, None) is not None
            for obj in (state_out, observables)
            for name in REACTION_FIELDS
        )
        motion_outputs = set(_fields(state_out, *MOTION_FIELDS))
        self.force_outputs = [a for a in outputs if a not in motion_outputs]
        self.has_forces = bool(self.force_outputs)
        self.input_velocity = state_in.joint_qd
        self.no_pairs = solver.contact.slot_base == 0 and contacts is None
        solve = solver.convex_solve
        self.adjoint_workspace = solve.adjoint_workspace(
            outer, 0 if self.no_pairs else solve.num_slots
        )

    def omit(self, *kernels):
        """Do not record `kernels`: their outputs carry no derivative."""
        self.omitted_kernels.update(kernels)

    def record_with(self, kernel, record):
        """Record `kernel` through `record` instead of as one launch.

        `record(record_launch, kernel, dim, max_blocks, inputs, device)`
        records the launches whose adjoints replace the kernel's.
        """
        self.reverse_kernels[kernel] = record

    def borrow(self, *arrays):
        """Let reverse kernels read `arrays` in place, without a snapshot.

        Only for arrays the step never overwrites.
        """
        for a in arrays:
            self.values[_array_key(a)] = a

    def new_version(self, *arrays):
        """Forget earlier snapshots of `arrays`, which are being rewritten."""
        for a in arrays:
            self.values.pop(_array_key(a), None)

    @contextmanager
    def private_workspace(self, owner, names):
        """Give overwritten buffers timestep-owned primals and cotangents."""
        previous = {}
        try:
            for name in names:
                original = getattr(owner, name)
                a = wp.empty_like(original, requires_grad=False)
                previous[name] = original
                setattr(owner, name, a)
                self.values[_array_key(a)] = a
                self.owned.append(a)
            yield
        finally:
            for name, original in previous.items():
                setattr(owner, name, original)

    def record_launch(
        self, kernel, dim, max_blocks, inputs, outputs, device, *args, **kwargs
    ):
        if kernel in self.omitted_kernels:
            return
        if kernel in self.reverse_kernels:
            self.reverse_kernels[kernel](
                super().record_launch, kernel, dim, max_blocks, inputs, device
            )
        elif kernel.options.get("enable_backward") is True:
            super().record_launch(
                kernel,
                dim,
                max_blocks,
                inputs,
                outputs,
                device,
                *args,
                **kwargs,
            )

    def snapshot(self, value):
        """Save a primal value before the solver reuses its storage."""
        nbytes = value.size * wp.types.type_size_in_bytes(value.dtype)
        # Every contiguous CUDA snapshot goes into the step's arena and is
        # copied by the batched kernel.
        if value.device.is_cuda and value.is_contiguous:
            offset = self.snapshot_bytes
            self.snapshot_bytes += (nbytes + 15) // 16 * 16
            if (
                self.snapshot_storage is not None
                and self.snapshot_bytes <= self.snapshot_storage.size
            ):
                a = wp.array(
                    ptr=self.snapshot_storage.ptr + offset,
                    dtype=value.dtype,
                    shape=value.shape,
                    device=value.device,
                )
            else:
                a = wp.empty_like(value, requires_grad=False)
            # The batched kernel receives addresses, so retain the owners.
            self.sources.append(value)
            extent = self.snapshot_extents.get((value.ptr, tuple(value.shape)))
            if extent is not None:
                counts, length, per_row = extent
                if counts is not None:
                    self.sources.append(counts)
                extent = Extent(counts, length, per_row)
            self.pending.append((value, a, extent))
            return a
        return wp.clone(value, requires_grad=False)

    def saved(self, value):
        """Return the value a reverse kernel reads in place of `value`.

        Arrays map to their borrowed array or one snapshot per version,
        reshaped to `value`'s shape. Structs map field by field. Other
        values pass through.
        """
        if isinstance(value, wp.array):
            if not value.ptr or not value.size:
                return value
            key = _array_key(value)
            if key not in self.values:
                a = self.snapshot(value)
                self.values[key] = a
                self.owned.append(a)
            a = self.values[key]
            if a.shape == value.shape:
                return a
            view = a.reshape(value.shape)
            self.views.append((a, view))
            return view
        if wp.types.is_struct(value):
            result = new_struct(value)
            for name in struct_fields(value):
                setattr(result, name, self.saved(getattr(value, name)))
            self.structs.append(result)
            return result
        return value

    def finish_phase(self):
        with use_tape(None):
            tape = wp.Tape()
            for kernel, dim, blocks, inputs, outputs, *rest in self.launches:
                tape.record_launch(
                    kernel,
                    dim,
                    blocks,
                    [self.saved(v) for v in inputs],
                    [self.saved(v) for v in outputs],
                    *rest,
                )
            flush_snapshots(self.pending)
            self.launches.clear()
            return tape

    def record_solution(self, solve, dyn, dt):
        # The accepted velocity is an independent variable in F(v,x).
        self.preparation = self.finish_phase()
        self.record_stationarity(solve, dyn, dt)
        self.evaluation = self.finish_phase()
        with use_tape(None):
            self.adjoint = VelocityAdjoint(solve, dyn, self)
            self.v = self.saved(solve.v_env)
            self.residual = self.saved(solve.grad)
            self.qd = self.saved(self.input_velocity)
            if self.has_forces:
                self.eval_outputs = [
                    self.saved(a)
                    for a in (
                        solve.V_WBcm_W,
                        *solve.pool.values(),
                        solve.contact.pair_gamma_W,
                        solve.constraints.row_hessian,
                        solve.constraint_impulse,
                        solve.dof_impulse,
                        solve.dof_hdiag,
                        solve.grad,
                        solve.momentum_terms,
                        solve.dof_cost_terms,
                    )
                    if a is not None
                ]
            flush_snapshots(self.pending)

    def record_stationarity(self, solve, dyn, dt):
        if self.no_pairs and not self.has_forces:
            # Every world's final Newton evaluation already assembled F(v,x).
            # Without body pairs F uses v directly; no incrementally updated
            # body velocity or contact curvature needs to be reconstructed.
            solve._assemble_stationarity(
                dyn, dt, solve._ones_envs, record_only=self
            )
        else:
            solve._eval_stationarity(dyn, dt, solve._ones_envs)

    def before_fk(self):
        self.readout = self.finish_phase()
        with use_tape(None):
            self.supported = (
                self.saved(self.solver.body_reaction_supported)
                if self.reactions
                else None
            )
            flush_snapshots(self.pending)

    def finish(self, outer):
        self.motion = self.finish_phase()
        with use_tape(None):
            self.in_grads = [
                (a, self.saved(a))
                for a in {_array_key(v): v for v in self.inputs}.values()
            ]
            self.out_grads = [(a, self.saved(a)) for a in self.outputs]
            flush_snapshots(self.pending)
        # Pack all private cotangents into one allocation and one device clear.
        # Typed views keep 16-byte alignment even between scalar and vec arrays.
        solve = self.solver.convex_solve
        solve.snapshot_capacity = max(
            solve.snapshot_capacity, self.snapshot_bytes
        )
        layout, nbytes = _gradient_layout(
            tuple((a.dtype, a.size) for a in self.owned)
        )
        self.gradient_storage = wp.empty(
            nbytes // 4, dtype=float, device=self.v.device
        )
        for index, offset in layout:
            a = self.owned[index]
            a.grad = wp.array(
                ptr=self.gradient_storage.ptr + offset,
                dtype=a.dtype,
                shape=a.shape,
                device=a.device,
            )
        for a, view in self.views:
            if a.grad is not None:
                view.grad = a.grad.reshape(view.shape)
        # Warp structs embed array descriptors by value. Refresh the nested
        # descriptors, leaves first, now that their gradient pointers exist.
        for record in self.structs:
            for field in struct_fields(record):
                setattr(record, field, getattr(record, field))
        # The caller may attach a new output .grad before backward. Seed
        # detection reads the private cotangents that receive its contents.
        self.force_seeds = [
            self.saved(a).grad.view(wp.float32).flatten()
            for a in self.force_outputs
        ]
        self.reaction_seeds = [self.saved(a).grad for a in self.reactions]
        outer.record_func(self.backward, list(set(self.inputs + self.outputs)))

    def propagate_kinematic(self):
        wp.launch(
            _kinematic_velocity,
            dim=self.v.size,
            inputs=[self.adjoint.kin, self.v.grad.flatten(), self.qd.grad],
            device=self.v.device,
        )

    def propagate_forces(self):
        self.evaluation.backward()
        for a in self.eval_outputs:
            if a.grad is not None:
                a.grad.zero_()

    def backward(self):
        self.gradient_storage.zero_()
        for a, snapshot in self.out_grads:
            wp.copy(snapshot.grad, a.grad)
            if not a.retain_grad:
                a.grad.zero_()
        self.adjoint_workspace.invalid_reaction.zero_()
        for seed in self.reaction_seeds:
            wp.launch(
                _reject_unsupported,
                dim=seed.size,
                inputs=[
                    self.supported,
                    seed,
                    self.solver.contact.bodies_per_env,
                    self.adjoint_workspace.invalid_reaction,
                ],
                device=seed.device,
            )
        conditional = self.has_forces and (
            self.v.device.is_cpu or self.v.device.is_capturing
        )
        if conditional:
            present = self.adjoint_workspace.force_seeded
            present.zero_()
            for seed in self.force_seeds:
                wp.launch(
                    _check_force_seed,
                    seed.size,
                    inputs=[seed, present],
                    device=seed.device,
                )
        self.motion.backward()
        self.readout.backward()
        if conditional:
            wp.capture_if(present, self.propagate_forces)
        elif self.has_forces:
            self.propagate_forces()
        self.propagate_kinematic()
        self.adjoint.backward(self.v.grad, self.residual.grad)
        self.v.grad.zero_()
        self.evaluation.backward()
        self.propagate_kinematic()
        self.preparation.backward()
        for a, snapshot in self.in_grads:
            wp.launch(
                _accumulate,
                dim=a.size,
                inputs=[snapshot.grad, a.grad],
                device=a.device,
            )

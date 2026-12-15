"""`ContactConstraint`: builds contact patches each step and evaluates them.

Notation is defined in `contact/__init__.py` and `patches/__init__.py`.
"""

import warp as wp

from drake_warp.constraints.base import BodyPairConstraint
from drake_warp.constraints.contact.data import ContactData
from drake_warp.constraints.contact.kernels import (
    eval_patch_quantities,
    pair_trial_terms,
)
from drake_warp.constraints.contact.material import (
    infer_contact_mu_fallback,
    resolve_contact_shape_mu,
    resolve_shape_materials,
)
from drake_warp.constraints.contact.patches.kernels import (
    drake_assign_patch_slots,
    drake_assign_patch_slots_tiled,
    drake_compute_patch_segments,
    drake_count_pairs_per_patch,
    drake_finalize_pairs,
    drake_finalize_patches,
    drake_mark_active_pairs,
    drake_mark_patch_runs,
    drake_pair_sort_keys,
    make_drake_scatter_pairs_kernel,
    mark_active_patch_slots,
)
from drake_warp.constraints.contact.patches.table import (
    build_patch_table,
    refresh_patch_roles,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.intake.field_readers import rigid_contacts_per_world
from drake_warp.math.arrays import zero_many
from drake_warp.math.scalar import scalar_input
from drake_warp.math.tape import recording
from drake_warp.params import DrakeParams

wp.set_module_options({"enable_backward": False})


class ContactConstraint(BodyPairConstraint):
    """The contact potential: one body-pair constraint per patch.

    All contacts reported between the same two bodies form one patch, a
    constraint on V_ABcm_W with a 6x6 Hessian. Contact reads a
    `newton.Contacts` each step and never runs collision detection.

    Args:
        dynamics: The solver's `Dynamics`, for the model, layout, body poses,
            and input velocities.
        config: Solver parameters; contact reads the contact-law settings and
            `max_rigid_contacts`.

    Raises:
        TypeError: If `config` is not a `DrakeParams`.
        ValueError: If the per-env contact budget is not positive, or a
            per-shape material is invalid.
        NotImplementedError: If environments are not identical replicas.
    """

    field = "contact"
    Data = ContactData
    # Contact's live slots vary with the contact set, so it compacts them into
    # the front of its range and `BodyPairConstraintSet` places it last.
    ALWAYS_ACTIVE = False

    def __init__(
        self,
        dynamics,
        *,
        # No default: `DrakeParams` is the single definition of every
        # solver default, including the contact budget `max_rigid_contacts`.
        config: DrakeParams,
    ):
        if not isinstance(config, DrakeParams):
            raise TypeError(
                "ContactConstraint requires a DrakeParams, got "
                f"{type(config).__name__}."
            )

        # `Dynamics` owns free motion, the per-body Jacobian layout and the
        # per-env matrix A; contact reads them and reports which bodies need a
        # Jacobian through `assemble_jacobian`.
        self.dynamics = dynamics
        model = dynamics.model
        self.model = model
        self.device = dynamics.device
        self.free_motion = dynamics.free_motion

        self.layout = dynamics.layout
        self.dof_count = self.layout.dof_count
        self.body_count = self.layout.body_count
        self.num_envs = self.layout.num_envs
        self.dof_per_env = self.layout.dof_per_env
        self.bodies_per_env = self.layout.bodies_per_env
        # Per-world contact budget: the config's number, else Newton's estimate
        # of the busiest world's share of the model's contact capacity. See
        # `DrakeParams.max_rigid_contacts`.
        if config.max_rigid_contacts is None:
            self.max_rigid_contacts = rigid_contacts_per_world(model)
        else:
            self.max_rigid_contacts = int(config.max_rigid_contacts)
        if self.max_rigid_contacts <= 0:
            raise ValueError("max_rigid_contacts must be positive.")
        self.max_contacts = self.max_rigid_contacts * self.num_envs
        # At most one patch is needed per retained contact. Per-world inputs
        # can exceed this budget; requested/dropped counts report that loss.
        self.patch_capacity = self.max_rigid_contacts

        self.config = config
        # Fallback mu resolved against this model: its smallest positive
        # per-shape mu, else `contact_friction_fallback`.
        self.resolved_friction = infer_contact_mu_fallback(
            model, config.contact_friction_fallback
        )

        self.contact_shape_mu = resolve_contact_shape_mu(model)
        (
            self.contact_shape_ke,
            self.contact_shape_dissipation,
            self.contact_shape_mu_dynamic,
        ) = resolve_shape_materials(model, config.use_shape_materials)

        self._build_patch_table()

    # -- Init-time construction ------------------------------------------

    def _build_patch_table(self) -> None:
        table = build_patch_table(
            self.model,
            self.device,
            self.num_envs,
            self.bodies_per_env,
            self.dynamics.body_cols,
            self.dynamics.velocity_cols,
            int(self.patch_capacity),
        )
        self._patch_table = table
        self.num_pairs = table.num_pairs
        self.num_patches = table.num_patches
        self.patch_table_dim = table.patch_table_dim
        self.body_pair_to_pair_id = table.body_pair_to_pair_id
        self.pair_body_b_local = table.pair_body_b_local
        self.pair_body_a_local = table.pair_body_a_local

    def refresh_kinematic_bodies(self) -> None:
        """Re-derive body-pair roles in place after kinematic flags change.

        Requires `Dynamics.refresh_kinematic_bodies` to have run first.
        """
        refresh_patch_roles(
            self._patch_table,
            self.model,
            self.num_envs,
            self.bodies_per_env,
            self.dynamics.body_cols,
        )

    def rows(self) -> int:
        """Patch slots per environment, N_p, fixed at construction.

        N_p = min(collision-eligible body pairs, `max_rigid_contacts`). Each
        step's contacts decide only which slots are active.
        """
        return int(self.num_patches)

    def seat_slots(self, slots, base: int) -> None:
        """Record the shared slots and contact's range [base, base + N_p).

        Contact compacts its active patches to the front of its range and is
        placed last, so each step `env_active_count` = base + active patches.
        """
        self.slots = slots
        self.slot_base = int(base)
        self.num_slots = int(slots.num_slots)

    def allocate(self, layout) -> None:
        E = self.num_envs
        # Per-patch pools are indexed by the shared slot index, so there is one
        # index space across the body-pair family. Slots below `slot_base`
        # belong to other constraints and are never written; their
        # `patch_pair_count_eff` stays 0, which every contact kernel reads as
        # an inactive patch.
        S = max(self.num_slots, 1)
        C = self.max_rigid_contacts

        self.patch_pair_count = wp.zeros((E, S), dtype=int, device=self.device)
        self.patch_pair_start = wp.zeros((E, S), dtype=int, device=self.device)
        # The pair scatter orders each patch's contacts by a stable sort on
        # (env, patch) keys rather than an atomic counter, so the pair order and
        # every reduction over it depend only on the contact order.
        # `radix_sort_pairs` needs twice the sorted count as scratch.
        self.patch_run_start = wp.zeros((E, S), dtype=int, device=self.device)
        self.pair_sort_keys = wp.zeros(
            (2 * self.max_contacts,), dtype=int, device=self.device
        )
        self.pair_sort_values = wp.zeros(
            (2 * self.max_contacts,), dtype=int, device=self.device
        )
        self.pair_sort_key_sentinel = E * S
        self.pair_sort_key_bits = max(
            1, int(self.pair_sort_key_sentinel).bit_length()
        )
        self.patch_pair_count_eff = wp.zeros(
            (E, S), dtype=int, device=self.device
        )
        self.env_pair_total = wp.zeros((E,), dtype=int, device=self.device)
        self.env_pair_requested = wp.zeros(E, dtype=int, device=self.device)
        self.env_pair_invalid = wp.zeros(E, dtype=int, device=self.device)
        self.env_pair_dropped = wp.zeros(E, dtype=int, device=self.device)
        self.global_pair_dropped = wp.zeros(1, dtype=int, device=self.device)
        self.patch_Rt = wp.zeros((E, S), dtype=wp.float32, device=self.device)

        # Per-step patch-slot assignment: active body pairs (pair-id space,
        # size num_pairs) compacted into the P slots.
        n_pairs = max(self.num_pairs, 1)
        self.pairid_to_slot = wp.full(
            (E, n_pairs), -1, dtype=int, device=self.device
        )
        self.pairid_active = wp.zeros(
            (E, n_pairs), dtype=int, device=self.device
        )
        # The per-(env, slot) body roles and the per-body Jacobian mask live in
        # the shared `BodyPairSlots`; contact fills only its own slot range.

        self.pair_patch = wp.full((E, C), -1, dtype=int, device=self.device)
        # Newton contact index of each filled pair-slot (-1 unused), for the
        # contact-force writeback in `SolverDrake._write_contact_forces`.
        self.pair_source_contact = wp.full(
            (E, C), -1, dtype=int, device=self.device
        )
        self.pair_p_BcmC_W = wp.zeros((E, C), dtype=wp.vec3, device=self.device)
        self.pair_nhat_AB_W = wp.zeros(
            (E, C), dtype=wp.vec3, device=self.device
        )
        self.pair_stiffness = wp.zeros(
            (E, C), dtype=wp.float32, device=self.device
        )
        self.pair_fe0 = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_fn0 = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_dissipation = wp.zeros(
            (E, C), dtype=wp.float32, device=self.device
        )
        self.pair_mu = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        self.pair_mu_dynamic = wp.zeros(
            (E, C), dtype=wp.float32, device=self.device
        )
        self.pair_mu_net = wp.zeros(
            (E, C), dtype=wp.float32, device=self.device
        )
        self.pair_phi0 = wp.zeros((E, C), dtype=wp.float32, device=self.device)
        # Solved per-pair impulse at C on B from A, in W [N*s]. Read only by
        # `SolverDrake._write_contact_forces`.
        self.pair_gamma_W = wp.zeros((E, C), dtype=wp.vec3, device=self.device)

        self._empty_rigid_contact_count = wp.zeros(
            (1,), dtype=int, device=self.device
        )
        self._empty_rigid_contact_shape = wp.full(
            (self.max_contacts,), -1, dtype=int, device=self.device
        )
        self._empty_rigid_contact_point = wp.zeros(
            (self.max_contacts,), dtype=wp.vec3, device=self.device
        )
        self._empty_rigid_contact_margin = wp.zeros(
            (self.max_contacts,), dtype=wp.float32, device=self.device
        )
        # Zero selects the global or opt-in point-contact stiffness.
        self._empty_rigid_contact_stiffness = wp.zeros(
            (self.max_contacts,), dtype=wp.float32, device=self.device
        )
        # -1 selects the global dissipation for a hydroelastic contact.
        self._empty_rigid_contact_dissipation = wp.full(
            (self.max_contacts,), -1.0, dtype=wp.float32, device=self.device
        )
        self._scatter_pairs = make_drake_scatter_pairs_kernel()

        # The struct every contact kernel takes. Built once: every member is a
        # buffer allocated above and written in place.
        d = ContactData()
        d.slot_base = int(self.slot_base)
        d.num_patches = int(self.num_patches)
        d.bodies_per_env = int(self.bodies_per_env)
        d.stiction_tolerance = scalar_input(
            self.config.contact_stiction_tolerance
        )
        d.patch_pair_start = self.patch_pair_start
        d.patch_pair_count_eff = self.patch_pair_count_eff
        d.patch_Rt = self.patch_Rt
        d.pair_patch = self.pair_patch
        d.pair_p_BcmC_W = self.pair_p_BcmC_W
        d.pair_nhat_AB_W = self.pair_nhat_AB_W
        d.pair_stiffness = self.pair_stiffness
        d.pair_fe0 = self.pair_fe0
        d.pair_fn0 = self.pair_fn0
        d.pair_dissipation = self.pair_dissipation
        d.pair_mu_dynamic = self.pair_mu_dynamic
        d.pair_mu = self.pair_mu
        d.pair_mu_net = self.pair_mu_net
        d.pair_phi0 = self.pair_phi0
        d.pair_source_contact = self.pair_source_contact
        d.env_pair_total = self.env_pair_total
        d.env_pair_requested = self.env_pair_requested
        d.env_pair_invalid = self.env_pair_invalid
        d.env_pair_dropped = self.env_pair_dropped
        d.global_pair_dropped = self.global_pair_dropped
        self.data = d

    # -- Per-step computation ---------------------------------------------

    def build(self, ctx) -> None:
        """Group this step's contacts into patches and fix their lagged data.

        Assigns active body pairs to slots, scatters each contact's geometry
        and material into its patch segment, and computes p_AcmBcm_W, R_t,
        f_N0, and the Stribeck μ from the input state. Marks touched bodies
        in the shared `body_active` mask. Runs after the dynamics stage,
        whose `body_q` and V_WBcm_W at v_n it reads.

        Args:
            ctx: A `BodyPairBuildContext`; only `ctx.contacts`, a
                `newton.Contacts` or None, is read.
        """
        contacts = ctx.contacts
        # Hydroelastic pipelines (DrakeWarp's and Newton's) write per-face
        # contacts into the rigid_contact_* buffers with a per-contact
        # rigid_contact_stiffness, consumed in the scatter kernel.

        # Empty arrays stand in for unallocated contact fields.
        def carr(name: str, empty: wp.array) -> wp.array:
            arr = (
                getattr(contacts, name, None) if contacts is not None else None
            )
            return arr if arr is not None else empty

        rigid_contact_count = carr(
            "rigid_contact_count", self._empty_rigid_contact_count
        )
        rigid_contact_shape0 = carr(
            "rigid_contact_shape0", self._empty_rigid_contact_shape
        )
        rigid_contact_shape1 = carr(
            "rigid_contact_shape1", self._empty_rigid_contact_shape
        )
        point0 = carr("rigid_contact_point0", self._empty_rigid_contact_point)
        point1 = carr("rigid_contact_point1", self._empty_rigid_contact_point)
        normal = carr("rigid_contact_normal", self._empty_rigid_contact_point)
        margin0 = carr(
            "rigid_contact_margin0", self._empty_rigid_contact_margin
        )
        margin1 = carr(
            "rigid_contact_margin1", self._empty_rigid_contact_margin
        )
        stiffness = carr(
            "rigid_contact_stiffness", self._empty_rigid_contact_stiffness
        )
        # A DrakeWarp extension of `newton.Contacts`: Hunt–Crossley
        # dissipation per hydroelastic contact [s/m], -1 where unset.
        dissipation = carr(
            "rigid_contact_dissipation", self._empty_rigid_contact_dissipation
        )

        # Newton may report more contacts than fit in its global buffers.
        # Bound every read by the solver budget and all input array lengths.
        scatter_dim = min(
            int(self.max_contacts),
            *(
                len(a)
                for a in (
                    rigid_contact_shape0,
                    rigid_contact_shape1,
                    point0,
                    point1,
                    normal,
                    margin0,
                    margin1,
                    stiffness,
                    dissipation,
                )
            ),
        )
        # Recorded for tests: the checkable form of the invariant that no scan
        # reads past Newton's arrays.
        self._last_scatter_dim = scatter_dim

        # Per-step counters and the body-pair to slot assignment, cleared as one
        # launch (all int32; see `math.arrays.zero_many`).
        zero_many(
            self.patch_pair_count,
            self.pairid_active,
            self.env_pair_requested,
            self.env_pair_invalid,
        )
        self.pairid_to_slot.fill_(-1)

        # Flag active body pairs and compact them into the P patch slots
        # (P = min(num_pairs, max_rigid_contacts)), filling each slot's body
        # roles. For num_pairs <= P this is the identity assignment.
        wp.launch(
            drake_mark_active_pairs,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                rigid_contact_count,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                self.model.shape_body,
                rigid_contact_shape0,
                rigid_contact_shape1,
                normal,
                self.body_pair_to_pair_id,
                self.pairid_active,
            ],
            device=self.device,
        )
        slot_args = [
            int(self.slot_base),
            int(self.num_pairs),
            int(self.num_patches),
            self.slots,
            self.pairid_active,
            self.pair_body_b_local,
            self.pair_body_a_local,
            self.pairid_to_slot,
        ]
        if self.device.is_cuda and self.num_pairs >= 32:
            wp.launch_tiled(
                drake_assign_patch_slots_tiled,
                dim=self.num_envs,
                inputs=slot_args,
                block_dim=32,
                device=self.device,
            )
        else:
            wp.launch(
                drake_assign_patch_slots,
                dim=self.num_envs,
                inputs=slot_args,
                device=self.device,
            )

        wp.launch(
            drake_count_pairs_per_patch,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                rigid_contact_count,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                self.model.shape_body,
                rigid_contact_shape0,
                rigid_contact_shape1,
                normal,
                self.body_pair_to_pair_id,
                self.pairid_to_slot,
                self.patch_pair_count,
                self.env_pair_requested,
                self.env_pair_invalid,
            ],
            device=self.device,
        )
        wp.launch(
            drake_compute_patch_segments,
            dim=self.num_envs,
            inputs=[
                int(max(self.num_slots, 1)),
                int(self.max_rigid_contacts),
                # The scannable budget, not `max_contacts`, so the overflow
                # warning reports the number that truncated the contact set.
                int(scatter_dim),
                rigid_contact_count,
                self.patch_pair_count,
                self.patch_pair_start,
                self.patch_pair_count_eff,
                self.env_pair_total,
                self.env_pair_requested,
                self.env_pair_dropped,
                self.global_pair_dropped,
            ],
            device=self.device,
        )

        # Mark live patch slots and the bodies they touch. The set clears both
        # masks before any member builds and assembles the Jacobian afterwards.
        wp.launch(
            mark_active_patch_slots,
            dim=(self.num_envs, max(self.num_slots, 1)),
            inputs=[self.slots, self.patch_pair_count_eff],
            device=self.device,
        )

        body_q = self.free_motion.body_q

        # Order each patch's pairs by contact index: key the contacts by
        # (env, patch), sort stably, and read each contact's rank from its
        # position in the sorted run. The sort has no host readback, so it
        # captures into a graph.
        wp.launch(
            drake_pair_sort_keys,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                rigid_contact_count,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                int(max(self.num_slots, 1)),
                int(self.pair_sort_key_sentinel),
                self.model.shape_body,
                rigid_contact_shape0,
                rigid_contact_shape1,
                normal,
                self.body_pair_to_pair_id,
                self.pairid_to_slot,
                self.pair_sort_keys,
                self.pair_sort_values,
            ],
            device=self.device,
        )
        wp.utils.radix_sort_pairs(
            self.pair_sort_keys,
            self.pair_sort_values,
            scatter_dim,
            end_bit=self.pair_sort_key_bits,
        )
        wp.launch(
            drake_mark_patch_runs,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                int(max(self.num_slots, 1)),
                int(self.pair_sort_key_sentinel),
                self.pair_sort_keys,
                self.patch_run_start,
            ],
            device=self.device,
        )

        wp.launch(
            self._scatter_pairs,
            dim=scatter_dim,
            inputs=[
                scatter_dim,
                int(self.bodies_per_env),
                int(self.patch_table_dim),
                int(self.max_rigid_contacts),
                int(self.pair_sort_key_sentinel),
                self.model.shape_body,
                self.body_pair_to_pair_id,
                self.pairid_to_slot,
                self.pair_body_b_local,
                rigid_contact_shape0,
                rigid_contact_shape1,
                point0,
                point1,
                normal,
                margin0,
                margin1,
                stiffness,
                dissipation,
                body_q,
                self.model.body_com,
                self.patch_pair_start,
                self.patch_run_start,
                self.pair_sort_keys,
                self.pair_sort_values,
                self.contact_shape_mu,
                self.contact_shape_ke,
                self.contact_shape_dissipation,
                self.contact_shape_mu_dynamic,
                scalar_input(self.config.contact_mu_dynamic_ratio),
                scalar_input(self.resolved_friction),
                scalar_input(self.config.contact_stiffness),
                scalar_input(self.config.contact_dissipation),
                self.pair_patch,
                self.pair_p_BcmC_W,
                self.pair_nhat_AB_W,
                self.pair_stiffness,
                self.pair_fe0,
                self.pair_dissipation,
                self.pair_mu,
                self.pair_mu_dynamic,
                self.pair_phi0,
                self.pair_source_contact,
            ],
            device=self.device,
        )

        wp.launch(
            drake_finalize_patches,
            dim=(self.num_envs, max(self.num_slots, 1)),
            inputs=[
                scalar_input(self.config.contact_sigma),
                self.slots,
                self.patch_pair_count_eff,
                body_q,
                self.model.body_com,
                self.model.body_mass,
                self.dynamics.body_cols,
                self.patch_Rt,
            ],
            device=self.device,
        )
        wp.launch(
            drake_finalize_pairs,
            dim=(self.num_envs, self.max_rigid_contacts),
            inputs=[
                scalar_input(self.config.contact_stiction_tolerance),
                self.slots,
                self.env_pair_total,
                self.pair_patch,
                self.dynamics.V_WBcm_W_n,
                self.pair_p_BcmC_W,
                self.pair_nhat_AB_W,
                self.pair_fe0,
                self.pair_dissipation,
                self.pair_mu,
                self.pair_mu_dynamic,
                self.pair_fn0,
                self.pair_mu_net,
            ],
            device=self.device,
        )
        self._limit_snapshots(
            rigid_contact_count,
            scatter_dim,
            (
                rigid_contact_shape0,
                rigid_contact_shape1,
                point0,
                point1,
                normal,
                margin0,
                margin1,
                stiffness,
                dissipation,
            ),
        )

    def _limit_snapshots(
        self, rigid_contact_count, scatter_dim, contact_arrays
    ):
        """Declare the live extents of this step's contact arrays.

        A recorded step snapshots the arrays its reverse kernels read. Those
        kernels read each env's pair arrays below `env_pair_total`, Newton's
        contact arrays below `rigid_contact_count`, and the sort arrays below
        `scatter_dim`, so only those prefixes are copied.
        """
        trace = recording()
        if trace is None:
            return
        d = self.data
        for a in (
            d.pair_patch,
            d.pair_source_contact,
            d.pair_p_BcmC_W,
            d.pair_nhat_AB_W,
            d.pair_stiffness,
            d.pair_fe0,
            d.pair_fn0,
            d.pair_dissipation,
            d.pair_mu,
            d.pair_mu_dynamic,
            d.pair_mu_net,
            d.pair_phi0,
            self.pair_gamma_W,
        ):
            trace.limit_snapshot(a, counts=self.env_pair_total, per_row=True)
        for a in contact_arrays:
            trace.limit_snapshot(a, counts=rigid_contact_count)
        for a in (self.pair_sort_keys, self.pair_sort_values):
            trace.limit_snapshot(a, length=scatter_dim)

    # -- Per-iteration contract -------------------------------------------

    def evaluate(self, pools, active, dt: float) -> None:
        """Write each patch's ℓ_c, Γ_BBcm_W, and G_c at the iterate to `pools`.

        Args:
            pools: The shared `BodyPairPools`.
            active: Per-env mask [E]; inactive envs are skipped.
            dt: Time step h [s].
        """
        wp.launch(
            eval_patch_quantities,
            dim=(self.num_envs, max(self.num_slots, 1)),
            inputs=[
                active,
                self.slots,
                self.data,
                scalar_input(dt),
                pools.V_WBcm_W,
                pools.cost,
                pools.Gamma_BBcm_W,
                pools.minus_Gamma_AAcm_W,
                pools.G_ww,
                pools.G_wv,
                pools.G_vv,
                self.pair_gamma_W,
            ],
            device=self.device,
        )

    def make_ls_terms(self, Payload):
        """Contact's line-search `@wp.func`, striding over individual contacts.

        Strides over contacts rather than patches, since the trial terms are
        a sum over contacts (`pair_trial_terms`).
        """

        @wp.func
        def terms(
            pairs: BodyPairSlots,
            cp: Payload,
            env: int,
            tid: int,
            stride: int,
            alpha: wp.float32,
            dt: wp.float32,
            V_WBcm_W: wp.array[wp.spatial_vector],
            delta_V_WBcm_W: wp.array[wp.spatial_vector],
            delta_V_ABcm_W: wp.array2d[wp.spatial_vector],
        ) -> wp.vec3:
            c = cp.contact
            acc = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
            for slot in range(tid, c.env_pair_total[env], stride):
                acc += pair_trial_terms(
                    dt,
                    alpha,
                    env,
                    slot,
                    pairs,
                    c,
                    V_WBcm_W,
                    delta_V_WBcm_W,
                    delta_V_ABcm_W,
                )
            return acc

        return terms


__all__ = ["ContactConstraint"]

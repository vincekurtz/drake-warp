"""Per-step kernels that group reported contacts into patch segments.

The passes, in launch order:

    0a  mark body pairs with at least one contact
    0b  compact active pair-ids into patch slots
    1   count contacts per patch
    2a  prefix-sum the counts into contiguous [E, N_c] segments, clamped to
        capacity, and warn on overflow
    2b  sort contacts by (env, patch) key, find each patch's run, and
        scatter contact data into the segments
    3   finalize per-patch R_t and per-contact lagged f_N0 and μ

The sort is stable, so each patch's contacts appear in ascending Newton
contact order and the result is deterministic for a deterministic contact
set. No pass reads back to the host, so the whole build can be captured in
a graph. Notation is defined in `contact/__init__.py` and
`patches/__init__.py`.
"""

from functools import cache

import warp as wp
from newton import ShapeFlags

from drake_warp.constraints.contact.material import (
    contact_dynamic_mu_pair,
    contact_mu_pair,
    point_material_pair,
    shape_value_or_default,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.math.scalar import ScalarInput, scalar_value

wp.set_module_options({"enable_backward": False})

_COLLIDE_SHAPES_FLAG = int(ShapeFlags.COLLIDE_SHAPES)


@wp.func
def _contact_env_from_shapes(
    bodies_per_env: int,
    shape_body: wp.array[int],
    shape0: int,
    shape1: int,
) -> int:
    """Return the env shared by two shapes, or -1 if there is none.

    A world shape (body -1) takes the other shape's env. Two world shapes,
    or bodies in different envs, return -1.
    """
    b0 = -1
    b1 = -1
    if shape0 >= 0:
        b0 = shape_body[shape0]
    if shape1 >= 0:
        b1 = shape_body[shape1]

    env = -1
    if b0 >= 0:
        env = b0 // bodies_per_env
    elif b1 >= 0:
        env = b1 // bodies_per_env
    if env < 0:
        return -1
    if b0 >= 0 and b0 // bodies_per_env != env:
        return -1
    if b1 >= 0 and b1 // bodies_per_env != env:
        return -1
    return env


@wp.func
def is_valid_contact_normal(n_W: wp.vec3) -> bool:
    """Whether a reported normal has a finite, nonzero direction in W."""
    return (
        wp.isfinite(n_W[0])
        and wp.isfinite(n_W[1])
        and wp.isfinite(n_W[2])
        and wp.max(wp.abs(n_W[0]), wp.max(wp.abs(n_W[1]), wp.abs(n_W[2]))) > 0.0
    )


@wp.func
def normalize_contact_normal(n_W: wp.vec3) -> wp.vec3:
    """Unit direction of a valid normal; prescaling avoids float32 overflow."""
    scale = wp.max(wp.abs(n_W[0]), wp.max(wp.abs(n_W[1]), wp.abs(n_W[2])))
    return wp.normalize(n_W / scale)


@wp.kernel
def drake_mark_active_pairs(
    active_count: int,
    rigid_contact_count: wp.array[int],
    bodies_per_env: int,
    table_dim: int,
    shape_body: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_normal: wp.array[wp.vec3],
    body_pair_to_pair_id: wp.array[int],
    pairid_active: wp.array2d[int],
):
    """Pass 0a: set `pairid_active[env, pairid]` for each contacting pair.

    One thread per scannable Newton contact. Contacts with an invalid normal,
    no common env, or an ineligible body pair are ignored.
    """
    tid = wp.tid()
    if tid >= active_count:
        return
    live_count = rigid_contact_count[0]
    live_count = min(live_count, active_count)
    if tid >= live_count:
        return

    if not is_valid_contact_normal(rigid_contact_normal[tid]):
        return
    sh0 = rigid_contact_shape0[tid]
    sh1 = rigid_contact_shape1[tid]
    env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
    if env < 0:
        return

    b0 = -1
    b1 = -1
    if sh0 >= 0:
        b0 = shape_body[sh0]
    if sh1 >= 0:
        b1 = shape_body[sh1]
    lb0 = -1
    lb1 = -1
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env
    if b1 >= 0:
        lb1 = b1 - env * bodies_per_env

    pairid = body_pair_to_pair_id[(lb0 + 1) * table_dim + (lb1 + 1)]
    if pairid < 0:
        return
    pairid_active[env, pairid] = 1  # idempotent


@wp.kernel
def mark_active_patch_slots(
    pairs: BodyPairSlots,
    patch_pair_count_eff: wp.array2d[int],
):
    """Set the slot and body activity flags for every nonempty patch.

    One thread per (env, slot). Sets `pairs.active` for each slot with
    retained contacts and `pairs.body_active` for its bodies, which gates
    the per-body Jacobian assembly, so this must run before it. Both masks
    were zeroed by `BodyPairConstraintSet.build`, so empty slots are skipped.
    """
    env, slot = wp.tid()
    if patch_pair_count_eff[env, slot] == 0:
        return
    pairs.active[env, slot] = 1
    bodies_per_env = pairs.bodies_per_env
    pairs.body_active[env * bodies_per_env + pairs.body_b_local[env, slot]] = 1
    lbA = pairs.body_a_local[env, slot]
    if lbA >= 0:
        pairs.body_active[env * bodies_per_env + lbA] = 1


@wp.kernel
def drake_assign_patch_slots(
    slot_base: int,
    num_pairs: int,
    num_patches: int,
    pairs: BodyPairSlots,
    pairid_active: wp.array2d[int],
    pair_body_b_local: wp.array[int],
    pair_body_a_local: wp.array[int],
    pairid_to_slot: wp.array2d[int],
):
    """Pass 0b: assign active pair-ids to patch slots, in pair-id order.

    One thread per env. The first `num_patches` (N_p) active pair-ids take
    slots [slot_base, slot_base + N_p) and copy their roles into
    `pairs.body_b_local` and `pairs.body_a_local`; later ones get no slot,
    and pass 1 counts their contacts as requested but dropped. Writes
    `env_active_count` = slot_base + assigned count; slots below `slot_base`
    belong to always-active members.
    """
    env = wp.tid()
    count = int(0)
    for pairid in range(num_pairs):
        if pairid_active[env, pairid] != 0 and count < num_patches:
            slot = slot_base + count
            pairid_to_slot[env, pairid] = slot
            pairs.body_b_local[env, slot] = pair_body_b_local[pairid]
            pairs.body_a_local[env, slot] = pair_body_a_local[pairid]
            count += 1
    pairs.env_active_count[env] = slot_base + count


@wp.kernel(module="unique")
def drake_assign_patch_slots_tiled(
    slot_base: int,
    num_pairs: int,
    num_patches: int,
    pairs: BodyPairSlots,
    pairid_active: wp.array2d[int],
    pair_body_b_local: wp.array[int],
    pair_body_a_local: wp.array[int],
    pairid_to_slot: wp.array2d[int],
):
    """Compact active pair IDs in ascending order, one CUDA warp per world."""
    env, lane = wp.tid()
    count = int(0)
    for first in range(0, num_pairs, 32):
        pairid = first + lane
        active = int(0)
        if pairid < num_pairs:
            active = pairid_active[env, pairid]
        ranks = wp.tile_scan_inclusive(wp.tile(active))
        rank = count + wp.tile_extract(ranks, lane)
        count += wp.tile_extract(ranks, 31)
        if active != 0 and rank <= num_patches:
            slot = slot_base + rank - 1
            pairid_to_slot[env, pairid] = slot
            pairs.body_b_local[env, slot] = pair_body_b_local[pairid]
            pairs.body_a_local[env, slot] = pair_body_a_local[pairid]
        if count >= num_patches:
            break
    if lane == 0:
        pairs.env_active_count[env] = slot_base + wp.min(count, num_patches)


@wp.kernel
def drake_count_pairs_per_patch(
    active_count: int,
    rigid_contact_count: wp.array[int],
    bodies_per_env: int,
    table_dim: int,
    shape_body: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_normal: wp.array[wp.vec3],
    body_pair_to_pair_id: wp.array[int],
    pairid_to_slot: wp.array2d[int],
    patch_pair_count: wp.array2d[int],
    env_pair_requested: wp.array[int],
    env_pair_invalid: wp.array[int],
):
    """Pass 1: count contacts per patch slot and per-env diagnostics.

    One thread per scannable Newton contact. Increments `env_pair_invalid`
    for an eligible contact with an invalid normal, `env_pair_requested`
    for each valid one, and `patch_pair_count` if its body pair has a slot.
    """
    tid = wp.tid()
    if tid >= active_count:
        return
    live_count = rigid_contact_count[0]
    live_count = min(live_count, active_count)
    if tid >= live_count:
        return

    sh0 = rigid_contact_shape0[tid]
    sh1 = rigid_contact_shape1[tid]
    env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
    if env < 0:
        return

    b0 = -1
    b1 = -1
    if sh0 >= 0:
        b0 = shape_body[sh0]
    if sh1 >= 0:
        b1 = shape_body[sh1]
    lb0 = -1
    lb1 = -1
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env
    if b1 >= 0:
        lb1 = b1 - env * bodies_per_env

    pairid = body_pair_to_pair_id[(lb0 + 1) * table_dim + (lb1 + 1)]
    if pairid < 0:
        return
    if not is_valid_contact_normal(rigid_contact_normal[tid]):
        wp.atomic_add(env_pair_invalid, env, 1)
        return
    wp.atomic_add(env_pair_requested, env, 1)
    patch = pairid_to_slot[env, pairid]
    if patch < 0:
        return  # Active pair beyond the slot budget; its contacts are dropped.
    wp.atomic_add(patch_pair_count, env, patch, 1)


@wp.kernel
def drake_compute_patch_segments(
    num_slots: int,
    pair_capacity: int,
    scannable_contacts: int,
    rigid_contact_count: wp.array[int],
    patch_pair_count: wp.array2d[int],
    patch_pair_start: wp.array2d[int],
    patch_pair_count_eff: wp.array2d[int],
    env_pair_total: wp.array[int],
    env_pair_requested: wp.array[int],
    env_pair_dropped: wp.array[int],
    global_pair_dropped: wp.array[int],
):
    """Pass 2a: prefix-sum patch counts into contiguous contact segments.

    One thread per env, over all S slots (other members' slots have count
    0). Writes `patch_pair_start` (exclusive prefix sum), and
    `patch_pair_count_eff`, the count clamped so the segment ends by
    `pair_capacity` (N_c); later kernels must use the clamped count. Also
    writes `env_pair_total` and `env_pair_dropped`, and, from env 0,
    `global_pair_dropped`: Newton's `rigid_contact_count` minus
    `scannable_contacts`. Newton keeps counting past its buffer, so that
    excess is visible. Overflow warnings print on device, since a host
    readback would break graph capture.
    """
    env = wp.tid()

    # Global: more contacts than can be scanned. `scannable_contacts` is the
    # smaller of the solver budget (max_rigid_contacts * worlds) and the length
    # of Newton's contact arrays; the excess is dropped either way.
    if env == 0:
        live = rigid_contact_count[0]
        global_pair_dropped[0] = wp.max(live - scannable_contacts, 0)
        if live > scannable_contacts:
            wp.printf(
                "[WARNING] SolverDrake: Newton generated %d rigid contacts, "
                "over the scannable budget of %d (the smaller of "
                "max_rigid_contacts * worlds and the CollisionPipeline's "
                "rigid_contact_max); retaining only the global prefix. "
                "Overflow in one world may discard contacts from worlds "
                "below their per-world budget\n",
                live,
                scannable_contacts,
            )

    # Over every slot, not just contact's range: a slot of another body-pair
    # constraint has `patch_pair_count == 0`, adds nothing to the offset and
    # takes `patch_pair_count_eff = 0`, which every contact kernel reads as an
    # inactive patch.
    run = int(0)
    for p in range(num_slots):
        c = patch_pair_count[env, p]
        patch_pair_start[env, p] = run
        avail = pair_capacity - run
        avail = max(avail, 0)
        eff = c
        eff = min(eff, avail)
        patch_pair_count_eff[env, p] = eff
        run += c
    total = run
    total = min(total, pair_capacity)
    env_pair_total[env] = total
    requested = env_pair_requested[env]
    env_pair_dropped[env] = requested - total

    # Per-world: `max_rigid_contacts` is a per-world budget, so one dense world
    # can overflow it while the global count stays under capacity.
    if requested > pair_capacity:
        wp.printf(
            "[WARNING] SolverDrake: env %d has %d rigid contacts, over "
            "max_rigid_contacts (%d); dropping the excess\n",
            env,
            requested,
            pair_capacity,
        )


@wp.kernel
def drake_pair_sort_keys(
    active_count: int,
    rigid_contact_count: wp.array[int],
    bodies_per_env: int,
    table_dim: int,
    num_slots: int,
    key_sentinel: int,
    shape_body: wp.array[int],
    rigid_contact_shape0: wp.array[int],
    rigid_contact_shape1: wp.array[int],
    rigid_contact_normal: wp.array[wp.vec3],
    body_pair_to_pair_id: wp.array[int],
    pairid_to_slot: wp.array2d[int],
    sort_keys: wp.array[int],
    sort_values: wp.array[int],
):
    """Pass 2b-i: sort key env·S + slot and value contact index per contact.

    One thread per scannable Newton contact. A contact that reaches no
    patch gets `key_sentinel` = E·S, which sorts after every live key.
    """
    tid = wp.tid()
    if tid >= active_count:
        return
    sort_values[tid] = tid
    sort_keys[tid] = key_sentinel
    live_count = rigid_contact_count[0]
    live_count = min(live_count, active_count)
    if tid >= live_count:
        return

    if not is_valid_contact_normal(rigid_contact_normal[tid]):
        return
    sh0 = rigid_contact_shape0[tid]
    sh1 = rigid_contact_shape1[tid]
    env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
    if env < 0:
        return

    b0 = -1
    b1 = -1
    if sh0 >= 0:
        b0 = shape_body[sh0]
    if sh1 >= 0:
        b1 = shape_body[sh1]
    lb0 = -1
    lb1 = -1
    if b0 >= 0:
        lb0 = b0 - env * bodies_per_env
    if b1 >= 0:
        lb1 = b1 - env * bodies_per_env

    pairid = body_pair_to_pair_id[(lb0 + 1) * table_dim + (lb1 + 1)]
    if pairid < 0:
        return
    patch = pairid_to_slot[env, pairid]
    if patch < 0:
        return
    sort_keys[tid] = env * num_slots + patch


@wp.kernel
def drake_mark_patch_runs(
    active_count: int,
    num_slots: int,
    key_sentinel: int,
    sort_keys: wp.array[int],
    patch_run_start: wp.array2d[int],
):
    """Pass 2b-ii: record each patch's first position in the sorted keys.

    One thread per sorted position. A contact's rank within its patch is its
    sorted position minus `patch_run_start`, which replaces an atomic
    counter in the scatter.
    """
    pos = wp.tid()
    if pos >= active_count:
        return
    key = sort_keys[pos]
    if key == key_sentinel:
        return  # The contact reaches no patch.
    if pos > 0 and sort_keys[pos - 1] == key:
        return
    env = key / num_slots
    patch_run_start[env, key - env * num_slots] = pos


@cache
def make_drake_scatter_pairs_kernel():
    """Build the pass-2b kernel that scatters contacts into patch segments.

    Cached, so every solver shares one kernel.
    """
    cpoint = wp.vec3
    cscalar = wp.float32

    @wp.kernel(module="unique", enable_backward=True)
    def scatter_pairs(
        active_count: int,
        bodies_per_env: int,
        table_dim: int,
        pair_capacity: int,
        key_sentinel: int,
        shape_body: wp.array[int],
        body_pair_to_pair_id: wp.array[int],
        pairid_to_slot: wp.array2d[int],
        pair_body_b_local: wp.array[int],
        rigid_contact_shape0: wp.array[int],
        rigid_contact_shape1: wp.array[int],
        rigid_contact_point0: wp.array[cpoint],
        rigid_contact_point1: wp.array[cpoint],
        rigid_contact_normal: wp.array[cpoint],
        rigid_contact_margin0: wp.array[cscalar],
        rigid_contact_margin1: wp.array[cscalar],
        rigid_contact_stiffness: wp.array[wp.float32],
        rigid_contact_dissipation: wp.array[wp.float32],
        body_q: wp.array[wp.transform],
        body_com: wp.array[wp.vec3],
        patch_pair_start: wp.array2d[int],
        patch_run_start: wp.array2d[int],
        sort_keys: wp.array[int],
        sort_values: wp.array[int],
        shape_material_mu: wp.array[wp.float32],
        shape_material_ke: wp.array[wp.float32],
        shape_dissipation: wp.array[wp.float32],
        shape_mu_dynamic: wp.array[wp.float32],
        mu_dynamic_ratio: ScalarInput,
        fallback_mu: ScalarInput,
        contact_stiffness: ScalarInput,
        contact_dissipation: ScalarInput,
        pair_patch: wp.array2d[int],
        pair_p_BcmC_W: wp.array2d[wp.vec3],
        pair_nhat_AB_W: wp.array2d[wp.vec3],
        pair_stiffness: wp.array2d[wp.float32],
        pair_fe0: wp.array2d[wp.float32],
        pair_dissipation: wp.array2d[wp.float32],
        pair_mu: wp.array2d[wp.float32],
        pair_mu_dynamic: wp.array2d[wp.float32],
        pair_phi0: wp.array2d[wp.float32],
        pair_source_contact: wp.array2d[int],
    ):
        """Pass 2b: write one contact's geometry and material to its segment.

        One thread per sorted position; the contact's index in the [E, N_c]
        arrays is `patch_pair_start` plus its rank in the patch's run, and
        contacts past N_c are skipped. With Newton's witness points x₀, x₁
        moved from the core shapes onto the effective surfaces along the
        unit normal n̂₀₁ (from shape 0 into shape 1), it writes

            φ      = (x₁ - x₀)·n̂₀₁                         [m]
            C      = ½(x₀ + x₁), or w₀x₀ + (1 - w₀)x₁ with per-shape
                     materials (`point_material_pair`)
            k_s    = the per-contact stiffness if positive (hydroelastic),
                     else the per-shape or global value
            d      = the per-contact `rigid_contact_dissipation` if that
                     array holds a nonnegative value (hydroelastic), else
                     the per-shape value if per-shape stiffness is used,
                     else `DrakeParams.contact_dissipation`
            f_e0   = -k_s φ                                [N]
            n̂      = ±n̂₀₁, oriented from A into B
            μ_s, μ_d, p_BcmC_W, and the source contact index.
        """
        pos = wp.tid()
        if pos >= active_count:
            return
        if sort_keys[pos] == key_sentinel:
            return  # The contact reaches no patch.
        tid = sort_values[pos]

        sh0 = rigid_contact_shape0[tid]
        sh1 = rigid_contact_shape1[tid]
        env = _contact_env_from_shapes(bodies_per_env, shape_body, sh0, sh1)
        if env < 0:
            return

        b0 = -1
        b1 = -1
        if sh0 >= 0:
            b0 = shape_body[sh0]
        if sh1 >= 0:
            b1 = shape_body[sh1]
        lb0 = -1
        lb1 = -1
        if b0 >= 0:
            lb0 = b0 - env * bodies_per_env
        if b1 >= 0:
            lb1 = b1 - env * bodies_per_env

        pairid = body_pair_to_pair_id[(lb0 + 1) * table_dim + (lb1 + 1)]
        if pairid < 0:
            return
        patch = pairid_to_slot[env, pairid]
        k = pos - patch_run_start[env, patch]
        slot = patch_pair_start[env, patch] + k
        if slot >= pair_capacity:
            return  # Truncated; patch_pair_count_eff already accounts for it.

        # World-frame witness points (contact inputs are body-local).
        p0in = rigid_contact_point0[tid]
        p1in = rigid_contact_point1[tid]
        x0 = p0in
        x1 = p1in
        if b0 >= 0:
            x0 = wp.transform_point(body_q[b0], x0)
        if b1 >= 0:
            x1 = wp.transform_point(body_q[b1], x1)

        n = normalize_contact_normal(rigid_contact_normal[tid])

        # Newton's witness points are core points: a sphere's or capsule's sits
        # on its center line, and every shape's sits its authored margin behind
        # the effective surface, with `rigid_contact_margin` carrying the
        # effective radius plus margin (see `Contacts`). Shift each onto its
        # effective surface along the normal; the depth is unchanged but the
        # contact point, and with it the friction lever arm, is not.
        x0 = x0 + n * wp.float32(rigid_contact_margin0[tid])
        x1 = x1 - n * wp.float32(rigid_contact_margin1[tid])

        # A single global material and hydroelastic contacts use the midpoint.
        # Opt-in point materials below use stiffness-weighted witnesses.
        pC = wp.float32(0.5) * (x0 + x1)

        # Signed distance between the effective surfaces, negative in
        # penetration: Newton's `contact_surface_separation`.
        phi0 = wp.dot(x1 - x0, n)
        # Hydroelastic: a face contact carries k = A_e g (DrakeWarp's
        # `hydroelastic` pipeline) or Newton's k = area*p/depth per face (and
        # |agg_force|/total_depth per reduced contact), so k*depth is the face
        # force area*p. Under the linear pressure law that force is linear in
        # depth for a face of fixed area, so k is also the tangent stiffness the
        # compliant model needs; scaling it would misstate the standing force.
        # A nonnegative per-contact dissipation (Drake's modulus-weighted
        # mixing) overrides the global one. Other contacts use the global or
        # opt-in point-contact material.
        k_comb = wp.float32(rigid_contact_stiffness[tid])
        d = scalar_value(contact_dissipation)
        if k_comb > wp.float32(0.0):
            d_face = wp.float32(rigid_contact_dissipation[tid])
            if d_face >= wp.float32(0.0):
                d = d_face
        if k_comb <= wp.float32(0.0):
            k_comb = scalar_value(contact_stiffness)
            if shape_material_ke.shape[0] > 0 and sh0 >= 0 and sh1 >= 0:
                k0 = shape_material_ke[sh0]
                k1 = shape_material_ke[sh1]
                d0 = shape_value_or_default(shape_dissipation, sh0, d)
                d1 = shape_value_or_default(shape_dissipation, sh1, d)
                material = point_material_pair(k0, k1, d0, d1)
                k_comb = material[0]
                d = material[1]
                pC = material[2] * x0 + (1.0 - material[2]) * x1

        # Signed elastic normal force fe0 = k * phi_drake, with phi_drake =
        # -phi0 the penetration (positive in contact, negative when separated).
        # It stays signed: the Hunt and Crossley model clamps the elastic
        # impulse as (fe0 - dt*k*vn)_+, and drake_finalize_pairs clamps the
        # friction normal force to (fe0)_+ * (1 - d*vn0)_+. Clamping fe0 here
        # would apply spurious repulsion to approaching contacts reported inside
        # the margin band.
        fe0 = -k_comb * phi0

        mu_dynamic = contact_dynamic_mu_pair(
            shape_material_mu,
            shape_mu_dynamic,
            sh0,
            sh1,
            scalar_value(fallback_mu),
            scalar_value(mu_dynamic_ratio),
        )
        mu = contact_mu_pair(
            shape_material_mu, sh0, sh1, scalar_value(fallback_mu)
        )

        # The collision normal points from body0 into body1 (phi0 = dot(x1 - x0,
        # n)); DrakeWarp needs it from A into B. Roles are a property of the
        # body pair, so read them by pair-id.
        bB_local = pair_body_b_local[pairid]
        n_AB = n
        if lb0 == bB_local:
            n_AB = -n
        bB = env * bodies_per_env + bB_local
        p_WoBcm_W = wp.transform_point(body_q[bB], body_com[bB])

        pair_patch[env, slot] = patch
        pair_source_contact[env, slot] = tid  # Newton contact index.
        pair_p_BcmC_W[env, slot] = pC - p_WoBcm_W
        pair_nhat_AB_W[env, slot] = n_AB
        pair_stiffness[env, slot] = k_comb
        pair_fe0[env, slot] = fe0
        pair_dissipation[env, slot] = d
        pair_mu_dynamic[env, slot] = mu_dynamic
        pair_mu[env, slot] = mu
        pair_phi0[env, slot] = phi0

    return scatter_pairs


@wp.kernel(enable_backward=True)
def drake_finalize_patches(
    sigma: ScalarInput,
    pairs: BodyPairSlots,
    patch_pair_count_eff: wp.array2d[int],
    body_q: wp.array[wp.transform],
    body_com: wp.array[wp.vec3],
    body_mass: wp.array[wp.float32],
    body_response_cols: wp.array[int],
    patch_Rt: wp.array2d[wp.float32],
):
    """Pass 3: per-patch p_AcmBcm_W and friction regularization R_t = σ w.

    One thread per (env, slot) with retained contacts. w = 2.65 Σ 1/m over
    the patch's bodies [1/kg], following ICF; a body with no
    constraint-response columns (kinematic or anchored) contributes 0.
    """
    env, p = wp.tid()
    if p >= pairs.num_slots:
        return
    if patch_pair_count_eff[env, p] == 0:
        return

    bodies_per_env = pairs.bodies_per_env
    bB = env * bodies_per_env + pairs.body_b_local[env, p]
    p_WoBcm_W = wp.transform_point(body_q[bB], body_com[bB])

    w = wp.float32(0.0)
    if body_response_cols[bB] > 0:
        w = wp.float32(2.65) / wp.max(body_mass[bB], wp.float32(1.0e-12))

    p_AB = wp.vec3(0.0, 0.0, 0.0)
    lbA = pairs.body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        p_WoAcm_W = wp.transform_point(body_q[bA], body_com[bA])
        p_AB = p_WoBcm_W - p_WoAcm_W
        if body_response_cols[bA] > 0:
            w += wp.float32(2.65) / wp.max(body_mass[bA], wp.float32(1.0e-12))

    pairs.p_AcmBcm_W[env, p] = p_AB
    patch_Rt[env, p] = scalar_value(sigma) * w


@wp.func
def _stribeck_coefficient(
    s: wp.float32, mu_s: wp.float32, mu_d: wp.float32
) -> wp.float32:
    """Stribeck μ(s) from `contact/__init__.py`, for s = v_T0 / v_s ≥ 0.

    sig(x) is evaluated as sign(x)/sqrt(1 + 1/x²) for |x| > 1 to avoid
    overflow in x².
    """
    x = s - wp.float32(10.0)
    sig = x / wp.sqrt(wp.float32(1.0) + x * x)
    if wp.abs(x) > wp.float32(1.0):
        inv_x = wp.float32(1.0) / x
        sig = wp.sign(x) / wp.sqrt(wp.float32(1.0) + inv_x * inv_x)
    x10 = wp.float32(10.0)
    sig10 = x10 / wp.sqrt(wp.float32(1.0) + x10 * x10)
    # For s >= 0, sig lies in [-sig10, 1]. Normalization gives weight 1
    # at rest and 0 at infinite slip, without extending below dynamic friction.
    weight = (wp.float32(1.0) - sig) / (wp.float32(1.0) + sig10)
    return (mu_s - mu_d) * weight + mu_d


@wp.kernel(enable_backward=True)
def drake_finalize_pairs(
    stiction_tolerance: ScalarInput,
    pairs: BodyPairSlots,
    env_pair_total: wp.array[int],
    pair_patch: wp.array2d[int],
    V_WBcm_W_n: wp.array[wp.spatial_vector],
    pair_p_BcmC_W: wp.array2d[wp.vec3],
    pair_nhat_AB_W: wp.array2d[wp.vec3],
    pair_fe0: wp.array2d[wp.float32],
    pair_dissipation: wp.array2d[wp.float32],
    pair_mu: wp.array2d[wp.float32],
    pair_mu_dynamic: wp.array2d[wp.float32],
    pair_fn0: wp.array2d[wp.float32],
    pair_mu_net: wp.array2d[wp.float32],
):
    """Pass 3: per-contact lagged f_N0 and Stribeck μ at the input velocity.

    One thread per (env, contact). From v_r at V_WBcm_W at v_n, writes

        f_N0 = (f_e0)₊ (1 - d v_N0)₊         to `pair_fn0`       [N]
        μ    = μ(v_T0 / v_s)                to `pair_mu_net`    [-]
    """
    env, slot = wp.tid()
    if slot >= env_pair_total[env]:
        return

    p = pair_patch[env, slot]
    bodies_per_env = pairs.bodies_per_env
    bB = env * bodies_per_env + pairs.body_b_local[env, p]
    p_BC = pair_p_BcmC_W[env, slot]

    VB = V_WBcm_W_n[bB]
    w_WB = wp.spatial_bottom(VB)
    v_WB = wp.spatial_top(VB)
    v_AcBc = v_WB + wp.cross(w_WB, p_BC)

    lbA = pairs.body_a_local[env, p]
    if lbA >= 0:
        bA = env * bodies_per_env + lbA
        VA = V_WBcm_W_n[bA]
        w_WA = wp.spatial_bottom(VA)
        v_WA = wp.spatial_top(VA)
        p_AC = pairs.p_AcmBcm_W[env, p] + p_BC
        v_AcBc = v_AcBc - (v_WA + wp.cross(w_WA, p_AC))

    n = pair_nhat_AB_W[env, slot]
    d = pair_dissipation[env, slot]
    vn0 = wp.dot(v_AcBc, n)

    damping = wp.float32(1.0) - d * vn0
    damping = max(damping, wp.float32(0.0))
    fe0 = pair_fe0[env, slot]
    fe0 = max(fe0, wp.float32(0.0))
    pair_fn0[env, slot] = fe0 * damping

    vt_vec = v_AcBc - vn0 * n
    vt0 = wp.length(vt_vec)
    pair_mu_net[env, slot] = _stribeck_coefficient(
        vt0 / scalar_value(stiction_tolerance),
        pair_mu[env, slot],
        pair_mu_dynamic[env, slot],
    )

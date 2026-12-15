"""`ContactData`: the contact constraint's per-step arrays as one struct.

Contact owns body-pair slots [slot_base, slot_base + N_p) in the shared
`BodyPairSlots`, which also holds each slot's bodies, p_AcmBcm_W and active
flag. Per-slot arrays here have shape [E, S] and contact writes only its own
range. Per-contact arrays have shape [E, N_c], with each patch's contacts in
one contiguous segment. See `contact/__init__.py` for the contact notation
and `patches/__init__.py` for N_p and N_c.
"""

import warp as wp

from drake_warp.math.scalar import ScalarInput

wp.set_module_options({"enable_backward": False})


@wp.struct
class ContactData:
    """One step's contact patches and their contacts."""

    # First shared slot, patch slots per env N_p, and bodies per env.
    slot_base: int
    num_patches: int
    bodies_per_env: int

    # Stiction tolerance v_s [m/s].
    stiction_tolerance: ScalarInput

    # --- Per-slot, shape [E, S] ---
    # Index of the patch's first contact in the [E, N_c] arrays.
    patch_pair_start: wp.array2d[int]
    # Contacts retained after capacity clamping; 0 marks an inactive slot.
    patch_pair_count_eff: wp.array2d[int]
    # Friction regularization R_t = σ w [1/kg].
    patch_Rt: wp.array2d[wp.float32]

    # --- Per-contact, shape [E, N_c] ---
    # Owning slot index; -1 for an unused entry.
    pair_patch: wp.array2d[int]
    # p_BcmC_W, from B's COM to the contact point C [m].
    pair_p_BcmC_W: wp.array2d[wp.vec3]
    # n̂, unit normal from A into B, in W; n̂·v_r > 0 when separating [-].
    pair_nhat_AB_W: wp.array2d[wp.vec3]
    # Combined stiffness k_s [N/m].
    pair_stiffness: wp.array2d[wp.float32]
    # Signed elastic force f_e0 = -k_s φ, negative when separated [N].
    pair_fe0: wp.array2d[wp.float32]
    # Lagged normal force f_n0 = (f_e0)₊ (1 - d v_n0)₊ [N].
    pair_fn0: wp.array2d[wp.float32]
    # Hunt–Crossley dissipation d [s/m].
    pair_dissipation: wp.array2d[wp.float32]
    # Combined static friction coefficient μ_s [-].
    pair_mu: wp.array2d[wp.float32]
    # Combined dynamic friction coefficient μ_d [-].
    pair_mu_dynamic: wp.array2d[wp.float32]
    # Stribeck coefficient μ at the input slip speed v_t0 [-].
    pair_mu_net: wp.array2d[wp.float32]
    # Signed distance φ at q_n, negative in penetration [m].
    pair_phi0: wp.array2d[wp.float32]
    # Source Newton contact index, or -1; used for force output.
    pair_source_contact: wp.array2d[int]

    # --- Per-env diagnostics, shape [E] ---
    # Contacts retained, summed over patches.
    env_pair_total: wp.array[int]
    # Eligible contacts with valid normals in the scannable prefix, before
    # patch or per-env capacity truncation.
    env_pair_requested: wp.array[int]
    # Eligible contacts rejected for a zero or nonfinite normal. Excludes
    # capacity loss and ineligible body pairs.
    env_pair_invalid: wp.array[int]
    # Requested minus retained contacts; excludes the global suffix.
    env_pair_dropped: wp.array[int]
    # Shape [1]: reported contacts beyond the scannable global prefix,
    # whose env cannot be determined.
    global_pair_dropped: wp.array[int]


__all__ = ["ContactData"]

"""Patch construction: grouping contacts into patches and filling their data.

Synthetic contacts on replicated free bodies provide analytic checks of
grouping, slot assignment and per-contact data. Construction tests cover
collision groups, exclusions and per-world capacities.

Contact notation (φ, k_s, f_e0, f_N0, v_N, v_T0, μ_s, μ_d, v_s) follows
`drake_warp/constraints/contact/__init__.py`.
"""

from __future__ import annotations

import functools
import time
import unittest
from dataclasses import replace

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.constraints.contact.patches import normalize_filter_pairs
from drake_warp.constraints.contact.patches.kernels import (
    drake_assign_patch_slots_tiled,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.intake.field_readers import shape_collision_filter_pairs
from drake_warp.params import DrakeParams
from drake_warp.solve import DrakeConvexSolve
from unittest_utils import add_function_test, get_test_devices


def _cache_per_device(build):
    """Memoize a scene builder per device, keyed on its string alias.

    `wp.Device` is unhashable.
    """
    cached = {}

    @functools.wraps(build)
    def wrapper(device):
        key = str(device)
        if key not in cached:
            cached[key] = build(device)
        return cached[key]

    return wrapper


class TestDrakePatchBuilder(unittest.TestCase):
    """See the module docstring."""


NUM_ENVS = 2
MAX_CONTACT = 8
DT = 0.005

CUBE_HALF = 0.02
CUBE_Z = 0.019  # 1 mm penetration of the bottom face.
CUBE_XY = (0.35, 0.0)


@_cache_per_device
def _scene(device):
    loaded = fixtures.free_cube(
        device=device,
        rigid_contact_max=MAX_CONTACT * NUM_ENVS,
        num_worlds=NUM_ENVS,
    )
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )

    # Each cube is 1 mm penetrated with a known velocity. Newton's free-joint
    # order is [v_com(3); w(3)], both in the joint parent-anchor basis.
    joint_q = state.joint_q.numpy()
    joint_qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
        joint_qd[env * 6 : env * 6 + 6] = [0.4, -0.2, 0.1, 0.05, -0.03, -0.2]
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    return loaded, model, state, control, device


def _corner_entries(ground_shape, cube_shape, envs):
    """4 bottom-face corner contacts per env, ground as shape0."""
    entries = []
    for env in envs:
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                local = (sx * CUBE_HALF, sy * CUBE_HALF, -CUBE_HALF)
                world_xy = (CUBE_XY[0] + local[0], CUBE_XY[1] + local[1], 0.0)
                entries.append(
                    (
                        ground_shape,
                        cube_shape[env],
                        world_xy,
                        local,
                        (0.0, 0.0, 1.0),
                    )
                )
    return entries


def _build(model, max_rigid_contacts=MAX_CONTACT):
    """Build the body-pair constraint set as `SolverDrake` does.

    Contact is one member; the slot topology and Jacobian assembly belong to
    the set (`pairs.slots`, `pairs.dynamics`) and the contact-only pools to
    `pairs["contact"]`.
    """
    return fixtures.build_patches(
        model, replace(DrakeParams(), max_rigid_contacts=max_rigid_contacts)
    )


@_cache_per_device
def _patches_and_result(device):
    _loaded, model, state, control, device = _scene(device)
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, range(NUM_ENVS))
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result, dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)
    return patches, result, dyn


# --- grouping ---------------------------------------------------------------


def test_patch_table_topology(test, device):
    """One cube and one ground per env give one candidate patch."""
    _, model, *_ = _scene(device)
    patches = _build(model)
    contact = patches["contact"]
    assert contact.num_patches == 1
    assert contact.pair_body_b_local.numpy()[0] == 0
    assert contact.pair_body_a_local.numpy()[0] == -1
    np.testing.assert_array_equal(
        patches.dynamics.body_free_joint.numpy(), np.arange(NUM_ENVS)
    )


def test_contacts_group_into_one_patch_per_env(test, device):
    """An env's four corner contacts form its single patch.

    The free body's Jacobian is the identity.
    """
    _, result, dyn = _patches_and_result(device)
    assert result.env_pair_total.numpy().tolist() == [4, 4]
    assert result.patch_pair_count_eff.numpy().reshape(-1).tolist() == [4, 4]
    assert result.patch_pair_start.numpy().reshape(-1).tolist() == [0, 0]
    assert result.pair_patch.numpy()[:, :4].tolist() == [[0] * 4, [0] * 4]
    # A floating body's COM-referenced Jacobian is the identity, since Newton's
    # free-joint DOFs are the COM twist.
    J = dyn.body_jacobian.numpy()
    start = dyn.body_src_row_start.numpy()
    for s in start:
        block = J[s : s + 36].reshape(6, 6).T
        np.testing.assert_allclose(block, np.eye(6), atol=1e-14)


def test_env_isolation(test, device):
    """Contacts reported for one env do not appear in another."""
    _loaded, model, state, control, device = _scene(device)
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, [1])  # env 1 only
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result, _dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)
    assert result.env_pair_total.numpy().tolist() == [0, 4]


def test_truncation_clamps_counts(test, device):
    """Contacts past the per-env capacity are dropped from every count."""
    _loaded, model, state, control, device = _scene(device)
    small_cap = 3
    patches = _build(model, max_rigid_contacts=small_cap)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(
        ground_shape, cube_shapes, [0]
    )  # 4 contacts, env 0
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result, _dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)
    assert result.env_pair_total.numpy().tolist() == [small_cap, 0]
    assert result.patch_pair_count_eff.numpy().reshape(-1).tolist() == [
        small_cap,
        0,
    ]


# --- pair data --------------------------------------------------------------


def test_pair_geometry_and_materials(test, device):
    """Per-pair data matches closed-form values.

    Covers distance, forces, materials, normal, contact point and patch
    regularization.
    """
    _, model, *_ = _scene(device)
    patches, result, _dyn = _patches_and_result(device)
    ground_shape, cube_shapes = fixtures.find_shapes(model)

    k = patches["contact"].config.contact_stiffness
    mu_arr = patches["contact"].contact_shape_mu.numpy()
    mu0, mu1 = mu_arr[ground_shape], mu_arr[cube_shapes[0]]

    # Signed distance phi0 = -1 mm, and elastic force fe0 = -k*phi0.
    phi0 = result.pair_phi0.numpy()[:, :4]
    np.testing.assert_allclose(phi0, -0.001, atol=1e-8)
    np.testing.assert_allclose(
        result.pair_fe0.numpy()[:, :4], -k * phi0, rtol=1e-12
    )

    # Stiffness and dissipation are global solver parameters, not per-shape
    # materials; friction is per-shape and combined between the two shapes.
    np.testing.assert_allclose(
        result.pair_stiffness.numpy()[:, :4], k, rtol=1e-12
    )
    np.testing.assert_allclose(
        result.pair_dissipation.numpy()[:, :4],
        patches["contact"].config.contact_dissipation,
        rtol=1e-12,
    )
    mu = result.pair_mu.numpy()[:, :4]
    assert np.all(mu >= min(mu0, mu1) - 1e-12)
    assert np.all(mu <= max(mu0, mu1) + 1e-12)

    # Normal points from A (ground) into B (cube): +z.
    np.testing.assert_allclose(
        result.pair_nhat_AB_W.numpy()[:, :4],
        [[[0.0, 0.0, 1.0]] * 4] * 2,
        atol=1e-12,
    )

    # p_BcmC_W is the contact point relative to the cube's COM, in W: the
    # midpoint of the two witnesses (z = 0 and z = -0.001). Slot order within a
    # patch depends on atomic ordering, so compare sorted.
    expected = np.array(
        sorted(
            (sx * CUBE_HALF, sy * CUBE_HALF, 0.5 * (-0.001) - CUBE_Z)
            for sx in (-1.0, 1.0)
            for sy in (-1.0, 1.0)
        )
    )
    p_BC = result.pair_p_BcmC_W.numpy()
    for env in range(NUM_ENVS):
        np.testing.assert_allclose(
            np.array(sorted(map(tuple, p_BC[env, :4]))), expected, atol=2e-7
        )

    # Rt = sigma * w with w the patch's RMS Delassus; for a single free cube
    # that is 2.65/m (1 translational and 2 rotational directions, unit cube).
    masses = patches.dynamics.model.body_mass.numpy()
    for env in range(NUM_ENVS):
        np.testing.assert_allclose(
            result.patch_Rt.numpy()[env, 0],
            patches["contact"].config.contact_sigma * 2.65 / masses[env],
            rtol=1e-06,
            atol=0,
        )


def _mu_net_at_slip(device, model, state, control, vt, ratio):
    """Return `pair_mu` and `pair_mu_net` for a sliding cube.

    The cube slides at `vt` [m/s] with the given dynamic/static ratio.
    """
    patches = fixtures.build_patches(
        model,
        replace(
            DrakeParams(),
            max_rigid_contacts=MAX_CONTACT,
            contact_mu_dynamic_ratio=ratio,
        ),
    )
    qd = state.joint_qd.numpy()
    for env in range(NUM_ENVS):
        qd[env * 6 : env * 6 + 6] = [vt, 0.0, 0.0, 0.0, 0.0, 0.0]
    state.joint_qd.assign(qd)

    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, range(NUM_ENVS))
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result, _dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)
    return result.pair_mu.numpy()[:, :4], result.pair_mu_net.numpy()[:, :4]


def test_stribeck_interpolates_static_to_dynamic(test, device):
    """`mu_net` follows the Stribeck curve from μ_s to μ_d with slip speed.

    μ_s is the authored `mu` and μ_d = `contact_mu_dynamic_ratio` · μ_s. The
    curve is evaluated at the lagged tangential speed v_T0, so `mu_net` is a
    per-step constant and the step objective stays convex. It equals μ_s at zero
    slip and μ_d well past the transition at 10 v_s, with v_s the stiction
    tolerance.
    """
    loaded = fixtures.free_cube(
        device=device,
        rigid_contact_max=MAX_CONTACT * NUM_ENVS,
        num_worlds=NUM_ENVS,
    )
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    joint_q = state.joint_q.numpy()
    for env in range(NUM_ENVS):
        joint_q[env * 7 : env * 7 + 7] = [*CUBE_XY, CUBE_Z, 0.0, 0.0, 0.0, 1.0]
    state.joint_q.assign(joint_q)

    vs = DrakeParams().contact_stiction_tolerance
    ratio = 1.0 / 3.0

    mu, stuck = _mu_net_at_slip(device, model, state, control, 0.0, ratio)
    np.testing.assert_allclose(stuck, mu, rtol=1e-6)

    _, knee = _mu_net_at_slip(device, model, state, control, 10.0 * vs, ratio)
    weight_at_knee = 1.0 / (1.0 + 10.0 / np.sqrt(101.0))
    np.testing.assert_allclose(
        knee, (ratio + (1.0 - ratio) * weight_at_knee) * mu, rtol=1e-6
    )

    _, sliding = _mu_net_at_slip(
        device, model, state, control, 1000.0 * vs, ratio
    )
    np.testing.assert_allclose(sliding, ratio * mu, rtol=1e-2)
    assert np.all(stuck > knee) and np.all(knee > sliding)

    # A ratio of 1 is a single Coulomb coefficient, so the interpolation vanishes.
    for vt in (0.0, 10.0 * vs, 1000.0 * vs):
        mu, mu_net = _mu_net_at_slip(device, model, state, control, vt, 1.0)
        np.testing.assert_allclose(mu_net, mu, rtol=1e-12)

    for low_ratio in (0.001, 1.0e-8):
        for vt in (0.0, 9.0 * vs, 10.0 * vs, 11.0 * vs, 1.0e6 * vs):
            mu, mu_net = _mu_net_at_slip(
                device, model, state, control, vt, low_ratio
            )
            test.assertTrue(np.all(mu_net >= low_ratio * mu))
            test.assertTrue(np.all(mu_net <= mu))

    # A ratio outside (0, 1] is not a Stribeck curve and is rejected at construction.
    for bad in (0.0, -0.5, 1.5):
        with test.assertRaisesRegex(ValueError, "contact_mu_dynamic_ratio"):
            replace(DrakeParams(), contact_mu_dynamic_ratio=bad)


def test_hydroelastic_uses_exported_stiffness(test, device):
    """Hydroelastic stiffness is used unchanged; f_e0 is the face force.

    For a linear pressure law p = κ·depth over a face of area a_e, Newton's SDF
    pipeline reports k_s = a_e p / depth = a_e κ, so f_e0 = k_s·depth = a_e p is
    the standing face force.
    """
    _loaded, model, state, control, device = _scene(device)
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    entries = _corner_entries(ground_shape, cube_shapes, range(NUM_ENVS))

    area, pressure, depth = 0.01, 1000.0, 0.001  # consistent with CUBE_Z
    g = pressure / depth
    exported = area * pressure / depth
    contacts = fixtures.make_contacts(
        device, MAX_CONTACT * NUM_ENVS, entries, stiffness=exported
    )
    result, _dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)

    np.testing.assert_allclose(
        result.pair_phi0.numpy()[:, :4], -depth, atol=1e-8
    )
    np.testing.assert_allclose(
        result.pair_stiffness.numpy()[:, :4], area * g, rtol=1e-6
    )
    np.testing.assert_allclose(
        result.pair_fe0.numpy()[:, :4], area * pressure, rtol=1e-5
    )


def test_fe0_is_signed_for_separated_contacts(test, device):
    """f_e0 = -k_s φ keeps its sign when separated; f_N0 clamps to zero.

    Newton reports contacts inside a margin band whose surfaces are still
    separated (φ > 0). The normal law clamps the elastic impulse as (f_e0 - h
    k_s v_N)₊, so a closing gap still acts; the friction normal force f_N0 is
    clamped separately.
    """
    _loaded, model, state, control, device = _scene(device)
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    cube_shape = cube_shapes[0]  # env 0 (one body per env)

    # Ground witness at world z = 0, cube witness in the cube's local frame
    # (identity rotation at rest), so phi0 = CUBE_Z + local_z with a +z normal.
    pen_local_z = -CUBE_HALF  # phi0 = -0.001 (penetrating)
    sep_local_z = -CUBE_HALF + 0.003  # phi0 = +0.002 (separated)
    entries = [
        (
            ground_shape,
            cube_shape,
            (CUBE_XY[0] - CUBE_HALF, CUBE_XY[1] - CUBE_HALF, 0.0),
            (-CUBE_HALF, -CUBE_HALF, pen_local_z),
            (0.0, 0.0, 1.0),
        ),
        (
            ground_shape,
            cube_shape,
            (CUBE_XY[0] + CUBE_HALF, CUBE_XY[1] + CUBE_HALF, 0.0),
            (CUBE_HALF, CUBE_HALF, sep_local_z),
            (0.0, 0.0, 1.0),
        ),
    ]
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    result, _dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)

    assert int(result.env_pair_total.numpy()[0]) == 2
    phi0 = result.pair_phi0.numpy()[0, :2]
    fe0 = result.pair_fe0.numpy()[0, :2]
    fn0 = result.pair_fn0.numpy()[0, :2]

    np.testing.assert_allclose(np.sort(phi0), [-0.001, 0.002], atol=1e-6)
    np.testing.assert_allclose(
        fe0, -patches["contact"].config.contact_stiffness * phi0, rtol=1e-9
    )

    sep = phi0 > 0.0
    assert int(sep.sum()) == 1
    assert fe0[sep][0] < 0.0  # Separated: signed (negative) elastic force.
    assert fn0[sep][0] == 0.0  # Separated: friction normal force clamped to 0.
    assert fe0[~sep][0] > 0.0  # Penetrating: positive elastic force.


def test_witness_points_are_shifted_onto_the_effective_surfaces(test, device):
    """The contact point is the midpoint of the surface witnesses.

    Not the midpoint of Newton's core points.

    A sphere's or capsule's witness point is its center, with the radius folded
    into `rigid_contact_margin`, and every shape's is its authored margin behind
    the effective surface. The raw midpoint would shorten the friction lever
    arm; the depth is the surface separation either way.
    """
    _loaded, model, state, control, device = _scene(device)
    patches = _build(model)
    ground_shape, cube_shapes = fixtures.find_shapes(model)
    cube_shape = cube_shapes[0]  # env 0 (one body per env)

    m0, m1 = 0.02, 0.05  # ground "radius + margin", cube "radius + margin"
    # Core witnesses sit behind the effective surfaces: the ground's m0 below
    # z = 0, the cube's m1 above the face it stands in for. The face is placed
    # 1 mm above the ground's effective surface (world z = +0.001).
    face_world_z = 0.001
    cube_local_z = face_world_z - CUBE_Z + m1
    entries = [
        (
            ground_shape,
            cube_shape,
            (CUBE_XY[0], CUBE_XY[1], -m0),
            (0.0, 0.0, cube_local_z),
            (0.0, 0.0, 1.0),
        ),
    ]
    contacts = fixtures.make_contacts(device, MAX_CONTACT * NUM_ENVS, entries)
    contacts.rigid_contact_margin0.fill_(m0)
    contacts.rigid_contact_margin1.fill_(m1)
    result, _dyn = fixtures.compute_patches(
        patches, state, contacts, control=control, dt=DT
    )
    wp.synchronize_device(device)

    assert int(result.env_pair_total.numpy()[0]) == 1
    # Depth: the effective surfaces are 1 mm apart.
    np.testing.assert_allclose(
        result.pair_phi0.numpy()[0, 0], face_world_z, atol=1e-6
    )
    # Contact point: the midpoint of the surface witnesses (z = 0 and
    # z = face_world_z) relative to the cube's COM at CUBE_Z. The core-point
    # midpoint would be (m1 - m0)/2 = 1.5 cm higher.
    p_BC = result.pair_p_BcmC_W.numpy()[0, 0]
    np.testing.assert_allclose(
        p_BC, [0.0, 0.0, 0.5 * face_world_z - CUBE_Z], atol=1e-6
    )


# --- collision filtering ----------------------------------------------------


def test_normalize_filter_pairs(test, _device):
    """Every input form of filter pairs normalizes to one symmetric set."""
    expected = {(1, 2), (2, 1), (3, 4), (4, 3)}
    assert (
        normalize_filter_pairs(np.array([[1, 2], [3, 4]], dtype=np.int32))
        == expected
    )
    assert normalize_filter_pairs([(1, 2), (3, 4)]) == expected
    assert normalize_filter_pairs({(1, 2), (3, 4)}) == expected
    assert normalize_filter_pairs(None) == set()
    assert normalize_filter_pairs(np.empty((0, 2), dtype=np.int32)) == set()
    # Newton stores one ordering only; membership works both ways.
    both = normalize_filter_pairs(np.array([[7, 3]], dtype=np.int32))
    assert (7, 3) in both and (3, 7) in both


def test_filter_pair_accessor_matches_newton(test, device):
    """The patch table reads exclusions from Newton's shape-pair accessor."""
    scene = fixtures.two_cubes(
        device=device, num_worlds=1, rigid_contact_max=16
    )
    model = scene.newton_model

    assert model.shape_collision_group is not None, (
        "fixture carries no collision groups"
    )
    assert normalize_filter_pairs(
        shape_collision_filter_pairs(model)
    ) == normalize_filter_pairs(model.shape_collision_filter_pairs_array())


def test_patch_table_unions_distinct_world_filters(test, device):
    scene = newton.ModelBuilder()
    for excluded in ((0, 1), (0, 1), (1, 2)):
        world = newton.ModelBuilder()
        for _ in range(3):
            body = world.add_body()
            world.add_shape_sphere(body, radius=0.1)
        world.add_shape_collision_filter_pair(*excluded)
        scene.add_world(world)
    ground = scene.add_ground_plane()
    for shape in (0, 3, 6, 1):
        scene.add_shape_collision_filter_pair(ground, shape)
    contact = _build(scene.finalize(device=device))["contact"]
    expected = [(-1, 1), (-1, 2), (0, 1), (0, 2), (1, 2)]
    np.testing.assert_array_equal(contact._patch_table.local_pairs, expected)


def test_parallel_patch_slots_preserve_order_and_capacity(test, device):
    active = np.zeros((2, 131), dtype=np.int32)
    active[0, [3, 31, 32, 65, 129]] = 1
    active[1, [7, 130]] = 1
    slots = BodyPairSlots()
    slots.env_active_count = wp.zeros(2, dtype=int, device=device)
    slots.body_a_local = wp.zeros((2, 5), dtype=int, device=device)
    slots.body_b_local = wp.zeros_like(slots.body_a_local)
    roles = wp.array(np.arange(131, dtype=np.int32), device=device)
    mapping = wp.full((2, 131), -1, dtype=int, device=device)
    wp.launch_tiled(
        drake_assign_patch_slots_tiled,
        dim=2,
        block_dim=32,
        device=device,
        inputs=[
            1,
            131,
            4,
            slots,
            wp.array(active, device=device),
            roles,
            roles,
            mapping,
        ],
    )
    expected = np.full_like(active, -1)
    expected[0, [3, 31, 32, 65]] = [1, 2, 3, 4]
    expected[1, [7, 130]] = [1, 2]
    np.testing.assert_array_equal(mapping.numpy(), expected)
    np.testing.assert_array_equal(slots.env_active_count.numpy(), [5, 3])
    np.testing.assert_array_equal(
        slots.body_b_local.numpy()[0, 1:], [3, 31, 32, 65]
    )


def test_filtering_shrinks_the_patch_table(test, device):
    """Filtered pairs get no slot, shrinking the solve buffers."""
    n = 5
    filtered = _build(
        fixtures.revolute_chain(n, filter_self=True, device=device), 64
    )
    unfiltered = _build(
        fixtures.revolute_chain(n, filter_self=False, device=device), 64
    )

    # Newton filters joint-adjacent link pairs, so the unfiltered chain has
    # (n-1) of the C(n,2) self-pairs removed; the explicit filters remove the
    # rest. Ground contributes one candidate pair per link in both.
    self_pairs = n * (n - 1) // 2 - (n - 1)
    assert filtered["contact"].num_pairs == n, (
        "only link-vs-ground pairs should survive"
    )
    assert unfiltered["contact"].num_pairs == n + self_pairs

    # The per-patch pools are [E, P], so their shapes follow P.
    config = replace(DrakeParams(), max_rigid_contacts=64)
    small = DrakeConvexSolve(filtered.dynamics, filtered, config=config)
    big = DrakeConvexSolve(unfiltered.dynamics, unfiltered, config=config)
    assert small.pool["G_ww"].shape[1] == filtered["contact"].num_patches
    assert big.pool["G_ww"].shape[1] == unfiltered["contact"].num_patches
    assert filtered["contact"].num_patches < unfiltered["contact"].num_patches


def test_per_env_static_collider_does_not_make_the_table_quadratic(
    test, device
):
    """One static collider per env does not make the pair enumeration O(envs^2).

    Every static shape sits on body -1, so all of them fold an env shape onto
    the same local pair and the table cannot depend on how many there are. The
    time budget is loose; it only distinguishes the reduced sweep from a
    quadratic one.
    """
    num_worlds = 1024
    with_table = fixtures.cube_on_static_table(
        device=device, num_worlds=num_worlds
    )
    without = fixtures.cube_on_static_table(
        table=False, device=device, num_worlds=num_worlds
    )

    start = time.perf_counter()
    built = _build(with_table.newton_model)
    elapsed = time.perf_counter() - start

    plain = _build(without.newton_model)
    assert built["contact"].num_pairs == plain["contact"].num_pairs, (
        "static colliders changed the pair count"
    )
    assert built["contact"].num_patches == plain["contact"].num_patches
    np.testing.assert_array_equal(
        built["contact"].pair_body_b_local.numpy(),
        plain["contact"].pair_body_b_local.numpy(),
    )
    np.testing.assert_array_equal(
        built["contact"].pair_body_a_local.numpy(),
        plain["contact"].pair_body_a_local.numpy(),
    )
    assert elapsed < 2.0, (
        f"patch table took {elapsed:.1f}s for {num_worlds} envs"
    )


def test_no_reported_contact_is_dropped(test, device):
    """Every contact the collision pipeline reports lands in a patch slot.

    A body pair excluded from the table gets no slot, so a contact on it
    would be discarded. A filtered scene is run through the collision pipeline
    and every contact accounted for.
    """
    max_contact = 64
    model = fixtures.revolute_chain(5, filter_self=True, device=device)
    state = model.state()
    control = model.control()
    pipeline = newton.CollisionPipeline(model, rigid_contact_max=max_contact)
    contacts = pipeline.contacts()
    solver = SolverDrake(
        model, config=replace(DrakeParams(), max_rigid_contacts=max_contact)
    )

    s0, s1 = state, model.state()
    saw_contact = False
    for _ in range(120):
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, 0.005)
        s0, s1 = s1, s0
        wp.synchronize_device(device)
        reported = int(contacts.rigid_contact_count.numpy()[0])
        placed = int(solver.contact.data.env_pair_total.numpy().sum())
        assert placed == reported, (
            f"{reported - placed} contact(s) fell outside the patch table"
        )
        saw_contact = saw_contact or reported > 0
    assert saw_contact, "scene never produced contact; the test proved nothing"


def test_contact_scan_is_bounded_by_newtons_arrays(test, device):
    """The contact scan is bounded by Newton's contact array length.

    It is not bounded by `max_rigid_contacts`.

    `CollisionPipeline(rigid_contact_max=N)` allocates N contact slots in
    total, while `DrakeParams.max_rigid_contacts` is a per-world budget,
    so `max_rigid_contacts * num_worlds` can exceed the array length. Newton
    also lets `rigid_contact_count` count past its capacity on CUDA, so the
    count does not bound the scan either; scanning past the arrays reads out
    of bounds.
    """
    num_worlds = 2
    pipeline_capacity = 32
    per_world_budget = (
        64  # Times num_worlds = 128, four times the pipeline's arrays.
    )

    scene = fixtures.branching_tree(
        depth=3,
        branch=4,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=pipeline_capacity,
    )
    model = scene.newton_model
    pipeline = newton.CollisionPipeline(
        model, rigid_contact_max=pipeline_capacity
    )
    contacts = pipeline.contacts()
    assert len(contacts.rigid_contact_shape0) == pipeline_capacity
    assert per_world_budget * num_worlds > pipeline_capacity, (
        "budget must exceed the arrays"
    )

    solver = SolverDrake(
        model,
        config=replace(DrakeParams(), max_rigid_contacts=per_world_budget),
    )
    s0, s1 = scene.newton_state, model.state()
    s0.clear_forces()
    pipeline.collide(s0, contacts)
    wp.synchronize_device(device)

    # Newton's CUDA narrow phase counts past capacity; on the CPU the count
    # saturates at it. Either way the scene must fill the arrays.
    reported = int(contacts.rigid_contact_count.numpy()[0])
    if device.is_cuda:
        assert reported > pipeline_capacity, (
            "scene did not overflow the pipeline; the test proved nothing"
        )
    else:
        assert reported == pipeline_capacity, (
            "scene did not fill the pipeline; the test proved nothing"
        )

    solver.step(s0, s1, scene.newton_control, contacts, DT)
    wp.synchronize_device(device)

    scanned = solver.contact._last_scatter_dim
    assert scanned <= pipeline_capacity, (
        f"scanned {scanned} slots of a {pipeline_capacity}-element contact array"
    )
    # Truncated, not corrupted.
    placed = int(solver.contact.data.env_pair_total.numpy().sum())
    assert 0 < placed <= pipeline_capacity
    assert np.all(np.isfinite(s1.body_qd.numpy()))


def test_contact_scan_uses_the_full_drake_budget_when_arrays_allow(
    test, device
):
    """`max_rigid_contacts * num_worlds` bounds the scan when smaller.

    That is, when Newton's arrays are larger than the budget.
    """
    num_worlds = 2
    per_world_budget = 16
    pipeline_capacity = 512  # Far above the solver budget.

    scene = fixtures.branching_tree(
        depth=2,
        branch=2,
        num_worlds=num_worlds,
        device=device,
        rigid_contact_max=pipeline_capacity,
    )
    model = scene.newton_model
    pipeline = newton.CollisionPipeline(
        model, rigid_contact_max=pipeline_capacity
    )
    contacts = pipeline.contacts()
    solver = SolverDrake(
        model,
        config=replace(DrakeParams(), max_rigid_contacts=per_world_budget),
    )

    s0, s1 = scene.newton_state, model.state()
    s0.clear_forces()
    pipeline.collide(s0, contacts)
    solver.step(s0, s1, scene.newton_control, contacts, DT)
    wp.synchronize_device(device)

    assert solver.contact._last_scatter_dim == per_world_budget * num_worlds


def test_lagged_friction_and_normal_force_follow_the_relative_velocity(
    test, device
):
    """The lagged μ and f_N0 use the contact's relative velocity, A spinning.

    The lower cube is the A body and spins about the horizontal y axis while
    the upper cube rests. At a contact C the relative velocity is
    v_B + ω_B × p_BC - (v_A + ω_A × p_AC), with p_AC = p_AcmBcm + p_BC, so the
    spin of A reaches C through the lever arm from A's center. The slip speed
    sits inside the Stribeck transition, where μ changes quickly with it, and
    the dissipation couples the normal speed into f_N0. Both stored values are
    compared with float64 references built from the pair data alone.
    """
    half = 0.02
    omega_y = 0.04
    config = replace(
        DrakeParams(), max_rigid_contacts=16, contact_mu_dynamic_ratio=0.5
    )
    tolerance = config.contact_stiction_tolerance
    loaded = fixtures.two_cubes(
        device=device, num_worlds=1, rigid_contact_max=16
    )
    model, state, control = (
        loaded.newton_model,
        loaded.newton_state,
        loaded.newton_control,
    )
    joint_q = state.joint_q.numpy()
    joint_q[0:7] = [0.0, 0.0, 0.019, 0.0, 0.0, 0.0, 1.0]
    joint_q[7:14] = [0.0, 0.0, 0.058, 0.0, 0.0, 0.0, 1.0]
    joint_qd = np.zeros_like(state.joint_qd.numpy())
    joint_qd[3:6] = [0.0, omega_y, 0.0]
    state.joint_q.assign(joint_q)
    state.joint_qd.assign(joint_qd)

    _ground, body_shape = fixtures.find_shapes(model)
    entries = [
        (
            body_shape[0],
            body_shape[1],
            (sx * half, sy * half, half),
            (sx * half, sy * half, -half),
            (0.0, 0.0, 1.0),
        )
        for sx in (-1.0, 1.0)
        for sy in (-1.0, 1.0)
    ]
    contacts = fixtures.make_contacts(
        device, 16, entries, stiffness=[1.0e4] * len(entries)
    )
    pairs = fixtures.build_patches(model, config)
    data, _dyn = fixtures.compute_patches(
        pairs, state, contacts, control=control, dt=0.005
    )

    count = int(data.env_pair_total.numpy()[0])
    assert count == len(entries)
    patch = data.pair_patch.numpy()[0]
    p_AcmBcm = pairs.slots.p_AcmBcm_W.numpy()[0]
    p_BC = data.pair_p_BcmC_W.numpy()[0].astype(np.float64)
    normal = data.pair_nhat_AB_W.numpy()[0].astype(np.float64)
    fe0 = data.pair_fe0.numpy()[0].astype(np.float64)
    dissipation = data.pair_dissipation.numpy()[0].astype(np.float64)
    mu_s = data.pair_mu.numpy()[0].astype(np.float64)
    mu_d = data.pair_mu_dynamic.numpy()[0].astype(np.float64)
    assert np.all(mu_s[:count] > mu_d[:count] + 0.01)
    assert np.all(dissipation[:count] > 0.0)
    assert np.all(fe0[:count] > 0.0)

    omega_a = np.array([0.0, omega_y, 0.0])
    sig10 = 10.0 / np.sqrt(101.0)
    expected_mu, expected_fn0, slips = [], [], []
    for j in range(count):
        p_ac = p_AcmBcm[patch[j]].astype(np.float64) + p_BC[j]
        v_rel = -np.cross(omega_a, p_ac)
        v_n = float(normal[j] @ v_rel)
        slip = np.linalg.norm(v_rel - v_n * normal[j]) / tolerance
        slips.append(slip)
        x = slip - 10.0
        weight = (1.0 - x / np.sqrt(1.0 + x * x)) / (1.0 + sig10)
        expected_mu.append((mu_s[j] - mu_d[j]) * weight + mu_d[j])
        expected_fn0.append(
            max(fe0[j], 0.0) * max(1.0 - dissipation[j] * v_n, 0.0)
        )
    assert all(2.0 < slip < 15.0 for slip in slips), slips
    np.testing.assert_allclose(
        data.pair_mu_net.numpy()[0][:count], expected_mu, rtol=1e-4
    )
    np.testing.assert_allclose(
        data.pair_fn0.numpy()[0][:count], expected_fn0, rtol=1e-4
    )


devices = get_test_devices()

add_function_test(
    TestDrakePatchBuilder,
    "test_patch_table_topology",
    test_patch_table_topology,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_witness_points_are_shifted_onto_the_effective_surfaces",
    test_witness_points_are_shifted_onto_the_effective_surfaces,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_contacts_group_into_one_patch_per_env",
    test_contacts_group_into_one_patch_per_env,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_env_isolation",
    test_env_isolation,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_truncation_clamps_counts",
    test_truncation_clamps_counts,
    devices=devices,
    # The test provokes a SolverDrake warning (a dropped contact), so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_pair_geometry_and_materials",
    test_pair_geometry_and_materials,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_stribeck_interpolates_static_to_dynamic",
    test_stribeck_interpolates_static_to_dynamic,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_hydroelastic_uses_exported_stiffness",
    test_hydroelastic_uses_exported_stiffness,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_fe0_is_signed_for_separated_contacts",
    test_fe0_is_signed_for_separated_contacts,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_normalize_filter_pairs",
    test_normalize_filter_pairs,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_filter_pair_accessor_matches_newton",
    test_filter_pair_accessor_matches_newton,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_patch_table_unions_distinct_world_filters",
    test_patch_table_unions_distinct_world_filters,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_parallel_patch_slots_preserve_order_and_capacity",
    test_parallel_patch_slots_preserve_order_and_capacity,
    devices=[device for device in devices if device.is_cuda],
)
add_function_test(
    TestDrakePatchBuilder,
    "test_filtering_shrinks_the_patch_table",
    test_filtering_shrinks_the_patch_table,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_per_env_static_collider_does_not_make_the_table_quadratic",
    test_per_env_static_collider_does_not_make_the_table_quadratic,
    devices=devices,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_no_reported_contact_is_dropped",
    test_no_reported_contact_is_dropped,
    devices=devices,
    # The test provokes a SolverDrake warning (a dropped contact), so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_contact_scan_is_bounded_by_newtons_arrays",
    test_contact_scan_is_bounded_by_newtons_arrays,
    devices=devices,
    # The test provokes a SolverDrake warning (a dropped contact), so the output check is off.
    check_output=False,
)
add_function_test(
    TestDrakePatchBuilder,
    "test_contact_scan_uses_the_full_drake_budget_when_arrays_allow",
    test_contact_scan_uses_the_full_drake_budget_when_arrays_allow,
    devices=devices,
    # The test provokes a SolverDrake warning (a dropped contact), so the output check is off.
    check_output=False,
)


add_function_test(
    TestDrakePatchBuilder,
    "test_lagged_friction_and_normal_force_follow_the_relative_velocity",
    test_lagged_friction_and_normal_force_follow_the_relative_velocity,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)

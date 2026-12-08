"""Block-split evaluation of large contact patches.

`eval_patch_quantities` gives a patch with more than
`BLOCK_PATCH_MIN_CONTACTS` contacts to a whole block, which sums the
contacts lane by lane and adds the partial sums with `wp.tile_sum`. The
result must equal the one-thread loop `eval_patch` up to the summation
order, and `eval_patch_per_slot` must equal it exactly, for a patch on the
world (A = -1) and for one between two dynamic bodies, with every contact's
impulse written alike.
"""

import unittest

import numpy as np
import warp as wp

import fixtures
from drake_warp import DrakeParams
from drake_warp.constraints.contact.data import ContactData
from drake_warp.constraints.contact.kernels import (
    BLOCK_PATCH_MIN_CONTACTS,
    eval_patch,
    eval_patch_per_slot,
    eval_patch_quantities,
)
from drake_warp.constraints.pairs import BodyPairSlots
from unittest_utils import add_function_test, get_test_devices


class TestContactPatchEval(unittest.TestCase):
    pass


@wp.kernel
def _eval_serial(
    pairs: BodyPairSlots,
    c: ContactData,
    dt: wp.float32,
    V_WBcm_W: wp.array[wp.spatial_vector],
    slot_cost: wp.array2d[wp.float32],
    Gamma_BBcm_W: wp.array2d[wp.spatial_vector],
    minus_Gamma_AAcm_W: wp.array2d[wp.spatial_vector],
    G_ww: wp.array2d[wp.mat33],
    G_wv: wp.array2d[wp.mat33],
    G_vv: wp.array2d[wp.mat33],
    pair_gamma_W: wp.array2d[wp.vec3],
):
    env, p = wp.tid()
    if p < c.slot_base or p >= pairs.env_active_count[env]:
        return
    eval_patch(
        env,
        p,
        pairs,
        c,
        dt,
        V_WBcm_W,
        slot_cost,
        Gamma_BBcm_W,
        minus_Gamma_AAcm_W,
        G_ww,
        G_wv,
        G_vv,
        pair_gamma_W,
    )


# Contacts per patch: past the block threshold on both ground patches, and
# below it on the cube-on-cube patch.
GROUND_CONTACTS = 3 * BLOCK_PATCH_MIN_CONTACTS + 5
STACK_CONTACTS = 7
DT = 0.005


def _entries(model, rng):
    shape_body = model.shape_body.numpy()
    ground = int(np.flatnonzero(shape_body < 0)[0])
    lower, upper = (int(np.flatnonzero(shape_body == b)[0]) for b in (0, 1))
    entries = []

    def add(s0, s1, n, count):
        for _ in range(count):
            x = rng.uniform(-0.02, 0.02, size=3)
            nv = np.asarray(n) + rng.normal(scale=0.2, size=3)
            nv /= np.linalg.norm(nv)
            # Point 1 lies inside shape 0's side of the normal: penetration.
            depth = rng.uniform(1e-4, 2e-3)
            entries.append((s0, s1, tuple(x), tuple(x - depth * nv), tuple(nv)))

    add(ground, lower, (0, 0, 1), GROUND_CONTACTS)
    add(ground, upper, (0, 0, 1), GROUND_CONTACTS)
    add(lower, upper, (0, 0, 1), STACK_CONTACTS)
    return entries


def test_block_and_serial_patch_evaluation_agree(test, device):
    scene = fixtures.two_cubes(num_worlds=2, device=device)
    model = scene.newton_model
    rng = np.random.default_rng(7)
    entries = _entries(model, rng)
    capacity = len(entries)
    contacts = fixtures.make_contacts(
        device, capacity, entries, stiffness=[3.0e4] * capacity
    )
    pairs = fixtures.build_patches(
        model, DrakeParams(max_rigid_contacts=capacity)
    )
    fixtures.compute_patches(
        pairs,
        scene.newton_state,
        contacts,
        control=scene.newton_control,
        dt=DT,
    )
    contact = pairs["contact"]
    data = contact.data
    counts = data.patch_pair_count_eff.numpy()
    test.assertGreater(counts.max(), BLOCK_PATCH_MIN_CONTACTS)
    test.assertTrue(np.any((counts > 0) & (counts <= BLOCK_PATCH_MIN_CONTACTS)))

    E, S = counts.shape
    V = rng.normal(scale=0.3, size=(model.body_count, 6)).astype(np.float32)
    V_WBcm_W = wp.array(V, dtype=wp.spatial_vector, device=device)
    active = wp.ones(E, dtype=int, device=device)

    def outputs():
        C = contact.pair_gamma_W.shape[1]
        return [
            wp.zeros((E, S), dtype=wp.float32, device=device),
            wp.zeros((E, S), dtype=wp.spatial_vector, device=device),
            wp.zeros((E, S), dtype=wp.spatial_vector, device=device),
            wp.zeros((E, S), dtype=wp.mat33, device=device),
            wp.zeros((E, S), dtype=wp.mat33, device=device),
            wp.zeros((E, S), dtype=wp.mat33, device=device),
            wp.zeros((E, C), dtype=wp.vec3, device=device),
        ]

    serial, block = outputs(), outputs()
    wp.launch(
        _eval_serial,
        dim=(E, S),
        inputs=[pairs.slots, data, DT, V_WBcm_W, *serial],
        device=device,
    )
    for block_dim in (32, 64):
        for a in block:
            a.zero_()
        wp.launch_tiled(
            eval_patch_quantities,
            dim=E,
            inputs=[active, pairs.slots, data, DT, V_WBcm_W, *block],
            block_dim=block_dim,
            device=device,
        )
        names = ("cost", "Gamma_B", "-Gamma_A", "G_ww", "G_wv", "G_vv")
        for name, ref, got in zip(names, serial, block, strict=False):
            r, g = ref.numpy(), got.numpy()
            scale = np.abs(r).max()
            test.assertGreater(scale, 0.0, name)
            np.testing.assert_allclose(
                g,
                r,
                rtol=1e-5,
                atol=1e-5 * scale,
                err_msg=f"{name}, block {block_dim}",
            )
        np.testing.assert_array_equal(block[-1].numpy(), serial[-1].numpy())

    # The per-slot launch is the serial loop itself.
    per_slot = outputs()
    wp.launch(
        eval_patch_per_slot,
        dim=(E, S),
        inputs=[active, pairs.slots, data, DT, V_WBcm_W, *per_slot],
        device=device,
    )
    for ref, got in zip(serial, per_slot, strict=True):
        np.testing.assert_array_equal(got.numpy(), ref.numpy())


add_function_test(
    TestContactPatchEval,
    "test_block_and_serial_patch_evaluation_agree",
    test_block_and_serial_patch_evaluation_agree,
    devices=get_test_devices(),
)


if __name__ == "__main__":
    unittest.main()

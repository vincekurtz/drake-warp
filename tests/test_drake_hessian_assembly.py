"""Agreement of the two Hessian assemblies in `solve/assembly.py`.

Both assemble

    H = A + Σ_s J_sᵀ G_s J_s + diag(dof_hdiag),

where s runs over body-pair slots, J_s is a slot's 6 x n Jacobian, G_s its 6x6
curvature, and `dof_hdiag` the diagonal curvature of the DOF constraints.
`make_tiled_hessian_assembly` builds one world per cooperative tile, staging its
GEMM operands in shared memory; `pack_pair_hessian_products` plus
`hessian_from_products` is the thread-per-entry path for worlds too wide for
that tile. `solve/sizing.py` routes a model to one or the other by dof count and
slot count, so both paths must produce the same matrix, Jacobi row scales and
scaled right-hand side across the routed range.

Both kernels are launched directly on the pools one solver step leaves behind,
so only the assemblies are compared. A float64 contraction of the packed
operands is the reference for models without couplers.
"""

from __future__ import annotations

import unittest
from unittest.mock import patch

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.math.linalg import make_padded_solve_kernels
from drake_warp.params import DrakeParams
from drake_warp.solve.assembly import make_tiled_hessian_assembly
from drake_warp.solve.sizing import (
    HESSIAN_TILE_SHARED_BYTES,
    HESSIAN_TILE_THREADS,
    device_block_dim,
    hessian_k_block,
)
from unittest_utils import add_function_test, get_test_devices


class TestDrakeHessianAssembly(unittest.TestCase):
    """See the module docstring."""


DT = 1.0 / 60.0
SENTINEL = 7.0


def _chain_on_ground(
    num_links: int,
    *,
    num_worlds: int,
    device,
    colliding_links: int | None = None,
    mimic: bool = False,
) -> newton.Model:
    """A free-rooted revolute chain along x, slightly into the ground.

    `colliding_links` caps how many links carry a collision shape, which sets
    the slot count S and with it the assembly's k-block. Self-collision is
    filtered so S equals the number of ground patches.
    """
    if colliding_links is None:
        colliding_links = num_links
    half = 0.05
    w = newton.ModelBuilder()
    joints, shapes = [], []
    parent = -1
    for i in range(num_links):
        collide = i < colliding_links
        cfg = newton.ModelBuilder.ShapeConfig(
            density=500.0, mu=0.6, has_shape_collision=collide
        )
        link = w.add_link(
            xform=wp.transform(
                wp.vec3(2.0 * half * i, 0.0, half - 1.0e-3), wp.quat_identity()
            )
        )
        shapes.append(w.add_shape_box(link, hx=half, hy=half, hz=half, cfg=cfg))
        if parent < 0:
            joints.append(w.add_joint_free(child=link))
        else:
            joints.append(
                w.add_joint_revolute(
                    parent=parent,
                    child=link,
                    axis=wp.vec3(0.0, 1.0, 0.0),
                    parent_xform=wp.transform(
                        wp.vec3(2.0 * half, 0.0, 0.0), wp.quat_identity()
                    ),
                )
            )
        parent = link
    if mimic:
        w.set_joint_mimic(joints[-1], joints[-2], coeffs=(0.0, 2.0))
    w.add_articulation(joints, label="chain")
    for i in range(num_links):
        for j in range(i + 1, num_links):
            w.add_shape_collision_filter_pair(shapes[i], shapes[j])
    scene = newton.ModelBuilder()
    scene.replicate(w, num_worlds, spacing=(0.0, 1.0, 0.0))
    scene.add_ground_plane()
    return scene.finalize(device=device)


# Contact points a box resting on the ground can report, with headroom: the
# per-world and pipeline budgets are both sized from it so nothing is dropped.
CONTACTS_PER_BOX = 16


def _stepped_solver(
    model, *, rigid_contact_max: int | None, dt: float = DT, config=None
) -> SolverDrake:
    """Construct a solver and step it once so every pool holds a solved state.

    The assemblies read the per-slot `G` blocks, `dof_hdiag`, `grad`, the slot
    table and the dynamics result as the last state evaluation left them.
    `rigid_contact_max` is the pipeline's total budget and also the solver's
    per-world budget, so no world can overflow it.
    """
    if config is None:
        config = DrakeParams(max_rigid_contacts=rigid_contact_max or 8)
    solver = SolverDrake(model, config=config)
    state_0, state_1 = model.state(), model.state()
    control = model.control()
    newton.eval_fk(model, state_0.joint_q, state_0.joint_qd, state_0)
    contacts = None
    if rigid_contact_max:
        pipeline = newton.CollisionPipeline(
            model, rigid_contact_max=rigid_contact_max
        )
        contacts = pipeline.contacts()
        pipeline.collide(state_0, contacts)
    state_0.clear_forces()
    solver.step(state_0, state_1, control, contacts, dt)
    return solver


def _outputs(solver, fill: float):
    """Fresh solve-space output arrays for one assembly, filled with `fill`."""
    solve = solver.convex_solve
    E, n = solve.num_envs, solve.dense_dof
    dev = solve.device
    return {
        "hessian": wp.full((E, n, n), fill, dtype=wp.float32, device=dev),
        "scale": wp.full((E, n), fill, dtype=wp.float32, device=dev),
        "rhs": wp.full((E, n, 1), fill, dtype=wp.float32, device=dev),
    }


def _assemble_tiled(solver, active, out) -> None:
    """Launch the tiled assembly on the solver's current pools into `out`.

    Like the solver, it assembles in the dense solve space.
    """
    solve = solver.convex_solve
    dyn = solver.last_dynamics_result
    n, S = solve.dense_dof, solve.num_slots
    block_dim = device_block_dim(solve.device, HESSIAN_TILE_THREADS)
    if solve._tiled_solve is not None:
        kernel = solve._tiled_solve[0]
    else:
        kernel = make_tiled_hessian_assembly(
            n,
            hessian_k_block(6 * S),
            block_dim,
            solve.constraints.CliquePayload,
            solve.constraints.clique_hessian_scatter,
        )
    wp.launch_tiled(
        kernel,
        dim=solve.num_envs,
        inputs=[
            active,
            solve.slots,
            solve.span_b,
            solve.span_a,
            dyn,
            solve.dense_dofs,
            solve.dof_dense,
            solve._a_dense(dyn),
            solve.pool["G_ww"],
            solve.pool["G_wv"],
            solve.pool["G_vv"],
            solve.hdiag_dense,
            solve.constraints.clique_payload,
            solve.constraints.row_hessian,
            solve.grad_dense,
            out["hessian"],
            out["scale"],
            out["rhs"],
        ],
        block_dim=block_dim,
        device=solve.device,
    )


def _assemble_per_entry(
    solver, active, out, *, rel_shift: float = 0.0, fill: float = SENTINEL
):
    """Launch pack, row scales and the thread-per-entry assembly into `out`.

    Returns the packed operands and the scaled `chol_a` it also writes, so a
    caller can contract the operands independently or inspect the shift.
    """
    solve = solver.convex_solve
    dyn = solver.last_dynamics_result
    E, n, S = solve.num_envs, solve.dense_dof, solve.num_slots
    dev = solve.device
    scale_and_rhs = make_padded_solve_kernels()[1]
    J_pack = wp.full((E, 6 * S, n), fill, dtype=wp.float32, device=dev)
    GJ_pack = wp.full((E, 6 * S, n), fill, dtype=wp.float32, device=dev)
    chol_a = wp.full((E, n, n), fill, dtype=wp.float32, device=dev)
    pools = (solve.pool["G_ww"], solve.pool["G_wv"], solve.pool["G_vv"])
    wp.launch(
        solve.k.pack_pair_hessian_products,
        dim=(E, S, n),
        inputs=[
            0,
            active,
            solve.slots,
            dyn,
            n,
            solve.dense_dofs,
            *pools,
            J_pack,
            GJ_pack,
        ],
        device=dev,
    )
    wp.launch(
        scale_and_rhs,
        dim=(E, n),
        inputs=[
            0,
            active,
            solve.slots.env_active_count,
            n,
            solve._a_dense(dyn),
            J_pack,
            GJ_pack,
            solve.hdiag_dense,
            solve.grad_dense,
            out["scale"],
            out["rhs"],
        ],
        device=dev,
    )
    wp.launch(
        solve._hessian_from_products,
        dim=(E, n, n),
        inputs=[
            0,
            active,
            solve.slots,
            n,
            solve.dense_dofs,
            solve._a_dense(dyn),
            J_pack,
            GJ_pack,
            solve.hdiag_dense,
            solve.constraints.clique_payload,
            solve.constraints.row_hessian,
            out["scale"],
            wp.float32(rel_shift),
            out["hessian"],
            chol_a,
        ],
        device=dev,
    )
    return J_pack, GJ_pack, chol_a


def _reference(solver, J_pack, GJ_pack):
    """Contract `A + J_packᵀ GJ_pack + diag(dof_hdiag)` in float64, per world.

    The result is in solve space, with A and `dof_hdiag` read at the dense
    system's DOFs. Only rows `[0, 6 * env_active_count)` are contracted, as
    in both kernels; the packed operands past that count hold the caller's
    prefill. Couplers are not included.
    """
    solve = solver.convex_solve
    dofs = solve.dense_dofs.numpy()
    a_env = solver.last_dynamics_result.dynamics_matrix_env.numpy().astype(
        np.float64
    )[:, dofs][:, :, dofs]
    n_active = solve.slots.env_active_count.numpy()
    jp = J_pack.numpy().astype(np.float64)
    gjp = GJ_pack.numpy().astype(np.float64)
    hdiag = solve.dof_hdiag.numpy().astype(np.float64)[:, dofs]
    ref = np.empty_like(a_env)
    for e in range(solve.num_envs):
        rows = 6 * int(n_active[e])
        ref[e] = a_env[e] + jp[e, :rows].T @ gjp[e, :rows] + np.diag(hdiag[e])
    return ref


def _expected_tiled_routing(solve) -> bool:
    """Restate the tiled-routing condition of `solve/buffers.py`."""
    n, S = solve.dense_dof, solve.num_slots
    k_block = hessian_k_block(6 * S)
    tile_bytes = 4 * (n * n + 2 * k_block * n)
    return (
        solve.padded_dof == n
        and S > 0
        and tile_bytes <= HESSIAN_TILE_SHARED_BYTES
    )


# Cases spanning the routing range of `solve/sizing.py`. `n` is the dof count
# per world and `S` the body-pair slot count. The tiled path is routed while
# `n <= 64` and `4 (n^2 + 2 k n) <= 12800` with `k = hessian_k_block(6 S)`,
# which puts the largest tiled shapes at n=37 (k=24) and n=50 (k=6); the
# blocked Cholesky pads anything past 64 dofs off the tile.
CASES = {
    # A single free body on the ground: n=6, one slot, k=6, one contraction trip.
    "single_body": {"links": 1, "worlds": 2, "colliding": None, "tiled": True},
    # n=12 with S=7 -> k=24, two trips with the second one partly past n_active.
    "small_chain": {"links": 7, "worlds": 3, "colliding": None, "tiled": True},
    # n=25 with S=20: five full k=24 trips.
    "medium_chain": {
        "links": 20,
        "worlds": 2,
        "colliding": None,
        "tiled": True,
    },
    # n=37 is the widest tile that fits alongside two k=24 staging operands.
    "widest_k24_tile": {
        "links": 32,
        "worlds": 2,
        "colliding": None,
        "tiled": True,
    },
    # n=50 fits only with a single slot (k=6), the widest tiled shape of all.
    "widest_k6_tile": {"links": 45, "worlds": 1, "colliding": 1, "tiled": True},
    # n=51 with S=1 is one dof past the shared-memory budget: thread-per-entry.
    "past_budget": {"links": 46, "worlds": 1, "colliding": 1, "tiled": False},
    # n=65 is past the single Cholesky tile: padded, so thread-per-entry.
    "wide_chain": {"links": 60, "worlds": 1, "colliding": None, "tiled": False},
}


def _case_solver(device, case):
    """Build and step the chain of `CASES[case]`, asserting its routed path."""
    spec = CASES[case]
    model = _chain_on_ground(
        spec["links"],
        num_worlds=spec["worlds"],
        device=device,
        colliding_links=spec["colliding"],
    )
    colliding = spec["colliding"] or spec["links"]
    solver = _stepped_solver(
        model, rigid_contact_max=CONTACTS_PER_BOX * colliding * spec["worlds"]
    )
    solve = solver.convex_solve
    assert solve.dof_per_env == spec["links"] + 5
    assert (solve._tiled_solve is not None) == spec["tiled"], case
    assert _expected_tiled_routing(solve) == spec["tiled"], case
    return solver


def _tolerance(ref):
    """Return an absolute tolerance scaled to the largest entry of `ref`."""
    return 2.0e-5 * float(np.abs(ref).max())


def test_tiled_matches_per_entry_across_the_routed_sizes(test, device, case):
    """Both assemblies match a float64 contraction of the same pools.

    Every world is compared: the matrix, the Jacobi row scales 1/√H_ii and the
    scaled right-hand side -(∇ℓ)_i/√H_ii.
    """
    solver = _case_solver(device, case)
    solve = solver.convex_solve
    active = wp.full(solve.num_envs, 1, dtype=int, device=device)

    per_entry = _outputs(solver, SENTINEL)
    J_pack, GJ_pack, _ = _assemble_per_entry(solver, active, per_entry)
    tiled = _outputs(solver, SENTINEL)
    _assemble_tiled(solver, active, tiled)

    ref = _reference(solver, J_pack, GJ_pack)
    # Every world must carry at least one live slot for the contraction to be exercised.
    assert (solve.slots.env_active_count.numpy() >= 1).all(), case

    atol = _tolerance(ref)
    np.testing.assert_allclose(
        per_entry["hessian"].numpy(), ref, rtol=1e-5, atol=atol
    )
    np.testing.assert_allclose(
        tiled["hessian"].numpy(), ref, rtol=1e-5, atol=atol
    )

    diag = np.einsum("eii->ei", ref)
    grad = solve.grad.numpy().astype(np.float64)
    scale_ref = 1.0 / np.sqrt(diag)
    for out in (per_entry, tiled):
        np.testing.assert_allclose(
            out["scale"].numpy(), scale_ref, rtol=1e-5, atol=0.0
        )
        np.testing.assert_allclose(
            out["rhs"].numpy()[:, :, 0], -grad * scale_ref, rtol=1e-5, atol=1e-7
        )


def test_both_assemblies_are_symmetric(test, device):
    """Both assemblies produce a symmetric matrix to float32 precision."""
    solver = _case_solver(device, "small_chain")
    solve = solver.convex_solve
    active = wp.full(solve.num_envs, 1, dtype=int, device=device)

    per_entry = _outputs(solver, SENTINEL)
    _assemble_per_entry(solver, active, per_entry)
    tiled = _outputs(solver, SENTINEL)
    _assemble_tiled(solver, active, tiled)

    for out in (per_entry, tiled):
        hessian = out["hessian"].numpy()
        np.testing.assert_allclose(
            hessian,
            np.swapaxes(hessian, 1, 2),
            rtol=1e-5,
            atol=_tolerance(hessian),
        )


def test_agreement_with_a_loop_closure(test, device, closure):
    """Both paths contract holonomic loop-closure slots alike.

    `closed_boxes` has no contact, so the slots are the closure's rows alone;
    `anchored_closures` adds a closure onto a body pinned to the world
    (`body_a_local < 0`).
    """
    if closure == "anchored":
        scene = fixtures.anchored_closures(
            num_worlds=2, device=device, closure="fixed"
        )
    else:
        scene = fixtures.closed_boxes(
            num_worlds=2, device=device, closure=closure
        )
    solver = _stepped_solver(
        scene.newton_model, rigid_contact_max=None, dt=1.0 / 240.0
    )
    solve = solver.convex_solve
    assert solve.num_slots >= 1
    assert (solve.slots.env_active_count.numpy() >= 1).all()
    active = wp.full(solve.num_envs, 1, dtype=int, device=device)

    per_entry = _outputs(solver, SENTINEL)
    J_pack, GJ_pack, _ = _assemble_per_entry(solver, active, per_entry)
    tiled = _outputs(solver, SENTINEL)
    _assemble_tiled(solver, active, tiled)

    ref = _reference(solver, J_pack, GJ_pack)
    atol = _tolerance(ref)
    np.testing.assert_allclose(
        per_entry["hessian"].numpy(), ref, rtol=1e-5, atol=atol
    )
    np.testing.assert_allclose(
        tiled["hessian"].numpy(), ref, rtol=1e-5, atol=atol
    )
    np.testing.assert_allclose(
        tiled["scale"].numpy(), per_entry["scale"].numpy(), rtol=1e-5, atol=0.0
    )
    np.testing.assert_allclose(
        tiled["rhs"].numpy(),
        per_entry["rhs"].numpy(),
        rtol=1e-5,
        atol=1e-7,
    )


def test_agreement_with_a_coupler(test, device):
    """Both paths place the coupler's off-diagonal block alike.

    The block comes from the coupler's stored row Hessian.

    The per-entry kernel adds the block inside the contraction; the tiled
    kernel scatters it atomically after its `tile_store`.
    """
    # The coupled entries span multiple warps in the Hessian tile.
    model = _chain_on_ground(19, num_worlds=1, device=device, mimic=True)
    solver = _stepped_solver(model, rigid_contact_max=None, dt=1.0 / 240.0)
    solve = solver.convex_solve
    active = wp.full(solve.num_envs, 1, dtype=int, device=device)

    per_entry = _outputs(solver, SENTINEL)
    J_pack, GJ_pack, _ = _assemble_per_entry(solver, active, per_entry)
    tiled = _outputs(solver, SENTINEL)
    _assemble_tiled(solver, active, tiled)

    ref = _reference(solver, J_pack, GJ_pack)
    couplers = solve.constraints["couplers"].data
    follower = int(couplers.dof_follower.numpy()[0])
    leader = int(couplers.dof_leader.numpy()[0])
    r_inv = float(couplers.Rinv.numpy()[0, 0])
    # `dof_hdiag` carries the block's diagonal; the reference lacks only the
    # two symmetric off-diagonal entries `-coef1 * R^-1`.
    ref[:, follower, leader] += -2.0 * r_inv
    ref[:, leader, follower] += -2.0 * r_inv

    atol = _tolerance(ref)
    np.testing.assert_allclose(
        per_entry["hessian"].numpy(), ref, rtol=1e-5, atol=atol
    )
    np.testing.assert_allclose(
        tiled["hessian"].numpy(), ref, rtol=1e-5, atol=atol
    )


def test_packed_hessian_reuses_workspace(test, device):
    model = _chain_on_ground(3, num_worlds=3, device=device)
    # Give each environment a different contact Jacobian.
    q = model.joint_q.numpy().reshape(3, -1)
    q[:, -1] = (0.0, 0.25, 0.5)
    model.joint_q.assign(q.ravel())
    config = DrakeParams(max_rigid_contacts=48, cholesky_block_size=5)

    def step():
        return _stepped_solver(model, rigid_contact_max=144, config=config)

    full = step().convex_solve
    budget = 2 * 48 * full.num_slots * full.dof_per_env
    with patch("drake_warp.solve.buffers._PACKED_JACOBIAN_BYTES", budget):
        batched = step().convex_solve
    test.assertEqual(batched.J_pack.shape[0], 2)
    for name in ("hessian", "chol_scale", "v_flat"):
        np.testing.assert_array_equal(
            getattr(batched, name).numpy(), getattr(full, name).numpy()
        )


def test_inactive_worlds_are_left_untouched(test, device):
    """Both paths leave every output of an inactive world untouched.

    A converged world keeps the scale matching the Hessian still in memory, so
    the matrix, scales, rhs, packed operands and scaled `chol_a` must keep
    their prior contents there while active worlds match an all-active launch.
    """
    solver = _case_solver(device, "small_chain")
    solve = solver.convex_solve
    E = solve.num_envs
    mask = np.array([1, 0, 1], dtype=np.int32)
    assert E == len(mask)
    all_on = wp.full(E, 1, dtype=int, device=device)
    some_on = wp.array(mask, dtype=int, device=device)

    full_pe = _outputs(solver, SENTINEL)
    full_pack = _assemble_per_entry(solver, all_on, full_pe)
    full_tiled = _outputs(solver, SENTINEL)
    _assemble_tiled(solver, all_on, full_tiled)

    masked_pe = _outputs(solver, SENTINEL)
    masked_pack = _assemble_per_entry(solver, some_on, masked_pe)
    masked_tiled = _outputs(solver, SENTINEL)
    _assemble_tiled(solver, some_on, masked_tiled)

    on = mask == 1
    off = ~on
    pairs = [(full_pe[k], masked_pe[k]) for k in full_pe]
    pairs += [(full_tiled[k], masked_tiled[k]) for k in full_tiled]
    pairs += list(zip(full_pack, masked_pack, strict=True))
    for full_out, masked_out in pairs:
        full, masked = full_out.numpy(), masked_out.numpy()
        np.testing.assert_array_equal(masked[off], SENTINEL)
        np.testing.assert_array_equal(masked[on], full[on])
    # The active worlds must not hold the sentinel for the comparison to be meaningful.
    assert not np.any(full_tiled["hessian"].numpy()[on] == SENTINEL)


def test_the_jacobi_shift_lands_on_the_scaled_diagonal(test, device):
    """The Jacobi shift raises the scaled diagonal from 1 to 1 + ε.

    The per-entry assembly writes `chol_a` = S H S + εI; off-diagonal entries
    and the unscaled `hessian` must not carry the shift.
    """
    solver = _case_solver(device, "small_chain")
    solve = solver.convex_solve
    active = wp.full(solve.num_envs, 1, dtype=int, device=device)
    eps = 0.25

    plain = _outputs(solver, SENTINEL)
    _, _, chol_plain = _assemble_per_entry(solver, active, plain, rel_shift=0.0)
    shifted = _outputs(solver, SENTINEL)
    _, _, chol_shifted = _assemble_per_entry(
        solver, active, shifted, rel_shift=eps
    )

    np.testing.assert_array_equal(
        shifted["hessian"].numpy(), plain["hessian"].numpy()
    )
    np.testing.assert_array_equal(
        shifted["scale"].numpy(), plain["scale"].numpy()
    )

    chol_plain, chol_shifted = chol_plain.numpy(), chol_shifted.numpy()
    hessian, scale = (
        plain["hessian"].numpy().astype(np.float64),
        plain["scale"].numpy().astype(np.float64),
    )
    scaled = scale[:, :, None] * hessian * scale[:, None, :]
    np.testing.assert_allclose(chol_plain, scaled, rtol=1e-5, atol=1e-6)
    eye = np.broadcast_to(np.eye(solve.dense_dof), chol_plain.shape)
    np.testing.assert_allclose(
        chol_shifted - chol_plain, eps * eye, rtol=0.0, atol=1e-6
    )
    np.testing.assert_allclose(
        np.einsum("eii->ei", chol_shifted), 1.0 + eps, rtol=1e-5, atol=0.0
    )


def test_the_solver_uses_the_shift_it_was_configured_with(test, device):
    """Both paths factor with the configured `hessian_jacobi_shift`.

    On the per-entry path the shifted diagonal is read from `chol_a`; on the
    tiled path it is checked through the stored factor L Lᵀ = S H S + εI.
    """
    eps = 0.125
    # Three links are n=8 dofs; a Cholesky block of 5 pads that to 10, which
    # routes the second solver off the tile.
    for block_size, tiled in ((None, True), (5, False)):
        model = _chain_on_ground(3, num_worlds=1, device=device)
        budget = 3 * CONTACTS_PER_BOX
        config = DrakeParams(
            max_rigid_contacts=budget,
            hessian_jacobi_shift=eps,
            cholesky_block_size=block_size,
        )
        solver = _stepped_solver(model, rigid_contact_max=budget, config=config)
        solve = solver.convex_solve
        assert (solve._tiled_solve is not None) == tiled
        n = solve.dense_dof
        hessian = solve.hessian_dense.numpy()[0].astype(np.float64)
        scale = solve.chol_scale.numpy()[0, :n].astype(np.float64)
        scaled = scale[:, None] * hessian * scale[None, :] + eps * np.eye(n)
        if tiled:
            factor = np.tril(
                solve.block_solver.L.numpy()[0, :n, :n].astype(np.float64)
            )
            np.testing.assert_allclose(
                factor @ factor.T, scaled, rtol=1e-4, atol=1e-5
            )
        else:
            np.testing.assert_allclose(
                solve.chol_a.numpy()[0, :n, :n], scaled, rtol=1e-5, atol=1e-6
            )


devices = get_test_devices()

for _case in CASES:
    add_function_test(
        TestDrakeHessianAssembly,
        f"test_tiled_matches_per_entry_{_case}",
        test_tiled_matches_per_entry_across_the_routed_sizes,
        devices=devices,
        case=_case,
    )
add_function_test(
    TestDrakeHessianAssembly,
    "test_packed_hessian_reuses_workspace",
    test_packed_hessian_reuses_workspace,
    devices=get_test_devices(),
)
add_function_test(
    TestDrakeHessianAssembly,
    "test_both_assemblies_are_symmetric",
    test_both_assemblies_are_symmetric,
    devices=devices,
)
for _closure in ("fixed", "revolute", "ball", "distance", "anchored"):
    add_function_test(
        TestDrakeHessianAssembly,
        f"test_agreement_with_a_{_closure}_loop_closure",
        test_agreement_with_a_loop_closure,
        devices=devices,
        closure=_closure,
    )
add_function_test(
    TestDrakeHessianAssembly,
    "test_agreement_with_a_coupler",
    test_agreement_with_a_coupler,
    devices=devices,
)
add_function_test(
    TestDrakeHessianAssembly,
    "test_inactive_worlds_are_left_untouched",
    test_inactive_worlds_are_left_untouched,
    devices=devices,
)
add_function_test(
    TestDrakeHessianAssembly,
    "test_the_jacobi_shift_lands_on_the_scaled_diagonal",
    test_the_jacobi_shift_lands_on_the_scaled_diagonal,
    devices=devices,
)
add_function_test(
    TestDrakeHessianAssembly,
    "test_the_solver_uses_the_shift_it_was_configured_with",
    test_the_solver_uses_the_shift_it_was_configured_with,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)

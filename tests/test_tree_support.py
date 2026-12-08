"""Which Jacobian columns of a body's span its DOFs actually move.

A body's constraint Jacobian span is the contiguous DOF range from its first
supporting DOF to its own joint's last one, so on a branching tree it also
covers sibling branches, whose columns are structurally zero.
The packed column lookup selects exactly the DOFs of the body's joint
and tree ancestors.
"""

import unittest

import newton
import numpy as np
import warp as wp

import fixtures
from drake_warp import SolverDrake
from drake_warp.constraints.pairs import _body_span
from drake_warp.dynamics.stage import (
    DynamicsResult,
    packed_column,
)
from unittest_utils import add_function_test, get_test_devices


class TestTreeSupport(unittest.TestCase):
    pass


@wp.kernel
def _packed_ranks(
    dyn: DynamicsResult,
    out: wp.array2d[int],
):
    b, col = wp.tid()
    out[b, col] = packed_column(dyn, _body_span(dyn, b), col)


def _ancestor_dofs(model, free_motion, body):
    """DOFs of `body`'s tree joint and its tree ancestors, by a host walk."""
    ancestor = np.asarray(free_motion.joint_ancestor_np).reshape(-1)
    is_tree = np.asarray(free_motion.joint_is_tree_np).reshape(-1)
    child = model.joint_child.numpy()
    qd_start = model.joint_qd_start.numpy()
    joint = [
        j for j in range(model.joint_count) if child[j] == body and is_tree[j]
    ]
    dofs = set()
    walk = joint[0] if joint else -1
    while walk >= 0:
        dofs.update(range(int(qd_start[walk]), int(qd_start[walk + 1])))
        walk = int(ancestor[walk])
    return dofs


def _check_scene(test, scene, device):
    model = scene.newton_model
    solver = SolverDrake(model)
    dynamics = solver.dynamics
    rng = np.random.default_rng(3)
    state = model.state()
    q = model.joint_q.numpy()
    revolute = model.joint_type.numpy() == newton.JointType.REVOLUTE
    coords = model.joint_q_start.numpy()[: model.joint_count][revolute]
    q[coords] += rng.normal(scale=0.3, size=coords.size)
    state.joint_q.assign(q)
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    dynamics.compute(state, None, 0.01)
    dynamics.free_motion.assemble_jacobian()
    dyn = dynamics.result()

    B = model.body_count
    N = dynamics.layout.dof_per_env
    ranks = wp.zeros((B, N), dtype=int, device=device)
    wp.launch(_packed_ranks, dim=(B, N), inputs=[dyn, ranks], device=device)
    ranks = ranks.numpy()
    all_dofs = dyn.jacobian_dof.numpy()
    offsets = dynamics.free_motion.jacobian_offsets_np
    per_env = dynamics.layout.bodies_per_env
    pruned = 0
    for b in range(B):
        chain = sorted(_ancestor_dofs(model, dynamics.free_motion, b))
        np.testing.assert_array_equal(
            all_dofs[offsets[b] : offsets[b + 1]], chain
        )
        local = np.asarray(chain, dtype=int) - (b // per_env) * N
        expected = np.full(N, -1)
        expected[local] = np.arange(len(chain))
        np.testing.assert_array_equal(ranks[b], expected)
        if chain:
            pruned += chain[-1] - chain[0] + 1 - len(chain)
    test.assertEqual(dyn.body_jacobian.size, 6 * len(all_dofs))
    off_tree = np.flatnonzero(dynamics.free_motion.dof_off_tree.numpy())
    test.assertFalse(np.isin(all_dofs, off_tree).any())
    if not off_tree.size:
        reference = newton.eval_jacobian(model, state).numpy()
        for art, block in enumerate(
            fixtures.dense_articulation_jacobians(dynamics.free_motion)
        ):
            np.testing.assert_allclose(
                block,
                reference[art, : block.shape[0], : block.shape[1]],
                rtol=1e-5,
                atol=1e-6,
            )
    return pruned, len(off_tree)


def test_support_is_the_supporting_chain_on_a_branching_tree(test, device):
    scene = fixtures.branching_tree(depth=3, branch=3, device=device)
    pruned, _ = _check_scene(test, scene, device)
    # The later branches' spans cover the earlier branches' DOFs.
    test.assertGreater(pruned, 0)


def test_support_with_a_closure_onto_a_branching_body(test, device):
    scene = fixtures.closure_onto_a_branching_body(num_worlds=2, device=device)
    _, off_tree = _check_scene(test, scene, device)
    # The closing revolute joint keeps a placeholder DOF.
    test.assertGreater(off_tree, 0)


def test_fixed_branch_keeps_its_slot_eligibility(test, device):
    """A fixed branch can enclose a sibling DOF but has zero stored columns."""
    builder = newton.ModelBuilder()
    root, moving, fixed = [builder.add_link() for _ in range(3)]
    for body in (root, moving, fixed):
        builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_articulation(
        [
            builder.add_joint_fixed(-1, root),
            builder.add_joint_revolute(root, moving),
            builder.add_joint_fixed(root, fixed),
        ]
    )
    solver = SolverDrake(builder.finalize(device=device))
    dyn = solver.dynamics.result()
    test.assertEqual(dyn.body_cols.numpy()[fixed], 1)
    test.assertEqual(dyn.body_nnz.numpy()[fixed], 0)
    ranks = wp.zeros((3, 1), dtype=int, device=device)
    wp.launch(_packed_ranks, dim=(3, 1), inputs=[dyn, ranks], device=device)
    np.testing.assert_array_equal(ranks.numpy()[:, 0], [-1, 0, -1])


for _name, _fn in [
    (
        "test_fixed_branch_keeps_its_slot_eligibility",
        test_fixed_branch_keeps_its_slot_eligibility,
    ),
    (
        "test_support_is_the_supporting_chain_on_a_branching_tree",
        test_support_is_the_supporting_chain_on_a_branching_tree,
    ),
    (
        "test_support_with_a_closure_onto_a_branching_body",
        test_support_with_a_closure_onto_a_branching_body,
    ),
]:
    add_function_test(TestTreeSupport, _name, _fn, devices=get_test_devices())


if __name__ == "__main__":
    unittest.main()

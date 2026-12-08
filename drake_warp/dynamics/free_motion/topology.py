# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Construction-time topology analysis for `FreeMotion`.

Derives, once per solver, the trimmed tree (loop closures removed), the J
and M layouts, per-level joint lists for the sweeps, Jacobian column maps,
CRB subtree lists, and DOF maps. Changing the model structure requires a new
`SolverDrake`.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from newton import JointType

from drake_warp.intake.maps import kinematic_dof_flags
from drake_warp.intake.tree import (
    loop_closure_joints,
    tree_articulation_joints,
    tree_joint_ancestor,
)


class FreeMotionTopologyMixin:
    """Construction-time passes mixed into `FreeMotion`; they set its fields."""

    def _compute_loop_closures(self, model) -> None:
        """Find loop-closing joints and trim them from the articulations.

        Closures are imposed by `constraints/holonomic/`, not by the tree
        sweeps. Trimmed articulation ranges keep them out of the level lists,
        J layout, and CRB subtrees; `joint_is_tree` marks them for per-joint
        launches. Also sets `dof_off_tree` = 1 on closure DOFs, which get a
        unit diagonal in A and r = 0, so the solve holds them at v = 0.
        """
        first, joints = tree_articulation_joints(model)
        self.tree_articulation_first_np = first
        self.tree_articulation_joints_np = joints
        self.tree_articulation_first = wp.array(
            first, dtype=wp.int32, device=model.device
        )
        self.tree_articulation_joints = wp.array(
            joints, dtype=wp.int32, device=model.device
        )
        joint_is_tree = np.ones(max(int(model.joint_count), 1), dtype=np.int32)
        self.loop_closures = loop_closure_joints(model)
        for closure in self.loop_closures:
            joint_is_tree[closure.joint] = 0
        self.joint_is_tree_np = joint_is_tree
        self.joint_is_tree = wp.array(
            joint_is_tree, dtype=wp.int32, device=model.device
        )

        # The tree's parent joint per joint. `model.joint_ancestor` is not
        # usable: a closure's child body is claimed by two joints, and Newton
        # resolves every tree joint hanging off such a body to the closure,
        # whose dofs lie outside the articulation's range. See
        # `intake.tree.tree_joint_ancestor`.
        self.joint_ancestor_np = tree_joint_ancestor(model)
        self.joint_ancestor = wp.array(
            self.joint_ancestor_np, dtype=wp.int32, device=model.device
        )

        # Loop-closing DOFs carry no physical mass or force. Their momentum
        # row uses A_ii = 1 + armature and r_i = 0.
        dof_off_tree = np.zeros(
            max(int(model.joint_dof_count), 1), dtype=np.float32
        )
        joint_qd_start = model.joint_qd_start.numpy()
        for closure in self.loop_closures:
            lo = int(joint_qd_start[closure.joint])
            hi = int(joint_qd_start[closure.joint + 1])
            dof_off_tree[lo:hi] = 1.0
        self.dof_off_tree = wp.array(
            dof_off_tree, dtype=wp.float32, device=model.device
        )

    def _compute_articulation_indices(self, model) -> None:
        """Build the tree-level sweep order."""
        self.max_articulation_level_count = 0
        self.max_articulation_level_width = 0
        self.max_articulation_joint_count = 0

        articulation_level_lists = []

        articulation_first = self.tree_articulation_first_np
        articulation_joints = self.tree_articulation_joints_np
        # The tree's own ancestors, not `model.joint_ancestor`; see
        # `_compute_loop_closures`.
        joint_ancestor = self.joint_ancestor_np

        for art in range(int(model.articulation_count)):
            first_joint = int(articulation_first[art])
            joint_count = int(articulation_joints[art])
            last_joint = first_joint + joint_count
            self.max_articulation_joint_count = max(
                self.max_articulation_joint_count, joint_count
            )

            local_children = [[] for _ in range(joint_count)]
            local_depth = [-1] * joint_count
            queue = []
            for joint in range(first_joint, last_joint):
                # The tree ancestor, not `joint_parent`: the latter is a body
                # index, and the two coincide only when every body has exactly
                # one joint in index order, which a loop closure breaks.
                parent_joint = int(joint_ancestor[joint])
                local_joint = joint - first_joint
                if parent_joint < first_joint or parent_joint >= last_joint:
                    local_depth[local_joint] = 0
                    queue.append(local_joint)
                else:
                    local_children[parent_joint - first_joint].append(
                        local_joint
                    )

            q_head = 0
            while q_head < len(queue):
                local_joint = queue[q_head]
                q_head += 1
                for child_local in local_children[local_joint]:
                    local_depth[child_local] = local_depth[local_joint] + 1
                    queue.append(child_local)

            level_count = max(local_depth) + 1 if local_depth else 0
            level_lists = [[] for _ in range(level_count)]
            for local_joint, depth in enumerate(local_depth):
                level_lists[depth].append(first_joint + local_joint)
            articulation_level_lists.append(level_lists)
            self.max_articulation_level_count = max(
                self.max_articulation_level_count, level_count
            )
            for joints_at_level in level_lists:
                self.max_articulation_level_width = max(
                    self.max_articulation_level_width,
                    len(joints_at_level),
                )

        self.max_articulation_level_count = max(
            self.max_articulation_level_count, 1
        )
        self.max_articulation_level_width = max(
            self.max_articulation_level_width, 1
        )
        self.max_articulation_joint_count = max(
            self.max_articulation_joint_count, 1
        )
        level_index = np.full(
            int(model.articulation_count)
            * self.max_articulation_level_count
            * self.max_articulation_level_width,
            -1,
            dtype=np.int32,
        )
        for art, level_lists in enumerate(articulation_level_lists):
            for level, joints_at_level in enumerate(level_lists):
                base = (
                    art * self.max_articulation_level_count + level
                ) * self.max_articulation_level_width
                level_index[base : base + len(joints_at_level)] = (
                    joints_at_level
                )
        self.articulation_level_joint_index = wp.array(
            level_index, dtype=wp.int32, device=model.device
        )
        self._build_tree_support(model)

    def _build_tree_support(self, model) -> None:
        """Build Jacobian supports and CRB subtrees from the same tree walk.

        `crb_subtree_joint[crb_subtree_start[j] : crb_subtree_start[j + 1]]`
        lists j and every tree joint below it, in ascending order.
        """
        joint_ancestor = np.asarray(
            self.joint_ancestor_np, dtype=np.int64
        ).reshape(-1)
        joint_count = int(model.joint_count)

        # Every (ancestor-or-self, joint) pair, one chain level per pass; the
        # pass count is bounded by tree depth. Loop closures are excluded from
        # the seed set: a closure joint has a parent body, so including it
        # would add its child body's inertia to the wrong branch. The walk
        # itself cannot reach one, since a closure is no joint's tree ancestor.
        tree = np.flatnonzero(self.joint_is_tree_np[:joint_count])
        owners: list[np.ndarray] = []
        members: list[np.ndarray] = []
        node = tree.astype(np.int64)
        live = tree.astype(np.int64)
        while node.size:
            owners.append(node)
            members.append(live)
            parent = joint_ancestor[node]
            keep = parent >= 0
            node = parent[keep]
            live = live[keep]

        owner_flat = np.concatenate(owners)
        member_flat = np.concatenate(members)
        self._build_jacobian_columns(model, owner_flat, member_flat)
        order = np.lexsort((member_flat, owner_flat))
        owner_flat = owner_flat[order]
        member_flat = member_flat[order]

        counts = np.bincount(owner_flat, minlength=joint_count)
        start = np.zeros(joint_count + 1, dtype=np.int32)
        start[1:] = np.cumsum(counts)

        self.crb_subtree_start = wp.array(
            start, dtype=wp.int32, device=model.device
        )
        self.crb_subtree_joint = wp.array(
            member_flat.astype(np.int32), dtype=wp.int32, device=model.device
        )

    def _build_jacobian_columns(self, model, ancestors, descendants) -> None:
        """Pack one six-row column per (body, supporting DOF), in DOF order.

        Each tree ancestor contributes all its DOFs to its descendant body.
        Contiguous supports use direct indexing. For supports with holes,
        bodies sharing a relative column pattern share its inverse lookup.
        """
        qd = model.joint_qd_start.numpy()
        child = model.joint_child.numpy()
        widths = qd[ancestors + 1] - qd[ancestors]
        ends = np.cumsum(widths)
        # Expand each ancestor's DOF interval without padding fixed joints.
        bodies = np.repeat(child[descendants], widths)
        dofs = np.arange(bodies.size) + np.repeat(
            qd[ancestors] - (ends - widths), widths
        )
        order = np.lexsort((dofs, bodies))
        bodies = bodies[order].astype(np.int32)
        dofs = dofs[order].astype(np.int32)
        counts = np.bincount(bodies, minlength=model.body_count)
        offsets = np.zeros(model.body_count + 1, dtype=np.int32)
        np.cumsum(counts, out=offsets[1:])
        self.jacobian_offsets_np = offsets
        # Constraint seating uses the enclosing interval of all ancestor joint
        # ranges, including the endpoints of zero-width fixed joints. Keep
        # that interval distinct from the number of stored columns.
        first = np.full(model.body_count, model.joint_dof_count, dtype=np.int32)
        stop = np.zeros_like(first)
        np.minimum.at(first, child[descendants], qd[ancestors])
        np.maximum.at(stop, child[descendants], qd[ancestors + 1])
        widths = np.maximum(stop - first, 0)
        self.jacobian_span_np = widths
        self.jacobian_first_dof_np = first
        lookup = np.full(model.body_count, -1, dtype=np.int32)
        patterns = {}
        ranks = []
        for body in np.flatnonzero(widths != counts):
            columns = dofs[offsets[body] : offsets[body + 1]] - first[body]
            key = (widths[body], columns.tobytes())
            if key not in patterns:
                patterns[key] = len(ranks)
                inverse = np.full(widths[body], -1, dtype=np.int32)
                inverse[columns] = np.arange(columns.size)
                ranks.extend(inverse)
            lookup[body] = patterns[key]
        self.jacobian_lookup = wp.array(lookup, dtype=int, device=model.device)
        self.jacobian_ranks = wp.array(ranks, dtype=int, device=model.device)
        self.jacobian_nnz = wp.array(counts, dtype=int, device=model.device)
        self.jacobian_body = wp.array(bodies, dtype=int, device=model.device)
        self.jacobian_dof = wp.array(dofs, dtype=int, device=model.device)
        self.J_size = 6 * dofs.size

    def _build_mass_pattern(self, model) -> None:
        """Build the symmetric tree pattern once for all replicated worlds.

        A tree DOF couples to the DOFs of its own joint and every ancestor.
        Keep each pair once, including every physical diagonal. For row
        products, store both orientations in CSR, sorted by Newton DOF so
        the floating-point summation order matches the dense product.
        """
        worlds = max(model.world_count, 1)
        n = model.joint_dof_count // worlds
        qd = model.joint_qd_start.numpy()
        pairs = []
        for joint in range(model.joint_count // worlds):
            if not self.joint_is_tree_np[joint]:
                continue
            for i in range(qd[joint], qd[joint + 1]):
                ancestor = joint
                while ancestor >= 0:
                    end = i + 1 if ancestor == joint else qd[ancestor + 1]
                    pairs.extend((i, j) for j in range(qd[ancestor], end))
                    ancestor = self.joint_ancestor_np[ancestor]
        pair = np.asarray(pairs, dtype=np.int32).reshape(-1, 2)
        self.mass_pairs = wp.array(pair, dtype=wp.vec2i, device=model.device)
        i, j = pair.T
        slots = np.arange(len(pair), dtype=np.int32)
        off = i != j
        row = np.concatenate((i, j[off]))
        col = np.concatenate((j, i[off]))
        entry = np.concatenate((slots, slots[off]))
        order = np.lexsort((col, row))
        offsets = np.zeros(n + 1, dtype=np.int32)
        np.cumsum(np.bincount(row, minlength=n), out=offsets[1:])
        neighbors = np.column_stack((col[order], entry[order]))
        diag = np.full(n, -1, dtype=np.int32)
        diag[i[~off]] = slots[~off]
        self.mass_row_start = wp.array(offsets, dtype=int, device=model.device)
        self.mass_neighbors = wp.array(
            neighbors, dtype=wp.vec2i, device=model.device
        )
        self.mass_diag = wp.array(diag, dtype=int, device=model.device)

    def _build_dof_maps(self, model) -> None:
        """Map DOFs to joints and build the kinematic DOF mask.

        Raises:
            ValueError: If a FREE or DISTANCE joint does not have 6 DOFs.
        """
        dof_count = int(model.joint_dof_count)
        joint_for_dof = np.full(dof_count, -1, dtype=np.int32)

        joint_type = model.joint_type.numpy()
        joint_qd_start = model.joint_qd_start.numpy()
        joint_dof_dim = model.joint_dof_dim.numpy()

        for joint in range(int(model.joint_count)):
            start = int(joint_qd_start[joint])
            axis_count = int(joint_dof_dim[joint, 0] + joint_dof_dim[joint, 1])
            for axis in range(axis_count):
                joint_for_dof[start + axis] = joint

            free_or_distance = int(joint_type[joint]) in (
                int(JointType.FREE),
                int(JointType.DISTANCE),
            )
            if free_or_distance and axis_count != 6:
                raise ValueError(
                    "FREE/DISTANCE joints must have 6 velocity DOFs."
                )

        self.dof_joint_index = wp.array(
            joint_for_dof, dtype=wp.int32, device=model.device
        )
        # The single device copy of the kinematic DOF mask; every stage that
        # skips a prescribed DOF reads this array, so a refresh reaches all.
        self.dof_kinematic = wp.array(
            kinematic_dof_flags(model), dtype=int, device=model.device
        )

    def refresh_kinematic_dofs(self, model) -> None:
        """Rewrite `dof_kinematic` in place from the current `body_flags`."""
        self.dof_kinematic.assign(kinematic_dof_flags(model))

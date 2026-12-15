# SPDX-FileCopyrightText: Copyright (c) 2025 The Newton Developers
# SPDX-License-Identifier: Apache-2.0
# Modified for DrakeWarp.

"""Construction-time topology analysis for `FreeMotion`.

Derives, once per solver, the trimmed tree (loop closures removed), the J
and M layouts, per-level joint lists for the sweeps, Jacobian support masks,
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

        # A loop closure's own DOFs (three for BALL, six for DISTANCE, none for
        # FIXED) belong to no articulation's `M` block, and nothing writes a row
        # of `A` or `r` for them. A zero row and column would break the
        # Cholesky factorization of `A`, so they carry a unit diagonal instead;
        # with `r` zero there the objective over them is `1/2 v^2` and the
        # minimizer holds `v = 0`.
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

    # `J`/`M` offset bookkeeping adapted from
    # `SolverFeatherstone._compute_articulation_indices`.
    def _compute_articulation_indices(self, model) -> None:
        """Lay out J and M; build level lists and support masks.

        DOF c supports body b if it belongs to b's joint or a tree ancestor.
        For articulations of at most 64 joints, support is stored as a
        bitmask over local joint indices (`joint_support_mask`).
        """
        self.max_articulation_level_count = 0
        self.max_articulation_level_width = 0
        self.max_articulation_joint_count = 0
        self.max_articulation_j_cols = 0

        self.J_size = 0
        self.M_size = 0

        articulation_J_start = []
        articulation_M_start = []
        articulation_M_rows = []
        articulation_J_rows = []
        articulation_J_cols = []
        articulation_dof_start = []
        articulation_level_lists = []

        articulation_first = self.tree_articulation_first_np
        articulation_joints = self.tree_articulation_joints_np
        joint_qd_start = model.joint_qd_start.numpy()
        # The tree's own ancestors, not `model.joint_ancestor`; see
        # `_compute_loop_closures`.
        joint_ancestor = self.joint_ancestor_np

        # Articulation-local dof span supporting each joint's child body: the
        # dofs of that joint and of its ancestors. Every other column of the
        # body's six-row strip of `J` is structurally zero.
        joint_support_lo = np.zeros(
            max(int(model.joint_count), 1), dtype=np.int32
        )
        joint_support_count = np.zeros(
            max(int(model.joint_count), 1), dtype=np.int32
        )

        # Support of each joint's child body as a bitmask over the
        # articulation's local joint slots, plus the local slot each dof
        # belongs to. Together they answer whether dof c moves body b in two
        # loads and no tree walk. Defined only for articulations of at most
        # 64 joints; wider ones use the ancestor-walking Jacobian kernel.
        joint_support_mask = np.zeros(
            max(int(model.joint_count), 1), dtype=np.uint64
        )
        dof_local_joint_slot = np.zeros(
            max(int(model.joint_dof_count), 1), dtype=np.int32
        )
        self.support_masks_valid = True

        for art in range(int(model.articulation_count)):
            first_joint = int(articulation_first[art])
            joint_count = int(articulation_joints[art])
            last_joint = first_joint + joint_count
            first_dof = int(joint_qd_start[first_joint])
            last_dof = int(joint_qd_start[last_joint])
            dof_count = last_dof - first_dof

            articulation_J_start.append(self.J_size)
            articulation_M_start.append(self.M_size)
            articulation_M_rows.append(dof_count)
            articulation_J_rows.append(joint_count * 6)
            articulation_J_cols.append(dof_count)
            articulation_dof_start.append(first_dof)

            self.max_articulation_joint_count = max(
                self.max_articulation_joint_count, joint_count
            )
            self.max_articulation_j_cols = max(
                self.max_articulation_j_cols, dof_count
            )

            if joint_count > 64:
                self.support_masks_valid = False

            for joint in range(first_joint, last_joint):
                lo, hi = last_dof, first_dof - 1
                mask = np.uint64(0)
                walk = joint
                while walk != -1:
                    lo = min(lo, int(joint_qd_start[walk]))
                    hi = max(hi, int(joint_qd_start[walk + 1]) - 1)
                    slot = walk - first_joint
                    if 0 <= slot < 64:
                        mask |= np.uint64(1) << np.uint64(slot)
                    walk = int(joint_ancestor[walk])
                joint_support_lo[joint] = lo - first_dof
                joint_support_count[joint] = max(hi - lo + 1, 0)
                joint_support_mask[joint] = mask
                for dof in range(
                    int(joint_qd_start[joint]), int(joint_qd_start[joint + 1])
                ):
                    dof_local_joint_slot[dof] = joint - first_joint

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

            self.J_size += 6 * joint_count * dof_count
            self.M_size += dof_count * dof_count

        self.max_articulation_level_count = max(
            self.max_articulation_level_count, 1
        )
        self.max_articulation_level_width = max(
            self.max_articulation_level_width, 1
        )
        self.max_articulation_joint_count = max(
            self.max_articulation_joint_count, 1
        )
        self.max_articulation_j_cols = max(self.max_articulation_j_cols, 1)

        self.articulation_J_start = wp.array(
            articulation_J_start, dtype=wp.int32, device=model.device
        )
        self.articulation_M_start = wp.array(
            articulation_M_start, dtype=wp.int32, device=model.device
        )
        self.articulation_M_rows = wp.array(
            articulation_M_rows, dtype=wp.int32, device=model.device
        )
        # Rows of `J` per articulation (6 per body). Read only by
        # `tests/test_dynamics_matrix.py` to reshape `J`.
        self.articulation_J_rows = wp.array(
            articulation_J_rows, dtype=wp.int32, device=model.device
        )
        self.articulation_J_cols = wp.array(
            articulation_J_cols, dtype=wp.int32, device=model.device
        )
        self.articulation_dof_start = wp.array(
            articulation_dof_start, dtype=wp.int32, device=model.device
        )
        self.joint_support_mask = wp.array(
            joint_support_mask, dtype=wp.uint64, device=model.device
        )
        self.dof_local_joint_slot = wp.array(
            dof_local_joint_slot, dtype=wp.int32, device=model.device
        )
        # `intake.maps.body_dof_maps` uses these on the host to narrow each
        # body's `J` block to its support; no kernel reads them.
        self.joint_support_lo_np = joint_support_lo
        self.joint_support_count_np = joint_support_count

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
        self._build_crb_subtrees(model)

    def _build_crb_subtrees(self, model) -> None:
        """Build each joint's subtree as CSR lists for `crb_accumulate`.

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

    def _build_dof_maps(self, model) -> None:
        """Map DOFs to joints and build the kinematic DOF mask.

        Raises:
            ValueError: If a FREE or DISTANCE joint does not have 6 DOFs.
        """
        dof_count = int(model.joint_dof_count)
        joint_for_dof = np.full(dof_count, -1, dtype=np.int32)

        joint_type = model.joint_type.numpy()
        self.revolute_only = bool(np.all(joint_type == int(JointType.REVOLUTE)))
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

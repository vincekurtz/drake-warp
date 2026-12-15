"""Drake's primitive tetrahedral meshes and pressure fields.

Checks the host generators in `drake_warp.hydroelastic.meshes` against the
properties Drake documents: element counts per primitive and proportion,
positive orientation of every element, a closed conforming boundary (every
boundary edge in exactly two outward-wound triangles, Euler characteristic
2), exact volumes, and the pressure fields' values, gradients, and margin
behavior. Host code only, so the tests run without a device.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from drake_warp.hydroelastic.geometry import build_bvh, build_cell_grid
from drake_warp.hydroelastic.kernels import GRID_CELLS
from drake_warp.hydroelastic.meshes import (
    TessellationStrategy,
    VolumeMesh,
    linear_field,
    make_box_pressure_field,
    make_box_volume_mesh,
    make_capsule_pressure_field,
    make_capsule_volume_mesh,
    make_sphere_pressure_field,
    make_sphere_volume_mesh,
    make_unit_sphere_mesh,
    sphere_refinement_level,
)


def _check_mesh(test: unittest.TestCase, mesh: VolumeMesh, volume=None):
    """Orientation, conforming closed boundary, and volume agreement."""
    signed = mesh.signed_volumes()
    test.assertTrue(
        np.all(signed > 0.0), "every element is positively oriented"
    )
    triangles = mesh.boundary_triangles()
    edge_count: dict[tuple[int, int], int] = {}
    for tri in triangles:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            key = tuple(sorted((int(tri[a]), int(tri[b]))))
            edge_count[key] = edge_count.get(key, 0) + 1
    test.assertTrue(all(c == 2 for c in edge_count.values()), "closed surface")
    euler = len(np.unique(triangles)) - len(edge_count) + len(triangles)
    test.assertEqual(euler, 2)
    # The outward-wound boundary encloses the same volume as the elements.
    p = mesh.vertices
    six = sum(float(np.cross(p[t[0]], p[t[1]]) @ p[t[2]]) for t in triangles)
    test.assertAlmostEqual(six / 6.0, float(signed.sum()), places=12)
    if volume is not None:
        test.assertAlmostEqual(float(signed.sum()), volume, places=12)


class TestBoxMesh(unittest.TestCase):
    def test_cube_has_point_medial_axis(self):
        mesh = make_box_volume_mesh((0.1, 0.1, 0.1))
        self.assertEqual((mesh.num_elements, mesh.num_vertices), (24, 15))
        _check_mesh(self, mesh, volume=0.2**3)

    def test_long_box_has_line_medial_axis_on_every_axis(self):
        for half in ((0.1, 0.1, 0.3), (0.3, 0.1, 0.1), (0.1, 0.3, 0.1)):
            mesh = make_box_volume_mesh(half)
            self.assertEqual((mesh.num_elements, mesh.num_vertices), (40, 17))
            _check_mesh(self, mesh, volume=8.0 * float(np.prod(half)))
            # The medial line lies along the long axis.
            lo, hi = mesh.vertices.min(axis=0), mesh.vertices.max(axis=0)
            np.testing.assert_allclose(hi, half)
            np.testing.assert_allclose(lo, -np.asarray(half))

    def test_general_box_has_rectangle_medial_axis(self):
        for half in (
            (0.1, 0.2, 0.3),
            (0.2, 0.1, 0.3),
            (0.2, 0.3, 0.1),
            (0.3, 0.3, 0.1),
        ):
            mesh = make_box_volume_mesh(half)
            self.assertEqual((mesh.num_elements, mesh.num_vertices), (44, 18))
            _check_mesh(self, mesh, volume=8.0 * float(np.prod(half)))
            np.testing.assert_allclose(mesh.vertices.max(axis=0), half)

    def test_box_field_is_scaled_distance_to_boundary(self):
        half = (0.1, 0.2, 0.3)
        E = 2.0e5
        mesh = make_box_volume_mesh(half)
        field = make_box_pressure_field(half, mesh, E, 0.0)
        depth = (np.asarray(half) - np.abs(mesh.vertices)).min(axis=1)
        np.testing.assert_allclose(field.values, E * depth / 0.1)
        self.assertAlmostEqual(field.values.max(), E)
        # Every element's gradient has magnitude E/H and points away from
        # its nearest face.
        np.testing.assert_allclose(
            np.linalg.norm(field.gradients, axis=1), E / 0.1
        )
        # The linear function reproduces the vertex values.
        for e in range(mesh.num_elements):
            for v in mesh.tets[e]:
                self.assertAlmostEqual(
                    field.evaluate_cartesian(e, mesh.vertices[v]),
                    field.values[v],
                    delta=1e-6 * E,
                )

    def test_box_margin_keeps_zero_level_set_on_the_surface(self):
        half = np.array([0.1, 0.1, 0.1])
        delta = 0.01
        E = 1.0e5
        inflated = half + delta
        mesh = make_box_volume_mesh(inflated)
        field = make_box_pressure_field(inflated, mesh, E, delta)
        # Inflated-surface vertices carry -δ E/(H - δ); the center carries E.
        on_surface = np.isclose(np.abs(mesh.vertices).max(axis=1), inflated[0])
        np.testing.assert_allclose(field.values[on_surface], -delta * E / 0.1)
        self.assertAlmostEqual(field.values[~on_surface].max(), E)
        # On the original face x = 0.1 the pressure is zero in the four
        # elements of the +x face, which share its center vertex.
        center = int(
            np.flatnonzero(
                np.all(
                    np.isclose(mesh.vertices, [inflated[0], 0.0, 0.0]), axis=1
                )
            )[0]
        )
        face_tets = [
            e for e in range(mesh.num_elements) if center in mesh.tets[e]
        ]
        self.assertEqual(len(face_tets), 4)
        self.assertTrue(face_tets)
        for e in face_tets:
            self.assertAlmostEqual(
                field.evaluate_cartesian(e, np.array([0.1, 0.0, 0.0])),
                0.0,
                delta=1e-6 * E,
            )

    def test_rejections(self):
        with self.assertRaises(ValueError):
            make_box_volume_mesh((0.1, -0.1, 0.1))
        mesh = make_box_volume_mesh((0.1, 0.1, 0.1))
        with self.assertRaises(ValueError):
            make_box_pressure_field((0.1, 0.1, 0.1), mesh, 0.0, 0.0)
        with self.assertRaises(ValueError):
            make_box_pressure_field((0.1, 0.1, 0.1), mesh, 1.0e5, 0.1)


class TestSphereMesh(unittest.TestCase):
    def test_refinement_counts_per_strategy(self):
        for level in range(4):
            single = make_unit_sphere_mesh(
                level, TessellationStrategy.SINGLE_INTERIOR_VERTEX
            )
            dense = make_unit_sphere_mesh(
                level, TessellationStrategy.DENSE_INTERIOR_VERTICES
            )
            self.assertEqual(single.num_elements, 8 * 4**level)
            self.assertEqual(dense.num_elements, 8 ** (level + 1))
            _check_mesh(self, single)
            _check_mesh(self, dense)
            # The two strategies share the surface, hence the volume.
            self.assertAlmostEqual(
                float(single.signed_volumes().sum()),
                float(dense.signed_volumes().sum()),
                places=12,
            )
            # Surface vertices lie on the unit sphere; the single-interior
            # mesh has exactly one interior vertex, at the origin.
            radii = np.linalg.norm(single.vertices, axis=1)
            self.assertEqual(int(np.sum(radii < 0.5)), 1)
            np.testing.assert_allclose(radii[radii > 0.5], 1.0)

    def test_refinement_level_from_resolution_hint(self):
        r = 0.05
        self.assertEqual(sphere_refinement_level(r, 1.0), 0)
        self.assertEqual(sphere_refinement_level(r, 2.0 * r), 0)
        # Drake: ℒ = ⌈log₂(π / asin(e/2r))⌉ − 2.
        for hint in (0.07, 0.05, 0.03, 0.02, 0.01, 0.005):
            expected = max(
                0,
                math.ceil(math.log2(math.pi / math.asin(hint / (2.0 * r)))) - 2,
            )
            self.assertEqual(sphere_refinement_level(r, hint), expected)
        self.assertEqual(sphere_refinement_level(r, 1e-9), 8)
        mesh = make_sphere_volume_mesh(r, 0.02)
        self.assertEqual(mesh.num_elements, 128)
        self.assertAlmostEqual(
            float(np.linalg.norm(mesh.vertices, axis=1).max()), r
        )

    def test_sphere_field_is_linear_in_radius(self):
        r = 0.05
        E = 3.0e5
        mesh = make_sphere_volume_mesh(r, 0.02)
        field = make_sphere_pressure_field(r, mesh, E, 0.0)
        radii = np.linalg.norm(mesh.vertices, axis=1)
        np.testing.assert_allclose(
            field.values, E * (1.0 - radii / r), atol=1e-9
        )
        # Gradients point toward the center with magnitude close to E/r; the
        # chord approximation makes them slightly larger than E/r.
        magnitudes = np.linalg.norm(field.gradients, axis=1)
        self.assertGreater(magnitudes.min(), E / r * 0.999)
        self.assertLess(magnitudes.max(), E / r * 1.1)
        centroids = mesh.element_vertices().mean(axis=1)
        inward = -centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
        cosines = np.einsum("ij,ij->i", field.gradients, inward) / magnitudes
        self.assertGreater(cosines.min(), 0.99)

    def test_sphere_margin(self):
        r, delta, E = 0.05, 0.005, 1.0e5
        mesh = make_sphere_volume_mesh(r + delta, 0.02)
        field = make_sphere_pressure_field(r + delta, mesh, E, delta)
        self.assertAlmostEqual(field.values[0], E)
        np.testing.assert_allclose(field.values[1:], -delta * E / r)
        # The field crosses zero at the original radius along the x axis.
        e = next(
            e
            for e in range(mesh.num_elements)
            if np.allclose(
                mesh.vertices[mesh.tets[e]].mean(axis=0)[1:], 0.0, atol=0.03
            )
            and mesh.vertices[mesh.tets[e]].mean(axis=0)[0] > 0.0
        )
        self.assertAlmostEqual(
            field.evaluate_cartesian(e, np.array([r, 0.0, 0.0])),
            0.0,
            delta=1e-6 * E,
        )


class TestCapsuleMesh(unittest.TestCase):
    def test_counts_follow_rim_vertex_count(self):
        r, length = 0.05, 0.2
        for n in (3, 5, 8, 12):
            hint = 2.0 * math.pi * r / n * 0.999
            mesh = make_capsule_volume_mesh(r, length, hint)
            k = n // 2
            self.assertEqual(mesh.num_elements, 4 * n * (k - 1) + 5 * n)
            self.assertEqual(mesh.num_vertices, 2 * n * k + 4)
            _check_mesh(self, mesh)
            np.testing.assert_allclose(mesh.vertices[0], [0.0, 0.0, length / 2])
            np.testing.assert_allclose(
                mesh.vertices[1], [0.0, 0.0, -length / 2]
            )
            # Surface vertices are at distance r from the medial segment.
            z = np.clip(mesh.vertices[4:, 2], -length / 2, length / 2)
            axis = np.stack([np.zeros_like(z), np.zeros_like(z), z], axis=1)
            np.testing.assert_allclose(
                np.linalg.norm(mesh.vertices[4:] - axis, axis=1), r, rtol=1e-12
            )
        # The coarsest mesh clamps n to 3.
        self.assertEqual(
            make_capsule_volume_mesh(r, length, 10.0).num_elements, 15
        )

    def test_capsule_field(self):
        r, length, E, delta = 0.05, 0.2, 2.0e5, 0.002
        mesh = make_capsule_volume_mesh(r + delta, length, 0.02)
        field = make_capsule_pressure_field(r + delta, length, mesh, E, delta)
        np.testing.assert_allclose(field.values[:2], E)
        np.testing.assert_allclose(field.values[2:], -delta * E / r)
        # Along the cylinder the gradient magnitude is E/(R - δ) = E/r.
        mid = mesh.element_vertices().mean(axis=1)
        cylinder = np.abs(mid[:, 2]) < 0.4 * length
        np.testing.assert_allclose(
            np.linalg.norm(field.gradients[cylinder], axis=1), E / r, rtol=0.02
        )
        with self.assertRaises(ValueError):
            make_capsule_pressure_field(r + delta, length, mesh, E, r + delta)
        with self.assertRaises(ValueError):
            make_capsule_pressure_field(r + delta, 0.5 * length, mesh, E, delta)


class TestLinearFieldAndBvh(unittest.TestCase):
    def test_gradient_reproduces_an_affine_function(self):
        mesh = make_box_volume_mesh((0.1, 0.2, 0.3))
        grad = np.array([3.0, -2.0, 0.5])
        offset = 7.0
        field = linear_field(mesh, mesh.vertices @ grad + offset)
        np.testing.assert_allclose(
            field.gradients, np.tile(grad, (mesh.num_elements, 1))
        )
        np.testing.assert_allclose(field.values_at_Mo, offset)

    def test_degenerate_element_is_rejected(self):
        vertices = np.array(
            [[0.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [1.0, 1.0, 0]]
        )
        mesh = VolumeMesh(vertices, np.array([[0, 1, 2, 3]]))
        with self.assertRaises(ValueError):
            linear_field(mesh, np.zeros(4))

    def test_bvh_skip_links_visit_every_leaf_exactly_once(self):
        mesh = make_sphere_volume_mesh(0.05, 0.01)
        lo, hi = mesh.element_bounds()
        bvh = build_bvh(lo, hi)
        self.assertEqual(bvh.num_nodes, 2 * mesh.num_elements - 1)
        # Every element is exactly one leaf, and the root's skip link ends
        # the walk.
        leaves = [t for t in bvh.tet if t >= 0]
        self.assertEqual(sorted(leaves), list(range(mesh.num_elements)))
        self.assertEqual(int(bvh.skip[0]), bvh.num_nodes)
        # Each node's box contains its children's boxes.
        for i in range(bvh.num_nodes):
            if bvh.tet[i] >= 0:
                np.testing.assert_allclose(bvh.lo[i], lo[bvh.tet[i]])
                np.testing.assert_allclose(bvh.hi[i], hi[bvh.tet[i]])
                continue
            left = i + 1
            right = int(bvh.skip[left])
            self.assertLess(right, int(bvh.skip[i]))
            for child in (left, right):
                self.assertTrue(np.all(bvh.lo[i] <= bvh.lo[child] + 1e-15))
                self.assertTrue(np.all(bvh.hi[i] >= bvh.hi[child] - 1e-15))
        # A query box overlapping one element reaches that leaf.
        target = 17
        query_lo, query_hi = lo[target], hi[target]
        node = 0
        visited = []
        while node < bvh.num_nodes:
            if np.all(query_lo <= bvh.hi[node]) and np.all(
                bvh.lo[node] <= query_hi
            ):
                if bvh.tet[node] >= 0:
                    visited.append(int(bvh.tet[node]))
                node += 1
            else:
                node = int(bvh.skip[node])
        self.assertIn(target, visited)


class TestCellGrid(unittest.TestCase):
    def test_every_element_registers_where_it_has_points(self):
        """Sampled points inside each element land in cells of its mask,
        and no element registers in a cell its bounds miss."""
        rng = np.random.default_rng(0)
        slab = make_box_volume_mesh((0.3, 0.3, 0.05))
        for mesh in (
            slab,
            make_box_volume_mesh((0.1, 0.1, 0.1)),
            make_capsule_volume_mesh(0.03, 0.1, 0.05),
        ):
            lo, cell, masks = build_cell_grid(mesh)
            p = mesh.element_vertices()
            for e in range(mesh.num_elements):
                bary = rng.dirichlet(np.ones(4), size=50)
                points = bary @ p[e]
                idx = np.floor((points - lo) / cell).astype(int)
                idx = np.clip(idx, 0, GRID_CELLS - 1)
                bits = (
                    GRID_CELLS * GRID_CELLS * idx[:, 0]
                    + GRID_CELLS * idx[:, 1]
                    + idx[:, 2]
                )
                for b in np.unique(bits):
                    self.assertTrue((int(masks[e]) >> int(b)) & 1)
                # Cells outside the element's bounds are never registered.
                e_lo = p[e].min(axis=0)
                e_hi = p[e].max(axis=0)
                for b in range(GRID_CELLS**3):
                    if not (int(masks[e]) >> b) & 1:
                        continue
                    ix, iy, iz = np.unravel_index(b, (GRID_CELLS,) * 3)
                    c_lo = lo + cell * np.array([ix, iy, iz])
                    c_hi = c_lo + cell
                    self.assertTrue(np.all(c_lo <= e_hi + 1e-4))
                    self.assertTrue(np.all(c_hi >= e_lo - 1e-4))
            # The slab's elements are far from filling every cell.
            if mesh is slab:
                counts = [bin(int(m)).count("1") for m in masks]
                self.assertLess(np.mean(counts), 0.5 * GRID_CELLS**3)


if __name__ == "__main__":
    unittest.main()

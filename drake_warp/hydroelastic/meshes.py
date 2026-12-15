"""Drake's tetrahedral meshes and linear pressure fields for primitives.

Host-side float64 transcriptions of Drake's mesh generators and pressure
fields (`geometry/proximity/make_{box,sphere,capsule}_{mesh,field}`), so
that a DrakeWarp compliant geometry is vertex-for-vertex the mesh Drake
would build for the same shape. Every function takes the *inflated* shape,
as Drake does: the caller grows the primitive by the margin δ and the
pressure field puts its zero level set back on the original surface
(see `geometry.py`).

Tetrahedra follow Drake's `VolumeElement` convention: the first three
vertices wind with their right-handed normal pointing into the element and
the fourth vertex lies on the positive side, so every signed volume is
positive. `linear_field` computes the per-element data a
`VolumeMeshFieldLinear` holds: ∇p per element (from the barycentric
gradients ∇bᵢ = (AB×AC)/((AB×AC)·AV)) and the value p(Mo) of each element's
linear function at the mesh origin, so p(x) = ∇p·x + p(Mo) on the element.

Notation: positions are p_MV for vertex V in the geometry frame M [m];
pressures are in Pa; E is the hydroelastic modulus [Pa] and δ the margin
[m].
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np

# The four faces of a tetrahedron, indexed by the opposite vertex: face f is
# {0, 1, 2, 3} \ {f}. Drake's `VolumeMesh` orders them the same way.
TET_FACE_VERTICES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))

# Drake's `DistanceToPointRelativeTolerance(size) = 1e-14 * max(1, size)`.
_RELATIVE_TOLERANCE_SCALE = 1.0e-14


def distance_to_point_relative_tolerance(size: float) -> float:
    """Drake's relative tolerance for near-degenerate dimensions [m]."""
    return _RELATIVE_TOLERANCE_SCALE * max(1.0, float(size))


class TessellationStrategy(enum.IntEnum):
    """Drake's `TessellationStrategy` for the sphere mesh."""

    SINGLE_INTERIOR_VERTEX = 0
    """The interior of the volume mesh has a single vertex (Drake's
    hydroelastic default)."""
    DENSE_INTERIOR_VERTICES = 1
    """The interior has many vertices to keep tetrahedra well shaped."""


@dataclass(frozen=True)
class VolumeMesh:
    """A tetrahedral mesh in its geometry frame M.

    Attributes:
        vertices: p_MV for each vertex, float64, shape [V, 3] [m].
        tets: Vertex indices of each element, int, shape [T, 4], in Drake's
            positive orientation.
    """

    vertices: np.ndarray
    tets: np.ndarray

    def __post_init__(self) -> None:
        vertices = np.ascontiguousarray(self.vertices, dtype=np.float64)
        tets = np.ascontiguousarray(self.tets, dtype=np.int64)
        if vertices.ndim != 2 or vertices.shape[1] != 3:
            raise ValueError("vertices must have shape [V, 3].")
        if tets.ndim != 2 or tets.shape[1] != 4:
            raise ValueError("tets must have shape [T, 4].")
        if tets.size and (tets.min() < 0 or tets.max() >= len(vertices)):
            raise ValueError("tets index vertices out of range.")
        object.__setattr__(self, "vertices", vertices)
        object.__setattr__(self, "tets", tets)

    @property
    def num_vertices(self) -> int:
        return int(self.vertices.shape[0])

    @property
    def num_elements(self) -> int:
        return int(self.tets.shape[0])

    def element_vertices(self) -> np.ndarray:
        """p_MV of the four vertices of every element, shape [T, 4, 3]."""
        return self.vertices[self.tets]

    def signed_volumes(self) -> np.ndarray:
        """Signed volume of each element [m³]; positive when well oriented."""
        p = self.element_vertices()
        ab = p[:, 1] - p[:, 0]
        ac = p[:, 2] - p[:, 0]
        ad = p[:, 3] - p[:, 0]
        return np.einsum("ij,ij->i", np.cross(ab, ac), ad) / 6.0

    def inward_normals(self) -> np.ndarray:
        """Unit inward normal of face f of each element, shape [T, 4, 3].

        Follows Drake's `VolumeMesh::ComputePositionDependentQuantities`:
        with vertices a, b, c, d the faces across from a, b, c, d have
        inward normals bd×bc, ac×ad, ad×ab and ab×ac.
        """
        p = self.element_vertices()
        a, b, c, d = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
        ab, ac, ad = b - a, c - a, d - a
        bc, bd = c - b, d - b
        normals = np.stack(
            [
                np.cross(bd, bc),
                np.cross(ac, ad),
                np.cross(ad, ab),
                np.cross(ab, ac),
            ],
            axis=1,
        )
        lengths = np.linalg.norm(normals, axis=2, keepdims=True)
        return normals / lengths

    def element_bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """Axis-aligned bounds of each element in M, each shape [T, 3]."""
        p = self.element_vertices()
        return p.min(axis=1), p.max(axis=1)

    def bounding_radius(self) -> float:
        """Radius about Mo of the sphere enclosing every vertex [m]."""
        if self.num_vertices == 0:
            return 0.0
        return float(np.linalg.norm(self.vertices, axis=1).max())

    def face_neighbors(self) -> np.ndarray:
        """Element across face f of each element, or -1, shape [T, 4]."""
        faces: dict[tuple[int, int, int], tuple[int, int]] = {}
        neighbors = np.full((self.num_elements, 4), -1, dtype=np.int64)
        for e, tet in enumerate(self.tets):
            for f, local in enumerate(TET_FACE_VERTICES):
                key = tuple(sorted(int(tet[i]) for i in local))
                other = faces.pop(key, None)
                if other is None:
                    faces[key] = (e, f)
                else:
                    oe, of = other
                    neighbors[e, f] = oe
                    neighbors[oe, of] = e
        return neighbors

    def boundary_triangles(self) -> np.ndarray:
        """Outward-wound surface triangles, shape [F, 3] vertex indices."""
        neighbors = self.face_neighbors()
        triangles = []
        normals = self.inward_normals()
        p = self.element_vertices()
        for e in range(self.num_elements):
            for f, local in enumerate(TET_FACE_VERTICES):
                if neighbors[e, f] >= 0:
                    continue
                tri = [int(self.tets[e, i]) for i in local]
                # Wind so the right-handed normal points outward (against
                # the inward normal).
                v = p[e, list(local)]
                n = np.cross(v[1] - v[0], v[2] - v[0])
                if np.dot(n, normals[e, f]) > 0.0:
                    tri[1], tri[2] = tri[2], tri[1]
                triangles.append(tri)
        return np.asarray(triangles, dtype=np.int64).reshape(-1, 3)


@dataclass(frozen=True)
class LinearField:
    """A piecewise-linear scalar field on a `VolumeMesh` (Drake's
    `VolumeMeshFieldLinear` with gradients).

    Attributes:
        values: Field value at each vertex, shape [V].
        gradients: ∇p on each element in M, shape [T, 3].
        values_at_Mo: Each element's linear function evaluated at Mo, shape
            [T], so that p(x) = gradients[e]·x + values_at_Mo[e] on element e.
    """

    values: np.ndarray
    gradients: np.ndarray
    values_at_Mo: np.ndarray

    def evaluate_cartesian(self, e: int, p_MQ: np.ndarray) -> float:
        """p on element `e` at the point p_MQ, extrapolated if outside."""
        return float(self.gradients[e] @ p_MQ + self.values_at_Mo[e])


def linear_field(mesh: VolumeMesh, values: np.ndarray) -> LinearField:
    """Build the per-element gradients of a linear field on `mesh`.

    Args:
        mesh: The tetrahedral mesh.
        values: Field value at each vertex, shape [V].

    Returns:
        The `LinearField`.

    Raises:
        ValueError: An element is degenerate, so the gradient is undefined
            (Drake marks the whole field degenerate in that case).
    """
    values = np.ascontiguousarray(values, dtype=np.float64).reshape(-1)
    if values.shape[0] != mesh.num_vertices:
        raise ValueError("One field value per vertex is required.")
    p = mesh.element_vertices()
    gradients = np.zeros((mesh.num_elements, 3), dtype=np.float64)
    eps = np.finfo(np.float64).eps
    for i in range(4):
        # Vertices A, B, C are the other three in cyclic order; V is vertex i.
        a = p[:, (i + 1) % 4]
        b = p[:, (i + 2) % 4]
        c = p[:, (i + 3) % 4]
        v = p[:, i]
        area_vector = np.cross(b - a, c - a)
        signed_volume = np.einsum("ij,ij->i", area_vector, v - a)
        if np.any(np.abs(signed_volume) <= eps):
            raise ValueError(
                "A mesh element is degenerate; cannot compute its gradient."
            )
        grad_b = area_vector / signed_volume[:, None]
        gradients += values[mesh.tets[:, i]][:, None] * grad_b
    v0 = mesh.tets[:, 0]
    values_at_Mo = values[v0] - np.einsum("ij,ij->i", gradients, p[:, 0])
    return LinearField(values, gradients, values_at_Mo)


# --- Box -----------------------------------------------------------------


def _box_with_point_ma(length: float) -> VolumeMesh:
    """Drake's `MakeBoxWithPointMa`: a cube split by its point medial axis.

    24 tetrahedra on 15 vertices: the 8 corners, the center, and the 6 face
    centers. Each tet has the center as one vertex, a face center as its
    last vertex, and one cube edge.
    """
    elements = np.array(
        [
            [8, 0, 4, 11],
            [3, 8, 1, 9],
            [0, 8, 4, 13],
            [8, 7, 3, 14],
            [8, 5, 4, 10],
            [8, 0, 1, 9],
            [5, 8, 1, 14],
            [0, 8, 2, 9],
            [2, 8, 3, 9],
            [8, 4, 6, 10],
            [7, 8, 6, 10],
            [8, 5, 1, 11],
            [4, 8, 6, 13],
            [8, 5, 7, 14],
            [8, 7, 6, 12],
            [8, 6, 2, 12],
            [5, 8, 7, 10],
            [5, 8, 4, 11],
            [8, 3, 1, 14],
            [8, 2, 3, 12],
            [7, 8, 3, 12],
            [8, 0, 2, 13],
            [6, 8, 2, 13],
            [0, 8, 1, 11],
        ],
        dtype=np.int64,
    )
    L = length / 2.0
    vertices = np.array(
        [
            # Vertices 0 to 7: the eight corners (±L, ±L, ±L).
            [-L, -L, -L],
            [-L, -L, L],
            [-L, L, -L],
            [-L, L, L],
            [L, -L, -L],
            [L, -L, L],
            [L, L, -L],
            [L, L, L],
            # Vertex 8: the point medial axis at the box origin.
            [0.0, 0.0, 0.0],
            # Vertices 9 to 14: the six face centers.
            [-L, 0.0, 0.0],
            [L, 0.0, 0.0],
            [0.0, -L, 0.0],
            [0.0, L, 0.0],
            [0.0, 0.0, -L],
            [0.0, 0.0, L],
        ],
        dtype=np.float64,
    )
    return VolumeMesh(vertices, elements)


def _box_with_line_ma(half_sizes: np.ndarray) -> VolumeMesh:
    """Drake's `MakeBoxWithLineMa`: two equal short sides, one long side.

    40 tetrahedra on 17 vertices. Built in a canonical frame with the long
    side along z and rotated back to the box frame.
    """
    elements = np.array(
        [
            [5, 10, 4, 13],
            [3, 1, 8, 16],
            [7, 8, 5, 16],
            [6, 9, 4, 12],
            [8, 1, 5, 16],
            [2, 10, 3, 11],
            [6, 7, 10, 12],
            [10, 5, 4, 12],
            [10, 0, 1, 11],
            [7, 6, 10, 14],
            [8, 7, 5, 12],
            [3, 8, 7, 16],
            [6, 9, 2, 15],
            [9, 0, 2, 15],
            [1, 8, 10, 11],
            [1, 3, 8, 11],
            [8, 3, 10, 11],
            [2, 9, 10, 11],
            [0, 9, 2, 11],
            [10, 9, 0, 11],
            [8, 3, 7, 14],
            [8, 7, 10, 14],
            [9, 6, 2, 14],
            [10, 6, 9, 14],
            [10, 2, 3, 14],
            [3, 8, 10, 14],
            [9, 2, 10, 14],
            [9, 4, 0, 15],
            [9, 6, 4, 15],
            [10, 9, 4, 13],
            [4, 9, 0, 13],
            [8, 10, 5, 13],
            [1, 8, 5, 13],
            [0, 10, 1, 13],
            [9, 10, 0, 13],
            [8, 1, 10, 13],
            [10, 8, 5, 12],
            [7, 8, 10, 12],
            [9, 10, 4, 12],
            [6, 10, 9, 12],
        ],
        dtype=np.int64,
    )
    z_dir = int(np.argmax(half_sizes))
    L2 = float(half_sizes[z_dir])
    x_dir = (z_dir + 1) % 3
    L1 = float(half_sizes[x_dir])
    Lm = L2 - L1  # medial-axis half length
    vertices = np.array(
        [
            # Vertices 0 to 7: the corners (±L1, ±L1, ±L2).
            [-L1, -L1, -L2],
            [-L1, -L1, L2],
            [-L1, L1, -L2],
            [-L1, L1, L2],
            [L1, -L1, -L2],
            [L1, -L1, L2],
            [L1, L1, -L2],
            [L1, L1, L2],
            # Vertices 8 and 9: the endpoints of the medial line.
            [0.0, 0.0, Lm],
            [0.0, 0.0, -Lm],
            # Vertex 10: the box center.
            [0.0, 0.0, 0.0],
            # Vertices 11 to 16: the face centers.
            [-L1, 0.0, 0.0],
            [L1, 0.0, 0.0],
            [0.0, -L1, 0.0],
            [0.0, L1, 0.0],
            [0.0, 0.0, -L2],
            [0.0, 0.0, L2],
        ],
        dtype=np.float64,
    )
    if z_dir == 0:
        # Rotate 90 degrees about the canonical y axis.
        vertices = np.stack(
            [-vertices[:, 2], vertices[:, 1], vertices[:, 0]], axis=1
        )
    elif z_dir == 1:
        # Rotate 90 degrees about the canonical x axis.
        vertices = np.stack(
            [vertices[:, 0], -vertices[:, 2], vertices[:, 1]], axis=1
        )
    return VolumeMesh(vertices, elements)


def _box_with_rectangle_ma(half_sizes: np.ndarray) -> VolumeMesh:
    """Drake's `MakeBoxWithRectangleMa`: a box whose medial axis is a
    rectangle.

    44 tetrahedra on 18 vertices. Built in a canonical frame with the
    shortest side along x (normal to the medial rectangle) and rotated back.
    """
    elements = np.array(
        [
            [4, 11, 6, 16],
            [8, 5, 1, 14],
            [5, 9, 8, 17],
            [5, 4, 8, 13],
            [5, 8, 1, 17],
            [0, 11, 2, 12],
            [7, 9, 6, 13],
            [3, 7, 9, 15],
            [3, 2, 9, 12],
            [9, 7, 6, 15],
            [1, 9, 3, 17],
            [6, 11, 2, 16],
            [2, 11, 9, 12],
            [9, 8, 1, 12],
            [9, 5, 8, 13],
            [5, 9, 7, 13],
            [8, 9, 11, 12],
            [8, 0, 1, 12],
            [11, 4, 6, 13],
            [9, 1, 3, 12],
            [4, 5, 8, 14],
            [7, 3, 9, 17],
            [9, 5, 7, 17],
            [8, 11, 10, 12],
            [0, 8, 10, 12],
            [11, 0, 10, 12],
            [8, 9, 1, 17],
            [11, 6, 2, 15],
            [11, 9, 6, 15],
            [2, 3, 9, 15],
            [11, 2, 9, 15],
            [4, 0, 10, 16],
            [11, 4, 10, 16],
            [11, 0, 2, 16],
            [0, 11, 10, 16],
            [4, 8, 10, 14],
            [0, 4, 10, 14],
            [0, 8, 1, 14],
            [8, 0, 10, 14],
            [9, 11, 6, 13],
            [9, 8, 11, 13],
            [8, 4, 10, 13],
            [11, 8, 10, 13],
            [4, 11, 10, 13],
        ],
        dtype=np.int64,
    )
    x_dir = int(np.argmin(half_sizes))
    L1 = float(half_sizes[x_dir])
    L2 = float(half_sizes[1])
    L3 = float(half_sizes[2])
    if x_dir == 2:
        L2 = float(half_sizes[1])
        L3 = float(half_sizes[0])
    elif x_dir == 1:
        L3 = float(half_sizes[2])
        L2 = float(half_sizes[0])
    Lm2 = L2 - L1
    Lm3 = L3 - L1
    vertices = np.array(
        [
            # Vertices 0 to 7: the corners.
            [-L1, -L2, -L3],
            [-L1, -L2, L3],
            [-L1, L2, -L3],
            [-L1, L2, L3],
            [L1, -L2, -L3],
            [L1, -L2, L3],
            [L1, L2, -L3],
            [L1, L2, L3],
            # Vertices 8 to 11: the corners of the medial rectangle.
            [0.0, -Lm2, Lm3],
            [0.0, Lm2, Lm3],
            [0.0, -Lm2, -Lm3],
            [0.0, Lm2, -Lm3],
            # Vertices 12 to 17: the face centers.
            [-L1, 0.0, 0.0],
            [L1, 0.0, 0.0],
            [0.0, -L2, 0.0],
            [0.0, L2, 0.0],
            [0.0, 0.0, -L3],
            [0.0, 0.0, L3],
        ],
        dtype=np.float64,
    )
    if x_dir == 2:
        # Rotate 90 degrees about the canonical y axis.
        vertices = np.stack(
            [-vertices[:, 2], vertices[:, 1], vertices[:, 0]], axis=1
        )
    elif x_dir == 1:
        # Rotate 90 degrees about the canonical z axis.
        vertices = np.stack(
            [-vertices[:, 1], vertices[:, 0], vertices[:, 2]], axis=1
        )
    return VolumeMesh(vertices, elements)


def make_box_volume_mesh(half_sizes) -> VolumeMesh:
    """Drake's `MakeBoxVolumeMeshWithMaAndSymmetricTriangles`.

    Subdivides the box by its medial axis and splits every face into four
    congruent triangles. Depending on the box's proportions the mesh has
    24, 40, or 44 tetrahedra.

    Args:
        half_sizes: The box half extents (hx, hy, hz) [m].

    Returns:
        The mesh in the box frame, centered at the box center.
    """
    half = np.asarray(half_sizes, dtype=np.float64).reshape(3)
    if np.any(half <= 0.0):
        raise ValueError("Box half sizes must be positive.")
    min_half = float(half.min())
    central = half - min_half
    tolerance = distance_to_point_relative_tolerance(min_half)
    central = np.where(central > tolerance, central, 0.0)
    zeros = int(np.count_nonzero(central == 0.0))
    if zeros == 3:
        return _box_with_point_ma(2.0 * min_half)
    if zeros == 2:
        return _box_with_line_ma(half)
    return _box_with_rectangle_ma(half)


def make_box_pressure_field(
    half_sizes, mesh: VolumeMesh, hydroelastic_modulus: float, margin: float
) -> LinearField:
    """Drake's `MakeBoxPressureField`.

    p(V) = E·e(V) with the extent e = (d − δ)/(H − δ), where d is the
    distance from V to the nearest face (positive inside), H the smallest
    half size, and δ the margin. All of Drake's box mesh vertices lie inside
    or on the box, so d = minᵢ(hᵢ − |xᵢ|).

    Args:
        half_sizes: Half extents of the (inflated) box [m].
        mesh: The box mesh, from `make_box_volume_mesh(half_sizes)`.
        hydroelastic_modulus: E [Pa], positive.
        margin: δ [m], smaller than the smallest half size.
    """
    half = np.asarray(half_sizes, dtype=np.float64).reshape(3)
    E = float(hydroelastic_modulus)
    if E <= 0.0:
        raise ValueError("hydroelastic_modulus must be positive.")
    min_half = float(half.min())
    if not min_half > margin:
        raise ValueError("The box's smallest half size must exceed margin.")
    depth = (half[None, :] - np.abs(mesh.vertices)).min(axis=1)
    extent = (depth - margin) / (min_half - margin)
    return linear_field(mesh, E * extent)


# --- Sphere ----------------------------------------------------------------

_TET_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _sphere_mesh_level0() -> tuple[VolumeMesh, np.ndarray]:
    """Drake's `MakeSphereMeshLevel0`: an octahedron with a center vertex.

    Returns the mesh and a boolean per vertex marking surface vertices.
    """
    vertices = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ]
    )
    tets = np.array(
        [
            # Top tetrahedra.
            [1, 5, 2, 0],
            [2, 5, 3, 0],
            [3, 5, 4, 0],
            [4, 5, 1, 0],
            # Bottom tetrahedra.
            [2, 6, 1, 0],
            [3, 6, 2, 0],
            [4, 6, 3, 0],
            [1, 6, 4, 0],
        ],
        dtype=np.int64,
    )
    is_boundary = np.ones(7, dtype=bool)
    is_boundary[0] = False
    return VolumeMesh(vertices, tets), is_boundary


def _split_octahedron(
    vertex_indices: list[int], p_MVs: np.ndarray
) -> list[list[int]]:
    """Drake's `SplitOctohedron`: the best four tets of the inner octahedron.

    `vertex_indices` are the edge-midpoint vertices in the order ab, ac,
    ad, bc, bd, cd (e, f, g, h, i, j). The split axis (gh, fi, or ej) with
    the largest summed quality Q' = v²/(Σl²)³ wins.
    """
    e, f, g, h, i, j = range(6)
    candidates = (
        ((g, h, i, e), (g, f, h, e), (g, i, h, j), (g, h, f, j)),
        ((f, i, e, h), (f, i, h, j), (f, i, j, g), (f, e, i, g)),
        ((e, h, j, i), (e, i, j, g), (e, g, j, f), (e, f, j, h)),
    )

    def quality(local: tuple[int, int, int, int]) -> float:
        idx = [vertex_indices[k] for k in local]
        p = p_MVs[idx]
        volume = float(np.cross(p[1] - p[0], p[2] - p[0]) @ (p[3] - p[0])) / 6
        denom = 0.0
        for a in range(4):
            for b in range(a + 1, 4):
                d = p[a] - p[b]
                denom += float(d @ d)
        return volume * volume / (denom * denom * denom)

    best = None
    best_quality = -1.0
    for tets in candidates:
        q = sum(quality(t) for t in tets)
        if q > best_quality:
            best_quality = q
            best = tets
    assert best is not None and best_quality > 0.0
    return [[vertex_indices[k] for k in t] for t in best]


def _refine_unit_sphere_mesh(
    mesh: VolumeMesh, is_boundary: np.ndarray
) -> tuple[VolumeMesh, np.ndarray]:
    """Drake's `RefineUnitSphereMesh`: split every tet into eight."""
    vertices = [v for v in mesh.vertices]
    boundary = list(is_boundary)
    edge_vertex: dict[tuple[int, int], int] = {}
    for tet in mesh.tets:
        for a, b in _TET_EDGES:
            key = tuple(sorted((int(tet[a]), int(tet[b]))))
            if key in edge_vertex:
                continue
            p = (mesh.vertices[key[0]] + mesh.vertices[key[1]]) / 2.0
            on_surface = bool(is_boundary[key[0]] and is_boundary[key[1]])
            if on_surface:
                p = p / np.linalg.norm(p)
            edge_vertex[key] = len(vertices)
            vertices.append(p)
            boundary.append(on_surface)
    p_MVs = np.asarray(vertices)
    tets: list[list[int]] = []
    for tet in mesh.tets:
        a, b, c, d = (int(v) for v in tet)

        def mid(u: int, w: int) -> int:
            return edge_vertex[tuple(sorted((u, w)))]

        e, f, g = mid(a, b), mid(a, c), mid(a, d)
        h, i, j = mid(b, c), mid(b, d), mid(c, d)
        tets.append([a, e, f, g])
        tets.append([b, h, e, i])
        tets.append([f, h, c, j])
        tets.append([j, g, i, d])
        tets.extend(_split_octahedron([e, f, g, h, i, j], p_MVs))
    return VolumeMesh(p_MVs, np.asarray(tets)), np.asarray(boundary)


def _refine_unit_sphere_mesh_on_surface(
    mesh: VolumeMesh, center_index: int
) -> VolumeMesh:
    """Drake's `RefineUnitSphereMeshOnSurface`: split each surface face into
    four, keeping the single interior vertex."""
    vertices = [v for v in mesh.vertices]
    edge_vertex: dict[tuple[int, int], int] = {}
    for tet in mesh.tets:
        assert int(tet[3]) == center_index
        for a, b in ((0, 1), (0, 2), (1, 2)):
            key = tuple(sorted((int(tet[a]), int(tet[b]))))
            if key in edge_vertex:
                continue
            p = (mesh.vertices[key[0]] + mesh.vertices[key[1]]) / 2.0
            p = p / np.linalg.norm(p)
            edge_vertex[key] = len(vertices)
            vertices.append(p)
    tets: list[list[int]] = []
    v0 = center_index
    for tet in mesh.tets:
        a, b, c = (int(v) for v in tet[:3])
        d = edge_vertex[tuple(sorted((b, c)))]
        e = edge_vertex[tuple(sorted((a, b)))]
        f = edge_vertex[tuple(sorted((a, c)))]
        tets.append([a, e, f, v0])
        tets.append([b, d, e, v0])
        tets.append([c, f, d, v0])
        tets.append([e, d, f, v0])
    return VolumeMesh(np.asarray(vertices), np.asarray(tets))


def make_unit_sphere_mesh(
    refinement_level: int, strategy: TessellationStrategy
) -> VolumeMesh:
    """Drake's `MakeUnitSphereMesh`: refine the octahedron `refinement_level`
    times with the given strategy."""
    if refinement_level < 0:
        raise ValueError("refinement_level must be non-negative.")
    mesh, is_boundary = _sphere_mesh_level0()
    if strategy == TessellationStrategy.SINGLE_INTERIOR_VERTEX:
        center_index = int(np.flatnonzero(~is_boundary)[0])
        for _ in range(refinement_level):
            mesh = _refine_unit_sphere_mesh_on_surface(mesh, center_index)
    elif strategy == TessellationStrategy.DENSE_INTERIOR_VERTICES:
        for _ in range(refinement_level):
            mesh, is_boundary = _refine_unit_sphere_mesh(mesh, is_boundary)
    else:
        raise ValueError(f"Unknown tessellation strategy {strategy!r}.")
    return mesh


def sphere_refinement_level(radius: float, resolution_hint: float) -> int:
    """Drake's refinement level ℒ = max(0, ⌈log₂(π / asin(e/2r))⌉ − 2), with
    e = min(resolution_hint, 2r), capped at 8."""
    if resolution_hint <= 0.0:
        raise ValueError("resolution_hint must be positive.")
    edge_length = min(float(resolution_hint), 2.0 * radius)
    level = int(
        math.ceil(math.log2(math.pi / math.asin(edge_length / (2.0 * radius))))
        - 2
    )
    return min(max(0, level), 8)


def make_sphere_volume_mesh(
    radius: float,
    resolution_hint: float,
    strategy: TessellationStrategy = (
        TessellationStrategy.SINGLE_INTERIOR_VERTEX
    ),
) -> VolumeMesh:
    """Drake's `MakeSphereVolumeMesh`.

    Args:
        radius: Sphere radius [m].
        resolution_hint: Target edge length along the equator [m]. Values at
            or above the diameter give the octahedron.
        strategy: Interior tessellation strategy.
    """
    if radius <= 0.0:
        raise ValueError("radius must be positive.")
    level = sphere_refinement_level(radius, resolution_hint)
    unit = make_unit_sphere_mesh(level, strategy)
    return VolumeMesh(unit.vertices * radius, unit.tets)


def make_sphere_pressure_field(
    radius: float, mesh: VolumeMesh, hydroelastic_modulus: float, margin: float
) -> LinearField:
    """Drake's `MakeSpherePressureField`: p(V) = E (R − |p_MV| − δ)/(R − δ),
    with a near-zero surface distance snapped to the surface value."""
    E = float(hydroelastic_modulus)
    if E <= 0.0:
        raise ValueError("hydroelastic_modulus must be positive.")
    if not radius > margin:
        raise ValueError("radius must exceed margin.")
    extent_epsilon = 1e-14
    min_extent = -margin / (radius - margin)
    distance = radius - np.linalg.norm(mesh.vertices, axis=1)
    extent = (distance - margin) / (radius - margin)
    extent = np.where(
        np.abs(distance / radius) < extent_epsilon, min_extent, extent
    )
    return linear_field(mesh, E * extent)


# --- Capsule ---------------------------------------------------------------


def _split_triangular_prism(v0, v1, v2, v3, v4, v5) -> list[list[int]]:
    """Drake's `SplitTriangularPrismToTetrahedra`."""
    elements = []
    previous = v3
    for nxt in (v4, v1, v2):
        elements.append([previous, nxt, v0, v5])
        previous = nxt
    return elements


def _split_pyramid(v0, v1, v2, v3, v4) -> list[list[int]]:
    """Drake's `SplitPyramidToTetrahedra`."""
    elements = []
    previous = v3
    for nxt in (v4, v1):
        elements.append([previous, nxt, v0, v2])
        previous = nxt
    return elements


def make_capsule_volume_mesh(
    radius: float, length: float, resolution_hint: float
) -> VolumeMesh:
    """Drake's `MakeCapsuleVolumeMesh`: medial-axis subdivision of a capsule.

    The capsule's axis is z; `length` is the cylindrical part. Vertices 0
    and 1 are the medial endpoints (0, 0, ±length/2), vertices 2 and 3 the
    poles, and the rest lie on the surface. The rim has
    n = ⌊clamp(2πr/h, 3, 706)⌋ vertices for h = `resolution_hint`, as in
    Drake's implementation (its header documents ⌈2πr/h⌉).
    """
    if radius <= 0.0 or length < 0.0 or resolution_hint <= 0.0:
        raise ValueError(
            "capsule radius and resolution_hint must be positive and length "
            "nonnegative."
        )
    medial_top_z = length / 2.0
    medial_bottom_z = -medial_top_z
    top_z = medial_top_z + radius
    bottom_z = -top_z
    n = int(min(max(2.0 * math.pi * radius / resolution_hint, 3.0), 706.0))
    circles = n // 2

    vertices: list[list[float]] = []
    medial_top = len(vertices)
    vertices.append([0.0, 0.0, medial_top_z])
    medial_bottom = len(vertices)
    vertices.append([0.0, 0.0, medial_bottom_z])
    top = len(vertices)
    vertices.append([0.0, 0.0, top_z])
    bottom = len(vertices)
    vertices.append([0.0, 0.0, bottom_z])

    top_cap = [0] * (circles * n)
    bottom_cap = [0] * (circles * n)
    theta_step = (math.pi / 2.0) / circles
    phi_step = 2.0 * math.pi / n
    for i in range(circles):
        theta = math.pi / 2.0 - i * theta_step
        s = math.sin(theta)
        top_circle_z = radius * math.cos(theta) + medial_top_z
        bottom_circle_z = -top_circle_z
        for j in range(n):
            phi = j * phi_step
            x = radius * s * math.cos(phi)
            y = radius * s * math.sin(phi)
            top_cap[n * i + j] = len(vertices)
            vertices.append([x, y, top_circle_z])
            bottom_cap[n * i + j] = len(vertices)
            vertices.append([x, y, bottom_circle_z])

    elements: list[list[int]] = []
    for i in range(circles - 1):
        for j in range(n):
            j1 = (j + 1) % n
            elements.extend(
                _split_pyramid(
                    top_cap[(i + 1) * n + j],
                    top_cap[(i + 1) * n + j1],
                    top_cap[i * n + j1],
                    top_cap[i * n + j],
                    medial_top,
                )
            )
            elements.extend(
                _split_pyramid(
                    bottom_cap[i * n + j],
                    bottom_cap[i * n + j1],
                    bottom_cap[(i + 1) * n + j1],
                    bottom_cap[(i + 1) * n + j],
                    medial_bottom,
                )
            )
    last = (circles - 1) * n
    for j in range(n):
        j1 = (j + 1) % n
        elements.append(
            [top, top_cap[last + j1], top_cap[last + j], medial_top]
        )
        elements.append(
            [bottom, bottom_cap[last + j], bottom_cap[last + j1], medial_bottom]
        )
        elements.extend(
            _split_triangular_prism(
                medial_bottom,
                bottom_cap[j],
                bottom_cap[j1],
                medial_top,
                top_cap[j],
                top_cap[j1],
            )
        )
    return VolumeMesh(np.asarray(vertices), np.asarray(elements))


def make_capsule_pressure_field(
    radius: float,
    length: float,
    mesh: VolumeMesh,
    hydroelastic_modulus: float,
    margin: float,
) -> LinearField:
    """Drake's `MakeCapsulePressureField`: E on the medial axis (vertices 0
    and 1), −δ·E/(R − δ) on every surface vertex."""
    E = float(hydroelastic_modulus)
    if E <= 0.0:
        raise ValueError("hydroelastic_modulus must be positive.")
    if not radius > margin:
        raise ValueError("radius must exceed margin.")
    expected = np.array([[0.0, 0.0, length / 2.0], [0.0, 0.0, -length / 2.0]])
    if not np.array_equal(mesh.vertices[:2], expected):
        raise ValueError("The capsule mesh must start with its medial axis.")
    gradient = E / (radius - margin)
    values = np.full(mesh.num_vertices, -margin * gradient, dtype=np.float64)
    values[0] = values[1] = E
    return linear_field(mesh, values)


__all__ = [
    "TET_FACE_VERTICES",
    "LinearField",
    "TessellationStrategy",
    "VolumeMesh",
    "distance_to_point_relative_tolerance",
    "linear_field",
    "make_box_pressure_field",
    "make_box_volume_mesh",
    "make_capsule_pressure_field",
    "make_capsule_volume_mesh",
    "make_sphere_pressure_field",
    "make_sphere_volume_mesh",
    "make_unit_sphere_mesh",
    "sphere_refinement_level",
]

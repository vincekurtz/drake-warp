"""Device kernels that compute hydroelastic contact surfaces.

Transcribes Drake's compliant-compliant intersection
(`field_intersection.cc`: `CalcEquilibriumPlane`, `IntersectTetrahedra`,
`IsPlaneNormalAlongPressureGradient`), its tet slicing
(`mesh_plane_intersection.cc`: `SliceTetrahedronWithPlane`), its polygon
area, normal and centroid (`polygon_surface_mesh.cc`) and the face-to-contact
rule of `DiscreteUpdateManager::
AppendDiscreteContactPairsForHydroelasticContact` into Warp. Notation is
defined in `hydroelastic/__init__.py`.

Thread mapping
--------------
`hydroelastic_cull_pairs` runs one thread per candidate shape pair and
appends the pairs whose bounding spheres (or sphere and half-space) overlap
to the active list, with their poses X_WM and X_WN.

`hydroelastic_find_candidates` runs one thread per (active compliant pair,
tetrahedron of the larger mesh). It transforms its tetrahedron into the
other mesh's frame, walks that mesh's bounding-volume hierarchy, and appends
every overlapping tetrahedron pair to a candidate list.
`hydroelastic_half_space_contacts` runs one thread per (active half-space
pair, tetrahedron of M), slices the tetrahedron with the boundary plane and
emits the polygon directly.

`hydroelastic_candidate_polygons` runs one thread per candidate pair and
computes its contact polygon in frame M like Drake, so the polygon work is
spread evenly however the two meshes differ in size. Each emitted polygon
becomes one Newton contact (see `_emit_contact`); when the surface buffer is
enabled, the polygon's vertices and pressures are written for visualization.

Float32 adaptations of Drake's double-precision constants are confined to
`DUPLICATE_TOLERANCE_RELATIVE`; see its comment.
"""

import math

import warp as wp

wp.set_module_options({"enable_backward": False})

# A contact polygon has at most 8 vertices: the plane slices a tetrahedron
# into at most 4, and clipping by the other tetrahedron's four half-spaces
# adds at most one vertex each.
MAX_POLYGON_VERTICES = 8

P8 = wp.types.matrix(shape=(MAX_POLYGON_VERTICES, 3), dtype=wp.float32)
F8 = wp.types.vector(length=MAX_POLYGON_VERTICES, dtype=wp.float32)
# Drake's marching-tetrahedra tables (`mesh_plane_intersection.cc`), indexed
# by the 4-bit code whose bit i is set when vertex i lies above the plane.
# Row `code` of the edge table lists the cut edges, numbered as in
# `_tet_edge_vertices`, in an order whose right-handed normal points along
# the plane normal; the face table gives the tetrahedron face (indexed by
# its opposite vertex) carrying the polygon edge from cut edge i to i + 1.
# A -1 ends a row. Each row is packed into one int, 3 bits per entry. Edges are
# offset by one for the -1 terminator, faces are packed as in `Polygon`.
# A kernel selects it with an unrolled compare chain instead of
# indexing a constant table, which Warp would copy into local memory.
_MARCHING_TETS_EDGE_TABLE = (
    (-1, -1, -1, -1),  # 0000
    (0, 3, 2, -1),  # 0001
    (0, 1, 4, -1),  # 0010
    (4, 3, 2, 1),  # 0011
    (1, 2, 5, -1),  # 0100
    (0, 3, 5, 1),  # 0101
    (0, 2, 5, 4),  # 0110
    (3, 5, 4, -1),  # 0111
    (3, 4, 5, -1),  # 1000
    (4, 5, 2, 0),  # 1001
    (1, 5, 3, 0),  # 1010
    (1, 5, 2, -1),  # 1011
    (1, 2, 3, 4),  # 1100
    (0, 4, 1, -1),  # 1101
    (0, 2, 3, -1),  # 1110
    (-1, -1, -1, -1),  # 1111
)
_MARCHING_TETS_FACE_TABLE = (
    (-1, -1, -1, -1),  # 0000
    (2, 1, 3, -1),  # 0001
    (3, 0, 2, -1),  # 0010
    (2, 1, 3, 0),  # 0011
    (3, 1, 0, -1),  # 0100
    (2, 1, 0, 3),  # 0101
    (3, 1, 0, 2),  # 0110
    (1, 0, 2, -1),  # 0111
    (2, 0, 1, -1),  # 1000
    (0, 1, 3, 2),  # 1001
    (0, 1, 2, 3),  # 1010
    (0, 1, 3, -1),  # 1011
    (3, 1, 2, 0),  # 1100
    (2, 0, 3, -1),  # 1101
    (3, 1, 2, -1),  # 1110
    (-1, -1, -1, -1),  # 1111
)


def _pack_row(row, offset) -> int:
    return sum(
        (entry + offset) << (3 * i) for i, entry in enumerate(row) if entry >= 0
    )


_MARCHING_TETS_EDGE_ROWS = tuple(
    _pack_row(r, 1) for r in _MARCHING_TETS_EDGE_TABLE
)
_MARCHING_TETS_FACE_ROWS = tuple(
    _pack_row(r, 0) for r in _MARCHING_TETS_FACE_TABLE
)


@wp.func
def _marching_tets_edge_row(code: int) -> int:
    row = int(0)
    for c in range(16):
        if code == c:
            row = wp.static(_MARCHING_TETS_EDGE_ROWS[c])
    return row


@wp.func
def _marching_tets_face_row(code: int) -> int:
    row = int(0)
    for c in range(16):
        if code == c:
            row = wp.static(_MARCHING_TETS_FACE_ROWS[c])
    return row


@wp.func
def _table_entry(row: int, i: int) -> int:
    """Entry i of a packed table row."""
    return ((row >> (3 * i)) & 7) - 1


@wp.func
def _tet_edge_vertices(edge: int) -> wp.vec2i:
    """Drake's `kTetEdges`: edges 0-2 are (0,1), (1,2), (2,0) around the
    base and edges 3-5 are (0,3), (1,3), (2,3) to the apex."""
    if edge < 3:
        return wp.vec2i(edge, (edge + 1) % 3)
    return wp.vec2i(edge - 3, 3)


# Drake's `IsPlaneNormalAlongPressureGradient` accepts angles below 5π/8.
COS_ALPHA = wp.constant(wp.float32(math.cos(5.0 * math.pi / 8.0)))
# Drake ignores faces with area at or below 1e-14 m² and pressure gradients
# below 1e-14 Pa/m (`AppendDiscreteContactPairsForHydroelasticContact`).
MIN_FACE_AREA = wp.constant(wp.float32(1.0e-14))
MIN_GRADIENT = wp.constant(wp.float32(1.0e-14))
# Drake removes polygon vertices closer than 1e-14 m, which is below float32
# resolution at any geometry scale. Two computations of the same cut point
# through different edges differ by a few float32 ulps of the geometry's
# size, so the device uses 1e-5 of the bounding radius of M instead.
DUPLICATE_TOLERANCE_RELATIVE = wp.constant(wp.float32(1.0e-5))

PAIR_KIND_COMPLIANT = 0
PAIR_KIND_HALF_SPACE = 1

# A mesh with at most this many elements is culled through a cell grid
# instead of its BVH. The long medial-axis elements of boxes and capsules
# have bounds that cover most of the shape, so a hierarchy of boxes
# separates nothing; a `GRID_CELLS`³ grid with exact element-cell
# registration (`geometry.build_cell_grid`) does, and a query tests every
# element with one 64-bit mask AND.
GRID_TETS = 64
GRID_CELLS = 4


@wp.struct
class HydroelasticGeometryData:
    """Every compliant geometry of a model, packed into flat arrays.

    Geometry g owns vertices [geom_vert_start[g], + count) and tetrahedra
    [geom_tet_start[g], geom_tet_start[g] + geom_tet_count[g]); its
    bounding-volume hierarchy occupies [geom_bvh_start[g], + geom_bvh_count[g])
    in depth-first order. Positions and gradients are in the geometry frame
    M (Newton's shape frame).
    """

    # Compliant geometry index of each shape, or -1.
    shape_geometry: wp.array[int]
    geom_vert_start: wp.array[int]
    geom_tet_start: wp.array[int]
    geom_tet_count: wp.array[int]
    geom_bvh_start: wp.array[int]
    geom_bvh_count: wp.array[int]
    # Radius about Mo of the sphere enclosing the mesh [m].
    geom_radius: wp.array[wp.float32]
    # p_MV of each vertex [m] and the pressure p(V) [Pa].
    vert_p_M: wp.array[wp.vec3]
    vert_pressure: wp.array[wp.float32]
    # Global vertex indices of each tetrahedron, in Drake's orientation, and
    # the same vertices' positions p_MV at index 4 t + i, so a kernel loads a
    # tetrahedron without indirection.
    tet_vertices: wp.array[wp.vec4i]
    tet_p_M: wp.array[wp.vec3]
    # ∇p on each tetrahedron [Pa/m] and the linear function's value at Mo
    # [Pa], so p(x) = tet_grad_p_M·x + tet_p_Mo.
    tet_grad_p_M: wp.array[wp.vec3]
    tet_p_Mo: wp.array[wp.float32]
    # Unit inward normal of face f of tetrahedron t at index 4 t + f, and the
    # same face as the plane (n̂, d) with n̂·x = d on the face, so a point x
    # is inside the face's half-space when n̂·x − d ≥ 0.
    tet_inward_normal_M: wp.array[wp.vec3]
    tet_face_plane_M: wp.array[wp.vec4]
    # BVH nodes: bounds, the node to jump to when skipping the subtree, and
    # the global tetrahedron of a leaf (-1 for an interior node).
    bvh_lo: wp.array[wp.vec3]
    bvh_hi: wp.array[wp.vec3]
    bvh_skip: wp.array[int]
    bvh_tet: wp.array[int]
    # Cell grid of each small geometry over its bounds: the lower corner and
    # the cell size, and per tetrahedron the mask of cells it intersects
    # (bit GRID_CELLS² ix + GRID_CELLS iy + iz). Zero size marks no grid.
    geom_grid_lo: wp.array[wp.vec3]
    geom_grid_cell: wp.array[wp.vec3]
    tet_cell_mask: wp.array[wp.uint64]


@wp.struct
class HydroelasticPairData:
    """Candidate shape pairs and the step's active subset.

    Pair i is (pair_shape_M[i], pair_shape_N[i]) with kind
    `PAIR_KIND_COMPLIANT` (both compliant) or `PAIR_KIND_HALF_SPACE` (N is a
    plane). `active_pair[0:active_count[0]]` lists the pairs that passed the
    bounding test this step, with everything the narrow phase reads per
    slot: X_WM and X_MN, the shapes and bodies (shape_M, shape_N, body_M,
    body_N), the geometries (g_M, g_N) and (dissipation, squared duplicate
    tolerance).
    """

    num_pairs: int
    active_capacity: int
    pair_shape_M: wp.array[int]
    pair_shape_N: wp.array[int]
    pair_kind: wp.array[int]
    # Combined Hunt–Crossley dissipation d of the pair [s/m].
    pair_dissipation: wp.array[wp.float32]
    active_count: wp.array[int]
    active_pair: wp.array[int]
    active_X_WM: wp.array[wp.transform]
    active_X_MN: wp.array[wp.transform]
    active_shapes: wp.array[wp.vec4i]
    active_geoms: wp.array[wp.vec2i]
    active_scalars: wp.array[wp.vec2]


@wp.struct
class HydroelasticContactOutput:
    """The contact buffer written by the narrow phase.

    The `rigid_contact_*` arrays are those of a `newton.Contacts` (with
    `per_contact_shape_properties`) plus `rigid_contact_dissipation`. The
    `surface_*` arrays hold one polygon per contact for visualization and
    testing and may have zero length when `surface_enabled` is 0.
    """

    capacity: int
    rigid_contact_count: wp.array[int]
    rigid_contact_shape0: wp.array[int]
    rigid_contact_shape1: wp.array[int]
    rigid_contact_point0: wp.array[wp.vec3]
    rigid_contact_point1: wp.array[wp.vec3]
    rigid_contact_normal: wp.array[wp.vec3]
    rigid_contact_margin0: wp.array[wp.float32]
    rigid_contact_margin1: wp.array[wp.float32]
    rigid_contact_stiffness: wp.array[wp.float32]
    rigid_contact_dissipation: wp.array[wp.float32]
    # Emitted tet pairs retained by a tape (empty for forward-only use).
    gradient_tets: wp.array[wp.vec2i]
    surface_enabled: int
    # Vertex count of each polygon and its vertices p_WV and pressures, 8
    # per contact.
    surface_vertex_count: wp.array[int]
    surface_vertex_W: wp.array[wp.vec3]
    surface_vertex_pressure: wp.array[wp.float32]
    # (tetrahedron of M, tetrahedron of N or -1), area A_e [m²], centroid
    # pressure p₀ [Pa], and the face normal n̂_BA_W (out of N into M).
    surface_tets: wp.array[wp.vec2i]
    surface_area: wp.array[wp.float32]
    surface_pressure: wp.array[wp.float32]
    surface_nhat_BA_W: wp.array[wp.vec3]


@wp.struct
class Polygon:
    """A convex planar polygon in frame M: `n` vertices in `p`.

    As in Drake's traversal, each directed edge carries its supporting
    tetrahedron face. The analytic derivative uses these during replay.
    Bits [3i, 3i+3) of `faces` give the face of edge i → (i+1) mod n,
    numbered 0–3 for M, 4–7 for N.
    """

    n: int
    p: P8
    faces: int


@wp.struct
class PolygonSummary:
    """Area, unit normal, and centroid of a polygon."""

    area: wp.float32
    nhat: wp.vec3
    centroid: wp.vec3


@wp.func
def _aabb_overlap(
    lo_a: wp.vec3, hi_a: wp.vec3, lo_b: wp.vec3, hi_b: wp.vec3
) -> bool:
    return (
        lo_a[0] <= hi_b[0]
        and lo_b[0] <= hi_a[0]
        and lo_a[1] <= hi_b[1]
        and lo_b[1] <= hi_a[1]
        and lo_a[2] <= hi_b[2]
        and lo_b[2] <= hi_a[2]
    )


@wp.func
def _slice_tet_with_plane(
    p0: wp.vec3,
    p1: wp.vec3,
    p2: wp.vec3,
    p3: wp.vec3,
    nhat: wp.vec3,
    displacement: wp.float32,
) -> Polygon:
    """Drake's `SliceTetrahedronWithPlane`.

    The plane is n̂·x − displacement = 0. Returns the cut polygon (0, 3, or 4
    vertices) wound so that its right-handed normal is along n̂. A table row
    lists its cut edges first, so entry i is written to vertex i.
    """
    poly = Polygon()
    pts = P8()
    d0 = wp.dot(nhat, p0) - displacement
    d1 = wp.dot(nhat, p1) - displacement
    d2 = wp.dot(nhat, p2) - displacement
    d3 = wp.dot(nhat, p3) - displacement
    code = int(0)
    if d0 > wp.float32(0.0):
        code |= 1
    if d1 > wp.float32(0.0):
        code |= 2
    if d2 > wp.float32(0.0):
        code |= 4
    if d3 > wp.float32(0.0):
        code |= 8
    edge_row = _marching_tets_edge_row(code)
    count = int(0)
    for i in range(4):
        edge = _table_entry(edge_row, i)
        if edge >= 0:
            ab = _tet_edge_vertices(edge)
            a = ab[0]
            b = ab[1]
            pa = p0
            pb = p0
            da = d0
            db = d0
            if a == 1:
                pa = p1
                da = d1
            elif a == 2:
                pa = p2
                da = d2
            if b == 1:
                pb = p1
                db = d1
            elif b == 2:
                pb = p2
                db = d2
            elif b == 3:
                pb = p3
                db = d3
            # One vertex is strictly above the plane and the other is not, so
            # the denominator cannot vanish.
            t = da / (da - db)
            pts[i] = pa + t * (pb - pa)
            count += 1
    poly.faces = _marching_tets_face_row(code)
    poly.n = count
    poly.p = pts
    return poly


@wp.func
def _remove_nearly_duplicate_vertices(
    poly: Polygon, tolerance_squared: wp.float32
) -> Polygon:
    """Drake's `RemoveNearlyDuplicateVertices`: drop consecutive vertices
    closer than the tolerance, then a last vertex that repeats the first."""
    n = poly.n
    if n <= 1:
        return poly
    pts = poly.p
    out = Polygon()
    out_pts = P8()
    count = int(0)
    faces = int(0)
    for i in range(n):
        keep = bool(True)
        if count > 0:
            diff = pts[i] - out_pts[count - 1]
            if wp.dot(diff, diff) < tolerance_squared:
                keep = False
        if keep:
            out_pts[count] = pts[i]
            count += 1
        # A collapsed edge takes the next vertex's outgoing face.
        shift = 3 * (count - 1)
        face = (poly.faces >> (3 * i)) & 7
        faces = (faces & ~(7 << shift)) | (face << shift)
    out.faces = faces
    if count >= 3:
        diff = out_pts[0] - out_pts[count - 1]
        if wp.dot(diff, diff) < tolerance_squared:
            count -= 1
    out.n = count
    out.p = out_pts
    return out


@wp.func
def _clip_polygon_by_half_space(
    poly: Polygon, outward_M: wp.vec3, p_MA: wp.vec3, face_N: int
) -> Polygon:
    """One pass of Drake's `IntersectTetrahedra` clipping loop.

    Keeps the part of `poly` with signed distance outward_M·(x − p_MA) ≤ 0,
    inserting the crossing point of each edge that leaves or enters.
    """
    n = poly.n
    pts = poly.p
    distances = F8()
    for i in range(n):
        distances[i] = wp.dot(outward_M, pts[i] - p_MA)
    out = Polygon()
    out_pts = P8()
    count = int(0)
    faces = int(0)
    for i in range(n):
        face = (poly.faces >> (3 * i)) & 7
        j = i + 1
        if j == n:
            j = 0
        di = distances[i]
        dj = distances[j]
        if di <= wp.float32(0.0):
            out_pts[count] = pts[i]
            faces |= face << (3 * count)
            count += 1
            # Leaving the retained region starts an edge on N.
            face = 4 + face_N
        if (di <= wp.float32(0.0)) != (dj <= wp.float32(0.0)):
            wa = dj / (dj - di)
            wb = wp.float32(1.0) - wa
            out_pts[count] = wa * pts[i] + wb * pts[j]
            faces |= face << (3 * count)
            count += 1
    out.faces = faces
    out.n = count
    out.p = out_pts
    return out


@wp.func
def _polygon_bounds_overlap(
    a: Polygon, b: Polygon, tolerance: wp.float32
) -> bool:
    """Whether the axis-aligned bounds of two polygons, each grown by
    `tolerance`, overlap."""
    pa = a.p
    lo_a = pa[0]
    hi_a = pa[0]
    for i in range(1, a.n):
        lo_a = wp.min(lo_a, pa[i])
        hi_a = wp.max(hi_a, pa[i])
    pb = b.p
    lo_b = pb[0]
    hi_b = pb[0]
    for i in range(1, b.n):
        lo_b = wp.min(lo_b, pb[i])
        hi_b = wp.max(hi_b, pb[i])
    pad = wp.vec3(tolerance, tolerance, tolerance)
    return _aabb_overlap(lo_a - pad, hi_a + pad, lo_b, hi_b)


@wp.func
def _summarize_polygon(poly: Polygon) -> PolygonSummary:
    """Drake's `PolygonSurfaceMesh::CalcAreaNormalAndCentroid`.

    Fans the polygon about vertex 0. The normal is the normalized sum of the
    triangle cross products, the area the sum of their magnitudes over two,
    and the centroid the area-weighted mean of the triangle centroids (the
    mean vertex for a zero-area polygon).
    """
    pts = poly.p
    n = poly.n
    r_MA = pts[0]
    normal = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    scaled_centroid = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
    double_area = wp.float32(0.0)
    for v in range(1, n - 1):
        r_MB = pts[v]
        r_MC = pts[v + 1]
        cross = wp.cross(r_MB - r_MA, r_MC - r_MA)
        normal += cross
        magnitude = wp.length(cross)
        double_area += magnitude
        scaled_centroid += magnitude * (r_MA + r_MB + r_MC)
    summary = PolygonSummary()
    summary.area = wp.float32(0.5) * double_area
    summary.nhat = wp.normalize(normal)
    if summary.area > wp.float32(0.0):
        summary.centroid = scaled_centroid / (wp.float32(6.0) * summary.area)
    else:
        mean = wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(0.0))
        for v in range(n):
            mean += pts[v]
        summary.centroid = mean / wp.float32(n)
    return summary


@wp.func
def _emit_contact(
    out: HydroelasticContactOutput,
    shape_M: int,
    shape_N: int,
    body_M: int,
    body_N: int,
    body_q: wp.array[wp.transform],
    X_WM: wp.transform,
    poly: Polygon,
    summary: PolygonSummary,
    grad_p_M: wp.vec3,
    p_Mo: wp.float32,
    p0: wp.float32,
    g: wp.float32,
    dissipation: wp.float32,
    tet_M: int,
    tet_N: int,
):
    """Append one face as a Newton contact (Drake's discrete contact pair).

    With the face area A_e, centroid pressure p₀ and effective gradient g:
    f_n0 = A_e p₀, k = A_e g and φ₀ = -p₀/g. Shape 0 is M (body A), shape 1
    is N (body B), and the contact normal n̂_AB_W = -n̂_BA_W points from
    shape 0 into shape 1. The witness points straddle the centroid C along
    the normal so that (x₁ − x₀)·n̂ = φ₀ and ½(x₀ + x₁) = C, and are stored
    in their bodies' frames as `newton.Contacts` requires. The surface
    buffer's vertex pressures are p_M at the vertices, ∇p_M·x + p_M(Mo).
    """
    index = wp.atomic_add(out.rigid_contact_count, 0, 1)
    if index >= out.capacity:
        return  # Newton keeps counting past capacity to make overflow visible.
    p_WC = wp.transform_point(X_WM, summary.centroid)
    nhat_BA_W = wp.transform_vector(X_WM, summary.nhat)
    nhat_AB_W = -nhat_BA_W
    phi0 = -p0 / g
    x0 = p_WC - wp.float32(0.5) * phi0 * nhat_AB_W
    x1 = p_WC + wp.float32(0.5) * phi0 * nhat_AB_W
    if body_M >= 0:
        x0 = wp.transform_point(wp.transform_inverse(body_q[body_M]), x0)
    if body_N >= 0:
        x1 = wp.transform_point(wp.transform_inverse(body_q[body_N]), x1)
    out.rigid_contact_shape0[index] = shape_M
    out.rigid_contact_shape1[index] = shape_N
    out.rigid_contact_point0[index] = x0
    out.rigid_contact_point1[index] = x1
    out.rigid_contact_normal[index] = nhat_AB_W
    out.rigid_contact_margin0[index] = wp.float32(0.0)
    out.rigid_contact_margin1[index] = wp.float32(0.0)
    out.rigid_contact_stiffness[index] = summary.area * g
    out.rigid_contact_dissipation[index] = dissipation
    if out.gradient_tets.shape[0] != 0:
        out.gradient_tets[index] = wp.vec2i(tet_M, tet_N)
    if out.surface_enabled != 0:
        out.surface_vertex_count[index] = poly.n
        pts = poly.p
        for v in range(MAX_POLYGON_VERTICES):
            slot = MAX_POLYGON_VERTICES * index + v
            if v < poly.n:
                out.surface_vertex_W[slot] = wp.transform_point(X_WM, pts[v])
                out.surface_vertex_pressure[slot] = (
                    wp.dot(grad_p_M, pts[v]) + p_Mo
                )
            else:
                out.surface_vertex_W[slot] = p_WC
                out.surface_vertex_pressure[slot] = p0
        out.surface_tets[index] = wp.vec2i(tet_M, tet_N)
        out.surface_area[index] = summary.area
        out.surface_pressure[index] = p0
        out.surface_nhat_BA_W[index] = nhat_BA_W


@wp.func
def _shape_pose(
    shape: int,
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
) -> wp.transform:
    """X_WG of shape G: the body pose composed with Newton's shape pose."""
    X_BG = shape_transform[shape]
    body = shape_body[shape]
    if body < 0:
        return X_BG
    return wp.transform_multiply(body_q[body], X_BG)


@wp.kernel
def hydroelastic_cull_pairs(
    geom: HydroelasticGeometryData,
    pairs: HydroelasticPairData,
    shape_body: wp.array[int],
    shape_transform: wp.array[wp.transform],
    body_q: wp.array[wp.transform],
):
    """Append the candidate pairs whose bounds overlap to the active list.

    One thread per candidate pair. Compliant pairs pass when their bounding
    spheres about Mo and No overlap; a compliant shape and a half-space pass
    when Mo lies within the bounding radius of the boundary plane. Writes
    the slot's pair index, poses, shapes, bodies, geometries, and scalars;
    `active_count` may exceed `active_capacity`, which the host reports as
    an overflow.
    """
    pair = wp.tid()
    shape_M = pairs.pair_shape_M[pair]
    shape_N = pairs.pair_shape_N[pair]
    X_WM = _shape_pose(shape_M, shape_body, shape_transform, body_q)
    X_WN = _shape_pose(shape_N, shape_body, shape_transform, body_q)
    radius_M = geom.geom_radius[geom.shape_geometry[shape_M]]
    p_MoNo_W = wp.transform_get_translation(
        X_WN
    ) - wp.transform_get_translation(X_WM)
    overlap = bool(False)
    if pairs.pair_kind[pair] == PAIR_KIND_HALF_SPACE:
        # The plane's outward normal is its frame's z axis; Mo is within
        # reach when its height above the plane is below the radius.
        Rz_W = wp.transform_vector(
            X_WN, wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(1.0))
        )
        overlap = -wp.dot(Rz_W, p_MoNo_W) <= radius_M
    else:
        radius_N = geom.geom_radius[geom.shape_geometry[shape_N]]
        reach = radius_M + radius_N
        overlap = wp.dot(p_MoNo_W, p_MoNo_W) <= reach * reach
    if not overlap:
        return
    slot = wp.atomic_add(pairs.active_count, 0, 1)
    if slot >= pairs.active_capacity:
        return
    g_M = geom.shape_geometry[shape_M]
    tolerance = DUPLICATE_TOLERANCE_RELATIVE * radius_M
    pairs.active_pair[slot] = pair
    pairs.active_X_WM[slot] = X_WM
    pairs.active_X_MN[slot] = wp.transform_multiply(
        wp.transform_inverse(X_WM), X_WN
    )
    pairs.active_shapes[slot] = wp.vec4i(
        shape_M, shape_N, shape_body[shape_M], shape_body[shape_N]
    )
    pairs.active_geoms[slot] = wp.vec2i(g_M, geom.shape_geometry[shape_N])
    pairs.active_scalars[slot] = wp.vec2(
        pairs.pair_dissipation[pair], tolerance * tolerance
    )


@wp.func
def _tet_vertex(geom: HydroelasticGeometryData, tet: int, i: int) -> wp.vec3:
    return geom.tet_p_M[4 * tet + i]


@wp.func
def _is_normal_along_gradient(nhat: wp.vec3, grad_p: wp.vec3) -> bool:
    """Drake's `IsPlaneNormalAlongPressureGradient`: the angle between the
    unit normal and ∇p is below 5π/8."""
    return wp.dot(nhat, wp.normalize(grad_p)) > COS_ALPHA


@wp.func
def _intersect_tets(
    geom: HydroelasticGeometryData,
    X_MN: wp.transform,
    tet_M: int,
    tet_N: int,
    duplicate_tolerance_squared: wp.float32,
    check_bounds: bool,
) -> Polygon:
    """Slice M by the equilibrium plane and clip the polygon to N."""
    grad_f0_M = geom.tet_grad_p_M[tet_M]
    f0_Mo = geom.tet_p_Mo[tet_M]
    grad_f1_N = geom.tet_grad_p_M[tet_N]
    grad_f1_M = wp.transform_vector(X_MN, grad_f1_N)
    # The value of f₁ at Mo: evaluate N's linear function at p_NMo.
    X_NM = wp.transform_inverse(X_MN)
    p_NMo = wp.transform_get_translation(X_NM)
    f1_Mo = wp.dot(grad_f1_N, p_NMo) + geom.tet_p_Mo[tet_N]

    # Equilibrium plane (∇f₀ − ∇f₁)·x + (f₀(Mo) − f₁(Mo)) = 0, with unit
    # normal along increasing f₀ and decreasing f₁.
    n_M = grad_f0_M - grad_f1_M
    magnitude = wp.length(n_M)
    if magnitude <= wp.float32(0.0):
        return Polygon()
    nhat_M = n_M / magnitude
    p_MQ = ((f1_Mo - f0_Mo) / magnitude) * nhat_M
    displacement = wp.dot(nhat_M, p_MQ)

    if not _is_normal_along_gradient(nhat_M, grad_f0_M):
        return Polygon()
    if not _is_normal_along_gradient(
        wp.transform_vector(X_NM, -nhat_M), grad_f1_N
    ):
        return Polygon()

    poly = _slice_tet_with_plane(
        _tet_vertex(geom, tet_M, 0),
        _tet_vertex(geom, tet_M, 1),
        _tet_vertex(geom, tet_M, 2),
        _tet_vertex(geom, tet_M, 3),
        nhat_M,
        displacement,
    )
    poly = _remove_nearly_duplicate_vertices(poly, duplicate_tolerance_squared)
    if poly.n < 3:
        return Polygon()

    # Bounds pre-rejection, exact up to the duplicate tolerance: the clipped
    # polygon is the intersection of the plane's cuts through tet_M and
    # tet_N, two convex coplanar polygons. If the plane misses tet_N, or the
    # cuts' bounds are farther apart than the tolerance, clipping could leave
    # at most a sliver that duplicate removal discards. Most bounds-overlap
    # candidates end here, before the four clipping passes.
    q0 = wp.transform_point(X_MN, _tet_vertex(geom, tet_N, 0))
    q1 = wp.transform_point(X_MN, _tet_vertex(geom, tet_N, 1))
    q2 = wp.transform_point(X_MN, _tet_vertex(geom, tet_N, 2))
    q3 = wp.transform_point(X_MN, _tet_vertex(geom, tet_N, 3))
    if check_bounds:
        cut_N = _slice_tet_with_plane(q0, q1, q2, q3, nhat_M, displacement)
        if cut_N.n < 3:
            return Polygon()
        if not _polygon_bounds_overlap(
            poly, cut_N, wp.sqrt(duplicate_tolerance_squared)
        ):
            return Polygon()

    # Clip by the four faces of tet_N. Face f lies opposite vertex f, so any
    # other vertex, here (f + 1) % 4, is a point on its plane.
    for face in range(4):
        p_MA = q1
        if face == 1:
            p_MA = q2
        elif face == 2:
            p_MA = q3
        elif face == 3:
            p_MA = q0
        outward_M = wp.transform_vector(
            X_MN, -geom.tet_inward_normal_M[4 * tet_N + face]
        )
        poly = _clip_polygon_by_half_space(poly, outward_M, p_MA, face)
        if poly.n == 0:
            return Polygon()
    return _remove_nearly_duplicate_vertices(poly, duplicate_tolerance_squared)


@wp.func
def _calc_contact_polygon(
    geom: HydroelasticGeometryData,
    out: HydroelasticContactOutput,
    shape_M: int,
    shape_N: int,
    body_M: int,
    body_N: int,
    body_q: wp.array[wp.transform],
    X_WM: wp.transform,
    X_MN: wp.transform,
    tet_M: int,
    tet_N: int,
    duplicate_tolerance_squared: wp.float32,
    dissipation: wp.float32,
):
    """Drake's `VolumeIntersector::CalcContactPolygon` for one tet pair.

    Finds the equilibrium plane of the two linear pressure functions in
    frame M, rejects it unless its normal is along ∇p_M and against ∇p_N,
    slices tet_M with it, clips the slice by tet_N's four faces, and emits
    the surviving polygon as a contact.
    """
    poly = _intersect_tets(
        geom, X_MN, tet_M, tet_N, duplicate_tolerance_squared, True
    )
    if poly.n < 3:
        return

    summary = _summarize_polygon(poly)
    if not summary.area > MIN_FACE_AREA:
        return
    grad_f0_M = geom.tet_grad_p_M[tet_M]
    f0_Mo = geom.tet_p_Mo[tet_M]
    grad_f1_M = wp.transform_vector(X_MN, geom.tet_grad_p_M[tet_N])
    p0 = wp.dot(grad_f0_M, summary.centroid) + f0_Mo
    # Both gradients taken positive into their bodies along the face normal
    # (out of N, into M).
    gM = wp.dot(grad_f0_M, summary.nhat)
    gN = -wp.dot(grad_f1_M, summary.nhat)
    if gM < MIN_GRADIENT or gN < MIN_GRADIENT:
        return
    g = wp.float32(1.0) / (wp.float32(1.0) / gM + wp.float32(1.0) / gN)
    _emit_contact(
        out,
        shape_M,
        shape_N,
        body_M,
        body_N,
        body_q,
        X_WM,
        poly,
        summary,
        grad_f0_M,
        f0_Mo,
        p0,
        g,
        dissipation,
        tet_M,
        tet_N,
    )


@wp.struct
class HydroelasticCandidates:
    """Tetrahedron pairs whose bounds overlap, found by
    `hydroelastic_find_candidates` and resolved by
    `hydroelastic_candidate_polygons`.

    Candidate c is `record[c]` = (active pair slot, tetrahedron of M,
    tetrahedron of N) in Drake's M/N order. `count` may exceed `capacity`;
    the excess is dropped.
    """

    capacity: int
    count: wp.array[int]
    record: wp.array[wp.vec3i]


@wp.func
def _cell_range_mask(
    lo: wp.vec3, hi: wp.vec3, grid_lo: wp.vec3, cell: wp.vec3
) -> wp.uint64:
    """Mask of the grid cells the box [lo, hi] overlaps."""
    last = GRID_CELLS - 1
    i0 = wp.clamp(int(wp.floor((lo[0] - grid_lo[0]) / cell[0])), 0, last)
    j0 = wp.clamp(int(wp.floor((lo[1] - grid_lo[1]) / cell[1])), 0, last)
    k0 = wp.clamp(int(wp.floor((lo[2] - grid_lo[2]) / cell[2])), 0, last)
    i1 = wp.clamp(int(wp.floor((hi[0] - grid_lo[0]) / cell[0])), 0, last)
    j1 = wp.clamp(int(wp.floor((hi[1] - grid_lo[1]) / cell[1])), 0, last)
    k1 = wp.clamp(int(wp.floor((hi[2] - grid_lo[2]) / cell[2])), 0, last)
    mask = wp.uint64(0)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            for k in range(k0, k1 + 1):
                bit = GRID_CELLS * GRID_CELLS * i + GRID_CELLS * j + k
                mask = mask | (wp.uint64(1) << wp.uint64(bit))
    return mask


@wp.func
def _append_candidate(
    candidates: HydroelasticCandidates,
    slot: int,
    tet_T: int,
    tet_O: int,
    m_is_larger: bool,
):
    """Append (slot, tet_M, tet_N) with one atomic."""
    index = wp.atomic_add(candidates.count, 0, 1)
    if index >= candidates.capacity:
        return
    if m_is_larger:
        candidates.record[index] = wp.vec3i(slot, tet_T, tet_O)
    else:
        candidates.record[index] = wp.vec3i(slot, tet_O, tet_T)


@wp.func
def _tet_bounds_overlap(
    geom: HydroelasticGeometryData, tet: int, lo: wp.vec3, hi: wp.vec3
) -> bool:
    """Whether [lo, hi] overlaps the bounds of `tet`'s four vertices."""
    p0 = _tet_vertex(geom, tet, 0)
    p1 = _tet_vertex(geom, tet, 1)
    p2 = _tet_vertex(geom, tet, 2)
    p3 = _tet_vertex(geom, tet, 3)
    return _aabb_overlap(
        lo,
        hi,
        wp.min(wp.min(p0, p1), wp.min(p2, p3)),
        wp.max(wp.max(p0, p1), wp.max(p2, p3)),
    )


@wp.func
def _plane_separates(
    plane: wp.vec4, q0: wp.vec3, q1: wp.vec3, q2: wp.vec3, q3: wp.vec3
) -> bool:
    """Whether the four points lie strictly on the negative side of the
    face plane (n̂, d), outside the tetrahedron that owns the face."""
    n = wp.vec3(plane[0], plane[1], plane[2])
    d = plane[3]
    return (
        wp.dot(n, q0) < d
        and wp.dot(n, q1) < d
        and wp.dot(n, q2) < d
        and wp.dot(n, q3) < d
    )


@wp.func
def _transform_plane(X_AB: wp.transform, plane_B: wp.vec4) -> wp.vec4:
    """Express the plane (n̂, d) of frame B in frame A."""
    n_B = wp.vec3(plane_B[0], plane_B[1], plane_B[2])
    n_A = wp.transform_vector(X_AB, n_B)
    # A point on the plane, d n̂, moves to X_AB (d n̂); the offset follows.
    d_A = wp.dot(n_A, wp.transform_point(X_AB, plane_B[3] * n_B))
    return wp.vec4(n_A[0], n_A[1], n_A[2], d_A)


@wp.func
def _tets_separated_by_faces(
    geom: HydroelasticGeometryData,
    tet_O: int,
    q0: wp.vec3,
    q1: wp.vec3,
    q2: wp.vec3,
    q3: wp.vec3,
    planes_T_O: wp.mat44,
) -> bool:
    """Whether a face plane of either tetrahedron separates the two.

    `q0..q3` are tet_T's vertices in O's frame and the rows of `planes_T_O`
    its four face planes in O's frame. A separating face plane is an exact
    certificate that the tetrahedra are disjoint; the bounds test alone
    passes most pairs of the long, thin medial-axis elements.
    """
    for face in range(4):
        if _plane_separates(
            geom.tet_face_plane_M[4 * tet_O + face], q0, q1, q2, q3
        ):
            return True
    r0 = _tet_vertex(geom, tet_O, 0)
    r1 = _tet_vertex(geom, tet_O, 1)
    r2 = _tet_vertex(geom, tet_O, 2)
    r3 = _tet_vertex(geom, tet_O, 3)
    for face in range(4):
        if _plane_separates(planes_T_O[face], r0, r1, r2, r3):
            return True
    return False


@wp.func
def _slice_half_space(
    geom: HydroelasticGeometryData,
    X_MN: wp.transform,
    tet_M: int,
) -> Polygon:
    nhat_M = wp.transform_vector(
        X_MN, wp.vec3(wp.float32(0.0), wp.float32(0.0), wp.float32(1.0))
    )
    displacement = wp.dot(nhat_M, wp.transform_get_translation(X_MN))
    return _slice_tet_with_plane(
        _tet_vertex(geom, tet_M, 0),
        _tet_vertex(geom, tet_M, 1),
        _tet_vertex(geom, tet_M, 2),
        _tet_vertex(geom, tet_M, 3),
        nhat_M,
        displacement,
    )


@wp.func
def _half_space_contact(
    geom: HydroelasticGeometryData,
    out: HydroelasticContactOutput,
    shape_M: int,
    shape_N: int,
    body_M: int,
    body_N: int,
    body_q: wp.array[wp.transform],
    X_WM: wp.transform,
    X_MN: wp.transform,
    tet_M: int,
    dissipation: wp.float32,
):
    """Drake's `SliceTetWithPlane` for a compliant tetrahedron against the
    rigid half-space N, whose boundary is the plane z = 0 of frame N with
    outward normal Nz. The face normal is the plane normal, gN = ∞ and
    g = gM."""
    poly = _slice_half_space(geom, X_MN, tet_M)
    if poly.n < 3:
        return
    summary = _summarize_polygon(poly)
    if not summary.area > MIN_FACE_AREA:
        return
    grad_M = geom.tet_grad_p_M[tet_M]
    p_Mo = geom.tet_p_Mo[tet_M]
    p0 = wp.dot(grad_M, summary.centroid) + p_Mo
    gM = wp.dot(grad_M, summary.nhat)
    if gM < MIN_GRADIENT:
        return
    _emit_contact(
        out,
        shape_M,
        shape_N,
        body_M,
        body_N,
        body_q,
        X_WM,
        poly,
        summary,
        grad_M,
        p_Mo,
        p0,
        gM,
        dissipation,
        tet_M,
        -1,
    )


@wp.kernel
def hydroelastic_find_candidates(
    geom: HydroelasticGeometryData,
    pairs: HydroelasticPairData,
    max_tets: int,
    candidates: HydroelasticCandidates,
):
    """Find the overlapping tetrahedron pairs of the compliant pairs.

    One thread per (active pair slot, tetrahedron index), launched over
    (`active_capacity`, `max_tets`). The thread owns one tetrahedron of the
    mesh with more elements, expresses its bounds in the other mesh's frame,
    and appends every pair whose boxes overlap and that no face plane
    separates to `candidates` in Drake's M/N order. A mesh of more than
    `GRID_TETS` elements is searched through its BVH without a stack; a
    smaller one through its cell grid, one mask test per element. The
    polygon work is then spread over `hydroelastic_candidate_polygons`. The
    kernel holds no polygon code, so it runs at high occupancy.
    """
    slot, i = wp.tid()
    active = wp.min(pairs.active_count[0], pairs.active_capacity)
    if slot >= active:
        return
    pair = pairs.active_pair[slot]
    if pairs.pair_kind[pair] == PAIR_KIND_HALF_SPACE:
        return  # `hydroelastic_half_space_contacts` handles these.
    geoms = pairs.active_geoms[slot]
    gM = geoms[0]
    X_MN = pairs.active_X_MN[slot]

    # The thread's tetrahedron T comes from the larger mesh; O is the other.
    gN = geoms[1]
    m_is_larger = geom.geom_tet_count[gM] >= geom.geom_tet_count[gN]
    gT = gM
    gO = gN
    X_OT = wp.transform_inverse(X_MN)  # X_NM
    if not m_is_larger:
        gT = gN
        gO = gM
        X_OT = X_MN
    if i >= geom.geom_tet_count[gT]:
        return
    tet_T = geom.geom_tet_start[gT] + i
    q0 = wp.transform_point(X_OT, _tet_vertex(geom, tet_T, 0))
    q1 = wp.transform_point(X_OT, _tet_vertex(geom, tet_T, 1))
    q2 = wp.transform_point(X_OT, _tet_vertex(geom, tet_T, 2))
    q3 = wp.transform_point(X_OT, _tet_vertex(geom, tet_T, 3))
    lo = wp.min(wp.min(q0, q1), wp.min(q2, q3))
    hi = wp.max(wp.max(q0, q1), wp.max(q2, q3))
    # tet_T's face planes in O's frame, once per thread.
    planes_T_O = wp.mat44()
    for face in range(4):
        planes_T_O[face] = _transform_plane(
            X_OT, geom.tet_face_plane_M[4 * tet_T + face]
        )
    count_O = geom.geom_tet_count[gO]
    if count_O <= GRID_TETS:
        # Small mesh: one mask test per element, then the exact face test.
        qmask = _cell_range_mask(
            lo, hi, geom.geom_grid_lo[gO], geom.geom_grid_cell[gO]
        )
        start_O = geom.geom_tet_start[gO]
        for j in range(count_O):
            tet_O = start_O + j
            if (geom.tet_cell_mask[tet_O] & qmask) == wp.uint64(0):
                continue
            if not _tet_bounds_overlap(geom, tet_O, lo, hi):
                continue
            if _tets_separated_by_faces(
                geom, tet_O, q0, q1, q2, q3, planes_T_O
            ):
                continue
            _append_candidate(candidates, slot, tet_T, tet_O, m_is_larger)
        return
    node = geom.geom_bvh_start[gO]
    end = node + geom.geom_bvh_count[gO]
    # One atomic per candidate: the counter is not contended enough to
    # matter, and a second walk to batch the appends costs more.
    while node < end:
        if _aabb_overlap(lo, hi, geom.bvh_lo[node], geom.bvh_hi[node]):
            tet_O = geom.bvh_tet[node]
            if tet_O >= 0 and not _tets_separated_by_faces(
                geom, tet_O, q0, q1, q2, q3, planes_T_O
            ):
                _append_candidate(candidates, slot, tet_T, tet_O, m_is_larger)
            node += 1
        else:
            node = geom.bvh_skip[node]


@wp.kernel
def hydroelastic_half_space_contacts(
    geom: HydroelasticGeometryData,
    pairs: HydroelasticPairData,
    max_tets: int,
    body_q: wp.array[wp.transform],
    out: HydroelasticContactOutput,
):
    """Emit the contacts of every compliant/half-space pair.

    One thread per (active pair slot, tetrahedron of M), launched over
    (`active_capacity`, `max_tets`); threads of compliant pairs exit. Each
    thread slices its tetrahedron with the boundary plane
    (`_half_space_contact`), one polygon at most.
    """
    slot, i = wp.tid()
    active = wp.min(pairs.active_count[0], pairs.active_capacity)
    if slot >= active:
        return
    pair = pairs.active_pair[slot]
    if pairs.pair_kind[pair] != PAIR_KIND_HALF_SPACE:
        return
    gM = pairs.active_geoms[slot][0]
    if i >= geom.geom_tet_count[gM]:
        return
    shapes = pairs.active_shapes[slot]
    _half_space_contact(
        geom,
        out,
        shapes[0],
        shapes[1],
        shapes[2],
        shapes[3],
        body_q,
        pairs.active_X_WM[slot],
        pairs.active_X_MN[slot],
        geom.geom_tet_start[gM] + i,
        pairs.active_scalars[slot][0],
    )


@wp.kernel
def hydroelastic_candidate_polygons(
    geom: HydroelasticGeometryData,
    pairs: HydroelasticPairData,
    body_q: wp.array[wp.transform],
    candidates: HydroelasticCandidates,
    out: HydroelasticContactOutput,
    num_threads: int,
):
    """Compute and emit the contact polygon of every candidate pair.

    The `num_threads` threads stride over the live candidates, so the launch
    is a fixed size and no thread idles on an empty slot; the work per
    candidate is one `_calc_contact_polygon` in frame M.
    """
    tid = wp.tid()
    live = wp.min(candidates.count[0], candidates.capacity)
    for c in range(tid, live, num_threads):
        record = candidates.record[c]
        slot = record[0]
        tet_M = record[1]
        tet_N = record[2]
        shapes = pairs.active_shapes[slot]
        scalars = pairs.active_scalars[slot]
        _calc_contact_polygon(
            geom,
            out,
            shapes[0],
            shapes[1],
            shapes[2],
            shapes[3],
            body_q,
            pairs.active_X_WM[slot],
            pairs.active_X_MN[slot],
            tet_M,
            tet_N,
            scalars[1],
            scalars[0],
        )


@wp.kernel
def hydroelastic_surface_mesh(
    contact_count: wp.array[int],
    capacity: int,
    surface_vertex_count: wp.array[int],
    surface_vertex_W: wp.array[wp.vec3],
    points: wp.array[wp.vec3],
    indices: wp.array[int],
):
    """Triangulate the contact polygons for display.

    One thread per contact slot. Polygon c owns points [8c, 8c + 8) and the
    6 triangles [6c, 6c + 6) as a fan about its first vertex; unused
    triangles and slots past the live count collapse to a point.
    """
    c = wp.tid()
    live = wp.min(contact_count[0], capacity)
    base = MAX_POLYGON_VERTICES * c
    n = int(0)
    if c < live:
        n = surface_vertex_count[c]
    for v in range(MAX_POLYGON_VERTICES):
        if v < n:
            points[base + v] = surface_vertex_W[base + v]
        elif n > 0:
            points[base + v] = surface_vertex_W[base]
        else:
            points[base + v] = wp.vec3(
                wp.float32(0.0), wp.float32(0.0), wp.float32(0.0)
            )
    for t in range(MAX_POLYGON_VERTICES - 2):
        slot = 3 * ((MAX_POLYGON_VERTICES - 2) * c + t)
        if t + 2 < n:
            indices[slot] = base
            indices[slot + 1] = base + t + 1
            indices[slot + 2] = base + t + 2
        else:
            indices[slot] = base
            indices[slot + 1] = base
            indices[slot + 2] = base


__all__ = [
    "GRID_CELLS",
    "GRID_TETS",
    "MAX_POLYGON_VERTICES",
    "PAIR_KIND_COMPLIANT",
    "PAIR_KIND_HALF_SPACE",
    "HydroelasticCandidates",
    "HydroelasticContactOutput",
    "HydroelasticGeometryData",
    "HydroelasticPairData",
    "hydroelastic_candidate_polygons",
    "hydroelastic_cull_pairs",
    "hydroelastic_find_candidates",
    "hydroelastic_half_space_contacts",
    "hydroelastic_surface_mesh",
]

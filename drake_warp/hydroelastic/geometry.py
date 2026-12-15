"""Compliant geometries of a Newton model and their device packing.

`CompliantGeometry` is Drake's `CompliantMesh` for one shape: the inflated
primitive's tetrahedral mesh, its linear pressure field, and a bounding
volume hierarchy over the tetrahedra. `build_compliant_geometries` reads a
model's shapes and their `drake:hydroelastic_*` attributes and
`pack_geometries` lays every geometry out in the flat arrays of
`kernels.HydroelasticGeometryData`.

Shape readers (Newton's conventions):

    BOX      `shape_scale` = (hx, hy, hz) half extents [m]
    SPHERE   `shape_scale` = (r, 0, 0)
    CAPSULE  `shape_scale` = (r, half_height, 0), axis along z
    PLANE    boundary plane z = 0 of the shape frame, normal +z; treated as
             an infinite rigid half-space whatever its display extents

Following Drake, a margin δ inflates the primitive by δ and the pressure
field's zero level set stays on the original surface, so the mesh reaches δ
beyond the surface with negative pressure there.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import warp as wp
from newton import GeoType

from drake_warp.hydroelastic.kernels import (
    GRID_CELLS,
    GRID_TETS,
    HydroelasticGeometryData,
)
from drake_warp.hydroelastic.meshes import (
    LinearField,
    TessellationStrategy,
    VolumeMesh,
    make_box_pressure_field,
    make_box_volume_mesh,
    make_capsule_pressure_field,
    make_capsule_volume_mesh,
    make_sphere_pressure_field,
    make_sphere_volume_mesh,
)


@dataclass(frozen=True)
class HydroelasticShapeProperties:
    """The `drake:hydroelastic_*` attributes of one shape.

    Attributes:
        modulus: Hydroelastic modulus E [Pa], or -1 if the shape is not
            hydroelastic.
        resolution_hint: Mesh edge-length hint [m], or -1 for the default,
            the primitive's radius.
        margin: Hydroelastic margin δ [m].
        tessellation_strategy: `TessellationStrategy` for spheres.
    """

    modulus: float
    resolution_hint: float
    margin: float
    tessellation_strategy: TessellationStrategy

    @property
    def is_compliant(self) -> bool:
        return self.modulus > 0.0


@dataclass(frozen=True)
class Bvh:
    """An axis-aligned bounding-volume hierarchy in depth-first order.

    Node i covers [lo[i], hi[i]]. If `tet[i]` is non-negative the node is a
    leaf for that element; otherwise its children are i + 1 and the node at
    which the left subtree ends. `skip[i]` is the next node to visit when the
    query misses node i, so a traversal is a single loop without a stack.
    """

    lo: np.ndarray
    hi: np.ndarray
    skip: np.ndarray
    tet: np.ndarray

    @property
    def num_nodes(self) -> int:
        return int(self.tet.shape[0])


def build_bvh(lo: np.ndarray, hi: np.ndarray) -> Bvh:
    """Build a median-split `Bvh` over the elements with the given bounds.

    Args:
        lo: Lower bounds of each element, shape [T, 3].
        hi: Upper bounds of each element, shape [T, 3].

    Returns:
        The hierarchy, with 2T - 1 nodes.
    """
    lo = np.asarray(lo, dtype=np.float64).reshape(-1, 3)
    hi = np.asarray(hi, dtype=np.float64).reshape(-1, 3)
    count = lo.shape[0]
    if count == 0:
        empty = np.zeros((0, 3), dtype=np.float64)
        return Bvh(
            empty, empty, np.zeros(0, dtype=np.int64), np.zeros(0, np.int64)
        )
    centroids = 0.5 * (lo + hi)
    node_lo: list[np.ndarray] = []
    node_hi: list[np.ndarray] = []
    node_skip: list[int] = []
    node_tet: list[int] = []

    def build(items: np.ndarray) -> None:
        index = len(node_tet)
        node_lo.append(lo[items].min(axis=0))
        node_hi.append(hi[items].max(axis=0))
        node_skip.append(-1)
        if items.size == 1:
            node_tet.append(int(items[0]))
        else:
            node_tet.append(-1)
            c = centroids[items]
            axis = int(np.argmax(c.max(axis=0) - c.min(axis=0)))
            order = items[np.argsort(c[:, axis], kind="stable")]
            half = order.size // 2
            build(order[:half])
            build(order[half:])
        # Missing this node skips its whole subtree, which ends here.
        node_skip[index] = len(node_tet)

    build(np.arange(count, dtype=np.int64))
    return Bvh(
        np.asarray(node_lo),
        np.asarray(node_hi),
        np.asarray(node_skip, dtype=np.int64),
        np.asarray(node_tet, dtype=np.int64),
    )


def _tet_axes(p: np.ndarray) -> np.ndarray:
    """Separating-axis candidates of each tetrahedron against an axis-aligned
    box: the box axes, the four face normals, and the eighteen cross products
    of the six edges with the box axes. `p` holds the vertices [T, 4, 3];
    the result is [T, 25, 3] with zero rows where an axis degenerates."""
    e = np.stack(
        [
            p[:, 1] - p[:, 0],
            p[:, 2] - p[:, 0],
            p[:, 3] - p[:, 0],
            p[:, 2] - p[:, 1],
            p[:, 3] - p[:, 1],
            p[:, 3] - p[:, 2],
        ],
        axis=1,
    )  # [T, 6, 3]
    count = p.shape[0]
    box = np.broadcast_to(np.eye(3), (count, 3, 3))
    faces = np.stack(
        [
            np.cross(e[:, 0], e[:, 1]),
            np.cross(e[:, 0], e[:, 2]),
            np.cross(e[:, 1], e[:, 2]),
            np.cross(e[:, 3], e[:, 4]),
        ],
        axis=1,
    )
    crosses = np.cross(e[:, :, None, :], np.eye(3)[None, None, :, :]).reshape(
        count, 18, 3
    )
    axes = np.concatenate([box, faces, crosses], axis=1)
    norms = np.linalg.norm(axes, axis=2, keepdims=True)
    return np.where(norms > 1e-14, axes / np.where(norms > 0, norms, 1.0), 0.0)


def build_cell_grid(
    mesh: VolumeMesh,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Register each element in the cells of a `GRID_CELLS`³ grid it overlaps.

    Overlap is exact, by the separating axis theorem. The grid spans the
    mesh's bounds, grown by a relative tolerance so that float32 queries at
    the boundary still land inside, and every cell is grown by the same
    tolerance so an element touching a cell face registers in both
    neighbors. Cell (ix, iy, iz) is bit GRID_CELLS² ix + GRID_CELLS iy + iz
    of an element's mask.

    Returns:
        `(grid_lo, cell_size, masks)`: the grid's lower corner [3], the cell
        size [3], and one uint64 mask per element.
    """
    lo = mesh.vertices.min(axis=0)
    hi = mesh.vertices.max(axis=0)
    pad = 1e-5 * max(float(np.max(hi - lo)), 1e-12)
    lo = lo - pad
    hi = hi + pad
    cell = (hi - lo) / GRID_CELLS
    half = 0.5 * cell + pad
    p = mesh.element_vertices()  # [T, 4, 3]
    axes = _tet_axes(p)  # [T, 25, 3]
    projections = np.einsum("tai,tvi->tav", axes, p)  # [T, 25, 4]
    p_min = projections.min(axis=2)
    p_max = projections.max(axis=2)
    radius = np.abs(axes) @ half  # [T, 25]
    masks = np.zeros(mesh.num_elements, dtype=np.uint64)
    for ix in range(GRID_CELLS):
        for iy in range(GRID_CELLS):
            for iz in range(GRID_CELLS):
                center = lo + cell * (np.array([ix, iy, iz]) + 0.5)
                c = axes @ center  # [T, 25]
                separated = (p_min - c > radius) | (p_max - c < -radius)
                overlap = ~separated.any(axis=1)
                bit = np.uint64(1) << np.uint64(
                    GRID_CELLS * GRID_CELLS * ix + GRID_CELLS * iy + iz
                )
                masks[overlap] |= bit
    return lo, cell, masks


@dataclass(frozen=True)
class CompliantGeometry:
    """Drake's `CompliantMesh` for one shape, in the shape frame M.

    Attributes:
        shape: Newton shape index.
        mesh: The inflated primitive's tetrahedral mesh.
        field: Its linear pressure field.
        bvh: A `Bvh` over the mesh's elements.
        modulus: E [Pa].
        margin: δ [m].
    """

    shape: int
    mesh: VolumeMesh
    field: LinearField
    bvh: Bvh
    modulus: float
    margin: float

    @property
    def bounding_radius(self) -> float:
        return self.mesh.bounding_radius()


def make_compliant_geometry(
    shape: int,
    geo_type: int,
    scale,
    properties: HydroelasticShapeProperties,
) -> CompliantGeometry:
    """Build the Drake compliant representation of one primitive shape.

    Args:
        shape: Newton shape index, recorded on the result.
        geo_type: The shape's `GeoType`.
        scale: Newton's `shape_scale` entry.
        properties: The shape's hydroelastic attributes; `modulus` must be
            positive.

    Returns:
        The `CompliantGeometry`.

    Raises:
        NotImplementedError: The shape type has no compliant representation.
        ValueError: The margin or resolution hint is invalid for the shape.
    """
    scale = np.asarray(scale, dtype=np.float64).reshape(3)
    E = float(properties.modulus)
    margin = float(properties.margin)
    if margin < 0.0:
        raise ValueError(f"Shape {shape}: hydroelastic_margin must be >= 0.")
    geo_type = int(geo_type)
    if geo_type == int(GeoType.BOX):
        half = scale + margin
        mesh = make_box_volume_mesh(half)
        field = make_box_pressure_field(half, mesh, E, margin)
    elif geo_type == int(GeoType.SPHERE):
        radius = float(scale[0])
        hint = _resolution_hint(properties, radius)
        inflated = radius + margin
        mesh = make_sphere_volume_mesh(
            inflated, hint, properties.tessellation_strategy
        )
        field = make_sphere_pressure_field(inflated, mesh, E, margin)
    elif geo_type == int(GeoType.CAPSULE):
        radius = float(scale[0])
        length = 2.0 * float(scale[1])
        hint = _resolution_hint(properties, radius)
        inflated = radius + margin
        mesh = make_capsule_volume_mesh(inflated, length, hint)
        field = make_capsule_pressure_field(inflated, length, mesh, E, margin)
    else:
        raise NotImplementedError(
            f"Shape {shape}: hydroelastic contact supports BOX, SPHERE, and "
            f"CAPSULE compliant shapes and PLANE rigid half-spaces; got "
            f"GeoType {geo_type}."
        )
    lo, hi = mesh.element_bounds()
    return CompliantGeometry(
        shape=int(shape),
        mesh=mesh,
        field=field,
        bvh=build_bvh(lo, hi),
        modulus=E,
        margin=margin,
    )


def _resolution_hint(
    properties: HydroelasticShapeProperties, radius: float
) -> float:
    hint = float(properties.resolution_hint)
    return hint if hint > 0.0 else float(radius)


def read_shape_properties(model) -> list[HydroelasticShapeProperties]:
    """Read every shape's `drake:hydroelastic_*` attributes.

    Args:
        model: The Newton model.

    Returns:
        One `HydroelasticShapeProperties` per shape. Without the attributes
        registered, every shape is non-hydroelastic.

    Raises:
        ValueError: An attribute is not finite, a modulus or resolution hint
            is neither positive nor -1, or an array has the wrong length.
    """
    count = int(model.shape_count)
    namespace = getattr(model, "drake", None)

    def read(name: str, default: float) -> np.ndarray:
        arr = getattr(namespace, name, None) if namespace is not None else None
        if arr is None:
            return np.full(count, default, dtype=np.float64)
        values = np.asarray(arr.numpy(), dtype=np.float64).reshape(-1)
        if values.shape[0] != count:
            raise ValueError(f"drake:{name} requires one value per shape.")
        return values

    modulus = read("hydroelastic_modulus", -1.0)
    hint = read("hydroelastic_resolution_hint", -1.0)
    margin = read("hydroelastic_margin", 0.0)
    strategy = read("hydroelastic_tessellation_strategy", 0.0)
    out = []
    for s in range(count):
        if not np.all(np.isfinite([modulus[s], hint[s], margin[s]])):
            raise ValueError(
                f"Shape {s}: hydroelastic attributes must be finite."
            )
        for name, value in (
            ("hydroelastic_modulus", modulus[s]),
            ("hydroelastic_resolution_hint", hint[s]),
        ):
            if value <= 0.0 and value != -1.0:
                raise ValueError(
                    f"Shape {s}: drake:{name} must be positive or -1 (unset)."
                )
        out.append(
            HydroelasticShapeProperties(
                modulus=float(modulus[s]),
                resolution_hint=float(hint[s]),
                margin=float(margin[s]),
                tessellation_strategy=TessellationStrategy(int(strategy[s])),
            )
        )
    return out


def build_compliant_geometries(
    model,
) -> tuple[list[CompliantGeometry], np.ndarray, np.ndarray]:
    """Build the compliant geometry of every hydroelastic shape of a model.

    Args:
        model: The Newton model.

    Returns:
        `(geometries, shape_geometry, shape_half_space)`: the distinct
        geometries, an int array mapping each shape to its geometry index or
        -1 (identical shapes share one), and a bool array marking PLANE
        shapes.

    Raises:
        NotImplementedError: A hydroelastic shape is not a supported
            primitive, or a plane was given a modulus (Drake does not support
            compliant half-spaces against compliant meshes).
    """
    properties = read_shape_properties(model)
    shape_type = np.asarray(model.shape_type.numpy(), dtype=np.int64).reshape(
        -1
    )
    shape_scale = np.asarray(model.shape_scale.numpy(), dtype=np.float64)
    count = int(model.shape_count)
    shape_geometry = np.full(count, -1, dtype=np.int64)
    shape_half_space = shape_type == int(GeoType.PLANE)
    geometries: list[CompliantGeometry] = []
    # Shapes with the same type, size, and attributes (replicated worlds,
    # for one) share a geometry; `shape` records the first of them.
    by_key: dict[tuple, int] = {}
    for s in range(count):
        props = properties[s]
        if not props.is_compliant:
            continue
        if shape_half_space[s]:
            raise NotImplementedError(
                f"Shape {s}: a PLANE cannot be compliant; Drake supports "
                "only rigid half-spaces against compliant meshes."
            )
        key = (int(shape_type[s]), tuple(shape_scale[s].tolist()), props)
        index = by_key.get(key)
        if index is None:
            index = len(geometries)
            by_key[key] = index
            geometries.append(
                make_compliant_geometry(s, shape_type[s], shape_scale[s], props)
            )
        shape_geometry[s] = index
    return geometries, shape_geometry, shape_half_space


def pack_geometries(
    geometries: list[CompliantGeometry], shape_geometry: np.ndarray, device
) -> HydroelasticGeometryData:
    """Lay the geometries out in flat device arrays.

    Args:
        geometries: The compliant geometries, in index order.
        shape_geometry: Per-shape geometry index or -1.
        device: Warp device.

    Returns:
        The populated `HydroelasticGeometryData`.
    """
    tet_start, tet_count, bvh_start, bvh_count = [], [], [], []
    radius = []
    grid_lo, grid_cell, cell_masks = [], [], []
    grad, p_Mo, inward = [], [], []
    tet_p = []
    planes = []
    bvh_lo, bvh_hi, bvh_skip, bvh_tet = [], [], [], []
    t_offset = b_offset = 0
    for g in geometries:
        mesh, field, bvh = g.mesh, g.field, g.bvh
        bounding_radius = g.bounding_radius
        element_vertices = mesh.element_vertices()
        tet_start.append(t_offset)
        tet_count.append(mesh.num_elements)
        bvh_start.append(b_offset)
        bvh_count.append(bvh.num_nodes)
        radius.append(bounding_radius)
        tet_p.append(element_vertices.reshape(-1, 3))
        grad.append(field.gradients)
        p_Mo.append(field.values_at_Mo)
        normals = mesh.inward_normals()
        inward.append(normals.reshape(-1, 3))
        # Face f is opposite vertex f; vertex (f + 1) % 4 lies on it.
        p_face = np.stack(
            [element_vertices[:, (f + 1) % 4] for f in range(4)], axis=1
        )
        offsets = np.einsum("tfi,tfi->tf", normals, p_face)
        planes.append(
            np.concatenate([normals, offsets[..., None]], axis=2).reshape(-1, 4)
        )
        # Pad the float32 bounds so a query box touching a node is never
        # rejected by rounding; the polygon computation is exact regardless.
        pad = 1.0e-6 * max(bounding_radius, 1.0e-12)
        bvh_lo.append(bvh.lo - pad)
        bvh_hi.append(bvh.hi + pad)
        bvh_skip.append(bvh.skip + b_offset)
        bvh_tet.append(np.where(bvh.tet >= 0, bvh.tet + t_offset, -1))
        if mesh.num_elements <= GRID_TETS:
            g_lo, g_cell, masks = build_cell_grid(mesh)
        else:
            g_lo, g_cell = np.zeros(3), np.zeros(3)
            masks = np.zeros(mesh.num_elements, dtype=np.uint64)
        grid_lo.append(g_lo)
        grid_cell.append(g_cell)
        cell_masks.append(masks)
        t_offset += mesh.num_elements
        b_offset += bvh.num_nodes

    def cat(parts, shape, dtype):
        if not parts:
            return np.zeros(shape, dtype=dtype)
        return np.concatenate(parts).astype(dtype)

    def ints(values):
        return wp.array(
            np.asarray(values, dtype=np.int32), dtype=int, device=device
        )

    data = HydroelasticGeometryData()
    data.shape_geometry = ints(shape_geometry)
    data.geom_tet_start = ints(tet_start)
    data.geom_tet_count = ints(tet_count)
    data.geom_bvh_start = ints(bvh_start)
    data.geom_bvh_count = ints(bvh_count)
    data.geom_radius = wp.array(
        np.asarray(radius, dtype=np.float32), dtype=wp.float32, device=device
    )
    data.tet_p_M = wp.array(
        cat(tet_p, (0, 3), np.float32), dtype=wp.vec3, device=device
    )
    data.tet_grad_p_M = wp.array(
        cat(grad, (0, 3), np.float32), dtype=wp.vec3, device=device
    )
    data.tet_p_Mo = wp.array(
        cat(p_Mo, (0,), np.float32), dtype=wp.float32, device=device
    )
    data.tet_inward_normal_M = wp.array(
        cat(inward, (0, 3), np.float32), dtype=wp.vec3, device=device
    )
    data.tet_face_plane_M = wp.array(
        cat(planes, (0, 4), np.float32), dtype=wp.vec4, device=device
    )
    data.bvh_lo = wp.array(
        cat(bvh_lo, (0, 3), np.float32), dtype=wp.vec3, device=device
    )
    data.bvh_hi = wp.array(
        cat(bvh_hi, (0, 3), np.float32), dtype=wp.vec3, device=device
    )
    data.bvh_skip = ints(cat(bvh_skip, (0,), np.int32))
    data.bvh_tet = ints(cat(bvh_tet, (0,), np.int32))
    data.geom_grid_lo = wp.array(
        np.asarray(grid_lo, dtype=np.float32).reshape(-1, 3),
        dtype=wp.vec3,
        device=device,
    )
    data.geom_grid_cell = wp.array(
        np.asarray(grid_cell, dtype=np.float32).reshape(-1, 3),
        dtype=wp.vec3,
        device=device,
    )
    data.tet_cell_mask = wp.array(
        cat(cell_masks, (0,), np.uint64), dtype=wp.uint64, device=device
    )
    return data


__all__ = [
    "Bvh",
    "CompliantGeometry",
    "HydroelasticShapeProperties",
    "build_bvh",
    "build_cell_grid",
    "build_compliant_geometries",
    "make_compliant_geometry",
    "pack_geometries",
    "read_shape_properties",
]

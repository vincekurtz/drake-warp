"""Analytic shape derivatives for Drake's hydroelastic polygons.

Work in M. Let u(x) = u_C + ω × (x − C) be an infinitesimal rigid motion
of N relative to M. Differentiating p_M(x) = p_N(x) gives the normal
speed of the contact plane n̂_BA·δx = a·u(x), with n̂_BA = n̂_BA_M and
a = −∇p_N / ‖∇p_M − ∇p_N‖. For a rigid half-space a = n̂_BA.

Instead of differentiating every intermediate vertex of the clipping
algorithm, integrate the boundary motion of the final polygon. For outward
in-plane edge speed s and arc length σ, the surface transport theorem gives

    δA_e = ∮ s dσ
    δC   = n̂_BA (a·u_C) + ∮ (x − C) s dσ / A_e.

This uses only the final polygon and its supporting faces. Each integrand
is at most quadratic along an edge. Bars are loss gradients. We accumulate
the coefficients of u_C and ω as a wrench about C and shift to body
origins.
"""

import warp as wp

from drake_warp.hydroelastic.kernels import (
    DUPLICATE_TOLERANCE_RELATIVE,
    MIN_FACE_AREA,
    MIN_GRADIENT,
    HydroelasticContactOutput,
    HydroelasticGeometryData,
    Polygon,
    PolygonSummary,
    _intersect_tets,
    _shape_pose,
    _slice_half_space,
    _summarize_polygon,
)

wp.set_module_options({"enable_backward": False})


@wp.func
def _boundary_adjoint(
    geom: HydroelasticGeometryData,
    tet_M: int,
    tet_N: int,
    X_MN: wp.transform,
    poly: Polygon,
    summary: PolygonSummary,
    a: wp.vec3,
    area_bar: float,
    centroid_bar: wp.vec3,
):
    """Integrate coefficients of relative motion along all polygon edges.

    With inward supporting face normal m, m·δx = m·u on a face of N
    and zero on a face of M. Projecting −m into the contact plane gives
    s = ((m·n̂) a − [face on N] m)·u / ‖m × n̂‖.
    """
    n = summary.nhat
    weight = centroid_bar / summary.area
    force = wp.vec3()
    torque = wp.vec3()
    prev = poly.p[poly.n - 1] - summary.centroid
    j = poly.n - 1
    for i in range(poly.n):
        curr = poly.p[i] - summary.centroid
        face = (poly.faces >> (3 * j)) & 7
        m = wp.vec3()
        moving = wp.vec3()
        if face < 4:
            m = geom.tet_inward_normal_M[4 * tet_M + face]
        else:
            m = wp.transform_vector(
                X_MN, geom.tet_inward_normal_M[4 * tet_N + face - 4]
            )
            moving = m
        sine = wp.length(wp.cross(m, n))
        if sine > 0.0:
            edge = curr - prev
            mid = 0.5 * (curr + prev)
            coeff = (wp.length(edge) / sine) * (wp.dot(m, n) * a - moving)
            # The second central moment of a uniform segment is eeᵀ/12.
            f = (area_bar + wp.dot(mid, weight)) * coeff
            force += f
            torque += wp.cross(mid, f) + (
                wp.dot(edge, weight) / 12.0
            ) * wp.cross(edge, coeff)
        j = i
        prev = curr
    return force, torque


@wp.func
def _accumulate_pose(
    out: wp.array[wp.transform],
    index: int,
    X_PG: wp.transform,
    R_PM: wp.quat,
    p_PoC_P: wp.vec3,
    force_M: wp.vec3,
    torque_M: wp.vec3,
):
    """Pull back a wrench at C to translation and a unit quaternion.

    For δq = (δθ_P, 0) q / 2, q̄ = 2 (τ_P, 0) q is tangent to S³.
    """
    force = wp.quat_rotate(R_PM, force_M)
    arm = p_PoC_P - wp.transform_get_translation(X_PG)
    torque = wp.quat_rotate(R_PM, torque_M) + wp.cross(arm, force)
    rotation = wp.quat(2.0 * torque, 0.0) * wp.transform_get_rotation(X_PG)
    wp.atomic_add(out, index, wp.transform(force, rotation))


@wp.kernel
def contact_adjoint(
    geom: HydroelasticGeometryData,
    shape_body: wp.array[int],
    body_q: wp.array[wp.transform],
    shape_transform: wp.array[wp.transform],
    contacts: HydroelasticContactOutput,
    point0_bar: wp.array[wp.vec3],
    point1_bar: wp.array[wp.vec3],
    normal_bar: wp.array[wp.vec3],
    stiffness_bar: wp.array[float],
    retain: wp.vec4i,
    body_q_bar: wp.array[wp.transform],
    shape_transform_bar: wp.array[wp.transform],
):
    """One thread per emitted face adds its VJP to body and shape poses.

    Replay the recorded tetrahedron pair without collision detection.
    In frame M the two witnesses are C ∓ e n̂_BA with e = p₀/(2g) = −φ/2.
    Only the second witness changes its reference frame under relative
    motion.
    """
    i = wp.tid()
    if i >= contacts.rigid_contact_count[0]:
        return
    if contacts.rigid_contact_stiffness[i] <= 0.0:
        return  # Point contact preceding the hydroelastic faces.
    seed0 = wp.vec3()
    seed1 = wp.vec3()
    seed_n = wp.vec3()
    seed_k = wp.float32(0.0)
    if point0_bar:
        seed0 = point0_bar[i]
    if point1_bar:
        seed1 = point1_bar[i]
    if normal_bar:
        seed_n = normal_bar[i]
    if stiffness_bar:
        seed_k = stiffness_bar[i]
    if (
        seed_k == 0.0
        and seed_n == wp.vec3()
        and seed0 == wp.vec3()
        and seed1 == wp.vec3()
    ):
        return
    # Consume each written slot exactly as a Warp store's adjoint does.
    if point0_bar and retain[0] == 0:
        point0_bar[i] = wp.vec3()
    if point1_bar and retain[1] == 0:
        point1_bar[i] = wp.vec3()
    if normal_bar and retain[2] == 0:
        normal_bar[i] = wp.vec3()
    if stiffness_bar and retain[3] == 0:
        stiffness_bar[i] = 0.0

    shape_M = contacts.rigid_contact_shape0[i]
    shape_N = contacts.rigid_contact_shape1[i]
    body_A = shape_body[shape_M]
    body_B = shape_body[shape_N]
    X_WM = _shape_pose(shape_M, shape_body, shape_transform, body_q)
    X_WN = _shape_pose(shape_N, shape_body, shape_transform, body_q)
    X_MN = wp.transform_multiply(wp.transform_inverse(X_WM), X_WN)
    pair = contacts.gradient_tets[i]
    tet_M = pair[0]
    tet_N = pair[1]
    poly = Polygon()
    if tet_N < 0:
        poly = _slice_half_space(geom, X_MN, tet_M)
    else:
        radius = geom.geom_radius[geom.shape_geometry[shape_M]]
        tol = DUPLICATE_TOLERANCE_RELATIVE * radius
        poly = _intersect_tets(geom, X_MN, tet_M, tet_N, tol * tol, False)
    if poly.n < 3:
        return
    summary = _summarize_polygon(poly)
    # Repeat the degeneracy tests in case of device rounding on replay.
    if not summary.area > MIN_FACE_AREA:
        return
    n = summary.nhat
    c = summary.centroid
    grad_M = geom.tet_grad_p_M[tet_M]
    grad_N = wp.vec3()
    p0 = wp.dot(grad_M, c) + geom.tet_p_Mo[tet_M]
    gM = wp.dot(grad_M, n)
    if gM < MIN_GRADIENT:
        return
    g = gM
    gN = wp.float32(1.0)
    a = n
    if tet_N >= 0:
        grad_N = wp.transform_vector(X_MN, geom.tet_grad_p_M[tet_N])
        gN = -wp.dot(grad_N, n)
        if gN < MIN_GRADIENT:
            return
        g = 1.0 / (1.0 / gM + 1.0 / gN)
        a = -grad_N / wp.length(grad_M - grad_N)

    R_WM = wp.transform_get_rotation(X_WM)
    X_AM = shape_transform[shape_M]
    R_AM = wp.transform_get_rotation(X_AM)
    X_BN = shape_transform[shape_N]
    X_BM = wp.transform_multiply(X_BN, wp.transform_inverse(X_MN))
    R_BM = wp.transform_get_rotation(X_BM)
    x0_bar = wp.quat_rotate_inv(R_AM, seed0)
    x1_bar = wp.quat_rotate_inv(R_BM, seed1)
    world_normal_bar_M = -wp.quat_rotate_inv(R_WM, seed_n)
    e = 0.5 * p0 / g
    e_bar = wp.dot(n, x1_bar - x0_bar)
    c_bar = x0_bar + x1_bar + (0.5 * e_bar / g) * grad_M
    n_bar = world_normal_bar_M + e * (x1_bar - x0_bar)
    area_bar = g * seed_k
    g_bar = summary.area * seed_k - (e / g) * e_bar

    # Differentiate g⁻¹ = g_M⁻¹ + g_N⁻¹ and the equilibrium normal.
    n_bar += ((g / gM) * (g / gM) * g_bar) * grad_M
    if tet_N >= 0:
        ratio = g / gN
        grad_N_bar = -(ratio * ratio * g_bar) * n
        n_bar -= (ratio * ratio * g_bar) * grad_N
        grad_N_bar -= (n_bar - wp.dot(n, n_bar) * n) / wp.length(
            grad_M - grad_N
        )
        normal_torque = wp.cross(grad_N, grad_N_bar)
    else:
        normal_torque = wp.cross(n, n_bar)

    force, torque = _boundary_adjoint(
        geom, tet_M, tet_N, X_MN, poly, summary, a, area_bar, c_bar
    )
    force += wp.dot(n, c_bar) * a - x1_bar
    torque += normal_torque - e * wp.cross(n, x1_bar)
    torque_A = wp.cross(n, world_normal_bar_M) - torque
    if body_q_bar:
        p_WC = wp.transform_point(X_WM, c)
        if body_A >= 0:
            _accumulate_pose(
                body_q_bar, body_A, body_q[body_A], R_WM, p_WC, -force, torque_A
            )
        if body_B >= 0:
            _accumulate_pose(
                body_q_bar, body_B, body_q[body_B], R_WM, p_WC, force, torque
            )
    if shape_transform_bar:
        # Changing an attachment moves the witness relative to its body.
        _accumulate_pose(
            shape_transform_bar,
            shape_M,
            X_AM,
            R_AM,
            wp.transform_point(X_AM, c),
            -force + x0_bar,
            torque_A - e * wp.cross(n, x0_bar),
        )
        _accumulate_pose(
            shape_transform_bar,
            shape_N,
            X_BN,
            R_BM,
            wp.transform_point(X_BM, c),
            force + x1_bar,
            torque + e * wp.cross(n, x1_bar),
        )

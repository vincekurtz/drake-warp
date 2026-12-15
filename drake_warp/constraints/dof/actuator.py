"""Effort-limited implicit actuator shared by joint and tendon drives.

At actuator velocity x, the drive applies the force or torque
f(x) = clamp(u − K x, lo, hi), with u the open-loop target term and K ≥ 0
the implicit gain. Over one step of length h it contributes

    γ_a = h f(x)                       impulse [N·s or N·m·s]
    G_a = −dγ_a/dx                     h K inside [lo, hi], else 0
    ℓ_a(x), with dℓ_a/dx = −γ_a        convex potential [J]

`drives.py` and `tendons.py` add these to their rows.
"""

import warp as wp

wp.set_module_options({"enable_backward": False})


@wp.func
def actuator_terms(
    K: wp.float32,
    u: wp.float32,
    lo: wp.float32,
    hi: wp.float32,
    x: wp.float32,
    dt: wp.float32,
) -> wp.vec3:
    """Return (γ_a, G_a, ℓ_a) of the clamped drive at actuator velocity x.

    Requires K ≥ 0 and lo ≤ hi, under which ℓ_a is convex in x. With
    lo = hi, for example a zero effort limit, the force is constant and the
    row has no curvature.
    """
    if lo == hi:
        gamma = dt * lo
        return wp.vec3(gamma, wp.float32(0.0), -gamma * x)
    y = u - K * x
    if K == wp.float32(0.0):
        gamma = dt * wp.clamp(y, lo, hi)
        return wp.vec3(gamma, wp.float32(0.0), -gamma * x)
    if y > hi:
        gamma = dt * hi
        return wp.vec3(
            gamma, wp.float32(0.0), gamma * (y - wp.float32(0.5) * hi) / K
        )
    if y < lo:
        gamma = dt * lo
        return wp.vec3(
            gamma, wp.float32(0.0), gamma * (y - wp.float32(0.5) * lo) / K
        )
    return wp.vec3(dt * y, dt * K, wp.float32(0.5) * dt * y * y / K)

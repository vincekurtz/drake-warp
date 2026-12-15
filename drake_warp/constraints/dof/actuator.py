"""Effort-limited implicit actuator shared by joint and tendon drives."""

import warp as wp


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

    Requires K ≥ 0 and lo ≤ hi, under which ℓ_a is convex in x.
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

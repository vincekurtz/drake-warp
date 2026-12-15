"""Resolve per-shape contact materials and combine them per contact.

Friction always reads Newton's `shape_material_mu` as the static coefficient
μ_s. With `DrakeParams.use_shape_materials`, point contact also reads the
stiffness `shape_material_ke` [N/m] and the optional `drake:` attributes
`contact_dissipation` (d [s/m]) and `friction_dynamic` (μ_d [-]). Newton's
`shape_material_kd` [N·s/m] is viscous damping, not Hunt–Crossley
dissipation, and is unused.

Pair rules follow Drake's compliant point contact:

    k_s = k₀ k₁ / (k₀ + k₁)                  springs in series
    d   = (k₁ d₀ + k₀ d₁) / (k₀ + k₁)
    μ   = 2 μ₀ μ₁ / (μ₀ + μ₁)                 for both μ_s and μ_d

Device arrays alias the model's arrays; notify `SHAPE_PROPERTIES` after
in-place edits so validation reruns.
"""

from __future__ import annotations

import numpy as np
import warp as wp
from newton import Model, ModelBuilder

wp.set_module_options({"enable_backward": False})


def register_contact_attributes(builder: ModelBuilder) -> None:
    """Register the optional `drake:` per-shape contact attributes.

    Call before adding shapes or loading USD. Registers
    `drake:contact_dissipation` [s/m] and `drake:friction_dynamic` [-], both
    defaulting to -1, which selects the global dissipation or the global
    dynamic/static ratio. Registering twice is harmless.

    Args:
        builder: The Newton model builder.
    """
    for name in ("contact_dissipation", "friction_dynamic"):
        builder.add_custom_attribute(
            ModelBuilder.CustomAttribute(
                name=name,
                namespace="drake",
                dtype=wp.float32,
                frequency=Model.AttributeFrequency.SHAPE,
                default=-1.0,
                usd_attribute_name=f"drake:{name}",
            )
        )


def resolve_shape_materials(model, enabled: bool) -> tuple[wp.array, ...]:
    """Validate and alias the per-shape point-contact material arrays.

    Runs outside graph capture, at construction and after `SHAPE_PROPERTIES`
    notifications. The returned arrays are the model's own, so captured
    graphs see later in-place edits.

    Args:
        model: The Newton model.
        enabled: `DrakeParams.use_shape_materials`.

    Returns:
        `(ke, dissipation, friction_dynamic)`, each one entry per shape, or
        an empty array where disabled or the attribute is not registered.

    Raises:
        ValueError: If a stiffness is not finite and positive, an attribute
            value is neither nonnegative nor -1, an array has the wrong
            length, or a dynamic coefficient exceeds its static one.
    """
    empty = wp.zeros(0, dtype=wp.float32, device=model.device)
    if not enabled:
        return empty, empty, empty
    ke = model.shape_material_ke
    if ke is None or len(ke) != model.shape_count:
        raise ValueError(
            "use_shape_materials requires one stiffness per shape."
        )
    ke_host = ke.numpy()
    if not np.all(np.isfinite(ke_host) & (ke_host > 0)):
        raise ValueError("Per-shape stiffness must be finite and positive.")
    namespace = getattr(model, "drake", None)
    result = [ke]
    for name in ("contact_dissipation", "friction_dynamic"):
        arr = getattr(namespace, name, None)
        if arr is None:
            result.append(empty)
            continue
        if len(arr) != model.shape_count:
            raise ValueError(f"drake:{name} requires one value per shape.")
        values = arr.numpy()
        valid = np.isfinite(values) & ((values == -1) | (values >= 0))
        if not np.all(valid):
            raise ValueError(f"drake:{name} must be nonnegative or -1 (unset).")
        if name == "friction_dynamic":
            static = _shape_mu_numpy(model)
            if len(static) != len(values) or not np.all(
                np.isfinite(static) & (static >= 0)
            ):
                raise ValueError(
                    "Per-shape friction requires finite static coefficients."
                )
            if np.any((values >= 0) & (values > static)):
                raise ValueError(
                    "Dynamic friction must not exceed static friction."
                )
        result.append(arr)
    return tuple(result)


@wp.func
def shape_value_or_default(
    values: wp.array[wp.float32], shape: int, default: float
) -> float:
    if 0 <= shape < values.shape[0]:
        value = values[shape]
        if value >= 0.0:
            return value
    return default


@wp.func
def _series_pair(a: float, b: float, multiplier: float) -> float:
    """Scaled ab/(a+b) for nonnegative inputs, including equal materials."""
    lo, hi = a, b
    if a > b:
        lo, hi = b, a
    if hi == 0.0:
        return 0.0
    return lo * (multiplier / (1.0 + lo / hi))


@wp.func
def point_material_pair(k0: float, k1: float, d0: float, d1: float) -> wp.vec3:
    """Combine two shapes' point-contact materials as springs in series.

    Returns `vec3(k_s, d, w₀)` with k_s = k₀k₁/(k₀ + k₁) [N/m],
    d = (k₁d₀ + k₀d₁)/(k₀ + k₁) [s/m], and w₀ = k₀/(k₀ + k₁) [-]. The
    contact point is C = w₀ x₀ + (1 - w₀) x₁ for surface witness points
    x₀, x₁, so it lies closer to the softer surface. Inputs are scaled by
    max(k₀, k₁) first to avoid float32 overflow.
    """
    scale = wp.max(k0, k1)
    a = k0 / scale
    b = k1 / scale
    w0 = a / (a + b)
    w1 = b / (a + b)
    k = _series_pair(k0, k1, 1.0)
    return wp.vec3(k, w1 * d0 + w0 * d1, w0)


# -- Host: construction-time model introspection -----------------------


def _shape_mu_numpy(model) -> np.ndarray:
    arr = model.shape_material_mu
    if arr is None:
        return np.empty((0,), dtype=np.float32)
    return np.asarray(arr.numpy(), dtype=np.float32).reshape(-1)


def infer_contact_mu_fallback(
    model, default: float | wp.array
) -> float | wp.array:
    """Friction coefficient for a contact whose shape has no material.

    Args:
        model: The Newton model.
        default: `DrakeParams.contact_friction_fallback` [-].

    Returns:
        The smallest positive `shape_material_mu` on the model, or `default`
        if there is none.
    """
    mu_np = _shape_mu_numpy(model)
    positive = mu_np[mu_np > 0.0]
    if positive.size == 0:
        return default
    return float(np.min(positive))


def resolve_contact_shape_mu(model) -> wp.array:
    """Per-shape static friction array read by the patch kernels.

    Returns `model.shape_material_mu` itself, so in-place edits take effect
    on the next step without a notification. A missing or empty array
    becomes an empty device array; the device lookup then uses the fallback
    coefficient for every shape (and for any index past the array's end).
    """
    model_mu = model.shape_material_mu
    if model_mu is None or int(getattr(model_mu, "size", 0)) == 0:
        return wp.zeros((0,), dtype=wp.float32, device=model.device)
    return model_mu


# -- Device: per-step friction lookup -----------------------------------


@wp.func
def _shape_mu_or_fallback(
    shape_material_mu: wp.array[wp.float32],
    shape: int,
    fallback_mu: float,
) -> wp.float32:
    value = wp.float32(fallback_mu)
    if 0 <= shape < shape_material_mu.shape[0]:
        value = wp.float32(shape_material_mu[shape])
    value = max(value, wp.float32(0.0))
    return value


@wp.func
def _combine_mu(mu0: wp.float32, mu1: wp.float32) -> wp.float32:
    """Drake's pair rule μ = 2 μ₀ μ₁ / (μ₀ + μ₁), and 0 if both are 0.

    Drake: multibody/plant/coulomb_friction.h,
    `CalcContactFrictionFromSurfaceProperties`. Newton's MuJoCo solver takes
    the maximum instead, so the two solvers differ for unequal coefficients.
    """
    return _series_pair(mu0, mu1, 2.0)


@wp.func
def contact_mu_pair(
    shape_material_mu: wp.array[wp.float32],
    shape0: int,
    shape1: int,
    fallback_mu: float,
) -> wp.float32:
    """Combined static coefficient μ_s of two shapes [-]."""
    mu0 = _shape_mu_or_fallback(shape_material_mu, shape0, fallback_mu)
    mu1 = _shape_mu_or_fallback(shape_material_mu, shape1, fallback_mu)
    return _combine_mu(mu0, mu1)


@wp.func
def contact_dynamic_mu_pair(
    static_mu: wp.array[wp.float32],
    dynamic_mu: wp.array[wp.float32],
    shape0: int,
    shape1: int,
    fallback_mu: float,
    ratio: float,
) -> float:
    """Combined dynamic coefficient μ_d of two shapes [-].

    Each shape's μ_d is its `drake:friction_dynamic` value if set, else
    `ratio` (`DrakeParams.contact_mu_dynamic_ratio`) times its μ_s.
    """
    mu0 = _shape_mu_or_fallback(static_mu, shape0, fallback_mu)
    mu1 = _shape_mu_or_fallback(static_mu, shape1, fallback_mu)
    d0 = shape_value_or_default(dynamic_mu, shape0, ratio * mu0)
    d1 = shape_value_or_default(dynamic_mu, shape1, ratio * mu1)
    return _combine_mu(d0, d1)

"""The exact line search (`solve/linesearch.py`), driven directly.

`ls_solve_tiled` finds a root of dℓ/dα along v + α Δv for every environment
inside one cooperative-tile block. These tests build that kernel against a
single hand-written DOF constraint with the quartic cost ¼ k_j (v_j - c_j)⁴ per
DOF j (c_j is stored as `v0`), so the whole one-dimensional problem is known in
closed form from the same coefficient payload the kernel reads:

    dℓ/dα(α) = b + a α + Σ_j Δv_j k_j (v_j + α Δv_j - c_j)³,

with the momentum terms a = Δvᵀ A Δv (`mom_a`) and b = (A v - r)ᵀ Δv (`mom_b`).

A NumPy bisection on that function is the reference root. Around it: the
bracket, the `alpha_max` clamp, iteration-cap saturation, the non-descent flag,
tolerance tightening, inactive environments, and the block reduction at every
width `ls_block_dim` can return.
"""

# No `from __future__ import annotations`: Warp resolves the annotations of the
# struct and functions below at definition time.

import itertools
import unittest
from dataclasses import dataclass

import numpy as np
import warp as wp

from drake_warp.constraints.base import _make_pair_ls_terms, make_payload_struct
from drake_warp.constraints.dof.base import (
    DofBuildContext,
    DofConstraint,
    DofConstraintSet,
)
from drake_warp.constraints.pairs import BodyPairSlots
from drake_warp.intake.maps import Layout
from drake_warp.math.scalar import scalar_input
from drake_warp.solve.linesearch import (
    _LS_FALLBACK_BISECTIONS,
    make_ls_solve_tiled,
)
from drake_warp.solve.sizing import device_block_dim, ls_block_dim
from unittest_utils import add_function_test, get_test_devices


class TestDrakeLineSearch(unittest.TestCase):
    """See the module docstring."""


scalar = wp.float32
vec3 = wp.vec3

DT = 0.01
TOL = 1.0e-5
MAX_ITERATIONS = 100

# Every block width `ls_block_dim` can return, over a generous range of shapes.
BLOCK_DIMS = sorted(
    {ls_block_dim(n, p) for n in range(0, 300) for p in range(0, 300)}
)


@wp.struct
class QuarticData:
    """Per-(env, dof) coefficients of the test cost ¼ k (v - c)⁴, c = `v0`."""

    k: wp.array2d[scalar]
    v0: wp.array2d[scalar]


class QuarticPenalty(DofConstraint):
    """A smooth, non-quadratic DOF cost whose line derivative is a cubic.

    `terms` returns `(γ, G, ℓ)` with γ = -dℓ/dv and G = d²ℓ/dv², so the kernel's
    slope term -Δv γ is exactly Δv k (v - c)³. Rows are never built on the
    device: the tests write the coefficients from the host.
    """

    field = "quartic"
    Data = QuarticData

    def __init__(self, dof_per_env: int):
        self.n = int(dof_per_env)
        self.data = QuarticData()

    def rows(self) -> int:
        return self.n

    def allocate(self, layout) -> None:
        shape = (layout.num_envs, layout.dof_per_env)
        self.data.k = wp.zeros(shape, dtype=scalar, device=layout.device)
        self.data.v0 = wp.zeros(shape, dtype=scalar, device=layout.device)

    def build(self, ctx) -> None:
        pass

    def make_clear_row(self, Payload):
        @wp.func
        def clear(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            pass

        return clear

    def make_build_row(self, Payload):
        @wp.func
        def build(ctx: DofBuildContext, cs: Payload, env: int, i: int):
            pass

        return build

    def make_terms(self, Payload):
        @wp.func
        def terms(
            cs: Payload, env: int, i: int, vc: scalar, dt: scalar
        ) -> vec3:
            d = cs.quartic
            k = d.k[env, i]
            x = vc - d.v0[env, i]
            return vec3(
                -k * x * x * x,
                scalar(3.0) * k * x * x,
                scalar(0.25) * k * x * x * x * x,
            )

        return terms


@dataclass
class Problem:
    """One environment's line-search problem, in float64 host arrays."""

    k: np.ndarray
    v0: np.ndarray
    v: np.ndarray
    dv: np.ndarray
    mom_a: float
    mom_b: float
    momentum_cost: float = 0.0

    def slope(self, a: float) -> float:
        """dℓ/dα at α = `a`."""
        x = self.v + a * self.dv - self.v0
        return (
            self.mom_b + self.mom_a * a + float(np.sum(self.dv * self.k * x**3))
        )

    def cost(self, a: float) -> float:
        """ℓ(v + α Δv) at α = `a`, momentum and constraint parts together."""
        x = self.v + a * self.dv - self.v0
        return (
            self.momentum_cost
            + self.mom_b * a
            + 0.5 * self.mom_a * a * a
            + float(np.sum(0.25 * self.k * x**4))
        )

    def cost_c(self) -> float:
        """The constraint cost at α = 0, which the solve hands the kernel."""
        return float(np.sum(0.25 * self.k * (self.v - self.v0) ** 4))

    def reference_root(self, alpha_max: float) -> float:
        """Bisect `slope` on [0, alpha_max], or return alpha_max.

        alpha_max is returned when the slope is still negative there.
        """
        lo, hi = 0.0, float(alpha_max)
        if self.slope(hi) <= 0.0:
            return hi
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if self.slope(mid) < 0.0:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)


def _cubic_problem(
    n: int, mom_b: float, *, mom_a: float = 0.0, k: float = 1.0
) -> Problem:
    """dℓ/dα = b + a α + k α³ on dof 0, every other dof inert."""
    ks = np.zeros(n)
    ks[0] = k
    dv = np.zeros(n)
    dv[0] = 1.0
    return Problem(
        k=ks, v0=np.zeros(n), v=np.zeros(n), dv=dv, mom_a=mom_a, mom_b=mom_b
    )


def _random_problem(n: int, rng: np.random.Generator) -> Problem:
    """A well-posed random problem whose root lies strictly inside `(0, 1)`."""
    for _ in range(100):
        prob = Problem(
            k=rng.uniform(0.5, 2.0, n),
            v0=rng.standard_normal(n),
            v=rng.standard_normal(n),
            dv=rng.standard_normal(n),
            mom_a=rng.uniform(1.0, 5.0),
            mom_b=0.0,
        )
        # Shift the momentum slope so the search starts descending and turns
        # uphill before alpha = 1, which puts the root inside the bracket.
        s0 = prob.slope(0.0)
        s1 = prob.slope(1.0)
        prob.mom_b = -(0.5 * (s0 + s1) + 0.2 * abs(s1 - s0))
        if prob.slope(0.0) < 0.0 and prob.slope(1.0) > 0.0:
            return prob
    raise AssertionError("could not build a bracketed random problem")


class Harness:
    """`ls_solve_tiled` for one `(device, E, N, block_dim)`, plus its buffers.

    The kernel is specialized on the constraint payload, so one harness holds
    one constraint set and reuses it across every problem it runs.
    """

    def __init__(self, device, num_envs: int, dof_per_env: int, block_dim: int):
        self.device = device
        self.E = int(num_envs)
        self.N = int(dof_per_env)
        self.T = device_block_dim(device, block_dim)
        layout = Layout(
            num_envs=self.E,
            body_count=self.E,
            bodies_per_env=1,
            dof_count=self.E * self.N,
            dof_per_env=self.N,
            device=device,
        )
        self.constraints = DofConstraintSet([QuarticPenalty(self.N)], layout)
        self.quartic = self.constraints["quartic"]
        # No body-pair constraint at all: the family's fold is its zero and the
        # slot struct is never read, exactly as on a model with no contact.
        self.PairPayload = make_payload_struct([], name="BodyPairPayload")
        self.pair_terms = _make_pair_ls_terms(self.PairPayload, [])
        self.kernel = make_ls_solve_tiled(
            self.T,
            self.PairPayload,
            self.pair_terms,
            self.constraints.Payload,
            self.constraints.terms,
            self.constraints.clique_line_search,
        )

    def run(
        self,
        problems: list[Problem],
        *,
        alpha_max: float = 1.0,
        ls_tolerance: float = TOL,
        max_iterations: int = MAX_ITERATIONS,
        active: list[int] | None = None,
        sentinel: float = -7.0,
    ):
        """Run the search with one problem per env.

        Returns `(alpha, status, iterations)`.
        """
        E, N, dev = self.E, self.N, self.device
        assert len(problems) == E
        f32 = np.float32
        k = np.stack([p.k for p in problems]).astype(f32)
        v0 = np.stack([p.v0 for p in problems]).astype(f32)
        v = np.stack([p.v for p in problems]).astype(f32)
        dv = np.stack([p.dv for p in problems]).astype(f32)
        self.quartic.data.k.assign(k)
        self.quartic.data.v0.assign(v0)
        self.constraints.payload.quartic = self.quartic.data

        def per_env(values):
            return wp.array(
                np.asarray(values, dtype=f32), dtype=scalar, device=dev
            )

        mom_a = per_env([p.mom_a for p in problems])
        mom_b = per_env([p.mom_b for p in problems])
        dell0 = per_env([p.slope(0.0) for p in problems])
        momentum_cost = per_env([p.momentum_cost for p in problems])
        cost_c = per_env([p.cost_c() for p in problems])
        newton_active = wp.array(
            np.asarray(
                active if active is not None else [1] * E, dtype=np.int32
            ),
            dtype=int,
            device=dev,
        )
        alpha = wp.full(E, sentinel, dtype=scalar, device=dev)
        ls_status = wp.full(E, 99, dtype=int, device=dev)
        ls_iterations = wp.full(E, 99, dtype=int, device=dev)

        wp.launch_tiled(
            self.kernel,
            dim=E,
            inputs=[
                N,
                BodyPairSlots(),
                scalar_input(DT),
                float(alpha_max),
                float(ls_tolerance),
                int(max_iterations),
                newton_active,
                mom_a,
                mom_b,
                dell0,
                momentum_cost,
                cost_c,
                wp.zeros(1, dtype=wp.spatial_vector, device=dev),
                wp.zeros(1, dtype=wp.spatial_vector, device=dev),
                wp.zeros((E, 1), dtype=wp.spatial_vector, device=dev),
                self.PairPayload(),
                self.constraints.payload,
                wp.array(v, dtype=scalar, device=dev),
                wp.array(dv, dtype=scalar, device=dev),
                alpha,
                ls_status,
                ls_iterations,
            ],
            block_dim=self.T,
            device=dev,
        )
        return (
            alpha.numpy().astype(np.float64),
            ls_status.numpy(),
            ls_iterations.numpy(),
        )


_HARNESSES: dict[tuple, Harness] = {}


def _harness(
    device, num_envs: int, dof_per_env: int, block_dim: int
) -> Harness:
    key = (str(device), num_envs, dof_per_env, block_dim)
    if key not in _HARNESSES:
        _HARNESSES[key] = Harness(device, num_envs, dof_per_env, block_dim)
    return _HARNESSES[key]


SMALL_E, SMALL_N = 3, 5
WIDE_E, WIDE_N = 2, 150


def _assert_root(
    test, prob: Problem, alpha: float, alpha_max: float, *, atol: float = 1.0e-3
):
    """Assert α is the reference root and a stationary point."""
    ref = prob.reference_root(alpha_max)
    test.assertAlmostEqual(
        alpha, ref, delta=atol, msg=f"alpha {alpha} vs reference {ref}"
    )
    scale = -prob.slope(0.0)
    test.assertLess(abs(prob.slope(alpha)) / scale, 1.0e-3)
    test.assertLess(prob.cost(alpha), prob.cost(0.0))


def test_root_matches_numpy_reference(test, device, block_dim):
    """Match the NumPy bisection root on three random bracketed problems."""
    rng = np.random.default_rng(0x5A11 + block_dim)
    problems = [_random_problem(SMALL_N, rng) for _ in range(SMALL_E)]
    h = _harness(device, SMALL_E, SMALL_N, block_dim)
    alpha, status, iterations = h.run(problems)
    for e, prob in enumerate(problems):
        test.assertEqual(status[e], 0)
        test.assertGreaterEqual(iterations[e], 1)
        _assert_root(test, prob, alpha[e], 1.0)


def test_bracketing_finds_the_known_root(test, device):
    """Find the root 0.1 of α³ - 1/1000 inside the bracket (0, 1)."""
    prob = _cubic_problem(SMALL_N, mom_b=-0.001)
    test.assertLess(prob.slope(0.0), 0.0)
    test.assertGreater(prob.slope(1.0), 0.0)
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    alpha, status, iterations = h.run([prob] * SMALL_E)
    np.testing.assert_allclose(alpha, 0.1, rtol=0, atol=1.0e-4)
    test.assertTrue(np.all(status == 0))
    # The Hermite guess lands far from a root this close to zero, so the
    # bracketed Newton iteration runs several trips and stays bounded.
    test.assertTrue(np.all(iterations >= 2))
    test.assertTrue(np.all(iterations <= 20))
    # Strictly inside the bracket: neither end is accepted outright.
    test.assertTrue(np.all(alpha > 0.0))
    test.assertTrue(np.all(alpha < 1.0))


def test_alpha_max_clamps_a_still_descending_search(test, device):
    """Accept `alpha_max` without iterating if still descending there."""
    prob = _cubic_problem(SMALL_N, mom_b=-0.125)  # root at 0.5
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    for alpha_max in (0.25, 0.4999):
        test.assertLess(prob.slope(alpha_max), 0.0)
        alpha, status, iterations = h.run([prob] * SMALL_E, alpha_max=alpha_max)
        np.testing.assert_array_equal(alpha, np.float32(alpha_max))
        test.assertTrue(np.all(status == 0))
        test.assertTrue(np.all(iterations == 0))


def test_alpha_max_above_one_permits_overshoot(test, device):
    """Find a root beyond the full Newton step when `alpha_max` allows it."""
    prob = _cubic_problem(SMALL_N, mom_b=-3.375)  # root at 1.5
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    alpha, status, _ = h.run([prob] * SMALL_E, alpha_max=2.0)
    np.testing.assert_allclose(alpha, 1.5, rtol=0, atol=1.0e-3)
    test.assertTrue(np.all(status == 0))
    # With the default cap the same problem is clamped to the full step.
    alpha, status, iterations = h.run([prob] * SMALL_E, alpha_max=1.0)
    np.testing.assert_array_equal(alpha, np.float32(1.0))
    test.assertTrue(np.all(iterations == 0))


def test_pure_quadratic_converges_in_one_trip(test, device):
    """A quadratic line cost is solved by the Hermite guess alone."""
    n = SMALL_N
    prob = Problem(
        k=np.zeros(n),
        v0=np.zeros(n),
        v=np.zeros(n),
        dv=np.ones(n),
        mom_a=2.0,
        mom_b=-1.0,
    )
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    alpha, status, iterations = h.run([prob] * SMALL_E)
    np.testing.assert_allclose(alpha, 0.5, rtol=0, atol=1.0e-5)
    test.assertTrue(np.all(status == 0))
    # The cubic Hermite fit of a quadratic is exact, so the first trial is the root.
    test.assertTrue(np.all(iterations == 1))


def test_iteration_cap_saturates_inside_the_bracket(test, device):
    """At the cap: status -5, at least `cap` trips, α in (0, alpha_max]."""
    prob = _cubic_problem(SMALL_N, mom_b=-0.001)
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    _, _, full_iterations = h.run([prob] * SMALL_E)
    test.assertGreater(
        full_iterations[0], 3, "the fixture must need several trips to converge"
    )
    for cap in (1, 2, 3):
        alpha, status, iterations = h.run([prob] * SMALL_E, max_iterations=cap)
        test.assertTrue(np.all(status == -5))
        # The fallback bisections after the cap are counted too, and they stay
        # within the search's own budget.
        test.assertTrue(np.all(iterations >= cap))
        test.assertTrue(np.all(iterations <= cap + _LS_FALLBACK_BISECTIONS))
        test.assertTrue(np.all(alpha > 0.0))
        test.assertTrue(np.all(alpha <= 1.0))


def test_iteration_cap_returns_a_descent_step(test, device):
    """A saturated search still returns a positive descent step.

    On the cubic dℓ/dα = α³ - 1/1000 (root 0.1) the Newton trials approach the
    root from above: the first two have ℓ(α) > ℓ(0) and the bracket's lower end
    is still 0 at every cap tested here. The saturated search must not hand the
    Newton loop an uphill trial.
    """
    prob = _cubic_problem(SMALL_N, mom_b=-0.001)
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    for cap in (1, 2, 3):
        alpha, status, _ = h.run([prob] * SMALL_E, max_iterations=cap)
        test.assertTrue(np.all(status == -5))
        test.assertTrue(np.all(alpha > 0.0))
        for a in alpha:
            test.assertLess(
                prob.slope(a), 0.0, f"cap {cap}: alpha {a} is past the root"
            )
            test.assertLess(
                prob.cost(a),
                prob.cost(0.0),
                f"cap {cap}: alpha {a} went uphill",
            )


def test_non_descent_direction_is_flagged(test, device):
    """Return α = 0 with status -2 when dℓ/dα(0) is not negative."""
    prob = _cubic_problem(SMALL_N, mom_b=0.25)
    test.assertGreater(prob.slope(0.0), 0.0)
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    alpha, status, iterations = h.run([prob] * SMALL_E)
    np.testing.assert_array_equal(alpha, 0.0)
    test.assertTrue(np.all(status == -2))
    test.assertTrue(np.all(iterations == 0))


def test_tightening_tolerance_never_worsens_the_root(test, device):
    """A tighter `line_search_tolerance` never worsens the root.

    It shrinks the residual and never takes fewer trips.
    """
    rng = np.random.default_rng(0x70B)
    problems = [_random_problem(SMALL_N, rng) for _ in range(SMALL_E)]
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    prev_residual = None
    prev_iterations = None
    for tol in (1.0e-1, 1.0e-3, 1.0e-5):
        alpha, status, iterations = h.run(problems, ls_tolerance=tol)
        test.assertTrue(np.all(status == 0))
        residual = np.array(
            [
                abs(p.slope(a)) / -p.slope(0.0)
                for p, a in zip(problems, alpha, strict=True)
            ]
        )
        if prev_residual is not None:
            # Equality is allowed: a loose search can already land on the root.
            test.assertTrue(
                np.all(residual <= prev_residual + 1.0e-6),
                f"{residual} vs {prev_residual}",
            )
            test.assertTrue(np.all(iterations >= prev_iterations))
        prev_residual, prev_iterations = residual, iterations


def test_inactive_environment_is_left_untouched(test, device):
    """An inactive env keeps its α and status sentinels.

    It also reports zero iterations.
    """
    rng = np.random.default_rng(0x1AC7)
    problems = [_random_problem(SMALL_N, rng) for _ in range(SMALL_E)]
    h = _harness(device, SMALL_E, SMALL_N, BLOCK_DIMS[0])
    alpha, status, iterations = h.run(problems, active=[1, 0, 1], sentinel=-7.0)
    test.assertEqual(alpha[1], -7.0)
    test.assertEqual(status[1], 99)
    test.assertEqual(iterations[1], 0)
    for e in (0, 2):
        test.assertEqual(status[e], 0)
        _assert_root(test, problems[e], alpha[e], 1.0)


def test_block_dim_table_is_exactly_the_two_warp_widths(test, device):
    """`ls_block_dim` returns only 32 and 64.

    So the block reduction has exactly two widths to cover.
    """
    test.assertEqual(BLOCK_DIMS, [32, 64])


def test_block_reduction_agrees_across_widths_on_a_wide_env(test, device):
    """150 strided dofs reduce alike at every block width.

    Each width also matches the reference root.
    """
    rng = np.random.default_rng(0xB10C)
    problems = [_random_problem(WIDE_N, rng) for _ in range(WIDE_E)]
    results = {}
    for block_dim in BLOCK_DIMS:
        h = _harness(device, WIDE_E, WIDE_N, block_dim)
        alpha, status, iterations = h.run(problems)
        test.assertTrue(np.all(status == 0), f"block_dim {block_dim}: {status}")
        test.assertTrue(np.all(iterations >= 1))
        for e, prob in enumerate(problems):
            _assert_root(test, prob, alpha[e], 1.0)
        results[block_dim] = alpha
    # The two widths sum the same 150 terms in a different order; f32 round-off
    # is the only difference allowed between them.
    for a, b in itertools.pairwise(results):
        np.testing.assert_allclose(results[a], results[b], rtol=0, atol=1.0e-4)


def test_block_reduction_with_more_lanes_than_dofs(test, device):
    """Match the reference on five dofs, most lanes idle."""
    rng = np.random.default_rng(0x1DE)
    problems = [_random_problem(SMALL_N, rng) for _ in range(SMALL_E)]
    for block_dim in BLOCK_DIMS:
        h = _harness(device, SMALL_E, SMALL_N, block_dim)
        alpha, status, _ = h.run(problems)
        test.assertTrue(np.all(status == 0))
        for e, prob in enumerate(problems):
            _assert_root(test, prob, alpha[e], 1.0)


devices = get_test_devices()

for _block_dim in BLOCK_DIMS:
    add_function_test(
        TestDrakeLineSearch,
        f"test_root_matches_numpy_reference_block_{_block_dim}",
        test_root_matches_numpy_reference,
        devices=devices,
        block_dim=_block_dim,
    )
add_function_test(
    TestDrakeLineSearch,
    "test_bracketing_finds_the_known_root",
    test_bracketing_finds_the_known_root,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_alpha_max_clamps_a_still_descending_search",
    test_alpha_max_clamps_a_still_descending_search,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_alpha_max_above_one_permits_overshoot",
    test_alpha_max_above_one_permits_overshoot,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_pure_quadratic_converges_in_one_trip",
    test_pure_quadratic_converges_in_one_trip,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_iteration_cap_saturates_inside_the_bracket",
    test_iteration_cap_saturates_inside_the_bracket,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_iteration_cap_returns_a_descent_step",
    test_iteration_cap_returns_a_descent_step,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_non_descent_direction_is_flagged",
    test_non_descent_direction_is_flagged,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_tightening_tolerance_never_worsens_the_root",
    test_tightening_tolerance_never_worsens_the_root,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_inactive_environment_is_left_untouched",
    test_inactive_environment_is_left_untouched,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_block_dim_table_is_exactly_the_two_warp_widths",
    test_block_dim_table_is_exactly_the_two_warp_widths,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_block_reduction_agrees_across_widths_on_a_wide_env",
    test_block_reduction_agrees_across_widths_on_a_wide_env,
    devices=devices,
)
add_function_test(
    TestDrakeLineSearch,
    "test_block_reduction_with_more_lanes_than_dofs",
    test_block_reduction_with_more_lanes_than_dofs,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)

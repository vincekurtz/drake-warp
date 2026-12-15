# DrakeWarp

> 🚧 🛑 **WARNING: UNDER ACTIVE DEVELOPMENT** 🛑 🚧
>
> DrakeWarp has yet to make a release. The API, solver defaults, supported
> features, and simulated physics may change between commits without notice
> or a deprecation period. Expect rough edges, and pin a commit if you depend
> on it.

DrakeWarp is a rigid-body solver for [Newton](https://github.com/newton-physics/newton). It implements a solver for the
[Irrotational Contact Fields](https://arxiv.org/abs/2312.03908) (ICF) model, much in the spirit of the contact solvers found in
[Drake](https://drake.mit.edu), but written in
[Warp](https://nvidia.github.io/warp/stable/).

## Installation

DrakeWarp needs Python 3.11 to 3.13, Warp 1.19, and Newton 1.9. A CUDA GPU
is optional.

With [uv](https://docs.astral.sh/uv/), from a clone of this repository:

```sh
uv sync
```

Add `--extra examples` to install the example dependencies.

## Examples

Install the example dependencies once with `uv sync --extra examples`.
Add `--viewer null --test` to run headless, and `--help` to list the options.

<table>
  <tr>
    <td align="center" width="50%">
      <a href="examples/clutter.py">
        <img width="420" src="docs/images/examples/clutter.jpg" alt="Clutter">
      </a>
    </td>
    <td align="center" width="50%">
      <a href="examples/stewart_platform.py">
        <img width="420" src="docs/images/examples/stewart_platform.jpg" alt="Stewart platform">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>Clutter.</b> Forty spheres and cubes fall into a bin.<br>
      <code>uv run --extra examples python examples/clutter.py</code>
    </td>
    <td align="center" width="50%">
      <b>Stewart platform.</b> Six loop-closed legs tilt a plate to slide a block to a target.<br>
      <code>uv run --extra examples python examples/stewart_platform.py</code>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <a href="examples/strandbeest.py">
        <img width="420" src="docs/images/examples/strandbeest.jpg" alt="Strandbeest">
      </a>
    </td>
    <td align="center" width="50%">
      <a href="examples/nut_bolt_assembly.py">
        <img width="420" src="docs/images/examples/nut_bolt_assembly.jpg" alt="Nut and bolt assembly">
      </a>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <b>Strandbeest.</b> Theo Jansen's linkage walks downhill on 36 ball closures with no motor.<br>
      <code>uv run --extra examples python examples/strandbeest.py</code>
    </td>
    <td align="center" width="50%">
      <b>Nut and bolt assembly.</b> A Franka FR3 threads a nut onto a bolt using SDF thread contact.<br>
      <code>uv run --extra examples python examples/nut_bolt_assembly.py</code>
    </td>
  </tr>
</table>

The nut and bolt example downloads the robot and part meshes on first run.
`examples/newton_example_shim.py` runs any bundled Newton example with this
solver, for instance:

```sh
uv run --extra examples python examples/newton_example_shim.py robot_anymal_d
```

### Trajectory optimization and system identification

These examples record hydroelastic collision and the implicit solve on a
Warp tape. On CUDA devices with memory pools, they capture the forward and
backward passes in a graph and replay it on each evaluation. See
[Differentiating a rollout](#differentiating-a-rollout) for the tape setup.

- [Trajectory optimization](examples/trajopt/trajectory.py): an orange
  striker pushes a blue ball in zero gravity. L-BFGS-B chooses four 12 ms
  striker forces, each bounded to ±20 N along x and z, to move the ball
  45 mm forward and 10 mm up in 96 ms. The viewer shows the predicted path
  in white and the goal in green.
- [Bouncing ball](examples/trajopt/bounce.py): Newton's `diffsim_ball`
  scene, renderer and loss plot with DrakeWarp impacts. Gradient descent
  adjusts the launch velocity and initial spin, starting from
  (0, 7.5, −5) m/s and (0, 12, 0) rad/s, to minimize the squared distance
  to the target. The shot hits the floor once and then the front face of
  the wall, both with μ = 0.1. The flights between impacts are solved
  analytically, and each impact takes 64 hydroelastic steps of 0.4 ms.
  Dark dots on the sphere show its orientation.
- [Allegro cube reorientation](examples/trajopt/allegro.py): a palm-up
  Allegro left hand rolls a free 50 mm cube through a −170° turn about
  world Y. Projected Adam optimizes eight knots of 16 finger joint targets
  over 0.7 s, starting from a neutral grasp. The loss measures cube pose
  error at three samples in the last 60 ms. The hand's collision meshes are
  replaced by fitted hydroelastic boxes, and hand self-collision is off.
- [System identification](examples/trajopt/system_id.py): L-BFGS-B fits a
  uniform block's mass and its block–ground friction coefficient to four
  throws with different orientations and spins. A known 50 ms push makes
  mass observable, and sliding and tumbling reveal friction. The first
  550 ms become 44 clips of 50 ms, simulated in parallel worlds. Each clip
  starts at the exact synthetic pose and velocity, and the loss compares
  positions to tracks with 0.5 mm Gaussian noise. The last 450 ms test the
  fit from launch, without resets.

Run from the repository root:

```sh
uv run --extra examples python -m examples.trajopt.trajectory
uv run --extra examples python examples/newton_example_shim.py diffsim_ball
uv run --extra examples python -m examples.trajopt.allegro
uv run --extra examples python -m examples.trajopt.system_id
```

Append `--viewer null --num-frames 80 --test` to the trajectory, ball and
identification commands to run headlessly. These runs compare each
parameter type against central differences with fresh collisions and check
the final estimate or target error. For Allegro, `--viewer null
--num-frames 1 --test` checks a final-knot derivative, the joint target
bounds, hand contact, and the 8 mm and 8° hold tolerances.

- **Trajectory and identification.** `--iterations` sets the L-BFGS-B
  budget (default 15). The identification replay alternates between the
  initial guess and the fit. The striped orange block is the simulation;
  the translucent blue block and dotted path are the noise-free reference.
  In the GL side panel, **Compare** toggles the parameters at the current
  time and **Next throw** skips ahead.
- **Ball.** Following Newton's schedule, the viewer shows the first shot
  and every 16th update. `--verbose` logs every update. `--slow-motion`
  plays each 0.6 s shot over about 4.8 s, and adding `--render-fps 30`
  halves the speed again. Playback speed does not change the physics.
- **Allegro.** The example downloads Newton's `wonik_allegro` asset on
  first use, and CUDA is recommended. The viewer plays the neutral grasp,
  then the best trajectory every 10 iterations, and finally loops the
  solution. `--playback-every N` changes that interval, and 0 plays only
  the final solution; the null viewer skips previews. The wireframe cube
  is the goal: match the gold corners. `--goal-position X Y Z` [m] and
  `--goal-rpy R P Y` [degrees] change it. The default budget is 350
  iterations with early stopping. Contact transitions can lead to
  different local minima.

## Simulation Example

This is a simple example that drops a sphere onto a ground plane. See the
[Newton tutorial](https://newton-physics.github.io/newton/stable/tutorials/00_introduction.html)
for more details on model construction.

```python
import newton
import warp as wp
from drake_warp import DrakeParams, SolverDrake

builder = newton.ModelBuilder()
body = builder.add_body(xform=wp.transform((0.0, 0.0, 1.0), wp.quat_identity()))
builder.add_shape_sphere(body, radius=0.1)
builder.add_ground_plane()
model = builder.finalize()
solver = SolverDrake(model, config=DrakeParams(contact_dissipation=50.0))
pipeline = newton.CollisionPipeline(model)
contacts = pipeline.contacts()
state_in, state_out = model.state(), model.state()
control = model.control()
newton.eval_fk(model, state_in.joint_q, state_in.joint_qd, state_in)

dt = 1.0 / 240.0
for _ in range(240):
    pipeline.collide(state_in, contacts)
    solver.step(state_in, state_out, control, contacts, dt)
    state_in, state_out = state_out, state_in
```

The solver API includes `SolverDrake`, `DrakeParams`, `SolveStatus` and
`GradientStatus`. Their docstrings cover inputs, reset, model-change
notifications, graph capture and result lifetimes.

## Model details

DrakeWarp follows the lagged ICF formulation of Castro, Han, and Masterjohn
[[1]](#references), which is the method behind Drake's ICF solver [[2]](#references).

Each step solves a strictly convex problem for the next-step generalized velocities.

- **Contact.** Compliant Hunt–Crossley normal force with regularized Coulomb
  friction and distinct static and dynamic coefficients blended by a 
  Stribeck-like curve. Contacts come from Newton's collision pipeline or
  from DrakeWarp's hydroelastic pipeline (below).
- **Joints.** Effort-limited PD drives, implicit viscous damping, dry
  friction, passive springs, and one-sided position and velocity limits.
- **Couplings.** Mimic couplers between joint coordinates and fixed tendons
  with passive damping.
- **Constraints.** Ball, weld, hinge, universal, and distance constraints
  between two bodies.


The implementation departs from Drake's ICF in a few deliberate ways, listed
in [AGENTS.md](AGENTS.md#deliberate-differences-from-drake-icf).

### Hydroelastic contact

`HydroelasticPipeline` implements Drake's volumetric hydroelastic contact
model for boxes, spheres, and capsules, with `PLANE` shapes as rigid
half-spaces. Each compliant shape is tessellated with Drake's own
generators and carries a linear pressure field that is zero on the surface
and reaches the hydroelastic modulus on the medial axis. Where two shapes
overlap, the contact surface is the set of points where the two pressure
fields agree, one polygon per intersecting tetrahedron pair; against a
half-space it is the slice of the mesh by the boundary plane. Each polygon
becomes one contact of the frictional contact constraint, with the
stiffness, signed distance, and dissipation Drake's discrete contact
manager would assign it.

Shapes opt in with the `drake:hydroelastic_modulus` attribute [Pa]; spheres
and capsules take a `drake:hydroelastic_resolution_hint` [m], and every
shape may carry a `drake:hydroelastic_margin` [m]. The pipeline writes a
standard `newton.Contacts` buffer, so it slots into the usual loop:

```python
from drake_warp import DrakeParams, HydroelasticPipeline, SolverDrake

SolverDrake.register_custom_attributes(builder)
builder.add_shape_sphere(
    body, radius=0.05,
    custom_attributes={
        "drake:hydroelastic_modulus": 1.0e6,
        "drake:hydroelastic_resolution_hint": 0.01,
    },
)
model = builder.finalize()

hydro = HydroelasticPipeline(model)
contacts = hydro.contacts()
solver = SolverDrake(
    model, config=DrakeParams(max_rigid_contacts=hydro.max_contacts_per_world)
)
hydro.collide(state_in, contacts)
solver.step(state_in, state_out, control, contacts, dt)
```

The surfaces are computed on the device and the whole `collide` can be
captured in a CUDA graph. `HydroelasticConfig(output_contact_surface=True)`
records every polygon for display; see `examples/hydroelastic_primitives.py`,
`examples/panda_pick_place_hydroelastic.py`, and
`examples/benchmark_hydroelastic.py` for a timing comparison against
Newton's SDF hydroelastic contacts.

### Differentiating a rollout

Record forward kinematics, collision and the step on the same Warp tape.
For a hydroelastic model, allocate one state per time sample and one contact
buffer per step. This example differentiates the final vertical velocity of
body 0 with respect to the initial joint coordinates.

```python
import newton
import warp as wp
from drake_warp import DrakeParams, HydroelasticPipeline, SolverDrake

hydro = HydroelasticPipeline(model)
solver = SolverDrake(
    model, config=DrakeParams(max_rigid_contacts=hydro.max_contacts_per_world)
)
states = [model.state(requires_grad=True) for _ in range(4)]
buffers = [hydro.contacts(requires_grad=True) for _ in states[1:]]
status = []
with wp.Tape() as tape:
    x = states[0]
    newton.eval_fk(model, x.joint_q, x.joint_qd, x)
    for i, contacts in enumerate(buffers):
        hydro.collide(states[i], contacts)
        solver.step(states[i], states[i + 1], None, contacts, 0.002)
        status.append(solver.last_gradient_status)

v = states[-1].body_qd
seed = wp.zeros_like(v, requires_grad=False)
seed[:1].fill_(wp.spatial_vector(0.0, 0.0, 1.0, 0.0, 0.0, 0.0))
tape.backward(grads={v: seed})
if any((s.numpy() < 0).any() for s in status):
    raise RuntimeError("Invalid step gradient")
dq = states[0].joint_q.grad
```

Set `requires_grad=True` on the controls, model fields or observables of
interest. `SolverDrake.differentiable_inputs` lists the supported step
inputs by owner. A physical scalar such as `dt` can receive gradients as a
one-element float32 Warp array on the model device. Keep the recorded
states, contact buffers and shape transforms unchanged through backward.
Call `tape.zero()` before differentiating the same rollout again. Backward
consumes the gradients of each step's outputs, so after it an intermediate
state's `.grad` reads zero unless that array has `retain_grad` set.

**Velocity solve.** For inputs x and accepted velocity v, write
F(v, x) = ∇ℓ(v). The implicit function theorem gives the contribution
−(∂F/∂x)ᵀ λ to the input gradient, where H λ = ∂L/∂v. The tape differentiates
the residual, integration and requested outputs. It skips the Newton and
line-search iterations. By default a recorded step factors the shifted,
scaled Hessian at v for one backward solve. For stiff problems,
`DrakeParams(require_stationarity=True)` checks the scaled gradient down to
the float32 floor and refines the adjoint against the unshifted Hessian.
Each recorded step has a `GradientStatus` per world. Negative values flag
invalid derivatives, including failed forward solves.

**Moving contact.** Backward replays just the tetrahedron pairs that emitted
contacts. It differentiates [Drake’s pressure equilibrium plane](https://github.com/RobotLocomotion/drake/blob/e846fe231602e2702b17a519d347f439f7253773/geometry/proximity/field_intersection.cc)
and integrates edge motion to recover changes in area and centroid.
Witness points, normals and stiffness all contribute to gradients of body
and shape poses. For two spheres sliding vertically past each other, the
changing distribution of pressure across faces rotates the resultant force
even when each individual face normal stays fixed.
See the [finite-difference tests](tests/test_hydroelastic_gradients.py).

These derivatives are local to the active pairs and polygon topology.
Contact creation, clipping transitions and changes of constraint branch can
be nonsmooth. The hydroelastic meshes, pressure fields, material mixing and
visualization buffers are fixed. An external collision engine must provide
its own derivatives for gradients through its contact generation.

## Model attributes

DrakeWarp reads Newton's generic model, state, and control fields as inputs. 
Custom attributes use the `drake` namespace. Call
`SolverDrake.register_custom_attributes(builder)` before authoring a model
to declare them.

Solver-wide defaults and tolerances live in
`DrakeParams`.


**Per shape**, read when `DrakeParams(use_shape_materials=True)`:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:contact_dissipation` | -1 (use `DrakeParams`) | Hunt–Crossley dissipation [s/m] |
| `drake:friction_dynamic` | -1 (use `DrakeParams`) | Dynamic friction coefficient [-] |

**Per shape**, read by `HydroelasticPipeline`. It also reads
`drake:contact_dissipation`, whatever `use_shape_materials` is, with -1
selecting `HydroelasticConfig.default_dissipation`.

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:hydroelastic_modulus` | -1 (not hydroelastic) | Hydroelastic modulus [Pa] |
| `drake:hydroelastic_resolution_hint` | -1 (the radius) | Mesh edge length for spheres and capsules [m] |
| `drake:hydroelastic_margin` | 0 | Hydroelastic margin [m] |
| `drake:hydroelastic_tessellation_strategy` | 0 | Sphere interior: 0 single vertex, 1 dense |

**Per fixed tendon**, one row per tendon added with `builder.add_custom_values`:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:fixed_tendon_damping` | 0 | Passive damping on tendon velocity |
| `drake:fixed_tendon_target_ke` | 0 | Drive stiffness |
| `drake:fixed_tendon_target_kd` | 0 | Drive damping |
| `drake:fixed_tendon_effort_limit` | +inf | Drive force limit |
| `drake:fixed_tendon_target_pos` | 0 | Target tendon length (on `Control`, as `control.drake.fixed_tendon_target_pos`) |
| `drake:fixed_tendon_target_vel` | 0 | Target tendon velocity (on `Control`) |

**Per tendon joint entry**, one row for each joint a tendon spans:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `drake:fixed_tendon_joint_tendon` | -1 | Tendon this entry belongs to |
| `drake:fixed_tendon_joint` | -1 | Joint this entry spans |
| `drake:fixed_tendon_joint_coef` | 0 | Coefficient of the joint in the tendon length |

Newton's `shape_material_kd` is ignored in favor of `drake:contact_dissipation`. The one additional attribute read
outside the `drake` namespace is `mujoco:gravcomp`, for per-body gravity
compensation.

## Sharp bits


**Models**

- Every body needs a joint path to the world. A floating body needs an
  explicit free joint (`add_joint_free`).
- Multiple worlds must be equal, contiguous replicas with identical
  topology. Build one world in a `ModelBuilder` and use `replicate`.
- A connected tree is entirely dynamic or entirely kinematic. A kinematic
  body hanging off a dynamic parent is rejected.
- Loop-closing joints must be the trailing joints of their articulation and
  of type FIXED (weld), REVOLUTE (hinge), BALL, D6 universal, or DISTANCE.
  They carry no friction, stiffness, or limits.
- Tendons are fixed tendons only: a tendon length is a weighted sum of joint
  coordinates, authored with the `drake:fixed_tendon_*` attributes. Newton's
  spatial tendons routed through sites, pulleys, or wrapping geometry are
  not modeled.
- Position limits, velocity limits, dry friction, and springs act only on
  PRISMATIC, REVOLUTE, and D6 degrees of freedom. Nonzero values on FREE,
  BALL, or DISTANCE joints are rejected, as are Newton's deprecated sparse
  mimics (`add_constraint_mimic`). Particles and proxy bodies are
  unsupported.

**Contact**

- The solver only uses the `Contacts` produced by
  `newton.CollisionPipeline` or `HydroelasticPipeline` at the input state,
  or `None` to disable contact for a step. Body-pair contact reduction in
  Newton's pipeline is not supported.
- Hydroelastic contact covers compliant boxes, spheres, and capsules, and
  rigid `PLANE` half-spaces, which are infinite whatever their display
  extents. Any other compliant shape, or a plane with a modulus, is
  rejected. `HydroelasticPipeline` mixes each pair's dissipation from
  `drake:contact_dissipation` and `HydroelasticConfig.default_dissipation`
  once, at construction. To mix it with point contact, build the
  `CollisionPipeline` with `broad_phase="explicit"` on
  `hydro.remaining_shape_pairs()` and append the hydroelastic contacts with
  `collide(..., append=True)`, so no shape pair gets both.
- The per-world contact budget is fixed at construction
  (`DrakeParams.max_rigid_contacts`, default from Newton's estimate).
  Contacts beyond it are dropped with a device-side warning. Large scenes with 
  many worlds may need a smaller explicit budget.

**Lifecycle**

- Topology, world layout, and array identities are fixed per solver.
  Material and parameter arrays may be edited in place; call
  `notify_model_changed` with the matching `ModelFlags` so the solver
  revalidates and refreshes derived data. Changing topology or replacing an
  array needs a new solver.
- After writing a state from outside, call
  `reset(state, flags=StateFlags.NONE)` and then `newton.eval_fk` before the
  next step, so the velocity warm start and pose history are discarded.
- Rewriting a root joint's `joint_X_p` between steps is read as prescribed
  motion of that base. Call `reset` after a teleport so the jump is not
  turned into one step of large velocity.
- A failed solve does not raise. Check `solver.last_solve_result.ls_status`
  against `SolveStatus`. Result arrays borrow solver storage and are
  overwritten by the next step or graph replay.
- The whole step is graph-capturable. A host time step is constant during
  replay. An array time step is read on each replay. Notifications that need
  a host-side refresh raise inside a capture.

**Numerics**

- Physical state and solver arrays use float32. The implicit adjoint uses
  float64 for residual accumulation and refinement.
- Each world's Hessian is dense, so cost per Newton iteration grows with the
  cube of the degrees of freedom in one world. Hundreds of DOFs per world is
  the practical range.

## Development

```sh
uv run pytest tests -q
uv run ruff check drake_warp tests examples
uv run ruff format --check drake_warp tests examples
```

Tests run on the CPU and on every CUDA device present. Set
`CUDA_VISIBLE_DEVICES=""` for a CPU-only run. [AGENTS.md](AGENTS.md) is the
contributor guide: code layout, notation, the constraint contract, and Warp
invariants.

## References

1. A. Castro, X. Han, and J. Masterjohn. *Irrotational Contact Fields.*
   arXiv:2312.03908, 2023. <https://arxiv.org/abs/2312.03908>
2. R. Tedrake and the Drake Development Team. *Drake: Model-based design and
   verification for robotics.* 2019. <https://drake.mit.edu>
3. Newton Physics. *Newton: a GPU-accelerated physics simulation engine.*
   <https://github.com/newton-physics/newton>
4. NVIDIA. *Warp: a Python framework for high-performance simulation and
   graphics code.* <https://github.com/NVIDIA/warp>

## License

Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE); DrakeWarp includes
modified portions of Newton and Warp.

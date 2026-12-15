DrakeWarp is a Warp rigid-body solver for Newton models, targeting CUDA and
also running on CPU. Each step solves a
convex problem for the next-step generalized velocity, using ICF contact, then
integrates positions. The README's "Solver Details" section states the
formulation. The public API is `SolverDrake`, `DrakeParams`, `SolveStatus`,
`GradientStatus`, `HydroelasticPipeline`, and `HydroelasticConfig`, exported
from `drake_warp`. Their docstrings are the user-facing contract for inputs,
reset, notifications, graph capture, and result lifetimes. Keep them accurate
when behavior changes.

## Commands

```sh
uv sync --frozen --extra examples
uv run pytest tests -q
uv run ruff check drake_warp tests examples
uv run ruff format --check drake_warp tests examples
uv run --extra examples python examples/stewart_platform.py --viewer null --num-frames 3600 --test
```

The core package and the test suite must not depend on the `examples` extra
(MuJoCo, viewers). Only the examples may use it.

Solver tests run on the CPU and on every CUDA architecture present. Host CI
(`checks.yml`) runs the CPU suite with `CUDA_VISIBLE_DEVICES=""`. CPU runs
launch tiled kernels with one lane per block, so they do not validate the
cooperative multi-lane paths; the GPU suite (`cuda.yml`) does, and runs only
on manual dispatch to a self-hosted runner. Use headless examples; never open a viewer
during unattended validation. `examples/newton_example_shim.py` runs Newton's
own examples with this solver for manual regression checks.
`examples/benchmark_newton_examples.py` runs every Newton example under
DrakeWarp and MuJoCo, one at a time, and writes
`examples/benchmark/performance.md` (whose Notes column is hand-edited and
preserved across reruns) and `examples/benchmark/performance.json`. The
results are machine-specific and are not committed; `examples/benchmark/`
is gitignored.

After changing dependency declarations in `pyproject.toml`, run `uv lock` and
validate a fresh frozen environment. The sdist uses an explicit include list.

## Layout and dependency direction

Imports are absolute, rooted at `drake_warp`, and flow in one direction:

- `math/`: spatial algebra, array helpers, dense and tiled Cholesky.
- `intake/`: validates the Newton model and builds topology, DOF maps, and
  the supported-feature checks (`support.py`).
- `dynamics/`: mass matrix M, momentum input r, COM Jacobians, prescribed
  root motion.
- `constraints/`: DOF constraints (`dof/`), body-pair constraints
  (`contact/`, `holonomic/`), slot storage (`pairs.py`), and near-rigid
  regularization.
- `solve/`: objective assembly, Newton direction, line search, convergence.
- `state/`: position integration and body reactions.
- `hydroelastic/`: Drake's volumetric hydroelastic contact for primitives:
  host mesh and pressure-field generators (`meshes.py`), compliant geometry
  packing and BVHs (`geometry.py`), the contact-surface kernels
  (`kernels.py`), and `HydroelasticPipeline` (`pipeline.py`), which writes
  a `newton.Contacts` buffer that `constraints/contact/` consumes. Its only
  `constraints/` dependency is filter-pair parsing in
  `constraints/contact/patches`.
  On a tape, `adjoint.py` differentiates the emitted polygons at fixed
  topology with respect to body poses and shape transforms.
- `solver.py` coordinates the stages; `params.py` holds `DrakeParams`.

A constraint supplies its cost, impulse, and curvature. It does not own
articulated dynamics or run the global solve. Every `newton._src` import goes
in `_newton_internal.py`, so that a Newton release that moves one breaks only
one module. Likewise, every `warp._src` access goes in `_warp_internal.py`.

## Notation and units

Use Drake monogram notation with Newton's `[linear; angular]` spatial
ordering (Drake uses `[angular; linear]`). W is the world frame and A, B are
bodies. Bo is a body origin and Bcm its COM. P and Q are joint frames on A and
B. C is a contact point, with coincident material points Ac and Bc. M is the
loop-closure midpoint of Po and Qo, with coincident points Am and Bm.
Velocities are *measured in* one frame and *expressed in* another basis, for
example `V_ABcm_W` or `p_AcmBcm_W`. `Gamma` denotes spatial impulse and uses
the same indices as a force. Suffix `_n` marks input-time values and `_k`
marks nonlinear iterates, where both occur.

Newton field names are kept at the boundary. In this solver, `body_q` is
`X_WB`, `body_com` is `p_BoBcm_B`, `body_qd` is `V_WBcm_W` (COM-referenced,
not origin-referenced), and `body_inertia` is `I_BBcm_B`. Generalized q and v
are in Newton joint/DOF order and have mixed units.

Reserve the following symbols:

- M: physical generalized mass, stored as per-articulation blocks.
- A = M + diag(armature) + h·diag(joint_damping): the momentum operator.
  Loop-closure dummy DOFs get A_ii = 1 + armature and receive no force or
  damping.
- H = A + Σ JᵀGJ: the objective Hessian.

The objective is in J. Impulses are N·s or N·m·s. Hessian entries are kg,
kg·m², or kg·m for mixed spatial blocks. `D = diag(A)^-1/2` scales momenta to
sqrt(J). Use SI units throughout, and state units, array shapes, indexing,
and ownership wherever a physical array is introduced.

A reference-point shift is `V_Q = Φ(r) V_P` with `Φ(r) = [[I, -[r]×], [0, I]]`
in linear-first order. Forces shift by the dual map `F_P = Φ(r)ᵀ F_Q`, and
Hessians by `Φᵀ G Φ`. Shifts must preserve power. Equal and opposite impulses
must act at the same physical point to conserve angular momentum.

### Notation in docstrings

Docstrings use the README's "Solver Details" symbols (h, q_n, v_n, ℓ, A, r,
k, v_c = J_c v + b_c, γ_c, G_c, H, S, D, ε, Δv, α) and never give a README
symbol a second meaning. Write math in Unicode (ℓ, γ, Γ, Φ, α, β, τ, Δv, ᵀ,
R⁻¹, v̂). Write h for the time step, not dt, except when naming the `dt`
parameter. Refer to code identifiers in backticks, for example "`Rinv`
stores R⁻¹". Ruff's RUF001–RUF003 are disabled to allow this.

Define each new symbol once, at the highest level that uses it:

- Used by one function: that function's docstring.
- Used across one file: the module docstring.
- Used across a package: that package's `__init__.py`.

Do not redefine a symbol that is already defined higher up; refer to it
instead. The glossaries are:

- `drake_warp/__init__.py`: the base glossary. It covers the `_n`/`_k`
  subscripts, A and r = A v_n − h k with damping and τ, monogram frames, Φ,
  Newton field names, and the [E, ...] environment shapes.
- `constraints/__init__.py`: the constraint families, the body-pair J_c and
  A-side impulse convention, and the near-rigid h_e, τ_d, v̂, R, w.
- Each subpackage's `__init__.py`: its local vocabulary, for example
  topology terms in `intake/`, mobilizer frames in `dynamics/`, P/Q/M/Π in
  `holonomic/`, the contact law in `contact/`, and convergence thresholds
  in `solve/`.

Use the following symbols consistently with the README.

| Use | Meaning | Clashes with |
| --- | --- | --- |
| ε_H | Cholesky diagonal shift | ε, the Newton tolerance |
| k_s | contact stiffness | k, the bias term |
| v_N, v_T, γ_N, γ_T, ℓ_N, ℓ_T, f_N0 | contact normal and tangential parts | v_n |
| s_i | motion-subspace column | S |
| Π | holonomic row selection | S |
| R/w | near-rigid scale | r, the momentum input (do not use ε or r) |
| diag(damping) | joint damping | D |
| N_p, N_c | patch and contact counts | P, C (frame and point) |

As a point subscript, M is the loop-closure midpoint. Standalone, M is the
mass matrix.

## Constraint contract

During a solve, geometry is frozen and each constraint velocity is affine:
`vc = J v + b`, where b is the prescribed-motion bias. A constraint returns
its convex potential `l(vc)` [J], impulse `gamma = -dl/dvc`, and PSD curvature
`G = d²l/dvc²`. The solve accumulates `l`, `-Jᵀ gamma`, and `Jᵀ G J`. A
constraint owns its private rows. It must not modify solver iterates,
convergence flags, or another constraint's rows.

- `DofConstraint` (`constraints/dof/base.py`) has `WIDTH = 1` and
  `DIAGONAL = True`, and its storage index is the DOF. Drives, limits,
  joint friction, and springs use it. A row that models a force the joint
  applies to itself (a drive, gearbox friction, or passive spring) sets
  `JOINT_INTERNAL = True`, so the `joint_external_f` observable excludes it;
  limits and couplers do not.
- `CliqueConstraint` couples several DOFs (for example the mimic coupler,
  with `J = [1, -a]`). Its diagonal and off-diagonal assembly paths must
  represent the same matrix.
- `BodyPairConstraint` (`constraints/base.py`) is a potential on `V_ABcm_W`
  using `J_pair = J_B - Φ(p_AcmBcm_W) J_A`. Contact and holonomic closures
  use it. The stored A-side impulse is negated, so it is subtracted during
  assembly.
- Contact reads any `newton.Contacts`. A positive `rigid_contact_stiffness`
  marks a hydroelastic face contact and is used as k_s unchanged. For such a
  contact, a nonnegative `rigid_contact_dissipation` (a DrakeWarp extension
  written by `HydroelasticPipeline`) overrides the global dissipation.

Register DOF members in `solve/loop.py` (`DofConstraintSet`) and body-pair
members in `solver.py` (`BodyPairConstraintSet`).

The body-pair lifecycle is:

1. `seat_slots` assigns each member a range in the shared `BodyPairSlots` and
   `BodyPairPools`.
2. `allocate(layout)` allocates the member's private data.
3. The set builds an aggregate `wp.struct` payload.
4. Every step calls `build`.
5. Every nonlinear and line-search evaluation calls `evaluate`.

Always-present members come before the single compacting member (contact).
`env_active_count` bounds the active prefix, but per-slot flags still gate
each slot. A body flagged inactive may hold stale Jacobian storage and must
not be read.

Any value emitted into generated code must be part of its kernel cache key.
Runtime values must be kernel inputs or payload fields. Put user-facing
configuration, with units, in `DrakeParams`.
`tests/test_constraint_contract.py` checks registration and payload
invariants.

## Warp invariants

- Cooperative tile operations are block-collective, so every lane must reach
  them. Mask values and pad loop bounds; never skip a tile store in a
  lane-dependent branch.
- Launch tile kernels with the same block width passed to their factory.
  Resolve that width with `solve/sizing.py: device_block_dim`, since Warp
  runs CPU blocks with one lane. A kernel that strides by `wp.block_dim()`
  and sizes no tile by the width needs no resolution.
- Function factories capture concrete payload types for specialization. Bind
  each generated function in a fresh scope, and never share a loop closure
  cell that later iterations reassign.
- Modules whose factories capture types through closure annotations must not
  use `from __future__ import annotations`. Other modules may.
- Assigning a struct copies scalar fields, while array fields keep their
  storage. After changing a host scalar gate, update the aggregate payload,
  or use a device-backed gate that captured graphs can observe.
- Explicit numeric constructors such as `wp.float32(0.0)` declare mutable
  kernel accumulators. Ruff UP018 is disabled so they are not removed.
- Every kernel module sets `wp.set_module_options({"enable_backward": False})`.
  Enable backward explicitly for kernels recorded by the implicit adjoint.
  Preserve the per-step snapshots and test repeated backward and replay.
- Physical arrays use float32. Adjoint refinement uses float64. Host
  validation precision is separate and does not imply a second solver
  precision.

## Topology, lifecycle, and supported models

- Use the trimmed tree for ancestry and root ownership. Loop-closing joints
  may have DOFs but take no part in tree mass/Jacobian sweeps. Their dummy
  coordinates must receive no physical forcing, damping, or friction. A joint
  index is not a body index.
- Each connected tree is entirely dynamic or entirely kinematic. A kinematic
  leaf on a dynamic parent is rejected.
- Structural maps, array identities, world layout, and topology are fixed per
  solver instance. Live properties are read from the model arrays. Edits that
  change derived gates go through `notify_model_changed`, which validates
  before it mutates. During graph capture it skips validation and rejects
  flags that need a host-side refresh. Derived data that a capturable
  notification would have to update is computed in-kernel from the live
  model arrays instead.
- A solver owns its scratch, its velocity warm start, and prescribed-root
  pose history. After an external state rewrite, call
  `reset(state, flags=StateFlags.NONE)` and then `newton.eval_fk`. Result
  arrays borrow solver storage and are overwritten by later steps or replays.
- Supported: rigid articulated bodies in equal, contiguous replicated worlds;
  tree joints; PD drives; position/velocity limits; joint-owned mimic
  couplers (`set_joint_mimic`); joint dry friction on PRISMATIC/REVOLUTE/D6
  DOFs; implicit passive joint damping; joint springs (`joint_stiffness`,
  `joint_rest_q`) on PRISMATIC/REVOLUTE/D6 DOFs; fixed tendons
  (`drake:fixed_tendon_*`); ball, weld, hinge, universal, and distance loop
  closures; and hydroelastic contact between compliant BOX, SPHERE, and
  CAPSULE shapes and against PLANE rigid half-spaces (`hydroelastic/`).
- `HydroelasticPipeline` rejects a compliant shape of any other type and a
  PLANE with a modulus (Drake has no compliant half-space against compliant
  meshes). A PLANE is an infinite half-space whatever its display extents.
  The pipeline honors Newton's `COLLIDE_SHAPES`, groups, and filter pairs.
  Pair dissipation is mixed once, at construction. A scene that also runs `newton.CollisionPipeline` builds it with
  `broad_phase="explicit"` on `remaining_shape_pairs()` and appends the
  hydroelastic contacts with `collide(..., append=True)`, so no pair gets
  both point and hydroelastic contacts.
- `intake/support.py` rejects particles, proxy bodies, disabled joints,
  deprecated sparse mimics (`add_constraint_mimic`), position gains, dry
  friction, or spring stiffness on FREE/BALL/DISTANCE DOFs, friction or
  stiffness on loop-closing joints, and body-pair-reduced contact buffers
  (checked in `step`).
  Reject unsupported inputs rather than silently ignoring them, and do not
  broaden support claims beyond tested physics.

## Model attributes

DrakeWarp reads Newton's generic model, state and control fields. Its custom
attributes use the `drake` namespace. Call
`SolverDrake.register_custom_attributes(builder)` before authoring a model to
declare them:

| Attribute | Frequency | Default | Meaning |
| --- | --- | --- | --- |
| `drake:contact_dissipation` | shape | -1 (use `DrakeParams`) | Hunt–Crossley dissipation [s/m] |
| `drake:friction_dynamic` | shape | -1 (use `DrakeParams`) | Dynamic friction coefficient [-] |
| `drake:hydroelastic_modulus` | shape | -1 (not hydroelastic) | Hydroelastic modulus E [Pa] |
| `drake:hydroelastic_resolution_hint` | shape | -1 (the radius) | Mesh edge length for spheres and capsules [m] |
| `drake:hydroelastic_margin` | shape | 0 | Hydroelastic margin δ [m] |
| `drake:hydroelastic_tessellation_strategy` | shape | 0 | Sphere interior: 0 single vertex, 1 dense |
| `drake:fixed_tendon_damping` | `drake:fixed_tendon` | 0 | Passive damping on tendon velocity |
| `drake:fixed_tendon_target_ke` | `drake:fixed_tendon` | 0 | Drive stiffness |
| `drake:fixed_tendon_target_kd` | `drake:fixed_tendon` | 0 | Drive damping |
| `drake:fixed_tendon_effort_limit` | `drake:fixed_tendon` | +inf | Drive force limit |
| `drake:fixed_tendon_target_pos` | `drake:fixed_tendon` (control) | 0 | Target tendon length |
| `drake:fixed_tendon_target_vel` | `drake:fixed_tendon` (control) | 0 | Target tendon velocity |
| `drake:fixed_tendon_joint_tendon` | `drake:fixed_tendon_joint` | -1 | Tendon this entry belongs to |
| `drake:fixed_tendon_joint` | `drake:fixed_tendon_joint` | -1 | Joint this entry spans |
| `drake:fixed_tendon_joint_coef` | `drake:fixed_tendon_joint` | 0 | Coefficient of the joint in the tendon length |

Convert MuJoCo equalities, actuators, tendons and contact parameters to
generic Newton fields or `drake:` attributes before finalizing the builder.
For example, an Isaac Lab adapter can translate fixed tendons into
`drake:fixed_tendon_*`. DrakeWarp ignores untranslated MuJoCo settings.
Per-body gravity compensation is the exception. Its field reader in
`intake/field_readers.py` accepts `mujoco:gravcomp`. Any replacement for
this attribute belongs in the `drake` namespace. Keep new field readers
in `intake/` limited to generic Newton fields and the `drake` namespace.

### Converting a MuJoCo model

This MJCF finger couples its tip to its middle joint with a MuJoCo joint
equality and flexes its first two joints with a fixed tendon and a position
actuator. The conversion represents these with a Newton mimic and a
`drake` tendon drive. A MuJoCo position actuator with gain
kp, bias [0, -kp, -kv], and force range [-e, e] is a tendon drive with
`target_ke = kp`, `target_kd = kv`, and effort limit e. Its control specifies
the target length.

```python
import newton
from newton.solvers import SolverMuJoCo
from drake_warp import SolverDrake

MJCF = """
<mujoco>
  <worldbody>
    <body name="proximal">
      <joint name="j1" type="hinge" axis="0 0 1"/>
      <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.01"/>
      <body name="middle" pos="0.1 0 0">
        <joint name="j2" type="hinge" axis="0 0 1"/>
        <geom type="capsule" fromto="0 0 0 0.1 0 0" size="0.01"/>
        <body name="tip" pos="0.1 0 0">
          <joint name="j3" type="hinge" axis="0 0 1"/>
          <geom type="capsule" fromto="0 0 0 0.05 0 0" size="0.01"/>
        </body>
      </body>
    </body>
  </worldbody>
  <equality>
    <joint joint1="j3" joint2="j2" polycoef="0 0.5 0 0 0"/>
  </equality>
  <tendon>
    <fixed name="flex" damping="0.05">
      <joint joint="j1" coef="1"/>
      <joint joint="j2" coef="1"/>
    </fixed>
  </tendon>
  <actuator>
    <position tendon="flex" kp="2.0" forcerange="-1 1"/>
  </actuator>
</mujoco>
"""

# Register MuJoCo's attributes so the importer keeps the equality, tendon,
# and actuator, and DrakeWarp's so the builder can hold the conversion.
builder = newton.ModelBuilder()
SolverMuJoCo.register_custom_attributes(builder)
SolverDrake.register_custom_attributes(builder)
builder.add_mjcf(MJCF)
mj = builder.finalize(device="cpu").mujoco  # the imported MuJoCo attributes

# This model's only equality is the linear joint relation j3 = 0.5 j2.
builder.set_joint_mimic(
    int(mj.equality_constraint_joint1.numpy()[0]),
    int(mj.equality_constraint_joint2.numpy()[0]),
    coeffs=mj.equality_constraint_polycoef.numpy()[0, :2],
)

# Tendon drive.
bias = mj.actuator_biasprm.numpy()
force = mj.actuator_forcerange.numpy()
adr, num = mj.tendon_joint_adr.numpy(), mj.tendon_joint_num.numpy()
for t in range(len(adr)):
    a = t  # this model has one actuator per tendon, in tendon order
    tendon = builder.add_custom_values(
        **{
            "drake:fixed_tendon_damping": float(mj.tendon_damping.numpy()[t]),
            "drake:fixed_tendon_target_ke": float(-bias[a, 1]),
            "drake:fixed_tendon_target_kd": float(-bias[a, 2]),
            "drake:fixed_tendon_effort_limit": float(force[a, 1]),
        }
    )["drake:fixed_tendon_damping"]
    for e in range(adr[t], adr[t] + num[t]):
        builder.add_custom_values(
            **{
                "drake:fixed_tendon_joint_tendon": tendon,
                "drake:fixed_tendon_joint": int(mj.tendon_joint.numpy()[e]),
                "drake:fixed_tendon_joint_coef": float(
                    mj.tendon_coef.numpy()[e]
                ),
            }
        )

model = builder.finalize()
solver = SolverDrake(model)
control = model.control()
control.drake.fixed_tendon_target_pos.fill_(1.0)  # target length j1 + j2 [rad]
```

## Deliberate differences from Drake ICF

Comparisons use Drake ICF at
[`e846fe23`](https://github.com/RobotLocomotion/drake/tree/e846fe231602e2702b17a519d347f439f7253773/multibody/contact_solvers/icf)
and [the ICF paper, v3](https://arxiv.org/abs/2312.03908v3). Changes to the following modeling choices require a physical study.

- The Stribeck weight is `(1 - sig(s-10)) / (1 + sig(10))` with
  `sig(x) = x/sqrt(1+x²)`. Unlike ICF's normalization, it does not undershoot
  mu_d.
- Friction regularization uses ICF's `w = 2.65·Σ1/m` heuristic. It is not an
  exact Delassus operator.
- The normal elastic force `f_e0 = -k·phi` stays signed, so separated,
  approaching contacts engage only if the step closes the gap. Friction is
  lagged at input-state values.
- Near-rigid rows follow ICF: `h_e = max(h, 1e-4 s)`, `tau_d = beta·h_e/pi`,
  `R = beta²h_e²/(4pi²h(h+tau_d))·w`, and `beta` is configurable.
- Joint dry friction follows Drake SAP's `SapJointFrictionConstraint`
  (RobotLocomotion/drake#24920): a Huber law with `R = sigma/A_ii`. This
  solver also applies it per D6 axis.
- The returned Hessian is the last one assembled. A recorded step with
  default settings assembles it at the accepted velocity.
  `hessian_iteration` identifies its iterate (-1 means none).
- Dense batched float32 Cholesky with Jacobi scaling and a diagonal shift.
  Fixed-step semi-implicit Euler without CENIC error control. The implicit
  adjoint differentiates the stationarity residual at the accepted velocity.
- Every Newton iterate recomputes body velocities as V = J v + b, rather
  than accumulating α J Δv after each accepted step. ∇ℓ is then a function
  of v alone, so the forward convergence test and the residual backward
  evaluates at the accepted v agree exactly; float32 accumulation drift,
  amplified by stiff friction curvature, can otherwise change ‖D ∇ℓ‖ by
  more than θ. The cost is a J v product per body per iteration instead of
  an update, on unrecorded steps too. Against the incremental update, it
  measured 5–7% more time per frame on `examples/stewart_platform.py` and
  1–6% on `examples/clutter.py` (RTX PRO 6000 Blackwell, CUDA graphs,
  1200 frames after 60 warmup frames, synchronized). Restoring the update
  for steps that are neither recorded nor `require_stationarity` would
  recover that time at the cost of a second code path.
- Contact materials are stored per contact, not per patch. The mixing rules
  follow Drake's compliant-contact rules (`constraints/contact/material.py`).
  Newton's `shape_material_kd` is not Hunt–Crossley dissipation.
- Hydroelastic surfaces are computed in float32 in frame M. Drake removes
  polygon vertices closer than 1e-14 m; the kernels use 1e-5 of M's
  bounding radius (`hydroelastic/kernels.py`). Drake's face-area and
  gradient thresholds (1e-14) are kept. Overlapping tetrahedron pairs come
  from AABB hierarchies, or cell grids for meshes of at most 64 elements,
  followed by an exact separating-face-plane test, rather than Drake's OBB
  hierarchies; this changes only which pairs are tested, not the surface.
  Identical shapes share one geometry.

## Code and documentation

- Keep changes focused. Keep numerical corrections separate from mechanical
  renames and prose cleanup.
- Use 80-column Python formatting (Ruff) and Google-style Args, Returns, and
  Raises docstrings on public methods.
- Nontrivial kernels state their equation or physical operation, thread
  mapping, and outputs. A short helper needs no docstring that only repeats
  its name.
- Keep comments factual. Explain nontrivial equations and invariants. Remove
  development narration, incident histories, unsupported performance claims,
  and file inventories.
- A leading underscore marks an internal API.
- Code adapted from Newton or Warp keeps its upstream SPDX header and a
  "Modified for DrakeWarp" line. Preserve those headers, `NOTICE`, and
  `third_party/licenses/` when moving or rewriting adapted code.

## Tests and numerical changes

- Tests are unittest-style. Module-level `test_*(test, device)` functions are
  bound to a `TestCase` with `add_function_test(..., devices=
  get_test_devices())` from `tests/unittest_utils.py`. pytest collects
  only the classes, and any unexpected stdout fails a test.
- Add a focused regression for each behavioral fix that distinguishes the old
  physics from the new. Where practical, also add an independent analytic or
  float64 reference. Run the affected tests.
- Derivative self-consistency checks cannot establish the correct model,
  frame convention, or scale. Also test impulse signs, units, symmetry,
  reference-point shifts, offset COMs, rotated frames, inactive rows,
  kinematic bodies, replicated worlds, and graph replay.
- Never loosen a tolerance just to make a failure pass.
- Benchmark performance changes with stated hardware, dimensions, warmup, and
  synchronization, never alongside a concurrent test run.

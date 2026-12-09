"""Choose the solver an example steps with, for comparing other solvers.

Every choice steps the same Newton model with the same Newton collision
pipeline and contacts:

- `drake`: `SolverDrake`.
- `mujoco`: `newton.solvers.SolverMuJoCo` with MuJoCo's discrete integrator
  and Newton constraint solver. MuJoCo's own collision detection is off.
- `kamino`: `newton.solvers.SolverKamino` with its default configuration,
  which takes contacts from Newton rather than its own collision detector.
- `steel`: `newton.solvers.SolverSteel` with joint position limits and joint
  friction enabled, so that it models the same joint features as `drake`.

Only `drake` reads the example's `DrakeParams`. An explicit
`max_rigid_contacts` also sizes MuJoCo's and Steel's contact capacity.
"""

import newton

from drake_warp import SolverDrake

SOLVERS = ("drake", "mujoco", "kamino", "steel")


def add_solver_arg(parser):
    parser.add_argument(
        "--solver",
        choices=SOLVERS,
        default="drake",
        help="Solver to step the model with.",
    )


def make_solver(model, args, drake_params=None):
    """Build the solver that `args.solver` names (DrakeWarp by default).

    Args:
        model: The finalized Newton model.
        args: Parsed example arguments, or None for DrakeWarp.
        drake_params: `DrakeParams` for DrakeWarp; other solvers ignore it.

    Returns:
        The solver.
    """
    name = getattr(args, "solver", "drake") if args else "drake"
    # An explicit per-world contact budget sizes the other solvers' contact
    # capacity too, so none drops contacts that DrakeWarp keeps.
    contacts = drake_params.max_rigid_contacts if drake_params else None
    if name == "mujoco":
        return newton.solvers.SolverMuJoCo(
            model,
            use_mujoco_contacts=False,
            integrator="discrete",
            solver="newton",
            nconmax=contacts,
        )
    if name == "kamino":
        config = newton.solvers.SolverKamino.Config()
        config.use_collision_detector = False
        return newton.solvers.SolverKamino(model, config=config)
    if name == "steel":
        # Each contact takes a normal row and two friction rows; the slack
        # covers limit, friction and mimic rows.
        rows = 3 * contacts + 64 if contacts else None
        return newton.solvers.SolverSteel(
            model,
            enable_joint_limits=True,
            enable_joint_friction=True,
            articulation_constraint_max=rows,
        )
    return SolverDrake(model, config=drake_params)

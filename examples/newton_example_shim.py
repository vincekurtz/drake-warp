"""Run a Newton example with DrakeWarp, MuJoCo, or Kamino.

Run from the repository root with:
    uv run --extra examples python examples/newton_example_shim.py \\
        basic_pendulum [--solver {drake,mujoco,kamino}] [example options]
    uv run --extra examples python examples/newton_example_shim.py --list

The shim substitutes the selected solver when an example constructs a rigid-body
solver. When available, DrakeWarp uses the example's MuJoCo model settings.
The rigid-body solver receives only the rigid part of the model in examples
that use MuJoCo alongside a particle solver.

DrakeWarp and MuJoCo use Newton collision detection with the same capacity.
An example with an explicit collision pipeline supplies its own contacts.
Otherwise the shim creates a default pipeline and calls it before each step.
"""

import argparse
import sys

import newton
import newton.examples
import newton.solvers

from drake_warp import SolverDrake


class NewtonContacts:
    """Newton collision detection shared by the shimmed solvers.

    Examples written for MuJoCo's internal collision detection never call
    ``CollisionPipeline.collide`` themselves. With ``collide=True`` the solver
    runs a default ``newton.CollisionPipeline`` in ``step`` instead, writing
    into the example's ``contacts`` if it passed one, else into its own.
    """

    def _init_contacts(self, model, collide: bool) -> None:
        self.pipeline = newton.CollisionPipeline(model) if collide else None
        self.own_contacts = self.pipeline.contacts() if collide else None
        # The contacts of the most recent step, for benchmark checks.
        self.last_contacts = None

    def _collide(self, state_in, contacts):
        if self.pipeline is not None:
            contacts = contacts if contacts is not None else self.own_contacts
            self.pipeline.collide(state_in, contacts)
        self.last_contacts = contacts
        return contacts

    def get_max_contact_count(self):
        # Examples written for MuJoCo size their collision pipeline with this.
        # None selects the CollisionPipeline default for every solver.
        return None


class RigidModelView:
    """A model that hides its particles from DrakeWarp.

    When DrakeWarp replaces MuJoCo in a coupled example, the particle solver
    owns the particle state. All other model fields read through to the
    underlying model.
    """

    particle_count = 0

    def __init__(self, model):
        self._model = model

    def __getattr__(self, name):
        return getattr(self._model, name)


class ExampleSolverDrake(NewtonContacts, SolverDrake):
    def __init__(self, model, collide=False, ignore_particles=False):
        if ignore_particles and model.particle_count:
            super().__init__(RigidModelView(model))
        else:
            super().__init__(model)
        self._init_contacts(model, collide)

    def step(self, state_in, state_out, control, contacts, dt, **kwargs):
        contacts = self._collide(state_in, contacts)
        super().step(state_in, state_out, control, contacts, dt, **kwargs)


# SolverMuJoCo options that size its contact and constraint buffers for
# MuJoCo's own collision detection. Without them, MuJoCo sizes the buffers
# from Newton's contact budget and so accepts every Newton contact.
_MUJOCO_CONTACT_SIZING = ("nconmax", "njmax", "use_mujoco_contacts")


class ExampleSolverMuJoCo(NewtonContacts, newton.solvers.SolverMuJoCo):
    def __init__(self, model, *args, collide=False, **kwargs):
        for key in _MUJOCO_CONTACT_SIZING:
            kwargs.pop(key, None)
        super().__init__(model, *args, use_mujoco_contacts=False, **kwargs)
        self._init_contacts(model, collide)
        # MuJoCo needs a Contacts object even for an example that steps with
        # contacts=None, where DrakeWarp sees no contacts.
        self._no_contacts = newton.Contacts(0, 0, device=model.device)

    def step(self, state_in, state_out, control, contacts, dt, **kwargs):
        contacts = self._collide(state_in, contacts)
        if contacts is None:
            contacts = self._no_contacts
        super().step(state_in, state_out, control, contacts, dt, **kwargs)


SOLVERS = {
    "drake": ExampleSolverDrake,
    "mujoco": ExampleSolverMuJoCo,
    "kamino": newton.solvers.SolverKamino,
}
# Example `--solver` choice to select for each solver. "drake" maps to "mujoco"
# because the MuJoCo setup is the closest to a drop-in replacement.
EXAMPLE_CHOICE = {"drake": "mujoco", "mujoco": "mujoco", "kamino": "kamino"}
REPLACED_SOLVERS = (
    "SolverFeatherstone",
    "SolverKamino",
    "SolverMuJoCo",
    "SolverSemiImplicit",
    "SolverXPBD",
)


def replace_solver(name: str, solver_cls: type) -> None:
    """Make ``newton.solvers.<name>(model, ...)`` construct ``solver_cls``.

    The replacement subclasses the original so static helpers such as
    ``register_custom_attributes`` and ``Config`` remain available.
    """
    original = getattr(newton.solvers, name)

    class Replacement(original):
        def __new__(cls, model, *args, **kwargs):
            # An example that builds SolverMuJoCo with its default
            # use_mujoco_contacts=True expects the solver to collide.
            own = name == "SolverMuJoCo"
            collide = own and kwargs.get("use_mujoco_contacts", True)
            if solver_cls is ExampleSolverDrake:
                return solver_cls(model, collide=collide, ignore_particles=own)
            if solver_cls is ExampleSolverMuJoCo:
                # Keep the example's MuJoCo solver options, but not another
                # solver's options, which SolverMuJoCo does not accept.
                if not own:
                    args, kwargs = (), {}
                return solver_cls(model, *args, collide=collide, **kwargs)
            return solver_cls(model)

    setattr(newton.solvers, name, Replacement)


def install(solver: str) -> None:
    """Route the rigid-body solvers and example ``--solver`` defaults.

    Args:
        solver: A key of ``SOLVERS``.
    """
    solver_cls = SOLVERS[solver]
    for name in REPLACED_SOLVERS:
        if getattr(newton.solvers, name) is not solver_cls:
            replace_solver(name, solver_cls)

    example_init = newton.examples.init

    def init(example_parser=None):
        choice = EXAMPLE_CHOICE[solver]
        for action in getattr(example_parser, "_actions", ()):
            if "--solver" in action.option_strings and choice in (
                action.choices or ()
            ):
                action.default = choice
        return example_init(example_parser)

    newton.examples.init = init


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--solver", choices=SOLVERS, default="drake")
    args, example_argv = parser.parse_known_args()

    if args.solver == "drake" and example_argv[:1] == ["diffsim_ball"]:
        # Newton's example builds a particle solver. Keep its display model
        # intact and use the dedicated rigid-sphere adapter for dynamics.
        from examples.trajopt import bounce

        sys.argv = [sys.argv[0], *example_argv[1:]]
        bounce.main()
        return

    install(args.solver)
    sys.argv = [sys.argv[0], *example_argv]
    newton.examples.main()


if __name__ == "__main__":
    main()

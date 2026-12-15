"""The `Constraint` contract, independent of what any constraint computes.

`constraints/base.py` states the contract. Checked here:

  * every registered constraint implements the ABC, and an incomplete
    subclass cannot be instantiated;
  * `field` is a unique valid identifier and `Data` is a `wp.struct`, since
    the payload struct is assembled from those two facts;
  * the payload has one member per registered constraint, named by its
    `field`, holding that constraint's own data;
  * a constraint the model does not have is absent from the payload, so a
    model with no couplers compiles kernels with no coupler code;
  * `DIAGONAL` implies `WIDTH == 1`, and a clique declares the accessors the
    generated paths call.

The math the contract promises (the gradient ∇ℓ is the derivative of the cost ℓ,
and H the derivative of ∇ℓ) is checked by `test_drake_math.py`.
"""

from __future__ import annotations

import unittest

import fixtures
from drake_warp import SolverDrake
from drake_warp.constraints.base import (
    BodyPairConstraint,
    Constraint,
    make_payload_struct,
)
from drake_warp.constraints.contact.constraint import ContactConstraint
from drake_warp.constraints.dof.bam import BamDrive
from drake_warp.constraints.dof.base import CliqueConstraint, DofConstraint
from drake_warp.constraints.dof.couplers import MimicCoupler
from drake_warp.constraints.dof.drives import JointDrive
from drake_warp.constraints.dof.friction import JointFriction
from drake_warp.constraints.dof.limits import JointLimit
from drake_warp.constraints.dof.springs import JointSpring
from drake_warp.constraints.dof.tendons import TendonDrive
from drake_warp.params import DrakeParams
from unittest_utils import add_function_test, get_test_devices


class TestDrakeConstraintContract(unittest.TestCase):
    """See the module docstring."""


PARAMS = DrakeParams(max_rigid_contacts=16)

# Every constraint type DrakeWarp ships, whether or not a given model has one.
ALL_TYPES = (
    BamDrive,
    JointDrive,
    JointLimit,
    JointFriction,
    JointSpring,
    MimicCoupler,
    TendonDrive,
    ContactConstraint,
)


def _is_wp_struct(obj) -> bool:
    """Whether `obj` came out of the `@wp.struct` decorator.

    Duck-typed on the `vars` mapping every Warp struct carries, since the class
    itself lives in the private `warp._src.codegen`.
    """
    return isinstance(getattr(obj, "vars", None), dict)


def _declared(struct) -> set[str]:
    """The member names a `wp.struct` declares.

    Warp adds a private `_<name>_grad` companion per array member; those are not
    part of the declaration and are filtered out.
    """
    return {name for name in struct.vars if not name.startswith("_")}


def _seated(instance) -> set[str]:
    """The member names assigned a non-`None` value on a struct instance.

    Warp pre-populates every declared member with `None`, so presence in
    `vars()` alone proves nothing. Comparing against `_declared` catches a
    constraint that declares a buffer without seating it, which reaches a
    kernel as a null pointer.
    """
    return {
        name
        for name, value in vars(instance).items()
        if not name.startswith("_") and value is not None
    }


# --- the declarations every constraint type makes about itself ---------------


def test_every_constraint_type_implements_the_abc(test, _device):
    """Every shipped constraint type subclasses `Constraint`."""
    for cls in ALL_TYPES:
        assert issubclass(cls, Constraint), (
            f"{cls.__name__} must implement Constraint"
        )


def test_every_constraint_type_declares_a_field_and_a_struct(test, _device):
    """Every type declares an identifier `field` and a `wp.struct` `Data`."""
    for cls in ALL_TYPES:
        assert isinstance(cls.field, str) and cls.field.isidentifier(), (
            f"{cls.__name__}.field must be a valid identifier -- it is written "
            "literally in that module's own Warp functions"
        )
        assert _is_wp_struct(cls.Data), (
            f"{cls.__name__}.Data must be a wp.struct"
        )


def test_fields_are_unique_across_the_shipped_types(test, _device):
    """No two shipped types share a payload `field`."""
    fields = [cls.field for cls in ALL_TYPES]
    assert len(set(fields)) == len(fields), f"duplicate payload field: {fields}"


def test_the_families_partition_the_shipped_types(test, _device):
    """Each type is in exactly one family and the families keep their shapes."""
    for cls in ALL_TYPES:
        dof = issubclass(cls, DofConstraint)
        body = issubclass(cls, BodyPairConstraint)
        assert dof != body, f"{cls.__name__} must be in exactly one family"

    for cls in ALL_TYPES:
        if not issubclass(cls, DofConstraint):
            continue
        assert int(cls.WIDTH) >= 1
        if cls.DIAGONAL:
            # Row k is DOF k with coefficient 1, which only means anything at
            # width 1.
            assert int(cls.WIDTH) == 1, (
                f"{cls.__name__} is diagonal but WIDTH > 1"
            )
        else:
            assert issubclass(cls, CliqueConstraint)
            for accessor in ("make_clique_dof", "make_clique_coef"):
                assert hasattr(cls, accessor), (
                    f"{cls.__name__} is a clique constraint and must declare {accessor}"
                )


def test_an_incomplete_constraint_cannot_be_instantiated(test, _device):
    """`abstractmethod` enforces the contract on an incomplete subclass."""

    class Incomplete(DofConstraint):
        field = "incomplete"
        Data = JointLimit.Data

    try:
        Incomplete()
    except TypeError as exc:
        # Names the methods it is missing, so the failure is self-explaining.
        assert "abstract" in str(exc).lower()
    else:
        raise AssertionError(
            "an incomplete Constraint subclass must not instantiate"
        )


def test_two_constraints_cannot_claim_the_same_field(test, _device):
    """The payload assembler rejects two constraints with the same `field`.

    A duplicate member would give one constraint the other's data, so it must
    fail at assembly rather than at codegen.
    """

    class Clashing(JointLimit):
        pass

    assert Clashing.field == JointLimit.field
    try:
        make_payload_struct(
            [JointLimit.__new__(JointLimit), Clashing.__new__(Clashing)]
        )
    except ValueError as exc:
        assert "field" in str(exc) and JointLimit.field in str(exc)
    else:
        raise AssertionError("a duplicate payload field must raise")


# --- what the set builds out of those declarations ---------------------------


def test_the_payload_has_one_member_per_registered_constraint(test, device):
    """The payload has exactly one member per registered constraint."""
    solver = SolverDrake(
        fixtures.mimic_gripper(device=device).newton_model, config=PARAMS
    )
    constraints = solver.convex_solve.constraints

    registered = constraints.constraints
    assert registered, "the gripper fixture has DOF constraints"

    members = _seated(constraints.payload)
    for c in registered:
        assert c.field in members, f"{c.field} missing from the payload"
        # The member holds that constraint's own data, with every declared
        # member seated.
        assert _seated(getattr(constraints.payload, c.field)) == _declared(
            c.Data
        )

    # A member with no constraint behind it would be a kernel argument nothing
    # writes.
    assert members == {c.field for c in registered}


def test_registered_constraints_all_have_rows(test, device):
    """Every registered constraint contributes at least one row."""
    solver = SolverDrake(
        fixtures.mimic_gripper(device=device).newton_model, config=PARAMS
    )
    for c in solver.convex_solve.constraints.constraints:
        assert c.rows() > 0, f"{c.field} is registered but contributes no rows"


def test_a_constraint_the_model_lacks_is_absent_from_the_payload(test, device):
    """A constraint the model lacks is absent from the payload, not empty.

    This lets the generated kernels specialize: a model with no couplers
    compiles an assembly with no coupler code.
    """
    with_mimic = SolverDrake(
        fixtures.mimic_gripper(mimic=True, device=device).newton_model,
        config=PARAMS,
    ).convex_solve.constraints
    without = SolverDrake(
        fixtures.mimic_gripper(mimic=False, device=device).newton_model,
        config=PARAMS,
    ).convex_solve.constraints

    assert "couplers" in _seated(with_mimic.payload)
    assert "couplers" not in _declared(without.Payload)
    assert without.clique_rows == 0
    # The two models therefore do not share a payload type.
    assert with_mimic.Payload is not without.Payload


def test_the_hessian_payload_carries_only_clique_constraints(test, device):
    """The Hessian assemblies receive a payload of clique constraints only."""
    constraints = SolverDrake(
        fixtures.mimic_gripper(device=device).newton_model, config=PARAMS
    ).convex_solve.constraints

    assert _seated(constraints.clique_payload) == {
        c.field for c in constraints.clique
    }
    for c in constraints.clique:
        assert not c.DIAGONAL


def test_the_set_looks_constraints_up_by_field(test, device):
    """The set looks constraints up by `field`, else raises `KeyError`."""
    constraints = SolverDrake(
        fixtures.mimic_gripper(device=device).newton_model, config=PARAMS
    ).convex_solve.constraints

    for c in constraints.constraints:
        assert constraints[c.field] is c

    try:
        constraints["not_a_constraint"]
    except KeyError as exc:
        assert "registered" in str(
            exc
        )  # The message names the registered fields.
    else:
        raise AssertionError("an unknown field must raise")


# --- contact satisfies the same host lifecycle -------------------------------


def test_contact_declares_the_same_things_as_a_dof_constraint(test, device):
    """Contact declares `field`, `Data` and rows like a DOF constraint."""
    solver = SolverDrake(
        fixtures.mimic_gripper(device=device).newton_model, config=PARAMS
    )
    contact = solver.contact

    assert isinstance(contact, Constraint)
    assert contact.field == "contact"
    assert _is_wp_struct(contact.Data)
    # P is decided by the patch table at construction, not by this step's
    # contacts, so it is available before any step has run.
    assert contact.rows() == contact.num_patches
    assert _seated(contact.data) == _declared(contact.Data)


devices = get_test_devices()

add_function_test(
    TestDrakeConstraintContract,
    "test_every_constraint_type_implements_the_abc",
    test_every_constraint_type_implements_the_abc,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_every_constraint_type_declares_a_field_and_a_struct",
    test_every_constraint_type_declares_a_field_and_a_struct,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_fields_are_unique_across_the_shipped_types",
    test_fields_are_unique_across_the_shipped_types,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_the_families_partition_the_shipped_types",
    test_the_families_partition_the_shipped_types,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_an_incomplete_constraint_cannot_be_instantiated",
    test_an_incomplete_constraint_cannot_be_instantiated,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_two_constraints_cannot_claim_the_same_field",
    test_two_constraints_cannot_claim_the_same_field,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_the_payload_has_one_member_per_registered_constraint",
    test_the_payload_has_one_member_per_registered_constraint,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_registered_constraints_all_have_rows",
    test_registered_constraints_all_have_rows,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_a_constraint_the_model_lacks_is_absent_from_the_payload",
    test_a_constraint_the_model_lacks_is_absent_from_the_payload,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_the_hessian_payload_carries_only_clique_constraints",
    test_the_hessian_payload_carries_only_clique_constraints,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_the_set_looks_constraints_up_by_field",
    test_the_set_looks_constraints_up_by_field,
    devices=devices,
)
add_function_test(
    TestDrakeConstraintContract,
    "test_contact_declares_the_same_things_as_a_dof_constraint",
    test_contact_declares_the_same_things_as_a_dof_constraint,
    devices=devices,
)


if __name__ == "__main__":
    unittest.main(verbosity=2)

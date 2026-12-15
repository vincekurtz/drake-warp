"""Warp internals the step recorder needs that have no public equivalent.

Every ``warp._src`` access the package needs is collected here, so that a
Warp release moving one of them breaks a single module.
"""

from contextlib import contextmanager

import warp as wp
from warp._src import context
from warp._src.types import type_scalar_type


def active_tape():
    """Return the tape that records launches, or `None`.

    `wp.Tape` exposes entering and leaving a scope but no query.
    """
    return context.runtime.tape if context.runtime is not None else None


@contextmanager
def use_tape(tape):
    """Make `tape` (or `None`) the recording tape for the scope.

    `wp.Tape.__enter__` refuses nesting, so suspending an outer tape or
    installing an inner one swaps the runtime field directly.
    """
    previous = active_tape()
    context.runtime.tape = tape
    try:
        yield
    finally:
        context.runtime.tape = previous


def struct_fields(value):
    """Return the field names of a Warp struct instance."""
    return tuple(value._cls.vars)


def new_struct(value):
    """Return an empty instance of the struct type of `value`."""
    return value._cls()


def is_float32_based(dtype):
    """Whether a scalar, vector, matrix, or transform dtype holds float32."""
    return type_scalar_type(dtype) == wp.float32

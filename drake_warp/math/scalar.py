"""Constant and differentiable scalar kernel inputs."""

from functools import cache

import warp as wp


@wp.struct
class ScalarInput:
    """A kernel scalar: `array[0]` if `array` is bound, else `constant`."""

    constant: wp.float32
    array: wp.array[wp.float32]


def scalar_input(value):
    """Bind a validated scalar without copying its optional device storage."""
    if isinstance(value, ScalarInput.instance_type):
        return value
    arg = ScalarInput()
    if isinstance(value, wp.array):
        arg.array = value
    else:
        arg.constant = float(value)
        # Tape backward expects every struct array field to be an array.
        arg.array = _unbound()
    return arg


@cache
def _unbound():
    return wp.array(dtype=wp.float32)


def scalar_requires_grad(arg):
    """Whether `arg` reads an array that receives gradients."""
    return arg.array.requires_grad


@wp.func
def scalar_value(arg: ScalarInput):
    if arg.array:
        return arg.array[0]
    return arg.constant

"""Kernels of `DrakeConvexSolve` that need no model specialization.

Kernels specialized on a block width or on the model's constraint set (the
line search, state reductions, Hessian and gradient assembly) are built by
`DrakeConvexSolve` itself. Body-pair constraints launch their own evaluation
kernels from `evaluate()`.
"""

from dataclasses import dataclass
from functools import cache

from drake_warp.constraints import pairs as _pairs
from drake_warp.solve import assembly as _assembly
from drake_warp.solve import linesearch as _ls


@dataclass(frozen=True)
class DrakeKernels:
    """Module-scope kernels launched by `DrakeConvexSolve`."""

    # body-pair family
    body_spatial_velocities: object
    advance_body_velocities: object
    accumulate_pair_hessian_dense: object
    pair_relative_velocities: object
    slot_spans: object
    # newton loop
    compute_scale: object
    init_newton_state: object
    update_active_conditional: object
    pack_pair_hessian_products: object
    gather_dense_matrix: object
    scatter_direction: object
    scatter_dense_hessian: object
    # line search
    ls_commit: object


@cache
def make_drake_kernel_table() -> DrakeKernels:
    """Return the shared table of kernels with no model specialization."""
    return DrakeKernels(
        body_spatial_velocities=_pairs.body_spatial_velocities,
        advance_body_velocities=_pairs.advance_body_velocities,
        accumulate_pair_hessian_dense=_pairs.accumulate_pair_hessian_dense,
        pair_relative_velocities=_pairs.pair_relative_velocities,
        slot_spans=_pairs.slot_spans,
        compute_scale=_assembly.compute_scale,
        init_newton_state=_assembly.init_newton_state,
        update_active_conditional=_assembly.update_active_conditional,
        pack_pair_hessian_products=_assembly.pack_pair_hessian_products,
        gather_dense_matrix=_assembly.gather_dense_matrix,
        scatter_direction=_assembly.scatter_direction,
        scatter_dense_hessian=_assembly.scatter_dense_hessian,
        ls_commit=_ls.ls_commit,
    )


__all__ = ["DrakeKernels", "make_drake_kernel_table"]

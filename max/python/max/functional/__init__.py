# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

"""Provides the operations that compute on :class:`~max.tensor.Tensor` values.

The functions in this module compute on :class:`~max.tensor.Tensor` values:
arithmetic, activations, reductions, shape changes, indexing, and the
collectives that move a tensor between devices. The module also defines the
functions that create tensors, such as :func:`full`, and :func:`lazy`, which
defers running the ops called in a block.

Tensor operators call these functions. ``a + b`` calls :func:`add`, and
``a @ b`` calls :func:`matmul`.

Import the module as ``F``, create a tensor, and pass it to an op:

.. code-block:: python

    from max import functional as F
    from max.tensor import Tensor

    x = Tensor([[1.0, -2.0], [3.0, -4.0]])
    y = F.relu(F.matmul(x, x))
    # y is [[0.0, 6.0], [0.0, 10.0]].

.. invisible-code-block: python

    import numpy as np
    from max.dtype import DType

    np.testing.assert_allclose(
        F.cast(y, DType.float32).to_numpy(), [[0.0, 6.0], [0.0, 10.0]]
    )

Ops that create a tensor, such as :func:`full` and :func:`ones`, take
``device`` and ``dtype`` arguments. Without them, the tensor goes on the
device that :func:`~max.tensor.default_device` sets, or else on an
accelerator when one is available, or else on the CPU. Its dtype is the one
that :func:`~max.tensor.default_dtype` sets, or else ``bfloat16`` on an
accelerator and ``float32`` on the CPU.
"""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from max._mlir_context import MLIRThreadPoolExecutor
from max.driver import Device
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType, Type, ops
from max.graph._api_boundary import (
    register_api_boundaries as _register_api_boundaries,
)
from max.tensor.realization_context import (
    ensure_context,
    in_graph_context,
    lazy,
)
from max.tensor.tensor import Tensor

from .collective_ops import (
    all_to_all,
    allgather,
    allgather_gated_residual_rms_norm,
    allgather_rms_norm,
    allreduce_post_norm_residual_rms_norm,
    allreduce_rms_norm,
    allreduce_rms_norm_exit_concat,
    allreduce_sum,
    distributed_broadcast,
    reduce_scatter,
    reduce_scatter_rms_norm,
    transfer_to,
)
from .creation_ops import (
    arange,
    constant,
    constant_external,
    full,
    full_like,
    gaussian,
    gaussian_like,
    hann_window,
    normal,
    normal_like,
    ones,
    ones_like,
    range,
    shape_to_tensor,
    uniform,
    uniform_like,
    zeros,
    zeros_like,
)
from .dispatch import _op, call_on_mesh
from .einsum import einsum
from .print import print
from .spmd_ops import (
    abs,
    acos,
    add,
    argmax,
    argmin,
    argsort,
    as_interleaved_complex,
    atanh,
    avg_pool2d,
    band_part,
    bottom_k,
    broadcast_to,
    buffer_store,
    buffer_store_slice,
    cast,
    ceil,
    chunk,
    clamp,
    clip,
    complex_mul,
    concat,
    cond,
    conv2d,
    conv2d_transpose,
    conv3d,
    cos,
    cumsum,
    dequantize,
    div,
    elementwise_max,
    elementwise_min,
    equal,
    erf,
    exp,
    flatten,
    floor,
    floor_div,
    fold,
    functional,
    gather,
    gather_nd,
    gelu,
    greater,
    greater_equal,
    group_norm,
    irfft,
    is_inf,
    is_nan,
    layer_norm,
    log,
    log1p,
    logical_and,
    logical_not,
    logical_or,
    logical_xor,
    logsoftmax,
    masked_scatter,
    matmul,
    max,
    max_pool2d,
    mean,
    min,
    mod,
    mul,
    negate,
    non_maximum_suppression,
    nonzero,
    not_equal,
    outer,
    pad,
    permute,
    pow,
    prod,
    qmatmul,
    rebind,
    relu,
    repeat_interleave,
    reshape,
    resize,
    resize_bicubic,
    resize_linear,
    resize_nearest,
    rms_norm,
    roi_align,
    round,
    rsqrt,
    scatter_add,
    scatter_max,
    scatter_min,
    scatter_mul,
    scatter_nd,
    scatter_nd_add,
    scatter_nd_max,
    scatter_nd_min,
    scatter_nd_mul,
    side_stream,
    sigmoid,
    silu,
    sin,
    slice_tensor,
    softmax,
    split,
    sqrt,
    squeeze,
    stack,
    sub,
    sum,
    tanh,
    tile,
    top_k,
    transpose,
    trunc,
    unsqueeze,
    vocab_shard_lookup,
    where,
    while_loop,
)

# Per-element scatter (not the collective scatter); shadows the collective one here.
from .spmd_ops import scatter as scatter

__all__ = [
    "abs",
    "acos",
    "add",
    "all_to_all",
    "allgather",
    "allgather_gated_residual_rms_norm",
    "allgather_rms_norm",
    "allreduce_post_norm_residual_rms_norm",
    "allreduce_rms_norm",
    "allreduce_rms_norm_exit_concat",
    "allreduce_sum",
    "arange",
    "argmax",
    "argmin",
    "argsort",
    "as_interleaved_complex",
    "atanh",
    "avg_pool2d",
    "band_part",
    "bottom_k",
    "broadcast_to",
    "buffer_store",
    "buffer_store_slice",
    "call_on_mesh",
    "cast",
    "ceil",
    "chunk",
    "clamp",
    "clip",
    "complex_mul",
    "concat",
    "cond",
    "constant",
    "constant_external",
    "conv2d",
    "conv2d_transpose",
    "conv3d",
    "cos",
    "cumsum",
    "custom",
    "dequantize",
    "distributed_broadcast",
    "div",
    "einsum",
    "elementwise_max",
    "elementwise_min",
    "ensure_context",
    "equal",
    "erf",
    "exp",
    "flatten",
    "floor",
    "floor_div",
    "fold",
    "full",
    "full_like",
    "functional",
    "gather",
    "gather_nd",
    "gaussian",
    "gaussian_like",
    "gelu",
    "greater",
    "greater_equal",
    "group_norm",
    "hann_window",
    "in_graph_context",
    "inplace_custom",
    "irfft",
    "is_inf",
    "is_nan",
    "layer_norm",
    "lazy",
    "log",
    "log1p",
    "logical_and",
    "logical_not",
    "logical_or",
    "logical_xor",
    "logsoftmax",
    "masked_scatter",
    "matmul",
    "max",
    "max_pool2d",
    "mean",
    "min",
    "mod",
    "mul",
    "negate",
    "non_maximum_suppression",
    "nonzero",
    "normal",
    "normal_like",
    "not_equal",
    "ones",
    "ones_like",
    "outer",
    "pad",
    "permute",
    "pow",
    "print",
    "prod",
    "qmatmul",
    "range",
    "rebind",
    "reduce_scatter",
    "reduce_scatter_rms_norm",
    "relu",
    "repeat_interleave",
    "reshape",
    "resize",
    "resize_bicubic",
    "resize_linear",
    "resize_nearest",
    "rms_norm",
    "roi_align",
    "round",
    "rsqrt",
    "scatter",
    "scatter_add",
    "scatter_max",
    "scatter_min",
    "scatter_mul",
    "scatter_nd",
    "scatter_nd_add",
    "scatter_nd_max",
    "scatter_nd_min",
    "scatter_nd_mul",
    "shape_to_tensor",
    "side_stream",
    "sigmoid",
    "silu",
    "sin",
    "slice_tensor",
    "softmax",
    "split",
    "sqrt",
    "squeeze",
    "stack",
    "sub",
    "sum",
    "tanh",
    "tile",
    "top_k",
    "transfer_to",
    "transpose",
    "trunc",
    "uniform",
    "uniform_like",
    "unsqueeze",
    "vocab_shard_lookup",
    "where",
    "while_loop",
    "zeros",
    "zeros_like",
]

_Result = TypeVar("_Result")


def _in_running_loop() -> bool:
    """Returns ``True`` when called inside a running asyncio event loop."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return False
    return True


def _run(coro: Coroutine[Any, Any, _Result]) -> _Result:
    """Runs ``coro`` synchronously, even from inside an event loop.

    Outside an event loop, uses ``asyncio.run``. Inside one (for
    example in Jupyter), runs the coroutine on a worker thread.
    """
    if not _in_running_loop():
        return asyncio.run(coro)

    loop = asyncio.new_event_loop()
    with MLIRThreadPoolExecutor() as pool:
        fut = pool.submit(loop.run_until_complete, coro)
    return fut.result()


def _load_custom_extensions(
    custom_extensions: str | Path | Sequence[str | Path] | None,
) -> None:
    """Loads custom-kernel extensions into the current graph."""
    if custom_extensions is None:
        return
    graph = Graph.current
    if isinstance(custom_extensions, (str, Path)):
        custom_extensions = [custom_extensions]
    paths = [Path(p) for p in custom_extensions]
    graph._import_kernels(paths)


@_op
def custom(
    name: str,
    device: Device | DeviceRef,
    values: Sequence[Any],
    out_types: Sequence[Type[Any]],
    parameters: Mapping[str, bool | int | float | str | DType] | None = None,
    custom_extensions: str | Path | Sequence[str | Path] | None = None,
) -> list[Tensor]:
    """Calls a Mojo kernel from Python and returns its outputs as tensors.

    Loads the kernels in ``custom_extensions``, if any, then adds a call to
    the kernel registered as ``name``. As MAX adds the call, it checks the
    call's inputs, ``out_types``, and ``parameters`` against that kernel's
    signature. The call follows the same context rules as every other op in
    this module: outside any context it runs before ``custom()`` returns.
    ``custom()`` takes the output types with each call. For an op whose
    inputs and outputs you declare once, see
    :mod:`max.functional.custom_op`, and for a complete kernel and its
    Python call, see `Build custom ops for GPUs
    </develop/build-custom-ops>`_.

    Args:
        name: The name given to ``@extensibility.register`` in the kernel's
            Mojo source.
        device: The device to run the op on.
        values: The op's inputs, in the order the kernel takes them.
        out_types: The type of each output, such as ``[x.type]`` for one
            output shaped like the tensor ``x``.
        parameters: Compile-time parameters for the kernel, by name.
            Defaults to ``None``, which passes none.
        custom_extensions: A path, or a sequence of paths, to the Mojo
            kernels to load before the call: ``.mojo`` sources, a source
            package directory, or ``.mojoc`` archives. Defaults to ``None``,
            which loads nothing.

    Returns:
        One tensor per entry of ``out_types``, in the same order.

    Raises:
        TypeError: If a value in ``values`` is a
            :class:`~max.graph.BufferValue` or an opaque value, which only an
            in-place op takes. Call :func:`inplace_custom` for that op.
        KernelRegistrationError: If no kernel is registered as ``name``, or
            the call doesn't match the kernel's signature.
    """
    with ensure_context():
        _load_custom_extensions(custom_extensions)
        return [
            Tensor.from_graph_value(v)
            for v in ops.custom(
                name=name,
                device=device,
                values=values,
                out_types=out_types,
                parameters=parameters,
            )
        ]


@_op
def inplace_custom(
    name: str,
    device: Device | DeviceRef,
    values: Sequence[Any],
    out_types: Sequence[Type[Any]] | None = None,
    parameters: Mapping[str, bool | int | float | str | DType] | None = None,
    custom_extensions: str | Path | Sequence[str | Path] | None = None,
) -> list[Tensor]:
    """Runs a custom Mojo op that writes to one or more of its inputs.

    Takes the same arguments as :func:`custom`, for a kernel that writes
    its results into one or more of its input buffers.

    Args:
        name: The name given to ``@extensibility.register`` in the kernel's
            Mojo source.
        device: The device to run the op on.
        values: The op's inputs, in the order the kernel takes them. The
            kernel writes to one or more of them.
        out_types: The type of each output the op returns. Defaults to
            ``None``, for an op that returns nothing.
        parameters: Compile-time parameters for the kernel, by name.
            Defaults to ``None``, which passes none.
        custom_extensions: A path, or a sequence of paths, to the Mojo
            kernels to load before the call. Defaults to ``None``, which
            loads nothing.

    Returns:
        One tensor per entry of ``out_types``, or an empty list when the op
        returns nothing.

    Raises:
        TypeError: If no value in ``values`` is a
            :class:`~max.graph.BufferValue` or an opaque value for the kernel
            to write to.
        KernelRegistrationError: If no kernel is registered as ``name``, or
            the call doesn't match the kernel's signature.
    """
    with ensure_context():
        _load_custom_extensions(custom_extensions)
        result = ops.inplace_custom(
            name=name,
            device=device,
            values=values,
            out_types=out_types,
            parameters=parameters,
        )
        return [Tensor.from_graph_value(v) for v in result] if result else []


# Each op is where a caller's code ends and MAX's begins (see
# `max.graph._api_boundary`). An op wrapped from `max.graph.ops` keeps that
# module's name, hence the `max` prefix.
_register_api_boundaries(globals(), "max")

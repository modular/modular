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

"""Creation and random ops for distributed tensors.

``full``, ``ones``, ``zeros``, ``*_like``, ``uniform``, ``gaussian``.
"""

from __future__ import annotations

import builtins
import itertools
from collections.abc import Callable
from typing import Any

from max.driver import Device, DLPackArray
from max.dtype import DType
from max.graph import (
    DeviceRef,
    DimLike,
    Shape,
    ShapeLike,
    TensorType,
    TensorValue,
    TensorValueLike,
    ops,
)
from max.graph.ops.constant import NestedArray, Number
from max.tensor.realization_context import ensure_context
from max.tensor.sharding import (
    BufferLayout,
    DeviceMapping,
    DeviceMesh,
    Partial,
    Placement,
    Replicated,
    TensorLayout,
)
from max.tensor.sharding.action import PerShard
from max.tensor.sharding.mappings import as_device_mapping
from max.tensor.sharding.placements import local_shard_shape_from_global
from max.tensor.tensor import Tensor, defaults

from .collective_ops import transfer_to
from .dispatch import _op, call_on_mesh


def _normalized_device(
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None,
) -> DeviceMapping:
    """Coerce any device specification to a :class:`DeviceMapping`."""
    if device is None:
        _, device = defaults(None, None)
    return as_device_mapping(device)


def _device_from_like(like: Tensor) -> DeviceMapping:
    """Returns the placement a ``*_like`` factory should create on.

    A factory is asked for a value shaped like this one, so reading a live
    tensor's placement is the point here, unlike at a boundary.
    """
    return like.layout.mapping


def full(
    shape: ShapeLike,
    value: Number,
    *,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Returns a tensor of the given shape with every element set to one value.

    Pass a :class:`~max.tensor.sharding.DeviceMapping` as ``device`` to
    create a distributed tensor. Each device then holds the shard that the
    mapping's placements give it. Create a ``2x3`` tensor of sevens on the
    CPU:

    .. code-block:: python

        from max import functional as F
        from max.driver import CPU
        from max.dtype import DType

        x = F.full([2, 3], 7.0, dtype=DType.float32, device=CPU())
        # x is [[7.0, 7.0, 7.0], [7.0, 7.0, 7.0]].

    .. invisible-code-block: python

        import numpy as np

        np.testing.assert_allclose(x.to_numpy(), np.full((2, 3), 7.0))

    Args:
        shape: The shape of the resulting tensor.
        value: The fill value.
        dtype: The data type of the tensor. Defaults to the dtype that
            :func:`~max.tensor.default_dtype` sets, or else ``float32`` on
            CPU or ``bfloat16`` on accelerators.
        device: A single device, or a
            :class:`~max.tensor.sharding.DeviceMapping` for a distributed
            tensor. Defaults to the device that
            :func:`~max.tensor.default_device` sets, or else an
            accelerator if one is available, or else the CPU.

    Returns:
        A tensor of the requested shape, dtype, and placement with
        every element set to ``value``.
    """
    mapping = _normalized_device(device)
    resolved_dtype, _ = defaults(dtype, mapping.mesh.devices[0])
    if mapping.mesh.num_devices > 1:
        # Build copies, then place them: for a partial sum, ``.to`` keeps
        # one copy and zeros the others.
        copies = DeviceMapping(
            mapping.mesh,
            tuple(
                Replicated() if isinstance(p, Partial) else p
                for p in mapping.placements
            ),
        )
        local_shapes = local_shard_shape_from_global(
            Shape(shape), copies.mesh, copies.placements
        )
        return call_on_mesh(
            lambda local_shape: full(local_shape, value, dtype=resolved_dtype),
            copies.mesh,
            out_specs=copies,
        )(PerShard(local_shapes)).to(mapping)
    device_ref = DeviceRef.from_device(mapping.mesh.devices[0])
    with ensure_context():
        constant = ops.constant(value, resolved_dtype, device_ref)
        shape = Shape(shape)
        # A rank-0 constant already has the requested shape, so it needs no
        # broadcast op.
        return Tensor.from_shard_values(
            [ops.broadcast_to(constant, shape) if shape else constant],
            mapping,
        )


def ones(
    shape: ShapeLike,
    *,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Returns a tensor of the given shape with every element set to ``1``.

    Calls :func:`full` with a fill value of ``1``.

    Args:
        shape: The shape of the resulting tensor.
        dtype: The data type of the tensor. Defaults to the dtype that
            :func:`~max.tensor.default_dtype` sets, or else ``float32`` on
            CPU or ``bfloat16`` on accelerators.
        device: A single device, or a
            :class:`~max.tensor.sharding.DeviceMapping` for a distributed
            tensor. Defaults to the device that
            :func:`~max.tensor.default_device` sets, or else an
            accelerator if one is available, or else the CPU.

    Returns:
        A tensor of the requested shape, dtype, and placement with every
        element set to ``1``.
    """
    return full(shape, 1, dtype=dtype, device=device)


def zeros(
    shape: ShapeLike,
    *,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Returns a tensor of the given shape with every element set to ``0``.

    Calls :func:`full` with a fill value of ``0``.

    Args:
        shape: The shape of the resulting tensor.
        dtype: The data type of the tensor. Defaults to the dtype that
            :func:`~max.tensor.default_dtype` sets, or else ``float32`` on
            CPU or ``bfloat16`` on accelerators.
        device: A single device, or a
            :class:`~max.tensor.sharding.DeviceMapping` for a distributed
            tensor. Defaults to the device that
            :func:`~max.tensor.default_device` sets, or else an
            accelerator if one is available, or else the CPU.

    Returns:
        A tensor of the requested shape, dtype, and placement with every
        element set to ``0``.
    """
    return full(shape, 0, dtype=dtype, device=device)


@_op
def full_like(like: Tensor, value: Number) -> Tensor:
    """Returns a tensor shaped and placed like ``like``, filled with one value.

    Args:
        like: The tensor whose shape, dtype, and placement are copied.
        value: The fill value.

    Returns:
        A tensor matching the shape, dtype, and placement of ``like``,
        with every element set to ``value``.
    """
    if like.is_distributed:
        # Each device takes its own shard's shape, which the global shape
        # does not give for an Unknown placement.
        mapping = _device_from_like(like)
        copies = DeviceMapping(
            mapping.mesh,
            tuple(
                Replicated() if isinstance(p, Partial) else p
                for p in mapping.placements
            ),
        )
        return call_on_mesh(
            lambda shard: full_like(shard, value), like.mesh, out_specs=copies
        )(like).to(mapping)
    return full(
        like.shape, value, dtype=like.dtype, device=_device_from_like(like)
    )


def ones_like(like: Tensor) -> Tensor:
    """Returns a tensor shaped and placed like ``like``, filled with ``1``.

    Args:
        like: The tensor whose shape, dtype, and placement are copied.

    Returns:
        A tensor matching the shape, dtype, and placement of ``like``,
        with every element set to ``1``.
    """
    return full_like(like, 1)


def zeros_like(like: Tensor) -> Tensor:
    """Returns a tensor shaped and placed like ``like``, filled with ``0``.

    Args:
        like: The tensor whose shape, dtype, and placement are copied.

    Returns:
        A tensor matching the shape, dtype, and placement of ``like``,
        with every element set to ``0``.
    """
    return full_like(like, 0)


# Base-seed stride 100 = max devices per group; group = same Replicated axes.
_BASE_SEED_COUNTER = 0


def _next_base_seed() -> int:
    """Returns a fresh base seed and advances the counter by 100."""
    global _BASE_SEED_COUNTER
    val = _BASE_SEED_COUNTER
    _BASE_SEED_COUNTER += 100
    return val


def _shard_group_ids(
    mesh_shape: tuple[int, ...],
    placements: tuple[Placement, ...],
) -> list[int]:
    """Assign a group ID to each device so devices that share data share a seed."""
    ndim = len(mesh_shape)
    ids = []
    for coords in itertools.product(*(builtins.range(s) for s in mesh_shape)):
        group_id = 0
        stride = 1
        for ax in reversed(builtins.range(ndim)):
            if placements[ax].localized_axis() is not None:
                group_id += coords[ax] * stride
                stride *= mesh_shape[ax]
        ids.append(group_id)
    return ids


def _distributed_random_op(
    op_fn: Callable[..., TensorValue],
    shape: ShapeLike,
    *,
    dtype: DType,
    device: DeviceMapping,
    **op_kwargs: Any,
) -> Tensor:
    """Shared body for distributed random sampling (``uniform``, ``gaussian``)."""
    with ensure_context():
        if device.mesh.num_devices == 1:
            tt = TensorType(
                dtype, shape, DeviceRef.from_device(device.mesh.devices[0])
            )
            return Tensor.from_graph_value(op_fn(tt, **op_kwargs))
        # Random ops support Replicated and any localizing placement; Partial is invalid.
        assert all(
            isinstance(p, Replicated) or p.localized_axis() is not None
            for p in device.placements
        )
        group_ids = _shard_group_ids(device.mesh.mesh_shape, device.placements)
        base = _next_base_seed()

        def sample(local_shape: Shape, seed: int) -> Tensor:
            ops.random.set_seed(seed)
            return _distributed_random_op(
                op_fn,
                local_shape,
                dtype=dtype,
                device=_normalized_device(None),
                **op_kwargs,
            )

        local_shapes = local_shard_shape_from_global(
            Shape(shape), device.mesh, device.placements
        )
        result = call_on_mesh(sample, device.mesh, out_specs=device)(
            PerShard(local_shapes),
            PerShard(base + group_id for group_id in group_ids),
        )
        ops.random.set_seed(base + builtins.max(group_ids) + 1)
        return result


def uniform(
    shape: ShapeLike = (),
    range: tuple[float, float] = (0, 1),
    *,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Samples values uniformly from the half-open interval ``[range[0], range[1])``.

    Values satisfy ``range[0] <= x < range[1]``. When ``device`` is a
    :class:`~max.tensor.sharding.DeviceMapping`, each Sharded
    axis draws an independent stream while shards on Replicated axes
    draw identical values.

    .. code-block:: python

        from max import functional as F

        result = F.uniform((2, 3), range=(0.0, 1.0))
        # result is a (2, 3) tensor sampled uniformly from [0.0, 1.0).

    Args:
        shape: The shape of the resulting tensor.
        range: A ``(low, high)`` pair giving the half-open interval to
            sample from. Defaults to ``(0, 1)``.
        dtype: The data type of the tensor. Defaults to the dtype that
            :func:`~max.tensor.default_dtype` sets, or else ``float32`` on
            CPU or ``bfloat16`` on accelerators.
        device: A single device, or a
            :class:`~max.tensor.sharding.DeviceMapping` for a distributed
            tensor. Defaults to the device that
            :func:`~max.tensor.default_device` sets, or else an
            accelerator if one is available, or else the CPU.

    Returns:
        A ``Tensor`` of the requested shape, dtype, and placement with
        values sampled uniformly from ``[range[0], range[1])``.
    """
    mapping = _normalized_device(device)
    resolved_dtype, _ = defaults(dtype, mapping.mesh.devices[0])
    return _distributed_random_op(
        ops.random.uniform,
        shape,
        dtype=resolved_dtype,
        device=mapping,
        range=range,
    )


def gaussian(
    shape: ShapeLike = (),
    mean: float = 0.0,
    std: float = 1.0,
    *,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Samples values from a Gaussian (normal) distribution with the given mean and standard deviation.

    When ``device`` is a
    :class:`~max.tensor.sharding.DeviceMapping`, each Sharded
    axis draws an independent stream while shards on Replicated axes
    draw identical values.

    .. code-block:: python

        from max import functional as F

        result = F.gaussian((2, 3), mean=0.0, std=1.0)
        # result is a (2, 3) tensor sampled from a standard normal distribution.

    Args:
        shape: The shape of the resulting tensor.
        mean: The mean of the distribution. Defaults to ``0.0``.
        std: The standard deviation of the distribution. Defaults to
            ``1.0``.
        dtype: The data type of the tensor. Defaults to the dtype that
            :func:`~max.tensor.default_dtype` sets, or else ``float32`` on
            CPU or ``bfloat16`` on accelerators.
        device: A single device, or a
            :class:`~max.tensor.sharding.DeviceMapping` for a distributed
            tensor. Defaults to the device that
            :func:`~max.tensor.default_device` sets, or else an
            accelerator if one is available, or else the CPU.

    Returns:
        A ``Tensor`` of the requested shape, dtype, and placement with
        values sampled from ``Normal(mean, std**2)``.
    """
    mapping = _normalized_device(device)
    resolved_dtype, _ = defaults(dtype, mapping.mesh.devices[0])
    return _distributed_random_op(
        ops.random.gaussian,
        shape,
        dtype=resolved_dtype,
        device=mapping,
        mean=mean,
        std=std,
    )


normal = gaussian


def uniform_like(
    like: Tensor,
    range: tuple[float, float] = (0, 1),
) -> Tensor:
    """Returns a tensor shaped and placed like ``like``, with uniform samples.

    Args:
        like: The tensor whose shape, dtype, and placement are copied.
        range: A ``(low, high)`` pair giving the half-open interval to
            sample from. Defaults to ``(0, 1)``.

    Returns:
        A tensor matching the shape, dtype, and placement of ``like``,
        with values sampled uniformly from ``[range[0], range[1])``.
    """
    return uniform(
        like.shape,
        range=range,
        device=_device_from_like(like),
        dtype=like.dtype,
    )


def gaussian_like(
    like: Tensor,
    mean: float = 0.0,
    std: float = 1.0,
) -> Tensor:
    """Returns a tensor shaped and placed like ``like``, with Gaussian samples.

    Args:
        like: The tensor whose shape, dtype, and placement are copied.
        mean: The mean of the distribution. Defaults to ``0.0``.
        std: The standard deviation of the distribution. Defaults to
            ``1.0``.

    Returns:
        A tensor matching the shape, dtype, and placement of ``like``,
        with values sampled from ``Normal(mean, std**2)``.
    """
    return gaussian(
        like.shape,
        mean=mean,
        std=std,
        device=_device_from_like(like),
        dtype=like.dtype,
    )


normal_like = gaussian_like


def hann_window(
    window_length: int,
    *,
    periodic: bool = True,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Computes a Hann window of a given length.

    For a symmetric window of ``N`` points with ``N > 1``, the value at index
    ``n`` is:

    .. code-block:: text

        w[n] = 0.5 * (1 - cos(2 * pi * n / (N - 1)))

    A window of length ``0`` is empty, and a window of length ``1`` is
    ``[1]``.

    A periodic window instead computes ``N + 1`` points and drops the last
    one, which makes it suitable for spectral analysis.

    .. code-block:: python

        from max import functional as F

        result = F.hann_window(4, periodic=True)
        # result holds [0.0, 0.5, 1.0, 0.5].

    Args:
        window_length: The number of points in the window.
        periodic: Whether to return a periodic window. When ``True``,
            computes a symmetric window of ``window_length + 1`` points and
            drops the last point, so that ``hann_window(L, periodic=True)``
            equals ``hann_window(L + 1, periodic=False)[:-1]``. Defaults to
            ``True``.
        dtype: The output tensor's data type. Defaults to ``float32`` on CPU
            or ``bfloat16`` on accelerators.
        device: A single device or a
            :class:`~max.tensor.sharding.DeviceMapping`.

    Returns:
        A 1-D ``Tensor`` of shape ``(window_length,)`` containing the
        window.

    Raises:
        ValueError: If ``window_length`` is negative.
        TypeError: If ``window_length`` isn't an integer.
    """
    mapping = _normalized_device(device)
    resolved_dtype, _ = defaults(dtype, mapping.mesh.devices[0])
    if mapping.mesh.num_devices > 1:
        return call_on_mesh(
            lambda: hann_window(
                window_length, periodic=periodic, dtype=resolved_dtype
            ),
            mapping.mesh,
            out_specs=DeviceMapping.replicated(mapping.mesh),
        )().to(mapping)
    device_ref = DeviceRef.from_device(mapping.mesh.devices[0])
    with ensure_context():
        return Tensor.from_shard_values(
            [
                ops.hann_window(
                    window_length,
                    device_ref,
                    periodic=periodic,
                    dtype=resolved_dtype,
                )
            ],
            mapping,
        )


@_op
def range(
    start: TensorValueLike,
    stop: TensorValueLike,
    step: TensorValueLike = 1,
    out_dim: DimLike | None = None,
    *,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Creates a sequence of evenly spaced values from ``start`` to ``stop``.

    The sequence begins at ``start`` and increments by ``step``, stopping
    before ``stop`` (the upper bound is exclusive).

    ``stop - start`` must be zero or have the same sign as ``step``.
    Currently, graph compilation fails when ``stop - start`` isn't evenly
    divisible by ``step``. For example, ``range(0, 5, 2)`` should produce
    three values, ``[0, 2, 4]``, but shape inference declares an output length
    of 2. The generated values therefore don't fit the declared output shape.

    .. code-block:: python

        from max.dtype import DType
        from max import functional as F

        result = F.range(0, 5, 1, dtype=DType.float32)
        # result holds [0.0, 1.0, 2.0, 3.0, 4.0].

    Args:
        start: The first value in the sequence. Must be a scalar value.
        stop: The exclusive upper bound. The sequence stops before this
            value. Must be a scalar value.
        step: The spacing between consecutive values. Must be non-zero.
            Defaults to ``1``.
        out_dim: The expected length of the output. Required when dynamic
            scalar tensor inputs prevent static length inference. When omitted,
            it's computed from scalar literals.
        dtype: The element type of the result tensor. Defaults to
            ``float32`` on CPU or ``bfloat16`` on accelerators.
        device: A single device or a
            :class:`~max.tensor.sharding.DeviceMapping`.

    Returns:
        A ``Tensor`` containing the generated sequence.

    Raises:
        ValueError: If ``out_dim`` is omitted for dynamic scalar inputs, if
            any input isn't scalar, or if any input isn't on the CPU.
        RuntimeError: If a statically known interval isn't evenly divisible
            by ``step``, causing the inferred output length to disagree with
            the number of generated values.
    """
    mapping = _normalized_device(device)
    resolved_dtype, _ = defaults(dtype, mapping.mesh.devices[0])
    if mapping.mesh.num_devices > 1:
        return call_on_mesh(
            lambda: range(start, stop, step, out_dim, dtype=resolved_dtype),
            mapping.mesh,
            out_specs=DeviceMapping.replicated(mapping.mesh),
        )().to(mapping)
    device_ref = DeviceRef.from_device(mapping.mesh.devices[0])
    with ensure_context():
        return Tensor.from_shard_values(
            [
                ops.range(
                    start,
                    stop,
                    step,
                    out_dim,
                    dtype=resolved_dtype,
                    device=device_ref,
                )
            ],
            mapping,
        )


# Backward-compat alias: callers use both F.arange and F.range.
arange = range


def shape_to_tensor(shape: ShapeLike) -> Tensor:
    """Converts a shape into a rank-1 ``int64`` tensor on the CPU.

    .. code-block:: python

        from max import functional as F
        from max.tensor import Tensor

        x = Tensor.ones((3, 4))
        num_tokens = F.shape_to_tensor(x.shape)[0]
        # num_tokens holds 3

    Args:
        shape: The shape to convert. Each dimension may be static or
            symbolic.

    Returns:
        A ``Tensor`` of shape ``[len(shape)]`` and dtype ``int64`` on the CPU
        whose elements are the dimension values of ``shape``.
    """
    with ensure_context():
        return Tensor.from_graph_value(ops.shape_to_tensor(shape))


@_op
def constant(
    value: DLPackArray | NestedArray | Number,
    dtype: DType | None = None,
    device: Device | DeviceMapping | DeviceMesh | DeviceRef | None = None,
) -> Tensor:
    """Creates a constant tensor from a Python literal or array-like value.

    For an array-like ``value``, the array's own dtype is preserved when
    ``dtype`` is :obj:`None`. For a Python scalar or sequence, ``dtype``
    defaults to ``float32`` on CPU or ``bfloat16`` on accelerators.

    .. code-block:: python

        from max.dtype import DType
        from max import functional as F

        result = F.constant([[1.0, 2.0], [3.0, 4.0]], DType.float32)
        # result holds [[1.0, 2.0], [3.0, 4.0]].

    .. caution::

        Loading a constant can lose precision. For example, loading
        ``16777217`` as a ``float32`` produces ``16777216.0``.

    Args:
        value: The value to embed. A Python scalar, a (nested) sequence of
            numbers, or an array-like object that supports DLPack, such as a
            NumPy array.
        dtype: The constant tensor's element type. For an array-like
            ``value``, defaults to the array's dtype. For a Python scalar or
            sequence, defaults to ``float32`` on CPU or ``bfloat16`` on
            accelerators.
        device: A single device or a
            :class:`~max.tensor.sharding.DeviceMapping` for
            distributed placement. Defaults to an accelerator if available,
            otherwise the CPU.

    Returns:
        A ``Tensor`` containing the constant, with the same shape as
        ``value``. A scalar ``value`` produces a rank-0 tensor.

    Raises:
        TypeError: If ``dtype`` is a sub-byte type.
        ValueError: If ``value`` is a nested sequence that isn't rectangular,
            if an integer in ``value`` is out of range for ``dtype``, or if
            ``dtype`` doesn't match the dtype of an array-like ``value``.
    """
    mapping = _normalized_device(device)
    mesh = mapping.mesh
    if isinstance(value, DLPackArray):
        resolved_dtype = dtype
    else:
        resolved_dtype, _ = defaults(dtype, mesh.devices[0])
    if mesh.num_devices > 1:
        # ``value`` is the global tensor: whole on every device, then
        # placed as ``mapping``.
        return call_on_mesh(
            lambda: constant(value, dtype=resolved_dtype),
            mesh,
            out_specs=DeviceMapping.replicated(mesh),
        )().to(mapping)
    device_ref = DeviceRef.from_device(mesh.devices[0])
    with ensure_context():
        return Tensor.from_shard_values(
            [ops.constant(value, resolved_dtype, device_ref)], mapping
        )


def constant_external(
    name: str,
    layout: TensorLayout,
    align: int | None = None,
    is_placeholder: bool = False,
) -> Tensor:
    """Creates a constant tensor from external (weight) data.

    External constants are loaded at compile time from the named
    weight rather than being inlined into the graph.

    Args:
        name: The external symbol name to load (typically a weight
            identifier).
        layout: The constant's dtype, shape and placement. It is recorded on
            the first device of the layout's mesh and transferred if the
            layout spans more.
        align: The alignment of the constant. If not provided,
            the default alignment for the dtype will be used.
        is_placeholder: When :obj:`True`, marks the constant as a placeholder
            whose name is resolved by the enclosing subgraph call's ``prefix``
            (see :func:`max.graph.ops.call`). Used to thread per-layer weights
            through a shared subgraph body under layer-relative names.

    Returns:
        A tensor on the requested placement initialized from the
        external data.

    Raises:
        TypeError: If ``layout`` is a
            :class:`~max.tensor.sharding.BufferLayout`, which a
            constant can never be.
    """
    # A constant is never a buffer, so a mutable layout is a category error.
    if isinstance(layout, BufferLayout):
        raise TypeError(
            "constant_external: a constant cannot be a buffer, so it needs "
            f"a TensorLayout, not {type(layout).__name__}."
        )
    home = TensorType(
        layout.dtype,
        layout.shape,
        DeviceRef.from_device(layout.mesh.devices[0]),
    )
    with ensure_context():
        tensor = Tensor.from_graph_value(
            ops.constant_external(name, home, align, is_placeholder)
        )
    if layout.mapping.is_fully_replicated and layout.mesh.num_devices == 1:
        return tensor
    return transfer_to(tensor, layout.mapping)

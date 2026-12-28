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

"""Row- and column-parallel linear layers with pre-defined sharding intent."""

from __future__ import annotations

from typing import Literal, Protocol, TypeVar

from max import functional as F
from max.functional import random
from max.graph import DimLike
from max.nn.linear import Linear
from max.nn.transparent_module import TransparentModule
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, NamedMapping

from .mesh_axis import TP


class _LinearProtocol(Protocol):
    weight: Tensor
    bias: Tensor | Literal[0]


_LinearLayer = TypeVar("_LinearLayer", bound=_LinearProtocol)


def col_parallel(
    layer: _LinearLayer,
    tp_axis: str | tuple[str, ...] | None = None,
    *,
    mesh: DeviceMesh | None = None,
) -> _LinearLayer:
    """Shards a linear layer's weight across its output features.

    Each device along ``tp_axis`` holds the weight rows for the output
    features it computes, so the weight's first dimension is sharded and
    its second is replicated. The layer's bias is sharded the same way
    when the layer has one. On a mesh with no ``tp_axis`` axis, the
    parameters stay replicated.

    Shard a linear layer's weight on a ``(dp, tp)`` mesh:

    .. code-block:: python

        from max.driver import CPU
        from max.nn.common_layers.linear import col_parallel
        from max.nn.common_layers.mesh_axis import DP, TP
        from max.nn import Linear
        from max.tensor import default_device
        from max.tensor.sharding import DeviceMesh, Replicated, Sharded

        cpu = CPU()
        mesh = DeviceMesh(
            devices=(cpu, cpu, cpu, cpu),
            mesh_shape=(2, 2),
            axis_names=(DP, TP),
        )

        with default_device(mesh):
            layer = Linear(8, 8, bias=True)
            col_parallel(layer)

        # layer.weight.placements is (Replicated(), Sharded(axis=0))

    .. invisible-code-block: python

        assert layer.weight.placements == (Replicated(), Sharded(axis=0))
        assert layer.bias.placements == (Replicated(), Sharded(axis=0))

    Args:
        layer: The linear layer to shard.
        mesh: Destination mesh. Defaults to the parameter mesh.
        tp_axis: The name of the mesh axis to shard along, or a tuple of
            names to shard over every device they span. Defaults to
            :data:`~max.nn.common_layers.mesh_axis.TP`.

    Returns:
        The same ``layer``, with its parameters resharded.
    """
    if tp_axis is None:
        tp_axis = TP
    # Note that the first dimension of the weight is sharded because MAX's
    # linear layer applies ``x @ W.T`` (the transpose of W)
    layer.weight = layer.weight.to(
        NamedMapping(mesh or layer.weight.mesh, (tp_axis, None))
    )
    if isinstance(layer.bias, Tensor):
        layer.bias = layer.bias.to(
            NamedMapping(mesh or layer.bias.mesh, (tp_axis,))
        )
    return layer


def row_parallel(
    layer: _LinearLayer,
    tp_axis: str | None = None,
    *,
    mesh: DeviceMesh | None = None,
) -> _LinearLayer:
    """Shards a linear layer's weight across its input features.

    Each device along ``tp_axis`` holds the weight columns for the input
    features it multiplies, so the weight's second dimension is sharded
    and its first is replicated. On a mesh with no ``tp_axis`` axis, the
    weight stays replicated.

    Shard a linear layer's weight on a ``(dp, tp)`` mesh:

    .. code-block:: python

        from max.driver import CPU
        from max.nn.common_layers.linear import row_parallel
        from max.nn.common_layers.mesh_axis import DP, TP
        from max.nn import Linear
        from max.tensor import default_device
        from max.tensor.sharding import DeviceMesh, Replicated, Sharded

        cpu = CPU()
        mesh = DeviceMesh(
            devices=(cpu, cpu, cpu, cpu),
            mesh_shape=(2, 2),
            axis_names=(DP, TP),
        )

        with default_device(mesh):
            layer = Linear(8, 8, bias=False)
            row_parallel(layer)

        # layer.weight.placements is (Replicated(), Sharded(axis=1))

    .. invisible-code-block: python

        assert layer.weight.placements == (Replicated(), Sharded(axis=1))

    Args:
        layer: The linear layer to shard.
        mesh: Destination mesh. Defaults to the parameter mesh.
        tp_axis: The name of the mesh axis to shard along. Defaults to
            :data:`~max.nn.common_layers.mesh_axis.TP`.

    Returns:
        The same ``layer``, with its parameters resharded.
    """
    if tp_axis is None:
        tp_axis = TP
    layer.weight = layer.weight.to(
        NamedMapping(mesh or layer.weight.mesh, (None, tp_axis))
    )
    if isinstance(layer.bias, Tensor):
        layer.bias = layer.bias.to(
            NamedMapping(mesh or layer.bias.mesh, (None, tp_axis))
        )
    return layer


class QKVLinear(TransparentModule[[Tensor], Tensor]):
    """A fused q/k/v projection with two checkpoint layouts.

    With ``stacked=False`` (the default) it holds separate
    ``q_proj``/``k_proj``/``v_proj`` :class:`Linear` children and is
    name-transparent, so weights load under native ``<parent>.q_proj.weight``
    names. With ``stacked=True`` it holds one pre-fused
    ``[q_dim + 2*kv_dim, in_dim]`` weight and stays opaque, keeping it under
    ``<parent>.qkv_proj.weight``. Either way ``forward`` is a single matmul over
    the fused q||k||v weight.

    Build a projection whose fused weight stacks a 16-row Q block and two
    4-row K and V blocks:

    .. code-block:: python

        from max.nn.common_layers.linear import QKVLinear

        layer = QKVLinear(in_dim=8, q_dim=16, kv_dim=4)
        # layer.fused_weight.shape is [24, 8]

    .. invisible-code-block: python

        assert layer.fused_weight.shape == [24, 8]
        assert layer.name_transparent
    """

    def __init__(
        self,
        in_dim: DimLike,
        q_dim: int,
        kv_dim: int,
        *,
        bias: bool = False,
        stacked: bool = False,
    ) -> None:
        """Constructs a fused q/k/v linear projection.

        Args:
            in_dim: The input (hidden) dimension.
            q_dim: The Q projection output dimension.
            kv_dim: The K and V projection output dimension (each).
            bias: Whether to use a bias in the transformation.
            stacked: Store one pre-fused weight (opaque) instead of separate,
                name-transparent ``q_proj``/``k_proj``/``v_proj`` children.
        """
        self.q_dim = int(q_dim)
        self.kv_dim = int(kv_dim)
        self._has_bias = bias
        self._stacked = stacked
        self.name_transparent = not stacked
        if stacked:
            out_dim = q_dim + 2 * kv_dim
            self.weight = random.normal([out_dim, in_dim])
            self.bias = random.normal([out_dim]) if bias else 0
        else:
            self.q_proj = Linear(in_dim, q_dim, bias=bias)
            self.k_proj = Linear(in_dim, kv_dim, bias=bias)
            self.v_proj = Linear(in_dim, kv_dim, bias=bias)

    @property
    def fused_weight(self) -> Tensor:
        """The fused q||k||v weight ``[q_dim + 2*kv_dim, in_dim]``."""
        if self._stacked:
            return self.weight
        return F.concat(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
            axis=0,
        )

    @property
    def fused_bias(self) -> Tensor | Literal[0]:
        """The fused q||k||v bias, or ``0`` when bias is disabled."""
        if not self._has_bias:
            return 0
        if self._stacked:
            # _has_bias is set, so the pre-fused bias is a Tensor, not 0.
            assert isinstance(self.bias, Tensor)
            return self.bias
        return F.concat(
            [self.q_proj.bias, self.k_proj.bias, self.v_proj.bias], axis=0
        )

    def __rich_repr__(self):
        """Repr matching the QKVLinear constructor."""
        yield "q_dim", self.q_dim
        yield "kv_dim", self.kv_dim
        yield "stacked", self._stacked, False
        yield "bias", self._has_bias, False

    def forward(self, x: Tensor) -> Tensor:
        """Applies the fused q/k/v projection: ``x @ fused_weight.T + bias``."""
        return x @ self.fused_weight.T + self.fused_bias


class ColumnParallelLinear(Linear):
    """A linear layer whose weight is sharded across its output features.

    The constructor shards the layer's weight and bias the way
    :func:`~max.nn.common_layers.linear.col_parallel` does, along ``tp_axis``
    (by default :data:`~max.nn.common_layers.mesh_axis.TP`). A tuple of
    axis names shards over every device they span. Names the mesh lacks are
    left out, so on a mesh with none of them the weight stays replicated.

    Build sharded layers on a ``(dp, tp)`` mesh:

    .. code-block:: python

        from max.driver import CPU
        from max.nn.common_layers.linear import ColumnParallelLinear
        from max.nn.common_layers.mesh_axis import DP, TP
        from max.tensor import default_device
        from max.tensor.sharding import DeviceMesh, Replicated, Sharded

        cpu = CPU()
        mesh = DeviceMesh(
            devices=(cpu, cpu, cpu, cpu),
            mesh_shape=(2, 2),
            axis_names=(DP, TP),
        )

        with default_device(mesh):
            layer = ColumnParallelLinear(8, 8, bias=True)
            every_device = ColumnParallelLinear(
                8, 8, bias=True, tp_axis=(DP, TP)
            )

        # layer.weight.placements is (Replicated(), Sharded(axis=0))
        # every_device.weight.placements is (Sharded(axis=0), Sharded(axis=0))

    .. invisible-code-block: python

        assert layer.weight.placements == (Replicated(), Sharded(axis=0))
        assert layer.bias.placements == (Replicated(), Sharded(axis=0))
        sharded = (Sharded(axis=0), Sharded(axis=0))
        assert every_device.weight.placements == sharded
        assert every_device.bias.placements == sharded
    """

    def __init__(
        self,
        *args,
        tp_axis: str | tuple[str, ...] | None = None,
        **kwargs,
    ):
        """Constructs a linear layer and shards its weight and bias.

        Args:
            *args: Positional arguments passed to :class:`~max.nn.Linear`.
            tp_axis: The name of the mesh axis to shard along, or a tuple of
                names to shard over every device they span. Defaults to
                :data:`~max.nn.common_layers.mesh_axis.TP`.
            **kwargs: Keyword arguments passed to :class:`~max.nn.Linear`.
        """
        super().__init__(*args, **kwargs)
        col_parallel(self, tp_axis)


class RowParallelLinear(Linear):
    """A linear layer whose weight is sharded across its input features.

    The constructor shards the layer's weight the way
    :func:`~max.nn.common_layers.linear.row_parallel` does, along ``tp_axis``
    (by default :data:`~max.nn.common_layers.mesh_axis.TP`). On a mesh with
    no such axis, the weight stays replicated.

    Build a sharded layer on a ``(dp, tp)`` mesh:

    .. code-block:: python

        from max.driver import CPU
        from max.nn.common_layers.linear import RowParallelLinear
        from max.nn.common_layers.mesh_axis import DP, TP
        from max.tensor import default_device
        from max.tensor.sharding import DeviceMesh, Replicated, Sharded

        cpu = CPU()
        mesh = DeviceMesh(
            devices=(cpu, cpu, cpu, cpu),
            mesh_shape=(2, 2),
            axis_names=(DP, TP),
        )

        with default_device(mesh):
            sharded = RowParallelLinear(8, 8, bias=False)

        # sharded.weight.placements is (Replicated(), Sharded(axis=1))

    .. invisible-code-block: python

        assert sharded.weight.placements == (Replicated(), Sharded(axis=1))
    """

    def __init__(self, *args, tp_axis: str | None = None, **kwargs):
        """Constructs a linear layer and shards its weight.

        Args:
            *args: Positional arguments passed to :class:`~max.nn.Linear`.
            tp_axis: The name of the mesh axis to shard along. Defaults to
                :data:`~max.nn.common_layers.mesh_axis.TP`.
            **kwargs: Keyword arguments passed to :class:`~max.nn.Linear`.
        """
        super().__init__(*args, **kwargs)
        row_parallel(self, tp_axis)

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

"""Defines device mesh axis names for each kind of parallelism.

Layers in :mod:`max.nn.common_layers` use these names to place weight
tensors on a :class:`~max.tensor.sharding.DeviceMesh`, which
:func:`~max.tensor.default_device` sets as the default for tensor
creation.

This module imports nothing from :mod:`max.nn`, so the kernel wrappers in
:mod:`max.nn.kernels` can use it without a cycle through the layers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from max.tensor.sharding import DeviceMesh

TP = "tp"
"""Mesh axis name for tensor parallelism.

A layer uses this name for the mesh axis that splits its weights across
devices. For example, :class:`~max.nn.common_layers.linear.ColumnParallelLinear`
shards a linear layer's weight along the axis named ``"tp"``:

.. code-block:: python

    from max.driver import CPU
    from max.tensor import default_device
    from max.tensor.sharding import DeviceMesh, Replicated, Sharded
    from max.nn.common_layers.linear import ColumnParallelLinear
    from max.nn.common_layers.mesh_axis import DP, TP

    cpu = CPU()
    mesh = DeviceMesh(
        devices=(cpu, cpu, cpu, cpu),
        mesh_shape=(2, 2),
        axis_names=(DP, TP),
    )
    with default_device(mesh):
        layer = ColumnParallelLinear(8, 8)

    assert layer.weight.placements == (Replicated(), Sharded(axis=0))
"""

DP = "dp"
"""Mesh axis name for data parallelism.

A layer uses this name for the mesh axis of independent replicas, each of
which runs its own batch on a full copy of the weights. For example, a
weight placed ``(None, TP)`` on a ``(DP, TP)`` mesh is replicated along
the axis named ``"dp"``:

.. code-block:: python

    from max.driver import CPU
    from max.dtype import DType
    from max.tensor import Tensor, default_device
    from max.tensor.sharding import (
        DeviceMesh,
        NamedMapping,
        Replicated,
        Sharded,
    )
    from max.nn.common_layers.mesh_axis import DP, TP

    cpu = CPU()
    mesh = DeviceMesh(
        devices=(cpu, cpu, cpu, cpu),
        mesh_shape=(2, 2),
        axis_names=(DP, TP),
    )
    with default_device(mesh):
        weight = Tensor.zeros((8, 8), dtype=DType.float32).to(
            NamedMapping(mesh, (None, TP))
        )

    assert weight.placements == (Replicated(), Sharded(axis=1))
"""

EP = "ep"
"""Mesh axis name for expert parallelism.

A mixture-of-experts layer uses this name for the mesh axis that splits
its experts across devices. For example, a weight placed on a
``(DP, EP)`` mesh is sharded along the axis named ``"ep"``:

.. code-block:: python

    from max.driver import CPU
    from max.dtype import DType
    from max.tensor import Tensor, default_device
    from max.tensor.sharding import (
        DeviceMesh,
        NamedMapping,
        Replicated,
        Sharded,
    )
    from max.nn.common_layers.mesh_axis import DP, EP

    cpu = CPU()
    mesh = DeviceMesh(
        devices=(cpu, cpu, cpu, cpu),
        mesh_shape=(2, 2),
        axis_names=(DP, EP),
    )
    with default_device(mesh):
        expert_weights = Tensor.zeros((2, 4), dtype=DType.float32).to(
            NamedMapping(mesh, (EP, None))
        )

    assert expert_weights.placements == (Replicated(), Sharded(axis=0))
"""

DCP = "dcp"
"""Mesh axis name for decode context parallelism.

The ``dcp`` axis appears on a mesh's DCP view, where it holds the ranks
of one DCP group. A mesh carries this name only after
:func:`~max.nn.common_layers.context_parallel.dcp_view` splits its ``tp``
axis. For example, a ``(dp, tp)`` mesh of eight devices becomes a
``(dp, tp / dcp, dcp)`` view when each DCP group spans two devices:

.. code-block:: python

    from max.driver import CPU
    from max.nn.common_layers.context_parallel import dcp_view
    from max.nn.common_layers.mesh_axis import DCP, DP, TP
    from max.tensor.sharding import DeviceMesh

    cpu = CPU()
    mesh = DeviceMesh(
        devices=(cpu, cpu, cpu, cpu, cpu, cpu, cpu, cpu),
        mesh_shape=(2, 4),
        axis_names=(DP, TP),
    )
    view = dcp_view(mesh, 2)

    assert view.axis_names == (DP, TP, DCP)
    assert view.mesh_shape == (2, 2, 2)
"""


def dcp_axis(mesh: DeviceMesh) -> int:
    """Returns the index of the mesh axis a DCP group spans.

    A DCP group spans the ``dcp`` axis of a mesh's DCP view
    (:func:`~max.nn.common_layers.context_parallel.dcp_view`). On a mesh
    without one it spans the ``tp`` axis, or the only axis of a one-axis
    mesh, of which a DCP group is a run of consecutive devices.

    Raises:
        NotImplementedError: If a mesh of several axes has no ``tp`` axis.
    """
    if DCP in mesh.axis_names:
        return mesh.axis_names.index(DCP)
    if TP in mesh.axis_names:
        return mesh.axis_names.index(TP)
    if mesh.ndim == 1:
        return 0
    raise NotImplementedError(
        f"decode context parallelism needs a {TP!r} mesh axis, got {mesh}."
    )


def replica_size(mesh: DeviceMesh) -> int:
    """Returns the number of devices one data-parallel replica spans.

    The count is the size of the mesh's ``tp`` axis, or 1 when the mesh has
    no ``tp`` axis.
    """
    return mesh.axis_size(TP) if TP in mesh.axis_names else 1


__all__ = ["DCP", "DP", "EP", "TP", "dcp_axis", "replica_size"]

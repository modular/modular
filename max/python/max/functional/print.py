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

"""Debug print op that runs in both eager and graph modes."""

import builtins

from max.graph import TensorValue
from max.tensor.tensor import Tensor


def print(value: Tensor, name: str) -> None:
    """Prints a tensor with a label, now or when its graph runs.

    A realized tensor prints immediately. A realized distributed tensor
    prints its shape, dtype, and ``mapping``, not its values. For an
    unrealized tensor, such as one inside a :func:`lazy` block or a
    :class:`~max.graph.Graph`, ``print()`` adds a print op to the graph, and
    the values print when the graph runs. For an unrealized distributed
    tensor, ``print()`` adds one print op per shard, labeled with ``name``
    and the shard's device. Print a tensor inside a :func:`lazy` block:

    .. code-block:: python

        from max import functional as F
        from max.driver import CPU
        from max.dtype import DType
        from max.tensor import Tensor

        x = Tensor([1.0, 2.0], dtype=DType.float32, device=CPU())
        with F.lazy():
            y = F.add(x, 1.0)
            F.print(y, "y")
        values = y.to_numpy()  # Runs the graph.

    Args:
        value: The tensor to print.
        name: The label printed with the tensor.
    """
    if value.real:
        # Realized tensors have concrete storage and no graph value to emit, so
        # print eagerly. Use ``builtins.print`` because this module shadows the
        # builtin with its own ``print``.
        builtins.print(f"Tensor {name}=", value)
        return
    if value.num_shards > 1:
        for shard in value.local_shards:
            TensorValue(shard).print(f"{name} ({shard.device})")
    else:
        TensorValue(value).print(name)

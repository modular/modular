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
"""The DFly2 drafter's BF16 building blocks.

The drafter's dense leaves are BF16 with no scales, so the trunk's
MXFP8 forms do not serve them. Every leaf keeps its checkpoint name
and shape, so rename-only weight rules bind without a converter.
"""

from __future__ import annotations

from max import functional as F
from max.dtype import DType
from max.nn import Module
from max.nn.transparent_module import TransparentModule
from max.tensor import Tensor, defaults
from max.tensor.sharding import DeviceMapping, DeviceMesh, Sharded

from .nvfp4_ops import swiglu

__all__ = [
    "BF16SharedExpert",
    "GroupedBF16Linear",
    "JoinedBF16Linear",
]


class GroupedBF16Linear(Module[[Tensor], Tensor]):
    """A block-diagonal BF16 projection with one weight group per block.

    Group ``j``'s rows read only group ``j``'s input columns. Under tensor
    parallelism whole groups live on each rank, so the weight shards on its
    row axis and the input on its group axis.

    Args:
        in_dim: The width of one group's input columns.
        out_dim: The width of the whole output, a multiple of ``groups``.
        groups: The number of block-diagonal groups.
    """

    weight: Tensor

    def __init__(self, in_dim: int, out_dim: int, groups: int) -> None:
        super().__init__()
        if out_dim % groups:
            raise ValueError(
                f"grouped output width {out_dim} is not a whole multiple"
                f" of the {groups} groups"
            )
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.groups = groups
        self.weight = Tensor.zeros([out_dim, in_dim], dtype=DType.bfloat16)

    def shard(self, mesh: DeviceMesh) -> GroupedBF16Linear:
        """Splits whole groups over the mesh's tensor-parallel ranks."""
        if self.groups % mesh.num_devices:
            raise ValueError(
                "tensor parallel degree must divide the group count"
            )
        self.weight = self.weight.to(DeviceMapping(mesh, (Sharded(0),)))
        return self

    def forward(self, x: Tensor) -> Tensor:
        """Runs one block-diagonal matmul per group, batched by group."""
        tokens = x.shape[0]
        k = self.in_dim
        rank = self.out_dim // self.groups
        # The group axis is the only batched dim: broadcasting the weight
        # over tokens would materialize a per-layer constant.
        grouped_x = F.permute(F.reshape(x, [tokens, self.groups, k]), [1, 0, 2])
        grouped_w = F.permute(
            F.reshape(self.weight, [self.groups, rank, k]), [0, 2, 1]
        )
        projected = grouped_x @ grouped_w
        return F.reshape(
            F.permute(projected, [1, 0, 2]), [tokens, self.out_dim]
        )


class _BF16Leaf(Module[[], None]):
    """One checkpoint-spelled BF16 weight leaf."""

    weight: Tensor

    def __init__(self, out_dim: int, in_dim: int) -> None:
        super().__init__()
        self.weight = Tensor.zeros([out_dim, in_dim], dtype=DType.bfloat16)

    def forward(self) -> None:
        raise NotImplementedError("The leaf runs inside its container")


class JoinedBF16Linear(TransparentModule[[Tensor], tuple[Tensor, Tensor]]):
    """Two checkpoint-spelled BF16 projections joined into one GEMM.

    The transparent container exposes the checkpoint's ``wq_a`` and ``wkv``
    leaves directly, so rename-only rules bind each of them. Only weights
    feed the concatenation, so compilation hoists the join to load time.

    Args:
        in_dim: The input width both projections read.
        q_lora_rank: The first projection's output width.
        wkv_dim: The second projection's output width.
    """

    wq_a: _BF16Leaf
    wkv: _BF16Leaf

    def __init__(self, in_dim: int, q_lora_rank: int, wkv_dim: int) -> None:
        super().__init__()
        self.q_lora_rank = q_lora_rank
        self.wkv_dim = wkv_dim
        self.wq_a = _BF16Leaf(q_lora_rank, in_dim)
        self.wkv = _BF16Leaf(wkv_dim, in_dim)

    @property
    def weight(self) -> Tensor:
        """The two leaves' rows concatenated, ``wq_a`` first."""
        return F.concat([self.wq_a.weight, self.wkv.weight], axis=0)

    def forward(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Projects ``x`` once, then splits the two outputs apart."""
        projected = x @ self.weight.T
        first, second = F.split(
            projected, [self.q_lora_rank, self.wkv_dim], axis=1
        )
        return first, second


class BF16SharedExpert(Module[[Tensor], Tensor]):
    """The drafter's dense BF16 shared expert, tensor-parallel.

    ``w1`` and ``w3`` shard on their output rows, ``w2`` on its input
    columns, and the all-reduce follows ``w2``. Under data parallelism every
    rank holds the whole expert and nothing reduces.

    Args:
        hidden_dim: The token width.
        moe_dim: The intermediate width.
        mesh: The mesh for the projections; defaults to the context's.
        swiglu_limit: The asymmetric clamp limit from training.
        data_parallel: Whether the mesh is the replica axis, so the rank runs
            the whole expert on its own rows.
    """

    w1: _BF16Leaf
    w3: _BF16Leaf
    w2: _BF16Leaf

    def __init__(
        self,
        hidden_dim: int,
        moe_dim: int,
        *,
        mesh: DeviceMesh | None = None,
        swiglu_limit: float | None = 10.0,
        data_parallel: bool = False,
    ) -> None:
        super().__init__()
        mesh = mesh or defaults()[1]
        self.swiglu_limit = swiglu_limit
        self.data_parallel = data_parallel
        w1 = _BF16Leaf(moe_dim, hidden_dim)
        w3 = _BF16Leaf(moe_dim, hidden_dim)
        w2 = _BF16Leaf(hidden_dim, moe_dim)
        if not data_parallel and mesh.num_devices > 1:
            by_rows = DeviceMapping(mesh, (Sharded(0),))
            by_cols = DeviceMapping(mesh, (Sharded(1),))
            w1.weight = w1.weight.to(by_rows)
            w3.weight = w3.weight.to(by_rows)
            w2.weight = w2.weight.to(by_cols)
        self.w1 = w1
        self.w3 = w3
        self.w2 = w2

    def forward(self, x: Tensor) -> Tensor:
        """Returns the unscaled float32 shared output."""
        if self.data_parallel:
            return self.partial(x)
        return F.allreduce_sum(self.partial(x))

    def partial(self, x: Tensor) -> Tensor:
        """Returns each rank's unreduced float32 shared output."""
        activated = swiglu(
            x @ self.w1.weight.T, x @ self.w3.weight.T, self.swiglu_limit
        ).cast(DType.bfloat16)
        partial = activated @ self.w2.weight.T
        # The generic cast cannot carry Partial and would reduce in bf16.
        partial = F.call_on_mesh(
            F.cast, partial.mesh, out_specs=partial.mapping
        )(partial, DType.float32)
        return partial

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
"""Stored per-expert FP4 leaves, stacked by expert id for grouped kernels.

A checkpoint stores each routed expert's projection as one-byte E2M1 codes
(``[N, K/2]``, two values per byte) with one E8M0 scale per 32 values along K
(OCP MXFP4). These modules declare those leaves exactly as stored on the host
and stack them there; the stacks are weight-only, so compilation hoists them
out of the decode step.
"""

from __future__ import annotations

from dataclasses import dataclass

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn import Module
from max.nn.common_layers.mesh_axis import TP
from max.nn.common_layers.quant_ops import block_scales_interleave
from max.nn.transparent_module import TransparentModule
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh, NamedMapping

__all__ = [
    "FP4_SCALE_BLOCK",
    "StackedExpertWeights",
    "StoredExpert",
    "StoredExpertProjection",
    "StoredExperts",
]

FP4_SCALE_BLOCK = 32
"""Values per E8M0 block scale along K (OCP MXFP4)."""


class StoredExpertProjection(Module[[], None]):
    """One routed expert's stored packed projection.

    ``scale_name`` is the checkpoint tree's name for the scale sibling: a
    model whose weight rules rename ``.scale`` passes the new name.

    Args:
        out_dim: The projection's output rows, ``N``.
        in_dim: The projection's input width, ``K``; a multiple of 32.
        scale_name: The checkpoint tree's name for the scale sibling.
    """

    weight: Tensor

    def __init__(self, out_dim: int, in_dim: int, *, scale_name: str) -> None:
        super().__init__()
        self.weight = Tensor.zeros(
            [out_dim, in_dim // 2], dtype=DType.uint8, device=CPU()
        )
        setattr(
            self,
            scale_name,
            Tensor.zeros(
                [out_dim, in_dim // FP4_SCALE_BLOCK],
                dtype=DType.float8_e8m0fnu,
                device=CPU(),
            ),
        )

    def forward(self) -> None:
        """Unused: the container stacks the leaf."""
        raise NotImplementedError(
            "stored expert projections run as a grouped stack"
        )


class StoredExpert(Module[[], None]):
    """One routed expert's three stored projections.

    Args:
        hidden: The model's hidden width, each gate/up projection's ``K``.
        intermediate: The expert's intermediate width, the down
            projection's ``K``.
        scale_name: The checkpoint tree's name for the scale sibling.
    """

    w1: StoredExpertProjection
    w2: StoredExpertProjection
    w3: StoredExpertProjection

    def __init__(
        self, hidden: int, intermediate: int, *, scale_name: str
    ) -> None:
        super().__init__()
        self.w1 = StoredExpertProjection(
            intermediate, hidden, scale_name=scale_name
        )
        self.w3 = StoredExpertProjection(
            intermediate, hidden, scale_name=scale_name
        )
        self.w2 = StoredExpertProjection(
            hidden, intermediate, scale_name=scale_name
        )

    def forward(self) -> None:
        """Unused: the container reads the expert's leaves."""
        raise NotImplementedError("stored experts run as a grouped stack")


@dataclass
class StackedExpertWeights:
    """Expert weights and block scales, stacked by expert id."""

    weight: Tensor
    weight_scale: Tensor

    def interleaved(self) -> Tensor:
        """Returns the scales in the grouped matmul's interleaved layout."""
        experts, rows, blocks = (int(d) for d in self.weight_scale.shape)
        return F.stack(
            [
                block_scales_interleave(
                    scale.reshape([rows, blocks]),
                    sf_vector_size=FP4_SCALE_BLOCK,
                )
                for scale in self.weight_scale.split([1] * experts, axis=0)
            ],
            axis=0,
        )

    def shard_experts(self, mesh: DeviceMesh) -> None:
        """Places whole experts per device along axis 0 of both stacks.

        A one-device mesh keeps one whole copy. The stack is built on the
        host, so a device temporary never sits beside the persistent stack.
        """
        experts = NamedMapping(mesh, (TP, None, None))
        self.weight = self.weight.to(experts)
        self.weight_scale = self.weight_scale.to(experts)

    def replicate(self, mesh: DeviceMesh) -> None:
        """Places one copy of both stacks on every device of ``mesh``."""
        self.weight = self.weight.to(mesh)
        self.weight_scale = self.weight_scale.to(mesh)


class StoredExperts(TransparentModule[[], None]):
    """Exposes expert-number children directly below the experts container.

    The rules path loads each expert's tensors as stored; :meth:`stack`
    joins them by expert id, the layout the grouped kernels read.

    Args:
        count: The number of routed experts.
        hidden: The model's hidden width.
        intermediate: Each expert's intermediate width.
        scale_name: The checkpoint tree's name for the scale sibling.
    """

    def __init__(
        self,
        count: int,
        hidden: int,
        intermediate: int,
        *,
        scale_name: str,
    ) -> None:
        super().__init__()
        self.count = count
        self.scale_name = scale_name
        for index in range(count):
            setattr(
                self,
                str(index),
                StoredExpert(hidden, intermediate, scale_name=scale_name),
            )

    def stack(self, parts: tuple[str, ...]) -> StackedExpertWeights:
        """Stacks each expert's ``parts`` by expert id, rows joined in order.

        The stacks are built on the host; ``shard_experts`` places them
        on the target mesh.

        Args:
            parts: The projection names to join, in row order.

        Returns:
            The uint8 weight stack and the E8M0 scale stack, each with
            the parts' rows concatenated: ``[count, rows, K/2]`` and
            ``[count, rows, K/32]``.
        """
        weight: list[Tensor] = []
        weight_scale: list[Tensor] = []
        for index in range(self.count):
            expert = getattr(self, str(index))
            assert isinstance(expert, StoredExpert)
            projections: list[StoredExpertProjection] = []
            for part in parts:
                projection = getattr(expert, part)
                assert isinstance(projection, StoredExpertProjection)
                projections.append(projection)
            weight.append(F.concat([p.weight for p in projections], axis=0))
            weight_scale.append(
                F.concat(
                    [getattr(p, self.scale_name) for p in projections],
                    axis=0,
                )
            )
        return StackedExpertWeights(
            F.stack(weight, axis=0), F.stack(weight_scale, axis=0)
        )

    def forward(self) -> None:
        """Unused: the container reads and stacks its leaves."""
        raise NotImplementedError("stored experts run as a grouped stack")

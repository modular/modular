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
"""A verify's rollback captures across a layer subgraph's boundary.

A verify binds a :class:`KdaVerify` or :class:`TailDeferral` on each layer,
and the layer appends its rollback inputs to the binding's per-device lists.
Inside a shared layer subgraph, the binding's tensors belong to the caller's
graph and the appended values cannot leave the body. So the caller passes
the binding's tensors in as :data:`VerifyOperands`. The body rebinds them
and returns its captures as outputs. The caller appends those to the
binding's own lists.

A shared body is traced once, on its first call. A Python side effect in the
layer does not run again for the other layers, so anything that each layer
must report has to be an output of the body.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

from max.tensor import Tensor

from .indexer import TailDeferral
from .indexer_inputs import KpoolTailReplayInputs
from .kda import KdaVerify, KimiDeltaAttention
from .kda_replay import KdaReplayInputs
from .sparse_mla import Glm5NextSparseMLA

__all__ = [
    "Captures",
    "KdaVerifyOperands",
    "TailVerifyOperands",
    "VerifyOperands",
    "append_captures",
    "bound_verify",
    "rebound",
    "verify_operands",
]


class KdaVerifyOperands(NamedTuple):
    """The tensors of a :class:`KdaVerify`, without its capture lists."""

    ring_pool: Tensor
    ring_rows: Tensor
    verify_width: Tensor
    carries_prompt_row: tuple[Tensor, ...]
    mixed_step_split: Tensor | None


class TailVerifyOperands(NamedTuple):
    """The tensors of a :class:`TailDeferral`, without its capture lists."""

    seed_row_offsets: Tensor


VerifyOperands = KdaVerifyOperands | TailVerifyOperands

Captures = list[list[KdaReplayInputs]] | list[list[KpoolTailReplayInputs]]
"""What one layer appended under a verify, on each device."""


def bound_verify(
    attention: KimiDeltaAttention | Glm5NextSparseMLA,
) -> KdaVerify | TailDeferral | None:
    """Returns the verify binding on a layer's attention, if any."""
    if isinstance(attention, KimiDeltaAttention):
        return attention.verify
    return attention.indexer.tail_deferral


def verify_operands(binding: KdaVerify | TailDeferral) -> VerifyOperands:
    """Returns the tensors ``binding`` passes into a layer subgraph."""
    if isinstance(binding, KdaVerify):
        return KdaVerifyOperands(
            binding.ring_pool,
            binding.ring_rows,
            binding.verify_width,
            tuple(binding.carries_prompt_row),
            binding.mixed_step_split,
        )
    return TailVerifyOperands(binding.seed_row_offsets)


@contextmanager
def rebound(
    attention: KimiDeltaAttention | Glm5NextSparseMLA,
    operands: VerifyOperands,
    num_devices: int,
) -> Iterator[Captures]:
    """Binds ``operands`` on ``attention`` inside, with fresh capture lists.

    Yields the per-device lists the layer appends to, and restores the
    caller's binding on the way out.
    """
    if isinstance(operands, KdaVerifyOperands):
        assert isinstance(attention, KimiDeltaAttention)
        outer_kda = attention.verify
        kda_sinks: list[list[KdaReplayInputs]] = [
            [] for _ in range(num_devices)
        ]
        attention.verify = KdaVerify(
            ring_pool=operands.ring_pool,
            ring_rows=operands.ring_rows,
            verify_width=operands.verify_width,
            captures=kda_sinks,
            carries_prompt_row=list(operands.carries_prompt_row),
            mixed_step_split=operands.mixed_step_split,
        )
        try:
            yield kda_sinks
        finally:
            attention.verify = outer_kda
        return
    assert isinstance(attention, Glm5NextSparseMLA)
    indexer = attention.indexer
    outer_tail = indexer.tail_deferral
    tail_sinks: list[list[KpoolTailReplayInputs]] = [
        [] for _ in range(num_devices)
    ]
    indexer.tail_deferral = TailDeferral(
        seed_row_offsets=operands.seed_row_offsets, captures=tail_sinks
    )
    try:
        yield tail_sinks
    finally:
        indexer.tail_deferral = outer_tail


def append_captures(
    binding: KdaVerify | TailDeferral, captures: object
) -> None:
    """Appends a layer subgraph's captures to ``binding``'s lists.

    Narrows ``captures`` to the binding's own kind, because the subgraph
    call returns it untyped.
    """
    assert isinstance(captures, list)
    if isinstance(binding, KdaVerify):
        for kda_sink, layer in zip(binding.captures, captures, strict=True):
            assert all(isinstance(c, KdaReplayInputs) for c in layer)
            kda_sink.extend(layer)
        return
    for tail_sink, layer in zip(binding.captures, captures, strict=True):
        assert all(isinstance(c, KpoolTailReplayInputs) for c in layer)
        tail_sink.extend(layer)

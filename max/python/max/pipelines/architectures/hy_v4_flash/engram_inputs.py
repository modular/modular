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
"""The tokens before each request's chunk, which the Engram hash reads.

An n-gram is a token and the tokens before it. The kernel hashes each active
token with the ones before it in its own chunk, so it only needs the
``max_ngram - 1`` tokens that precede the chunk. This store supplies them as
one per-step input, ``state``, ``[requests, max_ngram - 1]`` int64, newest
first, ``-1`` before the start of the sequence. In an artifact the input is
the batch context's ``lookback_tokens`` field, which the engine stages.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
import numpy.typing as npt
from max import tree
from max.driver import Buffer, Device
from max.dtype import DType
from max.graph import BufferType, TensorType
from max.nn.legacy.graph_groups import BatchContext
from max.pipelines.context import TextContext
from max.pipelines.lib.request_state import RequestStateStore
from max.pipelines.modeling.types import RequestID

from .model_config import HYV4FlashConfig

__all__ = ["HYV4FlashEngramLookback", "lookback_type"]

_BATCH_SYMBOL = "replica_0_batch_size"


def lookback_type(config: HYV4FlashConfig) -> TensorType:
    """Returns the type of the tokens before each request's chunk."""
    return TensorType(
        DType.int64,
        [_BATCH_SYMBOL, config.engram_max_ngram_size - 1],
        device=config.devices[0],
    )


def _lookback_row(
    recent: npt.NDArray[np.int64], depth: int
) -> npt.NDArray[np.int64]:
    """Returns the tokens before a chunk, newest first, ``-1`` where absent."""
    row = np.full(depth, -1, dtype=np.int64)
    row[: len(recent)] = recent[::-1]
    return row


class HYV4FlashEngramLookback(RequestStateStore):
    """Reads the tokens before each active chunk, for the Engram kernel.

    It keeps no state: the tokens before a chunk come from the context.

    Args:
        config: The finalized config.
        max_batch_size: The most requests a step holds.
        devices: The devices the decoder runs on.
    """

    def __init__(
        self,
        config: HYV4FlashConfig,
        *,
        max_batch_size: int,
        devices: Sequence[Device],
    ) -> None:
        self._config = config
        self._device = devices[0]
        self._max_batch_size = max_batch_size
        assert config.pipeline_config is not None
        self._artifact = config.pipeline_config.artifact_export
        self._depth = config.engram_max_ngram_size - 1

    def input_types(self) -> tuple[tree.Tree[TensorType | BufferType], ...]:
        """The one input: the tokens before each request's chunk."""
        lookback = lookback_type(self._config)
        if self._artifact:
            return (BatchContext(lookback_tokens=lookback),)
        return (lookback,)

    def max_dims(self) -> Mapping[str, int]:
        """Bounds the request axis by the step's largest batch."""
        return {_BATCH_SYMBOL: self._max_batch_size}

    def prepare(
        self, batch: Sequence[TextContext]
    ) -> tuple[tree.Tree[Buffer], ...]:
        """Reads each request's lookback."""
        depth = self._depth
        rows = []
        for ctx in batch:
            start = ctx.tokens.current_position - ctx.tokens.active_length
            recent = np.asarray(
                ctx.tokens.all[max(0, start - depth) : start], dtype=np.int64
            )
            rows.append(_lookback_row(recent, depth))
        lookback = Buffer.from_numpy(np.stack(rows)).to(self._device)
        if self._artifact:
            return (BatchContext[Buffer](lookback_tokens=lookback),)
        return (lookback,)

    def release(self, request_id: RequestID) -> None:
        """Frees nothing, since the store holds no per-request state."""
        del request_id

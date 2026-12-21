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
"""The logits projection over the last tokens."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

from max.nn.common_layers.lm_head import masked_logits
from max.pipelines.lib.data_parallel import gather_last_tokens
from max.pipelines.lib.output_tail import (
    LogitsHead,
    gather_vocabulary,
)
from max.tensor import Tensor

__all__ = ["gather_last_tokens", "glm_logits_head", "project_to_logits"]


def glm_logits_head(
    norm: Callable[[Tensor], Tensor],
    lm_head: Callable[[Tensor], Tensor],
    vocab_size: int,
    unpadded_vocab_size: int | None,
    *,
    replica: Callable[[Tensor], list[Tensor]] | None = None,
) -> LogitsHead:
    """Returns the head that norms rows and projects them to float32 logits.

    Vocabulary rows at or past ``unpadded_vocab_size`` are masked to negative
    infinity.
    """

    def project(rows: Tensor) -> Tensor:
        return gather_vocabulary(lm_head(rows))

    return LogitsHead(
        norm=norm,
        project=project,
        convert=partial(
            masked_logits,
            vocab_size=vocab_size,
            unpadded_vocab_size=unpadded_vocab_size,
        ),
        replica=replica,
    )


def project_to_logits(
    h: Tensor,
    norm: Callable[[Tensor], Tensor],
    lm_head: Callable[[Tensor], Tensor],
    vocab_size: int,
    unpadded_vocab_size: int | None,
) -> Tensor:
    """Returns the float32 logits of ``h`` on the first device.

    Vocabulary rows at or past ``unpadded_vocab_size`` are masked to negative
    infinity.
    """
    head = glm_logits_head(norm, lm_head, vocab_size, unpadded_vocab_size)
    return head.finish(head(h))

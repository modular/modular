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
"""The untied DiffusionGemma head hands the tail the whole vocabulary.

The head is column-parallel, so each device holds a slice of the vocabulary;
the tail keeps one device's logits. The head is traced on a two-device CPU
mesh; nothing compiles or runs.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import partial
from unittest.mock import NonCallableMock

from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef, Graph, TensorType
from max.pipelines.architectures.diffusion_gemma.text_model import (
    _DiffusionGemmaTextModelBase,
)
from max.pipelines.lib.output_tail import (
    LogitsHead,
    TapRecorder,
    no_norm,
    unified_tail,
)
from max.tensor import Tensor
from max.tensor import realization_context as rc
from max.tensor.sharding import DeviceMapping, DeviceMesh, Replicated, Sharded

_CPU = DeviceRef.CPU()
_MESH = DeviceMesh((CPU(), CPU()), (2,), ("tp",))
_SHARD_VOCAB = 4


@contextmanager
def _trace(*types: TensorType) -> Iterator[list[Tensor]]:
    graph = Graph("diffusion_gemma_head", input_types=list(types))
    with (
        rc.GraphRealizationContext(graph) as context,
        rc.realization_context(context),
    ):
        yield [Tensor.from_graph_value(v.tensor) for v in graph.inputs]


def test_the_untied_head_returns_the_full_vocabulary_undistributed() -> None:
    types = [
        TensorType(DType.float32, ["tokens", 4], _CPU),
        TensorType(DType.int32, ["logit_rows"], _CPU),
        TensorType(DType.float32, ["logit_rows", _SHARD_VOCAB], _CPU),
        TensorType(DType.float32, ["logit_rows", _SHARD_VOCAB], _CPU),
    ]
    with _trace(*types) as (shard, rows, vocab_0, vocab_1):
        h = Tensor.from_shard_values(
            [shard, shard], DeviceMapping(_MESH, (Replicated(),))
        )
        # A column-parallel head leaves each device its slice of the vocab.
        sharded = Tensor.from_shard_values(
            [vocab_0, vocab_1], DeviceMapping(_MESH, (Sharded(1),))
        )

        def project(_rows: Tensor) -> Tensor:
            return sharded

        target = NonCallableMock(spec=_DiffusionGemmaTextModelBase)
        target.tie_word_embeddings = False
        target.lm_head = project
        target.final_logit_softcapping = 30.0

        outputs = unified_tail(
            h,
            rows,
            TapRecorder(()),
            LogitsHead(
                norm=no_norm,
                project=partial(
                    _DiffusionGemmaTextModelBase._compute_logits, target
                ),
            ),
        )

    assert not outputs.logits.is_distributed
    assert outputs.logits.dtype == DType.float32
    assert str(outputs.logits.shape[-1]) == str(2 * _SHARD_VOCAB)

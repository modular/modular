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
"""Drives the real GLM MTP proposer through the sequential driver, per row.

The proposer is the one the adapter builds, and its prefill reads the
merged draft counts the driver's per-row build fills: a no-proposal row
on a full-width step reads K, so its prompt token commits.
"""

from __future__ import annotations

from unittest.mock import patch

import numpy as np
from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Graph,
    TensorType,
    TensorValue,
    ops,
)
from max.nn._graph_ops.sampling import AcceptanceSampler
from max.nn.kv_cache import KVCacheInputsPerDevice
from max.pipelines.architectures.glm5_1_modulev3 import spec_adapters
from max.pipelines.architectures.glm5_1_modulev3.glm5_1 import Glm5_1Decoder
from max.pipelines.architectures.glm5_1_modulev3.nextn import Glm5_1NextN
from max.pipelines.speculative.config import MAGIC_DRAFT_TOKEN_ID
from max.pipelines.speculative.driver import (
    DraftStepInput,
    Proposed,
    SequentialBatch,
    SequentialDriver,
)
from max.pipelines.speculative.ragged_token_merger import RaggedTokenMerger
from max.pipelines.speculative.spec_input_types import SpecDecodeInputTypeSpec
from max.pipelines.speculative.spec_target import Verified
from max.tensor.sharding import DeviceMapping, DeviceMesh
from max.tensor.tensor import Tensor
from mtp_contract_helpers import cpu_mesh, text_model

_K = 3
_VOCAB = 128
_CPU = DeviceRef.CPU()


def _proposer(mesh: DeviceMesh) -> spec_adapters.Glm5_1MTPProposer:
    """The proposer the adapter builds, over boundary-double modules.

    The doubles' config keeps a bare MLA leaf, so the constructor's own
    selection-width read cannot run; the attributes it computes are set
    the way it sets them.
    """
    language_model = text_model(mesh)
    target = object.__new__(Glm5_1Decoder)
    target.language_model = language_model
    target.ep_config = None
    target.config = language_model.config
    draft = object.__new__(Glm5_1NextN)
    draft.config = language_model.config
    draft.ep_config = None
    proposer = object.__new__(spec_adapters.Glm5_1MTPProposer)
    proposer.draft = draft
    proposer.language_model = language_model
    proposer.mesh = mesh
    proposer.hidden_dim = draft.config.hidden_size
    proposer.reuse = None
    return proposer


def _stub_leaf() -> KVCacheInputsPerDevice[TensorValue, BufferValue]:
    """A cache leaf the driver advances but the stubbed draft never reads."""
    # One length per row, the shape the driver's cache advance rebinds to.
    lengths = ops.constant(np.zeros(2, np.int64), DType.int64, _CPU)
    scalar = ops.constant(np.zeros(1, np.int64), DType.int64, _CPU)
    return KVCacheInputsPerDevice(
        kv_blocks=ops.buffer_create(BufferType(DType.int64, [1], _CPU)),
        cache_lengths=lengths,
        lookup_table=scalar,
        max_prompt_length=scalar,
        max_cache_length=scalar,
        page_stride=scalar,
    )


def _driver(
    proposer: spec_adapters.Glm5_1MTPProposer,
) -> SequentialDriver[None]:
    """A per-row driver around the real proposer, verify stubbed."""

    def verify(batch: SequentialBatch) -> Verified[list[TensorValue]]:
        # The test supplies the target's logits, as the step stubs do.
        logits = batch.extra["logits"]
        return Verified(logits=logits, hidden=[logits])

    driver = SequentialDriver.__new__(SequentialDriver)
    driver.__dict__.update(
        _proposer=proposer,
        _verify=verify,
        _draft_proposal="argmax",
        _vocab_size=_VOCAB,
        _skips_draft_rows=False,
        _head_free_scores=True,
        _replica_heads=False,
        _replica_probs=False,
        num_draft_steps=_K,
        data_parallel_degree=1,
        devices=[_CPU],
        merger=RaggedTokenMerger(_CPU),
        _input_spec=SpecDecodeInputTypeSpec(
            devices=[_CPU],
            distributed=False,
            include_per_row_verify=True,
            num_draft_positions=_K,
        ),
        acceptance_sampler=AcceptanceSampler(
            num_draft_steps=_K,
            use_stochastic=True,
            draft_proposal="argmax",
            vocab_size=_VOCAB,
        ),
    )
    return driver


def _decode(
    batch: SequentialBatch[Tensor, Tensor, Tensor],
    mesh: DeviceMesh,
    *_args: object,
    **_kwargs: object,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stands in for the draft layer: one hidden row per merged row."""
    tokens = F.cast(batch.merged_tokens, DType.float32)
    h = F.broadcast_to(F.unsqueeze(tokens, -1), [tokens.shape[0], 1])
    offsets = Tensor.from_shard_values(
        batch.query_offsets_per_dev,
        DeviceMapping.replicated(mesh),
    )
    return h, h, offsets


def _project(rows: Tensor) -> Tensor:
    """Stands in for the head: the rows, stretched to the vocab width."""
    return F.broadcast_to(rows, [rows.shape[0], "vocab_size"])


def _step(
    batch: SequentialBatch[Tensor, Tensor, Tensor],
    draft_input: DraftStepInput[Tensor],
    index: int,
) -> Proposed[Tensor]:
    """One draft pass: the carried tokens, stretched to the vocab width."""
    tokens = F.cast(draft_input.tokens, DType.float32)
    logits = F.broadcast_to(
        F.unsqueeze(tokens, -1), [tokens.shape[0], "vocab_size"]
    )
    hidden = F.broadcast_to(F.unsqueeze(tokens, -1), [tokens.shape[0], 1])
    return Proposed(logits=logits, hidden=[hidden])


def test_glm_per_row_driver_feeds_the_proposer() -> None:
    """The proposer's prefill reads the merged counts the driver fills.

    A no-proposal row on a full-width step reads K -- all K slots merged
    so its prompt token commits -- where the tip's selection read zero.
    The step also emits the head-free scores.
    """
    mesh = cpu_mesh(1)
    proposer = _proposer(mesh)
    driver = _driver(proposer)

    seen_lengths: list[Tensor] = []

    def decode(
        batch: SequentialBatch[Tensor, Tensor, Tensor],
        *args: object,
        **kwargs: object,
    ) -> tuple[Tensor, Tensor, Tensor]:
        assert batch.verify_lengths is not None
        seen_lengths.append(batch.verify_lengths)
        return _decode(batch, mesh, *args, **kwargs)

    input_types = [
        TensorType(DType.int64, ["total_seq_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", "num_steps"], _CPU),
        TensorType(DType.float32, ["logits_rows", _VOCAB], _CPU),
        TensorType(DType.int64, [1], _CPU),
        TensorType(DType.float32, ["batch_size", _K], _CPU),
        TensorType(DType.float32, [_K + 1], _CPU),
    ]
    with (
        patch.object(proposer, "_decode", side_effect=decode),
        patch.object(proposer, "_project", side_effect=_project),
        patch.object(proposer, "step", side_effect=_step),
        Graph("glm_per_row_driver", input_types=input_types) as graph,
    ):
        tokens_in, offsets_in, drafts_in, logits_in, n_logits_in = (
            value.tensor for value in graph.inputs[:5]
        )
        scores_in = graph.inputs[5].tensor
        coeffs_in = graph.inputs[6].tensor
        with F.ensure_context():
            outputs = driver._run(
                tokens_in,
                offsets_in,
                drafts_in,
                kv_collections=[_stub_leaf()],
                draft_kv_collections=[_stub_leaf()],
                passthrough_kv={},
                return_n_logits=n_logits_in,
                seed=ops.constant(0, DType.uint64, _CPU),
                temperature=ops.constant(0.0, DType.float32, _CPU),
                top_k=ops.constant(1, DType.int64, _CPU),
                max_k=ops.constant(1, DType.int64, _CPU),
                top_p=ops.constant(1.0, DType.float32, _CPU),
                min_top_p=ops.constant(1.0, DType.float32, _CPU),
                batch_context_lengths=[
                    ops.constant(np.zeros(1, np.int64), DType.int64, _CPU)
                ],
                extra={"logits": logits_in},
                draft_scores=scores_in,
                draft_score_coeffs=coeffs_in,
            )
        # The batch field the proposer read, as the graph's last output.
        assert len(seen_lengths) == 1
        graph.output(*outputs, seen_lengths[0].graph_values[0])

    # The step emits the head-free scores -- one row per batch row, one
    # column per draft pass -- ahead of the zeroed selection.
    assert len(outputs) == 5
    scores, selection = outputs[3], outputs[4]
    assert scores.shape[0] == "batch_size"
    assert scores.shape[1] == _K
    assert selection.shape[0] == "batch_size"

    # One no-proposal row and one live row, at the full width K.
    drafts = np.arange(2 * _K, dtype=np.int64).reshape(2, _K) + 200
    drafts[0] = MAGIC_DRAFT_TOKEN_ID
    draft_scores = np.full((2, _K), -5.0, dtype=np.float32)
    draft_scores[1, :] = 5.0
    coeffs = np.array([1.0] + [0.0] * _K, dtype=np.float32)
    logits = np.zeros((2 * (_K + 1), _VOCAB), dtype=np.float32)
    for r in range(2 * (_K + 1)):
        logits[r, 100 + r // (_K + 1) * 10] = 10.0
    buffers = [
        Buffer.from_numpy(np.array([100, 101, 102], dtype=np.int64)),
        Buffer.from_numpy(np.array([0, 1, 3], dtype=np.uint32)),
        Buffer.from_numpy(drafts),
        Buffer.from_numpy(logits),
        Buffer.from_numpy(np.array([_K + 1], dtype=np.int64)),
        Buffer.from_numpy(draft_scores),
        Buffer.from_numpy(coeffs),
    ]
    model = InferenceSession(devices=[CPU()]).load(graph)
    results = [out.to_numpy() for out in model.execute(*buffers)]

    # The prefill read the merged counts: the no-proposal row merged all
    # K filler slots on the full-width step, not the selection's zero.
    np.testing.assert_array_equal(results[-1], [_K, _K])
    # The engine-facing selection zeroes the no-proposal row.
    np.testing.assert_array_equal(results[4], [0, _K])

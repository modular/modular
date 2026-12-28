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
"""Checks the verify's per-row prefix gather against its fixed window."""

from __future__ import annotations

import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.graph import (
    BufferType,
    BufferValue,
    DeviceRef,
    Dim,
    TensorType,
    TensorValue,
)
from max.nn import Module
from max.nn.kv_cache import (
    KVCacheInputsPerDevice,
    MHAKVCacheParams,
    RecurrentLeafInputs,
    RecurrentStateInputsPerDevice,
    RecurrentStateRegion,
)
from max.nn.outputs import LogitRows, TapSpec
from max.nn.sequential import ModuleList
from max.pipelines.architectures.qwen3_5_modulev3 import spec_adapters
from max.pipelines.architectures.qwen3_5_modulev3.model_config import (
    Qwen3_5Config,
)
from max.pipelines.architectures.qwen3_5_modulev3.qwen3_5 import (
    Qwen3_5TextModel,
)
from max.pipelines.lib.output_tail import LogitsHead, TapRecorder, no_norm
from max.pipelines.speculative.block_driver import BlockBatch
from max.pipelines.speculative.draft_prefix import merge_draft_prefixes
from max.tensor import Tensor
from max.tensor.sharding import DeviceMesh

_MESH = DeviceMesh((CPU(),), (1,), ("tp",))
_CPU = DeviceRef.CPU()
_WIDTH = 2
_ROWS = 9
_BATCH = 2


def _kv(
    blocks: BufferValue, value: TensorValue
) -> KVCacheInputsPerDevice[TensorValue, BufferValue]:
    return KVCacheInputsPerDevice(
        kv_blocks=blocks,
        cache_lengths=value,
        lookup_table=value,
        max_prompt_length=value,
        max_cache_length=value,
        page_stride=value,
    )


def _state_leaf(
    pool: BufferValue, ids: TensorValue
) -> RecurrentLeafInputs[TensorValue, BufferValue]:
    return RecurrentLeafInputs(pool=pool, live_row_ids=ids)


class _MarkedModel(Qwen3_5TextModel):
    """A model whose hidden states mark each merged row with its index.

    Skips the parent ``__init__``, which builds full checkpoint weights.
    """

    def __init__(self) -> None:
        # Skips the weight-building parent __init__; the attributes set
        # here are the whole surface the verify reads.
        self.config = Qwen3_5Config(
            hidden_size=1,
            num_attention_heads=1,
            num_key_value_heads=1,
            num_hidden_layers=1,
            rope_theta=1e7,
            rope_scaling_params=None,
            max_seq_len=1024,
            intermediate_size=1,
            interleaved_rope_weights=True,
            vocab_size=1,
            dtype=DType.float32,
            model_quantization_encoding=None,
            kv_params=MHAKVCacheParams(
                dtype=DType.float32,
                devices=[_CPU],
                n_kv_heads=1,
                head_dim=1,
                num_layers=1,
                page_size=1,
            ),
            attention_multiplier=1.0,
            devices=[_CPU],
        )
        self.linear_layer_indices: list[int] = []
        self.layers = ModuleList()

    @property
    def mesh(self) -> DeviceMesh:
        return _MESH

    def hidden_states(
        self,
        tokens: Tensor,
        input_row_offsets: Tensor,
        kv_collection: object,
        state: object,
        *,
        vision: object = None,
        position_ids: object = None,
        recorder: TapRecorder,
        subgraphs: bool = True,
    ) -> Tensor:
        del input_row_offsets, kv_collection, state, vision, position_ids
        # The caller passes arange, so each row's token id is its index.
        marked = tokens.cast(DType.float32).reshape([*tokens.shape, 1])
        return recorder(0, marked)

    def logits_head(self) -> LogitsHead:
        def project(h: Tensor) -> Tensor:
            return h.cast(DType.float32)

        return LogitsHead(norm=no_norm, project=project)


class _Verify(Module[..., Tensor]):
    """Runs the adapter's verify over a batch the graph inputs fill."""

    def __init__(self, model: _MarkedModel) -> None:
        self.model = model

    def forward(
        self,
        merged_tokens: Tensor,
        merged_offsets: Tensor,
        draft_tokens: Tensor,
        kv_blocks: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
    ) -> Tensor:
        return _verify_logits(
            self.model,
            merged_tokens.__tensorvalue__(),
            merged_offsets.__tensorvalue__(),
            draft_tokens.__tensorvalue__(),
            kv_blocks.__buffervalue__(),
            return_n_logits.__tensorvalue__(),
            verify_lengths.__tensorvalue__(),
        )


def _verify_logits(
    model: _MarkedModel,
    tokens_value: TensorValue,
    offsets_value: TensorValue,
    draft_tokens: TensorValue,
    blocks: BufferValue,
    return_n_logits: TensorValue,
    verify_lengths: TensorValue,
    data_parallel_splits: TensorValue | None = None,
    merged_live_ends: TensorValue | None = None,
) -> Tensor:
    """Runs the adapter's verify over one batch of graph values."""
    state = spec_adapters.Qwen3_5RecurrentState(
        model,
        (
            RecurrentStateRegion(
                leaf_id="ring",
                num_layers=1,
                row_shape=(1, 1),
                dtype=DType.bfloat16,
                scratch=True,
            ),
        ),
    )
    kv = [_kv(blocks, tokens_value)]
    state_leaf = _state_leaf(blocks, tokens_value)
    batch = BlockBatch(
        tokens=tokens_value,
        input_row_offsets=offsets_value,
        draft_tokens=draft_tokens,
        kv_collections=kv,
        draft_kv_collections=kv,
        passthrough_kv={
            "state": [
                RecurrentStateInputsPerDevice(
                    leaves=(state_leaf, state_leaf, state_leaf)
                )
            ]
        },
        return_n_logits=return_n_logits,
        devices=[_CPU],
        signal_buffers=[],
        ep_inputs=None,
        merged_tokens=tokens_value,
        merged_offsets=offsets_value,
        merged_offsets_per_dev=[offsets_value],
        host_merged_offsets=None,
        data_parallel_splits=data_parallel_splits,
        data_parallel_degree=1,
        batch_context_lengths=[],
        vision_embeddings=[],
        vision_scatter_indices=[],
        extra={},
        num_accepted=None,
        verify_lengths=verify_lengths,
        block_size=_WIDTH,
        merged_live_ends=merged_live_ends,
    )
    verified = spec_adapters._verify(
        state,
        TapSpec((0,), rows=LogitRows.ALL, per_device=True),
        batch,
    )
    return Tensor.from_graph_value(verified.logits)


class _AnchoredVerify(Module[..., Tensor]):
    """Runs the per-row driver's merge, then the adapter's verify.

    One replica's splits select the anchored merge, which pads rows with
    the unspent budget as filler behind their live ends.
    """

    def __init__(self, model: _MarkedModel) -> None:
        self.model = model

    def forward(
        self,
        prompt_tokens: Tensor,
        prompt_offsets: Tensor,
        draft_tokens: Tensor,
        kv_blocks: Tensor,
        return_n_logits: Tensor,
        verify_lengths: Tensor,
        data_parallel_splits: Tensor,
    ) -> Tensor:
        drafts = draft_tokens.__tensorvalue__()
        lengths = verify_lengths.__tensorvalue__()
        splits = data_parallel_splits.__tensorvalue__()
        merged_tokens, merged_offsets, live_ends = merge_draft_prefixes(
            prompt_tokens.__tensorvalue__(),
            prompt_offsets.__tensorvalue__(),
            drafts,
            lengths,
            Dim(_BATCH * _WIDTH),
            splits,
        )
        return _verify_logits(
            self.model,
            merged_tokens.rebind(["merged_seq_len"]),
            merged_offsets.rebind(["input_row_offsets_len"]),
            drafts,
            kv_blocks.__buffervalue__(),
            return_n_logits.__tensorvalue__(),
            lengths,
            splits,
            live_ends,
        )


def _run_verify(verify_lengths: list[int]) -> np.ndarray:
    model = _MarkedModel()
    run = _Verify(model).compile(
        TensorType(DType.int64, ["merged_seq_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", "num_steps"], _CPU),
        BufferType(DType.int64, ["kv_blocks"], _CPU),
        TensorType(DType.int64, ["return_n_logits"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
    )
    tokens = np.arange(_ROWS, dtype=np.int64)
    offsets = np.array([0, 4, _ROWS], dtype=np.uint32)
    drafts = np.zeros((_BATCH, _WIDTH), dtype=np.int64)
    blocks = np.zeros(_ROWS, dtype=np.int64)
    n_logits = np.array([_WIDTH + 1], dtype=np.int64)
    lengths = np.array(verify_lengths, dtype=np.int32)
    logits = run(
        Tensor.from_dlpack(tokens),
        Tensor.from_dlpack(offsets),
        Tensor.from_dlpack(drafts),
        Tensor.from_dlpack(blocks),
        Tensor.from_dlpack(n_logits),
        Tensor.from_dlpack(lengths),
    )
    return np.from_dlpack(logits)


def test_the_verify_gathers_each_rows_verified_prefix() -> None:
    """A per-row verify reads only the rows the row's drafts occupy.

    Row ``r`` verifies ``k_r`` drafts, so its window ends with the anchor
    and those ``k_r`` rows; the slots past ``k_r`` repeat the last real
    row, never the next request's window.
    """
    logits = _run_verify([0, 2])
    rows = logits[:, 0].astype(np.int32)
    # Request 0 verifies nothing: its anchor row repeats. Request 1
    # verifies 2 of its 3 rows and pads with the last one.
    np.testing.assert_array_equal(rows, [3, 3, 3, 6, 7, 8])


def test_the_verify_at_full_width_gathers_the_uniform_rows() -> None:
    """Per-row verify at full width equals the uniform last-K+1 gather."""
    logits = _run_verify([_WIDTH, _WIDTH])
    rows = logits[:, 0].astype(np.int32)
    np.testing.assert_array_equal(rows, [1, 2, 3, 6, 7, 8])


def test_the_verify_reads_the_live_rows_past_a_no_proposal_row() -> None:
    """Each row's prefix ends at its live end, not at the filler.

    Request 0 has no proposal, so one replica's budget of four drafts
    keeps two and the anchored merge pads request 0 with the other two.
    """
    run = _AnchoredVerify(_MarkedModel()).compile(
        TensorType(DType.int64, ["prompt_len"], _CPU),
        TensorType(DType.uint32, ["input_row_offsets_len"], _CPU),
        TensorType(DType.int64, ["batch_size", _WIDTH], _CPU),
        BufferType(DType.int64, ["kv_blocks"], _CPU),
        TensorType(DType.int64, ["return_n_logits"], _CPU),
        TensorType(DType.int32, ["batch_size"], _CPU),
        TensorType(DType.int64, [2], _CPU),
    )
    logits = run(
        Tensor.from_dlpack(np.array([100, 101], dtype=np.int64)),
        Tensor.from_dlpack(np.array([0, 1, 2], dtype=np.uint32)),
        Tensor.from_dlpack(np.array([[200, 201], [210, 211]], dtype=np.int64)),
        Tensor.from_dlpack(np.zeros(_ROWS, dtype=np.int64)),
        Tensor.from_dlpack(np.array([_WIDTH + 1], dtype=np.int64)),
        Tensor.from_dlpack(np.array([0, _WIDTH], dtype=np.int32)),
        Tensor.from_dlpack(np.array([0, _BATCH], dtype=np.int64)),
    )
    rows = np.from_dlpack(logits)[:, 0].astype(np.int64)
    # Reading to the span end would give request 0 [200, 200, 200].
    np.testing.assert_array_equal(rows, [100, 100, 100, 101, 210, 211])

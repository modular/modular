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
"""The MTP proposer's per-row prefill, and the rollback's charge plan.

The proposer-level cases drive ``Qwen3_5MTPProposer.prefill`` through a
compiled wrapper module: the fixture's modules hold declared parameters, so
the prefill cannot run outside a compiled graph. The rollback case is pure
arithmetic over the plan helpers, the way ``qwen3_5/test_state_rollback.py``
drives them.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import partial

import ml_dtypes
import numpy as np
import pytest
import torch
from max import functional as F
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Dim, Graph, TensorType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.architectures.mtp_qwen3_5_modulev3 import Qwen3_5MTP
from max.pipelines.architectures.qwen3_5_modulev3.model_config import (
    Qwen3_5Config,
)
from max.pipelines.architectures.qwen3_5_modulev3.qwen3_5 import (
    Qwen3_5TextModel,
)
from max.pipelines.architectures.qwen3_5_modulev3.spec_adapters import (
    Qwen3_5MTPProposer,
    _prompt_chunk,
)
from max.pipelines.speculative._tensor_compat import as_tensors
from max.pipelines.speculative.block_driver import (
    batch_verify_width,
    batch_verify_width_scalar,
)
from max.pipelines.speculative.draft_prefix import verify_rows
from max.pipelines.speculative.driver import (
    DistributedInputs,
    SequentialBatch,
    verify_width_scalar_of,
)
from max.pipelines.speculative.gated_delta_rollback import window_row_plan
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.sharding import BufferLayout, DeviceMesh
from mtp_fixtures import embedding_first_selector

# Real head geometry, shrunk where the head does not care: the same widths
# qwen3_5/test_mtp_forward.py stages on GPU.
HIDDEN = 256
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 64
INTERMEDIATE = 512
VOCAB = 128
EPS = 1e-6
K = 3
B = 3
PAGE_SIZE = 128

_CPU = DeviceRef.CPU()
_MESH = DeviceMesh((CPU(),), (1,), ("tp",))


def _config() -> Qwen3_5Config:
    """The target's config at the tiny fixture's widths, one full layer."""
    kv_params = MHAKVCacheParams(
        dtype=DType.bfloat16,
        devices=[_CPU],
        n_kv_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        num_layers=1,
        page_size=PAGE_SIZE,
    )
    return Qwen3_5Config(
        hidden_size=HIDDEN,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        num_hidden_layers=1,
        rope_theta=1e7,
        rope_scaling_params=None,
        max_seq_len=512,
        intermediate_size=INTERMEDIATE,
        interleaved_rope_weights=True,
        vocab_size=VOCAB,
        dtype=DType.bfloat16,
        model_quantization_encoding=None,
        kv_params=kv_params,
        norm_dtype=DType.bfloat16,
        rms_norm_eps=EPS,
        attention_multiplier=float(HEAD_DIM) ** -0.5,
        devices=[_CPU],
        layer_types=["full_attention"],
        partial_rotary_factor=0.25,
        use_subgraphs=False,
    )


def _load(
    module: Module[..., Tensor] | Qwen3_5MTP | Qwen3_5TextModel,
    rng: np.random.Generator,
) -> None:
    """Seeds a module's weights through the ModuleV3 ``load_state_dict``.

    Loading before the graph is built is required, not incidental:
    ``load_state_dict`` assigns each weight its fully-qualified name, and
    without that every submodule contributes a ``Weight`` called ``weight``
    and the graph rejects the second one.
    """
    state: dict[str, torch.Tensor] = {}
    for name, weight in module.parameters:
        shape = tuple(int(d) for d in weight.shape)
        value = (
            embedding_first_selector(HIDDEN)
            if name.endswith("fc.weight")
            # Small, so ``(1 + w)`` keeps the norms near unity and the
            # block stays numerically well behaved.
            else rng.normal(0.0, 0.02, shape).astype(np.float32)
        )
        state[name] = torch.from_numpy(value).to(torch.bfloat16)
    module.load_state_dict(
        {name: Tensor.from_dlpack(value) for name, value in state.items()},
        auto_cast=True,
    )


@pytest.fixture(scope="module")
def proposer() -> Qwen3_5MTPProposer:
    """The proposer the adapter builds, over seeded CPU modules."""
    config = _config()
    with F.lazy(), default_dtype(DType.bfloat16), default_device(_MESH):
        head = Qwen3_5MTP(config)
        model = Qwen3_5TextModel(config)
    _load(head, np.random.default_rng(7))
    _load(model, np.random.default_rng(8))
    return Qwen3_5MTPProposer(head, model)


def _batch(
    *, verify_lengths: Tensor | None
) -> SequentialBatch[Tensor, Tensor, Tensor]:
    """A one-device sequential batch over the merged verify window."""
    offsets = Tensor.from_dlpack(np.array([0, 4, 6, 7], dtype=np.uint32))
    return SequentialBatch(
        tokens=Tensor.from_dlpack(np.zeros(1, dtype=np.int64)),
        input_row_offsets=offsets,
        draft_tokens=Tensor.from_dlpack(np.zeros((B, K), dtype=np.int64)),
        signal_buffers=[],
        kv_collections=[],
        draft_kv_collections=[],
        passthrough_kv={},
        draft_cache_lengths=[],
        distributed=DistributedInputs(
            host_input_row_offsets=offsets,
            host_merged_offsets=offsets,
            host_query_offsets=offsets,
            data_parallel_splits=Tensor.from_dlpack(
                np.array([0, B], dtype=np.int64)
            ),
        ),
        return_n_logits=Tensor.from_dlpack(np.array([K + 1], dtype=np.int64)),
        batch_context_lengths=[],
        ep_inputs=None,
        devices=[_CPU],
        data_parallel_degree=1,
        vision_embeddings=[],
        vision_scatter_indices=[],
        merged_tokens=Tensor.from_dlpack(np.zeros(1, dtype=np.int64)),
        merged_offsets=offsets,
        merged_offsets_per_dev=[offsets],
        query_offsets_per_dev=[offsets],
        extra={},
        num_accepted=Tensor.from_dlpack(np.zeros(B, dtype=np.int64)),
        verify_lengths=verify_lengths,
        prompt_chunk=None,
    )


def _kv_values(kv_blocks: Tensor, rest: list[Tensor]) -> PagedCacheValues:
    """The one-device cache the prefill reads, from the graph's inputs."""
    (
        cache_lengths,
        lookup_table,
        max_prompt_length,
        max_cache_length,
        page_stride,
        dispatch_metadata,
        mixed_step_split,
    ) = rest
    return PagedCacheValues(
        kv_blocks=kv_blocks,
        cache_lengths=cache_lengths,
        lookup_table=lookup_table,
        max_prompt_length=max_prompt_length,
        max_cache_length=max_cache_length,
        page_stride=page_stride,
        attention_dispatch_metadata=dispatch_metadata,
        mixed_step_split=mixed_step_split,
    )


class _Prefill(Module[..., tuple[Tensor, Tensor]]):
    """Runs the proposer's prefill over a batch the graph inputs fill.

    ``per_row`` picks the branch: the per-row arm returns the prefill's
    logits beside the gathered rows they project, the flag-off arm its
    argmax token row with the carried rows.
    """

    def __init__(self, proposer: Qwen3_5MTPProposer, per_row: bool) -> None:
        self.proposer = proposer
        self.per_row = per_row

    def forward(
        self,
        tokens: Tensor,
        target_hidden: Tensor,
        kv_blocks: Tensor,
        cache_lengths: Tensor,
        lookup_table: Tensor,
        max_prompt_length: Tensor,
        max_cache_length: Tensor,
        page_stride: Tensor,
        dispatch_metadata: Tensor,
        mixed_step_split: Tensor,
        verify_lengths: Tensor,
    ) -> tuple[Tensor, Tensor]:
        kv = _kv_values(
            kv_blocks,
            [
                cache_lengths,
                lookup_table,
                max_prompt_length,
                max_cache_length,
                page_stride,
                dispatch_metadata,
                mixed_step_split,
            ],
        )
        batch = replace(
            _batch(verify_lengths=verify_lengths if self.per_row else None),
            draft_kv_collections=[kv],
        )
        assert batch.distributed is not None
        proposed = self.proposer.prefill(batch, tokens, [target_hidden])
        if self.per_row:
            assert proposed.logits is not None
            # The same rows through the flag-off projection, in this
            # graph so the case compares like numerics.
            rows = F.gather(
                Tensor.from_shard_values(
                    list(proposed.hidden), self.proposer._replicated
                ),
                verify_rows(
                    Tensor.from_shard_values(
                        list(batch.query_offsets_per_dev),
                        self.proposer._replicated,
                    ),
                    as_tensors(batch.return_n_logits),
                    lengths=as_tensors(verify_lengths),
                ),
                axis=0,
            )
            return proposed.logits, self.proposer._logits(
                list(rows.local_shards)
            )
        assert proposed.logits is None and proposed.token is not None
        assert proposed.carry
        return proposed.token, proposed.carry[0]


def _kv_input_types() -> list[TensorType | BufferLayout]:
    """The one-device MHA cache's symbolic inputs, in ABI order.

    The blocks are a buffer: the store kernels write the cache in place.
    """
    return [
        BufferLayout(
            DType.bfloat16,
            ["total_num_pages", 2, 1, PAGE_SIZE, KV_HEADS, HEAD_DIM],
            _CPU,
        ),
        TensorType(DType.uint32, ["batch_size"], _CPU),
        TensorType(DType.uint32, ["batch_size", "max_num_pages"], _CPU),
        TensorType(DType.uint32, [1], _CPU),
        TensorType(DType.uint32, [1], _CPU),
        TensorType(DType.int64, [1], _CPU),
        TensorType(DType.int64, [4], _CPU),
        TensorType(DType.uint32, [7], _CPU),
    ]


def _kv_buffers() -> list[np.ndarray]:
    """Runtime buffers for the cache's symbolic inputs.

    Each row has a full page cached, so its new tokens land on its second
    page: the lookup table needs two columns per row. With one column the
    store kernel reads past the table and writes a garbage block.
    """
    pages_per_row = 2
    return [
        np.zeros(
            (B * pages_per_row, 2, 1, PAGE_SIZE, KV_HEADS, HEAD_DIM),
            dtype=np.uint16,
        ),
        np.array([PAGE_SIZE] * B, dtype=np.uint32),
        np.arange(B * pages_per_row, dtype=np.uint32).reshape(B, pages_per_row),
        np.array([PAGE_SIZE], dtype=np.uint32),
        np.array([PAGE_SIZE], dtype=np.uint32),
        np.array([PAGE_SIZE * 2 * KV_HEADS * HEAD_DIM], dtype=np.int64),
        np.array([B, PAGE_SIZE, 1, PAGE_SIZE], dtype=np.int64),
        np.zeros(7, dtype=np.uint32),
    ]


def _bf16(value: np.ndarray) -> Tensor:
    """A bf16 tensor from float32 data, at the data's own shape."""
    return Tensor.from_dlpack(
        torch.from_numpy(value.astype(np.float32)).to(torch.bfloat16)
    )


def _run_prefill(
    proposer: Qwen3_5MTPProposer,
    tokens: np.ndarray,
    target_hidden: np.ndarray,
    verify_lengths: np.ndarray,
    *,
    per_row: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Compiles the wrapper and runs one prefill, returning its outputs."""
    run = _Prefill(proposer, per_row).compile(
        TensorType(DType.int64, ["merged_seq_len"], _CPU),
        TensorType(DType.bfloat16, ["merged_seq_len", HIDDEN], _CPU),
        *_kv_input_types(),
        TensorType(DType.int32, ["batch_size"], _CPU),
    )
    buffers = [
        Tensor.from_dlpack(tokens),
        _bf16(target_hidden),
        *(
            Tensor.from_dlpack(torch.from_numpy(value).view(torch.bfloat16))
            if value.dtype == np.uint16
            else Tensor.from_dlpack(value)
            for value in _kv_buffers()
        ),
        Tensor.from_dlpack(verify_lengths),
    ]
    result, rows = run(*buffers)
    assert isinstance(result, Tensor) and isinstance(rows, Tensor)

    def _read(value: Tensor) -> np.ndarray:
        if value.dtype == DType.bfloat16:
            # DLPack has no bf16, so the bits come back as uint16.
            bits = value.driver_tensor.view(DType.uint16).to_numpy()
            return bits.view(ml_dtypes.bfloat16).astype(np.float32)
        return np.from_dlpack(value).astype(np.float32)

    return _read(result), _read(rows)


def test_mtp_prefill_returns_prefix_logits(
    proposer: Qwen3_5MTPProposer,
) -> None:
    """A per-row prefill returns flat prefix logits, no token or carry.

    The per-row logits equal the flag-off ``_logits`` projection over the
    same rows, so a second norm over the head's normalized output cannot
    slip through.
    """
    rng = np.random.default_rng(9)
    tokens = rng.integers(0, VOCAB, 7, dtype=np.int64)
    target_hidden = rng.normal(0.0, 1.0, (7, HIDDEN))
    lengths = np.array([K, 1, 0], dtype=np.int32)

    logits, expected = _run_prefill(proposer, tokens, target_hidden, lengths)

    # Flat rows at the proposer level: the driver, not the proposer,
    # reshapes them to the [B, K + 1] block.
    assert logits.shape == (B * (K + 1), VOCAB)

    # The wrapper's second output is the flag-off projection over the
    # same rows; a double norm would move it off the branch's logits.
    np.testing.assert_allclose(
        logits,
        expected,
        rtol=1e-2,
        atol=1e-2,
    )


def test_mtp_flag_off_prefill_unchanged(
    proposer: Qwen3_5MTPProposer,
) -> None:
    """Without per-row the prefill returns no logits and the tip's token.

    The wrapper returns the branch's argmax token row, so the case pins
    that the flag-off arm still gathers its own carry and token rather
    than logits.
    """
    rng = np.random.default_rng(10)
    tokens = rng.integers(0, VOCAB, 7, dtype=np.int64)
    target_hidden = rng.normal(0.0, 1.0, (7, HIDDEN))

    token_row, carried = _run_prefill(
        proposer,
        tokens,
        target_hidden,
        np.zeros(B, dtype=np.int32),
        per_row=False,
    )

    # One argmax token per request, the tip's flag-off output, and the
    # carry the branch gathered itself.
    assert token_row.shape == (B,)
    assert token_row.min() >= 0 and token_row.max() < VOCAB
    assert carried.shape == (B, HIDDEN)


def _plan(
    merged_offsets: list[int],
    num_accepted: list[int],
    merged_drafts: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Runs ``window_row_plan`` over per-row merged counts, on CPU."""
    types = [
        TensorType(DType.uint32, [len(merged_offsets)], device=_CPU),
        TensorType(DType.int64, ["batch_size"], device=_CPU),
        TensorType(DType.int64, [], device=_CPU),
        TensorType(DType.int64, ["batch_size"], device=_CPU),
    ]
    with Graph("window_plan", input_types=types) as graph:
        offsets, accepted, k, drafts = (value.tensor for value in graph.inputs)
        rows, replay_offsets = window_row_plan(
            offsets,
            accepted,
            k,
            Dim((len(merged_offsets) - 1) * (K + 1)),
            _CPU,
            drafts,
        )
        graph.output(rows, replay_offsets)

    model = InferenceSession(devices=[CPU()]).load(graph)
    outputs = model.execute(
        Buffer.from_numpy(np.array(merged_offsets, dtype=np.uint32)),
        Buffer.from_numpy(np.array(num_accepted, dtype=np.int64)),
        Buffer.from_numpy(np.array(K, dtype=np.int64)),
        Buffer.from_numpy(np.array(merged_drafts, dtype=np.int64)),
    )
    return outputs[0].to_numpy(), outputs[1].to_numpy()


def test_mtp_rollback_charge_plan() -> None:
    """Each row is charged the drafts it merged, never a wrapped count.

    A no-proposal prompt row on a full-width step merges all K filler
    slots, so its prompt token commits.
    """
    # A count wider than a short row's window would go negative; the
    # clamp keeps it at zero, never a wrapped offset.
    rows, offsets = _plan([0, 1, 4], [0, 1], [2, 2])
    assert list(offsets) == [0, 0, 2]
    assert list(rows[:2]) == [4, 5]

    # A no-proposal prompt row on a full-width step merges all K filler
    # slots, so its prompt token commits.
    rows, offsets = _plan([0, 4, 8], [0, 1], [K, K])
    # Row 0 replays its one committed prompt row; row 1 its own count.
    assert list(offsets) == [0, 1, 3]
    assert list(rows[:3]) == [0, 4, 5]


def test_mtp_prompt_chunk_reads_the_batch() -> None:
    """A sequential batch's prompt-chunk flag reaches the adapter."""
    with Graph(
        "prompt_chunk", input_types=[TensorType(DType.bool, [], _CPU)]
    ) as graph:
        flag = graph.inputs[0].tensor
        batch = SequentialBatch(
            tokens=flag,
            input_row_offsets=flag,
            draft_tokens=flag,
            signal_buffers=[],
            kv_collections=[],
            draft_kv_collections=[],
            passthrough_kv={},
            draft_cache_lengths=[],
            return_n_logits=flag,
            distributed=None,
            batch_context_lengths=[],
            ep_inputs=None,
            devices=[_CPU],
            data_parallel_degree=1,
            vision_embeddings=[],
            vision_scatter_indices=[],
            merged_tokens=flag,
            merged_offsets=flag,
            merged_offsets_per_dev=[flag],
            query_offsets_per_dev=[flag],
            extra={},
            num_accepted=flag,
            verify_lengths=None,
            prompt_chunk=flag,
        )
        assert _prompt_chunk(batch) is flag
        graph.output()


def test_mtp_verify_width_reads_the_batch_not_the_buffer() -> None:
    """The driver stages the state kernels' width on the batch, so it wins
    over the draft buffer's width, which stays K on every step."""
    with Graph(
        "verify_width",
        input_types=[
            TensorType(DType.int64, ["batch_size", "num_steps"], _CPU)
        ],
    ) as graph:
        drafts = graph.inputs[0].tensor
        batch = SequentialBatch(
            tokens=drafts,
            input_row_offsets=drafts,
            draft_tokens=drafts,
            signal_buffers=[],
            kv_collections=[],
            draft_kv_collections=[],
            passthrough_kv={},
            draft_cache_lengths=[],
            return_n_logits=drafts,
            distributed=None,
            batch_context_lengths=[],
            ep_inputs=None,
            devices=[_CPU],
            data_parallel_degree=1,
            vision_embeddings=[],
            vision_scatter_indices=[],
            merged_tokens=drafts,
            merged_offsets=drafts,
            merged_offsets_per_dev=[drafts],
            query_offsets_per_dev=[drafts],
            extra={},
            num_accepted=drafts,
            verify_lengths=None,
            verify_width=Dim(0),
        )
        # A context step, a draft-packing step, and a narrowed staged value.
        for budget, want in ((Dim(0), 0), (Dim(K), K), (Dim(2), 2)):
            assert (
                batch_verify_width(replace(batch, verify_width=budget)) == want
            )
        # A step without a per-row width keeps the draft buffer's width.
        assert batch_verify_width(replace(batch, verify_width=None)) == Dim(
            "num_steps"
        )
        graph.output()


@pytest.fixture(scope="module")
def verify_width_scalar_models() -> Callable[[Dim | None], Model]:
    """One compiled width-scalar graph per ``verify_width`` value."""
    models: dict[Dim | None, Model] = {}

    def build(verify_width: Dim | None) -> Model:
        with Graph(
            "verify_width_scalar",
            input_types=[
                TensorType(DType.int64, ["total_seq_len"], _CPU),
                TensorType(DType.int64, ["merged_seq_len"], _CPU),
                TensorType(DType.int64, ["batch_size", "num_steps"], _CPU),
            ],
        ) as graph:
            prompt, merged, drafts = (value.tensor for value in graph.inputs)
            packed = merged.shape[0] - prompt.shape[0]
            batch = SequentialBatch(
                tokens=prompt,
                input_row_offsets=drafts,
                draft_tokens=drafts,
                signal_buffers=[],
                kv_collections=[],
                draft_kv_collections=[],
                passthrough_kv={},
                draft_cache_lengths=[],
                return_n_logits=drafts,
                distributed=None,
                batch_context_lengths=[],
                ep_inputs=None,
                devices=[_CPU],
                data_parallel_degree=1,
                vision_embeddings=[],
                vision_scatter_indices=[],
                merged_tokens=merged,
                merged_offsets=drafts,
                merged_offsets_per_dev=[drafts],
                query_offsets_per_dev=[drafts],
                extra={},
                num_accepted=None,
                verify_lengths=drafts,
                verify_width=verify_width,
                verify_width_scalar=(
                    None
                    if verify_width is None
                    else partial(verify_width_scalar_of, packed, Dim(K))
                ),
            )
            graph.output(batch_verify_width_scalar(batch, _CPU))
        return InferenceSession(devices=[CPU()]).load(graph)

    def get(verify_width: Dim | None) -> Model:
        if verify_width not in models:
            models[verify_width] = build(verify_width)
        return models[verify_width]

    return get


def test_mtp_verify_width_scalar_reads_the_packed_count(
    verify_width_scalar_models: Callable[[Dim | None], Model],
) -> None:
    """A per-row batch's width scalar reads the packed count on the device.

    The width's own dim is a host range's extent, which faults as a device
    scalar, so a drafting step reads K off the packed rows and a context
    step zero.
    """

    def width(
        verify_width: Dim | None, prompt_len: int, merged_len: int
    ) -> int:
        out = verify_width_scalar_models(verify_width).execute(
            Buffer.from_numpy(np.zeros(prompt_len, dtype=np.int64)),
            Buffer.from_numpy(np.zeros(merged_len, dtype=np.int64)),
            Buffer.from_numpy(np.zeros((B, K), dtype=np.int64)),
        )[0]
        return int(out.to_numpy().reshape(-1)[0])

    # A drafting step reads K; a step that packs nothing reads zero even
    # though the batch stages K; flag-off keeps the buffer's own width.
    assert width(Dim(K), 5, 5 + B * K) == K
    assert width(Dim(K), B, B) == 0
    assert width(None, 5, 5 + B * K) == K

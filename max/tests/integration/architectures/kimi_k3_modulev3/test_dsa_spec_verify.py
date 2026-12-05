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
"""The gated DSA layer under a speculative verify: 1+K rows in one step.

Grades two properties against a stepwise oracle (the same rows decoded one
single-row step at a time): per-row causality -- one wide step equals the
``1 + K`` single-row steps it replaces -- and positional state -- rows past
the accepted length are never selected or read by the next step.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pytest
from max import functional as F
from max import tree
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kv_cache import (
    MIXED_STEP_SPLIT_SIZE,
    PACKED_PAGE_STRIDE,
    KVCacheInputsPerDevice,
    MLAAttnKey,
    MLAKVCacheParams,
    MultiKVCacheParams,
    padded_lut_cols,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.dsa_attention import (
    KimiK3DSAAttention,
)
from max.pipelines.architectures.kimi_k3_modulev3.layers.mla_attention import (
    kimi_k3_nope_freqs_cis,
)
from max.pipelines.architectures.kimi_k3_modulev3.state_cache import (
    ATTN_CACHE_KEY,
    INDEXER_CACHE_KEY,
    indexer_cache_params,
    sparse_mla_cache,
)
from max.support.math import ceildiv
from max.tensor import Tensor, default_device, default_dtype
from max.tensor.realization_context import ensure_context

# K3.1's latent and indexer geometry. Only the hidden width shrinks: the fused
# MLA kernels bind the 576-wide latent as it is, the indexer's head is 128 wide
# because its FP8 activation quantization blocks on 128, and 12 query heads is
# what one rank holds at TP8.
_HIDDEN = 512
_Q_LORA_RANK = 1536
_KV_LORA_RANK = 512
_QK_NOPE_HEAD_DIM = 128
_QK_ROPE_HEAD_DIM = 64
_V_HEAD_DIM = 128
_HEADS = 12
_INDEX_NUM_HEADS = 32
_INDEX_HEAD_DIM = 128
# The served selection width is 2048. A small one keeps the fixture's pools and
# its top-k cheap while still making the selection real: the top-k kernel takes
# any width in [1, 2048], and every visible position is returned when the
# context fits inside it.
_INDEX_TOPK = 32
_PAGE_SIZE = 128
_KV_HEAD_DIM = _KV_LORA_RANK + _QK_ROPE_HEAD_DIM
# K3.1's DSpark draft width, so a full verify feeds the anchor plus five drafts.
_NUM_DRAFT_TOKENS = 5
_VERIFY_ROWS = _NUM_DRAFT_TOKENS + 1
# One context fits inside the selection width (every visible position is
# selected), two sit well past it, and one step window crosses a page boundary.
_CACHE_LENGTHS = (20, 300, 125)
# Rows one step gives each request. One request has no draft to verify, so
# it carries the anchor alone -- a width the batch mixes.
_STEP_ROWS = (6, 1, 6)
_MAX_SEQ_LEN = 512

# Both cache dtypes K3.1 can serve: the FP8 latent is the production one (the
# gated-DSA layers read it through the AMD sparse rows arm, which stages the
# absorbed query in FP8), BF16 is the fallback the same kernels take without
# conversion.
_KV_DTYPES = (DType.bfloat16, DType.float8_e4m3fn)

_TOL_ATTENTION = 2e-2
"""Relative bound for the wide step against the stepwise one: the same kernels
over the same rows, but a different row count per launch changes the split-K
partition count the sparse arm picks."""
_TOL_BITEXACT = 1e-6
"""The bound for "nothing changed": float dust in the relative-error report."""
_MIN_ATTENTION_PEAK = 1e-4
"""Floor a real step's attention output must clear: `_rel_error` reads two
all-zero tensors as a perfect match, so a degenerate step would pass."""

_RNG = np.random.default_rng(20261119)


def _rel_error(got: np.ndarray, want: np.ndarray) -> float:
    """Relative error of ``got`` against ``want``, on the larger peak."""
    scale = max(np.max(np.abs(got)), np.max(np.abs(want)))
    if scale == 0.0:
        return 0.0
    return float(np.max(np.abs(got - want)) / scale)


def _zeros(shape: tuple[int, ...], dtype: DType, device: Accelerator) -> Tensor:
    """A real zero-filled device tensor of any rank.

    ``Tensor.zeros`` traces a broadcast the interpreter caps below a cache
    block's rank, so the bytes are loaded and reinterpreted instead.
    """
    raw = np.zeros((*shape[:-1], shape[-1] * dtype.size_in_bytes), np.uint8)
    buf = Buffer.from_dlpack(raw).to(device).view(dtype=dtype, shape=shape)
    return Tensor(storage=buf)


class _Pool:
    """One cache leaf's pages, laid out once and shared by every step.

    Production's cache manager owns this state. Keeping one blocks buffer and
    rebuilding only the per-step metadata lets a later step read what an
    earlier one wrote, and gives the wide step and the stepwise oracle the same
    physical rows for the same positions -- which is what makes their
    selections comparable at all.
    """

    def __init__(
        self,
        params: MLAKVCacheParams,
        blocks_per_request: Sequence[int],
        device: Accelerator,
    ) -> None:
        self.params = params
        self._device = device
        total = sum(blocks_per_request)
        self.blocks = _zeros(
            (total + 1, *params.shape_per_block), params.dtype, device
        )
        self.scales = (
            _zeros(
                (total + 1, *params.shape_per_scale_block),
                params.kv_cache_scale_dtype,
                device,
            )
            if params.quantized_kv_cache
            else None
        )
        # The pool's null page backs the lookup table's tail padding: the
        # kernel's SIMD read multiplies every entry by the page stride with no
        # sentinel check, so only the null page keeps that address in bounds.
        cols = padded_lut_cols(max(blocks_per_request))
        self._lut = np.full(
            (len(blocks_per_request), cols), total, dtype=np.uint32
        )
        next_block = 0
        for request, count in enumerate(blocks_per_request):
            self._lut[request, :count] = np.arange(
                next_block, next_block + count, dtype=np.uint32
            )
            next_block += count

    def values(
        self,
        requests: Sequence[int],
        cache_lengths: Sequence[int],
        prompt_lens: Sequence[int],
    ) -> PagedCacheValues:
        """Builds one step's view over the persistent pages.

        ``requests`` selects a sub-batch by position in the layout, so the
        stepwise oracle can drive one request at a time over its own pages.
        """
        assert len(requests) == len(cache_lengths) == len(prompt_lens)
        rows = list(requests)
        lut = self._lut[rows]
        max_prompt = max(prompt_lens)
        max_cache = max(
            cache + prompt
            for cache, prompt in zip(cache_lengths, prompt_lens, strict=True)
        )
        key = self.params.resolve_attn_key(len(rows), max_prompt, max_cache)
        assert isinstance(key, MLAAttnKey)
        device = self._device
        page_stride = Tensor(
            storage=Buffer.from_numpy(np.array([PACKED_PAGE_STRIDE], np.int64))
        )
        with ensure_context():
            return PagedCacheValues(
                kv_blocks=self.blocks,
                cache_lengths=Tensor(
                    storage=Buffer.from_numpy(
                        np.array(cache_lengths, np.uint32)
                    ).to(device)
                ),
                lookup_table=Tensor(
                    storage=Buffer.from_numpy(lut.copy()).to(device)
                ),
                max_prompt_length=Tensor(
                    storage=Buffer.from_numpy(np.array([max_prompt], np.uint32))
                ),
                max_cache_length=Tensor(
                    storage=Buffer.from_numpy(np.array([max_cache], np.uint32))
                ),
                page_stride=page_stride,
                kv_scales=self.scales,
                # The scales share the values' block-id space, so they read the
                # same lookup table and the same packed stride.
                scales_page_stride=page_stride
                if self.scales is not None
                else None,
                scales_lookup_table=(
                    Tensor(storage=Buffer.from_numpy(lut.copy()).to(device))
                    if self.scales is not None
                    else None
                ),
                attention_dispatch_metadata=Tensor(
                    storage=key.pack_into_buffer(device, max_cache)
                ),
                mla_num_partitions=Tensor(
                    storage=Buffer.from_numpy(
                        np.array(
                            [key.num_partitions, key.decode_num_partitions],
                            np.int64,
                        )
                    )
                ),
                # Every paged leaf declares the record; zeros mean no split.
                mixed_step_split=Tensor(
                    storage=Buffer.from_numpy(
                        np.zeros(MIXED_STEP_SPLIT_SIZE, np.uint32)
                    )
                ),
            )


def _kv_params(device: Accelerator, kv_dtype: DType) -> MLAKVCacheParams:
    """The MLA latent leaf a K3.1 build keys for sparse attention."""
    return sparse_mla_cache(
        MLAKVCacheParams(
            dtype=kv_dtype,
            head_dim=_KV_HEAD_DIM,
            num_layers=1,
            devices=[DeviceRef.from_device(device)],
            num_q_heads=_HEADS,
            page_size=_PAGE_SIZE,
            data_parallel_degree=1,
        ),
        index_topk=_INDEX_TOPK,
    )


def _random_weights() -> dict[str, np.ndarray]:
    """One weight draw, shared by every layer a test compares."""
    heads = _HEADS
    shapes = {
        "q_a_proj": (_Q_LORA_RANK, _HIDDEN),
        "q_b_proj": (
            heads * (_QK_NOPE_HEAD_DIM + _QK_ROPE_HEAD_DIM),
            _Q_LORA_RANK,
        ),
        "kv_a_proj_with_mqa": (_KV_LORA_RANK + _QK_ROPE_HEAD_DIM, _HIDDEN),
        "kv_b_proj": (heads * (_QK_NOPE_HEAD_DIM + _V_HEAD_DIM), _KV_LORA_RANK),
        "g_proj": (heads * _V_HEAD_DIM, _HIDDEN),
        "o_proj": (_HIDDEN, heads * _V_HEAD_DIM),
    }
    return {
        name: (_RNG.standard_normal(shape) * 0.05).astype(np.float32)
        for name, shape in shapes.items()
    }


def _load_weight(param: Tensor, values: np.ndarray) -> Tensor:
    """Casts ``values`` into the parameter's dtype."""
    return Tensor(values, dtype=DType.float32).cast(param.dtype)


def _make_layer(
    kv_params: MLAKVCacheParams, weights: dict[str, np.ndarray]
) -> KimiK3DSAAttention:
    """Builds a random-weight gated DSA layer at production head geometry."""
    layer = KimiK3DSAAttention(
        hidden_size=_HIDDEN,
        num_heads=_HEADS,
        qk_nope_head_dim=_QK_NOPE_HEAD_DIM,
        qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
        v_head_dim=_V_HEAD_DIM,
        q_lora_rank=_Q_LORA_RANK,
        kv_lora_rank=_KV_LORA_RANK,
        kv_params=kv_params,
        layer_idx=0,
        index_n_heads=_INDEX_NUM_HEADS,
        index_head_dim=_INDEX_HEAD_DIM,
        index_topk=_INDEX_TOPK,
        index_rope_dim=0,
        indexer_quant_config=None,
    )
    # The layer keeps the checkpoint's three input projections and fuses them
    # in `input_projections`, so each one is loaded where it lives.
    for name in (
        "q_a_proj",
        "kv_a_proj_with_mqa",
        "g_proj",
        "q_b_proj",
        "kv_b_proj",
        "o_proj",
    ):
        projection = getattr(layer, name)
        projection.weight = _load_weight(projection.weight, weights[name])
    layer.q_a_layernorm.weight = _load_weight(
        layer.q_a_layernorm.weight, np.ones(_Q_LORA_RANK, np.float32)
    )
    layer.kv_a_layernorm.weight = _load_weight(
        layer.kv_a_layernorm.weight, np.ones(_KV_LORA_RANK, np.float32)
    )

    indexer = layer.indexer
    indexer_shapes = {
        "wq_b": (_INDEX_NUM_HEADS * _INDEX_HEAD_DIM, _Q_LORA_RANK),
        "wk": (_INDEX_HEAD_DIM, _HIDDEN),
        "weights_proj": (_INDEX_NUM_HEADS, _HIDDEN),
    }
    for name, shape in indexer_shapes.items():
        projection = getattr(indexer, name)
        projection.weight = _load_weight(
            projection.weight,
            (_RNG.standard_normal(shape) * 0.05).astype(np.float32),
        )
    assert indexer.k_norm.weight is not None and indexer.k_norm.bias is not None
    indexer.k_norm.weight = _load_weight(
        indexer.k_norm.weight, np.ones(_INDEX_HEAD_DIM, np.float32)
    )
    indexer.k_norm.bias = _load_weight(
        indexer.k_norm.bias, np.zeros(_INDEX_HEAD_DIM, np.float32)
    )
    return layer


class _DSAStep(Module[..., tuple[Tensor, Tensor]]):
    """One step of the layer, returning its output and its selection.

    The layer's own entry point returns the attention output alone; the
    selection is recomputed beside it from the same inputs, so the test grades
    the rows the attention read rather than inferring them from the output. The
    indexer's K store is positional and idempotent, so the second call writes
    the values the first one did.
    """

    def __init__(
        self,
        layer: KimiK3DSAAttention,
        params: MultiKVCacheParams,
        device: Accelerator,
    ) -> None:
        super().__init__()
        self.layer = layer
        self.params = params
        self.device = device

    def forward(
        self, x: Tensor, input_row_offsets: Tensor, *kv_inputs: Tensor
    ) -> tuple[Tensor, Tensor]:
        inputs = self.params.unflatten_kv_inputs(
            iter(value._graph_value for value in kv_inputs)
        )
        attn = PagedCacheValues.from_upstream(
            tree.leaves(inputs[ATTN_CACHE_KEY], leaf=KVCacheInputsPerDevice),
            x.mapping,
        )
        indexer_kv = PagedCacheValues.from_upstream(
            tree.leaves(inputs[INDEXER_CACHE_KEY], leaf=KVCacheInputsPerDevice),
            x.mapping,
        )
        freqs_cis = kimi_k3_nope_freqs_cis(
            max_seq_len=_MAX_SEQ_LEN,
            qk_rope_head_dim=_QK_ROPE_HEAD_DIM,
            dtype=attn.kv_blocks.dtype,
            device=self.device,
        )
        out = self.layer.forward_sparse_latent_ragged(
            x, attn, input_row_offsets, freqs_cis, indexer_kv
        )
        q_a, _kv, _gate, _fused = self.layer.input_projections(x)
        selection = self.layer.indexer(
            x,
            self.layer.q_a_layernorm(q_a),
            freqs_cis,
            input_row_offsets,
            indexer_kv,
            F.constant(self.layer.layer_idx, DType.uint32, device=CPU()),
            attn,
            MHAMaskVariant.CAUSAL_MASK,
            None,
        )
        return out, selection


class _Served:
    """The layer, its cache tree and the compiled step over them."""

    def __init__(self, device: Accelerator, kv_dtype: DType) -> None:
        self.device = device
        self.attn_params = _kv_params(device, kv_dtype)
        self.indexer_params = indexer_cache_params(
            self.attn_params,
            num_layers=1,
            index_head_dim=_INDEX_HEAD_DIM,
            # The checkpoint's own indexer cache dtypes, as
            # `KimiDSAConfig.indexer_cache_dtypes` resolves them.
            dtypes=(DType.float8_e4m3fn, DType.float32),
        )
        self.params = MultiKVCacheParams.from_params(
            {
                ATTN_CACHE_KEY: self.attn_params,
                INDEXER_CACHE_KEY: self.indexer_params,
            }
        )
        self.layer = _make_layer(self.attn_params, _random_weights())
        step = _DSAStep(self.layer, self.params, device)
        self._run = step.compile(
            TensorType(
                DType.bfloat16,
                shape=["total_seq_len", _HIDDEN],
                device=DeviceRef.from_device(device),
            ),
            TensorType(
                DType.uint32,
                shape=["input_row_offsets_len"],
                device=DeviceRef.from_device(device),
            ),
            *self.params.flattened_kv_inputs(),
        )

    def pools(self) -> tuple[_Pool, _Pool]:
        """A fresh pair of leaves, laid out for the widest step window."""
        per_request = [
            ceildiv(cache + _VERIFY_ROWS, _PAGE_SIZE)
            for cache in _CACHE_LENGTHS
        ]
        return (
            _Pool(self.attn_params, per_request, self.device),
            _Pool(self.indexer_params, per_request, self.device),
        )

    def run(
        self,
        pools: tuple[_Pool, _Pool],
        requests: Sequence[int],
        hidden_rows: Sequence[np.ndarray],
        cache_lengths: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        """Runs one step: request ``requests[i]`` feeds ``hidden_rows[i]``.

        ``cache_lengths[i]`` is that request's committed length; its rows land
        at the consecutive positions after it.

        Returns:
            The step's attention output ``[sum(rows), hidden]`` in ragged order
            and its selection ``[sum(rows), stride]`` in the same order.
        """
        prompt_lens = [rows.shape[0] for rows in hidden_rows]
        total = sum(prompt_lens)
        offsets = np.zeros(len(requests) + 1, np.uint32)
        offsets[1:] = np.cumsum(prompt_lens)
        leaves = [
            *tree.leaves(pools[0].values(requests, cache_lengths, prompt_lens)),
            *tree.leaves(pools[1].values(requests, cache_lengths, prompt_lens)),
        ]
        expected_leaves = len(self.params.flattened_kv_inputs())
        assert len(leaves) == expected_leaves, (
            "the runtime cache leaves must match the compiled input types:"
            f" {len(leaves)} against {expected_leaves}"
        )
        out, selection = self._run(
            Tensor(np.concatenate(list(hidden_rows), axis=0))
            .to(self.device)
            .cast(DType.bfloat16),
            Tensor(offsets, dtype=DType.uint32).to(self.device),
            *leaves,
        )
        assert tuple(out.shape) == (total, _HIDDEN)
        return out.cast(DType.float32).to_numpy(), selection.to_numpy()


def _step_input() -> np.ndarray:
    """The hidden rows every run shares: ``[requests, widest step, hidden]``."""
    return (
        _RNG.standard_normal((len(_CACHE_LENGTHS), max(_STEP_ROWS), _HIDDEN))
        * 0.05
    ).astype(np.float32)


def _wide_run(
    served: _Served, pools: tuple[_Pool, _Pool], rows: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """One ragged step: every request feeds all the rows it owns."""
    requests = list(range(len(_STEP_ROWS)))
    hidden = [rows[request, : _STEP_ROWS[request]] for request in requests]
    return served.run(pools, requests, hidden, _CACHE_LENGTHS)


def _stepwise_run(
    served: _Served, pools: tuple[_Pool, _Pool], rows: np.ndarray
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """The oracle: each row fed as its own single-row decode step."""
    outs: list[np.ndarray] = []
    selections: list[np.ndarray] = []
    for request in range(len(_STEP_ROWS)):
        for row in range(_STEP_ROWS[request]):
            out, selection = served.run(
                pools,
                [request],
                [rows[request, row][None, :]],
                [_CACHE_LENGTHS[request] + row],
            )
            outs.append(out[0])
            selections.append(selection[0])
    return outs, selections


def _selected(selection_row: np.ndarray) -> set[int]:
    """The physical cache rows a selection row names, without its padding."""
    return {int(value) for value in selection_row if value >= 0}


@pytest.mark.parametrize("kv_dtype", _KV_DTYPES, ids=("bf16_kv", "fp8_kv"))
@pytest.mark.compile_on_gpu(
    "the fused sparse MLA and indexer graph ops are not interpreter-bindable"
)
def test_wide_verify_matches_stepwise_decode(kv_dtype: DType) -> None:
    """One 1+K-row step must equal the same rows decoded one at a time.

    The batch mixes a request with no draft to verify (one row) with
    wider ones, and one context sits below the selection width, so
    the indexer selects every visible position there.
    """
    rows = _step_input()
    device = Accelerator()
    with default_device(device), default_dtype(DType.bfloat16):
        served = _Served(device, kv_dtype)
        wide_pools = served.pools()
        wide_out, wide_selection = _wide_run(served, wide_pools, rows)
        step_pools = served.pools()
        step_outs, step_selections = _stepwise_run(served, step_pools, rows)

    flat_rows = [
        (request, row)
        for request, count in enumerate(_STEP_ROWS)
        for row in range(count)
    ]
    assert wide_out.shape == (len(flat_rows), _HIDDEN), wide_out.shape

    mismatched = []
    counts = []
    for index, (request, row) in enumerate(flat_rows):
        wide = _selected(wide_selection[index])
        step = _selected(step_selections[index])
        counts.append(len(wide))
        if wide != step:
            mismatched.append(
                f"request {request} row {row}: wide {sorted(wide)}"
                f" != stepwise {sorted(step)}"
            )
    assert not mismatched, (
        "the wide step's selection is not the per-row causal one:\n"
        + "\n".join(mismatched)
    )

    # The selection is the width the layer declares: below it every visible
    # position is selected (so the count tracks the row's causal bound), above
    # it exactly the width.
    by_row = dict(zip(flat_rows, counts, strict=True))
    assert by_row[(0, 0)] == _CACHE_LENGTHS[0] + 1
    assert by_row[(0, _STEP_ROWS[0] - 1)] == _CACHE_LENGTHS[0] + _STEP_ROWS[0]
    for request in (1, 2):
        for row in range(_STEP_ROWS[request]):
            selected = by_row[(request, row)]
            assert selected == _INDEX_TOPK, (
                f"request {request} row {row} selected {selected}"
                f" rows past the {_INDEX_TOPK}-row width"
            )

    # `_rel_error` is zero for two all-zero tensors, so a degenerate step
    # would read as a perfect match.
    peak = float(np.max(np.abs(wide_out)))
    assert peak > _MIN_ATTENTION_PEAK, (
        f"the step's attention output is degenerate: {peak}"
    )

    err = _rel_error(wide_out, np.stack(step_outs, axis=0))
    assert err < _TOL_ATTENTION, (
        "a 1+K-row verify diverges from the same rows decoded one at a time:"
        f" rel={err}"
    )


# The rollback property is cache-length/positional wiring above the kernel,
# dtype-independent, so it runs at the served FP8 latent only.
@pytest.mark.parametrize("kv_dtype", [DType.float8_e4m3fn], ids=("fp8_kv",))
@pytest.mark.compile_on_gpu(
    "the fused sparse MLA and indexer graph ops are not interpreter-bindable"
)
def test_rejected_rows_are_never_read(kv_dtype: DType) -> None:
    """Stale rows past the accepted length must not reach the next step.

    Both leaves are written at position, so accepting fewer drafts than were
    verified leaves the rejected tokens' latent and indexer K rows in the
    cache. The next decode step must produce what a run that never saw those
    rows produces.
    """
    rows = _step_input()
    accepted = 2
    next_row = (_RNG.standard_normal((1, _HIDDEN)) * 0.05).astype(np.float32)
    next_length = _CACHE_LENGTHS[0] + accepted + 1
    device = Accelerator()
    with default_device(device), default_dtype(DType.bfloat16):
        served = _Served(device, kv_dtype)

        # The run under test: the whole window verified, then one more row.
        wide_pools = served.pools()
        _wide_run(served, wide_pools, rows)
        stale_out, stale_selection = served.run(
            wide_pools, [0], [next_row], [next_length]
        )

        # The plain run: only the accepted prefix ever landed, one row at a
        # time, then the same next row.
        plain_pools = served.pools()
        for row in range(accepted + 1):
            served.run(
                plain_pools,
                [0],
                [rows[0, row][None, :]],
                [_CACHE_LENGTHS[0] + row],
            )
        plain_out, plain_selection = served.run(
            plain_pools, [0], [next_row], [next_length]
        )

        # RED control: accepting the whole window must change the next step,
        # or the comparison could not see which rows were accepted at all.
        all_pools = served.pools()
        _wide_run(served, all_pools, rows)
        all_out, _ = served.run(
            all_pools,
            [0],
            [next_row],
            [_CACHE_LENGTHS[0] + _STEP_ROWS[0]],
        )

    stale = _selected(stale_selection[0])
    plain = _selected(plain_selection[0])
    assert stale == plain, (
        "the step after a rollback selected rows the plain run did not:"
        f" {sorted(stale)} vs {sorted(plain)}"
    )

    # Same all-zero blind spot as above: the plain run must be a real step.
    peak = float(np.max(np.abs(plain_out)))
    assert peak > _MIN_ATTENTION_PEAK, (
        f"the plain run's attention output is degenerate: {peak}"
    )

    err = _rel_error(stale_out, plain_out)
    assert err < _TOL_BITEXACT, (
        "a rejected verify row was selected or read by the next step:"
        f" rel={err}"
    )

    red = _rel_error(all_out, plain_out)
    assert red > _TOL_ATTENTION, (
        "accepting the whole window left the next step unchanged"
        f" (rel={red}); the comparison cannot see which rows were accepted"
    )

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
"""K3.1's indexer selects exactly the keys the checkpoint's semantics select.

The gated DSA layers attend the ``index_topk`` keys this indexer picks, and
nothing else decides which of a long prefix a decode step can see. Below
``index_topk`` visible tokens every position is selected, so no short-context
gate can notice a wrong score, scale, causal bound or remap; this target is
the evidence for the regime where the selection actually ranks. One batched
step covers both sides of the budget, a prefill from an empty cache and a
multi-row verify step, and the reference is the checkpoint's semantics
implemented here in torch: FP8-quantized keys and queries, per-head scoring
weights, per-row causal candidate bounds, and a top ``index_topk`` selection
with ties to the lower position, named as the paged physical rows of the MLA
cache the sparse op gathers. A second case checks the selection repeats
bitwise across launches at the frozen stride a captured decode graph serves
with.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from max import functional as FX
from max.driver import CPU, Accelerator, Buffer
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.attention_mask import MHAMaskVariant
from max.nn.common_layers.kv_cache import PagedCacheValues
from max.nn.kernels import (
    indexer_k_norm_quant_store,
    store_k_cache_ragged,
    store_k_scale_cache_ragged,
)
from max.nn.kv_cache import KVCacheQuantizationConfig, MLAKVCacheParams
from max.pipelines.architectures.deepseekV3_2_modulev3.layers.indexer import (
    Indexer,
    act_quant,
    indexer_act_quant_config,
)
from max.tensor import Tensor, default_device
from test_common.simple_kv_cache import paged_kv_cache_inputs

# K3.1's indexer geometry, from the checkpoint's `dsa_config`.
HIDDEN = 7168
Q_LORA_RANK = 1536
INDEX_N_HEADS = 32
INDEX_HEAD_DIM = 128
INDEX_TOPK = 2048
PAGE_SIZE = 128
# `dsa_config.rms_norm_eps`, the indexer key norm's epsilon.
K_NORM_EPS = 1e-5
# float8_e4m3fn's largest finite value, the quantization group's divisor.
FP8_MAX = 448.0
# The MLA latent cache whose rows the selection names. Only its page layout
# matters here: the sparse op gathers rows of the same layout.
MLA_HEAD_DIM = 512 + 64

# The step: one entry per request, `(label, cached prefix, new rows)`. Every
# request rides the same batch, so one compiled indexer scores all of them.
_REQUESTS: tuple[tuple[str, int, int], ...] = (
    # A decode row below the budget and one well past it, a prefill from an
    # empty cache, and a verify step whose rows differ in their causal bound.
    ("decode 100 visible", 99, 1),
    ("decode 8192 visible", 8191, 1),
    ("prefill from empty", 0, 5),
    ("verify 8000 cached", 8000, 6),
)


def _prefixes(
    requests: tuple[tuple[str, int, int], ...],
) -> tuple[int, ...]:
    """Each request's cached prefix length."""
    return tuple(prefix for _, prefix, _ in requests)


def _steps(
    requests: tuple[tuple[str, int, int], ...],
) -> tuple[int, ...]:
    """Each request's new rows this step."""
    return tuple(step for _, _, step in requests)


def _row_offsets(lengths: tuple[int, ...]) -> np.ndarray:
    """Cumulative offsets over per-request lengths, starting at zero."""
    offsets = np.zeros(len(lengths) + 1, dtype=np.uint32)
    np.cumsum(np.array(lengths, dtype=np.uint32), out=offsets[1:])
    return offsets


def _round_bf16(values: np.ndarray) -> np.ndarray:
    """Returns ``values`` rounded to bfloat16, as float32.

    Both sides of the comparison take this rounding, so a weight or an
    activation is one value and not two that differ by a bf16 ulp.
    """
    return torch.from_numpy(values).to(torch.bfloat16).float().numpy()


@dataclass(frozen=True)
class _Weights:
    """The indexer's five tensors, as the float32 values both sides read."""

    wq_b: np.ndarray
    wk: np.ndarray
    weights_proj: np.ndarray
    k_norm_weight: np.ndarray
    k_norm_bias: np.ndarray


def _draw_weights(rng: np.random.Generator) -> _Weights:
    """Draws the projections at a checkpoint's scale: unit-variance outputs.

    A projection's input is a unit-scale activation, so a fan-in-normalized
    draw puts its output at unit scale too, which is where the checkpoint's
    own weights sit and what decides each quantization group's exponent.
    """

    def draw(*shape: int) -> np.ndarray:
        return _round_bf16(rng.standard_normal(shape) / np.sqrt(shape[-1]))

    return _Weights(
        wq_b=draw(INDEX_N_HEADS * INDEX_HEAD_DIM, Q_LORA_RANK),
        wk=draw(INDEX_HEAD_DIM, HIDDEN),
        weights_proj=draw(INDEX_N_HEADS, HIDDEN),
        # LayerNorm's own init: a scale of one and no bias, so a key row's
        # exponent comes from the data.
        k_norm_weight=np.ones(INDEX_HEAD_DIM, dtype=np.float32),
        k_norm_bias=np.zeros(INDEX_HEAD_DIM, dtype=np.float32),
    )


def _build_indexer(weights: _Weights) -> Indexer:
    """Builds the module with the drawn weights bound into it."""
    indexer = Indexer(
        dim=HIDDEN,
        index_n_heads=INDEX_N_HEADS,
        index_head_dim=INDEX_HEAD_DIM,
        qk_rope_head_dim=0,
        index_topk=INDEX_TOPK,
        q_lora_rank=Q_LORA_RANK,
        quant_config=None,
        # K3.1 forms the scoring weights in the projection's dtype.
        index_weights_in_projection_dtype=True,
    )
    indexer.wq_b.weight = Tensor(weights.wq_b, dtype=DType.float32).cast(
        DType.bfloat16
    )
    indexer.wk.weight = Tensor(weights.wk, dtype=DType.float32).cast(
        DType.bfloat16
    )
    indexer.weights_proj.weight = Tensor(
        weights.weights_proj, dtype=DType.float32
    ).cast(DType.bfloat16)
    indexer.k_norm.weight = Tensor(weights.k_norm_weight, dtype=DType.float32)
    indexer.k_norm.bias = Tensor(weights.k_norm_bias, dtype=DType.float32)
    # The checkpoint's indexer tensors reach the graph as bf16, so the
    # projections run as bf16 GEMMs, which the reference's rounding assumes.
    for leaf in ("wq_b", "wk", "weights_proj"):
        projection = getattr(indexer, leaf)
        assert isinstance(projection.weight, Tensor)
        assert projection.weight.dtype == DType.bfloat16, (
            f"the indexer's {leaf} weight reaches the graph as"
            f" {projection.weight.dtype}, not bfloat16"
        )
    return indexer


# The cache's tensor fields, as `_ordered_fields` yields them and `_store`
# zips positional values back into a `PagedCacheValues` by name.
_NAMES: tuple[str, ...] = (
    "kv_blocks",
    "cache_lengths",
    "lookup_table",
    "max_prompt_length",
    "max_cache_length",
    "page_stride",
    "scales_page_stride",
    "scales_lookup_table",
    "kv_scales",
    "attention_dispatch_metadata",
    "mla_num_partitions",
    "mixed_step_split",
)


def _indexer_cache_params(device: Accelerator) -> MLAKVCacheParams:
    """The indexer's K leaf: FP8 keys, one fp32 scale per token."""
    return MLAKVCacheParams(
        dtype=DType.float8_e4m3fn,
        head_dim=INDEX_HEAD_DIM,
        num_layers=1,
        devices=[DeviceRef.from_device(device)],
        page_size=PAGE_SIZE,
        num_q_heads=INDEX_N_HEADS,
        data_parallel_degree=1,
        kvcache_quant_config=KVCacheQuantizationConfig(
            scale_dtype=DType.float32,
            quantization_granularity=INDEX_HEAD_DIM,
        ),
    )


def _mla_cache_params(device: Accelerator) -> MLAKVCacheParams:
    """The MLA latent leaf whose physical rows a selection names."""
    return MLAKVCacheParams(
        dtype=DType.bfloat16,
        head_dim=MLA_HEAD_DIM,
        num_layers=1,
        devices=[DeviceRef.from_device(device)],
        page_size=PAGE_SIZE,
        num_q_heads=96,
        data_parallel_degree=1,
    )


def _blocks(
    requests: tuple[tuple[str, int, int], ...] = _REQUESTS,
) -> list[list[int]]:
    """Each request's page ids, dealt out in reverse from the pool's end.

    A reversed deal keeps the pool dense while making every physical row
    differ from the logical position that selected it, so a selection that
    skipped the remap could not match.
    """
    counts = [
        (prefix + step + PAGE_SIZE - 1) // PAGE_SIZE
        for _, prefix, step in requests
    ]
    pool = list(range(sum(counts)))
    blocks: list[list[int]] = []
    for count in counts:
        blocks.append(pool[-count:][::-1])
        pool = pool[:-count]
    return blocks


def _physical_row(request: int, position: int) -> int:
    """Maps one request's logical key position to its MLA cache row."""
    return _blocks()[request][position // PAGE_SIZE] * PAGE_SIZE + (
        position % PAGE_SIZE
    )


def _fields(cache: PagedCacheValues) -> dict[str, Tensor]:
    """The cache's tensor fields, by name."""
    return {
        name: value
        for name, value in vars(cache).items()
        if isinstance(value, Tensor)
    }


def _collection(fields: Mapping[str, Tensor]) -> PagedCacheValues:
    """Rebuilds a cache handle from its tensor fields."""
    return PagedCacheValues(
        kv_blocks=fields["kv_blocks"],
        cache_lengths=fields["cache_lengths"],
        lookup_table=fields["lookup_table"],
        max_prompt_length=fields["max_prompt_length"],
        max_cache_length=fields["max_cache_length"],
        page_stride=fields["page_stride"],
        scales_page_stride=fields.get("scales_page_stride"),
        scales_lookup_table=fields.get("scales_lookup_table"),
        kv_scales=fields.get("kv_scales"),
        attention_dispatch_metadata=fields.get("attention_dispatch_metadata"),
        mla_num_partitions=fields.get("mla_num_partitions"),
        mixed_step_split=fields.get("mixed_step_split"),
    )


def _store(
    k_fp8: Tensor,
    k_scale: Tensor,
    row_offsets: Tensor,
    *values: Tensor,
) -> None:
    """Writes keys and their scales into an indexer cache through its ops."""
    collection = _collection(dict(zip(_NAMES, values, strict=True)))
    layer_idx = FX.constant(0, DType.uint32, device=CPU())
    store_k_cache_ragged(
        collection, FX.unsqueeze(k_fp8, axis=1), row_offsets, layer_idx
    )
    # The scales op takes `[rows, 1, 1]`, one scale per token of one head.
    store_k_scale_cache_ragged(
        collection,
        FX.reshape(FX.cast(k_scale, DType.float32), [-1, 1, 1]),
        row_offsets,
        layer_idx,
        quantization_granularity=INDEX_HEAD_DIM,
    )


def _cache_values(
    params: MLAKVCacheParams,
    requests: tuple[tuple[str, int, int], ...] = _REQUESTS,
) -> PagedCacheValues:
    """Builds a real paged cache for every request's prefix plus its step."""
    inputs = paged_kv_cache_inputs(
        params, [prefix + step for _, prefix, step in requests]
    )
    # Patch the prompt bound to the step's own rows, as the callers patch
    # `cache_lengths`, so the indexer's row stride is the one serving builds
    # (context + this step's rows) and not twice that.
    inputs.max_prompt_length.inplace_copy_from(
        Buffer.from_numpy(
            np.array([max(step for _, _, step in requests)], dtype=np.uint32)
        )
    )
    table = inputs.lookup_table.to_numpy().copy()
    for request, blocks in enumerate(_blocks(requests)):
        table[request, : len(blocks)] = blocks
    inputs.lookup_table.inplace_copy_from(
        Buffer.from_numpy(table).to(inputs.lookup_table.device)
    )

    def tensor(buffer: Buffer) -> Tensor:
        return Tensor(storage=buffer)

    def optional(buffer: Buffer | None) -> Tensor | None:
        return None if buffer is None else Tensor(storage=buffer)

    return PagedCacheValues(
        kv_blocks=tensor(inputs.kv_blocks),
        cache_lengths=tensor(inputs.cache_lengths),
        lookup_table=tensor(inputs.lookup_table),
        max_prompt_length=tensor(inputs.max_prompt_length),
        max_cache_length=tensor(inputs.max_cache_length),
        page_stride=tensor(inputs.page_stride),
        scales_page_stride=optional(inputs.scales_page_stride),
        scales_lookup_table=optional(inputs.scales_lookup_table),
        kv_scales=optional(inputs.kv_scales),
        attention_dispatch_metadata=optional(
            inputs.attention_dispatch_metadata
        ),
        mla_num_partitions=optional(inputs.mla_num_partitions),
        mixed_step_split=optional(inputs.mixed_step_split),
    )


def _ordered_fields(cache: PagedCacheValues) -> list[Tensor]:
    """The cache's fields in `_NAMES` order, as `_store` takes them."""
    fields = _fields(cache)
    return [fields[name] for name in _NAMES if name in fields]


def _store_prefix_keys(
    cache: PagedCacheValues,
    prefixes: tuple[int, ...],
    keys: _Keys,
    device: Accelerator,
) -> None:
    """Writes each request's cached keys through the indexer's own store op.

    The store is the module's, so the keys land where the module reads them:
    the page table decides the rows, and nothing here needs to know the leaf
    layout.
    """
    offsets = _row_offsets(prefixes)
    rows = int(offsets[-1])
    _store(
        Tensor(keys.exact[:rows], dtype=DType.float32).cast(
            DType.float8_e4m3fn
        ),
        Tensor(keys.scales[:rows], dtype=DType.float32),
        Tensor(offsets, dtype=DType.uint32, device=device),
        *_ordered_fields(cache),
    )


def _set_cache_lengths(
    cache: PagedCacheValues, lengths: tuple[int, ...]
) -> None:
    """Sets each request's cached prefix length on the cache."""
    cache.cache_lengths.buffers[0].inplace_copy_from(
        Buffer.from_numpy(np.array(lengths, dtype=np.uint32))
    )


def _run_indexer(
    indexer: Indexer,
    x: np.ndarray,
    qr: np.ndarray,
    row_offsets: np.ndarray,
    indexer_cache: PagedCacheValues,
    mla_cache: PagedCacheValues,
    device: Accelerator,
) -> np.ndarray:
    """One step through the indexer, returning the raw selection."""
    return indexer(
        Tensor(x, dtype=DType.float32).cast(DType.bfloat16),
        Tensor(qr, dtype=DType.float32).cast(DType.bfloat16),
        Tensor.zeros([int(row_offsets[-1]), INDEX_HEAD_DIM], device=device),
        Tensor(row_offsets, dtype=DType.uint32, device=device),
        indexer_cache,
        FX.constant(0, DType.uint32, device=CPU()),
        mla_cache,
        MHAMaskVariant.CAUSAL_MASK,
        None,
    ).to_numpy()


@dataclass(frozen=True)
class _Keys:
    """The semantics' quantized keys: FP8 bits and each token's scale."""

    values: np.ndarray
    """``[tokens, INDEX_HEAD_DIM]`` uint8 holding the float8_e4m3fn bits."""
    scales: np.ndarray
    """``[tokens]`` float32, one ue8m0 scale per token."""
    exact: np.ndarray
    """The same values as float32, each exactly representable in float8."""


def _quantize_fp8(
    values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantizes each row to FP8 with a ue8m0 (power-of-two) scale.

    Args:
        values: ``[rows, INDEX_HEAD_DIM]`` float32, one quantization group per
            row.

    Returns:
        The quantized values as float32 (exactly representable in FP8), and
        each row's scale.
    """
    amax = values.abs().amax(dim=-1)
    scale = torch.exp2(
        torch.ceil(torch.log2((amax / FP8_MAX).clamp(min=1e-10)))
    )
    quantized = (values / scale[:, None]).clamp(-FP8_MAX, FP8_MAX)
    return quantized.to(torch.float8_e4m3fn).float(), scale


def _bf16(values: torch.Tensor) -> torch.Tensor:
    """Rounds to bfloat16 and back, as a projection's own dtype rounds."""
    return values.to(torch.bfloat16).float()


def _project(values: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """A checkpoint projection: bf16 operands, float32 accumulation, bf16 out."""
    return _bf16(_bf16(values) @ weight.T)


@dataclass(frozen=True)
class _Reference:
    """What the semantics select, per step row, as physical cache rows."""

    selection: list[list[int]]
    scores: list[torch.Tensor]
    """Each row's scores up to its causal bound, so a mismatch is readable."""
    bounds: list[int]
    labels: list[str]


def _reference_keys(weights: _Weights, x: np.ndarray) -> _Keys:
    """The semantics' quantized keys for every token of the step."""
    k = _bf16(
        F.layer_norm(
            _project(torch.from_numpy(x), torch.from_numpy(weights.wk)),
            (INDEX_HEAD_DIM,),
            torch.from_numpy(weights.k_norm_weight),
            torch.from_numpy(weights.k_norm_bias),
            K_NORM_EPS,
        )
    )
    values, scales = _quantize_fp8(k)
    bits = values.to(torch.float8_e4m3fn).view(torch.uint8).numpy()
    return _Keys(values=bits, scales=scales.numpy(), exact=values.numpy())


def _reference_selection(
    weights: _Weights,
    keys: _Keys,
    prefix_x: np.ndarray,
    step_x: np.ndarray,
    prefix_qr: np.ndarray,
    step_qr: np.ndarray,
) -> _Reference:
    """Recomputes every step row's selection from the two hidden states."""
    k_fp8 = torch.from_numpy(keys.values).view(torch.float8_e4m3fn).float()
    k_scale = torch.from_numpy(keys.scales)
    q = _project(
        torch.from_numpy(np.concatenate([prefix_qr, step_qr])),
        torch.from_numpy(weights.wq_b),
    ).reshape(-1, INDEX_N_HEADS, INDEX_HEAD_DIM)
    q_fp8, q_scale = _quantize_fp8(q.reshape(-1, INDEX_HEAD_DIM))
    q_fp8 = q_fp8.reshape(-1, INDEX_N_HEADS, INDEX_HEAD_DIM)

    # Scoring weights: the projection's own dtype with the head-count scale
    # rounded back into it, then the float32 dequant and head-dim scales.
    head_scaled = _bf16(
        _project(
            torch.from_numpy(np.concatenate([prefix_x, step_x])),
            torch.from_numpy(weights.weights_proj),
        )
        * INDEX_N_HEADS**-0.5
    )
    scores_weight = (
        head_scaled * q_scale.reshape(-1, INDEX_N_HEADS) * INDEX_HEAD_DIM**-0.5
    )

    selection: list[list[int]] = []
    scores: list[torch.Tensor] = []
    bounds: list[int] = []
    labels: list[str] = []
    prefix_base = 0
    # The keys are laid out as every request's cached prefix, then every
    # request's own step. A request scores its prefix followed by the keys it
    # stores for this step, so its window is two slices, not one: the step keys
    # sit at the request's row base, which is the same index that names its
    # rows because the activations are concatenated the same way.
    step_base = sum(_prefixes(_REQUESTS))
    for request, (label, prefix_len, step_len) in enumerate(_REQUESTS):
        prefix_span = slice(prefix_base, prefix_base + prefix_len)
        step_span = slice(step_base, step_base + step_len)
        candidate_keys = torch.cat([k_fp8[prefix_span], k_fp8[step_span]])
        candidate_scales = torch.cat([k_scale[prefix_span], k_scale[step_span]])
        # `[keys, heads, rows]`: one dot product per (key, head, query) triple.
        # The key is shared by every head, so it carries no head axis. In
        # float64, because a float8 product is exact and so is the sum of 128 of
        # them: the reference adds no rounding mode of its own.
        dots = torch.einsum(
            "kd,rhd->khr",
            candidate_keys.double(),
            q_fp8[step_span].double(),
        )
        row_scores = (
            dots.clamp(min=0) * scores_weight[step_span].T.unsqueeze(0)
        ).sum(1) * candidate_scales.unsqueeze(-1)
        for offset in range(step_len):
            bound = prefix_len + offset + 1
            candidates = row_scores[:bound, offset]
            # A stable descending sort keeps equal scores in ascending position
            # order, so a tie takes the lower position, as the selection does.
            ranked = torch.sort(candidates, descending=True, stable=True)
            kept = ranked.indices[: min(INDEX_TOPK, bound)]
            selection.append(
                [_physical_row(request, int(i)) for i in kept]
                + [-1] * (INDEX_TOPK - len(kept))
            )
            scores.append(candidates)
            bounds.append(bound)
            labels.append(f"{label}, row {offset}")
        prefix_base += prefix_len
        step_base += step_len
    return _Reference(selection, scores, bounds, labels)


def _valid_rows(selection: np.ndarray) -> list[list[int]]:
    """Each row's selected positions, in position order, without the fill."""
    return [sorted(int(i) for i in row if i >= 0) for row in selection]


def _mismatch_report(
    got: list[list[int]],
    want: _Reference,
    differing: list[int],
) -> str:
    """Reports which rows differ, and where their scores sit at the cut."""
    lines = [f"{len(differing)} of {len(got)} step rows select something else"]
    for row in differing:
        row_want = want.selection[row]
        want_set = {i for i in row_want if i >= 0}
        got_set = set(got[row])
        ranked = torch.sort(
            want.scores[row], descending=True, stable=True
        ).values
        cut = min(INDEX_TOPK, len(ranked)) - 1
        lines.append(
            f"  {want.labels[row]} (bound {want.bounds[row]}):"
            f" {len(got_set - want_set)} not selected by the reference,"
            f" {len(want_set - got_set)} missed"
        )
        if cut + 1 < len(ranked):
            lines.append(
                f"    scores at the cut: {float(ranked[cut]):.9e} vs"
                f" {float(ranked[cut + 1]):.9e}"
            )
    return "\n".join(lines)


# The FP8 activation quantization is a graph-compiler composite the eager
# interpreter has no handler for, so this graph is compiled on the GPU worker.
@pytest.mark.compile_on_gpu(
    "the indexer's FP8 activation quantization stages"
    " mo.composite.quantize_dynamic_scaled_fp8, which the interpreter cannot"
)
def test_indexer_selects_what_the_semantics_select() -> None:
    """Every step row's selection equals the reference semantics'."""
    # The seed is screened so every row's top-k cut is decided by a score gap
    # well above the kernel's own rounding of the score, keeping the exact
    # comparison about selection and not about the cut's last ulp.
    rng = np.random.default_rng(5)
    weights = _draw_weights(rng)
    prefixes = _prefixes(_REQUESTS)
    steps = _steps(_REQUESTS)
    prefix_x = _round_bf16(rng.standard_normal((sum(prefixes), HIDDEN)))
    step_x = _round_bf16(rng.standard_normal((sum(steps), HIDDEN)))
    prefix_qr = _round_bf16(rng.standard_normal((sum(prefixes), Q_LORA_RANK)))
    step_qr = _round_bf16(rng.standard_normal((sum(steps), Q_LORA_RANK)))

    device = Accelerator()
    with default_device(device):
        indexer_cache = _cache_values(_indexer_cache_params(device))
        mla_cache = _cache_values(_mla_cache_params(device))
        # The cached prefixes are the semantics' keys, so the step under test
        # scores real cache content at the pages the table deals them.
        keys = _reference_keys(weights, np.concatenate([prefix_x, step_x]))
        _store_prefix_keys(
            indexer_cache,
            prefixes,
            keys,
            device,
        )
        _set_cache_lengths(indexer_cache, prefixes)

        selection = _run_indexer(
            _build_indexer(weights),
            step_x,
            step_qr,
            _row_offsets(steps),
            indexer_cache,
            mla_cache,
            device,
        )

    got = _valid_rows(selection)
    want = _reference_selection(
        weights, keys, prefix_x, step_x, prefix_qr, step_qr
    )
    want_rows = [sorted(i for i in row if i >= 0) for row in want.selection]
    blocks_by_request = _blocks()

    for row, bound in enumerate(want.bounds):
        # A row selects every candidate it has until the budget runs out.
        assert len(got[row]) == min(INDEX_TOPK, bound), (
            f"{want.labels[row]}: {len(got[row])} selections for a bound of"
            f" {bound}"
        )
        # A selection must name rows of its own request's pages.
        request = _request_of_row(row)
        pages = set(blocks_by_request[request])
        assert all(row_id // PAGE_SIZE in pages for row_id in got[row]), (
            f"{want.labels[row]}: a selection is outside its own request"
        )

    differing = [
        row
        for row, (row_got, row_want) in enumerate(
            zip(got, want_rows, strict=True)
        )
        if row_got != row_want
    ]

    assert not differing, _mismatch_report(got, want, differing)


def _request_of_row(row: int) -> int:
    """The request a step row belongs to."""
    end = 0
    for request, (_, _, step_len) in enumerate(_REQUESTS):
        end += step_len
        if row < end:
            return request
    raise IndexError(f"row {row} is outside the step")


# Identical inputs must give an identical selection: the sparse MLA sums over
# the selected slots in slot order, so a selection that moves between two
# launches moves the low bits of attention with it. This is a decode well
# past the budget, one row.
_REPEAT_REQUESTS: tuple[tuple[str, int, int], ...] = (
    ("decode 21700 visible", 21699, 1),
)
# A captured decode graph freezes the cache's length bound at the served
# maximum, so the score row stride is that bound and not the batch's. The
# indexer's top-k routes on the stride, so a frozen stride is a different
# selection kernel over the same scores, not a wider buffer.
_REPEAT_FROZEN_STRIDE = 65536
_REPEATS = 2


def _repeat_keys(
    requests: tuple[tuple[str, int, int], ...],
    rng: np.random.Generator,
) -> _Keys:
    """Quantized keys for every request's cached prefix.

    The selection is what is under test here, so the keys are drawn directly
    rather than projected: any real cache content exercises the same ranking.
    """
    raw = rng.standard_normal((sum(_prefixes(requests)), INDEX_HEAD_DIM))
    values, scales = _quantize_fp8(torch.from_numpy(raw.astype(np.float32)) * 4)
    return _Keys(
        values=values.to(torch.float8_e4m3fn).view(torch.uint8).numpy(),
        scales=scales.numpy(),
        exact=values.numpy(),
    )


def _repeat_selections(
    weights: _Weights,
    x: np.ndarray,
    qr: np.ndarray,
    device: Accelerator,
) -> list[np.ndarray]:
    """Runs one step `_REPEATS` times on identical inputs and caches."""
    requests = _REPEAT_REQUESTS
    prefixes = _prefixes(requests)
    steps = _steps(requests)
    rng = np.random.default_rng(4)
    indexer_cache = _cache_values(_indexer_cache_params(device), requests)
    mla_cache = _cache_values(_mla_cache_params(device), requests)
    _store_prefix_keys(
        indexer_cache, prefixes, _repeat_keys(requests, rng), device
    )
    _set_cache_lengths(indexer_cache, prefixes)
    for cache in (indexer_cache, mla_cache):
        length = cache.max_cache_length
        assert length is not None
        length.buffers[0].inplace_copy_from(
            Buffer.from_numpy(
                np.array([_REPEAT_FROZEN_STRIDE], dtype=np.uint32)
            )
        )
    offsets = _row_offsets(steps)
    indexer = _build_indexer(weights)
    x_step = Tensor(x, dtype=DType.float32).cast(DType.bfloat16)
    qr_step = Tensor(qr, dtype=DType.float32).cast(DType.bfloat16)
    rows = Tensor.zeros([sum(steps), INDEX_HEAD_DIM], device=device)
    row_offsets = Tensor(offsets, dtype=DType.uint32, device=device)
    layer_idx = FX.constant(0, DType.uint32, device=CPU())
    return [
        indexer(
            x_step,
            qr_step,
            rows,
            row_offsets,
            indexer_cache,
            layer_idx,
            mla_cache,
            MHAMaskVariant.CAUSAL_MASK,
            None,
        ).to_numpy()
        for _ in range(_REPEATS)
    ]


@pytest.mark.compile_on_gpu(
    "the indexer's FP8 activation quantization stages"
    " mo.composite.quantize_dynamic_scaled_fp8, which the interpreter cannot"
)
def test_indexer_selection_repeats_bitwise() -> None:
    """Identical inputs give the same selection, slot for slot, every time."""
    rng = np.random.default_rng(5)
    weights = _draw_weights(rng)
    steps = sum(_steps(_REPEAT_REQUESTS))
    x = _round_bf16(rng.standard_normal((steps, HIDDEN)))
    qr = _round_bf16(rng.standard_normal((steps, Q_LORA_RANK)))

    differing: list[str] = []
    device = Accelerator()
    with default_device(device):
        runs = _repeat_selections(weights, x, qr, device)
        for row, (name, _, _) in enumerate(_REPEAT_REQUESTS):
            row_runs = [run[row] for run in runs]
            if all(
                np.array_equal(other, row_runs[0]) for other in row_runs[1:]
            ):
                continue
            sets = {
                tuple(sorted(int(i) for i in run if i >= 0)) for run in row_runs
            }
            orders = {tuple(int(i) for i in run) for run in row_runs}
            differing.append(
                f"{name} row {row}: {len(sets)} distinct selected"
                f" sets over {len(runs)} launches, {len(orders)} distinct"
                " orders"
            )

    assert not differing, "\n".join(differing)


# The indexer key tail -- `k_norm`, `act_quant` and both cache stores -- runs as
# one launch in K3.1's decode. These are the row counts it has to hold at: a
# lone decode row, a batch of them, the width of one page, and a ragged prefill
# whose requests start from caches of different lengths.
_KEY_TAIL_CASES: tuple[tuple[str, tuple[tuple[str, int, int], ...]], ...] = (
    ("one decode row", (("decode", 100, 1),)),
    (
        "eight decode rows, one per request",
        tuple((f"decode {100 + i}", 100 + i, 1) for i in range(8)),
    ),
    (
        "40 rows over three requests",
        (
            ("prefill from empty", 0, 20),
            ("prefill 5 cached", 5, 15),
            ("decode", 200, 5),
        ),
    ),
    (
        "128 rows over three requests",
        (
            ("prefill from empty", 0, 64),
            ("prefill 7 cached", 7, 40),
            ("prefill 300 cached", 300, 24),
        ),
    ),
)


def _key_tail_bytes(cache: PagedCacheValues) -> tuple[np.ndarray, np.ndarray]:
    """The cache's key bytes and its float32 scales, as the store left them."""
    values_leaf = cache.kv_blocks.buffers[0]
    values = values_leaf.view(
        DType.uint8, [int(d) for d in values_leaf.shape]
    ).to_numpy()
    scales_tensor = cache.kv_scales
    assert scales_tensor is not None, "the indexer cache has no scale leaf"
    return values, scales_tensor.buffers[0].to_numpy()


def _unfused_key_tail(
    keys: Tensor, gamma: Tensor, beta: Tensor
) -> tuple[Tensor, Tensor]:
    """The chain the fused op replaces: the biased norm, then the quantize.

    ``keep_dtype=False`` is the checkpoint's setting, so the norm upcasts to
    float32, subtracts the row mean, and rounds back to the keys' dtype before
    the quantize sees it -- the rounding point the fused op has to reproduce.
    """
    normalized = FX.cast(
        FX.layer_norm(
            FX.cast(keys, DType.float32),
            gamma=FX.cast(gamma, DType.float32),
            beta=FX.cast(beta, DType.float32),
            epsilon=K_NORM_EPS,
        ),
        DType.bfloat16,
    )
    return act_quant(normalized, indexer_act_quant_config(None))


@pytest.mark.parametrize(
    "label,requests", _KEY_TAIL_CASES, ids=[c[0] for c in _KEY_TAIL_CASES]
)
@pytest.mark.compile_on_gpu(
    "the fused key tail mutates its cache in place and the interpreter has no"
    " handler for the quantize"
)
def test_the_fused_key_tail_stores_what_the_unfused_chain_stores(
    label: str, requests: tuple[tuple[str, int, int], ...]
) -> None:
    """One fused launch writes the same key bytes and scales as four ops.

    Both arms run the production kernels over the same paged cache geometry,
    and the comparison is over the whole buffer: a row stored at the wrong
    physical page, a scale dropped, or a scale written as E8M0 bytes instead of
    float32 would all show up as a byte that differs. The unfused arm is the
    chain the fused op replaces, so the shipped path is held to bit-exactness
    rather than a tolerance on a re-derivation.
    """
    steps = [step for _, _, step in requests]
    rows = sum(steps)
    rng = np.random.default_rng(rows)
    # Keys whose rows have distinct means and variances, so a row swapped for
    # its neighbour or normalized with the wrong statistics cannot match.
    keys_np = _round_bf16(
        rng.standard_normal((rows, INDEX_HEAD_DIM)) * 3.0
        + np.arange(rows, dtype=np.float32)[:, None] * 0.25
    )
    gamma_np = rng.standard_normal(INDEX_HEAD_DIM).astype(np.float32) + 1.0
    beta_np = (rng.standard_normal(INDEX_HEAD_DIM) * 0.1).astype(np.float32)

    device = Accelerator()
    with default_device(device):
        offsets = np.zeros(len(requests) + 1, dtype=np.uint32)
        np.cumsum(np.array(steps, dtype=np.uint32), out=offsets[1:])
        keys = Tensor(keys_np).cast(DType.bfloat16)
        gamma = Tensor(gamma_np)
        beta = Tensor(beta_np)
        row_offsets = Tensor(offsets, dtype=DType.uint32, device=device)
        layer_idx = FX.constant(0, DType.uint32, device=CPU())

        prefixes = np.array([prefix for _, prefix, _ in requests], np.uint32)
        unfused_cache = _cache_values(_indexer_cache_params(device), requests)
        fused_cache = _cache_values(_indexer_cache_params(device), requests)
        # A step's rows land after what each request already has cached, so the
        # lengths are the prefixes and not the contexts `_cache_values` was
        # built from; storing at the context bound would run off the pages
        # `paged_kv_cache_inputs` dealt and both arms would write nothing.
        for cache in (unfused_cache, fused_cache):
            cache.cache_lengths.buffers[0].inplace_copy_from(
                Buffer.from_numpy(prefixes)
            )
        k_fp8, k_scale = _unfused_key_tail(keys, gamma, beta)
        _store(k_fp8, k_scale, row_offsets, *_ordered_fields(unfused_cache))

        indexer_k_norm_quant_store(
            _collection(_fields(fused_cache)),
            keys,
            gamma,
            beta,
            K_NORM_EPS,
            row_offsets,
            layer_idx,
            INDEX_HEAD_DIM,
        )

        want_values, want_scales = _key_tail_bytes(unfused_cache)
        got_values, got_scales = _key_tail_bytes(fused_cache)

        # A cache the arms both failed to write would compare equal, so the
        # unfused arm's own footprint is the floor the fused arm must match.
        written = int((want_values != 0).any(axis=-1).sum())
        assert written == rows, (
            f"{label}: the unfused chain wrote {written} rows of the {rows}"
            " it was given, so the comparison would be vacuous"
        )
        different = np.argwhere(got_values != want_values)
        assert different.size == 0, (
            f"{label}: {len(different)} key bytes differ, first at"
            f" page/head/row/column {different[0].tolist()} got"
            f" {got_values[tuple(different[0])]} want"
            f" {want_values[tuple(different[0])]}"
        )
        assert np.array_equal(got_scales, want_scales), (
            f"{label}: {int((got_scales != want_scales).sum())} scale bytes"
            f" differ, first at {np.argwhere(got_scales != want_scales)[0].tolist()}"
        )
        print(
            f"[key tail] {label}: {rows} rows, {written} stored,"
            f" {int((want_values != 0).sum())} key bytes,"
            f" {int((want_scales != 0).sum())} scale bytes, all equal",
            flush=True,
        )

# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""Gemma4 int8-KV device ops (`*.scaled`).

`GEMMA4_INT8_KV=1` swaps the paged KV cache to int8 and routes the attention
block through the dragonfly kernels of the two stock scaled-cache ops:
`kv_cache.rope_split_store.ragged.paged.with_qk_norm.scaled` (writes int8 K/V plus a
parallel paged fp16 per-(token, head, D/128) absmax scale buffer) and
`attention.mha.ragged.paged.scaled` (widens int8 -> fp16 on read using those scales).
The fork's attention runs the declarative `attention.mha.ragged.paged.mxint8`
instead, which reads the scales through the values' page table.
Neither is exercised by `test_ops.py`, which only covers the fp16 pair.

Both tests are differential against the fp16 ops rather than against a
hand-rolled quantizer: the fp16 path is independently verified in `test_ops.py`,
so running the same inputs through both and requiring agreement within MXINT8
quantization error pins the int8 ops without re-deriving the absmax/scale
convention here. The dequant reads the scales the kernel itself wrote, so a
wrong scale layout still fails. The scales have their own page table, with
other page ids than the values, as a cache that pages them apart gives.
"""

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn.kv_cache import PACKED_PAGE_STRIDE
from max.nn.kv_cache.input_types import MIXED_STEP_SPLIT_SIZE
from mxint8 import mxint8_block

# Small but representative: head_size is the real gemma4 sliding `head_dim` (2
# scale blocks per head), GQA (4 q heads over 2 kv heads), a ragged 2-sequence
# batch crossing a page boundary, and a non-zero layer index.
_HEAD_SIZE = 256
# The kernels' `mxint8_block[head_dim]()` (rope_split_store.mojo): one fp16
# absmax scale per this many head-dim elements.
_MXINT8_BLOCK = mxint8_block(_HEAD_SIZE)
_NUM_Q_HEADS = 4
_NUM_KV_HEADS = 2
# The paged FA kernel is exercised at page_size=128 everywhere else
# (`test_ops._run_qaic_mo_mha_ragged_paged_shape` callers); smaller pages fail
# to elaborate.
_PAGE_SIZE = 128
_NUM_LAYERS = 2
_LAYER_IDX = 1
_NUM_BLOCKS = 4
_MAX_BLOCKS = 2
_PROMPT_LENS = [3, 5]
# A decode step: one new token per sequence over a history spanning two pages.
_DECODE_HISTORY = [150, 200]
_MAX_POS = 256
_EPS = 1e-6


def _history(
    rng: np.random.Generator,
    lookup_table: np.ndarray,
    scales_lookup_table: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fills the `_DECODE_HISTORY` tokens of each sequence into the caches.

    Returns `(fp16 blocks, int8 blocks, scales)`. The fp16 cache holds the
    dequantized int8 values, so both paths attend over the same history.
    """
    scale_head = _HEAD_SIZE // _MXINT8_BLOCK
    blocks_fp16 = np.zeros(_blocks_shape(), dtype=np.float16)
    blocks_int8 = np.zeros(_blocks_shape(), dtype=np.int8)
    scales = np.zeros(_blocks_shape(scale_head), dtype=np.float16)
    for b, length in enumerate(_DECODE_HISTORY):
        kv = rng.standard_normal((2, length, _NUM_KV_HEADS, _HEAD_SIZE)) * 0.5
        blocks = kv.reshape(2, length, _NUM_KV_HEADS, scale_head, -1)
        scale = (np.abs(blocks).max(axis=-1) / 127.0).astype(np.float16)
        codes = np.clip(
            np.rint(blocks / scale[..., None].astype(np.float32)), -127, 127
        )
        deq = (codes * scale[..., None].astype(np.float32)).reshape(kv.shape)
        for t in range(length):
            page, row = divmod(t, _PAGE_SIZE)
            value_page = lookup_table[b, page]
            scale_page = scales_lookup_table[b, page]
            blocks_fp16[value_page, :, _LAYER_IDX, row] = deq[:, t]
            blocks_int8[value_page, :, _LAYER_IDX, row] = codes[:, t].reshape(
                2, _NUM_KV_HEADS, _HEAD_SIZE
            )
            scales[scale_page, :, _LAYER_IDX, row] = scale[:, t]
    return blocks_fp16, blocks_int8, scales


def _inputs(
    seed: int, *, decode: bool = False, shared_scale_pages: bool = False
) -> dict:
    """Shared graph inputs for both the fp16 and the int8 path.

    `shared_scale_pages` gives the scales the page ids of the values, as the
    fork's cache does.
    """
    q_dim = _NUM_Q_HEADS * _HEAD_SIZE
    kv_dim = _NUM_KV_HEADS * _HEAD_SIZE
    combined_dim = q_dim + 2 * kv_dim
    prompt_lens = [1, 1] if decode else _PROMPT_LENS
    total_seq_len = sum(prompt_lens)

    rng = np.random.default_rng(seed=seed)
    qkv = (rng.standard_normal((total_seq_len, combined_dim)) * 0.5).astype(
        np.float16
    )
    q_gamma = (1.0 + 0.25 * rng.standard_normal(_HEAD_SIZE)).astype(np.float16)
    k_gamma = (1.0 + 0.25 * rng.standard_normal(_HEAD_SIZE)).astype(np.float16)

    theta = 10000.0
    inv_freq = 1.0 / (
        theta ** (np.arange(0, _HEAD_SIZE, 2, dtype=np.float64) / _HEAD_SIZE)
    )
    ang = np.arange(_MAX_POS, dtype=np.float64)[:, None] * inv_freq[None, :]
    freqs = np.empty((_MAX_POS, _HEAD_SIZE), dtype=np.float32)
    freqs[:, 0::2] = np.cos(ang)
    freqs[:, 1::2] = np.sin(ang)

    input_row_offsets = np.array(
        [0, prompt_lens[0], total_seq_len], dtype=np.uint32
    )
    cache_lengths = np.array(
        _DECODE_HISTORY if decode else [0, 0], dtype=np.uint32
    )

    # Non-identity page mapping so a wrong block index cannot pass. Both
    # sequences fit in one 128-token page, so only column 0 is live.
    lookup_table = np.zeros((len(_PROMPT_LENS), _MAX_BLOCKS), dtype=np.uint32)
    lookup_table[0, 0] = 3
    lookup_table[1, 0] = 1
    scales_lookup_table = np.zeros_like(lookup_table)
    scales_lookup_table[0, 0] = 0
    scales_lookup_table[1, 0] = 2
    scale_head = _HEAD_SIZE // _MXINT8_BLOCK
    blocks_fp16 = np.zeros(_blocks_shape(), dtype=np.float16)
    blocks_int8 = np.zeros(_blocks_shape(), dtype=np.int8)
    kv_scales = np.zeros(_blocks_shape(scale_head), dtype=np.float16)
    if decode:
        # Each history spans two pages, on other page ids for the scales.
        lookup_table[:] = [[3, 0], [1, 2]]
        scales_lookup_table[:] = [[2, 3], [0, 1]]
    if shared_scale_pages:
        scales_lookup_table = lookup_table.copy()
    if decode:
        blocks_fp16, blocks_int8, kv_scales = _history(
            rng, lookup_table, scales_lookup_table
        )

    return {
        "qkv": qkv,
        "q_gamma": q_gamma,
        "k_gamma": k_gamma,
        "freqs_cis": freqs.astype(np.float16),
        "input_row_offsets": input_row_offsets,
        "cache_lengths": cache_lengths,
        "lookup_table": lookup_table,
        "scales_lookup_table": scales_lookup_table,
        "blocks_fp16": blocks_fp16,
        "blocks_int8": blocks_int8,
        "kv_scales": kv_scales,
        "max_prompt_length": np.zeros((1,), dtype=np.uint32),
        "max_cache_length": np.zeros((1,), dtype=np.uint32),
        "total_seq_len": total_seq_len,
        "q_dim": q_dim,
        "combined_dim": combined_dim,
    }


def _blocks_shape(dtype_head: int = _HEAD_SIZE) -> tuple[int, ...]:
    return (
        _NUM_BLOCKS,
        2,
        _NUM_LAYERS,
        _PAGE_SIZE,
        _NUM_KV_HEADS,
        dtype_head,
    )


def _run_path(
    inp: dict,
    *,
    int8: bool,
    with_attention: bool,
    attn_op_int8: str = "scaled",
    mask_str: str = "causal",
    local_window_size: int = -1,
) -> tuple:
    """Build+run rope-split-store (and optionally attention) on one path.

    `attn_op_int8` picks the int8 attention op: the built-in `scaled` or the
    fork's declarative `mxint8`. `mask_str` and `local_window_size` reach
    `attention.mha.ragged.paged` and its `scaled` variant only.

    Returns `(roped_q, kv_blocks, kv_scales_or_None, attn_out_or_None)`.
    """
    dev = Accelerator(0)
    dev_ref = DeviceRef.from_device(dev)
    total_seq_len = inp["total_seq_len"]
    q_dim = inp["q_dim"]
    batch_size = len(_PROMPT_LENS)
    cache_dtype = DType.int8 if int8 else DType.float16
    scale_head = _HEAD_SIZE // _MXINT8_BLOCK

    qkv_t = TensorType(
        DType.float16, (total_seq_len, inp["combined_dim"]), device=dev_ref
    )
    roff_t = TensorType(DType.uint32, (batch_size + 1,), device=dev_ref)
    freqs_t = TensorType(DType.float16, (_MAX_POS, _HEAD_SIZE), device=dev_ref)
    qg_t = TensorType(DType.float16, (_HEAD_SIZE,), device=dev_ref)
    kg_t = TensorType(DType.float16, (_HEAD_SIZE,), device=dev_ref)
    blocks_t = BufferType(cache_dtype, _blocks_shape(), device=dev_ref)
    clen_t = TensorType(DType.uint32, (batch_size,), device=dev_ref)
    lut_t = TensorType(DType.uint32, (batch_size, _MAX_BLOCKS), device=dev_ref)
    max_prompt_t = TensorType(DType.uint32, (1,), device=dev_ref)
    max_cache_t = TensorType(DType.uint32, (1,), device=dev_ref)
    scales_t = BufferType(
        DType.float16, _blocks_shape(scale_head), device=dev_ref
    )
    scales_lut_t = TensorType(
        DType.uint32, (batch_size, _MAX_BLOCKS), device=dev_ref
    )
    dmeta_t = TensorType(DType.int64, (4,), device=dev_ref)

    input_types = [
        qkv_t,
        roff_t,
        freqs_t,
        qg_t,
        kg_t,
        blocks_t,
        clen_t,
        lut_t,
        max_prompt_t,
        max_cache_t,
    ]
    if int8:
        input_types += [scales_t, scales_lut_t]
    if with_attention:
        input_types.append(dmeta_t)

    with Graph(
        f"qaic_int8_kv_{'int8' if int8 else 'fp16'}",
        input_types=input_types,
    ) as graph:
        ins = list(graph.inputs)
        qkv_in, roff_in, freqs_in, qg_in, kg_in = ins[0:5]
        blocks_in, clen_in, lut_in, max_prompt_in, max_cache_in = ins[5:10]
        rest = ins[10:]
        scales_in = scales_lut_in = None
        if int8:
            scales_in, scales_lut_in = rest[0], rest[1]
            rest = rest[2:]
        dmeta_in = rest[0] if with_attention else None

        layer_const = ops.constant(
            _LAYER_IDX, dtype=DType.uint32, device=DeviceRef.CPU()
        )
        # Each paged buffer is followed by its page stride, the order
        # `KVCacheInputSymbols.flatten()` emits. These pools are contiguous.
        packed_stride = ops.constant(
            [PACKED_PAGE_STRIDE], dtype=DType.int64, device=DeviceRef.CPU()
        )
        rope_values = [
            qkv_in.tensor,
            roff_in.tensor,
            freqs_in.tensor,
            qg_in.tensor,
            kg_in.tensor,
            blocks_in.buffer,
            packed_stride,
            clen_in.tensor,
            lut_in.tensor,
            max_prompt_in.tensor,
            max_cache_in.tensor,
        ]
        if int8:
            rope_values += [
                scales_in.buffer,
                packed_stride,
                scales_lut_in.tensor,
            ]
        rope_values.append(layer_const)

        rope_op = "kv_cache.rope_split_store.ragged.paged.with_qk_norm"
        if int8:
            rope_op += ".scaled"
        roped_q = ops.inplace_custom(
            rope_op,
            device=dev_ref,
            values=rope_values,
            out_types=[
                TensorType(
                    DType.float16, (total_seq_len, q_dim), device=dev_ref
                )
            ],
            parameters={
                "interleaved": False,
                "epsilon": _EPS,
                "k_eq_v": False,
            },
        )[0].tensor

        # Only read the paged buffers back when attention is NOT in this graph:
        # the attention op mutates the same buffers in place, so a `buffer_load`
        # sitting beside it is an ambiguous read/write ordering the compiler
        # rejects.
        outputs = [roped_q]
        if not with_attention:
            outputs.append(ops.buffer_load(blocks_in.buffer))
            if int8:
                outputs.append(ops.buffer_load(scales_in.buffer))

        if with_attention:
            q3 = ops.reshape(
                roped_q, shape=[total_seq_len, _NUM_Q_HEADS, _HEAD_SIZE]
            )
            scale_const = ops.constant(
                1.0, dtype=DType.float32, device=DeviceRef.CPU()
            )
            attn_params: dict[str, object] = {
                "local_window_size": local_window_size
            }
            if int8 and attn_op_int8 == "mxint8":
                # The fork's op is declarative: only the operands its kernel
                # reads.
                attn_op = "attention.mha.ragged.paged.mxint8"
                attn_values = [
                    q3,
                    roff_in.tensor,
                    blocks_in.buffer,
                    clen_in.tensor,
                    lut_in.tensor,
                    scales_in.buffer,
                    layer_const,
                    scale_const,
                ]
            else:
                attn_op = "attention.mha.ragged.paged"
                attn_values = [
                    q3,
                    roff_in.tensor,
                    blocks_in.buffer,
                    packed_stride,
                    clen_in.tensor,
                    lut_in.tensor,
                    max_prompt_in.tensor,
                    max_cache_in.tensor,
                ]
                if int8:
                    attn_op += ".scaled"
                    attn_values += [
                        scales_in.buffer,
                        packed_stride,
                        scales_lut_in.tensor,
                    ]
                attn_values += [
                    layer_const,
                    scale_const,
                    dmeta_in.tensor,
                    ops.constant(
                        np.zeros(MIXED_STEP_SPLIT_SIZE, dtype=np.uint32),
                        dtype=DType.uint32,
                        device=DeviceRef.CPU(),
                    ),
                ]
                attn_params["mask_str"] = mask_str
            attn_out = ops.inplace_custom(
                attn_op,
                device=dev_ref,
                values=attn_values,
                out_types=[
                    TensorType(
                        DType.float16,
                        (total_seq_len, _NUM_Q_HEADS, _HEAD_SIZE),
                        device=dev_ref,
                    )
                ],
                parameters=attn_params,
            )[0].tensor
            outputs.append(attn_out)

        graph.output(*outputs)

    session = InferenceSession(devices=[dev])
    model = session.load(graph)

    host_inputs = [
        inp["qkv"],
        inp["input_row_offsets"],
        inp["freqs_cis"],
        inp["q_gamma"],
        inp["k_gamma"],
        inp["blocks_int8"] if int8 else inp["blocks_fp16"],
        inp["cache_lengths"],
        inp["lookup_table"],
        inp["max_prompt_length"],
        inp["max_cache_length"],
    ]
    if int8:
        host_inputs += [
            inp["kv_scales"],
            inp["scales_lookup_table"],
        ]
    if with_attention:
        host_inputs.append(np.zeros((4,), dtype=np.int64))

    bufs = [
        Buffer.from_numpy(arr).to(model.input_devices[i])
        for i, arr in enumerate(host_inputs)
    ]
    results = [r.to_numpy() for r in model.execute(*bufs)]

    roped_q = results[0]
    if with_attention:
        return roped_q, None, None, results[1]
    return roped_q, results[1], (results[2] if int8 else None), None


def _scales_by_value_page(inp: dict, kv_scales: np.ndarray) -> np.ndarray:
    """Moves each live scale page to the page of the values it scales."""
    out = np.zeros_like(kv_scales)
    for row, scale_row in zip(
        inp["lookup_table"], inp["scales_lookup_table"], strict=True
    ):
        out[row[0]] = kv_scales[scale_row[0]]
    return out


def _dequant(kv_int8: np.ndarray, kv_scales: np.ndarray) -> np.ndarray:
    """`int8 * scale`, with each fp16 scale covering `_MXINT8_BLOCK` channels.

    Uses the scales the kernel wrote, so a wrong scale layout shows up as a
    mismatch against the fp16 cache rather than being absorbed here.
    """
    blocks = np.repeat(kv_scales.astype(np.float32), _MXINT8_BLOCK, axis=-1)
    return kv_int8.astype(np.float32) * blocks


def test_qaic_rope_split_store_with_qk_norm_mxint8_matches_fp16() -> None:
    """`...with_qk_norm.scaled` writes the same K/V as the fp16 op, quantized.

    Q leaves the op in fp16 on both paths and runs identical norm+RoPE code, so
    it must agree tightly. The paged K/V is int8 here, so it is dequantized with
    the kernel-written per-(token, head, D/128) scales and compared against the
    fp16 cache at MXINT8 resolution (a 128-wide absmax block quantized to 7 bits
    plus sign).
    """
    inp = _inputs(seed=23)
    q_fp16, kv_fp16, _, _ = _run_path(inp, int8=False, with_attention=False)
    q_int8, kv_int8, kv_scales, _ = _run_path(
        inp, int8=True, with_attention=False
    )

    np.testing.assert_allclose(q_int8, q_fp16, rtol=1e-2, atol=2e-2)

    assert kv_scales is not None
    deq = _dequant(kv_int8, _scales_by_value_page(inp, kv_scales))
    ref = kv_fp16.astype(np.float32)
    # Only populated (block, layer) slots carry data; the rest are zero on both
    # sides and compare trivially.
    absmax = np.abs(ref).max()
    assert absmax > 0, "reference cache is empty — inputs did not reach it"
    # One MXINT8 step is absmax(block)/127; bound by the global absmax so the
    # tolerance does not have to reconstruct per-block maxima.
    np.testing.assert_allclose(deq, ref, rtol=0.05, atol=absmax / 127.0 * 1.5)


@pytest.mark.parametrize("attn_op_int8", ["scaled", "mxint8"])
@pytest.mark.parametrize("decode", [False, True], ids=["prefill", "decode"])
def test_qaic_mha_ragged_paged_mxint8_matches_fp16(
    decode: bool, attn_op_int8: str
) -> None:
    """`attention.mha.ragged.paged.{scaled,mxint8}` attend over an int8 cache.

    Runs the full `rope_split_store -> flash_attention` chain the gemma4
    attention layer emits, once entirely in fp16 and once entirely in int8, and
    requires the attention outputs to agree within the error the int8 KV
    round-trip introduces. This is the only coverage that the int8 widen on the
    read side matches the quantization on the write side. The decode case
    attends over a two-page history through the decode kernel. The `mxint8`
    op reads the scales through the values' page table.
    """
    inp = _inputs(
        seed=29, decode=decode, shared_scale_pages=attn_op_int8 == "mxint8"
    )
    _, _, _, attn_fp16 = _run_path(inp, int8=False, with_attention=True)
    _, _, _, attn_int8 = _run_path(
        inp, int8=True, with_attention=True, attn_op_int8=attn_op_int8
    )

    _assert_attention_matches(attn_int8, attn_fp16)


def test_qaic_mha_ragged_paged_scaled_noncausal_prefill() -> None:
    """`attention.mha.ragged.paged.scaled` keeps a noncausal sliding window.

    The window covers every prompt, so each row but the last attends to later
    keys, which a causal int8 op would drop.
    """
    inp = _inputs(seed=31)
    attn = [
        _run_path(
            inp,
            int8=int8,
            with_attention=True,
            mask_str="sliding_window_noncausal",
            local_window_size=8,
        )[3]
        for int8 in (False, True)
    ]
    _assert_attention_matches(attn[1], attn[0])


def _assert_attention_matches(
    attn_int8: np.ndarray | None, attn_fp16: np.ndarray | None
) -> None:
    assert attn_fp16 is not None and attn_int8 is not None
    scale = float(np.abs(attn_fp16.astype(np.float32)).max())
    assert scale > 0, "fp16 attention output is all zero"
    # Softmax-weighted averages of dequantized V: the per-element error stays a
    # small fraction of the output range rather than of any single V element.
    np.testing.assert_allclose(
        attn_int8.astype(np.float32),
        attn_fp16.astype(np.float32),
        rtol=0.05,
        atol=scale * 0.05,
    )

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
"""Graph-level gate for the QAIC `attention.msa.ragged.paged` overlay.

Drives the op through a MAX graph with the canonical operand list (the order
`max.nn._graph_ops._msa_sparse_attention_ragged_values` emits), typed and placed
as the paged KV cache inputs are in production, and compares against an f64
numpy block-sparse reference. QAIC runs the op in fp16, so the graph builds it
directly rather than through `msa_sparse_attention_ragged`, which types its
output bf16.

The selection edge cases (-1 padding, out-of-range and past-diagonal ids) live
in the kernel test; this gate covers what the graph layer can break: the
selection's per-kv-head stride, the padded page-table stride, symbolic
dimensions, the scalar operands' placement, and the overlay's routing on
`max_prompt_length` (decode and verify below 9, prefill above) and raises.

The QSA tests drive the indexer's key store, compression, and block-score
ops and its selected-token consumer through the same graph path.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn.kv_cache import PACKED_PAGE_STRIDE, padded_lut_cols
from max.nn.kv_cache.input_types import MIXED_STEP_SPLIT_SIZE

_HEAD_DIM = 128
_PAGE = 128
_NUM_LAYERS = 2
_LAYER_IDX = 1
# The op's msa_scalar_args operand, which the MSA kernels don't read.
_MSA_SCALAR_SENTINEL = 42
_SCALE = 1.0 / np.sqrt(_HEAD_DIM)


@dataclass(frozen=True)
class _Case:
    group: int
    n_kv_heads: int
    topk: int

    @property
    def num_heads(self) -> int:
        return self.group * self.n_kv_heads


_CASE_A = _Case(group=16, n_kv_heads=1, topk=4)
# Two kv heads put the second head's selection `total_q` rows in; topk 16
# against an 18-block prefix fills every slot.
_CASE_B = _Case(group=8, n_kv_heads=2, topk=16)

# (q_len, cache_len) per sequence.
_SEQS_A = [(40, 1000), (150, 0)]
_SEQS_B = [(1, 300), (9, 0), (200, 2100), (130, 77)]
# Few enough tokens that the kernel splits each sequence's blocks across
# cores and reduces the partials.
_SEQS_KEY_SPLIT = [(16, 1000), (5, 0)]
# Appended to `_SEQS_KEY_SPLIT`, the first tail alone takes the launch past
# the overlay's split threshold (`MSA_KEY_SPLIT_TOKENS`), so the same tokens
# run unsplit.
_UNSPLIT_TAILS = [(10, 0), (12, 300)]


def _inputs(
    case: _Case, seqs: list[tuple[int, int]], seed: int
) -> list[np.ndarray]:
    """Returns host operands in graph-input order."""
    rng = np.random.default_rng(seed)
    total_q = sum(q for q, _ in seqs)
    pages = [-(-(q + c) // _PAGE) for q, c in seqs]
    num_blocks = sum(pages) + 1
    kv = rng.uniform(
        -1,
        1,
        (num_blocks, 2, _NUM_LAYERS, _PAGE, case.n_kv_heads, _HEAD_DIM),
    ).astype(np.float16)
    # Reverse page assignment so no two logical pages are physically adjacent;
    # the pad columns stay 0, the pool's null block, as the cache manager
    # writes them.
    lut = np.zeros((len(seqs), padded_lut_cols(max(pages))), dtype=np.uint32)
    next_page = num_blocks
    for b, n in enumerate(pages):
        for p in range(n):
            next_page -= 1
            lut[b, p] = next_page
    q = rng.uniform(-2, 2, (total_q, case.num_heads, _HEAD_DIM)).astype(
        np.float16
    )
    sel = np.full((case.n_kv_heads, total_q, case.topk), -1, dtype=np.int32)
    tok = 0
    for q_len, cache_len in seqs:
        for i in range(q_len):
            diag = (cache_len + i) // _PAGE
            for h in range(case.n_kv_heads):
                n = min(case.topk, diag + 1)
                picks = rng.choice(diag, size=n - 1, replace=False)
                row = np.concatenate(([diag], picks)).astype(np.int32)
                rng.shuffle(row)
                sel[h, tok, :n] = row
            tok += 1
    q_offsets = np.cumsum([0] + [q for q, _ in seqs]).astype(np.uint32)
    cache_offsets = np.cumsum([0] + [q + c for q, c in seqs]).astype(np.uint32)
    return [
        q,
        q_offsets,
        cache_offsets,
        np.array([cache_offsets[-1]], dtype=np.uint32),
        kv,
        np.array([PACKED_PAGE_STRIDE], dtype=np.int64),
        np.array([c for _, c in seqs], dtype=np.uint32),
        lut,
        np.array([max(q for q, _ in seqs)], dtype=np.uint32),
        np.array([max(c for _, c in seqs)], dtype=np.uint32),
        np.array([_MSA_SCALAR_SENTINEL], dtype=np.int64),
        sel,
    ]


def _leading(
    inp: list[np.ndarray], seqs: list[tuple[int, int]], n: int
) -> list[np.ndarray]:
    """Returns `inp` restricted to its first `n` sequences, over the same
    cache pages."""
    q_len = sum(q for q, _ in seqs[:n])
    (q, q_off, c_off, _, kv, stride, clen, lut, _, _, scalars, sel) = inp
    return [
        q[:q_len],
        q_off[: n + 1],
        c_off[: n + 1],
        np.array([c_off[n]], dtype=np.uint32),
        kv,
        stride,
        clen[:n],
        lut[:n],
        np.array([max(q for q, _ in seqs[:n])], dtype=np.uint32),
        np.array([max(c for _, c in seqs[:n])], dtype=np.uint32),
        scalars,
        sel[:, :q_len],
    ]


def _reference(
    case: _Case, seqs: list[tuple[int, int]], inp: list[np.ndarray]
) -> np.ndarray:
    q = inp[0].astype(np.float64)
    kv = inp[4].astype(np.float64)
    lut = inp[7]
    sel = inp[11]
    g = case.group
    out = np.zeros_like(q)
    tok = 0
    for b, (q_len, cache_len) in enumerate(seqs):
        seqlen_k = q_len + cache_len
        for i in range(q_len):
            qpos = cache_len + i
            for kh in range(case.n_kv_heads):
                keys = [
                    k
                    for blk in sorted({int(x) for x in sel[kh, tok]} - {-1})
                    for k in range(blk * _PAGE, (blk + 1) * _PAGE)
                    if k < seqlen_k and k <= qpos
                ]
                pages = lut[b, [k // _PAGE for k in keys]]
                rows = [k % _PAGE for k in keys]
                k_mat = kv[pages, 0, _LAYER_IDX, rows, kh]
                v_mat = kv[pages, 1, _LAYER_IDX, rows, kh]
                heads = slice(kh * g, (kh + 1) * g)
                logits = q[tok, heads] @ k_mat.T * _SCALE
                p = np.exp(logits - logits.max(axis=1, keepdims=True))
                p /= p.sum(axis=1, keepdims=True)
                out[tok, heads] = p @ v_mat
            tok += 1
    return out


def _graph(case: _Case, dev_ref: DeviceRef) -> Graph:
    """Builds the op with production's symbolic dims and operand placement.

    `kv_blocks` dims past the page count stay static: the overlay reads
    `n_kv_heads`, `head_dim` and the page size from them at compile time.
    """
    cpu = DeviceRef.CPU()
    input_types = [
        TensorType(
            DType.float16,
            ["total_q", case.num_heads, _HEAD_DIM],
            device=dev_ref,
        ),
        TensorType(DType.uint32, ["batch_p1"], device=dev_ref),
        TensorType(DType.uint32, ["batch_p1"], device=dev_ref),
        TensorType(DType.uint32, [1], device=cpu),
        BufferType(
            DType.float16,
            [
                "total_pages",
                2,
                _NUM_LAYERS,
                _PAGE,
                case.n_kv_heads,
                _HEAD_DIM,
            ],
            device=dev_ref,
        ),
        TensorType(DType.int64, [1], device=cpu),
        TensorType(DType.uint32, ["batch_size"], device=dev_ref),
        TensorType(
            DType.uint32, ["batch_size", "max_num_pages"], device=dev_ref
        ),
        TensorType(DType.uint32, [1], device=cpu),
        TensorType(DType.uint32, [1], device=cpu),
        TensorType(DType.int64, [1], device=cpu),
        TensorType(
            DType.int32,
            [case.n_kv_heads, "total_q", case.topk],
            device=dev_ref,
        ),
    ]
    with Graph(
        f"qaic_msa_g{case.group}_h{case.n_kv_heads}_k{case.topk}",
        input_types=input_types,
    ) as graph:
        (
            q,
            roff,
            croff,
            total_ctx,
            blocks,
            page_stride,
            clen,
            lut,
            max_prompt,
            max_cache,
            scalar_args,
            sel,
        ) = graph.inputs
        out = ops.inplace_custom(
            "attention.msa.ragged.paged",
            device=dev_ref,
            values=[
                q.tensor,
                roff.tensor,
                croff.tensor,
                total_ctx.tensor,
                blocks.buffer,
                page_stride.tensor,
                clen.tensor,
                lut.tensor,
                max_prompt.tensor,
                max_cache.tensor,
                scalar_args.tensor,
                ops.constant(_LAYER_IDX, dtype=DType.uint32, device=cpu),
                sel.tensor,
                ops.constant(
                    np.zeros(MIXED_STEP_SPLIT_SIZE, dtype=np.uint32),
                    dtype=DType.uint32,
                    device=cpu,
                ),
                ops.constant(_SCALE, dtype=DType.float32, device=cpu),
            ],
            out_types=[
                TensorType(
                    DType.float16,
                    ["total_q", case.num_heads, _HEAD_DIM],
                    device=dev_ref,
                )
            ],
            parameters={
                "group": case.group,
                "topk": case.topk,
                "sparse_block_size": _PAGE,
            },
        )[0].tensor
        graph.output(out)
    return graph


@functools.cache
def _session() -> tuple[InferenceSession, Accelerator]:
    dev = Accelerator(0)
    return InferenceSession(devices=[dev]), dev


# Each case is a separate kernel compile, so the raise tests reuse case A's.
@functools.cache
def _model(case: _Case) -> Model:
    session, dev = _session()
    return session.load(_graph(case, DeviceRef.from_device(dev)))


def _execute(model: Model, inp: list[np.ndarray]) -> np.ndarray:
    bufs = [
        Buffer.from_numpy(arr).to(model.input_devices[i])
        for i, arr in enumerate(inp)
    ]
    return model.execute(*bufs)[0].to_numpy()


def _assert_close(
    got: np.ndarray, want: np.ndarray, ref_max: float, label: str
) -> None:
    # Absolute, plus relative so a near-zero output cannot pass.
    err = np.abs(got.astype(np.float64) - want).max()
    assert err <= 1e-2 and err <= 0.1 * ref_max, (
        f"{label}: max abs error {err} (ref max {ref_max})"
    )


@dataclass(frozen=True)
class _QsaGeometry:
    dim: int
    group: int
    kv_heads: int
    page: int
    width: int

    @property
    def heads(self) -> int:
        return self.group * self.kv_heads


_QSA_A = _QsaGeometry(dim=256, group=12, kv_heads=2, page=24, width=35)
_QSA_B = _QsaGeometry(dim=128, group=3, kv_heads=4, page=32, width=67)


def _qsa_inputs(geo: _QsaGeometry) -> list[np.ndarray]:
    """Returns QSA operands with ragged, repeated, and empty selections."""
    rng = np.random.default_rng(53)
    q = rng.uniform(-0.5, 0.5, (3, geo.heads, geo.dim)).astype(np.float16)
    kv = rng.uniform(
        -0.5, 0.5, (8, 2, 1, geo.page, geo.kv_heads, geo.dim)
    ).astype(np.float16)
    lut = np.array([[7, 5, 3, 1], [6, 4, 2, 0]], dtype=np.uint32)
    cache_lengths = np.array(
        [3 * geo.page - 2, 3 * geo.page - 1], dtype=np.uint32
    )
    selections = np.full((3, geo.width), np.iinfo(np.int32).max, dtype=np.int32)
    full = geo.width - 2
    first = (int(cache_lengths[0]) - full) // 2
    selections[0, :full] = np.arange(first, first + full, dtype=np.int32)
    selections[1, :7] = (
        int(cache_lengths[0]) - 22 + np.array([0, 1, 2, 3, 0, 1, 2])
    )
    counts = np.array([full, 7, 0], dtype=np.int32)
    offsets = np.array([0, 2, 3], dtype=np.uint32)
    return [
        q,
        offsets,
        kv,
        np.array([PACKED_PAGE_STRIDE], dtype=np.int64),
        cache_lengths,
        lut,
        np.array([2], dtype=np.uint32),
        np.array([4 * geo.page], dtype=np.uint32),
        selections,
        counts,
    ]


@functools.cache
def _qsa_model(
    geo: _QsaGeometry,
    output_heads: int | None = None,
    output_dim: int | None = None,
) -> Model:
    """Builds a QSA model with independent symbolic operand dimensions.

    Args:
        geo: The cache and selection geometry.
        output_heads: The declared number of output heads; defaults to the
            geometry's query heads.
        output_dim: The declared output head dimension; defaults to the
            geometry's head dimension.

    Returns:
        The compiled graph used by the numerical and shape checks.
    """
    session, dev = _session()
    dev_ref = DeviceRef.from_device(dev)
    cpu = DeviceRef.CPU()
    scale = 1.0 / np.sqrt(geo.dim)
    with Graph(
        f"qsa_msa_d{geo.dim}_g{geo.group}_h{geo.kv_heads}_w{geo.width}",
        input_types=[
            TensorType(
                DType.float16, ["total_q", "q_heads", "q_dim"], device=dev_ref
            ),
            TensorType(DType.uint32, ["batch_p1"], device=dev_ref),
            BufferType(
                DType.float16,
                ["pages", "kv_planes", 1, geo.page, geo.kv_heads, geo.dim],
                device=dev_ref,
            ),
            TensorType(DType.int64, [1], device=cpu),
            TensorType(DType.uint32, ["batch"], device=dev_ref),
            TensorType(DType.uint32, ["batch", "lut_stride"], device=dev_ref),
            TensorType(DType.uint32, [1], device=cpu),
            TensorType(DType.uint32, [1], device=cpu),
            TensorType(
                DType.int32, ["selection_rows", geo.width], device=dev_ref
            ),
            TensorType(DType.int32, ["count_rows"], device=dev_ref),
        ],
    ) as graph:
        query, roff, blocks, stride, clen, lookup, prompt, cache, picks, n = (
            graph.inputs
        )
        output = ops.inplace_custom(
            "attention.qsa.ragged.paged",
            device=dev_ref,
            values=[
                query.tensor,
                roff.tensor,
                blocks.buffer,
                stride.tensor,
                clen.tensor,
                lookup.tensor,
                prompt.tensor,
                cache.tensor,
                ops.constant(0, DType.uint32, device=cpu),
                picks.tensor,
                n.tensor,
                ops.constant(scale, DType.float32, device=cpu),
            ],
            out_types=[
                TensorType(
                    DType.float16,
                    [
                        "total_q",
                        geo.heads if output_heads is None else output_heads,
                        geo.dim if output_dim is None else output_dim,
                    ],
                    device=dev_ref,
                )
            ],
            parameters={
                "target": "npu",
                "group": geo.group,
                "warps": 4,
                "unroll": 1,
            },
        )[0].tensor
        graph.output(output)
    return session.load(graph)


@pytest.mark.parametrize(
    "geo",
    [
        pytest.param(_QSA_A, id="d256_g12_hkv2_w35"),
        pytest.param(_QSA_B, id="d128_g3_hkv4_w67"),
    ],
)
def test_qaic_qsa_attention_uses_msa_backend(geo: _QsaGeometry) -> None:
    """Checks the QSA graph operands against selected-token attention.

    Args:
        geo: The cache and selection geometry.
    """
    arrays = _qsa_inputs(geo)
    q, _, kv, _, _, lut, _, _, selections, counts = arrays
    scale = 1.0 / np.sqrt(geo.dim)
    model = _qsa_model(geo)
    actual = _execute(model, arrays)
    expected = np.zeros_like(q, dtype=np.float64)
    for row, count in enumerate(counts):
        batch = 0 if row < 2 else 1
        if count == 0:
            continue
        tokens = selections[row, :count]
        pages = lut[batch, tokens // geo.page]
        for head in range(geo.heads):
            kv_head = head // geo.group
            k = kv[pages, 0, 0, tokens % geo.page, kv_head].astype(np.float64)
            v = kv[pages, 1, 0, tokens % geo.page, kv_head].astype(np.float64)
            scores = k @ q[row, head].astype(np.float64) * scale
            weights = np.exp(scores - scores.max())
            expected[row, head] = weights @ v / weights.sum()
    _assert_close(actual, expected, np.abs(expected).max(), "QSA graph output")
    np.testing.assert_array_equal(actual[2], 0)
    np.testing.assert_array_equal(_execute(model, arrays), actual)


@pytest.mark.parametrize(
    ("operand", "shape", "message"),
    [
        pytest.param(0, (3, 23, 256), "q shape disagrees", id="q_heads"),
        pytest.param(0, (3, 24, 255), "q shape disagrees", id="q_dim"),
        pytest.param(
            8,
            (2, 35),
            "token_indices row count disagrees",
            id="selection_short",
        ),
        pytest.param(
            8, (4, 35), "token_indices row count disagrees", id="selection_long"
        ),
        pytest.param(9, (2,), "counts row count disagrees", id="counts_short"),
        pytest.param(9, (4,), "counts row count disagrees", id="counts_long"),
        pytest.param(
            2,
            (8, 1, 1, 24, 2, 256),
            "exactly two K/V planes",
            id="kv_one_plane",
        ),
        pytest.param(
            2,
            (8, 3, 1, 24, 2, 256),
            "exactly two K/V planes",
            id="kv_three_planes",
        ),
    ],
)
def test_qaic_qsa_attention_rejects_input_shape(
    operand: int, shape: tuple[int, ...], message: str
) -> None:
    """Checks that inconsistent operand shapes raise before dispatch.

    Args:
        operand: The index of the malformed graph input.
        shape: The invalid shape of that input, in `_QSA_A`'s geometry.
        message: The expected registration error.
    """
    arrays = _qsa_inputs(_QSA_A)
    arrays[operand] = np.zeros(shape, dtype=arrays[operand].dtype)
    model = _qsa_model(_QSA_A)
    with pytest.raises(Exception, match=message):
        _execute(model, arrays)


@pytest.mark.parametrize(
    ("output_heads", "output_dim"),
    [(23, 256), (24, 255)],
    ids=["output_heads", "output_dim"],
)
def test_qaic_qsa_attention_rejects_output_shape(
    output_heads: int, output_dim: int
) -> None:
    """Checks that output head geometry is validated before dispatch.

    Args:
        output_heads: The declared number of output heads.
        output_dim: The declared output head dimension.
    """
    model = _qsa_model(_QSA_A, output_heads, output_dim)
    with pytest.raises(Exception, match="output shape disagrees"):
        _execute(model, _qsa_inputs(_QSA_A))


# Score columns past the block stride are the `top_k` pad the kernel fills.
_SCORE_MAX_BLOCKS = 40
_SCORE_PAD = 5
# The second of three sequences is empty, so the third's key base must come
# from its own index rather than its first query row.
_SCORE_OFFSETS = [0, 4, 4, 6]
_SCORE_POSITIONS = [3, 70, 159, 0, 37, 319]


@functools.cache
def _score_model(num_heads: int, dim: int, ratio: int) -> Model:
    session, dev = _session()
    dev_ref = DeviceRef.from_device(dev)
    with Graph(
        f"qsa_block_score_h{num_heads}_d{dim}_r{ratio}",
        input_types=[
            TensorType(DType.float16, ["rows", num_heads, dim], device=dev_ref),
            TensorType(DType.float16, ["key_rows", dim], device=dev_ref),
            TensorType(DType.int32, ["rows"], device=dev_ref),
            TensorType(DType.uint32, ["batch_p1"], device=dev_ref),
        ],
    ) as graph:
        q, keys, positions, offsets = graph.inputs
        scores = ops.custom(
            "qsa_block_score",
            device=dev_ref,
            values=[q.tensor, keys.tensor, positions.tensor, offsets.tensor],
            out_types=[
                TensorType(
                    DType.float32,
                    ["rows", _SCORE_MAX_BLOCKS + _SCORE_PAD],
                    device=dev_ref,
                )
            ],
            parameters={
                "num_heads": num_heads,
                "head_dim": dim,
                "ratio": ratio,
                "score_scale": float(np.sqrt(dim)),
            },
        )[0].tensor
        graph.output(scores)
    return session.load(graph)


@pytest.mark.parametrize(
    ("num_heads", "dim", "ratio"),
    [(4, 128, 4), (12, 64, 8)],
    ids=["h4_d128_r4", "h12_d64_r8"],
)
def test_qaic_qsa_block_score(num_heads: int, dim: int, ratio: int) -> None:
    """Checks block scores, the causal mask, and the pad columns against a
    float64 reference.

    Args:
        num_heads: The indexer query heads summed into each score.
        dim: The indexer head dimension.
        ratio: The tokens pooled into each compressed block.
    """
    rng = np.random.default_rng(29)
    rows = len(_SCORE_POSITIONS)
    batch = len(_SCORE_OFFSETS) - 1
    q = rng.uniform(-1, 1, (rows, num_heads, dim)).astype(np.float16)
    keys = rng.uniform(-1, 1, (batch * _SCORE_MAX_BLOCKS, dim)).astype(
        np.float16
    )
    positions = np.array(_SCORE_POSITIONS, dtype=np.int32)
    offsets = np.array(_SCORE_OFFSETS, dtype=np.uint32)
    got = _execute(
        _score_model(num_heads, dim, ratio), [q, keys, positions, offsets]
    )

    want = np.full(got.shape, -np.inf)
    for row in range(rows):
        seq = int(np.searchsorted(offsets, row, side="right")) - 1
        visible = min((int(positions[row]) + 1) // ratio, _SCORE_MAX_BLOCKS)
        base = seq * _SCORE_MAX_BLOCKS
        dots = q[row].astype(np.float64) @ keys[base : base + visible].T.astype(
            np.float64
        )
        want[row, :visible] = np.maximum(dots, 0).sum(axis=0) / np.sqrt(dim)
    masked = np.isneginf(want)
    np.testing.assert_array_equal(np.isneginf(got), masked)
    _assert_close(
        got[~masked], want[~masked], np.abs(want[~masked]).max(), "block score"
    )


_COMPRESS_PAGE = 16
_COMPRESS_PAGES_PER_SEQ = 4
_COMPRESS_LAYERS = 2
_COMPRESS_LAYER = 1
_COMPRESS_EPS = 1e-6
# A partial last block, an empty sequence, and one that straddles pages.
_COMPRESS_COUNTS = [37, 0, 50]


def _compress_inputs(
    dim: int, rotary: int, freq_dtype: DType
) -> list[np.ndarray]:
    """Returns compression operands with each sequence's pages reversed."""
    rng = np.random.default_rng(31)
    batch = len(_COMPRESS_COUNTS)
    max_tokens = _COMPRESS_PAGE * _COMPRESS_PAGES_PER_SEQ
    num_pages = batch * _COMPRESS_PAGES_PER_SEQ + 1
    kv = rng.uniform(
        -1, 1, (num_pages, 2, _COMPRESS_LAYERS, _COMPRESS_PAGE, 1, dim)
    ).astype(np.float16)
    lut = np.zeros(
        (batch, padded_lut_cols(_COMPRESS_PAGES_PER_SEQ)), dtype=np.uint32
    )
    next_page = num_pages
    for b in range(batch):
        for p in range(_COMPRESS_PAGES_PER_SEQ):
            next_page -= 1
            lut[b, p] = next_page
    angles = np.outer(
        np.arange(max_tokens), 1e4 ** (-np.arange(rotary // 2) / (rotary // 2))
    )
    freqs = np.stack([np.cos(angles), np.sin(angles)], axis=-1).reshape(
        max_tokens, rotary
    )
    return [
        rng.uniform(-0.25, 0.25, dim).astype(np.float16),
        freqs.astype(freq_dtype.to_numpy()),
        np.array(_COMPRESS_COUNTS, dtype=np.int32),
        kv,
        np.array([PACKED_PAGE_STRIDE], dtype=np.int64),
        np.array(_COMPRESS_COUNTS, dtype=np.uint32),
        lut,
        np.array([1], dtype=np.uint32),
        np.array([max_tokens], dtype=np.uint32),
    ]


@functools.cache
def _compress_model(
    dim: int,
    rotary: int,
    ratio: int,
    freq_dtype: DType,
    layer_idx: int = _COMPRESS_LAYER,
) -> Model:
    session, dev = _session()
    dev_ref = DeviceRef.from_device(dev)
    cpu = DeviceRef.CPU()
    max_blocks = _COMPRESS_PAGE * _COMPRESS_PAGES_PER_SEQ // ratio
    with Graph(
        f"qsa_compress_d{dim}_r{rotary}_x{ratio}_{freq_dtype.name}_l{layer_idx}",
        input_types=[
            TensorType(DType.float16, [dim], device=dev_ref),
            TensorType(freq_dtype, ["positions", rotary], device=dev_ref),
            TensorType(DType.int32, ["batch"], device=dev_ref),
            BufferType(
                DType.float16,
                [
                    "pages",
                    2,
                    _COMPRESS_LAYERS,
                    _COMPRESS_PAGE,
                    1,
                    dim,
                ],
                device=dev_ref,
            ),
            TensorType(DType.int64, [1], device=cpu),
            TensorType(DType.uint32, ["batch"], device=dev_ref),
            TensorType(DType.uint32, ["batch", "lut_stride"], device=dev_ref),
            TensorType(DType.uint32, [1], device=cpu),
            TensorType(DType.uint32, [1], device=cpu),
        ],
    ) as graph:
        gamma, freqs, counts, blocks, stride, clen, lookup, prompt, cache = (
            graph.inputs
        )
        keys = ops.inplace_custom(
            "attention.qsa.compress_keys.paged",
            device=dev_ref,
            values=[
                gamma.tensor,
                freqs.tensor,
                counts.tensor,
                blocks.buffer,
                stride.tensor,
                clen.tensor,
                lookup.tensor,
                prompt.tensor,
                cache.tensor,
                ops.constant(layer_idx, DType.uint32, device=cpu),
            ],
            out_types=[
                TensorType(
                    DType.float16,
                    [counts.tensor.shape[0] * max_blocks, dim],
                    device=dev_ref,
                )
            ],
            parameters={
                "head_dim": dim,
                "rotary_dim": rotary,
                "ratio": ratio,
                "eps": _COMPRESS_EPS,
            },
        )[0].tensor
        graph.output(keys)
    return session.load(graph)


def _compress_reference(
    inp: list[np.ndarray], dim: int, rotary: int, ratio: int, max_blocks: int
) -> dict[int, np.ndarray]:
    """Returns each complete block's compressed key by output row.

    The pooled mean and the normalized key round through fp16 where the
    kernel stores them.
    """
    gamma, freqs, counts, kv, _, _, lut, _, _ = inp
    half = rotary // 2
    out = {}
    for b, count in enumerate(counts):
        for block in range(min(int(count) // ratio, max_blocks)):
            tokens = np.arange(block * ratio, (block + 1) * ratio)
            pages = lut[b, tokens // _COMPRESS_PAGE]
            raw = kv[pages, 0, _COMPRESS_LAYER, tokens % _COMPRESS_PAGE, 0]
            mean = (
                (raw.astype(np.float32).sum(axis=0) / ratio)
                .astype(np.float16)
                .astype(np.float64)
            )
            inv_rms = 1 / np.sqrt(np.mean(mean**2) + _COMPRESS_EPS)
            key = (
                (mean * inv_rms * (1 + gamma.astype(np.float64)))
                .astype(np.float16)
                .astype(np.float64)
            )
            row = freqs[block * ratio].astype(np.float64)
            cos, sin = row[0::2], row[1::2]
            x1, x2 = key[:half].copy(), key[half:rotary].copy()
            key[:half] = x1 * cos - x2 * sin
            key[half:rotary] = x2 * cos + x1 * sin
            out[b * max_blocks + block] = key
    return out


@pytest.mark.parametrize(
    ("dim", "rotary", "ratio", "freq_dtype"),
    [
        pytest.param(128, 64, 4, DType.float32, id="d128_rot64_x4_fp32"),
        pytest.param(64, 32, 2, DType.float16, id="d64_rot32_x2_fp16"),
    ],
)
def test_qaic_qsa_compress_keys(
    dim: int, rotary: int, ratio: int, freq_dtype: DType
) -> None:
    """Checks every complete block's compressed key against a float64
    reference.

    Args:
        dim: The indexer head dimension.
        rotary: The channels RoPE rotates.
        ratio: The tokens pooled into each block.
        freq_dtype: The frequency table's dtype.
    """
    max_blocks = _COMPRESS_PAGE * _COMPRESS_PAGES_PER_SEQ // ratio
    inp = _compress_inputs(dim, rotary, freq_dtype)
    got = _execute(_compress_model(dim, rotary, ratio, freq_dtype), inp)
    want = _compress_reference(inp, dim, rotary, ratio, max_blocks)
    assert want, "no complete blocks to check"
    rows = sorted(want)
    want_rows = np.stack([want[r] for r in rows])
    _assert_close(
        got[rows], want_rows, np.abs(want_rows).max(), "compressed keys"
    )


def test_qaic_qsa_compress_keys_rejects_layer() -> None:
    """Checks that a layer index past the cache's layers raises."""
    model = _compress_model(128, 64, 4, DType.float32, _COMPRESS_LAYERS)
    with pytest.raises(Exception, match="layer_idx is outside"):
        _execute(model, _compress_inputs(128, 64, DType.float32))


# A fresh sequence, one that continues into its second page, and an empty one.
_STORE_CACHED = [5, 19, 0]
_STORE_STEP = [6, 4, 0]


def _store_inputs(dim: int) -> list[np.ndarray]:
    """Returns index-key store operands with each sequence's pages reversed."""
    rng = np.random.default_rng(37)
    batch = len(_STORE_STEP)
    num_pages = batch * _COMPRESS_PAGES_PER_SEQ + 1
    kv = rng.uniform(
        -1, 1, (num_pages, 2, _COMPRESS_LAYERS, _COMPRESS_PAGE, 1, dim)
    ).astype(np.float16)
    lut = np.zeros(
        (batch, padded_lut_cols(_COMPRESS_PAGES_PER_SEQ)), dtype=np.uint32
    )
    next_page = num_pages
    for b in range(batch):
        for p in range(_COMPRESS_PAGES_PER_SEQ):
            next_page -= 1
            lut[b, p] = next_page
    total = sum(_STORE_STEP)
    return [
        rng.uniform(-1, 1, (total, 1, dim)).astype(np.float16),
        kv,
        np.array([PACKED_PAGE_STRIDE], dtype=np.int64),
        np.array(_STORE_CACHED, dtype=np.uint32),
        lut,
        np.concatenate([[0], np.cumsum(_STORE_STEP)]).astype(np.uint32),
        np.array([max(_STORE_STEP)], dtype=np.uint32),
        np.array([_COMPRESS_PAGE * _COMPRESS_PAGES_PER_SEQ], dtype=np.uint32),
    ]


@functools.cache
def _store_model(dim: int) -> Model:
    session, dev = _session()
    dev_ref = DeviceRef.from_device(dev)
    cpu = DeviceRef.CPU()
    with Graph(
        f"qsa_store_index_key_d{dim}",
        input_types=[
            TensorType(DType.float16, ["tokens", 1, dim], device=dev_ref),
            BufferType(
                DType.float16,
                [
                    "pages",
                    2,
                    _COMPRESS_LAYERS,
                    _COMPRESS_PAGE,
                    1,
                    dim,
                ],
                device=dev_ref,
            ),
            TensorType(DType.int64, [1], device=cpu),
            TensorType(DType.uint32, ["batch"], device=dev_ref),
            TensorType(DType.uint32, ["batch", "lut_stride"], device=dev_ref),
            TensorType(DType.uint32, ["offsets"], device=dev_ref),
            TensorType(DType.uint32, [1], device=cpu),
            TensorType(DType.uint32, [1], device=cpu),
        ],
    ) as graph:
        keys, blocks, stride, clen, lookup, offsets, prompt, cache = (
            graph.inputs
        )
        ops.inplace_custom(
            "attention.qsa.store_index_key.paged",
            device=dev_ref,
            values=[
                keys.tensor,
                blocks.buffer,
                stride.tensor,
                clen.tensor,
                lookup.tensor,
                offsets.tensor,
                prompt.tensor,
                cache.tensor,
                ops.constant(_COMPRESS_LAYER, DType.uint32, device=cpu),
            ],
            parameters={"head_dim": dim},
        )
        graph.output(ops.buffer_load(blocks.buffer))
    return session.load(graph)


@pytest.mark.parametrize("dim", [128, 64])
def test_qaic_qsa_store_index_key(dim: int) -> None:
    """Checks that the store writes exactly this step's rows of one layer.

    Args:
        dim: The indexer head dimension.
    """
    inp = _store_inputs(dim)
    keys, kv, _, _, lut, offsets, _, _ = inp
    want = kv.copy()
    for b, (cached, step) in enumerate(
        zip(_STORE_CACHED, _STORE_STEP, strict=True)
    ):
        for i in range(step):
            pos = cached + i
            page = lut[b, pos // _COMPRESS_PAGE]
            want[page, 0, _COMPRESS_LAYER, pos % _COMPRESS_PAGE, 0] = keys[
                offsets[b] + i, 0
            ]
    got = _execute(_store_model(dim), inp)
    np.testing.assert_array_equal(got, want)


def _check_case(case: _Case, seqs: list[tuple[int, int]], seed: int) -> None:
    """Checks one graph launch against the reference, and its rerun bitwise."""
    inp = _inputs(case, seqs, seed=seed)
    model = _model(case)
    got = _execute(model, inp)
    want = _reference(case, seqs, inp)
    ref_max = np.abs(want).max()
    assert ref_max > 0, "reference output is all zero"
    _assert_close(got, want, ref_max, "output")
    np.testing.assert_array_equal(_execute(model, inp), got)


@pytest.mark.parametrize(
    ("case", "seqs"),
    [(_CASE_A, _SEQS_A), (_CASE_B, _SEQS_B), (_CASE_A, _SEQS_KEY_SPLIT)],
    ids=["g16_hkv1_topk4", "g8_hkv2_topk16", "g16_hkv1_topk4_key_split"],
)
def test_qaic_msa_attention_ragged_paged_prefill(
    case: _Case, seqs: list[tuple[int, int]]
) -> None:
    """The overlay computes block-sparse prefill attention from a graph."""
    _check_case(case, seqs, seed=3)


@pytest.mark.parametrize(
    ("case", "seqs"),
    [
        (_CASE_A, [(1, 300), (1, 50)]),
        (_CASE_A, [(8, 300), (3, 50)]),
        (_CASE_A, [(1, 300), (8, 50), (2, 0)]),
        (_CASE_B, [(1, 300), (4, 50), (2, 0)]),
    ],
    ids=["decode", "verify_ragged", "mixed", "mixed_hkv2"],
)
def test_qaic_msa_attention_ragged_paged_decode_verify(
    case: _Case, seqs: list[tuple[int, int]]
) -> None:
    """Decode and speculative-verify launches run through the graph.

    `max_q_len` 1 is decode, where causal masking reduces to the cache-end
    tail clamp; 2 through 8 is verify, where draft token `t` sits at
    `cache_lengths[b] + t` and the per-row causal mask is real. The mixed
    cases carry both in one launch, ragged.
    """
    _check_case(case, seqs, seed=5)


def _shared_selection(inp: list[np.ndarray]) -> None:
    """Gives every token the same selection, in place.

    The four blocks {0, 2, 5, 7} lie in range of a 1000-token cache; block 7
    is out of range or past the diagonal for the shorter appended sequences
    and is dropped by the kernel and the oracle alike. Equal block costs
    put a lone sequence's four partials on cores 0, 4, 8 and 12 when the
    split runs, whose merge tree reassociates the unsplit left fold; random
    per-token selections could spread the union over fewer cores and hit
    the same association.
    """
    inp[11][:] = np.array([7, 0, 5, 2], dtype=np.int32)


def _with_prompt(inp: list[np.ndarray], max_prompt: int) -> list[np.ndarray]:
    """Returns `inp` with `max_prompt_length` overridden.

    A host scalar the overlay routes on but never passes to the kernel, so
    overriding it exercises the routing alone.
    """
    out = list(inp)
    out[8] = np.array([max_prompt], dtype=np.uint32)
    return out


@pytest.mark.parametrize("q_len", [1, 2, 4, 8, 9])
def test_qaic_msa_attention_ragged_paged_routes_on_max_q_len(
    q_len: int,
) -> None:
    """Checks routing using the decode and prefill split reaches.

    Decode splits below two items; prefill splits up to 24 tokens. A split
    result's merge order differs from the unsplit result bitwise. Every
    launch slices one input so its first sequence keeps the same keys and
    pages throughout the comparisons.

    - For ``q_len <= 8``, a two-sequence probe runs unsplit in decode mode.
      Its at most 16 tokens split under a ``max_prompt_length = 9``
      override, which selects prefill. The lone launch must still split.
    - For ``q_len = 9``, the lone prefill launch splits and differs from
      the same rows in a batch past both reaches.

    Args:
        q_len: The number of query tokens per sequence.
    """
    case = _CASE_A
    # Two items disable decode splitting while at most 16 tokens still
    # engage the prefill split under the host routing override.
    probe_seqs = [(q_len, 1000), (q_len, 500)]
    # The unsplit batch: one sequence past the probe and at least 25 tokens
    # (the smallest count prefill cannot split), so the prefill arm runs it
    # unsplit whichever `max_prompt_length` it is given.
    n_full = max(len(probe_seqs) + 1, -(-25 // q_len))
    full_seqs = probe_seqs + [
        (q_len, 500 + 37 * (b + len(probe_seqs)))
        for b in range(n_full - len(probe_seqs))
    ]
    inp = _inputs(case, full_seqs, seed=17)
    _shared_selection(inp)
    lone = _leading(inp, full_seqs, 1)
    full = _leading(inp, full_seqs, len(full_seqs))
    model = _model(case)
    want = _reference(case, full_seqs[:1], lone)
    ref_max = np.abs(want).max()
    assert ref_max > 0, "reference output is all zero"

    # Past both reaches under the override, so the prefill arm runs it
    # unsplit; the first sequence's rows are the unsplit reference for
    # every comparison below.
    unsplit = _execute(model, _with_prompt(full, 9))[:q_len]
    _assert_close(unsplit, want, ref_max, "unsplit")

    if q_len <= 8:
        probe = _leading(inp, full_seqs, len(probe_seqs))
        true_probe = _execute(model, probe)[:q_len]
        over_probe = _execute(model, _with_prompt(probe, 9))[:q_len]
        _assert_close(true_probe, want, ref_max, "decode arm")
        np.testing.assert_array_equal(true_probe, unsplit)
        assert not np.array_equal(over_probe, unsplit), (
            "a two-item launch did not split under max_prompt_length = 9"
        )
        # The lone launch computes too, and deterministically.
        true_arm = _execute(model, lone)
        _assert_close(true_arm, want, ref_max, "decode arm")
        assert not np.array_equal(true_arm, unsplit), (
            "a singleton decode/verify launch did not take the splitting arm"
        )
        np.testing.assert_array_equal(_execute(model, lone), true_arm)
    else:
        # `q_len = 9` is prefill's arm: the lone launch splits, and must
        # differ from the unsplit rows bitwise.
        split = _execute(model, lone)
        _assert_close(split, want, ref_max, "split")
        assert not np.array_equal(split, unsplit), (
            "a max_q_len 9 launch did not take the splitting (prefill) arm"
        )
        np.testing.assert_array_equal(_execute(model, lone), split)


def test_qaic_msa_attention_ragged_paged_rejects_wide_batch() -> None:
    """More sequences than the kernel's VTCM tables hold raise."""
    seqs = [(2, 0)] * 32 + [(9, 0)]
    inp = _inputs(_CASE_A, seqs, seed=7)
    model = _model(_CASE_A)
    with pytest.raises(Exception, match=r"batch exceeds"):
        _execute(model, inp)


def test_qaic_msa_attention_ragged_paged_rejects_wide_page_table() -> None:
    """A page table wider than the kernel's VTCM copy of it raises."""
    seqs = [(40, 1000), (9, 0)]
    inp = _inputs(_CASE_A, seqs, seed=13)
    lut = inp[7]
    wide = np.zeros((lut.shape[0], 8209), dtype=np.uint32)
    wide[:, : lut.shape[1]] = lut
    inp[7] = wide
    model = _model(_CASE_A)
    with pytest.raises(Exception, match=r"page table wider than 8208"):
        _execute(model, inp)


def test_qaic_msa_attention_ragged_paged_key_split_runs() -> None:
    """The key-split case's launch takes the split path.

    A split result's merge order differs from the unsplit one's, so the same
    tokens run past the split threshold must differ bitwise; were the gate
    shut, the key-split prefill case would only retest the unsplit path. The
    unsplit output is first shown not to depend on the rest of the batch, so
    the difference is the split's.
    """
    seqs = [*_SEQS_KEY_SPLIT, *_UNSPLIT_TAILS]
    inp = _inputs(_CASE_A, seqs, seed=11)
    n = len(_SEQS_KEY_SPLIT)
    q_len = sum(q for q, _ in _SEQS_KEY_SPLIT)
    model = _model(_CASE_A)
    split = _execute(model, _leading(inp, seqs, n))
    unsplit = _execute(model, _leading(inp, seqs, n + 1))[:q_len]
    np.testing.assert_array_equal(_execute(model, inp)[:q_len], unsplit)
    assert not np.array_equal(split, unsplit), (
        "the key-split launch matches the unsplit one bitwise"
    )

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
"""Inputs and numpy golden for the DSA layer composite with one plain
residual stream, MLA's rope part in the layer and a given selection
(`dsa_layer_kernel[mhc=False, rope_dim=64, selection_width=2048]`).

A reduced config of a 744B-class DSA layer on one device: hidden 4096,
q_lora 2048, 8 heads of 192 nope + 64 rope query channels and 256 value
channels, the 512 + 64 latent row, 32 experts (top 8, 256-row slices, an
MXFP8 shared expert), and a 2048-wide selection. The selection is dense: a row
that sees at most 2048 positions lists all of them in order, a row past that
lists 2048 of them, shuffled.

The golden follows the layer in float64 and rounds to fp16 where the kernel
stores fp16: the norms (normalize, round, scale by gamma, round), each
projection, the absorbed query, the rope outputs, the attention output, the
residual sums. RoPE is interleaved (pairs `2j, 2j + 1`) at position
`cache_length + i` from a `[positions, 64]` fp16 table of cos/sin pairs,
`rope_theta` 8e6. The MoE is `glm53_moe_golden.reference` at these shapes.

`check` grades the new latent cache rows and the layer's output delta
(`out - x`) against the golden, and against two wrong goldens (no rope; rope
one position late) that a correct kernel must miss by far more than the
tolerance. A row whose MoE routing is a near tie is graded on the flipped
selection when the kernel's output is closer to it (`_near_ties`).

A selection holds physical rows of the latent cache, `block_id * PAGE +
offset` through the case's shuffled page table (B200's sparse MLA contract
with `physical_indices`), -1 past the last: a given selection is built from
positions and mapped, and the golden reads each key at its row, as the
cache does. `make_case(..., identity=True)` gives the kernel the positions
instead (the remap missing), which a case must FAIL.

The `full_*` cases run the layer's own token-level indexer (a "full" layer,
`token_indexer=True`), which writes the selection the attention then reads.
`index_inputs` gives the indexer's inputs the layer computes from `x` (the
LayerNorm key, the `wq_b` query and the head weights), which the test feeds
the standalone indexer (`glm53_index_rope_store`, `glm53_index_score_topk`
at `kpool` 1); `check_full` compares the layer's stored keys and selection
with the standalone's, the selections as sets with near-tie swaps allowed,
then grades the output against the golden over the layer's selection.

The `pair_*` cases run a full layer at layer slot `LAYER_IDX` and then a
shared layer at slot `SHARED_LAYER_IDX` of the same cache (`shared_case`):
its input is the full layer's output and it attends over the full layer's
selection unchanged, which names rows, not layers.

The `l744_*` cases run GLM-5's 744B config at its per-device shapes on an
TP=8 deployment (`use`): hidden 6144, 8 of the 64 heads, all 256
experts in memory and ranked (top 8, 256-row slices of the 2048-wide experts
and the shared expert), and no SwiGLU clamp. `l744_moe_*` are MoE layers over
a given selection; `l744_dense_full_*` are the first layers (layers 0-2): a
full indexer and the dense SwiGLU MLP of width 12288, 1536 a device, whose
MXFP8 grids take the shared expert's slots. `check` also grades every case
against a golden without the feed-forward, which a correct kernel must miss.
"""

from __future__ import annotations

import functools

import glm53_moe_golden as moe
import glm53_token_indexer_golden as tok
import numpy as np

HIDDEN = 4096
Q_LORA = 2048
HEADS = 8
NOPE = 192
ROPE = 64
QK = NOPE + ROPE
V = 256
LAT = 512
ROW = LAT + ROPE
EXPERTS = 32
TOP_K = 8
MOE_DIM = 256
SHARED_DIM = 256
DENSE = False
DENSE_DIM = 1536
SWIGLU_LIMIT = 10.0
WIDTH = 2048
PAGE = 128
LAYERS = 2
LAYER_IDX = 1
SHARED_LAYER_IDX = 0
ROPE_THETA = 8.0e6
RMS_NORM_EPS = 1e-5
EPSILON = 1e-6
SCALE = QK**-0.5

# The configs `use` selects: the reduced GLM-5.3-Flash-sized layer the cases
# without a prefix run, and the 744B layer on one of eight devices, whose
# SwiGLU has no clamp (0; the 744B config has no `swiglu_limit`, and B200
# clamps nothing). Without the clamp the MoE's output grows, so its down
# projections are a further 8x smaller (`FFN_DOWN_STEP`), keeping the
# attention's share of `out` large enough for the wrong goldens to show.
CONFIGS = {
    "reduced": {
        "HIDDEN": 4096,
        "EXPERTS": 32,
        "SWIGLU_LIMIT": 10.0,
        "FFN_DOWN_STEP": 3,
    },
    "744b": {
        "HIDDEN": 6144,
        "EXPERTS": 256,
        "SWIGLU_LIMIT": 0.0,
        "FFN_DOWN_STEP": 6,
    },
}
_PREFIXES = ("l744_moe_", "l744_dense_")

# Tolerances, relative L2 error against the golden.
CACHE_TOL = 2e-3
DELTA_TOL = 1e-2
# The MoE routing's near ties (`_near_ties`): the 744B prefill's flips are at
# gaps of about 4e-4, so 1e-3 leaves about 2.3x margin.
ROUTE_TIE_TOL = 1e-3

# (cache lengths, tokens per sequence) of each case: decode below, at and
# above the selection width and into a new page; a ragged prefill of two
# sequences whose rows cross page boundaries and, in the second, the width.
CASES = {
    "decode_37": ([37], [1]),
    "decode_128": ([128], [1]),
    "decode_2047": ([2047], [1]),
    "decode_2600": ([2600], [1]),
    "prefill_131_29": ([5, 2033], [131, 29]),
    # The benchmark's steps (`DSA_PLAIN_BENCH_ITERS`): decode at 16384,
    # 131072 and 1048576 keys, and a prefill of 2048 rows up to 16384.
    "decode_16383": ([16383], [1]),
    "decode_131071": ([131071], [1]),
    "decode_1048575": ([1048575], [1]),
    "prefill_2048_16k": ([14336], [2048]),
    # Decode steps of several sequences, one token each (the decode entry's
    # rows): four, and nine (past a batched GEMV's group of eight).
    "decode_rows_4": ([37, 2600, 128, 2047], [1, 1, 1, 1]),
    "decode_rows_9": ([37, 128, 2047, 2600, 3000, 129, 1, 500, 4096], [1] * 9),
}

# The full layer's cases: decode below, at and above 2048 visible keys, into
# a new page, at the select's one-pass chunk (32768 keys) and past it (16
# chunks whose winners merge) up to 131072 keys; a ragged prefill crossing
# pages and 2048 whose score rows the layer takes in chunks of 64
# (`SCORE_BUDGET`), three of them, with rows past 2048 keys in the first two
# and both sequences in the second; a prefill up to 131072 keys whose rows
# rank four chunks and merge them; and decode at 140000 and 200000 keys and a
# prefill of 22 rows up to 200001, past the 1024 pages (131072 keys) of page
# table the attention once copied to VTCM; decode at 524291 keys (17 chunks:
# past one merge of 16, two merge levels) and at 1048576 (B200's
# `max_position_embeddings`) and a prefill of 22 rows up to 1048576; and a
# decode and a ragged prefill whose latent page table has unmapped pages
# (`UNMAPPED`).
FULL_CASES = {
    "full_decode_37": ([37], [1]),
    "full_decode_128": ([128], [1]),
    "full_decode_2047": ([2047], [1]),
    "full_decode_2600": ([2600], [1]),
    "full_decode_16500": ([16500], [1]),
    "full_decode_32767": ([32767], [1]),
    "full_decode_131070": ([131070], [1]),
    "full_decode_131071": ([131071], [1]),
    "full_prefill_90_70": ([2040, 100], [90, 70]),
    "full_prefill_22_long": ([131050], [22]),
    "full_decode_140000": ([140000], [1]),
    "full_decode_200000": ([200000], [1]),
    "full_prefill_22_200k": ([199980], [22]),
    "full_decode_524290": ([524290], [1]),
    "full_decode_1048575": ([1048575], [1]),
    "full_prefill_22_1m": ([1048554], [22]),
    "full_unmapped_decode_5000": ([5000], [1]),
    "full_unmapped_prefill_90_70": ([2040, 300], [90, 70]),
    "full_decode_16383": ([16383], [1]),
    "full_prefill_2048_16k": ([14336], [2048]),
    # Decode steps of several sequences, one token each: rows below and past
    # 2048 keys, past a batched GEMV's group of eight, and a row past the
    # select's one-pass chunk (32768 keys: chunks whose winners merge); then
    # the benchmark's steps of 2, 4 and 8 rows at 2600 keys.
    "full_decode_rows_4": ([37, 2600, 2047, 5000], [1, 1, 1, 1]),
    "full_decode_rows_9": (
        [37, 128, 2047, 2600, 5000, 16500, 300, 1000, 4096],
        [1] * 9,
    ),
    "full_decode_rows_2_long": ([40000, 37], [1, 1]),
    "full_decode_2600_x2": ([2600] * 2, [1] * 2),
    "full_decode_2600_x4": ([2600] * 4, [1] * 4),
    "full_decode_2600_x8": ([2600] * 8, [1] * 8),
}
# Pages of a case's latent page table left unmapped, per sequence (none takes
# the step's tokens): their entry is at or above the cache's block count, as
# B200's `PagedKVRemap` reads it, so a kept key on them is -1. The index-K
# cache keeps the full table, so those keys still rank.
UNMAPPED = {
    "full_unmapped_decode_5000": {0: [3, 4, 20]},
    "full_unmapped_prefill_90_70": {0: [1, 9], 1: [0, 1]},
}
SCORE_BUDGET = {"full_prefill_90_70": 600000}

IH = 32
ID = 128
QS_HEAD_SCALE = IH**-0.5
QS_DIM_SCALE = ID**-0.5
LN_EPS = 1e-5


def _f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float64)


def _e4m3_rms() -> float:
    table = moe._e4m3_table()
    codes = np.arange(256)
    valid = (codes & 0x7F) != 0x7F
    return float(np.sqrt(np.mean(table[valid] ** 2)))


def _scales(k: int) -> tuple[int, int]:
    """E8M0 scale bytes that give an MXFP8 projection of `k` inputs of unit
    RMS outputs of about unit RMS."""
    s = round(127 - np.log2(np.sqrt(k) * _e4m3_rms()))
    return (s - 1, s)


# The query's absorbed part and its rope part are drawn larger than unit RMS
# so that each moves the attention logits by O(1): attention that is not
# diffuse over ~2000 random keys, and a rope error the output shows.
_KV_B_GAIN = 2.0
_ROPE_SCALE_STEP = 1
FFN_DOWN_STEP = 3


def _rope_rows_up(grid: np.ndarray) -> np.ndarray:
    """Doubles `q_b_proj`'s rope rows: each head's last 64 rows are two whole
    32-row tiles, whose E8M0 scale bytes (the first 128 of each chunk) step
    up by one."""
    tiles = grid.reshape(HEADS * QK // moe._TILE, Q_LORA // moe._CHUNK_K, -1)
    for h in range(HEADS):
        for t in range((h * QK + NOPE) // moe._TILE, (h + 1) * QK // moe._TILE):
            tiles[t, :, : moe._SCALES] += _ROPE_SCALE_STEP
    return grid


def _set_moe_shapes() -> None:
    moe.HIDDEN = HIDDEN
    moe.EXPERTS = EXPERTS
    moe.TOP_K = TOP_K
    moe.MOE_DIM = MOE_DIM
    moe.SHARED_DIM = SHARED_DIM
    moe.SWIGLU_LIMIT = SWIGLU_LIMIT


def case_info(name: str) -> dict[str, object]:
    """Case `name`'s config, feed-forward and indexer: `config`, `dense`,
    `full`, `pair` (a shared layer follows) and the base case it takes its
    geometry from."""
    base, config, dense, pair = name, "reduced", False, False
    for prefix in _PREFIXES:
        if name.startswith(prefix):
            base, config, dense = name[len(prefix) :], "744b", "dense" in prefix
    if base.startswith("pair_"):
        base, pair = "full_" + base[len("pair_") :], True
    return {
        "config": config,
        "dense": dense,
        "full": base in FULL_CASES,
        "pair": pair,
        "base": base,
    }


def use(config: str, dense: bool) -> None:
    """Selects a config and feed-forward for the functions below; the weights
    are drawn again."""
    global HIDDEN, EXPERTS, SWIGLU_LIMIT, FFN_DOWN_STEP, DENSE
    c = CONFIGS[config]
    HIDDEN, EXPERTS, SWIGLU_LIMIT = c["HIDDEN"], c["EXPERTS"], c["SWIGLU_LIMIT"]
    FFN_DOWN_STEP = c["FFN_DOWN_STEP"]
    DENSE = dense
    weights.cache_clear()
    _dense.cache_clear()
    index_weights.cache_clear()


@functools.lru_cache(maxsize=1)
def weights() -> dict[str, np.ndarray]:
    """The layer's weights, as the kernel takes them, shared by every case of
    the config. The dense MLP's grids are in the shared expert's slots; a
    dense layer's router and routed experts are one-element placeholders."""
    rng = np.random.default_rng(744)
    _set_moe_shapes()
    w = {
        "a_gamma": (1.0 + 0.1 * rng.standard_normal(HIDDEN)).astype(np.float16),
        "f_gamma": (1.0 + 0.1 * rng.standard_normal(HIDDEN)).astype(np.float16),
        "qa_gamma": (1.0 + 0.1 * rng.standard_normal(Q_LORA)).astype(
            np.float16
        ),
        "kva_gamma": (1.0 + 0.1 * rng.standard_normal(LAT)).astype(np.float16),
        "w_qa": moe._random_grid(
            rng, (), Q_LORA, HIDDEN, False, _scales(HIDDEN)
        ),
        "w_kva": moe._random_grid(rng, (), ROW, HIDDEN, False, _scales(HIDDEN)),
        "w_qb": _rope_rows_up(
            moe._random_grid(
                rng, (), HEADS * QK, Q_LORA, False, _scales(Q_LORA)
            )
        ),
        "w_o": moe._random_grid(
            rng, (), HIDDEN, HEADS * V, False, _scales(HEADS * V)
        ),
        # `kv_b_proj`: head h's `w_uk` (NOPE rows) then `w_uv` (V rows).
        "kv_b": (
            rng.standard_normal((HEADS * (NOPE + V), LAT))
            * (_KV_B_GAIN * LAT**-0.5)
        ).astype(np.float16),
    }
    if DENSE:
        w["shared_gate"] = moe._random_grid(
            rng, (), DENSE_DIM, HIDDEN, False, _scales(HIDDEN)
        )
        w["shared_up"] = moe._random_grid(
            rng, (), DENSE_DIM, HIDDEN, False, _scales(HIDDEN)
        )
        w["shared_down"] = moe._random_grid(
            rng, (), HIDDEN, DENSE_DIM, False, _scales(DENSE_DIM)
        )
        w["gate_weight"] = np.zeros(1, dtype=np.float16)
        w["bias"] = np.zeros(1, dtype=np.float32)
        for key in ("experts_gate", "experts_up", "experts_down"):
            w[key] = np.zeros(1, dtype=np.uint8)
        return w
    # Down projections 8x (`FFN_DOWN_STEP`) smaller than
    # `glm53_moe_golden`'s, so that the feed-forward output does not drown the
    # attention's in `out`.
    down = (moe._EXPERT_DOWN_SCALES, moe._SHARED_DOWN_SCALES)
    moe._EXPERT_DOWN_SCALES = tuple(b - FFN_DOWN_STEP for b in down[0])
    moe._SHARED_DOWN_SCALES = tuple(b - FFN_DOWN_STEP for b in down[1])
    m = moe.make_case(1, 745)
    moe._EXPERT_DOWN_SCALES, moe._SHARED_DOWN_SCALES = down
    for key in (
        "gate_weight",
        "bias",
        "shared_gate",
        "shared_up",
        "shared_down",
        "experts_gate",
        "experts_up",
        "experts_down",
    ):
        w[key] = m[key]
    return w


@functools.lru_cache(maxsize=1)
def _dense() -> dict[str, np.ndarray]:
    """The attention projections decoded to float64."""
    w = weights()
    d = {
        "w_qa": moe._unpack(w["w_qa"], Q_LORA, HIDDEN, False),
        "w_kva": moe._unpack(w["w_kva"], ROW, HIDDEN, False),
        "w_qb": moe._unpack(w["w_qb"], HEADS * QK, Q_LORA, False),
        "w_o": moe._unpack(w["w_o"], HIDDEN, HEADS * V, False),
    }
    if DENSE:
        d["gate"] = moe._unpack(w["shared_gate"], DENSE_DIM, HIDDEN, False)
        d["up"] = moe._unpack(w["shared_up"], DENSE_DIM, HIDDEN, False)
        d["down"] = moe._unpack(w["shared_down"], HIDDEN, DENSE_DIM, False)
    return d


def freqs(positions: int) -> np.ndarray:
    """`[positions, ROPE]` fp16: `ROPE / 2` (cos, sin) pairs a position."""
    inv = 1.0 / ROPE_THETA ** (np.arange(0, ROPE, 2) / ROPE)
    angle = np.arange(positions)[:, None] * inv[None, :]
    return (
        np.stack([np.cos(angle), np.sin(angle)], axis=-1)
        .reshape(positions, ROPE)
        .astype(np.float16)
    )


def physical(
    lut: np.ndarray, b: int, pos: np.ndarray, blocks: int | None = None
) -> np.ndarray:
    """Sequence `b`'s positions as physical latent-cache rows, -1 kept, and
    -1 on a page whose entry is at or above `blocks` (unmapped)."""
    pos = np.asarray(pos, dtype=np.int64)
    block = lut[b, np.maximum(pos, 0) // PAGE].astype(np.int64)
    live = pos >= 0
    if blocks is not None:
        live &= block < blocks
    return np.where(live, block * PAGE + pos % PAGE, -1)


def make_case(name: str, identity: bool = False) -> dict[str, np.ndarray]:
    """The step's activations, cache state and selection for case `name`, in
    its config (`use`, which the caller selects first); a full case's
    selection is the layer's output, and it also takes the index-K cache.
    `selection_in` is what the kernel reads: `selection`, or with `identity`
    its positions."""
    info = case_info(name)
    base = info["base"]
    full = info["full"]
    cache, tokens = FULL_CASES[base] if full else CASES[base]
    rng = np.random.default_rng(sum(name.encode()) + 7)
    batch = len(cache)
    total = sum(tokens)
    lengths = [c + t for c, t in zip(cache, tokens, strict=True)]
    # A spare page: the page table is wider than the contexts need.
    max_pages = max((n + PAGE - 1) // PAGE for n in lengths) + 1
    blocks = batch * max_pages + 3
    lut = rng.permutation(blocks)[: batch * max_pages].reshape(batch, max_pages)
    pool = rng.standard_normal((blocks, 1, LAYERS, PAGE, 1, ROW)).astype(
        np.float16
    )
    offsets = np.concatenate([[0], np.cumsum(tokens)]).astype(np.uint32)
    # The latent cache's table: the index-K cache's, with the unmapped pages
    # alternating the two sentinels B200 treats alike.
    latent_lut = lut.astype(np.uint32)
    for b, pages in UNMAPPED.get(base, {}).items():
        for i, page in enumerate(pages):
            latent_lut[b, page] = blocks + i if i % 2 == 0 else 0xFFFFFFFF

    positions = np.full((total, WIDTH), -1, dtype=np.int64)
    row = 0
    for c, t in zip(cache, tokens, strict=True):
        for i in range(t):
            visible = c + i + 1
            if visible <= WIDTH:
                positions[row, :visible] = np.arange(visible)
            else:
                positions[row] = rng.permutation(visible)[:WIDTH]
            row += 1
    seq = np.repeat(np.arange(batch), tokens)
    selection = np.stack(
        [physical(lut, int(seq[r]), positions[r]) for r in range(total)]
    ).astype(np.int32)

    case = {
        "x": rng.standard_normal((total, HIDDEN)).astype(np.float16),
        "cache_lengths": np.array(cache, dtype=np.uint32),
        "row_offsets": offsets,
        "lut": lut.astype(np.uint32),
        "latent_lut": latent_lut,
        "latent_blocks": np.array(blocks),
        "pool": pool,
        "selection": selection,
        "selection_in": positions.astype(np.int32) if identity else selection,
        "layer": np.array(LAYER_IDX),
        "freqs": freqs(max(lengths) + 1),
        "tokens": np.array(total),
        "batch": np.array(batch),
        "max_pages": np.array(max_pages),
        "max_prompt": np.array(max(tokens)),
        "max_cache": np.array(max(cache)),
        "score_budget": np.array(SCORE_BUDGET.get(base, 0)),
        "hidden": np.array(HIDDEN),
        "experts": np.array(EXPERTS),
        "inter": np.array(DENSE_DIM if DENSE else SHARED_DIM),
        "moe_dim": np.array(MOE_DIM),
    }
    if full:
        case["selection"] = np.zeros((total, WIDTH), dtype=np.int32)
        case["selection_in"] = case["selection"]
        case["index_codes"], case["index_scales"] = _index_cache(case, rng)
    return case


def row_alone(case: dict[str, np.ndarray], b: int) -> dict[str, np.ndarray]:
    """Sequence `b` of a decode step of one token a sequence as a step of its
    own: its row, cache length and page-table rows over the step's caches."""
    return {
        "x": np.ascontiguousarray(case["x"][b : b + 1]),
        "cache_lengths": np.ascontiguousarray(case["cache_lengths"][b : b + 1]),
        "row_offsets": np.array([0, 1], dtype=np.uint32),
        "lut": np.ascontiguousarray(case["lut"][b : b + 1]),
        "latent_lut": np.ascontiguousarray(case["latent_lut"][b : b + 1]),
        "selection_in": np.ascontiguousarray(case["selection_in"][b : b + 1]),
        "max_cache": np.array(int(case["cache_lengths"][b])),
    }


def check_row_alone(
    name: str,
    b: int,
    out: np.ndarray,
    selection: np.ndarray,
    row_out: np.ndarray,
    row_selection: np.ndarray,
    full: bool,
) -> tuple[bool, str]:
    """Row `b` of a batched decode step against its sequence decoded alone:
    the output row, and a full layer's selection row, bit for bit."""
    got = out.reshape(-1, HIDDEN)[b]
    alone = row_out.reshape(HIDDEN)
    same = np.array_equal(got.view(np.uint16), alone.view(np.uint16))
    diff = np.abs(got.astype(np.float64) - alone.astype(np.float64)).max()
    ok = same
    verdict = "bit-identical" if same else f"DIFFERS, max abs {diff:.3e}"
    line = f"  {name} row {b} alone: out {verdict}"
    if full:
        sel_same = np.array_equal(
            selection.reshape(-1, WIDTH)[b], row_selection.reshape(WIDTH)
        )
        ok = ok and sel_same
        line += f", selection {'identical' if sel_same else 'DIFFERS'}"
    return ok, line + f" -> {'PASS' if ok else 'FAIL'}"


def shared_case(
    case: dict[str, np.ndarray],
    out: np.ndarray,
    pool: np.ndarray,
    selection: np.ndarray,
    identity: bool = False,
) -> dict[str, np.ndarray]:
    """The shared layer after a full layer's step `case`: the same requests
    and cache, the full layer's output as its input, its own slot
    `SHARED_LAYER_IDX` of the cache (the pool as the full layer left it) and
    the full layer's selection unchanged (with `identity`, its positions)."""
    shared = dict(case)
    shared["x"] = np.ascontiguousarray(out.reshape(case["x"].shape))
    shared["pool"] = np.ascontiguousarray(pool.reshape(case["pool"].shape))
    shared["selection"] = np.ascontiguousarray(
        selection.reshape(-1, WIDTH).astype(np.int32)
    )
    shared["selection_in"] = shared["selection"]
    if identity:
        shared["selection_in"] = _row_positions(case)[1][
            shared["selection"].astype(np.int64)
        ].astype(np.int32)
        shared["selection_in"][shared["selection"] < 0] = -1
    shared["layer"] = np.array(SHARED_LAYER_IDX)
    for key in ("index_codes", "index_scales"):
        shared.pop(key, None)
    return shared


def _row_positions(
    case: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Physical row -> (sequence, position) over the case's mapped pages, -1
    where no position maps."""
    lut = case["lut"].astype(np.int64)
    n = (int(lut.max()) + 1) * PAGE
    seq = np.full(n, -1, dtype=np.int64)
    pos = np.full(n, -1, dtype=np.int64)
    for b in range(lut.shape[0]):
        p = np.arange(lut.shape[1] * PAGE)
        rows = physical(lut, b, p)
        seq[rows] = b
        pos[rows] = p
    return seq, pos


@functools.lru_cache(maxsize=1)
def index_weights() -> dict[str, np.ndarray]:
    """The token indexer's weights: `wk`, its LayerNorm, `weights_proj` and
    `wq_b`, scaled so the keys are about unit RMS and the queries and head
    weights about the GLM-5.3-Flash indexer's (`tok`)."""
    rng = np.random.default_rng(746)
    return {
        "w_wk": (rng.standard_normal((ID, HIDDEN)) * HIDDEN**-0.5).astype(
            np.float16
        ),
        "kn_gamma": (1.0 + 0.1 * rng.standard_normal(ID)).astype(np.float16),
        "kn_beta": (0.1 * rng.standard_normal(ID)).astype(np.float16),
        "w_wp": (
            rng.standard_normal((IH, HIDDEN)) * (tok._W_STD * HIDDEN**-0.5)
        ).astype(np.float16),
        "w_wqb": (
            rng.standard_normal((IH * ID, Q_LORA)) * (tok._Q_STD * Q_LORA**-0.5)
        ).astype(np.float16),
    }


def _index_cache(
    case: dict[str, np.ndarray], rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The index-K cache `[blocks, 1, LAYERS, PAGE, 1, ID]` int8 and its
    scales: each sequence's cached keys (a LayerNorm-like key, rotated and
    quantized as the device stores it), zeros elsewhere."""
    blocks = case["pool"].shape[0]
    codes = np.zeros((blocks, 1, LAYERS, PAGE, 1, ID), dtype=np.int8)
    scales = np.zeros((blocks, 1, LAYERS, PAGE, 1, 1), dtype=np.float16)
    g = index_weights()
    for b, c in enumerate(case["cache_lengths"].astype(np.int64)):
        if c == 0:
            continue
        z = rng.standard_normal((c, ID))
        k = (
            z * g["kn_gamma"].astype(np.float64)
            + g["kn_beta"].astype(np.float64)
        ).astype(np.float16)
        pos = np.arange(c)
        code, scale = tok.quantize_mxint8(
            tok.rope_device(k, case["freqs"][pos])
        )
        page = case["lut"][b, pos // PAGE].astype(np.int64)
        codes[page, 0, LAYER_IDX, pos % PAGE, 0, :] = code
        scales[page, 0, LAYER_IDX, pos % PAGE, 0, 0] = scale
    return codes, scales


def index_inputs(case: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The indexer's inputs the layer computes from `x`: the query `[T, 32,
    128]` fp16 (`wq_b` on the `q_a` latent, before RoPE), the key `[T, 128]`
    fp16 (`wk`, then LayerNorm with weight and bias in fp32) and the head
    weights `qs [T, 32]` fp32 (`weights_proj`, times 32^-0.5, times
    128^-0.5)."""
    w = weights()
    d = _dense()
    g = index_weights()
    x = case["x"].astype(np.float64)
    xn = _rms_norm(x, w["a_gamma"], RMS_NORM_EPS)
    qa = _f16(xn @ d["w_qa"].T)
    qr = _rms_norm(qa, w["qa_gamma"], EPSILON)
    k_raw = _f16(xn @ g["w_wk"].astype(np.float64).T)
    mu = k_raw.mean(-1, keepdims=True)
    var = ((k_raw - mu) ** 2).mean(-1, keepdims=True)
    k = (k_raw - mu) / np.sqrt(var + LN_EPS) * g["kn_gamma"].astype(
        np.float64
    ) + g["kn_beta"].astype(np.float64)
    q = _f16(qr @ g["w_wqb"].astype(np.float64).T).reshape(-1, IH, ID)
    logits = (xn @ g["w_wp"].astype(np.float64).T).astype(np.float32)
    qs = logits * np.float32(QS_HEAD_SCALE) * np.float32(QS_DIM_SCALE)
    return {
        "q": np.ascontiguousarray(q.astype(np.float16)),
        "k": np.ascontiguousarray(k.astype(np.float16)),
        "qs": np.ascontiguousarray(qs.astype(np.float32)),
    }


def _rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return _f16(_f16(x * inv) * gamma.astype(np.float64))


def _rope(x: np.ndarray, table: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """Interleaved RoPE of the last axis of `x` (`[..., ROPE]`) at `pos` (the
    leading axis), fp16 out."""
    f = table[pos].astype(np.float64)
    cos, sin = f[:, 0::2], f[:, 1::2]
    shape = [len(pos)] + [1] * (x.ndim - 2) + [ROPE // 2]
    cos, sin = cos.reshape(shape), sin.reshape(shape)
    re, im = x[..., 0::2], x[..., 1::2]
    out = np.empty_like(x)
    out[..., 0::2] = re * cos - im * sin
    out[..., 1::2] = re * sin + im * cos
    return _f16(out)


def _positions(case: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """`(sequence, position)` of each row."""
    offsets = case["row_offsets"].astype(np.int64)
    seq = np.searchsorted(offsets, np.arange(offsets[-1]), side="right") - 1
    pos = case["cache_lengths"].astype(np.int64)[seq] + (
        np.arange(offsets[-1]) - offsets[seq]
    )
    return seq, pos


def _cache_row(case: dict[str, np.ndarray], b: int, pos: int) -> tuple:
    block = int(case["lut"][b, pos // PAGE])
    return (block, 0, int(case["layer"]), pos % PAGE, 0)


def _physical_row(case: dict[str, np.ndarray], row: int) -> tuple:
    """Where physical row `row` of the case's layer lies in the pool."""
    return (row // PAGE, 0, int(case["layer"]), row % PAGE, 0)


def reference(
    case: dict[str, np.ndarray], rope_shift: int | None = 0
) -> dict[str, np.ndarray]:
    """The new latent rows `[T, ROW]`, the layer output `[T, HIDDEN]` and its
    parts. `rope_shift` moves the rope position (None: no rope), for the
    wrong goldens."""
    w = weights()
    d = _dense()
    x = case["x"].astype(np.float64)
    seq, pos = _positions(case)
    rpos = pos + (rope_shift or 0)
    table = case["freqs"]

    def rope(v: np.ndarray) -> np.ndarray:
        return _f16(v) if rope_shift is None else _rope(v, table, rpos)

    xn = _rms_norm(x, w["a_gamma"], RMS_NORM_EPS)
    qa = _f16(xn @ d["w_qa"].T)
    kv = _f16(xn @ d["w_kva"].T)
    qr = _rms_norm(qa, w["qa_gamma"], EPSILON)
    q = _f16(qr @ d["w_qb"].T).reshape(-1, HEADS, QK)

    kv_b = w["kv_b"].astype(np.float64).reshape(HEADS, NOPE + V, LAT)
    w_uk, w_uv = kv_b[:, :NOPE], kv_b[:, NOPE:]
    q_abs = _f16(np.einsum("thn,hnl->thl", q[..., :NOPE], w_uk))
    q_lat = np.concatenate([q_abs, rope(q[..., NOPE:])], axis=-1)

    rows = np.concatenate(
        [_rms_norm(kv[:, :LAT], w["kva_gamma"], EPSILON), rope(kv[:, LAT:])],
        axis=-1,
    )
    # The step's new rows over the cache as it was (fp16, read per key).
    new = {_cache_row(case, seq[t], pos[t]): rows[t] for t in range(len(pos))}
    pool = case["pool"]

    def key(row: int) -> np.ndarray:
        at = _physical_row(case, row)
        return new[at] if at in new else pool[at].astype(np.float64)

    o_lat = np.empty((len(pos), HEADS, LAT))
    for t in range(len(pos)):
        sel = case["selection"][t]
        keys = np.stack([key(int(r)) for r in sel[sel >= 0]])
        logits = SCALE * (q_lat[t] @ keys.T)
        p = np.exp(logits - logits.max(axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        o_lat[t] = p @ keys[:, :LAT]
    o_lat = _f16(o_lat)
    attn_vec = _f16(np.einsum("thl,hvl->thv", o_lat, w_uv))
    attn_out = _f16(attn_vec.reshape(len(pos), HEADS * V) @ d["w_o"].T)
    h = _f16(x + attn_out)
    ffn_in = _rms_norm(h, w["f_gamma"], RMS_NORM_EPS)
    _set_moe_shapes()
    if DENSE:
        # The shared expert's arithmetic at the dense width.
        act = moe._swiglu(_f16(ffn_in @ d["gate"].T), _f16(ffn_in @ d["up"].T))
        ffn_out = _f16(act @ d["down"].T)
    else:
        m = {k: w[k] for k in w}
        m["x"] = ffn_in.astype(np.float16)
        ffn_out = moe.reference(m).astype(np.float64)
    return {
        "rows": rows,
        "out": _f16(h + ffn_out),
        "attn_out": attn_out,
        "ffn_out": ffn_out,
        "h": h,
        "ffn_in": ffn_in.astype(np.float16),
    }


def _rel(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.linalg.norm(got - ref) / max(np.linalg.norm(ref), 1e-30))


def _near_ties(
    ref: dict[str, np.ndarray], out: np.ndarray
) -> tuple[np.ndarray, int]:
    """The golden output with each near-tie row of the MoE's routing graded
    on its flipped selection (`glm53_moe_golden.route(..., swap=True)`) where
    the kernel's output is closer to that, and the number of such rows.

    The prefill router's logits are HMX's fp16 (`moe_router_body`) of the
    layer's own fp16 norm, so a row whose k-th and (k+1)-th biased scores
    are closer than `ROUTE_TIE_TOL` can take the (k+1)-th expert. With 256 experts such rows are common enough that a
    prefill can hold some: each misses the golden by a whole expert's share
    of its output, but matches the flipped selection's golden as closely as
    the other rows match theirs."""
    want = ref["out"]
    if DENSE:
        return want, 0
    w = weights()
    m = {k: w[k] for k in w}
    m["x"] = ref["ffn_in"]
    logits = m["x"].astype(np.float64) @ m["gate_weight"].astype(np.float64).T
    biased = 1.0 / (1.0 + np.exp(-logits)) + m["bias"].astype(np.float64)
    ordered = -np.sort(-biased, axis=1)
    rows = np.nonzero(
        ordered[:, TOP_K - 1] - ordered[:, TOP_K] < ROUTE_TIE_TOL
    )[0]
    if rows.size == 0:
        return want, 0
    _set_moe_shapes()
    m["x"] = m["x"][rows]
    flipped = _f16(
        ref["h"][rows] + moe.reference(m, swap=True).astype(np.float64)
    )
    closer = np.linalg.norm(out[rows] - flipped, axis=1) < np.linalg.norm(
        out[rows] - want[rows], axis=1
    )
    want = want.copy()
    want[rows[closer]] = flipped[closer]
    return want, int(closer.sum())


def check(
    name: str,
    case: dict[str, np.ndarray],
    out: np.ndarray,
    pool: np.ndarray,
) -> tuple[bool, str]:
    """Grades the kernel's output `[T, HIDDEN]` and cache pool against the
    golden and the two wrong goldens."""
    seq, pos = _positions(case)
    rows = np.stack(
        [pool[_cache_row(case, seq[t], pos[t])] for t in range(len(pos))]
    ).astype(np.float64)
    out = out.astype(np.float64)
    x = case["x"].astype(np.float64)
    finite = bool(np.isfinite(out).all() and np.isfinite(rows).all())

    ref = reference(case)
    want, ties = _near_ties(ref, out)
    cache_err = _rel(rows, ref["rows"])
    rope_err = _rel(rows[:, LAT:], ref["rows"][:, LAT:])
    delta_err = _rel(out - x, want - x)
    max_abs = float(np.abs(out - want).max())
    wrong = []
    for shift in (None, 1):
        bad = reference(case, shift)
        wrong.append(
            (
                _rel(rows[:, LAT:], bad["rows"][:, LAT:]),
                _rel(out - x, bad["out"] - x),
            )
        )
    no_ffn = _rel(out - x, ref["h"] - x)
    ok = (
        finite
        and cache_err <= CACHE_TOL
        and delta_err <= DELTA_TOL
        and all(r > 10 * CACHE_TOL and o > 2 * DELTA_TOL for r, o in wrong)
        and no_ffn > 2 * DELTA_TOL
    )
    line = (
        f"  {name}: cache rel {cache_err:.2e} (rope part {rope_err:.2e},"
        f" tol {CACHE_TOL:g}); out-x rel {delta_err:.2e} (tol {DELTA_TOL:g}),"
        f" out max abs {max_abs:.3e} of max |ref| {np.abs(ref['out']).max():.3f}"
        f" ({ties} near-tie rows on the flipped route);"
        f" |attn| {np.linalg.norm(ref['attn_out']):.1f} |ffn|"
        f" {np.linalg.norm(ref['ffn_out']):.1f}; no-rope golden: rope {wrong[0][0]:.2e}"
        f" out-x {wrong[0][1]:.2e}; rope at pos+1: rope {wrong[1][0]:.2e}"
        f" out-x {wrong[1][1]:.2e}; no {'dense MLP' if DENSE else 'MoE'}:"
        f" out-x {no_ffn:.2e} -> {'PASS' if ok else 'FAIL'}"
    )
    return ok, line


def _seq_rows(
    case: dict[str, np.ndarray],
    codes: np.ndarray,
    scales: np.ndarray,
    b: int,
    n: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Sequence `b`'s first `n` index keys: int8 codes `[n, ID]` and scales
    `[n]`, from the cache arrays."""
    pos = np.arange(n)
    page = case["lut"][b, pos // PAGE].astype(np.int64)
    c = codes.reshape(-1, 1, LAYERS, PAGE, 1, ID)[
        page, 0, LAYER_IDX, pos % PAGE, 0, :
    ]
    s = scales.reshape(-1, 1, LAYERS, PAGE, 1, 1)[
        page, 0, LAYER_IDX, pos % PAGE, 0, 0
    ]
    return c.astype(np.float64), s.astype(np.float64)


# A swap between the layer's and the standalone's top-2048 is a near tie
# when the scores, over the layer's own stored keys, differ by at most this
# much of the swapped keys' absolute score mass `scale * sum_h |w_h| |q_h .
# k|`: the layer's query and head weights come from its own projections, which
# round differently from the golden's (an fp16 ulp, 2^-11 relative, on each
# operand).
TIE_TOL = 2.0**-9


def _chunks(case: dict[str, np.ndarray]) -> str:
    """The prefill's score-row chunks, as `score_rows_for` cuts them."""
    tokens = int(case["tokens"])
    if tokens == 1:
        return "decode"
    keys = int(case["max_cache"]) + int(case["max_prompt"])
    mnp = max(32, -(-keys // 32) * 32)
    budget = int(case["score_budget"])
    if budget == 0:
        return "score rows: the launcher's default budget"
    rows = min(max(budget // (mnp * 4) // 16 * 16, 16), -(-tokens // 16) * 16)
    return f"score rows {rows} a chunk, {-(-tokens // rows)} chunks"


def check_full(
    name: str,
    case: dict[str, np.ndarray],
    out: np.ndarray,
    pool: np.ndarray,
    selection: np.ndarray,
    codes: np.ndarray,
    scales: np.ndarray,
    ref_selection: np.ndarray,
    ref_codes: np.ndarray,
    ref_scales: np.ndarray,
    ref_q: np.ndarray,
) -> tuple[bool, str]:
    """A full layer's step: its stored index keys and its selection against
    the standalone indexer's on the same inputs (`ref_*`, `ref_q` the
    standalone's rotated query), then `check` over its own selection."""
    seq, pos = _positions(case)
    inputs = index_inputs(case)
    code_diff, scale_ulp, deq_steps = 0, 0, 0.0
    for b, (c, t) in enumerate(
        zip(
            case["cache_lengths"].astype(np.int64),
            np.diff(case["row_offsets"].astype(np.int64)),
            strict=True,
        )
    ):
        n = int(c + t)
        got_c, got_s = _seq_rows(case, codes, scales, b, n)
        ref_c, ref_s = _seq_rows(case, ref_codes, ref_scales, b, n)
        code_diff = max(code_diff, int(np.abs(got_c - ref_c).max()))
        live = ref_s > 0
        deq_steps = max(
            deq_steps,
            float(
                (
                    np.abs(got_c * got_s[:, None] - ref_c * ref_s[:, None]).max(
                        -1
                    )[live]
                    / ref_s[live]
                ).max(initial=0.0)
            ),
        )
        scale_ulp = max(
            scale_ulp,
            int(
                np.abs(
                    got_s.astype(np.float16).view(np.int16).astype(np.int64)
                    - ref_s.astype(np.float16).view(np.int16).astype(np.int64)
                ).max()
            ),
        )
    sel = selection.reshape(-1, WIDTH).astype(np.int64)
    ref = ref_selection.reshape(-1, WIDTH).astype(np.int64)
    q_rope = ref_q.reshape(-1, IH, ID).astype(np.float64)
    row_seq, row_pos = _row_positions(case)

    blocks = int(case["latent_blocks"])
    latent = case["latent_lut"]

    def unmapped(b: int, n: int) -> np.ndarray:
        """Sequence `b`'s first `n` positions on unmapped latent pages."""
        p = np.arange(n)
        return p[physical(latent, b, p, blocks) < 0]

    def positions(t: int, b: int, n: int, row: np.ndarray) -> np.ndarray | None:
        """The positions a ranked row's physical rows name, or None unless
        they are distinct rows of sequence `b`'s first `n` tokens and its -1
        entries (keys kept on unmapped pages, B200 writes them -1), behind the
        rows, are at most that sequence's unmapped positions. Those it names
        only by their count, so they are taken as the best of them by the
        exact score."""
        gone = row == -1
        live = row[~gone]
        hidden = unmapped(b, n)
        if (
            (np.diff(gone.astype(np.int8)) < 0).any()
            or (live < 0).any()
            or (live >= row_seq.size).any()
            or gone.sum() > hidden.size
        ):
            return None
        at = row_pos[live]
        if (row_seq[live] != b).any() or (at >= n).any():
            return None
        if gone.any():
            kc, ks = _seq_rows(case, ref_codes, ref_scales, b, n)
            w = inputs["qs"][t].astype(np.float64)
            exact = (np.maximum(q_rope[t] @ kc[hidden].T, 0) * w[:, None]).sum(
                0
            ) * ks[hidden]
            best = hidden[np.lexsort((hidden, -exact))][: int(gone.sum())]
            at = np.concatenate([at, best])
        return at if np.unique(at).size == WIDTH else None

    fmt_bad, ranked, equal, swaps, worst = 0, 0, 0, 0, 0.0
    overlaps = []
    for t in range(len(pos)):
        n = int(pos[t]) + 1
        b = int(seq[t])
        row = sel[t]
        if n <= WIDTH:
            want = np.full(WIDTH, -1, dtype=np.int64)
            mapped = physical(latent, b, np.arange(n), blocks)
            mapped = mapped[mapped >= 0]
            want[: mapped.size] = mapped
            fmt_bad += int((row != want).any() or (ref[t] != want).any())
            continue
        at, ref_at = positions(t, b, n, row), positions(t, b, n, ref[t])
        if at is None or ref_at is None:
            fmt_bad += 1
            continue
        ranked += 1
        mine, theirs = set(at.tolist()), set(ref_at.tolist())
        overlaps.append(len(mine & theirs) / WIDTH)
        if mine == theirs:
            equal += 1
            continue
        # Rank the swaps over the layer's own stored keys, the keys it scored:
        # they may differ from the standalone's by a code step (`deq_steps`
        # above), which moves a score by up to about 2^-7 of its mass.
        kc, ks = _seq_rows(case, codes, scales, int(seq[t]), n)
        w = inputs["qs"][t].astype(np.float64)
        dots = q_rope[t] @ kc.T
        exact = (np.maximum(dots, 0) * w[:, None]).sum(0) * ks
        mass = (np.abs(dots) * np.abs(w)[:, None]).sum(0) * ks
        only_mine = np.array(sorted(mine - theirs))
        only_theirs = np.array(sorted(theirs - mine))
        swaps += len(only_mine)
        gap = exact[only_theirs].max() - exact[only_mine].min()
        tol = TIE_TOL * max(mass[only_mine].max(), mass[only_theirs].max())
        worst = max(worst, gap / tol)
    # The layer's key comes from its own `wk` GEMM and LayerNorm, the
    # standalone's from the golden's, an fp16 ulp or so apart: the stored
    # keys agree to within one code step of the dequantized value.
    keys_ok = deq_steps <= 1.5
    sel_ok = fmt_bad == 0 and worst <= 1.0
    ok, line = check(
        name, dict(case, selection=sel.astype(np.int32)), out, pool
    )
    ok = ok and keys_ok and sel_ok
    line += (
        f"\n    index keys vs standalone: max |code diff| {code_diff}, max scale"
        f" diff {scale_ulp} fp16 ulp, max dequantized diff {deq_steps:.2f}"
        f" code steps (tol 1.5); {_chunks(case)}; selection (physical rows):"
        f" format errors"
        f" {fmt_bad},"
        f" ranked rows {ranked}, equal sets {equal}/{ranked}, swapped keys"
        f" {swaps}, worst swap gap / tie tolerance {worst:.2f}"
    )
    if overlaps:
        line += (
            f", overlap with the standalone mean {np.mean(overlaps):.4f} min"
            f" {min(overlaps):.4f}"
        )
    line += f" -> {'PASS' if ok else 'FAIL'}"
    return ok, line

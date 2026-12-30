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
"""Goldens for the token-level DSA indexer on dragonfly (`kpool` 1).

The GPU's indexer (`deepseekV3_2_modulev3/layers/indexer.py`,
`Indexer.forward` at `index_kpool == 1`) on the same fp16 key (after its
LayerNorm) and query:
RoPE on the leading 64 channels of the key and of every query head
(interleaved pairs, position `cache_length + i`), one key per token, the
score `sum_h relu(q[t, h] . k[s]) * w[t, h]` with `w = weights_proj(x) *
32^-0.5 * 128^-0.5`, the causal mask (row `i` sees keys `0 .. c + i`) and the
top 2048 positions per row, all of them (then -1) below 2048 keys.

Three numeric paths over the same inputs:

- dragonfly: the device's arithmetic. RoPE in fp32 from the fp16 inputs and fp16
  cos/sin, rounded to fp16; the key stored int8 with an fp16 `absmax / 127`
  scale per token (`_quant_store_i8_mxblock`, block 128); the fp16 query not
  quantized. The device's own scores are checked against the exact scores
  of the codes it stored and the query it rotated.
- gpu_fp8: the GPU's `act_quant`: per row of 128 (a key, or a query head) an
  e8m0 scale, `amax / 448` rounded up to a power of two, and float8_e4m3fn
  values (round to nearest even); the scores in float64 from them.
- float: float64, no quantization.

The selections are compared as sets: the device's against the exact top-2048
of its stored codes (a swap must lie within the measured score error), and
its overlap with gpu_fp8's and the float reference's top-2048 is reported.

The device writes each kept token as its physical row of the MLA latent cache
(`block_id * PAGE + offset` through that cache's page table, B200's
`write_logical=False` output), not as its position. The case's MLA page table
(`mla_lut`) is a shuffle of its own, unlike the index-K cache's, so a row
written without the remap, or through the wrong table, names another token.
The oracle's positions are mapped through it: a short row must equal the
mapped positions, and a ranked row must name only rows of its own sequence's
visible tokens, which map back to the positions the set checks compare.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable

import numpy as np

HEADS = 32
DIM = 128
ROPE = 64
TOPK = 2048
PAGE = 128
LAYERS = 2
LAYER = 1
SOFTMAX_SCALE = DIM**-0.5
ROPE_THETA = 8.0e6
FP8_MAX = 448.0

# GLM-5.3-Flash layer 3's indexer activation statistics (checkpoint weights,
# unit-variance hidden states): q std 5.7, k per-channel mean std 0.46 and
# spread 1.38, head weights std 2.57.
_Q_STD = 5.7
_K_MEAN_STD = 0.46
_K_STD = 1.38
_W_STD = 2.57


def _f16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(np.float16)


def freqs_table(positions: int) -> np.ndarray:
    """`[positions, 64]` fp16: 32 interleaved (cos, sin) pairs a position,
    `theta^(-2j / 64)` (`rope_type = default`)."""
    inv = ROPE_THETA ** (-np.arange(0, ROPE, 2, dtype=np.float64) / ROPE)
    ang = np.arange(positions, dtype=np.float64)[:, None] * inv[None, :]
    out = np.empty((positions, ROPE), dtype=np.float64)
    out[:, 0::2] = np.cos(ang)
    out[:, 1::2] = np.sin(ang)
    return _f16(out)


def rope_device(x16: np.ndarray, freqs16: np.ndarray) -> np.ndarray:
    """`_rope_one_head` (interleaved) on the leading 64 channels of `x16 [...,
    128]` with the fp16 cos/sin of `freqs16` (broadcast over the middle
    axes), fp32 arithmetic, rounded to fp16."""
    f = np.float32
    x = x16.astype(f)
    c = freqs16[..., 0::2].astype(f)
    s = freqs16[..., 1::2].astype(f)
    re = x[..., 0:ROPE:2]
    im = x[..., 1:ROPE:2]
    out = x.copy()
    out[..., 0:ROPE:2] = (re * c).astype(f) - (im * s).astype(f)
    out[..., 1:ROPE:2] = (re * s).astype(f) + (im * c).astype(f)
    return _f16(out)


def rope_float(x16: np.ndarray, pos: np.ndarray) -> np.ndarray:
    """RoPE in float64 with exact angles: the GPU path's rotation."""
    inv = ROPE_THETA ** (-np.arange(0, ROPE, 2, dtype=np.float64) / ROPE)
    ang = pos.astype(np.float64)[:, None] * inv[None, :]
    shape = (pos.shape[0],) + (1,) * (x16.ndim - 2) + (ROPE // 2,)
    c = np.cos(ang).reshape(shape)
    s = np.sin(ang).reshape(shape)
    x = x16.astype(np.float64)
    re = x[..., 0:ROPE:2].copy()
    im = x[..., 1:ROPE:2].copy()
    x[..., 0:ROPE:2] = re * c - im * s
    x[..., 1:ROPE:2] = re * s + im * c
    return x


def rope_tolerance(x16: np.ndarray, freqs16: np.ndarray) -> np.ndarray:
    """Per element of `rope_device`'s output: one fp16 ulp of the result
    plus 2^-21 of the rotation's operand magnitude `|re cos| + |im sin|`, the
    fp32 rounding the device's vector arithmetic may differ by (a rotated
    pair that cancels to near zero is many fp16 ulps of itself)."""
    f = np.float64
    x = x16.astype(f)
    c = np.abs(freqs16[..., 0::2].astype(f))
    s = np.abs(freqs16[..., 1::2].astype(f))
    re = np.abs(x[..., 0:ROPE:2])
    im = np.abs(x[..., 1:ROPE:2])
    mag = np.zeros_like(x)
    mag[..., 0:ROPE:2] = re * c + im * s
    mag[..., 1:ROPE:2] = re * s + im * c
    out = rope_device(x16, freqs16).astype(f)
    ulp = np.spacing(np.abs(out).astype(np.float16)).astype(f)
    return ulp + mag * 2.0**-21


def quantize_mxint8(x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`_quant_store_i8_mxblock` at block 128: fp16 scale `absmax / 127`,
    codes `rne(x / scale)` clamped to [-127, 127]."""
    x = x16.astype(np.float32)
    absmax = np.abs(x).max(-1)
    scale = _f16(absmax * np.float32(1.0 / 127.0))
    s32 = scale.astype(np.float32)
    inv = np.where(s32 > 0, np.float32(1.0) / np.where(s32 > 0, s32, 1), 0)
    code = np.clip(np.rint(x * inv[:, None]), -127, 127).astype(np.int8)
    return code, scale


def _e4m3(x: np.ndarray) -> np.ndarray:
    """float8_e4m3fn round to nearest even (the input within +-448)."""
    a = np.abs(x)
    e = np.floor(np.log2(np.maximum(a, 2.0**-6)))
    step = 2.0 ** (e - 3)
    return np.sign(x) * np.minimum(np.rint(a / step) * step, FP8_MAX)


def act_quant_fp8(x: np.ndarray) -> np.ndarray:
    """`act_quant` with e8m0 scales over the last axis (128): returns the
    dequantized values `e4m3(x / scale) * scale`."""
    amax = np.abs(x).max(-1, keepdims=True)
    scale = 2.0 ** np.ceil(np.log2(np.maximum(amax / FP8_MAX, 1e-10)))
    return _e4m3(x / scale) * scale


def _ragged(lengths: Iterable[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint32)


def _top(scores: np.ndarray) -> set:
    """The top 2048 positions of a row, ties to the smaller position."""
    n = scores.shape[0]
    if n <= TOPK:
        return set(range(n))
    order = np.lexsort((np.arange(n), -scores))
    return set(order[:TOPK].tolist())


class Sequence:
    """One sequence's inputs, all its tokens, and its three paths' keys."""

    def __init__(
        self,
        length: int,
        rng: np.random.Generator,
        freqs: np.ndarray,
        q_rows: np.ndarray | None = None,
    ) -> None:
        self.length = length
        if q_rows is None:
            self.q = _f16(
                rng.standard_normal((length, HEADS, DIM), dtype=np.float32)
                * np.float32(_Q_STD)
            )
        else:
            # Only the rows a step scores get a query; the others only store
            # their keys, and a long context's every query would not fit.
            self.q = np.zeros((length, HEADS, DIM), dtype=np.float16)
            self.q[q_rows] = _f16(
                rng.standard_normal((len(q_rows), HEADS, DIM), dtype=np.float32)
                * np.float32(_Q_STD)
            )
        mean = rng.standard_normal(DIM) * _K_MEAN_STD
        self.k = _f16(mean + rng.standard_normal((length, DIM)) * _K_STD)
        # `weights_proj(x) * index_n_heads^-0.5`, then `* softmax_scale`.
        self.w = (
            rng.standard_normal((length, HEADS)) * _W_STD * HEADS**-0.5
        ).astype(np.float32)
        self.qs = (self.w * np.float32(SOFTMAX_SCALE)).astype(np.float32)
        pos = np.arange(length)
        self.k_rope16 = rope_device(self.k, freqs[:length])
        self.codes, self.scales = quantize_mxint8(self.k_rope16)
        k_float = rope_float(self.k, pos)
        self.k_float = k_float
        self.k_fp8 = act_quant_fp8(k_float)
        self.pos = pos


_STORE = 16384
"""Tokens a store-only step of a long case takes, so its query rows stay
small."""


def _store_steps(tokens: int) -> list[tuple[int, bool]]:
    return [(_STORE, False)] * (tokens // _STORE) + (
        [(tokens % _STORE, False)] if tokens % _STORE else []
    )


# The long case's (tokens, scored) steps: keys stored up to a decode at 32767
# to 32769 visible keys (one select pass of GLM53_INDEX_TOKEN_SEL_MAXC, 32768
# keys, and just past it), then at 131071 to 131073 (the one merge level of
# 16384-key chunks ended at 131072), then at 199999 and 200000, then a
# prefill of 20 rows from 200001 visible keys (the 512-row scorer).
_LONG = (
    _store_steps(32766)
    + [(1, True)] * 3
    + _store_steps(131070 - 32769)
    + [(1, True)] * 3
    + _store_steps(199998 - 131073)
    + [(1, True), (1, True), (20, True)]
)
# B200's longest context (`max_position_embeddings`): keys stored up to a
# decode at 524287 to 524289 visible keys (one merge of 16 chunks ends at
# 524288, past it the chunk winners merge in two levels), then at 1048575 and
# 1048576.
_LONG_1M = (
    _store_steps(524286)
    + [(1, True)] * 3
    + _store_steps(1048574 - 524289)
    + [(1, True)] * 2
)

# name: (per-sequence step lengths, steps that score (the others only store
# keys), seed, and optionally True to draw queries only for scored rows).
# Steps run in lockstep; 0 is a sequence with no tokens.
CASES = {
    "prefill_37": ([[37]], [True], 601),
    "prefill_2053": ([[2053]], [True], 602),
    "decode_2049": ([[2046, 1, 1, 1]], [True, True, True, True], 603),
    "decode_8192": ([[8189, 1, 1, 1]], [False, True, True, True], 606),
    "ragged": (
        [[1500, 0, 601], [131, 2, 1], [0, 263, 1], [7, 1, 1]],
        [True, True, True],
        604,
    ),
    "long": (
        [[16200, 211, 1, 1], [3001, 7, 1, 0]],
        [False, True, True, True],
        605,
    ),
    "long_200k": ([[n for n, _ in _LONG]], [on for _, on in _LONG], 607, True),
    "long_1m": (
        [[n for n, _ in _LONG_1M]],
        [on for _, on in _LONG_1M],
        608,
        True,
    ),
    "unmapped": ([[300, 1], [2600, 1], [5000, 1]], [True, True], 609),
}
# Pages of a case's MLA page table left unmapped, per sequence: their entry
# is at or above the cache's block count (B200's `PagedKVRemap` sentinel), so
# a kept position on them is written -1.
UNMAPPED = {
    "unmapped": {0: [1], 1: [0, 7, 19], 2: [3, 4, 39]},
}


class Case:
    """A case's sequences, paged index-K cache and step inputs, and the
    accumulated comparisons."""

    def __init__(self, name: str):
        steps, scored, seed, *sparse_q = CASES[name]
        self.name = name
        self.steps = steps
        self.scored = scored
        rng = np.random.default_rng(seed)
        totals = [sum(s) for s in steps]
        self.freqs = freqs_table(max(totals) + 1)
        q_rows = [None] * len(steps)
        if sparse_q:
            for b, lengths in enumerate(steps):
                starts = np.cumsum([0] + lengths[:-1])
                q_rows[b] = np.concatenate(
                    [
                        np.arange(p, p + n)
                        for p, n, on in zip(
                            starts, lengths, scored, strict=True
                        )
                        if on
                    ]
                )
        self.seqs = [
            Sequence(t, rng, self.freqs, q)
            for t, q in zip(totals, q_rows, strict=True)
        ]
        self.batch = len(steps)
        self.nsteps = len(steps[0])
        pages = [-(-t // PAGE) for t in totals]
        ids = rng.permutation(sum(pages))
        self.lut = np.zeros((self.batch, max(pages)), dtype=np.uint32)
        k = 0
        for b, p in enumerate(pages):
            self.lut[b, :p] = ids[k : k + p]
            k += p
        self.num_pages = int(sum(pages))
        # The MLA cache's page table: one spare page a sequence, so its
        # stride differs from the index-K table's, and its own shuffle.
        mla_pages = [p + 1 for p in pages]
        self.mla_blocks = int(sum(mla_pages))
        mla_ids = np.random.default_rng(seed + 1000).permutation(sum(mla_pages))
        self.mla_lut = np.zeros((self.batch, max(mla_pages)), dtype=np.uint32)
        # Physical row -> (sequence, position); -1 where no token lives.
        self.row_seq = np.full(sum(mla_pages) * PAGE, -1, dtype=np.int64)
        self.row_pos = np.full(sum(mla_pages) * PAGE, -1, dtype=np.int64)
        k = 0
        for b, p in enumerate(mla_pages):
            self.mla_lut[b, :p] = mla_ids[k : k + p]
            k += p
            pos = np.arange(totals[b])
            rows = self.physical(b, pos)
            self.row_seq[rows] = b
            self.row_pos[rows] = pos
        # Unmapped pages alternate the two sentinels B200 treats alike.
        self.unmapped = [np.zeros(0, dtype=np.int64)] * self.batch
        for b, unmapped in UNMAPPED.get(name, {}).items():
            for i, page in enumerate(unmapped):
                self.mla_lut[b, page] = (
                    self.mla_blocks + i if i % 2 == 0 else 0xFFFFFFFF
                )
            self.unmapped[b] = np.concatenate(
                [np.arange(p * PAGE, (p + 1) * PAGE) for p in unmapped]
            )
        self.done = [0] * self.batch
        self.saved = []
        self.ok = True

    def physical(self, b: int, pos: np.ndarray) -> np.ndarray:
        """Sequence `b`'s positions as physical MLA cache rows, -1 on an
        unmapped page."""
        pos = np.asarray(pos, dtype=np.int64)
        block = self.mla_lut[b, pos // PAGE].astype(np.int64)
        return np.where(block < self.mla_blocks, block * PAGE + pos % PAGE, -1)

    def identity_lut(self) -> np.ndarray:
        """A page table that maps page `p` to block `p`: a select through it
        writes positions, the remap missing."""
        return np.ascontiguousarray(
            np.broadcast_to(
                np.arange(self.mla_lut.shape[1], dtype=np.uint32),
                self.mla_lut.shape,
            )
        )

    def step(self, s: int) -> dict[str, object]:
        lengths = [self.steps[b][s] for b in range(self.batch)]
        cache = list(self.done)
        iro = _ragged(lengths)

        def rows(get: Callable[[Sequence], np.ndarray]) -> np.ndarray:
            return np.ascontiguousarray(
                np.concatenate(
                    [
                        get(self.seqs[b])[cache[b] : cache[b] + lengths[b]]
                        for b in range(self.batch)
                    ]
                )
            )

        return {
            "q": rows(lambda q: q.q),
            "k": rows(lambda q: q.k),
            "qs": rows(lambda q: q.qs),
            "row_offsets": iro,
            "cache_lengths": np.asarray(cache, dtype=np.uint32),
            "max_seqlen_q": max(lengths),
            "max_cache_length": max(cache),
            "total": int(iro[-1]),
            "score": self.scored[s],
        }

    def finish_step(self, s: int) -> None:
        for b in range(self.batch):
            self.done[b] += self.steps[b][s]

    def _line(self, text: str, ok: bool) -> None:
        self.ok = self.ok and ok
        print(text, flush=True)

    def keep_step(
        self,
        s: int,
        q_rope: np.ndarray,
        scores: np.ndarray,
        mnp: int,
        selection: np.ndarray,
    ) -> None:
        st = self.step(s)
        self.saved.append(
            (
                s,
                q_rope.reshape(-1, HEADS, DIM).copy(),
                scores.reshape(-1, mnp).copy(),
                selection.reshape(-1, TOPK).copy(),
                st["row_offsets"],
                st["cache_lengths"],
            )
        )

    def check(self, codes_pool: np.ndarray, scales_pool: np.ndarray) -> None:
        """The stored codes and scales against the golden MXINT8 of the
        golden rotated keys, then every scored step."""
        codes_pool = codes_pool.reshape(-1, 1, LAYERS, PAGE, 1, DIM)
        scales_pool = scales_pool.reshape(-1, 1, LAYERS, PAGE, 1, 1)
        dev_codes, dev_scales = [], []
        code_diff, scale_ulp = 0, 0
        for b, sq in enumerate(self.seqs):
            pages = self.lut[b, sq.pos // PAGE].astype(np.int64)
            slot = sq.pos % PAGE
            c = codes_pool[pages, 0, LAYER, slot, 0, :].astype(np.int8)
            sc = scales_pool[pages, 0, LAYER, slot, 0, 0]
            dev_codes.append(c)
            dev_scales.append(sc)
            if sq.length:
                code_diff = max(
                    code_diff,
                    int(
                        np.abs(
                            c.astype(np.int32) - sq.codes.astype(np.int32)
                        ).max()
                    ),
                )
                scale_ulp = max(
                    scale_ulp,
                    int(
                        np.abs(
                            sc.view(np.int16).astype(np.int64)
                            - sq.scales.view(np.int16).astype(np.int64)
                        ).max()
                    ),
                )
        ok = code_diff <= 1 and scale_ulp <= 1
        self._line(
            f"{self.name} cache: max |code - golden| {code_diff}, max scale"
            f" diff {scale_ulp} fp16 ulp -> {'PASS' if ok else 'FAIL'}",
            ok,
        )
        for item in self.saved:
            self._check_step(*item, dev_codes, dev_scales)

    def _check_step(
        self,
        s: int,
        q_rope: np.ndarray,
        scores: np.ndarray,
        selection: np.ndarray,
        iro: np.ndarray,
        cache: np.ndarray,
        dev_codes: list,
        dev_scales: list,
    ) -> None:
        rows_n, err_max, bound_ratio, fmt_bad = 0, 0.0, 0.0, 0
        q_ratio = 0.0
        unexplained, same_exact, ranked = 0, 0, 0
        ov_fp8, ov_ref, ov_fp8_ref, ov_dragonfly_fp8 = [], [], [], []
        for b in range(self.batch):
            sq = self.seqs[b]
            c0 = int(cache[b])
            codes = dev_codes[b].astype(np.float64)
            scale = dev_scales[b].astype(np.float64)
            for i in range(self.steps[b][s]):
                t = int(iro[b]) + i
                pos = c0 + i
                n = pos + 1
                rows_n += 1
                gold_q = rope_device(sq.q[pos], self.freqs[pos][None, :])
                tol = rope_tolerance(sq.q[pos], self.freqs[pos][None, :])
                q_ratio = max(
                    q_ratio,
                    float(
                        (
                            np.abs(
                                q_rope[t].astype(np.float64)
                                - gold_q.astype(np.float64)
                            )
                            / tol
                        ).max()
                    ),
                )
                q = q_rope[t].astype(np.float64)
                qs = sq.qs[pos].astype(np.float64)
                dots = q @ codes[:n].T
                exact = (np.maximum(dots, 0) * qs[:, None]).sum(0) * scale[:n]
                # Each head's dot rounds once to fp16 (codes entered times
                # 2^-7): half an ulp, 2^-11 relative, or 2^-18 absolute below
                # fp16's normal range; plus fp32 sums.
                bound = (
                    np.abs(qs)[:, None] * (np.abs(dots) * 2.0**-11 + 2.0**-18)
                ).sum(0) * scale[:n] + 1e-5 * (
                    np.abs(qs)[:, None] * np.abs(dots)
                ).sum(0) * scale[:n]
                got = scores[t, :n].astype(np.float64)
                peak = max(float(np.abs(exact).max()), 1e-30)
                row_err = float(np.abs(got - exact).max())
                err_max = max(err_max, row_err / peak)
                bound_ratio = max(
                    bound_ratio,
                    float(
                        (np.abs(got - exact) / np.maximum(bound, 1e-30)).max()
                    ),
                )
                row = selection[t].astype(np.int64)
                if n <= TOPK:
                    # The rows in order, then -1 (a key on an unmapped page
                    # among them): the attention walks up to the first -1.
                    want = np.full(TOPK, -1, dtype=np.int64)
                    mapped = self.physical(b, np.arange(n))
                    mapped = mapped[mapped >= 0]
                    want[: mapped.size] = mapped
                    if (row != want).any():
                        fmt_bad += 1
                    continue
                # A kept position on an unmapped page is -1, behind the rows:
                # the row names which of them it kept only by their count, so
                # the check takes the best of those positions by the exact
                # scores.
                gone = row == -1
                live = row[~gone]
                sq_unmapped = self.unmapped[b][self.unmapped[b] < n]
                if (
                    (np.diff(gone.astype(np.int8)) < 0).any()
                    or (live < 0).any()
                    or (live >= self.row_seq.size).any()
                    or gone.sum() > len(sq_unmapped)
                ):
                    fmt_bad += 1
                    continue
                at = self.row_pos[live]
                if (
                    (self.row_seq[live] != b).any()
                    or (at >= n).any()
                    or np.unique(live).size != live.size
                ):
                    fmt_bad += 1
                    continue
                ranked += 1
                picks = sq_unmapped[
                    np.lexsort((sq_unmapped, -exact[sq_unmapped]))
                ][: int(gone.sum())]
                dev = set(at.tolist()) | set(picks.tolist())
                se = _top(exact)
                same_exact += dev == se
                only_k, only_e = dev - se, se - dev
                if only_k:
                    gap = max(exact[list(only_e)]) - min(exact[list(only_k)])
                    if gap > 2 * row_err:
                        unexplained += 1
                # The GPU's FP8 path and the float reference on the same
                # inputs, and the dragonfly int8 path's own exact selection.
                qf = rope_float(sq.q[pos][None], np.array([pos]))[0]
                w = sq.w[pos].astype(np.float64)
                fp8 = (
                    np.maximum(act_quant_fp8(qf) @ sq.k_fp8[:n].T, 0)
                    * w[:, None]
                ).sum(0)
                ref = (np.maximum(qf @ sq.k_float[:n].T, 0) * w[:, None]).sum(0)
                sf = _top(fp8)
                sr = _top(ref)
                ov_fp8.append(len(dev & sf) / TOPK)
                ov_ref.append(len(dev & sr) / TOPK)
                ov_fp8_ref.append(len(sf & sr) / TOPK)
                ov_dragonfly_fp8.append(len(se & sf) / TOPK)
        ok = (
            fmt_bad == 0
            and bound_ratio <= 1.0
            and unexplained == 0
            and q_ratio <= 1.0
        )
        line = (
            f"{self.name} step {s}: rows {rows_n} (ranked {ranked}), q rope max"
            f" err / (1 fp16 ulp + 2^-21 operand) {q_ratio:.2f}, score max err / row peak {err_max:.2e} (max"
            f" err / fp16-dot bound {bound_ratio:.2f}), physical-row format"
            f" errors"
            f" {fmt_bad}; ranked rows equal to the exact top-2048 of the stored"
            f" codes {same_exact}/{ranked}, swaps beyond 2x the row's score"
            f" error {unexplained}"
        )
        if ranked:
            line += (
                f"; top-2048 overlap device vs gpu_fp8 mean"
                f" {np.mean(ov_fp8):.4f} min {min(ov_fp8):.4f}, device vs"
                f" float mean {np.mean(ov_ref):.4f} min {min(ov_ref):.4f},"
                f" gpu_fp8 vs float mean {np.mean(ov_fp8_ref):.4f} min"
                f" {min(ov_fp8_ref):.4f}, dragonfly int8 exact vs gpu_fp8 mean"
                f" {np.mean(ov_dragonfly_fp8):.4f}"
            )
        self._line(line + f" -> {'PASS' if ok else 'FAIL'}", ok)


def case(name: str) -> Case:
    return Case(name)


def buf(rows: int, cols: int, dtype: str) -> np.ndarray:
    """A zeroed `[rows, cols]` host buffer the Mojo side copies into."""
    return np.zeros((max(int(rows), 1), int(cols)), dtype=np.dtype(dtype))


def cache_buffers(c: Case) -> tuple[np.ndarray, np.ndarray]:
    """Zeroed index-K codes and scales for a case."""
    return (
        np.zeros((c.num_pages, 1, LAYERS, PAGE, 1, DIM), dtype=np.int8),
        np.zeros((c.num_pages, 1, LAYERS, PAGE, 1, 1), dtype=np.float16),
    )

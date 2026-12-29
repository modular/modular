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
"""Goldens for GLM-5.3-Flash's k-pooled DSA indexer on dragonfly (option D).

Two references:

- The float reference: `Glm5NextIndexerReference.forward`
  (`max/tests/integration/architectures/glm5_next/indexer/torch_reference/
  glm5_next_indexer.py` on `main`) transcribed to float64 over the same fp16
  activations: pooled keys from the whole sequence, `relu(q . pooled *
  scale)` weighted over the 32 heads, the query's `visible // 4` complete
  pools as candidates, top-512.
- The kernel's own arithmetic: the pooled key in fp32 rounded to fp16
  (`mla_index_kpool.mojo`'s `pool_channel`, with dragonfly's `exp_approx_fp32`
  emulated operation for operation), gemma4's MXINT8 store at block
  128, and float64 scores from the stored codes and scales, so the score
  error isolates the device's fp16 dot and fp32 head sum.

A case is a list of steps over one or more sequences, each step a chunk of
new tokens per sequence (0 allowed), run as the graph runs them: ring close,
store, compress, seed, store, score and select, expand.

`QuantizeCase` and `StockCase`, at the end of the file, hold the references
of the stock indexer ops, whose queries and keys are FP8 E4M3.
They follow the stock GPU kernels (`mla_index_kpool.mojo`, `index_fp8.mojo`,
`fp8_quantization.mojo`).
The FP8 quantization is separate from the int8 references,
and the float64 pooling is shared with them.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import NamedTuple, TypedDict

import numpy as np

HEADS = 32
DIM = 128
KPOOL = 4
POOL_TOPK = 512
WIDTH = POOL_TOPK * KPOOL + KPOOL - 1
PAGE = 128
ROW = DIM // KPOOL
LAYERS = 2
LAYER = 1
SOFTMAX_SCALE = DIM**-0.5

# Activation statistics of GLM-5.3-Flash layer 3's indexer (checkpoint
# weights, unit-variance hidden states): q std 5.7, k per-channel mean std
# 0.46 and spread 1.38, gate mean 0.14 std 11 (|gate| up to 80), head weights
# std 2.57, ape std 0.18.
_Q_STD = 5.7
_K_MEAN_STD = 0.46
_K_STD = 1.38
_GATE_MEAN = 0.14
_GATE_STD = 11.0
_W_STD = 2.57
_APE_STD = 0.18


def _f16(x: np.ndarray) -> np.ndarray:
    return np.asarray(x).astype(np.float16)


class Sequence:
    """One sequence's activations, all its tokens."""

    def __init__(
        self, length: int, rng: np.random.Generator, ape: np.ndarray
    ) -> None:
        self.length = length
        self.q = _f16(rng.standard_normal((length, HEADS, DIM)) * _Q_STD)
        mean = rng.standard_normal(DIM) * _K_MEAN_STD
        self.k = _f16(mean + rng.standard_normal((length, DIM)) * _K_STD)
        self.gate = _f16(
            np.clip(
                _GATE_MEAN + rng.standard_normal((length, DIM)) * _GATE_STD,
                -80,
                80,
            )
        )
        # `head_weights`: weights_proj(x) * index_n_heads^-0.5.
        self.w = (
            rng.standard_normal((length, HEADS)) * _W_STD * HEADS**-0.5
        ).astype(np.float32)
        # `head_weights * softmax_scale`, as the graph folds it.
        self.qs = (self.w * np.float32(SOFTMAX_SCALE)).astype(np.float32)
        npools = length // KPOOL
        self.pooled64 = _pool64(
            self.k[: npools * KPOOL], self.gate[: npools * KPOOL], ape
        )
        self.pooled16 = _pool_kernel(
            self.k[: npools * KPOOL], self.gate[: npools * KPOOL], ape
        )
        self.codes, self.scales = quantize_mxint8(self.pooled16)


def _pool64(k: np.ndarray, gate: np.ndarray, ape: np.ndarray) -> np.ndarray:
    """Float reference pooling (float64)."""
    p = k.shape[0] // KPOOL
    lg = gate.astype(np.float64).reshape(p, KPOOL, DIM) + ape.astype(np.float64)
    lg = lg - lg.max(1, keepdims=True)
    e = np.exp(lg)
    w = e / e.sum(1, keepdims=True)
    return (w * k.astype(np.float64).reshape(p, KPOOL, DIM)).sum(1)


def _exp_approx_fp32(x: np.ndarray) -> np.ndarray:
    """`exp_approx_fp32` (`softmax/exp.mojo`) operation for operation in
    fp32: base-2 range reduction by the round-bias trick, a cubic, and the
    exponent written into the bits; arguments below 2^-127 give 0."""
    f = np.float32
    x = np.asarray(x, dtype=f) * f(1.442695040)
    bias = f(3 * (1 << 22))
    x_min = np.maximum(x, f(-127.0))
    vb = (x_min + bias).astype(f)
    vi = (vb - bias).astype(f)
    r = (x_min - vi).astype(f)
    p = (f(0.0550089330) * r).astype(f)
    p = (p + f(0.2422109601)).astype(f)
    p = (p * r).astype(f)
    p = (p + f(0.6932829268)).astype(f)
    p = (p * r).astype(f)
    p = (p + f(1.0)).astype(f)
    n = vb.view(np.int32) - np.asarray(bias, dtype=f).view(np.int32)
    scale = ((n + 127).astype(np.int32) << 23).view(f)
    return (p * scale).astype(f)


def _pool_kernel(
    k: np.ndarray, gate: np.ndarray, ape: np.ndarray
) -> np.ndarray:
    """`pool_channel` as the dragonfly kernel runs it, in fp32 with
    `exp_approx_fp32`, the members accumulated in order, rounded to fp16."""
    f = np.float32
    p = k.shape[0] // KPOOL
    lg = (gate.astype(f).reshape(p, KPOOL, DIM) + ape.astype(f)).astype(f)
    v = k.astype(f).reshape(p, KPOOL, DIM)
    m = np.maximum(
        np.maximum(lg[:, 0], lg[:, 1]), np.maximum(lg[:, 2], lg[:, 3])
    )
    w = _exp_approx_fp32(lg - m[:, None])
    acc = (w[:, 0] * v[:, 0]).astype(f)
    den = w[:, 0]
    for j in range(1, KPOOL):
        acc = (acc + (w[:, j] * v[:, j]).astype(f)).astype(f)
        den = (den + w[:, j]).astype(f)
    return _f16((acc / den).astype(f))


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


def _ragged(lengths: Iterable[int]) -> np.ndarray:
    return np.concatenate([[0], np.cumsum(lengths)]).astype(np.uint32)


def _topk_sets(scores: np.ndarray, n: int) -> tuple[set, float]:
    """The top-512 of `scores[:n]`, ties to the smaller pool, and the 512th
    score (or nan when every pool is taken)."""
    if n <= POOL_TOPK:
        return set(range(n)), float("nan")
    s = scores[:n]
    order = np.lexsort((np.arange(n), -s))
    return set(order[:POOL_TOPK].tolist()), float(s[order[POOL_TOPK - 1]])


# (per-sequence step lengths, seed). Steps run in lockstep; 0 is a sequence
# with no tokens in that step.
CASES = {
    "prefill_ctx2048": ([[2048]], 501),
    "prefill_ctx4096": ([[2048, 2048]], 502),
    "prefill_ctx8192": ([[2048, 2048, 2048, 2048]], 503),
    "decode_ctx2048": ([[2045, 1, 1, 1]], 511),
    "decode_ctx4096": ([[2048, 2045, 1, 1, 1]], 512),
    "decode_ctx8192": ([[2048, 2048, 2048, 2045, 1, 1, 1]], 513),
    "ragged": ([[2048, 2048, 1, 1], [1001, 0, 1, 1], [7, 2048, 2048, 1]], 521),
    # Prefill steps of the layer composite: a short and a one-chunk prompt, and
    # a ragged batch whose second step meets every ring state (a pending pool
    # closed from 1 and from 3 members, one too short to close, none pending).
    "prefill_128": ([[128]], 541),
    "prefill_1024": ([[1024]], 542),
    "ragged_prefill": (
        [[17, 130], [500, 3], [507, 1], [5, 2]],
        543,
    ),
}


class Case:
    """A case's sequences, its paged index cache and its step inputs, and
    the accumulated comparisons."""

    def __init__(self, name: str):
        steps, seed = CASES[name]
        self.name = name
        self.steps = steps
        rng = np.random.default_rng(seed)
        self.ape = _f16(rng.standard_normal((KPOOL, DIM)) * _APE_STD).astype(
            np.float32
        )
        totals = [sum(s) for s in steps]
        self.seqs = [Sequence(t, rng, self.ape) for t in totals]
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
        self.slots = np.array(
            rng.permutation(self.batch + 2)[: self.batch], dtype=np.uint32
        )
        self.num_slots = self.batch + 2
        self.done = [0] * self.batch
        self.saved_scores = []
        self.lines = []
        self.ok = True

    # Step inputs -----------------------------------------------------------

    def step(self, s: int) -> dict[str, np.ndarray]:
        lengths = [self.steps[b][s] for b in range(self.batch)]
        cache = list(self.done)
        iro = _ragged(lengths)
        rows = lambda per_seq: np.concatenate(
            [
                per_seq[b][cache[b] : cache[b] + lengths[b]]
                for b in range(self.batch)
            ]
        )
        full = [
            max(0, (c + n) // KPOOL - (c + KPOOL - 1) // KPOOL)
            for c, n in zip(cache, lengths, strict=True)
        ]
        out = {
            "k": rows([q.k for q in self.seqs]),
            "gate": rows([q.gate for q in self.seqs]),
            "q": rows([q.q for q in self.seqs]),
            "qs": rows([q.qs for q in self.seqs]),
            "row_offsets": iro,
            "cache_lengths": np.asarray(cache, dtype=np.uint32),
            "pool_row_offsets": _ragged(full),
            "ring_offsets": np.arange(self.batch + 1, dtype=np.uint32),
            "first_pool": np.asarray(
                [(c + KPOOL - 1) // KPOOL for c in cache], dtype=np.int32
            ),
            "max_seqlen_q": max(lengths),
            "max_cache_length": max(cache),
            "total": int(iro[-1]),
            "num_pools": int(sum(full)),
        }
        return out

    def finish_step(self, s: int) -> None:
        for b in range(self.batch):
            self.done[b] += self.steps[b][s]

    # Checks ----------------------------------------------------------------

    def _line(self, text: str, ok: bool) -> None:
        self.lines.append(text)
        self.ok = self.ok and ok
        print(text, flush=True)

    def check_pools(
        self,
        s: int,
        ring_pooled: np.ndarray,
        closed: np.ndarray,
        compressed: np.ndarray,
    ) -> None:
        """Ring-closed and compressed pooled keys against `pool_channel`."""
        st = self.step(s)
        got, ref, bad_close = [], [], 0
        for b in range(self.batch):
            c = int(st["cache_lengths"][b])
            n = self.steps[b][s]
            members = c % KPOOL
            want = c // KPOOL if members and n >= KPOOL - members else -1
            if int(closed[b]) != want:
                bad_close += 1
            if want >= 0:
                got.append(ring_pooled[b])
                ref.append(self.seqs[b].pooled16[want])
            p0 = (c + KPOOL - 1) // KPOOL
            r0, r1 = st["pool_row_offsets"][b], st["pool_row_offsets"][b + 1]
            for r in range(r0, r1):
                got.append(compressed[r])
                ref.append(self.seqs[b].pooled16[p0 + r - r0])
        if not got:
            self._line(
                f"{self.name} step {s} pools: none closed, closed_pool ok={bad_close == 0}",
                bad_close == 0,
            )
            return
        g = np.asarray(got, dtype=np.float16)
        r = np.asarray(ref, dtype=np.float16)
        ulps = np.abs(
            g.view(np.int16).astype(np.int64)
            - r.view(np.int16).astype(np.int64)
        )
        ok = (
            bad_close == 0
            and bool(np.isfinite(g.astype(np.float64)).all())
            and int(ulps.max()) <= 1
        )
        self._line(
            f"{self.name} step {s} pools: {g.shape[0]} keys, differing elements "
            f"{int((ulps > 0).sum())}/{ulps.size}, max {int(ulps.max())} fp16 ulp, "
            f"closed_pool mismatches {bad_close} -> {'PASS' if ok else 'FAIL'}",
            ok,
        )

    def keep_scores(
        self,
        s: int,
        scores: np.ndarray | None,
        mnp: int,
        selection: np.ndarray,
    ) -> None:
        """Keeps a step's device scores (or None) and selection for
        `check_cache`."""
        st = self.step(s)
        self.saved_scores.append(
            (
                s,
                None if scores is None else scores.reshape(-1, mnp).copy(),
                selection.copy(),
                st["row_offsets"],
                st["cache_lengths"],
            )
        )

    def check_cache(
        self, codes_pool: np.ndarray, scales_pool: np.ndarray
    ) -> None:
        """The stored codes and scales against the golden MXINT8 of the
        golden pooled keys, then every step's scores and selection."""
        codes_pool = codes_pool.reshape(-1, 1, LAYERS, PAGE, 1, ROW)
        scales_pool = scales_pool.reshape(-1, 1, LAYERS, PAGE, 1, 1)
        kernel_codes, kernel_scales = [], []
        code_diff, scale_diff, rep_bad = 0, 0, 0
        for b, sq in enumerate(self.seqs):
            npools = sq.length // KPOOL
            pages = self.lut[b, (np.arange(npools) // (PAGE // KPOOL))].astype(
                np.int64
            )
            slot = np.arange(npools) % (PAGE // KPOOL)
            c = codes_pool[pages, 0, LAYER].reshape(-1, PAGE // KPOOL, DIM)
            c = c[np.arange(npools), slot]
            sc = scales_pool[pages, 0, LAYER, :, 0, 0].reshape(
                -1, PAGE // KPOOL, KPOOL
            )
            sc = sc[np.arange(npools), slot]
            rep_bad += int((sc != sc[:, :1]).any(1).sum())
            kernel_codes.append(c.astype(np.int8))
            kernel_scales.append(sc[:, 0])
            code_diff = max(
                code_diff,
                int(
                    np.abs(c.astype(np.int32) - sq.codes.astype(np.int32)).max()
                )
                if npools
                else 0,
            )
            scale_diff += int((sc[:, 0] != sq.scales).sum())
        ok = code_diff <= 1 and rep_bad == 0
        self._line(
            f"{self.name} cache: max |code - golden| {code_diff}, scales differing "
            f"{scale_diff}, pools whose 4 scale rows disagree {rep_bad} -> {'PASS' if ok else 'FAIL'}",
            ok,
        )
        for s, scores, selection, iro, cache in self.saved_scores:
            self._check_step(
                s, scores, selection, iro, cache, kernel_codes, kernel_scales
            )

    def _check_step(
        self,
        s: int,
        scores: np.ndarray | None,
        selection: np.ndarray,
        iro: np.ndarray,
        cache: np.ndarray,
        kernel_codes: np.ndarray,
        kernel_scales: np.ndarray,
    ) -> None:
        err_max, rows_n, bound_ratio = 0.0, 0, 0.0
        d_exact, d_ref, same_exact, same_ref = [], [], 0, 0
        tie_rows, gaps, unexplained = 0, [], 0
        fmt_bad = 0
        for b in range(self.batch):
            sq = self.seqs[b]
            c0 = int(cache[b])
            codes = kernel_codes[b].astype(np.float64)
            scale = kernel_scales[b].astype(np.float64)
            for i in range(self.steps[b][s]):
                t = int(iro[b]) + i
                pos = c0 + i
                visible = pos + 1
                n = visible // KPOOL
                q = sq.q[pos].astype(np.float64)
                qs = sq.qs[pos].astype(np.float64)
                dots = q @ codes[:n].T
                exact = (np.maximum(dots, 0) * qs[:, None]).sum(0) * scale[:n]
                # Each head's dot rounds once to fp16 (entered times 2^-7):
                # at most half an ulp, 2^-11 relative, or 2^-25 * 2^7 below
                # fp16's normal range; plus fp32 sums.
                bound = (
                    np.abs(qs)[:, None] * (np.abs(dots) * 2.0**-11 + 2.0**-18)
                ).sum(0) * scale[:n] + 1e-5 * (
                    np.abs(qs)[:, None] * np.abs(dots)
                ).sum(0) * scale[:n]
                ref = (
                    np.maximum(q @ sq.pooled64[:n].T * SOFTMAX_SCALE, 0)
                    * sq.w[pos].astype(np.float64)[:, None]
                ).sum(0)
                row_err = 0.0
                if n and scores is None:
                    # No device scores (a graph run): the fp16-dot bound
                    # stands in for the measured error.
                    row_err = float(bound.max())
                elif n:
                    got = scores[t, :n].astype(np.float64)
                    peak = max(np.abs(exact).max(), 1e-30)
                    row_err = float(np.abs(got - exact).max())
                    err_max = max(err_max, row_err / peak)
                    bound_ratio = max(
                        bound_ratio,
                        float(
                            (
                                np.abs(got - exact) / np.maximum(bound, 1e-30)
                            ).max()
                        ),
                    )
                rows_n += 1
                row = selection[t]
                # Format: valid pools x4 in order, the tail, then -1.
                valid = row[row >= 0]
                body = valid[: len(valid) - visible % KPOOL]
                tail = valid[len(valid) - visible % KPOOL :]
                if (
                    (row[len(valid) :] != -1).any()
                    or len(body) % KPOOL
                    or (
                        body.reshape(-1, KPOOL) - body.reshape(-1, KPOOL)[:, :1]
                        != np.arange(KPOOL)
                    ).any()
                    or (body.reshape(-1, KPOOL)[:, 0] % KPOOL).any()
                    or list(tail)
                    != list(range(visible - visible % KPOOL, visible))
                ):
                    fmt_bad += 1
                kp = set((body.reshape(-1, KPOOL)[:, 0] // KPOOL).tolist())
                se, thr = _topk_sets(exact, n)
                sr, _ = _topk_sets(ref, n)
                de = len(kp ^ se) // 2
                dr = len(kp ^ sr) // 2
                d_exact.append(de)
                d_ref.append(dr)
                same_exact += de == 0
                same_ref += dr == 0
                # A swap trades pool `lo` (kept by the device) for `hi` (in the
                # exact top-512): the gap `exact[hi] - exact[lo]` must lie
                # inside twice the row's measured score error.
                only_k, only_e = kp - se, se - kp
                if only_k:
                    gap = max(exact[list(only_e)]) - min(exact[list(only_k)])
                    if gap == 0:
                        tie_rows += 1
                    gaps.append(gap / max(abs(thr), 1e-30))
                    if gap > 2 * row_err:
                        unexplained += 1
        ok = fmt_bad == 0 and bound_ratio <= 1.0 and unexplained == 0
        self._line(
            f"{self.name} step {s}: rows {rows_n}, score max err / row peak {err_max:.2e} "
            f"(max err / fp16-dot bound {bound_ratio:.2f}), "
            f"format errors {fmt_bad}; vs exact scores of the stored codes: identical rows "
            f"{same_exact}/{rows_n}, differing pools per row mean {np.mean(d_exact):.2f} "
            f"(max {max(d_exact)}), rows whose swap is an exact tie {tie_rows}, max swap "
            f"gap / threshold {max(gaps) if gaps else 0.0:.2e}, rows whose swap "
            f"exceeds 2x the row's score error {unexplained}; vs float reference: identical rows "
            f"{same_ref}/{rows_n}, differing pools per row mean {np.mean(d_ref):.2f} "
            f"(max {max(d_ref)}) -> {'PASS' if ok else 'FAIL'}",
            ok,
        )


def case(name: str) -> Case:
    return Case(name)


def zeros(shape: Iterable[int], dtype: str) -> np.ndarray:
    return np.zeros(tuple(int(x) for x in shape), dtype=np.dtype(dtype))


def buf(rows: int, cols: int, dtype: str) -> np.ndarray:
    """A zeroed `[rows, cols]` host buffer the Mojo side copies into."""
    return np.zeros((max(int(rows), 1), int(cols)), dtype=np.dtype(dtype))


def cache_buffers(c: Case) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zeroed index-K codes, scales and tail ring for a case."""
    return (
        np.zeros((c.num_pages, 1, LAYERS, PAGE, 1, ROW), dtype=np.int8),
        np.zeros((c.num_pages, 1, LAYERS, PAGE, 1, 1), dtype=np.float16),
        np.zeros((c.num_slots, 2, KPOOL, DIM), dtype=np.float16),
    )


# ===----------------------------------------------------------------------=== #
# One sparse layer end to end: the indexer's selection feeding sparse MLA.
# ===----------------------------------------------------------------------=== #


class LayerCase:
    """`decode_ctx8192`'s indexer steps plus an absorbed-MLA latent cache and
    queries (TP8: 8 heads, 512 wide). Steps 3 to 6 end at context 8189 to
    8192 (the last 2045-row prefill chunk, then three decode rows) and run
    sparse MLA on the device's selection.

    Two goldens per checked row, float64: attention over the keys the device
    selected (the MLA kernel's own error), and over the keys the float
    reference indexer selects, the torch reference's dense-mask path (the
    whole layer's error, the int8 index keys included)."""

    MLA_STEPS = (3, 4, 5, 6)

    def __init__(self):
        import glm53_golden as mla

        self.mla = mla
        self.ix = Case("decode_ctx8192")
        rng = np.random.default_rng(531)
        L = self.ix.seqs[0].length
        lut = self.ix.lut
        self.pool = rng.standard_normal(
            (self.ix.num_pages, 1, mla.MLA_LAYERS, mla.MLA_PAGE, 1, mla.MLA_DIM)
        ).astype(np.float16)
        self.q = rng.standard_normal((L, mla.MLA_HEADS, mla.MLA_DIM)).astype(
            np.float16
        )
        self.lut = lut
        self.ok = True

    def mla_inputs(self, s: int) -> dict[str, np.ndarray]:
        st = self.ix.step(s)
        c0 = int(st["cache_lengths"][0])
        n = self.ix.steps[0][s]
        return {
            "q": np.ascontiguousarray(self.q[c0 : c0 + n]),
            "pool": self.pool,
            "lut": self.lut,
        }

    def _ref_selection(self, s: int) -> np.ndarray:
        """The float reference indexer's packed rows for step `s`."""
        st = self.ix.step(s)
        c0 = int(st["cache_lengths"][0])
        sq = self.ix.seqs[0]
        rows = []
        for i in range(self.ix.steps[0][s]):
            pos = c0 + i
            visible = pos + 1
            n = visible // KPOOL
            ref = (
                np.maximum(
                    sq.q[pos].astype(np.float64)
                    @ sq.pooled64[:n].T
                    * SOFTMAX_SCALE,
                    0,
                )
                * sq.w[pos].astype(np.float64)[:, None]
            ).sum(0)
            pools, _ = _topk_sets(ref, n)
            row = np.full(WIDTH, -1, dtype=np.int32)
            body = (
                np.asarray(sorted(pools))[:, None] * KPOOL + np.arange(KPOOL)
            ).reshape(-1)
            tail = np.arange(n * KPOOL, visible)
            row[: body.size] = body
            row[body.size : body.size + tail.size] = tail
            rows.append(row)
        return np.asarray(rows)

    def check(self, s: int, out_lat: np.ndarray, selection: np.ndarray) -> bool:
        st = self.ix.step(s)
        c0 = int(st["cache_lengths"][0])
        n = self.ix.steps[0][s]
        q = self.mla_inputs(s)["q"]
        own = self.mla.mla_sparse_attention(
            q, self.pool, self.lut, [n], [c0], selection
        )
        ref = self.mla.mla_sparse_attention(
            q, self.pool, self.lut, [n], [c0], self._ref_selection(s)
        )
        ok, line = self.mla.report(
            f"layer step {s} (rows {c0}..{c0 + n - 1}) out_lat vs device selection",
            out_lat,
            own,
            1e-2,
            1e-2,
        )
        print(line, flush=True)
        _, line2 = self.mla.report(
            f"layer step {s} out_lat vs float reference selection (torch dense-mask path)",
            out_lat,
            ref,
            1e-2,
            1e-2,
        )
        print(line2, flush=True)
        # Split the rows by whether the device's selection equals the float
        # reference's: equal rows carry only the kernel's error, the others
        # the int8 index keys' choice of different pools as well.
        ref_sel = self._ref_selection(s)
        same = np.array(
            [
                set(selection[i][selection[i] >= 0].tolist())
                == set(ref_sel[i][ref_sel[i] >= 0].tolist())
                for i in range(n)
            ]
        )
        err = np.abs(out_lat.astype(np.float64) - ref).reshape(n, -1).max(1)
        print(
            f"layer step {s}: rows with the float reference's selection "
            f"{int(same.sum())}/{n}, max abs error there "
            f"{float(err[same].max()) if same.any() else 0.0:.3e}; other rows "
            f"max abs error {float(err[~same].max()) if (~same).any() else 0.0:.3e}, "
            f"median {float(np.median(err[~same])) if (~same).any() else 0.0:.3e}",
            flush=True,
        )
        self.ok = self.ok and ok
        return ok


def layer_case() -> LayerCase:
    return LayerCase()


# ===----------------------------------------------------------------------=== #
# The stock ops: FP8 E4M3 queries and pooled keys.
# ===----------------------------------------------------------------------=== #

E4M3_MAX = np.float32(448.0)
SCALE_UB = 1200.0
# The scale row is padded to 16 bytes, one byte a scale.
SCALE_PAD = 16
POOLS_PER_PAGE = PAGE // KPOOL
# The bar of the stock layer's test, `test_pooled_indexer.py`.
JACCARD_BAR = 0.98
# The scorer against exact scores of the same stored keys.
# It measured 0.9995 or more on AI100.
KERNEL_JACCARD_BAR = 0.999

# The values of codes 0x00 to 0x7E.
# Exponent field 0 holds the subnormals, steps of 2^-9, and 0x7F is NaN.
_E4M3_CODES = np.arange(127)
_E4M3_VALUES = np.where(
    _E4M3_CODES < 8,
    _E4M3_CODES * 2.0**-9,
    (8 + _E4M3_CODES % 8) * 2.0 ** (_E4M3_CODES // 8 - 10.0),
)


def e4m3_encode(x: np.ndarray) -> np.ndarray:
    """E4M3 codes of finite values: saturated at 448, rounded to nearest,
    ties to the even code, subnormals kept,
    and the sign bit copied, so -0 is 0x80."""
    x = np.asarray(x, dtype=np.float64)
    a = np.minimum(np.abs(x), _E4M3_VALUES[-1])
    above = np.searchsorted(_E4M3_VALUES, a)
    below = np.maximum(above - 1, 0)
    # A midpoint of two E4M3 values is exact in float64.
    middle = (_E4M3_VALUES[below] + _E4M3_VALUES[above]) / 2
    up = (a > middle) | ((a == middle) & (above % 2 == 0))
    code = np.where(up, above, below).astype(np.uint8)
    return code | (np.signbit(x).astype(np.uint8) << 7)


def e4m3_decode(code: np.ndarray) -> np.ndarray:
    """The float64 values of E4M3 codes, NaN for 0x7F and 0xFF."""
    code = np.asarray(code, dtype=np.uint8)
    magnitude = np.append(_E4M3_VALUES, np.nan)[code & 0x7F]
    return np.where(code & 0x80, -magnitude, magnitude)


def _e4m3_order(code: np.ndarray) -> np.ndarray:
    """Codes as integers in the order of their values, both zeros at 0."""
    code = np.asarray(code, dtype=np.uint8)
    magnitude = (code & 0x7F).astype(np.int32)
    return np.where(code & 0x80, -magnitude, magnitude)


def padded_scales(rows: int) -> int:
    """The scale row length of `rows` query rows."""
    return -(-rows // SCALE_PAD) * SCALE_PAD


def quantize_fp8_rows(x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """`mo.composite.quantize_dynamic_scaled_fp8` with `float8_e8m0fnu` scales.

    Returns the codes and one E8M0 byte per row, `log2(scale) + 127`.
    The scale is `max(absmax / 448, 1e-10)` rounded up to a power of two,
    and `scale_ub` has no effect on it.
    A row of zeros multiplies by 0 instead of the reciprocal.
    A NaN is left out of the absmax and takes the code of 448,
    and a row with an infinity takes the NaN scale and that code throughout.
    """
    x = np.asarray(x16, dtype=np.float32)
    nan = np.isnan(x)
    inf = np.isinf(x).any(-1)
    x = np.where(nan | inf[..., None], np.float32(0), x)
    absmax = np.abs(x).max(-1, initial=0)
    ratio = np.maximum(absmax / E4M3_MAX, np.float32(1e-10))
    # `frexp` puts the mantissa in [0.5, 1), and 0.5 is an exact power of two.
    mantissa, exponent = np.frexp(ratio)
    log2_scale = np.where(mantissa == 0.5, exponent - 1, exponent)
    recip = np.where(absmax > 0, np.ldexp(np.float32(1), -log2_scale), 0)
    codes = e4m3_encode(x * recip.astype(np.float32)[..., None])
    codes[nan | inf[..., None]] = 0x7E
    return codes, np.where(inf, 0xFF, log2_scale + 127).astype(np.uint8)


def e8m0_value(scale: np.ndarray) -> np.ndarray:
    """E8M0 bytes as float32."""
    return np.ldexp(np.float32(1), scale.astype(np.int32) - 127)


def quantize_fp8_keys(
    x16: np.ndarray, scale_ub: float = SCALE_UB
) -> tuple[np.ndarray, np.ndarray]:
    """`compute_dynamic_fp8_scale` and `fp8_quantize` in fp32.

    Each row has the scale `min(absmax, scale_ub) / 448`,
    and values past the bound saturate.
    The kernel multiplies by the rounded reciprocal,
    which can differ from a division by the scale at a tie.
    """
    x = np.asarray(x16, dtype=np.float32)
    absmax = np.abs(x).max(-1, initial=0)
    scale = np.minimum(absmax, np.float32(scale_ub)) / E4M3_MAX
    recip = np.divide(1, scale, out=np.zeros_like(scale), where=scale > 0)
    recip = np.where(np.isfinite(recip), recip, 0).astype(np.float32)
    return e4m3_encode(x * recip[..., None]), scale


class QuantizeCase:
    """`rows` query rows for the FP8 quantize, and the expected outputs.

    `sweep` holds every finite fp16 value next to an anchor that sets the
    scale, so every rounding boundary of the encoder is met at 2^0,
    at the largest scale, and at two small ones.
    """

    def __init__(self, name: str):
        rng = np.random.default_rng(601)
        if name == "sweep":
            self.x = _encoder_sweep()
        elif name == "edges":
            self.x = _quantize_edges(rng)
        else:
            rows = int(name.removeprefix("rows"))
            spread = np.exp2(rng.uniform(-12, 9, (rows, 1)))
            self.x = _f16(rng.standard_normal((rows, DIM)) * spread)
        self.name = name
        self.rows = self.x.shape[0]
        self.slots = padded_scales(self.rows)
        self.codes, self.scales = quantize_fp8_rows(self.x)
        # Guard rows after the outputs, which the op must leave alone.
        self.codes_out = np.full((self.rows + 2, DIM), 0xA5, dtype=np.uint8)
        self.scales_out = np.full(self.slots + SCALE_PAD, 0xA5, dtype=np.uint8)

    def check(self, codes: np.ndarray, scales: np.ndarray) -> bool:
        """Exact: the scale is a power of two, so the scaled values are exact
        and the encoder's rounding is the only one."""
        codes = codes.reshape(-1, DIM)
        bad_codes = np.argwhere(codes[: self.rows] != self.codes)
        bad_scales = np.argwhere(scales[: self.rows] != self.scales)
        # The stock kernel leaves the scale padding unwritten and its reader
        # drops it, so its bytes are free and those past it are guarded.
        guard = bool(
            (codes[self.rows :] == 0xA5).all()
            and (scales[self.slots :] == 0xA5).all()
        )
        ok = not len(bad_codes) and not len(bad_scales) and guard
        detail = ""
        if len(bad_codes):
            r, c = bad_codes[0]
            detail += (
                f", first code [{r}, {c}] of {self.x[r, c]!r}: "
                f"{codes[r, c]:#04x}, expected {self.codes[r, c]:#04x}"
            )
        if len(bad_scales):
            r = bad_scales[0][0]
            detail += (
                f", first scale [{r}] of absmax {np.abs(self.x[r]).max()!r}: "
                f"{scales[r]:#04x}, expected {self.scales[r]:#04x}"
            )
        print(
            f"quantize {self.name}: {self.rows} rows, wrong codes "
            f"{len(bad_codes)}, wrong scales {len(bad_scales)}, guard "
            f"{guard}{detail} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )
        return ok


def quantize_case(name: str) -> QuantizeCase:
    return QuantizeCase(name)


def _encoder_sweep() -> np.ndarray:
    finite = np.arange(0x7C00, dtype=np.uint16).view(np.float16)
    blocks = []
    # Scales 2^0 and 2^8, then two where most values are subnormal codes.
    for anchor in (448.0, 65504.0, 448.0 * 2**-9, 448.0 * 2**-16):
        x = finite[finite <= np.float16(anchor)]
        x = np.concatenate([x, -x])
        x = np.pad(x, (0, -x.size % (DIM - 1)))
        block = x.reshape(-1, DIM - 1)
        blocks.append(
            np.concatenate(
                [np.full((len(block), 1), anchor, np.float16), block], axis=1
            )
        )
    return np.concatenate(blocks)


def _quantize_edges(rng: np.random.Generator) -> np.ndarray:
    rows = []
    # The absmax at each column, in both signs.
    x = rng.uniform(-1, 1, (DIM, DIM))
    x[np.arange(DIM), np.arange(DIM)] = 3.0 * (-1.0) ** np.arange(DIM)
    rows.append(_f16(x))
    # The absmax on each power of two times 448, and one ulp to both sides:
    # an exact power keeps its scale, and anything above it takes the next.
    exact = np.ldexp(np.float16(448), np.arange(-26, 8)).astype(np.float16)
    exact = exact[np.isfinite(exact) & (exact > 0)]
    peaks = np.concatenate(
        [
            exact,
            np.nextafter(exact, np.float16(np.inf)),
            np.nextafter(exact, np.float16(0)),
            np.array([2.0**-24, 1200, 1201, 65504], np.float16),
        ]
    )
    x = rng.uniform(-1, 1, (len(peaks), DIM)) * peaks[:, None].astype(
        np.float64
    )
    x[:, 5] = -peaks
    rows.append(_f16(x))
    # Zero rows between others, one of them of negative zeros.
    rows.append(np.zeros((1, DIM), np.float16))
    rows.append(np.full((1, DIM), 65504, np.float16))
    rows.append(np.full((1, DIM), -0.0, np.float16))
    # Both signs of NaN next to finite values, a row of NaNs,
    # and an infinity of each sign, one of them next to a NaN.
    x = _f16(rng.uniform(-3, 3, (5, DIM)))
    x[0, [0, 63, 64, 127]] = np.nan
    x[0, 5] = -np.nan
    x[1] = np.nan
    x[2, 7] = np.inf
    x[3, 100] = -np.inf
    x[4, [1, 2]] = np.nan, np.inf
    rows.append(x)
    return np.concatenate(rows)


# Largest relative error of the softmax's `exp`.
# The stock kernel's is a few fp32 ulps and a cubic's is 1.05e-4.
_EXP_ERROR = 1.5e-4
_F32_EPS = 2.0**-24


@dataclass
class _Pools:
    """Pooled keys in float64,
    and the fp16 values a pooling in fp32 may round to."""

    exact: np.ndarray
    low: np.ndarray
    high: np.ndarray


def _pool_bounds(k: np.ndarray, gate: np.ndarray, ape: np.ndarray) -> _Pools:
    """Pools `[pools * 4, 128]` rows.

    Errors of the four `exp` calls move a pooled value
    by at most their largest times the members' spread,
    so members that agree pool exactly.
    The fp32 sums add a few ulps of the largest member.
    """
    exact = _pool64(k, gate, ape)
    v = k.astype(np.float64).reshape(-1, KPOOL, DIM)
    slack = _EXP_ERROR * (v.max(1) - v.min(1)) + 8 * _F32_EPS * np.abs(v).max(1)
    return _Pools(exact, _f16(exact - slack), _f16(exact + slack))


class _Activations(NamedTuple):
    k: np.ndarray
    gate: np.ndarray
    q: np.ndarray
    w: np.ndarray


def _checkpoint_activations(
    rng: np.random.Generator, tokens: int, new: int
) -> _Activations:
    """k and gate of `tokens` tokens, q and head weights of the last `new`,
    with the statistics of the checkpoint's layer 3."""
    mean = rng.standard_normal(DIM) * _K_MEAN_STD
    k = mean + rng.standard_normal((tokens, DIM)) * _K_STD
    gate = _GATE_MEAN + rng.standard_normal((tokens, DIM)) * _GATE_STD
    q = rng.standard_normal((new, HEADS, DIM)) * _Q_STD
    w = rng.standard_normal((new, HEADS)) * _W_STD * HEADS**-0.5
    return _Activations(
        _f16(k), _f16(np.clip(gate, -80, 80)), _f16(q), w.astype(np.float32)
    )


def _bf16(x: np.ndarray) -> np.ndarray:
    """float32 values rounded to bfloat16, ties to even."""
    bits = np.asarray(x, dtype=np.float32).view(np.uint32)
    bits = bits + 0x7FFF + ((bits >> 16) & 1)
    return (bits & 0xFFFF0000).view(np.float32)


def stock_test_activations(
    rng: np.random.Generator, tokens: int, new: int
) -> _Activations:
    """Like `_checkpoint_activations`, with the random weights and hidden
    states of the stock `test_pooled_indexer.py`, projected in fp32."""
    hidden, rank = 4096, 1536

    def normal(*shape: int, scale: float) -> np.ndarray:
        return _bf16(rng.standard_normal(shape, dtype=np.float32) * scale)

    x = normal(tokens, hidden, scale=hidden**-0.5)
    qr = normal(new, rank, scale=rank**-0.5)
    k = x @ normal(DIM, hidden, scale=hidden**-0.5).T
    k = k - k.mean(-1, keepdims=True)
    k = k / np.sqrt((k * k).mean(-1, keepdims=True) + 1e-5)
    k = k * (normal(DIM, scale=0.1) + 1) + normal(DIM, scale=0.05)
    gate = x @ normal(DIM, hidden, scale=hidden**-0.5).T
    q = qr @ normal(HEADS * DIM, rank, scale=rank**-0.5).T
    w = x[tokens - new :] @ normal(HEADS, hidden, scale=hidden**-0.5).T
    w = (w * np.float32(HEADS**-0.5)).astype(np.float32)
    return _Activations(
        _f16(k), _f16(gate), _f16(q).reshape(new, HEADS, DIM), w
    )


def _extreme_values(
    k: list[np.ndarray], q: list[np.ndarray], rng: np.random.Generator
) -> None:
    """Rewrites the four sequences of the `extremes` case in place."""
    # Every code of the keys at 448.
    # Pools differ only by their scale.
    level = 1 + rng.permutation(len(k[0]) // KPOOL + 1) * 2.0**-9
    k[0][:] = _f16(np.repeat(level, KPOOL)[: len(k[0]), None])
    # So are the codes of the queries, in both signs of the dot.
    q[0][:, : HEADS // 2] = 5
    q[0][:, HEADS // 2 :] = -5
    # Zero pools, every other cached one and all the new ones.
    k[1].reshape(-1)[: len(k[1]) // 8 * 8 * DIM].reshape(-1, 8, DIM)[:, :4] = 0
    k[1][-8:] = 0
    # Pools past `scale_ub`, some channels far enough to saturate.
    k[2][:] = _f16(np.clip(k[2].astype(np.float32) * 900, -6000, 6000))
    k[2][:, 7] = 4000
    # Every midpoint of two codes at a scale of 1, so the ties are exact.
    middle = (_E4M3_VALUES[:-1] + _E4M3_VALUES[1:]) / 2
    signs = (-1.0) ** np.arange(len(middle))
    k[3][-8:] = _f16(np.concatenate([[448, -448], middle * signs]))
    # Scores that come only from subnormal query codes:
    # the query's one normal channel meets a zero in every key.
    q[3][:, :, 0] = 448
    q[3][:, :, 1:] = _f16(rng.integers(-7, 8, q[3][:, :, 1:].shape) * 2.0**-9)
    k[3][:, 0] = 0


def _subnormal_values(k: list[np.ndarray], rng: np.random.Generator) -> None:
    """Rewrites the pools of the `subnormals` case in place."""
    for keys in k:
        # The members agree, and the scale is 2^-24, so the codes are exact.
        steps = rng.integers(-448, 449, DIM)
        steps[3] = 448
        keys[:] = _f16(steps * 2.0**-24)


@dataclass(frozen=True)
class _StockSpec:
    cached: list[int]
    """Cached tokens per sequence before the first step."""
    steps: list[list[int]]
    """New tokens per step, then per sequence."""
    seed: int
    activations: Callable[[np.random.Generator, int, int], _Activations] = (
        _checkpoint_activations
    )
    ape_std: float = _APE_STD
    jaccard: float | None = None
    """The least mean Jaccard of the case's rows, checked by `finish`."""
    kernel_jaccard: float | None = None
    """The same for each sequence, against exact scores of the stored keys."""


STOCK_CASES = {
    # One row around 2048 visible tokens.
    # Below that every pool is kept.
    "decode_1": _StockSpec([2047], [[1], [1], [1], [1], [1]], 701),
    # Every offset in a pool, in an empty cache and around 2048 and 8192 tokens.
    "decode_8": _StockSpec(
        [0, 1, 2, 3, 2047, 2048, 2052, 8192], [[1] * 8, [1] * 8], 702
    ),
    "decode_32": _StockSpec(list(range(2040, 2072)), [[1] * 32], 703),
    # The first pools past 65536 tokens.
    # 16384 pools fill one select chunk, and one more needs the merge.
    "past_65536": _StockSpec([65535, 65540], [[1, 3], [4, 1]], 704),
    "prefill_short": _StockSpec(
        [0, 0, 0, 0, 1, 2, 3, 2049],
        [[3, 4, 5, 128, 3, 4, 5, 128], [5, 3, 4, 1, 1, 5, 3, 2]],
        705,
    ),
    # Every row ranks, at three context lengths.
    # Just the FP8 format costs more here than with fewer pools to rank,
    # so the bar is on the scorer.
    "long_context": _StockSpec(
        [2400, 16384, 65536],
        [[32, 32, 32]],
        713,
        kernel_jaccard=KERNEL_JACCARD_BAR,
    ),
    # A long chunk in one batch with decode rows and an idle sequence.
    "ragged": _StockSpec(
        [2051, 6, 3, 8190], [[1, 300, 0, 2], [2, 1, 3, 0], [6, 6, 6, 6]], 706
    ),
    "extremes": _StockSpec([2600, 2601, 2602, 2603], [[5] * 4], 707),
    # Keys that are fp16 subnormals.
    "subnormals": _StockSpec([3, 3, 3], [[1, 1, 1]], 714),
    # Steps that write nothing to the cache.
    "no_pool": _StockSpec([1, 4, 2050], [[1, 2, 1]], 708),
    "no_rows": _StockSpec([6, 2049], [[0, 0]], 709),
    "no_requests": _StockSpec([], [[]], 710),
    # Pages the append skips: ids past the cache,
    # and for the third sequence columns past the tables.
    # Its first pool is past the keys' table only, and its second past both.
    # A scorer's reads there are undefined, so only the append runs.
    "unmapped": _StockSpec([126, 254, 638, 62], [[6, 6, 6, 6]], 712),
    # Two long prefill chunks.
    # The second has up to twice as many pools as are kept,
    # which is the ratio of the stock test,
    # whose mean also counts the rows that keep every pool.
    "prefill_2048": _StockSpec(
        [0],
        [[2048], [2048]],
        711,
        stock_test_activations,
        ape_std=0.5,  # As in the stock `test_pooled_indexer.py`.
        jaccard=JACCARD_BAR,
    ),
}


class StockStep(TypedDict):
    """The inputs of one step that change from step to step."""

    k: np.ndarray
    gate: np.ndarray
    q: np.ndarray
    w: np.ndarray
    q_codes: np.ndarray
    qs: np.ndarray
    row_offsets: np.ndarray
    cache_lengths: np.ndarray
    max_seqlen_q: int
    max_cache_length: int
    total: int


class StockCase:
    """A case of the stock ops: its cache state, its step inputs,
    and the checks of each op.

    The state before the first step comes from the references,
    so a long context costs no device steps.
    After each op, the check takes over the device's buffers,
    so an error of one op isn't charged to the next one.
    The page tables of the keys and the scales differ in order and width.
    """

    def __init__(self, name: str):
        spec = STOCK_CASES[name]
        rng = np.random.default_rng(spec.seed)
        self.name = name
        self.spec = spec
        self.batch = len(spec.cached)
        self.nsteps = len(spec.steps)
        self.first = spec.cached
        self.done = list(spec.cached)
        ends = [
            c + sum(step[b] for step in spec.steps)
            for b, c in enumerate(spec.cached)
        ]
        self.ape = (rng.standard_normal((KPOOL, DIM)) * spec.ape_std).astype(
            np.float32
        )
        rows = [
            spec.activations(rng, end, end - c)
            for c, end in zip(spec.cached, ends, strict=True)
        ]
        self.k = [r.k for r in rows]
        self.gate = [r.gate for r in rows]
        self.q = [r.q for r in rows]
        self.w = [r.w for r in rows]
        if name == "extremes":
            _extreme_values(self.k, self.q, rng)
        if name == "subnormals":
            _subnormal_values(self.k, rng)
        if name == "unmapped":
            # Members that agree fix the scale, which one of the pools can't
            # show, as its scale page is the unmapped one.
            self.k = [np.repeat(k[::KPOOL], KPOOL, 0)[: len(k)] for k in self.k]
        self.pools = [
            _pool_bounds(
                k[: len(k) // KPOOL * KPOOL],
                g[: len(k) // KPOOL * KPOOL],
                self.ape,
            )
            for k, g in zip(self.k, self.gate, strict=True)
        ]
        # A test of another bound changes it before the first step.
        self.scale_ub = SCALE_UB
        self._layout(rng, ends)
        self.ok = True
        self.jaccards: list[float] = []
        self.kernel_jaccards: list[list[float]] = [[] for _ in spec.cached]
        self._scored: list[tuple[np.ndarray, np.ndarray]] | None = None

    def _layout(self, rng: np.random.Generator, ends: list[int]) -> None:
        """Page tables, ring slots, and the buffers before the first step."""
        pages = [-(-end // PAGE) for end in ends]

        def table(width: int, spare: int) -> tuple[np.ndarray, int]:
            # The last spare page is the null page the padding names.
            count = sum(pages) + spare
            ids = rng.permutation(count - 1)
            lut = np.full((self.batch, width), count - 1, dtype=np.uint32)
            at = np.cumsum([0, *pages])
            for b, n in enumerate(pages):
                lut[b, :n] = ids[at[b] : at[b] + n]
            return lut, count

        width = max(pages, default=1)
        self.lut, count = table(width, 1)
        self.scales_lut, scales_count = table(width + 1, 3)
        self.num_pages, self.scales_num_pages = count, scales_count
        if self.name == "unmapped":
            # The first id after the third sequence's row is a page of the
            # fourth, so a load past the row shows as a write there.
            self.lut = self.lut[:, : width - 2].copy()
            self.scales_lut = self.scales_lut[:, : width - 1].copy()
            # The buffers have the page past the cache, so a write to it shows.
            self.lut[0, 1], self.scales_lut[1, 2] = count, scales_count
            count, scales_count = count + 1, scales_count + 1
        self.num_slots = self.batch + 2
        self.slots = rng.permutation(self.num_slots)[: self.batch].astype(
            np.uint32
        )
        # Entries no pool was stored in hold random codes and large scales.
        # A scorer that reads past the stored pools selects them.
        self.codes = rng.integers(
            0, 256, (count, 1, LAYERS, PAGE, 1, ROW), dtype=np.uint8
        )
        self.scales = rng.uniform(
            1e5, 1e6, (scales_count, 1, LAYERS, PAGE, 1, 1)
        ).astype(np.float32)
        self.tail = _f16(rng.uniform(100, 200, (self.num_slots, 2, KPOOL, DIM)))
        for b, cached in enumerate(self.first):
            self._store(b, np.arange(cached // KPOOL))
            for pos in range(cached // KPOOL * KPOOL, cached):
                self.tail[self.slots[b], 0, pos % KPOOL] = self.k[b][pos]
                self.tail[self.slots[b], 1, pos % KPOOL] = self.gate[b][pos]

    # Cache addressing ------------------------------------------------------

    @staticmethod
    def _keys(codes: np.ndarray) -> np.ndarray:
        """`[page, pool in page, 128]` view of the case's layer.
        The 128 codes of a key fill its four token rows in order."""
        return codes[:, 0, LAYER].reshape(-1, POOLS_PER_PAGE, DIM)

    @staticmethod
    def _key_scales(scales: np.ndarray) -> np.ndarray:
        """`[page, pool in page, 4]` view: one scale per token row."""
        return scales[:, 0, LAYER].reshape(-1, POOLS_PER_PAGE, KPOOL)

    @staticmethod
    def _at(
        lut: np.ndarray, b: int, pool: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        # In `unmapped`, the greatest id is the page past the cache.
        row = np.append(lut[b], lut.max(initial=0))
        column = np.minimum(pool // POOLS_PER_PAGE, lut.shape[1])
        page = row[column].astype(np.int64)
        return page, pool % POOLS_PER_PAGE

    # Step inputs -----------------------------------------------------------

    def step(self, s: int) -> StockStep:
        lengths = self.spec.steps[s]

        def rows(
            per_seq: list[np.ndarray], start: list[int], tail: tuple[int, ...]
        ) -> np.ndarray:
            parts = [
                per_seq[b][start[b] : start[b] + n]
                for b, n in enumerate(lengths)
            ]
            dtype = np.float32 if len(tail) == 1 else np.float16
            return np.concatenate([np.zeros((0, *tail), dtype), *parts])

        new = [d - c for d, c in zip(self.done, self.first, strict=True)]
        q = rows(self.q, new, (HEADS, DIM))
        w = rows(self.w, new, (HEADS,))
        q_codes, q_scales = quantize_fp8_rows(q.reshape(-1, DIM))
        qs = w * e8m0_value(q_scales).reshape(-1, HEADS)
        ends = [d + n for d, n in zip(self.done, lengths, strict=True)]
        k = [x.reshape(-1, 1, DIM) for x in self.k]
        gate = [x.reshape(-1, 1, DIM) for x in self.gate]
        return {
            "k": rows(k, self.done, (1, DIM)).reshape(-1, DIM),
            "gate": rows(gate, self.done, (1, DIM)).reshape(-1, DIM),
            "q": q,
            "w": w,
            "q_codes": q_codes.reshape(-1, HEADS, DIM),
            "qs": (qs * np.float32(SOFTMAX_SCALE)).astype(np.float32),
            "row_offsets": _ragged(lengths),
            "cache_lengths": np.asarray(self.done, dtype=np.uint32),
            "max_seqlen_q": max(lengths, default=0),
            # The op takes any bound on the lengths.
            # This one counts the new tokens too, as the stock test's does.
            "max_cache_length": max(ends, default=0),
            "total": sum(lengths),
        }

    def finish_step(self, s: int) -> None:
        self._scored = None
        for b, n in enumerate(self.spec.steps[s]):
            self.done[b] += n

    def store_reference(self, s: int) -> None:
        """Replaces the keys the step stored with the reference's."""
        for b, n in enumerate(self.spec.steps[s]):
            pool = np.arange(self.done[b] // KPOOL, (self.done[b] + n) // KPOOL)
            self._store(b, pool)

    def _store(self, b: int, pool: np.ndarray) -> None:
        codes, scales = quantize_fp8_keys(
            _f16(self.pools[b].exact[pool]), self.scale_ub
        )
        self._keys(self.codes)[self._at(self.lut, b, pool)] = codes
        at = self._at(self.scales_lut, b, pool)
        self._key_scales(self.scales)[at] = scales[:, None]

    def finish(self) -> bool:
        """Checks the case's accuracy bar, and returns whether all passed."""
        bar = self.spec.jaccard
        if bar is not None:
            mean = float(np.mean(self.jaccards))
            self._line(
                self.nsteps - 1,
                f"mean Jaccard of all {len(self.jaccards)} rows {mean:.4f}, "
                f"bar {bar}",
                mean >= bar,
            )
        bar = self.spec.kernel_jaccard
        if bar is not None:
            for cached, rows in zip(
                self.first, self.kernel_jaccards, strict=True
            ):
                mean = float(np.mean(rows))
                self._line(
                    self.nsteps - 1,
                    f"scorer's mean Jaccard at {cached} cached tokens "
                    f"{mean:.4f}, bar {bar}",
                    mean >= bar,
                )
        return self.ok

    # Checks ----------------------------------------------------------------

    def _line(self, s: int, text: str, ok: bool) -> None:
        self.ok = self.ok and ok
        print(
            f"stock {self.name} step {s} {text} -> {'PASS' if ok else 'FAIL'}",
            flush=True,
        )

    def check_append(
        self, s: int, codes: np.ndarray, scales: np.ndarray
    ) -> None:
        """The stored keys, their scales, and every other byte of the cache.

        The softmax's `exp` is the one free choice of a kernel.
        It moves a pooled value across at most one fp16 boundary
        for most channels, but by many E4M3 steps where the members cancel,
        so a code is checked against the range of the pooled value's bounds.
        """
        codes = codes.reshape(self.codes.shape)
        scales = scales.reshape(self.scales.shape)
        other_codes = codes != self.codes
        # Bits, since equal scales are equal bytes.
        other_scales = scales.view(np.uint32) != self.scales.view(np.uint32)
        stored = bad_code = bad_scale = off_nearest = 0
        for b, n in enumerate(self.spec.steps[s]):
            pool = np.arange(self.done[b] // KPOOL, (self.done[b] + n) // KPOOL)
            if not pool.size:
                continue
            page, slot = self._at(self.lut, b, pool)
            scales_page, scales_slot = self._at(self.scales_lut, b, pool)
            # The codes and the scales are skipped apart from each other.
            mapped = page < self.num_pages
            scaled = scales_page < self.scales_num_pages
            self._keys(other_codes)[page[mapped], slot[mapped]] = False
            self._key_scales(other_scales)[
                scales_page[scaled], scales_slot[scaled]
            ] = False
            got = self._keys(codes)[page, slot]
            rows = self._key_scales(scales)[scales_page, scales_slot]
            stored += pool.size
            low, high = self.pools[b].low[pool], self.pools[b].high[pool]
            ok = _scales_in_bounds(rows, low, high, self.scale_ub) | ~scaled
            bad_scale += int((~ok).sum())
            nearest, scale = quantize_fp8_keys(
                _f16(self.pools[b].exact[pool]), self.scale_ub
            )
            scale = np.where(scaled, rows[:, 0], scale)
            in_bounds = _codes_in_bounds(got, scale, low, high)
            bad_code += int((~in_bounds[mapped]).sum())
            unlike = _e4m3_order(got) != _e4m3_order(nearest)
            off_nearest += int(unlike[mapped].sum())
        stray = int(other_codes.sum()) + int(other_scales.sum())
        self.codes, self.scales = codes.copy(), scales.copy()
        self._line(
            s,
            f"append: {stored} pools, codes out of range {bad_code}, scales "
            f"out of range {bad_scale}, other entries changed {stray}, codes "
            f"unlike the float64 pooling's {off_nearest}",
            bad_code == 0 and bad_scale == 0 and stray == 0,
        )

    def check_tail(self, s: int, tail: np.ndarray) -> None:
        """The ring, bit for bit: the seed only copies."""
        want = self.tail.copy()
        for b, n in enumerate(self.spec.steps[s]):
            end = self.done[b] + n
            for pos in range(max(end // KPOOL * KPOOL, self.done[b]), end):
                want[self.slots[b], 0, pos % KPOOL] = self.k[b][pos]
                want[self.slots[b], 1, pos % KPOOL] = self.gate[b][pos]
        got = tail.reshape(want.shape)
        bad = int((got.view(np.uint16) != want.view(np.uint16)).sum())
        self.tail = got.copy()
        self._line(s, f"tail: wrong values {bad}", bad == 0)

    def _rows(self, s: int) -> Iterable[tuple[int, int, int]]:
        """The step's rows as (row, sequence, position)."""
        row = 0
        for b, n in enumerate(self.spec.steps[s]):
            for i in range(n):
                yield row, b, self.done[b] + i
                row += 1

    def stored_scores(self, s: int) -> list[tuple[np.ndarray, np.ndarray]]:
        """Each row's float64 scores of its complete pools,
        from the stored codes and scales,
        and the error a scorer may have on them.

        Kept until the step finishes, since two checks read them."""
        if self._scored is not None:
            return self._scored
        st = self.step(s)
        q = e4m3_decode(st["q_codes"])
        qs = st["qs"].astype(np.float64)
        keys, scales = [], []
        for b, n in enumerate(self.spec.steps[s]):
            pool = np.arange((self.done[b] + n) // KPOOL)
            keys.append(
                e4m3_decode(self._keys(self.codes)[self._at(self.lut, b, pool)])
            )
            at = self._at(self.scales_lut, b, pool)
            scales.append(self._key_scales(self.scales)[at][:, 0])
        out = []
        for row, b, pos in self._rows(s):
            n = (pos + 1) // KPOOL
            dots = q[row] @ keys[b][:n].T
            scale = scales[b][:n].astype(np.float64)
            weight = np.abs(qs[row])[:, None]
            score = (np.maximum(dots, 0) * qs[row][:, None]).sum(0) * scale
            # A head's dot, entered times 2^-16, rounds once to fp16:
            # half an ulp, 2^-11 relative, or 2^-25 below the normal range.
            # The 32 fp32 products and sums and the scale add 2^-19.
            error = np.abs(dots) * (2.0**-11 + 2.0**-19) + 2.0**-9
            out.append((score, (weight * error).sum(0) * scale))
        self._scored = out
        return out

    def check_scores(self, s: int, scores: np.ndarray, stride: int) -> None:
        """Device scores `[rows, stride]` against the stored keys' scores."""
        worst, outside = 0.0, 0
        for row, (want, error) in enumerate(self.stored_scores(s)):
            got = scores.reshape(-1, stride)[row, : want.size]
            off = np.abs(got.astype(np.float64) - want)
            # Not `off > error`, which a NaN would pass.
            outside += int((~(off <= error)).sum())
            safe = np.maximum(error, np.finfo(np.float64).tiny)
            worst = max(worst, float((off / safe).max(initial=0)))
        self._line(
            s,
            f"scores: out of bounds {outside}, max error / bound {worst:.2f}",
            outside == 0,
        )

    def check_pool_ids(self, s: int, pool_ids: np.ndarray) -> None:
        """The selection against the exact scores of the stored keys,
        and its overlap with that of the float reference.

        A kept pool may score below a dropped one
        only by the scorer's error on the two, so ties may go either way.
        The slot order is reported,
        since the stock wrapper promises only that it repeats.
        """
        pool_ids = pool_ids.reshape(-1, POOL_TOPK)
        malformed = wrong = unordered = 0
        jaccards = []
        rows = zip(self._rows(s), self.stored_scores(s), strict=True)
        for (row, b, pos), (score, error) in rows:
            n = score.size
            kept = min(n, POOL_TOPK)
            ids = pool_ids[row, :kept]
            if (
                (pool_ids[row, kept:] != -1).any()
                or ((ids < 0) | (ids >= n)).any()
                or np.unique(ids).size != kept
            ):
                malformed += 1
                continue
            unordered += int((np.diff(ids) < 0).any())
            dropped = np.ones(n, dtype=bool)
            dropped[ids] = False
            if dropped.any():
                floor = (score[ids] + error[ids]).min()
                wrong += int(floor < (score - error)[dropped].max())
            jaccards.append(
                token_jaccard(ids, self.float_selection(b, pos), pos + 1)
            )
            exact = np.lexsort((np.arange(n), -score))[:kept]
            self.kernel_jaccards[b].append(token_jaccard(ids, exact, pos + 1))
        self.jaccards += jaccards
        mean = float(np.mean(jaccards)) if jaccards else 1.0
        self._line(
            s,
            f"pool ids: malformed rows {malformed}, rows that keep the wrong "
            f"pool {wrong}, rows out of column order {unordered}, mean Jaccard "
            f"with the float reference {mean:.4f}",
            malformed == 0 and wrong == 0,
        )

    def float_selection(self, b: int, pos: int) -> np.ndarray:
        """The pools of the float64 reference for the query at `pos`,
        from unquantized queries and keys over the same fp16 activations."""
        n = (pos + 1) // KPOOL
        if n <= POOL_TOPK:
            return np.arange(n)
        i = pos - self.first[b]
        dots = self.q[b][i].astype(np.float64) @ self.pools[b].exact[:n].T
        relu = np.maximum(dots * SOFTMAX_SCALE, 0)
        score = (relu * self.w[b][i].astype(np.float64)[:, None]).sum(0)
        return np.lexsort((np.arange(n), -score))[:POOL_TOPK]

    def check_selection(
        self, s: int, selection: np.ndarray, pool_ids: np.ndarray
    ) -> None:
        """The expanded rows, exactly."""
        visible = [pos + 1 for _, _, pos in self._rows(s)]
        want = expand_topk(pool_ids.reshape(-1, POOL_TOPK), visible)
        got = selection.reshape(-1, WIDTH)[: len(want)]
        bad = int((got != want).any(1).sum())
        self._line(s, f"selection: wrong rows {bad}", bad == 0)


def _scales_in_bounds(
    rows: np.ndarray, low: np.ndarray, high: np.ndarray, scale_ub: float
) -> np.ndarray:
    """Whether each pool's four scales agree and follow from its bounds.

    A few fp32 ulps of slack let a kernel multiply by 1/448.
    A bound that is a power of two has none,
    since the check of the codes takes ties from such a scale.
    """
    low64, high64 = low.astype(np.float64), high.astype(np.float64)
    least = np.maximum(np.maximum(low64, -high64), 0).max(1)
    most = np.maximum(np.abs(low64), np.abs(high64)).max(1)
    least = np.minimum(least, scale_ub) / E4M3_MAX
    most = np.minimum(most, scale_ub) / E4M3_MAX
    least = least * (1 - np.where(_power_of_two(least), 0, 4 * _F32_EPS))
    most = most * (1 + np.where(_power_of_two(most), 0, 4 * _F32_EPS))
    scale = rows[:, 0]
    return (rows == rows[:, :1]).all(1) & (least <= scale) & (scale <= most)


def _power_of_two(x: np.ndarray) -> np.ndarray:
    return np.frexp(x)[0] == 0.5


def _codes_in_bounds(
    codes: np.ndarray, scale: np.ndarray, low: np.ndarray, high: np.ndarray
) -> np.ndarray:
    """Whether each code encodes a value between `low` and `high`.

    The reciprocal and the product round in fp32, which can flip a tie,
    so they get a few ulps of slack.
    A power-of-two scale makes both exact, and the slack is 0 there,
    which pins the rounding of ties.
    """
    scale64 = scale.astype(np.float64)[:, None]
    slack = np.where(_power_of_two(scale64), 0, 8 * _F32_EPS)
    recip = np.divide(1, scale64, out=np.zeros_like(scale64), where=scale64 > 0)
    lo, hi = low * recip, high * recip
    lo, hi = lo - np.abs(lo) * slack, hi + np.abs(hi) * slack
    order = _e4m3_order(codes)
    return (
        (codes & 0x7F != 0x7F)
        & (_e4m3_order(e4m3_encode(lo)) <= order)
        & (order <= _e4m3_order(e4m3_encode(hi)))
    )


def token_jaccard(a: np.ndarray, b: np.ndarray, visible: int) -> float:
    """Jaccard index of two pool selections as sets of token positions,
    with the `visible % 4` tail positions of the query, as in the stock test."""
    both = np.intersect1d(a, b).size
    either = len(a) + len(b) - both
    tail = visible % KPOOL
    if not either + tail:
        return 1.0
    return (both * KPOOL + tail) / (either * KPOOL + tail)


def expand_topk(pool_ids: np.ndarray, visible: Iterable[int]) -> np.ndarray:
    """`attention.mla.kpool.expand_topk`:
    each row's non-negative pools in slot order,
    then the visible tokens past the last complete pool, then -1."""
    out = np.full((len(pool_ids), WIDTH), -1, dtype=np.int32)
    for row, (ids, seen) in enumerate(zip(pool_ids, visible, strict=True)):
        ids = ids[ids >= 0]
        body = (ids[:, None] * KPOOL + np.arange(KPOOL)).reshape(-1)
        tail = np.arange(seen // KPOOL * KPOOL, seen)
        out[row, : body.size] = body
        out[row, body.size : body.size + tail.size] = tail
    return out


def host_copy(array: np.ndarray) -> np.ndarray:
    """A buffer for the Mojo side to copy a device buffer into."""
    return np.array(array)


def stock_case(name: str) -> StockCase:
    return StockCase(name)

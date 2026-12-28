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
"""

from __future__ import annotations

from collections.abc import Iterable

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
# The stock ops: FP8 E4M3 queries.
# ===----------------------------------------------------------------------=== #

E4M3_MAX = np.float32(448.0)
# The scale row is padded to 16 bytes, one byte a scale.
SCALE_PAD = 16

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

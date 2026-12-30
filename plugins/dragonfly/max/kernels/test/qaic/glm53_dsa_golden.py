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
"""Cases and checks for `attention.glm53.dsa.decode_core`, the fused DSA decode step.

A case is an indexer case of `glm53_indexer_golden` (prefill chunks, then
decode steps of one token per sequence) plus the MLA side of the layer: a
scattered 512-wide latent pool with its own lookup table, and per decode
step the new latents, `gamma` and the absorbed queries (8 heads, TP8).

The device runs every step twice: copy A through the separate ops, copy B
through the separate ops for prefill and the fused op for decode. Each decode
step checks copy B against

- copy A, bit for bit: the 2051-wide selection, the index codes and scales,
  the tail ring and the latent pool (the fused op runs the separate ops'
  code, so nothing may differ);
- the goldens: the stored latent rows against `mla_store_latent`, the
  attention output against float64 attention over the device's selection
  (`mla_sparse_attention`), and, after the last step, the index cache and
  every decode row's selection against the indexer goldens
  (`Case.check_cache`).
"""

from __future__ import annotations

import glm53_golden as mla
import glm53_indexer_golden as ix
import numpy as np

# (per-sequence steps, seed). Steps of one token for every sequence are the
# decode steps; the rest are prefill chunks of at most 2048 tokens.
_B8 = [
    [2048, 1000],
    [37, 0],
    [2048, 2045],
    [1500, 600],
    [2048, 0],
    [2048, 2048],
    [5, 3],
    [700, 1400],
]
_B20 = [[2048, 4 + 97 * b] for b in range(16)] + [
    [1, 0],
    [300, 17],
    [2047, 0],
    [64, 64],
]
DSA_CASES = {
    "b1_short": ([[29, 1, 1, 1, 1]], 601),
    "b1_ctx8192": ([[2048, 2048, 2048, 2045, 1, 1, 1, 1]], 602),
    "b8_mixed": ([row + [1, 1, 1, 1] for row in _B8], 603),
    "b20_mixed": ([row + [1, 1, 1, 1] for row in _B20], 604),
}


class DsaCase:
    """An indexer case and the MLA side of its layer."""

    def __init__(self, name: str):
        steps, seed = DSA_CASES[name]
        ix.CASES[f"dsa_{name}"] = (steps, seed)
        self.ix = ix.Case(f"dsa_{name}")
        self.name = name
        c = self.ix
        rng = np.random.default_rng(seed + 1000)
        totals = [sum(row) for row in steps]
        pages = [-(-t // mla.MLA_PAGE) for t in totals]
        ids = rng.permutation(sum(pages))
        self.mla_lut = np.zeros((c.batch, max(pages)), dtype=np.uint32)
        k = 0
        for b, p in enumerate(pages):
            self.mla_lut[b, :p] = ids[k : k + p]
            k += p
        self.pool = rng.standard_normal(
            (sum(pages), 1, mla.MLA_LAYERS, mla.MLA_PAGE, 1, mla.MLA_DIM)
        ).astype(np.float16)
        self.gamma = rng.uniform(0.2, 2.0, mla.MLA_DIM).astype(np.float16)
        self.decode = [
            all(steps[b][s] == 1 for b in range(c.batch))
            for s in range(c.nsteps)
        ]
        self.latent = {}
        self.q_latent = {}
        for s in range(c.nsteps):
            if self.decode[s]:
                magnitude = np.exp(rng.uniform(-2.0, 3.0, (c.batch, 1)))
                self.latent[s] = (
                    rng.standard_normal((c.batch, mla.MLA_DIM)) * magnitude
                ).astype(np.float16)
                self.q_latent[s] = rng.standard_normal(
                    (c.batch, mla.MLA_HEADS, mla.MLA_DIM)
                ).astype(np.float16)
        self.ok = True

    def is_decode(self, s: int) -> bool:
        return bool(self.decode[s])

    def _line(self, text: str, ok: bool) -> None:
        print(text, flush=True)
        self.ok = self.ok and ok

    def _same(
        self,
        what: str,
        s: int,
        got: np.ndarray,
        ref: np.ndarray,
        max_ulp: int = 0,
    ) -> None:
        """`got` against `ref`: bit for bit, or for fp16 within `max_ulp`
        units in the last place."""
        g, r = got.reshape(-1), ref.reshape(-1)
        differing = int((g != r).sum())
        worst = 0
        if differing and g.dtype == np.float16:
            worst = int(
                np.abs(
                    g.view(np.int16).astype(np.int64)
                    - r.view(np.int16).astype(np.int64)
                ).max()
            )
        ok = differing == 0 or (g.dtype == np.float16 and worst <= max_ulp)
        self._line(
            f"{self.name} step {s} {what}: fused vs separate ops differing "
            f"{differing}/{r.size}, max {worst} fp16 ulp -> "
            f"{'PASS' if ok else 'FAIL'}",
            ok,
        )

    def check_decode(
        self,
        s: int,
        selection: np.ndarray,
        out_lat: np.ndarray,
        pool: np.ndarray,
        codes: np.ndarray,
        scales: np.ndarray,
        tail: np.ndarray,
        selection_ref: np.ndarray,
        pool_ref: np.ndarray,
        codes_ref: np.ndarray,
        scales_ref: np.ndarray,
        tail_ref: np.ndarray,
        out_ref: np.ndarray | None = None,
        max_ulp: int = 0,
    ) -> None:
        """Decode step `s`: copy B (fused) against copy A (separate ops) and
        against the goldens.

        `out_ref` is copy A's attention output, when the run has it. Where
        the two paths are compiled apart (a graph), the stored latents may
        differ by `max_ulp`; `out_lat` must then match copy A to the
        attention tolerance, and bit for bit while the pools agree."""
        c = self.ix
        st = c.step(s)
        cache = [int(x) for x in st["cache_lengths"]]
        self._same("selection", s, selection, selection_ref)
        self._same("index codes", s, codes, codes_ref)
        self._same("index scales", s, scales, scales_ref)
        self._same("tail ring", s, tail, tail_ref)
        self._same("latent pool", s, pool, pool_ref, max_ulp)
        if out_ref is not None:
            if np.array_equal(pool, pool_ref):
                self._same("out_lat", s, out_lat, out_ref)
            else:
                # Keys an ulp apart move the attention by its own tolerance.
                ok, line = mla.report(
                    f"{self.name} step {s} out_lat vs separate ops",
                    out_lat,
                    out_ref,
                    1e-2,
                    1e-2,
                )
                self._line(line, ok)

        rows = mla.mla_store_latent(self.latent[s], self.gamma)
        stored, want = [], []
        for b in range(c.batch):
            blk, r = (
                int(self.mla_lut[b, cache[b] // mla.MLA_PAGE]),
                (cache[b] % mla.MLA_PAGE),
            )
            stored.append(pool[blk, 0, mla.MLA_LAYER, r, 0])
            want.append(rows[b])
        stored = np.asarray(stored)
        want = np.asarray(want)
        ulps = np.abs(
            stored.view(np.int16).astype(np.int64)
            - want.view(np.int16).astype(np.int64)
        )
        ok = int(ulps.max()) <= 1
        self._line(
            f"{self.name} step {s} stored latents vs golden: max "
            f"{int(ulps.max())} fp16 ulp -> {'PASS' if ok else 'FAIL'}",
            ok,
        )

        golden = mla.mla_sparse_attention(
            self.q_latent[s],
            pool,
            self.mla_lut,
            [1] * c.batch,
            cache,
            selection,
        )
        ok, line = mla.report(
            f"{self.name} step {s} out_lat vs float64 over the selection",
            out_lat.reshape(golden.shape),
            golden,
            1e-2,
            1e-2,
        )
        self._line(line, ok)
        c.keep_scores(s, None, 1, selection)

    def finish(self, codes: np.ndarray, scales: np.ndarray) -> bool:
        """The index cache and the decode rows' selections against the
        indexer goldens; the case's verdict."""
        self.ix.check_cache(codes, scales)
        return self.ok and bool(self.ix.ok)


def dsa_case(name: str) -> DsaCase:
    return DsaCase(name)


def dsa_case_names() -> list[str]:
    return list(DSA_CASES)

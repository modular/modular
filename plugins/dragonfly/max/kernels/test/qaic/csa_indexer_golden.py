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
"""Cases and references for `test_csa_indexer.mojo`.

The compressed-key indexer (`deepseekV41/layers/indexer.py`): key `j` of a
request is `wk @ latent` of the row closing group `j` (position `j * ratio +
ratio - 1`), RMSNorm with `k_norm`, interleaved RoPE on its trailing 64
channels at position `j * ratio`; queries rotate their heads' trailing 64
channels at the row's position; a row at position `p` scores the keys `j <
(p + 1) // ratio` as `sum_h relu(q_h . k_j) * w_h * 128 ** -0.5` and keeps
the top 512, written as closing positions.

Each case has one step: the requests' earlier keys are placed in the index-K
cache by the host (MXINT8 of the float keys), then the step's rows go
through the key store, the query prep and the select on the device.
"""

import numpy as np

HEADS = 32
DIM = 128
LATENT = 512
ROPE = 64
TOPK = 512
PAGE = 128
LAYERS = 2
LAYER = 1
EPS = 1e-20
SCALE = DIM**-0.5

# name: (ratio, [(cache_length, new rows), ...]), smallest first.
CASES = {
    "r1_one": (1, [(0, 1)]),
    "r2_prefill_odd": (2, [(0, 37), (0, 1), (5, 2)]),
    "r1_rank": (1, [(1000, 3), (600, 1), (0, 17)]),
    "r2_rank_prime": (2, [(1201, 7), (2049, 1), (0, 13)]),
    "r2_merge": (2, [(70001, 1)]),
}


def _rope_table(positions: int) -> np.ndarray:
    inv = 1.0 / (160000.0 ** (np.arange(0, ROPE, 2) / ROPE))
    ang = np.arange(positions)[:, None] * inv[None, :]
    t = np.empty((positions, ROPE), np.float32)
    t[:, 0::2] = np.cos(ang)
    t[:, 1::2] = np.sin(ang)
    return t


def _rope(x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Interleaved RoPE on the trailing 64 channels of `x [..., 128]` by the
    float64 `(cos, sin)` rows `f` (broadcast)."""
    out = x.astype(np.float64).copy()
    c, s = f[..., 0::2], f[..., 1::2]
    re = out[..., DIM - ROPE :: 2].copy()
    im = out[..., DIM - ROPE + 1 :: 2].copy()
    out[..., DIM - ROPE :: 2] = re * c - im * s
    out[..., DIM - ROPE + 1 :: 2] = re * s + im * c
    return out


def _mxint8(x16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = x16.astype(np.float32)
    scale = (np.abs(x).max(-1) * np.float32(1.0 / 127.0)).astype(np.float16)
    s32 = scale.astype(np.float32)
    inv = np.where(s32 > 0, 1.0 / np.where(s32 > 0, s32, 1), 0).astype(
        np.float32
    )
    code = np.clip(np.rint(x * inv[..., None]), -127, 127).astype(np.int8)
    return code, scale


def _top(scores: np.ndarray, k: int) -> list:
    order = np.lexsort((np.arange(scores.shape[0]), -scores))
    return order[:k].tolist()


class Case:
    def __init__(self, name: str) -> None:
        ratio, reqs = CASES[name]
        self.name = name
        self.ratio = ratio
        self.batch = len(reqs)
        self.cache = [c for c, _ in reqs]
        self.rows = [n for _, n in reqs]
        rng = np.random.default_rng(sum(name.encode()) + 7)
        self.wk = (rng.standard_normal((DIM, LATENT)) / np.sqrt(LATENT)).astype(
            np.float16
        )
        self.knorm = (1.0 + 0.1 * rng.standard_normal(DIM)).astype(np.float16)
        longest = max(c + n for c, n in reqs)
        self.freqs = _rope_table(longest + 8)
        f64 = self.freqs.astype(np.float64)
        keys_max = [(c + n) // ratio for c, n in reqs]
        pages = max(1, max(-(-k // PAGE) for k in keys_max)) + 1
        self.max_pages = pages
        blocks = self.batch * pages + 2
        self.lut = np.ascontiguousarray(
            rng.permutation(blocks)[: self.batch * pages]
            .astype(np.uint32)
            .reshape(self.batch, pages)
        )
        self.codes = np.zeros((blocks, 1, LAYERS, PAGE, 1, DIM), np.int8)
        self.scales = np.zeros((blocks, 1, LAYERS, PAGE, 1, 1), np.float16)
        # Float keys of every request's groups (history and this step's).
        self.kfloat = []
        latent_rows = []
        q_rows, w_rows = [], []
        for b, (c, n) in enumerate(reqs):
            groups = keys_max[b]
            lat = rng.standard_normal((max(groups, 1), LATENT)).astype(
                np.float16
            )
            k = lat.astype(np.float64) @ self.wk.astype(np.float64).T
            inv = 1.0 / np.sqrt((k * k).mean(-1, keepdims=True) + EPS)
            k16 = (k * inv * self.knorm.astype(np.float64)).astype(np.float16)
            g = np.arange(max(groups, 1))
            kf = _rope(k16, f64[g * ratio])
            self.kfloat.append(kf[:groups])
            hist = c // ratio
            code, scale = _mxint8(kf[:hist].astype(np.float16))
            for j in range(hist):
                blk = self.lut[b, j // PAGE]
                self.codes[blk, 0, LAYER, j % PAGE, 0] = code[j]
                self.scales[blk, 0, LAYER, j % PAGE, 0, 0] = scale[j]
            rows = np.zeros((n, LATENT), np.float16)
            for i in range(n):
                p = c + i
                if (p + 1) % ratio == 0:
                    rows[i] = lat[p // ratio]
            latent_rows.append(rows)
            q_rows.append(
                rng.standard_normal((n, HEADS * DIM)).astype(np.float16)
            )
            w_rows.append(rng.standard_normal((n, HEADS)).astype(np.float16))
        self.latent = np.ascontiguousarray(np.concatenate(latent_rows))
        self.q = np.ascontiguousarray(np.concatenate(q_rows))
        self.w = np.ascontiguousarray(np.concatenate(w_rows))
        self.offsets = np.concatenate([[0], np.cumsum(self.rows)]).astype(
            np.uint32
        )
        self.cache_lengths = np.array(self.cache, np.uint32)
        self.total = int(self.offsets[-1])
        self.max_q = max(self.rows)
        self.max_cache = max(self.cache)
        self.ok = True

    def _fail(self, text: str) -> None:
        print(f"  {self.name}: {text}")
        self.ok = False

    def check(
        self,
        codes: np.ndarray,
        scales: np.ndarray,
        q_rot: np.ndarray,
        qs: np.ndarray,
        selected: np.ndarray,
        scores: np.ndarray,
    ) -> None:
        r = self.ratio
        f64 = self.freqs.astype(np.float64)
        ov_exact, ov_float = [], []
        key_err = 0.0
        q_err = 0.0
        swaps = 0
        for b in range(self.batch):
            c, n = self.cache[b], self.rows[b]
            # The step's keys, as stored.
            for j in range(c // r, (c + n) // r):
                blk = self.lut[b, j // PAGE]
                got = codes[blk, 0, LAYER, j % PAGE, 0].astype(np.float64) * (
                    float(scales[blk, 0, LAYER, j % PAGE, 0, 0])
                )
                want = self.kfloat[b][j]
                s = float(np.abs(want).max()) / 127.0
                tol = 0.51 * s + 4e-3 * np.abs(want) + 1e-3
                key_err = max(key_err, float((np.abs(got - want) / tol).max()))
            keys = (c + n) // r
            dq = np.zeros((keys, DIM))
            for j in range(keys):
                blk = self.lut[b, j // PAGE]
                dq[j] = codes[blk, 0, LAYER, j % PAGE, 0].astype(
                    np.float64
                ) * float(scales[blk, 0, LAYER, j % PAGE, 0, 0])
            for i in range(n):
                t = int(self.offsets[b]) + i
                p = c + i
                qw = _rope(self.q[t].reshape(HEADS, DIM), f64[p][None])
                got_q = q_rot[t].astype(np.float64)
                q_err = max(
                    q_err,
                    float(
                        (np.abs(got_q - qw) / (2e-3 * np.abs(qw) + 2e-3)).max()
                    ),
                )
                wq = self.w[t].astype(np.float64) * SCALE
                if np.abs(qs[t] - wq).max() > 1e-6 * (np.abs(wq).max() + 1):
                    self._fail(f"qs row {t} off")
                visible = (p + 1) // r
                row = selected[t].astype(np.int64)
                kept = min(TOPK, visible)
                if (row[kept:] != -1).any() or (row[:kept] < 0).any():
                    self._fail(f"row {t}: -1 padding wrong")
                    continue
                pos = row[:kept]
                if ((pos + 1) % r != 0).any():
                    self._fail(f"row {t}: not closing positions")
                    continue
                ids = pos // r
                if (ids >= visible).any() or np.unique(ids).size != kept:
                    self._fail(f"row {t}: invisible or repeated keys")
                    continue
                if visible <= TOPK:
                    if (ids != np.arange(visible)).any():
                        self._fail(f"row {t}: short row not in key order")
                    continue
                exact = (
                    np.maximum(got_q @ dq[:visible].T, 0) * qs[t][:, None]
                ).sum(0)
                dev = set(ids.tolist())
                se = set(_top(exact, TOPK))
                err = float(np.abs(scores[t, :visible] - exact).max())
                only_d, only_e = dev - se, se - dev
                if only_d:
                    gap = max(exact[list(only_e)]) - min(exact[list(only_d)])
                    if gap > 2 * err + 1e-6:
                        swaps += 1
                kf = self.kfloat[b][:visible]
                fl = (np.maximum(qw @ kf.T, 0) * wq[:, None]).sum(0)
                sf = set(_top(fl, TOPK))
                ov_exact.append(len(dev & se) / TOPK)
                ov_float.append(len(dev & sf) / TOPK)
        if key_err > 1.0:
            self._fail(f"stored keys off: max err / tol {key_err:.2f}")
        if q_err > 1.0:
            self._fail(f"rotated queries off: max err / tol {q_err:.2f}")
        if swaps:
            self._fail(f"{swaps} rows swap keys beyond 2x their score error")
        line = f"key err/tol {key_err:.2f}, q err/tol {q_err:.2f}"
        if ov_exact:
            line += (
                f", top-512 overlap vs exact of stored keys min"
                f" {min(ov_exact):.4f}, vs float keys mean"
                f" {np.mean(ov_float):.4f} min {min(ov_float):.4f}"
            )
            if min(ov_float) < 0.9:
                self._fail("overlap with the float reference under 0.9")
        print(f"  {self.name}: {line}: {'PASS' if self.ok else 'FAIL'}")


def case(name: str) -> Case:
    return Case(name)


def names() -> list[str]:
    return list(CASES)


def zeros(shape: tuple, dtype: str) -> np.ndarray:
    return np.zeros(shape, dtype)


def mnp(keys: int) -> int:
    return max(32, -(-keys // 32) * 32)

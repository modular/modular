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
"""Cases and the float64 reference for `test_csa_compress_store.mojo`.

The reference is the GPU compressor's math (`deepseekV41/layers/compressor.py`
with `csa_compress.mojo`, then `store_compressed_kv`'s RoPE) in float64:
ratio 2 pools the pair `(2j, 2j + 1)` per channel with `softmax(score)`,
RMSNorm over 512 with the weight, then RoPE on the interleaved pairs of
channels 448..511 at position `j * ratio`. A request's rows reach the kernel
over several forwards, so pairs straddle them and use the carry ring.
"""

import numpy as np

DIM = 512
ROPE = 64
PAGE = 128
LAYERS = 3
LAYER = 1
RING = 2
EPS = 1e-20
_UNTOUCHED = np.float16(-7.0)

# name: (ratio, per-request total rows, per-step rows of each request).
# Smallest first; prime and ragged lengths, empty requests, prefill chunks
# starting at odd and even positions, decode steps.
CASES = {
    "r1_one": (1, [1], [[1]]),
    "r2_one_pair": (2, [2], [[1], [1]]),
    "r1_ragged": (1, [37, 1, 131], [[37, 1, 64], [0, 0, 67]]),
    "r2_ragged": (
        2,
        [37, 6, 131, 2, 0],
        [
            [1, 1, 63, 1, 0],
            [36, 1, 68, 1, 0],
            [0, 1, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 2, 0, 0, 0],
        ],
    ),
    "r1_long": (1, [1031, 3], [[517, 1], [514, 2]]),
    "r2_long": (2, [1549, 7, 1], [[1031, 3, 1], [518, 4, 0]]),
    "r2_decode_b7": (
        2,
        [3, 4, 5, 6, 7, 8, 9],
        [[2, 3, 4, 5, 6, 7, 8], [1, 1, 1, 1, 1, 1, 1]],
    ),
}


def _rope_table(positions: int) -> np.ndarray:
    """`[positions, 64]` float32 `(cos, sin)` pairs."""
    inv = 1.0 / (160000.0 ** (np.arange(0, ROPE, 2) / ROPE))
    ang = np.arange(positions)[:, None] * inv[None, :]
    table = np.empty((positions, ROPE), np.float32)
    table[:, 0::2] = np.cos(ang)
    table[:, 1::2] = np.sin(ang)
    return table


class Case:
    def __init__(self, name: str) -> None:
        ratio, totals, steps = CASES[name]
        self.name = name
        self.ratio = ratio
        self.totals = totals
        self.steps = steps
        self.batch = len(totals)
        self.nsteps = len(steps)
        rng = np.random.default_rng(sum(name.encode()))
        self.raw_all = []
        for t in totals:
            r = rng.standard_normal((t, DIM * ratio)).astype(np.float32)
            # Scores with a spread, so that both weights of a pair matter.
            r[:, DIM:] *= 3.0
            self.raw_all.append(r.astype(np.float16))
        self.weight = (1.0 + 0.25 * rng.standard_normal(DIM)).astype(np.float16)
        self.freqs = _rope_table(max(totals) + 8)
        pages = [max(1, -(-(t // ratio) // PAGE)) for t in totals]
        self.max_pages = max(pages) + 1
        blocks = self.batch * self.max_pages + 3
        perm = rng.permutation(blocks).astype(np.uint32)
        self.lut = np.ascontiguousarray(
            perm[: self.batch * self.max_pages].reshape(
                self.batch, self.max_pages
            )
        )
        self.state_lut = np.ascontiguousarray(
            rng.permutation(self.batch + 2)[: self.batch]
            .astype(np.uint32)
            .reshape(self.batch, 1)
        )
        self.comp = np.full(
            (blocks, 1, LAYERS, PAGE, 1, DIM), _UNTOUCHED, np.float16
        )
        # The ring starts as noise: a row read before it was saved shows up.
        self.state = rng.standard_normal(
            (self.batch + 2, 1, LAYERS, RING, 1, 2 * DIM)
        ).astype(np.float16)
        self.done = [0] * self.batch
        self.ok = True
        self.ref = [self._reference(b) for b in range(self.batch)]

    def _reference(self, b: int) -> tuple[np.ndarray, np.ndarray]:
        """Each closed group's float64 latent and record of request `b`."""
        raw = self.raw_all[b].astype(np.float64)
        r = self.ratio
        groups = len(raw) // r
        kv = raw[: groups * r, :DIM].reshape(groups, r, DIM)
        if r == 2:
            sc = raw[: groups * r, DIM:].reshape(groups, r, DIM)
            e = np.exp(sc - sc.max(axis=1, keepdims=True))
            pooled = (kv * e).sum(axis=1) / e.sum(axis=1)
        else:
            pooled = kv[:, 0, :]
        inv = 1.0 / np.sqrt((pooled * pooled).mean(axis=1, keepdims=True) + EPS)
        latent = pooled * inv * self.weight.astype(np.float64)[None, :]
        lat16 = latent.astype(np.float16).astype(np.float64)
        rec = lat16.copy()
        f = self.freqs.astype(np.float64)[np.arange(groups) * r]
        cos, sin = f[:, 0::2], f[:, 1::2]
        x0 = lat16[:, DIM - ROPE :: 2]
        x1 = lat16[:, DIM - ROPE + 1 :: 2]
        rec[:, DIM - ROPE :: 2] = x0 * cos - x1 * sin
        rec[:, DIM - ROPE + 1 :: 2] = x0 * sin + x1 * cos
        return latent, rec

    def step(self, s: int) -> dict:
        ns = self.steps[s]
        offsets = np.zeros(self.batch + 1, np.uint32)
        offsets[1:] = np.cumsum(ns)
        rows = [
            self.raw_all[b][self.done[b] : self.done[b] + ns[b]]
            for b in range(self.batch)
        ]
        return {
            "raw": np.ascontiguousarray(np.concatenate(rows)),
            "offsets": offsets,
            "cache_lengths": np.array(self.done, np.uint32),
            "total": int(offsets[-1]),
        }

    def _close(self, got: np.ndarray, want: np.ndarray, what: str) -> None:
        g = got.astype(np.float64)
        err = np.abs(g - want)
        bad = ~(err <= 2e-3 * np.abs(want) + 2e-3)
        if bad.any():
            idx = tuple(np.argwhere(bad)[0])
            print(
                f"  {self.name} {what}: {int(bad.sum())} of {bad.size} off,"
                f" first at {idx}: got {g[idx]} want {want[idx]}"
            )
            self.ok = False

    def check_step(self, s: int, latent: np.ndarray) -> None:
        """Checks this step's latents, then advances the positions."""
        ns = self.steps[s]
        r = self.ratio
        row = 0
        for b in range(self.batch):
            ref, _ = self.ref[b]
            want = np.zeros((ns[b], DIM))
            for i in range(ns[b]):
                p = self.done[b] + i
                if (p + 1) % r == 0:
                    want[i] = ref[p // r]
            self._close(latent[row : row + ns[b]], want, f"step {s} req {b}")
            row += ns[b]
            self.done[b] += ns[b]

    def check_cache(self, comp: np.ndarray) -> None:
        """Checks every closed group's record and that nothing else moved."""
        written = np.zeros(comp.shape[:4], bool)
        for b in range(self.batch):
            _, rec = self.ref[b]
            for g in range(self.done[b] // self.ratio):
                blk = int(self.lut[b, g // PAGE])
                got = comp[blk, 0, LAYER, g % PAGE, 0]
                self._close(got[None], rec[g][None], f"record req {b} g {g}")
                written[blk, 0, LAYER, g % PAGE] = True
        if not (comp[~written] == _UNTOUCHED).all():
            print(f"  {self.name}: writes outside the closed groups' records")
            self.ok = False
        print(f"  {self.name}: {'PASS' if self.ok else 'FAIL'}")


def case(name: str) -> Case:
    return Case(name)


def names() -> list[str]:
    return list(CASES)


def latent_buf(rows: int) -> np.ndarray:
    """A latent output prefilled with NaN, so an unwritten row fails."""
    return np.full((max(rows, 1), DIM), np.nan, np.float16)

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
# ruff: noqa
"""Regenerates minimax_h3_rope_goldens.json for engine_core::minimax_h3_rope.

Re-implements, without importing it, SGLang's MiniMax-H3 reference at
commit a2ffd214 (python/sglang/multimodal_gen/):

- runtime/pipelines_core/stages/model_specific_stages/minimax_h3/
  packed_sequence.py:103-115 (_temporal_position_span),
  :118-208 (minimax_h3_packed_sequence, T2VA/FL2VA),
  :258-273 (_axis_from_sqrt_area, _video_t_grid).
- runtime/models/dits/minimax_h3.py:414-416 (_rotate_half),
  :578-598 (MiniMaxH3Rope.forward), :607-617 (_rope_cos_sin_cache),
  :620-629 (_apply_rope_cos_sin), :702-711 (_apply_rope).

FL2VA prompt tags also port presentation.py's
minimax_h3_multi_image_presentation: each vision-start through vision-end
block (inclusive) has tag 0, then stages/denoising.py:709-712 overwrites the
packed text tags with those encoder tags. The fixture uses synthetic token
ids 90/91 for the vision delimiters.

This is a transliteration of a2ffd214, not an execution of SGLang. It cannot
detect upstream drift or errors shared with the Rust implementation. The
FL2VA case follows that pinned reference's vision-block override, also
ported in the engine-rt implementation used by the Mach FL2VA E2E; no
direct SGLang fixture comparison is claimed.

Run with a numpy-bearing interpreter:

    python3 -I gen_minimax_h3_rope_goldens.py <outdir>

f64/f32 values are stored as IEEE bit patterns so the Rust side reads them
without a decimal round trip.
"""

import json
import pathlib
import sys

import numpy as np

ALIGN = 64
INTERP = 32
T_GROUP = 5
FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
PATCH = 2
AUDIO_CH = 2
HEAD_DIM = 128
HEADS = 2

CASES = [
    dict(
        name="t2va_basic",
        text_len=3,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=4,
        keyframes=[],
    ),
    dict(
        name="fl2va_first_last_wrap",
        text_len=5,
        latent_t=7,
        latent_h=4,
        latent_w=4,
        audio_t=37,
        keyframes=["first", "last"],
    ),
    dict(
        name="fl2va_last_only",
        text_len=9,
        latent_t=12,
        latent_h=4,
        latent_w=6,
        audio_t=65,
        keyframes=["last"],
    ),
    dict(
        name="t2va_zero_pad",
        text_len=44,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=4,
        keyframes=[],
    ),
    dict(
        name="fl2va_first_long",
        text_len=2,
        latent_t=37,
        latent_h=2,
        latent_w=4,
        audio_t=10,
        keyframes=["first", "last"],
    ),
    dict(
        name="fl2va_vision_blocks",
        text_len=11,
        latent_t=2,
        latent_h=2,
        latent_w=4,
        audio_t=2,
        keyframes=["first", "last"],
        prompt_tokens=[7, 90, 92, 92, 91, 8, 9, 90, 92, 91, 3],
        visual_text=[[1, 5], [7, 10]],
    ),
]


def axis_from_sqrt_area(dim, sqrt_area):
    ratio = dim / sqrt_area
    left = (1.0 - ratio) * 1.0 / 2.0
    right = left + ratio * 1.0
    return np.linspace(left, right, dim // PATCH, endpoint=False) * INTERP


def video_t_grid(n, origin):
    spans = np.array(
        [FRAME_RESCALE * FRAME_PER_TOKEN[k % T_GROUP] for k in range(n)],
        dtype=np.float64,
    )
    return origin + np.concatenate([np.zeros(1), np.cumsum(spans[:-1])])


def temporal_position_span(n):
    spans = np.ones(n, dtype=np.float64) * FRAME_RESCALE
    for k in range(T_GROUP):
        spans[k::T_GROUP] *= FRAME_PER_TOKEN[k]
    return float(spans.sum())


def packed(c):
    text_len, lt, lh, lw, at = (
        c[k]
        for k in ("text_len", "latent_t", "latent_h", "latent_w", "audio_t")
    )
    ph, pw = lh // PATCH, lw // PATCH
    fr = ph * pw
    cond_rows = len(c["keyframes"]) * fr
    audio_rows = at * AUDIO_CH
    video_rows = lt * fr
    used = text_len + cond_rows + audio_rows + video_rows
    seq_len = (used + ALIGN - 1) // ALIGN * ALIGN
    cond0 = text_len
    audio0 = cond0 + cond_rows
    video0 = audio0 + audio_rows

    g = np.zeros((seq_len, 3), dtype=np.float64)
    g[:text_len, 0] = np.arange(text_len, dtype=np.float64)
    sqrt_area = np.sqrt(lh * lw)
    h_grid = axis_from_sqrt_area(lh, sqrt_area)
    w_grid = axis_from_sqrt_area(lw, sqrt_area)
    hh, ww = np.meshgrid(h_grid, w_grid, indexing="ij")
    frame = np.stack([hh.reshape(-1), ww.reshape(-1)], axis=-1)
    vg = g[video0 : video0 + video_rows].reshape(lt, fr, 3)
    vg[:, :, 0] = video_t_grid(lt, float(text_len))[:, None]
    vg[:, :, 1:] = frame[None]
    for b, anchor in enumerate(c["keyframes"]):
        sl = slice(cond0 + b * fr, cond0 + (b + 1) * fr)
        if anchor == "first":
            t = float(text_len)
        else:
            t = float(text_len) + temporal_position_span(lt) - FRAME_RESCALE
        g[sl, 0] = t
        g[sl, 1:] = frame
    g[audio0:video0, 0] = np.tile(
        float(text_len) + np.arange(at, dtype=np.float64), AUDIO_CH
    )
    g[audio0 : audio0 + at, 2] = float(w_grid[0])
    g[audio0 + at : video0, 2] = float(w_grid[-1])

    tags = np.full(seq_len, -1, dtype=np.int64)
    tags[:text_len] = 1
    # The encoder tags the whole vision block, including both delimiters.
    if "prompt_tokens" in c:
        prompt_tokens = c["prompt_tokens"]
        assert len(prompt_tokens) == text_len
        text_token_tags = np.ones(text_len, dtype=np.int64)
        for start, end in c["visual_text"]:
            assert prompt_tokens[start] == 90 and prompt_tokens[end - 1] == 91
            text_token_tags[start:end] = 0
        tags[:text_len] = text_token_tags
    tags[audio0:video0] = 2
    tags[cond0:audio0] = 0
    tags[video0 : video0 + video_rows] = 0
    segments = {
        "text": [0, text_len],
        "cond": [cond0, audio0],
        "audio": [audio0, video0],
        "video": [video0, used],
        "pad": [used, seq_len],
    }
    return g, tags, segments


def inv_freq():
    return (
        1.0 / (10000.0 ** (np.arange(0, 32, 2, dtype=np.float32) / 32))
    ).astype(np.float32)


def rope_cache(g, f):
    pos = g.astype(np.float32)
    per_axis = pos[:, :, None] * f[None, None, :]
    half = np.concatenate(
        [per_axis[:, 0], per_axis[:, 1], per_axis[:, 2]], axis=-1
    )
    return np.cos(half), np.sin(half)


def rotate_half(x):
    x1, x2 = np.split(x, 2, axis=-1)
    return np.concatenate((-x2, x1), axis=-1)


def apply_rope(x, cos_half, sin_half):
    cos = np.concatenate((cos_half, cos_half), axis=-1)[:, None, :]
    sin = np.concatenate((sin_half, sin_half), axis=-1)[:, None, :]
    rot = cos.shape[-1]
    x_rot, x_pass = x[..., :rot], x[..., rot:]
    x_rot = (x_rot * cos) + (rotate_half(x_rot) * sin)
    return np.concatenate((x_rot, x_pass), axis=-1)


def apply_input(rows):
    """Exactly representable in f32, so Rust rebuilds it bit-for-bit."""
    s = np.arange(rows)[:, None, None]
    h = np.arange(HEADS)[None, :, None]
    d = np.arange(HEAD_DIM)[None, None, :]
    return (((s * 37 + h * 11 + d * 7) % 201 - 100) / 64.0).astype(np.float32)


def probe_rows(segments):
    rows = []
    for name in ("text", "cond", "audio", "video", "pad"):
        lo, hi = segments[name]
        if hi > lo:
            rows += [lo, hi - 1]
    lo, hi = segments["audio"]
    if hi > lo:
        rows.append(lo + (hi - lo) // 2)
    return sorted(set(rows))


def apply_rows(segments):
    """One row per modality keeps the fixture small."""
    rows = [segments["text"][0], segments["video"][1] - 1]
    lo, hi = segments["audio"]
    rows.append(lo + (hi - lo) // 2)
    lo, hi = segments["cond"]
    if hi > lo:
        rows.append(hi - 1)
    return sorted(rows)


def bits64(a):
    return (
        np.ascontiguousarray(a, dtype=np.float64)
        .view(np.uint64)
        .reshape(-1)
        .tolist()
    )


def bits32(a):
    return (
        np.ascontiguousarray(a, dtype=np.float32)
        .view(np.uint32)
        .reshape(-1)
        .tolist()
    )


def main():
    outdir = pathlib.Path(sys.argv[1])
    f = inv_freq()
    cases = []
    for c in CASES:
        g, tags, segments = packed(c)
        cos, sin = rope_cache(g, f)
        probes = probe_rows(segments)
        applied = apply_rows(segments)
        x = apply_input(len(applied))
        y = apply_rope(x, cos[applied], sin[applied])
        cases.append(
            {
                **c,
                "seq_len": int(g.shape[0]),
                "positions_bits": bits64(g),
                "tags": tags.tolist(),
                "segments": segments,
                "probe_rows": probes,
                "probe_cos_bits": bits32(cos[probes]),
                "probe_sin_bits": bits32(sin[probes]),
                "apply_rows": applied,
                "apply_out_bits": bits32(y),
            }
        )
    fixture = {"heads": HEADS, "inv_freq_bits": bits32(f), "cases": cases}
    out = outdir / "minimax_h3_rope_goldens.json"
    out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

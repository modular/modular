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
"""Regenerates minimax_h3_packing_goldens.json for engine_core::minimax_h3_packing.

Re-implements, without importing it, SGLang's MiniMax-H3 reference at
commit a2ffd214 (python/sglang/multimodal_gen/runtime/):

- pipelines_core/stages/model_specific_stages/minimax_h3/
  time_request.py:5-29 (frame alignment, latent_t, audio_t),
  resolved_plan.py:43-47,96-97,114-182,208-218 (adapt_shape_v1, temporal shape),
  constants.py:29-31, request_validation.py:111-127 (duration bound),
  task_profiles.py:59-66 (finite aspect ratios),
  packed_sequence.py:135-210 (row ranges, img_pos/audio_pos, cu_seqlens),
  packed_tokens.py:23-97 (patchify / unpatchify / audio unpack),
  denoise_loop.py:264-269,356 (x / audio_x latent buffers),
  stages/latent_preparation.py:87-88 (latent dims = pixel // 16),
  stages/denoising.py:1359-1370 (target slices to latents).
- models/dits/minimax_h3.py:2964-3054 (embedding scatter, zero padding),
  :3357-3358 (head row selection).

This is a transliteration of a2ffd214, not an execution of SGLang. It cannot
detect upstream drift or errors shared with the Rust implementation; no
direct SGLang fixture comparison is claimed. Vision-block tag overrides
are covered by gen_minimax_h3_rope_goldens.py's FL2VA case.

Pure stdlib, so any python3 works:

    python3 -I gen_minimax_h3_packing_goldens.py <outdir>

Layout inputs are filled with (offset + flat_index + 1) as f32, all exact
integers below 2^24, so outputs are stored as those integers and 0 marks a
zero-filled row. Durations are stored as f64 bit patterns.
"""

import json
import math
import pathlib
import struct
import sys

ALIGN = 64
FPS = 24
MIN_DURATION = 4.0
MAX_DURATION = 15.0
BASE_SHORT_EDGE = 768
MAX_PIXELS = BASE_SHORT_EDGE * 1344
CANVAS_MULTIPLE = 32
VAE_STRIDE = 16
VIDEO_C = 24
PATCH = (1, 2, 2)
VIDEO_W = 96
AUDIO_D = 32
AUDIO_CH = 2
ASPECTS = ["21:9", "16:9", "4:3", "1:1", "3:4", "9:16"]

OFFSETS = {
    "text": 0,
    "cond": 100000,
    "audio": 200000,
    "video": 300000,
    "video_head": 400000,
    "audio_head": 500000,
}

LAYOUT_CASES = [
    dict(
        name="t2va",
        text_len=3,
        latent_t=2,
        latent_h=4,
        latent_w=6,
        audio_t=4,
        keyframes=[],
        hidden=4,
    ),
    dict(
        name="fl2va_first_last",
        text_len=5,
        latent_t=2,
        latent_h=4,
        latent_w=4,
        audio_t=3,
        keyframes=["first", "last"],
        hidden=3,
    ),
    dict(
        name="fl2va_last_exact_fill",
        text_len=38,
        latent_t=1,
        latent_h=2,
        latent_w=8,
        audio_t=9,
        keyframes=["last"],
        hidden=2,
    ),
]

DURATIONS = [4.0, 4.0625, 4.1875, 5.0, 5.1875, 7.3, 10.0, 14.99, 15.0]
EXTRA_SHAPES = [(5.0, "16:9", 512), (5.0, "1:1", 1024), (15.0, "21:9", 1024)]
BAD_DURATIONS = [3.99, 15.01, 0.0, -1.0]
CANVAS_CASES = [
    (1.0, 4.0),
    (4.0, 1.0),
    (1000.0, 3999.0),
    (1920.0, 1080.0),
    (1080.0, 1920.0),
    (3.0, 2.0),
]
BAD_CANVAS = [(1.0, 4.01), (4.01, 1.0)]
SEQ_TEXT_LEN = 77


# time_request.py
def align_frame_count(n):
    if n <= 0:
        return 1
    return int(n) + (5 - int(n)) % 17


def video_latent_t(fc):
    if fc <= 5:
        return 2
    return ((int(fc) - 5) // 17) * 5 + 2


def audio_latent_t(d):
    return int(round(float(d) * 40.0))


# resolved_plan.py
def nearest_multiple(v, m):
    return max(m, int(round(float(v) / m)) * m)


def resolve_spatial(width, height, base=BASE_SHORT_EDGE):
    sw, sh = float(width), float(height)
    ratio = sw / sh
    if not 1.0 / 4.0 <= ratio <= 4.0:
        raise ValueError("ratio")
    if ratio >= 1.0:
        nw, nh = float(base) * ratio, float(base)
    else:
        nw, nh = float(base), float(base) / ratio
    area = nw * nh
    if area > MAX_PIXELS:
        mode = "area"
        scale = math.sqrt(float(MAX_PIXELS) / area)
        nw *= scale
        nh *= scale
    else:
        mode = "short_edge"
    return (
        nearest_multiple(nw, CANVAS_MULTIPLE),
        nearest_multiple(nh, CANVAS_MULTIPLE),
        mode,
    )


def resolve_shape(duration, aspect, short_edge):
    if not MIN_DURATION <= float(duration) <= MAX_DURATION:
        raise ValueError("duration")
    fc = align_frame_count(int(round(float(duration) * FPS)))
    w, h = (int(x) for x in aspect.split(":"))
    width, height, mode = resolve_spatial(w, h, short_edge)
    return dict(
        frame_count=fc,
        latent_t=video_latent_t(fc),
        audio_t=audio_latent_t(fc / FPS),
        width=width,
        height=height,
        size_mode=mode,
    )


# packed_sequence.py
def layout(c):
    ph, pw = c["latent_h"] // PATCH[1], c["latent_w"] // PATCH[2]
    fr = ph * pw
    cond_rows = len(c["keyframes"]) * fr
    video_rows = c["latent_t"] * fr
    audio_rows = c["audio_t"] * AUDIO_CH
    used = c["text_len"] + cond_rows + audio_rows + video_rows
    seq_len = (used + ALIGN - 1) // ALIGN * ALIGN
    text = (0, c["text_len"])
    cond = (text[1], text[1] + cond_rows)
    audio = (cond[1], cond[1] + audio_rows)
    video = (audio[1], audio[1] + video_rows)
    return dict(
        seq_len=seq_len,
        used=used,
        text=text,
        cond=cond,
        audio=audio,
        video=video,
        pad=(used, seq_len),
        img_pos=list(range(*cond)) + list(range(*video)),
        audio_pos=list(range(*audio)),
        text_pos=list(range(*text)),
        cu_seqlens=[0, used, seq_len],
    )


def tags(c, lay):
    t = [-1] * lay["seq_len"]
    for i in range(*lay["text"]):
        t[i] = 1
    for i in lay["audio_pos"]:
        t[i] = 2
    for i in lay["img_pos"]:
        t[i] = 0
    return t


def fill(n, key):
    return [float(OFFSETS[key] + i + 1) for i in range(n)]


def strides(shape):
    out, acc = [], 1
    for d in reversed(shape):
        out.append(acc)
        acc *= d
    return list(reversed(out))


def einsum_permute(flat, shape, spec):
    """torch.einsum for a pure axis permutation such as 'abc->cab'."""
    src, dst = spec.split("->")
    dims = dict(zip(src, shape))
    in_strides = dict(zip(src, strides(shape)))
    out_shape = [dims[a] for a in dst]
    out = [0.0] * len(flat)
    idx = [0] * len(dst)
    for k in range(len(flat)):
        rem = k
        for j, s in enumerate(strides(out_shape)):
            idx[j], rem = divmod(rem, s)
        out[k] = flat[sum(idx[j] * in_strides[a] for j, a in enumerate(dst))]
    return out, out_shape


def patchify(latent, c, t, h, w):
    pt, ph, pw = PATCH
    shape = [1, c, t // pt, pt, h // ph, ph, w // pw, pw]
    out, _ = einsum_permute(latent, shape, "nctrhpwq->nthwcrpq")
    return out


def unpatchify(rows, t, h, w, c):
    pt, ph, pw = PATCH
    n = len(rows) // (t * h * w * c * pt * ph * pw)
    shape = [n, t, h, w, c, pt, ph, pw]
    out, _ = einsum_permute(rows, shape, "nthwcrpq->nctrhpwq")
    return out


def unpack_audio(rows, audio_t, ch, d):
    out, _ = einsum_permute(rows, [ch, audio_t // ch, d], "abc->acb")
    return out


def index_copy(buf, width, positions, rows):
    for r, p in enumerate(positions):
        buf[p * width : (p + 1) * width] = rows[r * width : (r + 1) * width]


def index_select(buf, width, positions):
    out = []
    for p in positions:
        out.extend(buf[p * width : (p + 1) * width])
    return out


def layout_case(c):
    lay = layout(c)
    lt, lh, lw, at = c["latent_t"], c["latent_h"], c["latent_w"], c["audio_t"]
    hidden = c["hidden"]
    n_cond = lay["cond"][1] - lay["cond"][0]
    n_video = lay["video"][1] - lay["video"][0]
    n_audio = lay["audio"][1] - lay["audio"][0]
    L = lay["seq_len"]

    video_latent = fill(VIDEO_C * lt * lh * lw, "video")
    video_rows = patchify(video_latent, VIDEO_C, lt, lh, lw)
    cond_rows = fill(n_cond * VIDEO_W, "cond")
    audio_rows = fill(n_audio * AUDIO_D, "audio")
    x = [0.0] * (L * VIDEO_W)
    index_copy(x, VIDEO_W, lay["img_pos"], cond_rows + video_rows)
    audio_x = [0.0] * (L * AUDIO_D)
    index_copy(audio_x, AUDIO_D, lay["audio_pos"], audio_rows)

    emb = [0.0] * (L * hidden)
    index_copy(
        emb, hidden, lay["text_pos"], fill(c["text_len"] * hidden, "text")
    )
    index_copy(
        emb,
        hidden,
        lay["img_pos"],
        fill(n_cond * hidden, "cond") + fill(n_video * hidden, "video"),
    )
    index_copy(emb, hidden, lay["audio_pos"], fill(n_audio * hidden, "audio"))

    video_head = fill(L * VIDEO_W, "video_head")
    audio_head = fill(L * AUDIO_D, "audio_head")
    target_pos = list(range(*lay["video"]))
    out_video = unpatchify(
        index_select(video_head, VIDEO_W, target_pos),
        lt,
        lh // 2,
        lw // 2,
        VIDEO_C,
    )
    out_audio = unpack_audio(
        index_select(audio_head, AUDIO_D, lay["audio_pos"]),
        at * AUDIO_CH,
        AUDIO_CH,
        AUDIO_D,
    )
    ints = lambda v: [int(f) for f in v]
    return {
        **c,
        "seq_len": L,
        "used_len": lay["used"],
        "cu_seqlens": lay["cu_seqlens"],
        "segments": {
            k: list(lay[k]) for k in ("text", "cond", "audio", "video", "pad")
        },
        "tags": tags(c, lay),
        "patchified_video": ints(video_rows),
        "x": ints(x),
        "audio_x": ints(audio_x),
        "packed": ints(emb),
        "unpacked_video": ints(out_video),
        "unpacked_audio": ints(out_audio),
    }


def bits64(v):
    return struct.unpack("<Q", struct.pack("<d", float(v)))[0]


def shape_case(duration, aspect, short_edge):
    s = resolve_shape(duration, aspect, short_edge)
    lh, lw = s["height"] // VAE_STRIDE, s["width"] // VAE_STRIDE
    video_rows = s["latent_t"] * (lh // 2) * (lw // 2)
    audio_rows = AUDIO_CH * s["audio_t"]
    used = SEQ_TEXT_LEN + audio_rows + video_rows
    return {
        "duration_bits": bits64(duration),
        "aspect": aspect,
        "short_edge": short_edge,
        **s,
        "video_latent_shape": [VIDEO_C, s["latent_t"], lh, lw],
        "audio_latent_shape": [AUDIO_CH, AUDIO_D, s["audio_t"]],
        "video_rows": video_rows,
        "audio_rows": audio_rows,
        "t2va_seq_len": (used + ALIGN - 1) // ALIGN * ALIGN,
    }


def main():
    outdir = pathlib.Path(sys.argv[1])
    shapes = [
        shape_case(d, a, BASE_SHORT_EDGE) for d in DURATIONS for a in ASPECTS
    ]
    shapes += [shape_case(*e) for e in EXTRA_SHAPES]
    for d in BAD_DURATIONS:
        try:
            resolve_shape(d, "16:9", BASE_SHORT_EDGE)
        except ValueError:
            continue
        raise AssertionError(d)
    canvases = []
    for w, h in CANVAS_CASES:
        rw, rh, mode = resolve_spatial(w, h)
        canvases.append(
            {
                "width_bits": bits64(w),
                "height_bits": bits64(h),
                "width": rw,
                "height": rh,
                "size_mode": mode,
            }
        )
    for w, h in BAD_CANVAS:
        try:
            resolve_spatial(w, h)
        except ValueError:
            continue
        raise AssertionError((w, h))
    fixture = {
        "offsets": OFFSETS,
        "seq_text_len": SEQ_TEXT_LEN,
        "layouts": [layout_case(c) for c in LAYOUT_CASES],
        "shapes": shapes,
        "bad_duration_bits": [bits64(d) for d in BAD_DURATIONS],
        "canvases": canvases,
        "bad_canvases": [[bits64(w), bits64(h)] for w, h in BAD_CANVAS],
    }
    out = outdir / "minimax_h3_packing_goldens.json"
    out.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()

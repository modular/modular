# Resize parity harness

Checks the all-Rust CPU bicubic resize against PIL's antialiased bicubic, the
resample MAX's gemma4 path uses (`Image.resize(size, Image.Resampling.BICUBIC)`
in
`max/python/max/pipelines/architectures/gemma4_modulev3/processing_utils.py`).
The Rust resize is a port of Pillow's fixed-point resample
(`src/pil_resample.rs`), so every case must report a max-abs of 0. It is
deterministic and self-contained: no committed image, no network, and the
pixel-level parity itself runs entirely on CPU.

The harness isolates the resize step (not the whole pipeline) so any
discrepancy is attributable to the resample filter alone.

## Running it

From `max/mach/` (needs `numpy` + `pillow` on the Python side):

```bash
# 1. Dump the Rust bicubic resize output for the fixed gemma4 cases.
VP_PARITY_OUT=/tmp/resize_parity.bin \
  cargo test -p vision-preprocess dump_resize_parity -- --ignored --nocapture

# 2. Diff against the PIL BICUBIC reference and report max-abs / RMSE.
python3 crates/vision-preprocess/parity/resize_parity_reference.py \
  /tmp/resize_parity.bin
```

The reference prints per-case and worst-case `max-abs` and `RMSE` on normalized
pixels, plus `RESULT: PASS/FAIL`, and exits non-zero on FAIL: any pixel that
differs from Pillow's fails it.

## What is compared

Both sides resize the **same** synthetic input to the **same** target dims, so
the comparison is purely the Rust bicubic vs `BICUBIC` (PIL) — sizing itself
is already golden-tested in `multimodal` against MAX.

- Input: a deterministic synthetic image — two per-axis gradients whose phase
  flips every 16 px (a mid-frequency checkerboard of gradient tiles), giving
  both smooth regions and hard tile edges to stress antialiasing. Defined by
  `synth_image` in `src/lib.rs` and mirrored exactly in the Python `synth`
  (pure integer ops, so both regenerate identical pixels).
- Cases (input -> gemma4 layout target): `3000x2000` (heavy downscale),
  `1500x1500` (moderate downscale), `768x1024` (portrait downscale),
  `96x96` (upscale). The Rust side computes each target via
  `Profile::image_layout` and writes it in the dump; the Python side reads it.

## Dump format (`VPRP`, little-endian)

```text
magic   : 4 bytes  b"VPRP"
version : u32       = 1
ncases  : u32
per case:
  in_w  : u32
  in_h  : u32
  tw    : u32       (resize target width)
  th    : u32       (resize target height)
  rgb   : tw*th*3 u8 (row-major, rows top-to-bottom, R,G,B per pixel)
```

## MiniMax-M3 stage gates

This section covers two gates: the pixel gate and the encoder gate.

`testdata/minimax_m3/goldens.json` and the structural `m3-vision-goldens` guard
are bit-exact with MAX's `max_preprocessing.resize`. The pixel references below
use the stage tolerances documented in
[MiniMax-M3 image preprocessing parity][m3-parity].

[m3-parity]: ../../../docs/models/minimax-m3.md#image-preprocessing-parity

Set up `MAXPY` and `PYTHONPATH` using that guide, then run the generator
from the repository root:

```bash
"$MAXPY" max/mach/crates/vision-preprocess/parity/minimax_m3_pixel_gate.py \
  --media-dir /path/to/images-and-videos --out /tmp/m3-pixels \
  --max-revision "$(git rev-parse HEAD)"
```

The hash generator `minimax_m3_goldens_reference.py` writes
`goldens.json` and requires `--out`.

### Encoder gate

`minimax_m3_embedding_gate.py` loads the ModuleV3 vision tower that MiniMax-M3
serves (`minimax_m3.vision.VisionModel`) with real checkpoint weights, named by
the architecture's weight rules. It compiles two graphs that share those
weights and runs both saved pixel inputs for each media case through them. The
`hidden` stage is the ViT output before the projector. The `projected` stage is
the merged per-token embedding that the language model reads: the projector
output after the 2x2 patch merger. The gate checks the flattened global cosine
of each stage against 0.999, matching MAX's existing vision golden tests.
Per-token minima are diagnostics only; the global contract does not bound
every token. Empty, nonfinite, and zero-norm outputs fail. The unit test
proves that an inverted token fails the gate.

The checked-in
[`embedding_measurements.json`](embedding_measurements.json) holds the
ModuleV3 tower's paired forwards for 24 of the 26 media cases in
[`pixel_measurements.json`](pixel_measurements.json), under the same case
names. The two `media-7` cases need `golden.mp4`, which was not in the media
directory for that run; the other 24 cases' pixels matched the checked-in
measurements exactly. The pixel gate keeps at most 4 frames of a video, so no
case splits the tower into video segments; `test_vision_model.py` covers that
split. Read the cosines in the file rather than copying a point-in-time number
into prose.

The gate compiles MAX graphs, so it runs as the Bazel binary
`//max/mach/internal/tools/m3-pixel-gates:embedding_gate`. A bare venv
interpreter such as `$MAXPY` cannot locate MAX's kernel packages and fails with
`failed to resolve built-in kernel package paths`.

Then run the comparison:

```bash
CUDA_VISIBLE_DEVICES=0 ./bazelw run \
  //max/mach/internal/tools/m3-pixel-gates:embedding_gate -- \
  --references /tmp/m3-pixels --checkpoint /path/to/checkpoint \
  --out /tmp/m3-embeddings.json
```

GPU allocation must follow the host's coordination rules. Pixel hashes do not
establish encoder equivalence; retain the encoder report with the measurements.

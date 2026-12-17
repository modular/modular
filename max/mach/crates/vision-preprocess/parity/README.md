# Resize parity harness

Checks the all-Rust CPU bicubic resize against PIL's antialiased bicubic, the
resample MAX's gemma4 path uses (`Image.resize(size, Image.Resampling.BICUBIC)`
in `max/python/max/pipelines/architectures/gemma4/processing_utils.py`). The
Rust resize is a port of Pillow's fixed-point resample (`src/pil_resample.rs`),
so every case must report a max-abs of 0. It is deterministic and
self-contained: no committed image, no network, and the pixel-level parity
itself runs entirely on CPU (the optional tower cos-dist cross-check described
below is the only step that needs a GPU box).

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

## Downstream tower cos-dist

The pixel gate covers the resize alone, on synthetic inputs. To check a
**real** corpus image end to end, decode included, dump its `pixel_values` on
the GPU box and compare its tower embedding against the PIL-resize path's:

```bash
VP_PATCHES_IMAGE=/abs/real_corpus_image.png VP_PATCHES_OUT=/tmp/px.bin \
  cargo test -p vision-preprocess dump_preprocess_patches -- --ignored --nocapture
```

`dump_preprocess_patches` writes the full `PreprocessedImage` (magic `VPPX`) —
patches (bf16 LE), `pixel_position_ids` (i32), `cu_seqlens` (u32),
`pool_gather_index` (i32), and the shape header. Because the two paths size
identically (same layout), only the `patches` differ, so the PIL run reuses the
position ids / gather and swaps in PIL-resize patches. Feed both through the
gemma4 vision MEF and compare output-embedding cos-dist.

Bar (floor-relative, two axes): an absolute cos-dist threshold is retired —
across a whole resample filter, even PIL's own LANCZOS / HAMMING / BILINEAR sit
at 1e-2..6e-2 cos-dist from PIL BICUBIC through the tower, so any small absolute
bar would reject PIL itself. The producer's resize passes iff (1) its cos-dist
to PIL BICUBIC is within the legitimate-resampler spread — no further than the
closest of those accepted PIL resamplers (+ a small bf16 slack), and (2) greedy
decode of the injected embeddings is argmax token-for-token identical to the
PIL-resize path through the LLM (the end-to-end arbiter). Use real images, not
the adversarial synthetic; the synthetic stays as the stress upper bound.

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
cd max/mach
M3_PIXEL_REFERENCES=/tmp/m3-pixels cargo test --locked \
  -p vision-preprocess runtime_pixels_match_current_max -- --ignored --nocapture
```

Use `--ci-fixtures` instead of `--media-dir` to regenerate the bounded image
and two-frame video references in
`max/mach/crates/vision-preprocess/testdata/minimax_m3/pixels`. The non-ignored
`checked_in_pixels_match_current_max` Cargo test replays them without MAX
or a GPU. The hash generator `minimax_m3_goldens_reference.py` writes
`goldens.json` and requires `--out`.

### Encoder gate

`minimax_m3_embedding_gate.py` loads the complete vision tower and projector
from real checkpoint weights, compiles a MAX graph, and runs both saved pixel
inputs for each media case. It checks the flattened global cosine for hidden
and projected outputs against 0.999, matching MAX's existing vision golden
tests. Per-token minima are diagnostics only; the global contract does not
bound every token. Empty, nonfinite, and zero-norm outputs fail. The unit
test proves that an inverted token fails the gate.

The checked-in
[`embedding_measurements.json`](embedding_measurements.json) is the source of
truth: it holds the actual paired forwards for all 26 media cases. Read the
cosines there rather than copying a point-in-time number into prose.

Use a release MAX install and the `test_vision_model.venv` environment. Source
that checkout's `utils/start-modular.sh` so the compiler can find its kernel
packages. If the standalone environment cannot locate `libNVPTX.so`, set
`MODULAR_NVPTX_LIBRARY_PATH` to the matching build's
`bazel-bin/external/+http_archive+nvptxcompiler_x86_64/libNVPTX.so`.

Run the comparison from the repository root:

```bash
CUDA_VISIBLE_DEVICES=0,1 python \
  max/mach/crates/vision-preprocess/parity/minimax_m3_embedding_gate.py \
  --references /tmp/m3-pixels --checkpoint /path/to/checkpoint \
  --out /tmp/m3-embeddings.json
```

GPU allocation must follow the host's coordination rules. Pixel hashes do not
establish encoder equivalence; retain the encoder report with the measurements.

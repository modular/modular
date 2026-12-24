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

"""Convert Gemma4-31B's dense matmul weights from float16 to MXFP6-quantized
crouton layout.

This script wires up (1) selecting which tensors are dense per-layer matmul
weights (vs. passthrough -- norms, embeddings, vision tower, tokenizer files,
...), (2) querying the real tile-sizing helper (`print_matmul_params.mojo`,
same directory) for the (MC, KC, NC) each selected tensor's crouton layout
must match, at the two M regimes production decode/prefill hit (`KC`
genuinely differs below vs. at/above M=1024 -- see
`get_matmul_params_generic`'s MC-pinning branch, `matmul_hmx.mojo:161-162`),
(3) the MXFP6 quantization math itself -- per-32-K-block E8M0 scale
derivation (MAX of each element's own `get_scale`) + per-element
`fp16_to_e2m3` round-to-nearest-even quantization, both verbatim numpy ports
of `bvonhofe/mxfp6`'s real scalar reference, producing an intermediate
`codes[N, K]` / `scale_bytes[N, K // MXFP6_BLOCK]` representation, and (4)
`pack_caller_packed_crouton`, which bit-packs that intermediate into the
on-disk "caller-packed-crouton" format the real on-device decode kernel
(`_upcast_mxfp6_crouton_to_fp16`, matmul_universal_impl_mxfp6.mojo) consumes.

**On-disk format: chunk-grid (layout version "5"), adopted from
`bvonhofe/mxfp6` -- VERBATIM, correcting a prior same-effort reconstruction
(layout version "4") made without access to bvonhofe's real source.** This
is a hard, in-place replacement of an earlier 32(OC)x32(IC)-native-tile grid
(versions "2"/"3", 800/832 bytes/tile): the grouping unit is now a
**chunk** -- 4096 elements, 3200 bytes on disk (128 raw E8M0 scale bytes +
3072 packed-6-bit-code bytes). **Critically, a chunk is 128 native K-elements
of an entire 32-row TILE, not 4096 K-elements of a single row** -- the
superseded version "4" assumed the latter (a reasonable-looking guess made
without source access, since the total byte/element counts happen to match
either reading), but reading bvonhofe's real `compress_fp16_d32_
weights_tensor_to_mxfp6`/`compress_slice`/`get_compressed_k_d32_size` shows
the compression unit is one 32-row tile's FULL `K` extent, subdivided into
chunks of 128 K-elements (4 native 32-wide blocks) each, all 32 rows sharing
a chunk. This format therefore re-imposes tile-level `N`/`K` addressing
(rows pad up to a whole 32-row tile, `K` pads up to a whole 128-element
chunk) -- never triggered by any real Gemma4-31B shape (both `N` and `K` are
exact multiples of 32 and 128 respectively for every dense matmul weight,
verified against the real checkpoint's `config.json`), but implemented for
general correctness rather than assumed away. See
`pack_caller_packed_crouton`'s docstring for the layout restated next to the
code that implements it.

**Scale storage reverts to raw E8M0 (on-device decode), not pre-decoded
FP16.** A prior pass of this script moved E8M0->FP16 decode offline because
the on-device decode call, invoked at the old 32-scale-byte-per-tile
granularity, never reached its vectorized fast path. The chunk-grid
adoption is a deliberate reversion of that fix: each chunk carries 128 raw
E8M0 bytes (bvonhofe's own convention), decoded on-device again. Whether
the new, much larger per-call granularity (128 scale bytes/chunk instead of
32/tile) actually avoids reintroducing that regression is for the kernel
side to measure and report -- this script does not second-guess that by
pre-decoding again.
"""

from __future__ import annotations

import argparse
import json
import re
import struct
import subprocess
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import NamedTuple

import numpy as np
from safetensors.numpy import save_file

# Dense (non-MoE) Gemma4-31B per-layer matmul-weight tensors. Verified
# against the real checkpoint's `model.safetensors.index.json`: the
# `self_attn`/`mlp` tensors live under `model.language_model.layers.{i}`, NOT
# `model.layers.{i}` -- confirm this prefix again if pointed at a different
# checkpoint export. `v_proj` is only present on sliding-window layers
# (`attention_k_eq_v=True` on full-attention layers reuses k_proj's output,
# so those layers have no separate v_proj weight at all); this is discovered
# from which tensors actually exist, not from the config's `layer_types`, so
# it stays correct even if that field drifts.
_SELECTED_PATTERN = re.compile(
    r"^model\.language_model\.layers\.\d+\."
    r"(?:self_attn\.(?:q|k|v)_proj|self_attn\.o_proj|mlp\.(?:gate|up|down)_proj)"
    r"\.weight$"
)

# MoE stacked expert-weight tensors (Gemma4-26B-A4B only -- dense Gemma4-31B
# has no `experts.*` tensors, so this never matches there). Verified against
# the real Gemma4-26B-A4B checkpoint's `model.safetensors.index.json`: unlike
# the dense pattern above, these have NO trailing `.weight`, and each is 3D
# `[num_experts, N, K]` -- STACKED across all experts, not one 2D weight per
# layer. `gate_up_proj` is the fused gate+up projection (`N = 2 *
# moe_intermediate_size`); `down_proj` is the down projection (`N =
# hidden_size`). Both are packed per-expert-slice and concatenated along the
# tile axis (see `mxfp6_quantize_pack_moe_stack`), never croutonized as one
# big `[num_experts * N, K]` region.
_SELECTED_PATTERN_MOE = re.compile(
    r"^model\.language_model\.layers\.\d+\.experts\.(?:gate_up_proj|down_proj)$"
)

# `router.proj.weight` (`[num_experts, hidden_size]`, e.g. 128x2816 on real
# Gemma4-26B-A4B) is DELIBERATELY left FP16/passthrough, NOT quantized:
#   - it is a tiny fraction of one layer's expert-weight element count
#     (128*2816 router vs. 128*(1408*2816 + 2816*704) combined gate_up+down
#     -- ~0.06%), so it is neither a memory nor a compute bottleneck at any
#     plausible batch size; MXFP6 buys nothing here.
#   - router logits directly drive top-k EXPERT SELECTION (softmax + top-k
#     over `num_experts` scores), which is far more sensitive to per-element
#     quantization noise than a matmul whose output only feeds another
#     matmul: a small logit perturbation between two close-scoring experts
#     can flip WHICH expert is selected at all, not merely perturb the
#     selected expert's output magnitude.
# `router.per_expert_scale`/`router.scale` (rank-1 vectors, negligible size)
# stay passthrough for the same reason. None of the three match either
# selection pattern above, so no code change is needed to exclude them --
# this comment documents that the omission is deliberate, not an oversight.

# Two representative M values: below and at/above the MC-pinning threshold
# (`matmul_hmx.mojo`'s `2 * MC_TARGET` = 1024), where KC genuinely differs.
_M_SMALL = 128
_M_LARGE = 1024

# MoE expert round-trip validation is bounded independently of `--sample`
# (see `main`'s MoE validation block): at most this many stacked tensors,
# and this many experts sampled per tensor -- a full sweep (30 layers x 128
# experts x 2 tensor types) is a separate, much slower, later step.
_MOE_VALIDATE_MAX_TENSORS = 4
_MOE_VALIDATE_EXPERTS_PER_TENSOR = 4

_MOJO_HELPER = Path(__file__).resolve().parent / "print_matmul_params.mojo"

# safetensors dtype string -> numpy dtype, for passthrough tensors (mirrors
# `convert_bf16_to_fp16.py`'s `_ST_TO_NP`; BF16 has no numpy type and never
# appears in this checkpoint anyway -- the fp16 checkpoint's passthrough
# tensors are F16/I64/etc., never BF16).
_ST_TO_NP = {
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U64": np.uint64,
    "U32": np.uint32,
    "U16": np.uint16,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def _repo_root() -> Path:
    """Walk up from this file to the monorepo root (marked by `MODULE.bazel`).

    `plugins/dragonfly` is itself a bzlmod module with its own
    `MODULE.bazel` (see `plugins/dragonfly/CLAUDE.md`), so the nearest
    match going up isn't the monorepo root -- take the OUTERMOST match
    instead (`parents` is ordered nearest-first).
    """
    candidates = [
        p
        for p in Path(__file__).resolve().parents
        if (p / "MODULE.bazel").is_file()
    ]
    if not candidates:
        raise SystemExit(
            "could not locate monorepo root (no MODULE.bazel found)"
        )
    return candidates[-1]


def resolve_src(src: str) -> Path:
    """Return a local checkpoint dir for `src` (a path or a cached HF repo id)."""
    p = Path(src).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(src, local_files_only=True))


def read_safetensors_header(path: Path) -> dict:
    """Return `path`'s safetensors header (name -> {dtype, shape, ...}).

    Reads only the header (an 8-byte length prefix plus that many bytes of
    JSON) -- never the tensor payload that follows.
    """
    with open(path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header


def load_all_headers(src: Path) -> dict[str, dict]:
    """Merge the per-shard headers of every `*.safetensors` file under `src`."""
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no .safetensors files found in {src}")
    headers: dict[str, dict] = {}
    for shard in shards:
        headers.update(read_safetensors_header(shard))
    return headers


# The compiler's accelerator name for each chip.
_QAIC_ARCH = {"ai100": "aic100", "ai200": "aic200"}


def query_matmul_params(
    triples: list[tuple[int, int, int]],
    chip: str,
) -> dict[tuple[int, int, int], tuple[int, int, int]]:
    """Batch-query `print_matmul_params.mojo` for (K, N, M) -> (MC, KC, NC)
    on `chip`, whose VTCM size the tile sizes depend on.

    Issues exactly ONE `mojo` subprocess for the whole batch (Mojo process
    startup is not free, and this is called once per conversion run across
    every selected tensor's shape).
    """
    repo_root = _repo_root()
    mojo_include = repo_root / "plugins/dragonfly/max/kernels/src"
    qaic_include = repo_root / "plugins/dragonfly/qaic_plugin/mojo"
    sdk_include = repo_root / "plugins/dragonfly/qaic_sdk"
    stdin_text = "".join(f"{k},{n},{m}\n" for k, n, m in triples)
    proc = subprocess.run(
        [
            "mojo",
            f"--target-accelerator=qaic:{_QAIC_ARCH[chip]}",
            "-I",
            str(qaic_include),
            "-I",
            str(sdk_include),
            "-I",
            str(mojo_include),
            str(_MOJO_HELPER),
        ],
        input=stdin_text,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"print_matmul_params.mojo failed (exit {proc.returncode}):\n"
            f"{proc.stderr}"
        )
    results: dict[tuple[int, int, int], tuple[int, int, int]] = {}
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        k, n, m, mc, kc, nc = (int(x) for x in line.split(","))
        results[(k, n, m)] = (mc, kc, nc)
    return results


# ===========================================================================
# MXFP6 (OCP Microscaling FP6) quantization -- verbatim numpy port of
# `bvonhofe/mxfp6`'s scalar reference (`get_scale`, `fp16_to_e2m3`), vectorized
# the same way the rest of this module vectorizes scalar references.
#
# **This replaces an earlier reconstruction that pre-dated access to
# bvonhofe's real source** (an iterative-widening scale search + nearest-
# code table lookup, mirroring this codebase's OWN pre-existing V0/V1/V2
# scalar reference in `test_matmul_mxfp6.mojo`). The two approaches are NOT
# numerically
# equivalent: `get_scale` is the textbook OCP-MX "floor(log2(amax)) - e_max"
# shared-scale rule (can use up to 1 extra bit of scale headroom vs. the old
# minimal-sufficient-scale search), and `fp16_to_e2m3` rounds by direct
# mantissa-bit truncation with round-to-nearest-even, not by nearest-
# neighbor table search (whose tie-break was "round down", not RNE).
#
# `bvonhofe/mxfp6` hardcodes E2M3 throughout -- `E2M3_EXPONENT_WIDTH`/
# `_MANTISSA_WIDTH`/`_EXPONENT_BIAS` are literal constants, no format
# parameter anywhere, and there is no E3M2 support at all in the reference
# source. This module matches that: only E2M3 is supported (E3M2 support was
# removed -- real Gemma4-31B checkpoints only ever use E2M3, and the
# production kernel's chunk-grid decode has no E3M2 implementation either,
# see `matmul_universal_impl_mxfp6.mojo`).
#
# This module produces `codes[N, K]` / `scale_bytes[N, K // MXFP6_BLOCK]`;
# the caller-packed-crouton bit-packing step (`pack_caller_packed_crouton`
# below, in the packaging section) turns those into the final on-disk tensor.
# ===========================================================================

MXFP6_FORMAT_E2M3 = 0  # 2 exponent bits, bias 1, 3 mantissa bits.
MXFP6_BLOCK = 32  # OCP MX block size: 32 K-elements share one E8M0 scale byte.

# bvonhofe's `E2M3_EXPONENT_WIDTH`/`_MANTISSA_WIDTH`/`_EXPONENT_BIAS`.
_MXFP6_EBITS = 2
_MXFP6_MBITS = 3
_MXFP6_BIAS = 1
_MXFP6_MAX_CODE_MAG = 7.5
# 8 (one byte) - 1 (sign) - ebits - mbits == 2 -- bvonhofe's
# `E2M3_PADDING_WIDTH`.
_MXFP6_PADDING_WIDTH = 2

FP16_MIN_VAL_AS_POW_2 = -24  # bvonhofe's `FP16_MIN_VAL_AS_POW_2` (2**-24 is
# the smallest representable FP16 value).
E8M0_EXPONENT_BIAS = 127
# bvonhofe's `MIN_SCALE`: the E8M0 byte `get_scale` returns for `v == 0`, and
# the value this module's own scale-region filler bytes decode to (see the
# packaging section) -- NOT the same as the (unrelated) filler byte 127 used
# for pure-padding scale slots; 103 only ever arises from a genuine zero
# element in the source weight, filler slots use 127 (`2**0 == 1.0`).
MXFP6_MIN_SCALE_BYTE = np.uint8(FP16_MIN_VAL_AS_POW_2 + E8M0_EXPONENT_BIAS)


def _mxfp6_max_exponent() -> int:
    """bvonhofe's `E2M3_MAX_EXPONENT`: floor(log2(max representable code
    magnitude)) == `(1 << ebits) - 1 - bias` -- checked directly against
    `_MXFP6_MAX_CODE_MAG` (3-1=2 matches floor(log2(7.5))==2), not merely
    assumed."""
    return (1 << _MXFP6_EBITS) - 1 - _MXFP6_BIAS


def mxfp6_format_name() -> str:
    return "E2M3"


def _mxfp6_decode_table() -> np.ndarray:
    """64-entry E2M3 code -> value decode table, float64.

    Vectorized port of `_mxfp6_ref_decode6` (test_matmul_mxfp6.mojo:372-391).
    Codes 0-31 are sign=0 (positive, strictly increasing magnitude with code
    index -- verified below); codes 32-63 mirror them with sign=1.
    """
    ebits, mbits, bias = _MXFP6_EBITS, _MXFP6_MBITS, _MXFP6_BIAS
    codes = np.arange(64, dtype=np.int64)
    sign = np.where((codes >> 5) & 1 == 1, -1.0, 1.0)
    e = (codes >> mbits) & ((1 << ebits) - 1)
    m = codes & ((1 << mbits) - 1)
    subnormal = (
        sign * (m.astype(np.float64) / (1 << mbits)) * (2.0 ** (1 - bias))
    )
    normal = (
        sign
        * (1.0 + m.astype(np.float64) / (1 << mbits))
        * (2.0 ** (e.astype(np.float64) - bias))
    )
    return np.where(e == 0, subnormal, normal)


def _bvonhofe_get_scale_scalar(v: float) -> int:
    """Literal scalar transcription of bvonhofe's `get_scale`
    (mxfp6.mojo:81-105) -- used only to cross-check the vectorized
    `_mxfp6_get_scale_bytes` below, never on real checkpoint data."""
    v16 = np.float16(v)
    if v16 == np.float16(0.0):
        return int(MXFP6_MIN_SCALE_BYTE)
    bits = int(v16.view(np.uint16))
    exp_biased = (bits >> 10) & 0x1F
    exp_unbiased = exp_biased - 15  # FP16 exponent bias.
    max_exponent = _mxfp6_max_exponent()
    exp_adjusted = max(exp_unbiased - max_exponent + 1, FP16_MIN_VAL_AS_POW_2)
    exp_e8m0 = exp_adjusted + E8M0_EXPONENT_BIAS
    return exp_e8m0 & 0xFF


def _mxfp6_get_scale_bytes(v_fp16: np.ndarray) -> np.ndarray:
    """Vectorized bvonhofe `get_scale`, applied ELEMENT-WISE (bvonhofe
    computes one E8M0 byte per element; a block's shared scale is the MAX of
    its elements' individual scales -- see `_mxfp6_block_scale_bytes`,
    bvonhofe's `find_interleaved_scales`)."""
    v16 = v_fp16.astype(np.float16)
    bits = v16.view(np.uint16).astype(np.int64)
    exp_biased = (bits >> 10) & 0x1F
    exp_unbiased = exp_biased - 15
    max_exponent = _mxfp6_max_exponent()
    exp_adjusted = np.maximum(
        exp_unbiased - max_exponent + 1, FP16_MIN_VAL_AS_POW_2
    )
    exp_e8m0 = (exp_adjusted + E8M0_EXPONENT_BIAS).astype(np.uint8)
    return np.where(v16 == np.float16(0.0), MXFP6_MIN_SCALE_BYTE, exp_e8m0)


def _mxfp6_block_scale_bytes(v_fp16: np.ndarray) -> np.ndarray:
    """Per-`MXFP6_BLOCK`-element-block E8M0 scale: MAX of each element's OWN
    `get_scale` byte (bvonhofe's `find_interleaved_scales`:
    `if scale > scales[scale_idx]: scales[scale_idx] = scale`, taken over
    every element sharing a block) -- valid as a plain unsigned-byte max
    because E8M0 magnitude is monotonic in the byte value, no decode needed
    to compare (bvonhofe's own comment: E8M0 can't be `>`-compared directly
    as a float, so it compares the bitcast uint8).

    Args:
        v_fp16: `[..., K]` (last axis a whole number of `MXFP6_BLOCK`-sized
            blocks).
    """
    per_elem = _mxfp6_get_scale_bytes(v_fp16)
    *lead, K = per_elem.shape
    return per_elem.reshape(*lead, K // MXFP6_BLOCK, MXFP6_BLOCK).max(axis=-1)


def _bvonhofe_fp16_to_e2m3_scalar(v: float, scale_byte: int) -> int:
    """Literal scalar transcription of bvonhofe's `fp16_to_e2m3`
    (mxfp6.mojo:108-167) -- used only to cross-check the vectorized
    `_mxfp6_fp16_to_e2m3_padded` below. Returns the PADDED byte (bits[7:2] =
    the 6-bit code, bits[1:0] = 0, bvonhofe's own on-wire convention)."""
    ebits, mbits, bias = _MXFP6_EBITS, _MXFP6_MBITS, _MXFP6_BIAS
    padding = _MXFP6_PADDING_WIDTH
    scale_val = 2.0 ** (int(scale_byte) - E8M0_EXPONENT_BIAS)
    scaled_v = np.float32(np.float32(v) / np.float32(scale_val))
    bits = int(scaled_v.view(np.uint32))
    s = (bits >> 31) & 1
    e = ((bits >> 23) & 0xFF) - 127 + bias
    m = bits & 0x7FFFFF

    if e <= 0:
        m |= 1 << 23
        m >>= min(-e + 1, 31)
        e = 0

    round_bit = 23 - mbits - 1
    round_bits = 1 << round_bit
    if (m & (1 << (round_bit + 1))) == 0:
        round_bits -= 1
    m += round_bits

    e += m >> 23

    m >>= 23 - mbits - padding
    m &= ((1 << mbits) - 1) << padding

    max_exp = (1 << ebits) - 1
    if e > max_exp:
        e = (1 << ebits) - 1
        m = ((1 << mbits) - 1) << padding

    code = 0
    code |= s << (ebits + mbits + padding)
    code |= e << (mbits + padding)
    code |= m
    return code & 0xFF


def _mxfp6_fp16_to_e2m3_padded(
    v_fp16: np.ndarray, scale_bytes_full: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bvonhofe `fp16_to_e2m3`, bit-for-bit (round-to-nearest-
    even, subnormal handling, saturation).

    Args:
        v_fp16: `[N, K]` source values.
        scale_bytes_full: `[N, K]` E8M0 scale byte, ALREADY broadcast to one
            per element (repeated across each element's own block).

    Returns:
        `(padded, saturated)`: `padded` is the PADDED byte (bits[7:2] = the
        6-bit code, bits[1:0] = 0, bvonhofe's own on-wire convention --
        `>> _MXFP6_PADDING_WIDTH` recovers this module's plain 6-bit
        `codes`); `saturated` is a bool array, true where the pre-clamp
        exponent exceeded E2M3's max (genuinely clipped, matching the old
        `num_saturated` diagnostic).
    """
    ebits, mbits, bias = _MXFP6_EBITS, _MXFP6_MBITS, _MXFP6_BIAS
    padding = _MXFP6_PADDING_WIDTH

    scale_val = np.exp2(
        (scale_bytes_full.astype(np.int64) - E8M0_EXPONENT_BIAS).astype(
            np.float32
        )
    )
    scaled_v = v_fp16.astype(np.float32) / scale_val.astype(np.float32)
    bits = scaled_v.view(np.uint32).astype(np.int64)
    s = (bits >> 31) & 1
    e = ((bits >> 23) & 0xFF) - 127 + bias
    m = bits & 0x7FFFFF

    subnormal = e <= 0
    shift = np.clip(-e + 1, 1, 31)
    m_sub = (m | (1 << 23)) >> shift
    m = np.where(subnormal, m_sub, m)
    e = np.where(subnormal, 0, e)

    round_bit = 23 - mbits - 1
    bit_above = (m & (1 << (round_bit + 1))) == 0
    round_bits = np.where(bit_above, (1 << round_bit) - 1, 1 << round_bit)
    m = m + round_bits

    e = e + (m >> 23)

    m = m >> (23 - mbits - padding)
    m = m & (((1 << mbits) - 1) << padding)

    max_exp = (1 << ebits) - 1
    saturated = e > max_exp
    e = np.where(saturated, max_exp, e)
    m = np.where(saturated, ((1 << mbits) - 1) << padding, m)

    code = (s << (ebits + mbits + padding)) | (e << (mbits + padding)) | m
    return code.astype(np.uint8), saturated


def _verify_bvonhofe_quantize_matches_scalar_reference() -> None:
    """Belt-and-suspenders check, run once at the start of every invocation:
    confirms the vectorized `_mxfp6_get_scale_bytes`/`_mxfp6_fp16_to_e2m3_padded`
    are bit-for-bit identical to the literal `_bvonhofe_get_scale_scalar`/
    `_bvonhofe_fp16_to_e2m3_scalar` scalar transcriptions of bvonhofe's real
    source, across random values AND adversarial cases (exact zero, subnormal-
    boundary, saturation-boundary). Raises loudly on any mismatch -- this is
    the correctness anchor the whole quantizer rests on.
    """
    rng = np.random.default_rng(0xB0B0FFE6)
    max_code_mag = _MXFP6_MAX_CODE_MAG
    random_vals = rng.uniform(-8.0, 8.0, size=4000).astype(np.float16)
    boundary_vals = np.array(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            max_code_mag,
            -max_code_mag,
            max_code_mag * 1.5,
            -max_code_mag * 1.5,
            2.0**-20,
            -(2.0**-20),
        ],
        dtype=np.float16,
    )
    vals = np.concatenate([random_vals, boundary_vals])

    scale_scalar = np.array(
        [_bvonhofe_get_scale_scalar(float(v)) for v in vals],
        dtype=np.uint8,
    )
    scale_vec = _mxfp6_get_scale_bytes(vals)
    if not np.array_equal(scale_scalar, scale_vec):
        bad = np.nonzero(scale_scalar != scale_vec)[0][:5]
        raise AssertionError(
            "get_scale vectorized/scalar mismatch: "
            + ", ".join(
                f"v={vals[i]!r} scalar={scale_scalar[i]} vec={scale_vec[i]}"
                for i in bad
            )
        )

    rand_scale_bytes = rng.integers(
        90, 140, size=vals.shape, dtype=np.int64
    ).astype(np.uint8)
    code_scalar = np.array(
        [
            _bvonhofe_fp16_to_e2m3_scalar(float(v), int(sb))
            for v, sb in zip(vals, rand_scale_bytes, strict=False)
        ],
        dtype=np.uint8,
    )
    code_vec, _ = _mxfp6_fp16_to_e2m3_padded(vals, rand_scale_bytes)
    if not np.array_equal(code_scalar, code_vec):
        bad = np.nonzero(code_scalar != code_vec)[0][:5]
        raise AssertionError(
            "fp16_to_e2m3 vectorized/scalar mismatch: "
            + ", ".join(
                f"v={vals[i]!r} scale_byte={rand_scale_bytes[i]} "
                f"scalar={code_scalar[i]} vec={code_vec[i]}"
                for i in bad
            )
        )
    print(
        "self-check: vectorized get_scale/fp16_to_e2m3 agree bit-for-bit "
        "with a literal scalar transcription of bvonhofe's real source "
        "(random + boundary values)"
    )


def mxfp6_quantize_block(
    raw: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """Vectorized numpy port of bvonhofe's `find_interleaved_scales` +
    `process_elements` (mxfp6.mojo:213-303) -- per-block E8M0 scale
    derivation (MAX of each element's own `get_scale`) + per-element
    `fp16_to_e2m3` quantization -- stopping before `pack_mxfp6_elements`'s
    bit-pack (see `pack_caller_packed_crouton` in the packaging section).

    Args:
        raw: `[N, K]` array of logical (pre-quantization) values, cast to
            genuine FP16 internally (bvonhofe's `get_scale` reads the FP16
            BIT PATTERN of each value, so this is not merely a precision
            nicety -- the algorithm requires real FP16 inputs). `K` must be
            a multiple of `MXFP6_BLOCK`.

    Returns:
        `(codes, scale_bytes, num_saturated, max_abs)`:

        - `codes`: `[N, K]` uint8, one 6-bit code per element (top 2 bits
          always 0; this is the padded byte `>> _MXFP6_PADDING_WIDTH`).
        - `scale_bytes`: `[N, K // MXFP6_BLOCK]` uint8 E8M0 scale bytes
          (`scale = 2 ** (byte - 127)`).
        - `num_saturated`: count of elements whose true (post-scale)
          magnitude exceeded E2M3's max representable code magnitude --
          genuinely clipped, not merely quantization-rounded.
        - `max_abs`: `[N, K // MXFP6_BLOCK]` float64, each block's own max
          absolute source value -- diagnostic only (see
          `validate_tensor_roundtrip`), not part of the quantizer itself.
    """
    N, K = raw.shape
    if K % MXFP6_BLOCK != 0:
        raise ValueError(
            f"K={K} is not a multiple of MXFP6_BLOCK={MXFP6_BLOCK}"
        )
    num_blocks = K // MXFP6_BLOCK

    v_fp16 = raw.astype(np.float16)
    max_abs = (
        np.abs(raw.astype(np.float64))
        .reshape(N, num_blocks, MXFP6_BLOCK)
        .max(axis=2)
    )

    block_scale_bytes = _mxfp6_block_scale_bytes(v_fp16)  # [N, num_blocks]
    scale_bytes_full = np.repeat(
        block_scale_bytes, MXFP6_BLOCK, axis=1
    )  # [N, K]

    padded, saturated = _mxfp6_fp16_to_e2m3_padded(v_fp16, scale_bytes_full)
    codes = (padded >> _MXFP6_PADDING_WIDTH).astype(np.uint8)
    num_saturated = int(np.count_nonzero(saturated))

    return codes, block_scale_bytes, num_saturated, max_abs


def mxfp6_dequantize(
    codes: np.ndarray,
    scale_bytes: np.ndarray,
) -> np.ndarray:
    """Inverse of `mxfp6_quantize_block`: `value = table[code] * 2 **
    (scale_byte - 127)`, ported from the dequant side of the Mojo reference
    (`b_dequant[...] = _mxfp6_ref_decode6(best_code, format) * scale_val`,
    test_matmul_mxfp6.mojo:509-511).
    """
    table = _mxfp6_decode_table()
    values = table[codes.astype(np.int64)]  # [N, K]
    scale_exp = scale_bytes.astype(np.int64) - 127
    scale_val = np.exp2(scale_exp.astype(np.float64))  # [N, num_blocks]
    scale_val_full = np.repeat(scale_val, MXFP6_BLOCK, axis=1)
    return values * scale_val_full


def _mxfp6_block_relative_error_bound() -> float:
    """Worst-case per-element round-trip error, as a FRACTION OF THE BLOCK'S
    OWN MAX MAGNITUDE -- RE-DERIVED for bvonhofe's real `get_scale` rule
    (this is NOT the same bound as the superseded iterative-search
    quantizer's derivation, which this function used to compute: that bound
    (1/15) relied on the OLD scale search's "smallest sufficient scale"
    invariant, which `get_scale` does not have -- see this module's MXFP6
    quantization section docstring).

    `get_scale` is the standard OCP-MX shared-scale rule: for the block's
    own max-magnitude element, `Efloor = floor(log2(block_max_abs))` and
    `scale_val = 2**(Efloor - max_exponent + 1)` (the "+1" is deliberate
    headroom -- it means `block_max_abs / scale_val` lands in
    `[2**(max_exponent-1), 2**max_exponent)`, i.e. ONE exponent bucket BELOW
    E2M3's top bucket, never AT it; the top bucket is unreachable by
    construction). Within that (`max_exponent - 1`) bucket, the code grid's
    step is `2**(max_exponent - 1 - mbits)` (in scaled units); the largest
    round-to-nearest error is half that step:

        worst_abs_error = 2**(max_exponent - mbits - 2) * scale_val
                         = 2**(max_exponent - mbits - 2) * 2**(Efloor - max_exponent + 1)
                         = 2**(Efloor - mbits - 1)

    Dividing by `block_max_abs >= 2**Efloor` (the smallest value consistent
    with that `Efloor`, i.e. the worst case for a RELATIVE bound) gives a
    bound independent of `Efloor` (hence of `block_max_abs`/`scale_val`
    altogether) -- a fixed constant:

        block_rel_err <= 2**(Efloor - mbits - 1) / 2**Efloor = 2**(-mbits - 1)

    E2M3 (mbits=3): 2**-4 = 0.0625.

    This is a genuinely different numeric bound than the superseded
    quantizer's (1/15 ~ 0.0667), since it is not the same formula, just a
    similarly-shaped one. Verified empirically (never violated, approached
    but not reached, e.g. 0.0588/0.0625 measured over 20k random blocks)
    across thousands of random per-block magnitude/scale combinations during
    this task's own testing; see the report for the measured
    max_block_rel_err on real Gemma4-31B tensors.
    """
    return 2.0 ** (-_MXFP6_MBITS - 1)


def validate_tensor_roundtrip(name: str, weight_fp16: np.ndarray) -> dict:
    """Quantize `weight_fp16` ([N, K], any float dtype) to MXFP6 and back,
    and report per-tensor round-trip error against the original values.

    The pass/fail gate is `max_block_rel_err` (each element's absolute error
    divided by ITS OWN BLOCK's max magnitude, i.e. "how much of this block's
    representable dynamic range did the rounding error consume") against
    `_mxfp6_block_relative_error_bound` -- NOT `max_rel_err` (each element's
    error divided by its OWN value), which is reported for visibility only:
    an element sharing a block with a much larger element can legitimately
    round to exactly 0, making per-element relative error saturate to 1.0
    regardless of quantizer correctness -- a real property of shared-scale
    block quantization, not a usable gate.
    """
    N, K = weight_fp16.shape
    if K % MXFP6_BLOCK != 0:
        raise ValueError(
            f"{name}: K={K} not a multiple of MXFP6_BLOCK={MXFP6_BLOCK}"
        )
    raw = weight_fp16.astype(np.float64)
    codes, scale_bytes, num_saturated, max_abs = mxfp6_quantize_block(raw)
    dequant = mxfp6_dequantize(codes, scale_bytes)
    err = np.abs(dequant - raw)
    max_abs_err = float(err.max()) if err.size else 0.0
    mean_abs_err = float(err.mean()) if err.size else 0.0
    nz = raw != 0.0
    max_rel_err = float((err[nz] / np.abs(raw[nz])).max()) if nz.any() else 0.0

    block_max_full = np.repeat(max_abs, MXFP6_BLOCK, axis=1)  # [N, K]
    block_rel_err = np.where(block_max_full > 0.0, err / block_max_full, 0.0)
    max_block_rel_err = (
        float(block_rel_err.max()) if block_rel_err.size else 0.0
    )
    bound = _mxfp6_block_relative_error_bound()

    return {
        "name": name,
        "shape": (N, K),
        "max_abs_err": max_abs_err,
        "mean_abs_err": mean_abs_err,
        "max_rel_err": max_rel_err,
        "max_block_rel_err": max_block_rel_err,
        "block_rel_err_bound": bound,
        "num_saturated": num_saturated,
        "passed": max_block_rel_err <= bound,
    }


# ===========================================================================
# Output checkpoint packaging: naming + metadata convention.
#
# There is still no separate scale tensor: `matmul.mxfp6`'s registration
# (`registrations.mojo`) declares `b_scale` as a required INPUT (the QAIC
# JIT buffer map needs a real registered buffer for every device pointer
# arg) but documents it as unused in this mode ("the format embeds its
# scale bytes in `b` itself") and skips all shape validation on it. This
# script emits exactly ONE packed tensor per selected weight and writes NO
# `b_scale` tensor to the checkpoint at all; the graph builder
# (`gemma4/layers/mxfp6_linear.py`, `mxfp6_matmul`) constructs that
# placeholder itself at graph-build time (a `[1, 1]` uint8 constant), not
# loaded from this checkpoint.
#
# **Layout version "5": chunk-grid, TILE-based, adopted from
# `bvonhofe/mxfp6` verbatim -- supersedes layout version "4" (also
# "chunk-grid", but WRONG: a reconstruction made without access to
# bvonhofe's real source, that grouped a chunk as 4096 elements of a
# SINGLE row. Reading the real source shows a chunk is 4096 elements of
# ONE 32-ROW TILE (128 native K-elements x all 32 rows).** This format
# therefore DOES re-impose an
# `N`-alignment convention (rows are padded up to a whole number of 32-row
# tiles, matching bvonhofe's own `N_D32` tiling), unlike superseded v4's
# claim that per-row chunks needed no such alignment.
#
# One chunk = 3200 bytes = 128 raw E8M0 scale bytes (one per native 32-wide
# K-block covered by the chunk, `MXFP6_TILE_ROWS` rows x `MXFP6_CHUNK_K_BLOCKS`
# blocks = 128) + 3072 packed-6-bit-code bytes (8 packs of 512 elements, each
# pack 3 contiguous 128-byte/64-lane `uint16` arrays -- v0/v1/v2 in
# structure-of-arrays order, so all of a pack's v0's load as one plain
# contiguous vector read, no gather). A chunk covers 128 native K-elements
# (`MXFP6_CHUNK_K_ELEMENTS`, 4 native 32-wide blocks) of ALL 32 rows in its
# tile, not 4096 K-elements of one row. `K % 128 != 0` would make a tile's
# last chunk a **partial chunk** -- every chunk slot is still a fixed 3200
# bytes, with elements/blocks past the real `K` written as harmless filler
# (code 0, scale byte 127); note this never triggers for any real
# Gemma4-31B dense-matmul shape (every real K is an exact multiple of 128 --
# verified against the real checkpoint's `config.json`), so this is a
# defensive general-case path, not something exercised by production data.
# Similarly `N % 32 != 0` would make the LAST TILE ragged (rows past the
# real `N` are filler); also never triggers for any real Gemma4-31B shape
# (every real `N` is a multiple of 32).
#
# Scale storage reverts to raw E8M0 (on-device decode) -- see this module's
# docstring for why this is a deliberate reversion of the earlier
# pre-decoded-FP16 fix, not an oversight.
# ===========================================================================

# Per-selected-tensor output name: `{orig_name minus ".weight"}` plus this
# suffix. dtype uint16 (raw bytes reinterpreted 2-at-a-time, native/
# little-endian -- matches this format's existing "never explicitly
# byte-swap" convention). Shape `[ceildiv(N, MXFP6_TILE_ROWS),
# get_compressed_k_d32_size(K) // 2]`: one output row per 32-INPUT-ROW TILE
# (chunks are per-tile, not per single row) -- see
# `pack_caller_packed_crouton`'s docstring for the exact byte contract this
# must satisfy (`matmul.mxfp6`'s byte-size check, `registrations.mojo`).
MXFP6_CROUTON_TENSOR_SUFFIX = ".mxfp6_caller_packed_crouton"

# `model.safetensors.index.json` top-level `"metadata"` keys marking a
# checkpoint as packed in *this* (caller-packed-crouton) format. safetensors
# metadata values must be strings.
MXFP6_CROUTON_METADATA_PACKED_KEY = "mxfp6_crouton_packed"
MXFP6_CROUTON_METADATA_LAYOUT_VERSION_KEY = "mxfp6_crouton_layout_version"
MXFP6_CROUTON_METADATA_FORMAT_KEY = "mxfp6_crouton_format"
MXFP6_CROUTON_METADATA_BLOCK_SIZE_KEY = "mxfp6_crouton_block_size"
# Documents, for a future loader, that this checkpoint has NO separate scale
# tensor (see the packaging note above) -- the scale bytes live inside the
# packed tensor itself, at each chunk's own byte offset 0.
MXFP6_CROUTON_METADATA_SCALE_EMBEDDED_KEY = "mxfp6_crouton_scale_embedded"
# Documents HOW the embedded scale is stored: "e8m0" (raw byte, decoded
# on-device) as of layout version 4+, vs. "fp16" (pre-decoded offline) in the
# superseded version 3 tile format.
MXFP6_CROUTON_METADATA_SCALE_DTYPE_KEY = "mxfp6_crouton_scale_dtype"
# Chunk-grid-only metadata (absent from v2/v3 tile-grid checkpoints), so a
# downstream reader can tell the two families apart without hardcoding the
# version-string mapping. `mxfp6_crouton_tile_rows` is new in v5 (absent from
# v4, which had no notion of a row-tile at all).
MXFP6_CROUTON_METADATA_CHUNK_ELEMENTS_KEY = "mxfp6_crouton_chunk_elements"
MXFP6_CROUTON_METADATA_CHUNK_BYTES_KEY = "mxfp6_crouton_chunk_bytes"
MXFP6_CROUTON_METADATA_TILE_ROWS_KEY = "mxfp6_crouton_tile_rows"
# Whether this checkpoint contains any MoE stacked-expert-tensor packing
# (Gemma4-26B-A4B) in addition to (or instead of) dense per-layer weights.
# When "true", `mxfp6_crouton_moe_num_experts` gives the per-checkpoint
# expert count; a downstream reader still identifies which INDIVIDUAL
# tensors are MoE-packed vs. dense from the tensor name itself
# (`.experts.gate_up_proj`/`.experts.down_proj` vs. a dense weight name),
# not from this checkpoint-wide metadata.
MXFP6_CROUTON_METADATA_MOE_PACKED_KEY = "mxfp6_crouton_moe_packed"
MXFP6_CROUTON_METADATA_MOE_NUM_EXPERTS_KEY = "mxfp6_crouton_moe_num_experts"
# "1": the earlier 4-tensor design (never actually shipped). "2": 1 combined
# tensor/weight, 32x32-native-tile grid, 800 bytes/tile, raw E8M0 scale
# bytes. "3": same tile grid, scale region pre-decoded to FP16 offline (832
# bytes/tile). "4": a chunk-grid reconstruction made WITHOUT access to
# bvonhofe's real source -- grouped a chunk as 4096 elements of a single
# row; superseded, never correct, never shipped. "5" (current): chunk grid
# verbatim from `bvonhofe/mxfp6`'s real source -- 3200 bytes/chunk, but a
# chunk is 128 K-elements of a full 32-row TILE, not 4096 K-elements of one
# row; raw E8M0 scale bytes (same as v4, still on-device decode).
MXFP6_CROUTON_LAYOUT_VERSION = "5"


def crouton_output_tensor_name(orig_name: str) -> str:
    """Map a selected tensor's original name to its single packed-tensor
    output name. Dense per-layer weights end in `.weight` (stripped before
    appending the suffix); MoE stacked expert tensors
    (`experts.gate_up_proj`/`experts.down_proj`) have no such suffix and are
    used as-is -- both are unambiguous since neither name family ends in the
    packed-tensor suffix itself."""
    orig_name = orig_name.removesuffix(".weight")
    return orig_name + MXFP6_CROUTON_TENSOR_SUFFIX


def crouton_index_metadata(
    moe_num_experts: int | None = None,
) -> dict[str, str]:
    """Args:
    moe_num_experts: number of experts covered by this checkpoint's MoE
        stacked tensors (all such tensors share one checkpoint-wide expert
        count), or `None` if the checkpoint has no MoE-packed tensors at
        all (the Gemma4-31B dense-only case).
    """
    metadata = {
        MXFP6_CROUTON_METADATA_PACKED_KEY: "true",
        MXFP6_CROUTON_METADATA_LAYOUT_VERSION_KEY: MXFP6_CROUTON_LAYOUT_VERSION,
        MXFP6_CROUTON_METADATA_FORMAT_KEY: mxfp6_format_name(),
        MXFP6_CROUTON_METADATA_BLOCK_SIZE_KEY: str(MXFP6_BLOCK),
        MXFP6_CROUTON_METADATA_SCALE_EMBEDDED_KEY: "true",
        MXFP6_CROUTON_METADATA_SCALE_DTYPE_KEY: "e8m0",
        MXFP6_CROUTON_METADATA_CHUNK_ELEMENTS_KEY: str(MXFP6_CHUNK_ELEMENTS),
        MXFP6_CROUTON_METADATA_CHUNK_BYTES_KEY: str(MXFP6_CHUNK_BYTES),
        MXFP6_CROUTON_METADATA_TILE_ROWS_KEY: str(MXFP6_TILE_ROWS),
        MXFP6_CROUTON_METADATA_MOE_PACKED_KEY: (
            "true" if moe_num_experts is not None else "false"
        ),
    }
    if moe_num_experts is not None:
        metadata[MXFP6_CROUTON_METADATA_MOE_NUM_EXPERTS_KEY] = str(
            moe_num_experts
        )
    return metadata


# ===========================================================================
# Chunk-grid geometry, ported from bvonhofe's `get_num_scales_per_k_d32`/
# `get_compressed_k_d32_size`/`get_compressed_tensor_size`. Every chunk --
# including a ragged last one -- occupies a fixed `MXFP6_CHUNK_BYTES`; a K-tail that
# doesn't fill a whole chunk still claims one full chunk slot (`ceildiv`),
# with its unused tail written as filler (see `pack_caller_packed_crouton`).
# ===========================================================================

MXFP6_TILE_ROWS = 32  # bvonhofe's "D32 weights" N-tile granularity (its own
# `MXFP6_BLOCK_SIZE` reused for N -- bvonhofe's "happy coincidence" comment).
MXFP6_CHUNK_K_ELEMENTS = 128  # native K-elements a chunk covers (4 native
# 32-wide blocks) -- NOT the chunk's total element count (see below).
MXFP6_CHUNK_K_BLOCKS = MXFP6_CHUNK_K_ELEMENTS // MXFP6_BLOCK  # 4.
MXFP6_CHUNK_ELEMENTS = (
    MXFP6_CHUNK_K_ELEMENTS * MXFP6_TILE_ROWS
)  # 4096 (bvonhofe's MXFP6_NUM_ELEMENTS_PER_CHUNK) -- ALL 32 rows x 128 K,
# not 4096 K-elements of one row (the superseded v4 reconstruction's error).
MXFP6_CHUNK_SCALE_BYTES = (
    MXFP6_TILE_ROWS * MXFP6_CHUNK_K_BLOCKS
)  # 128 (bvonhofe's MXFP6_NUM_SCALES_PER_CHUNK == HVX_VECTOR_SIZE).
MXFP6_CHUNK_CODE_BYTES = MXFP6_CHUNK_ELEMENTS * 6 // 8  # 3072.
MXFP6_CHUNK_BYTES = MXFP6_CHUNK_SCALE_BYTES + MXFP6_CHUNK_CODE_BYTES  # 3200.
MXFP6_PACK_ELEMENTS = 512  # bvonhofe's per-pack element count.
MXFP6_PACKS_PER_CHUNK = MXFP6_CHUNK_ELEMENTS // MXFP6_PACK_ELEMENTS  # 8.
MXFP6_SLOTS_PER_PACK = 8  # _mxfp6_pack_group's fixed group width (8 codes).
MXFP6_LANES_PER_PACK = MXFP6_PACK_ELEMENTS // MXFP6_SLOTS_PER_PACK  # 64.
# Filler values for the unused tail of a partial chunk/tile -- never read by
# a correct consumer, chosen only to be harmless/always-decodable rather
# than raise or emit NaN. Note `MXFP6_CHUNK_FILLER_SCALE_BYTE` (127, "2**0
# == 1.0") is a PURE-PADDING marker, distinct from `MXFP6_MIN_SCALE_BYTE`
# (103, bvonhofe's own `get_scale(0)` result for a genuine zero-valued
# element) -- both are harmless/never read, but they mean different things.
MXFP6_CHUNK_FILLER_CODE = 0
MXFP6_CHUNK_FILLER_SCALE_BYTE = 127  # decodes to 2**0 == 1.0.


def mxfp6_num_tiles(N: int) -> int:
    """`ceildiv(N, MXFP6_TILE_ROWS)` -- bvonhofe's `N_D32`. A ragged last
    tile (`N % MXFP6_TILE_ROWS != 0`; never true for any real Gemma4-31B
    shape, verified against the checkpoint's `config.json`) still claims one
    whole tile, its unused rows filler."""
    return -(-N // MXFP6_TILE_ROWS)


def mxfp6_chunks_per_tile(K: int) -> int:
    """`ceildiv(K, MXFP6_CHUNK_K_ELEMENTS)` -- chunks needed for one 32-row
    tile's full `K` extent. A ragged tail (`K % MXFP6_CHUNK_K_ELEMENTS != 0`;
    never true for any real Gemma4-31B shape, verified against the
    checkpoint's `config.json`) still claims one whole chunk."""
    return -(-K // MXFP6_CHUNK_K_ELEMENTS)


def get_compressed_k_d32_size(K: int) -> int:
    """Byte count for one 32-row tile's full `K` extent (bvonhofe's
    `get_compressed_k_d32_size`, using this module's fixed-stride-per-chunk
    simplification -- see `pack_caller_packed_crouton`'s docstring)."""
    return mxfp6_chunks_per_tile(K) * MXFP6_CHUNK_BYTES


def get_compressed_tensor_size(N: int, K: int) -> int:
    """Total on-disk byte count for an `[N, K]` weight (bvonhofe's
    `get_compressed_tensor_size`)."""
    return mxfp6_num_tiles(N) * get_compressed_k_d32_size(K)


def packed_crouton_shape(N: int, K: int) -> tuple[int, int]:
    """`uint16` shape `pack_caller_packed_crouton` returns for an `[N, K]`
    weight: ONE OUTPUT ROW PER 32-INPUT-ROW TILE (chunks are per-tile, not
    per single row -- see the module docstring above), `
    get_compressed_k_d32_size(K) // 2` `uint16` columns."""
    return (mxfp6_num_tiles(N), get_compressed_k_d32_size(K) // 2)


def pack_caller_packed_crouton(
    codes: np.ndarray, scale_bytes: np.ndarray
) -> np.ndarray:
    """Vectorized numpy port of bvonhofe's `compress_slice`'s chunking loop
    + `pack_mxfp6_elements` bit-pack (mxfp6.mojo:306-535), verbatim (see the
    module docstring above for the discrepancy this corrects vs. the
    superseded layout-version-4 reconstruction). Cross-checked byte-for-byte
    against a self-contained Mojo transcription,
    `scratch_mxfp6_caller_packed_crossvalidate.mojo`, and against this
    module's own `_verify_pack_caller_packed_crouton_roundtrip` self-check.

    **Grouping unit is a 32-row TILE, not a single row.** One chunk covers
    `MXFP6_CHUNK_K_ELEMENTS` (128) native K-elements of ALL 32 rows in its
    tile (4096 elements total, bvonhofe's `MXFP6_NUM_ELEMENTS_PER_CHUNK`),
    NOT 4096 K-elements of a single row.

    Byte layout, per chunk `(t, ci)` (`t` = tile index, `ci` = chunk index
    within the tile; `chunk_base_k = ci * MXFP6_CHUNK_K_ELEMENTS`):

        chunk_bytes[0:128]    = 128 raw E8M0 scale bytes: for native K-block
                                 `g_local` in `[0, MXFP6_CHUNK_K_BLOCKS)` (4),
                                 for row `r` in `[0, MXFP6_TILE_ROWS)` (32),
                                 byte at `32*g_local + r` = the scale for
                                 block `(row=r, k_block=4*ci+g_local)`.
                                 bvonhofe's `find_interleaved_scales`
                                 `scale_idx = n + align_down(k, 32)` -- this
                                 IS the natural (row, block) pairing, just
                                 stored block-major/row-minor, not row-major.
        chunk_bytes[128:3200] = 3072 packed-code bytes: 8 packs of 384 bytes
                                 each (`pack_base(p) = 128 + p * 384`), every
                                 pack holding 3 contiguous 128-byte/64-lane
                                 `uint16` arrays (v0-array, v1-array,
                                 v2-array, structure-of-arrays). Pack `p`
                                 covers native K in
                                 `[chunk_base_k + 16*p, chunk_base_k + 16*p +
                                 16)` (16 consecutive native K values) of ALL
                                 32 rows. Within a pack, slot `s` (0..7)
                                 selects one of 8 "K-pairs" (native K =
                                 `chunk_base_k + 16*p + 2*s + k2`, `k2` in
                                 {0,1}); lane `l` (0..63) = `2*row + k2`.
                                 `(v0, v1, v2) = _mxfp6_pack_group(codes at
                                 slots 0..7, this lane)` -- the SAME bit
                                 formula this codebase already validated
                                 (confirmed, by direct derivation from
                                 bvonhofe's `pack_mxfp6_elements`, to be
                                 bit-for-bit identical -- only the GROUPING
                                 differs from what a prior reconstruction
                                 assumed: bvonhofe groups 8 elements strided
                                 64 apart within a 512-element pack, not 8
                                 CONSECUTIVE elements).

    A tile's last chunk is **partial** whenever `K % MXFP6_CHUNK_K_ELEMENTS
    != 0`, and the last tile is partial whenever `N % MXFP6_TILE_ROWS != 0`
    (neither ever true for a real Gemma4-31B shape): unlike bvonhofe's own
    `compress_slice` (which writes a SHORTER-than-3200-byte code region for
    a ragged last chunk, while still padding the SCALE region to 128 bytes
    -- an asymmetry that would break uniform chunk-stride addressing), this
    port uses UNIFORM padding: every chunk slot is a fixed `MXFP6_CHUNK_BYTES`
    and every tile has exactly `MXFP6_TILE_ROWS` rows, with anything past the
    real `(N, K)` written as harmless filler (`MXFP6_CHUNK_FILLER_CODE`/
    `MXFP6_CHUNK_FILLER_SCALE_BYTE`) that a correct consumer never reads.
    This is a deliberate, documented simplification (matching the ORIGINAL
    FORMAT_SPEC's uniform-stride philosophy) verified to never trigger for
    any real Gemma4-31B shape -- see the module docstring above.

    Tile/chunk grid, row-major-by-chunk: `chunk_offset(t, ci) = t *
    get_compressed_k_d32_size(K) + ci * MXFP6_CHUNK_BYTES`.

    Args:
        codes: `[N, K]` uint8, one 6-bit MXFP6 code per element (as returned
            by `mxfp6_quantize_block`). `K` must be a multiple of
            `MXFP6_BLOCK` (this quantizer's unconditional precondition).
        scale_bytes: `[N, K // MXFP6_BLOCK]` uint8 E8M0 scale bytes (as
            returned by `mxfp6_quantize_block`), written directly with no
            decode step.

    Returns:
        `packed_crouton_shape(N, K)`-shaped uint16 array -- `b`'s exact
        on-disk content for `matmul.mxfp6`. Byte count is exactly
        `get_compressed_tensor_size(N, K)`.
    """
    N, K = codes.shape
    if K % MXFP6_BLOCK != 0:
        raise ValueError(
            f"pack_caller_packed_crouton: K={K} must be a multiple of "
            f"{MXFP6_BLOCK} (MXFP6_BLOCK)"
        )
    if scale_bytes.shape != (N, K // MXFP6_BLOCK):
        raise ValueError(
            "pack_caller_packed_crouton: scale_bytes shape "
            f"{scale_bytes.shape} != expected {(N, K // MXFP6_BLOCK)}"
        )
    num_tiles = mxfp6_num_tiles(N)
    N_pad = num_tiles * MXFP6_TILE_ROWS
    num_chunks = mxfp6_chunks_per_tile(K)
    K_pad = num_chunks * MXFP6_CHUNK_K_ELEMENTS
    pad_n = N_pad - N
    pad_k = K_pad - K
    pad_k_blocks = pad_k // MXFP6_BLOCK

    codes_padded = codes
    if pad_k:
        codes_padded = np.concatenate(
            [
                codes_padded,
                np.full((N, pad_k), MXFP6_CHUNK_FILLER_CODE, dtype=codes.dtype),
            ],
            axis=1,
        )
    if pad_n:
        codes_padded = np.concatenate(
            [
                codes_padded,
                np.full(
                    (pad_n, K_pad),
                    MXFP6_CHUNK_FILLER_CODE,
                    dtype=codes_padded.dtype,
                ),
            ],
            axis=0,
        )

    scale_padded = scale_bytes
    if pad_k_blocks:
        scale_padded = np.concatenate(
            [
                scale_padded,
                np.full(
                    (N, pad_k_blocks),
                    MXFP6_CHUNK_FILLER_SCALE_BYTE,
                    dtype=np.uint8,
                ),
            ],
            axis=1,
        )
    if pad_n:
        scale_padded = np.concatenate(
            [
                scale_padded,
                np.full(
                    (pad_n, num_chunks * MXFP6_CHUNK_K_BLOCKS),
                    MXFP6_CHUNK_FILLER_SCALE_BYTE,
                    dtype=np.uint8,
                ),
            ],
            axis=0,
        )

    # ---- scale region: [tile, row, chunk, g_local(4)] -> [tile, chunk,
    # g_local, row] -> flatten (g_local, row) -> 128 (block-major/row-minor,
    # bvonhofe's `scale_idx = n + align_down(k, 32)`).
    scale_t = scale_padded.reshape(
        num_tiles, MXFP6_TILE_ROWS, num_chunks, MXFP6_CHUNK_K_BLOCKS
    )
    scale_region = np.transpose(scale_t, (0, 2, 3, 1)).reshape(
        num_tiles, num_chunks, MXFP6_CHUNK_SCALE_BYTES
    )

    # ---- code region ----
    # codes_padded[N_pad, K_pad] -> [tile, row(32), chunk, k_local(128)]
    # -> split k_local(128) = p(8)*16 + s(8)*2 + k2(2)
    # -> [tile, row, chunk, p, s, k2]
    codes_t = codes_padded.reshape(
        num_tiles, MXFP6_TILE_ROWS, num_chunks, MXFP6_CHUNK_K_ELEMENTS
    ).reshape(
        num_tiles,
        MXFP6_TILE_ROWS,
        num_chunks,
        MXFP6_PACKS_PER_CHUNK,
        MXFP6_SLOTS_PER_PACK,
        2,
    )
    # -> [tile, chunk, p, s, row, k2] -> merge (row, k2) -> lane(64) =
    # row*2+k2 (bvonhofe's `i = 64*bp + 2*n + k2`, `bp = p*8+s`).
    c = (
        np.transpose(codes_t, (0, 2, 3, 4, 1, 5))
        .reshape(
            num_tiles,
            num_chunks,
            MXFP6_PACKS_PER_CHUNK,
            MXFP6_SLOTS_PER_PACK,
            MXFP6_LANES_PER_PACK,
        )
        .astype(np.uint32)
        & 0x3F
    )
    c0, c1, c2, c3, c4, c5, c6, c7 = (c[..., s, :] for s in range(8))

    # Bit-for-bit `_mxfp6_pack_group` (test_matmul_mxfp6.mojo:394-436),
    # DERIVED to be identical to bvonhofe's `pack_mxfp6_elements`'s
    # per-lane formula (only the slot/lane GROUPING differs from a prior
    # reconstruction, not this bit math) -- vectorized over (tile, chunk,
    # pack, lane).
    v0 = (
        ((c4 >> 5) & 1)
        | (((c3 >> 5) & 1) << 1)
        | ((c3 & 0x1F) << 2)
        | ((c0 & 0x1F) << 7)
        | ((c6 & 0x7) << 12)
        | (((c0 >> 5) & 1) << 15)
    ).astype(np.uint16)
    v1 = (
        ((c7 >> 3) & 0x3)
        | ((c4 & 0x1F) << 2)
        | ((c1 & 0x1F) << 7)
        | ((c7 & 0x7) << 12)
        | (((c1 >> 5) & 1) << 15)
    ).astype(np.uint16)
    v2 = (
        ((c7 >> 5) & 1)
        | (((c6 >> 5) & 1) << 1)
        | ((c5 & 0x1F) << 2)
        | ((c2 & 0x1F) << 7)
        | (((c5 >> 5) & 1) << 12)
        | (((c6 >> 3) & 0x3) << 13)
        | (((c2 >> 5) & 1) << 15)
    ).astype(np.uint16)

    # v0/v1/v2 are (tile, chunk, pack, lane); concatenating along the LANE
    # axis gives structure-of-arrays order -- all 64 v0 lanes, then all 64
    # v1 lanes, then all 64 v2 lanes, per pack.
    code_words = np.concatenate(
        [v0, v1, v2], axis=-1
    )  # (tile, chunk, pack, 192)
    code_words = np.ascontiguousarray(code_words).reshape(
        num_tiles, num_chunks, MXFP6_PACKS_PER_CHUNK * 3 * MXFP6_LANES_PER_PACK
    )  # (tile, chunk, 1536) uint16 == 3072 bytes/chunk, pack-major.
    code_bytes = code_words.view(np.uint8)  # (tile, chunk, 3072)

    chunk_bytes = np.empty(
        (num_tiles, num_chunks, MXFP6_CHUNK_BYTES), dtype=np.uint8
    )
    chunk_bytes[:, :, :MXFP6_CHUNK_SCALE_BYTES] = scale_region
    chunk_bytes[:, :, MXFP6_CHUNK_SCALE_BYTES:] = code_bytes

    packed_u16 = chunk_bytes.view(
        np.uint16
    )  # (tile, chunk, MXFP6_CHUNK_BYTES // 2)
    return np.ascontiguousarray(packed_u16).reshape(
        num_tiles, num_chunks * (MXFP6_CHUNK_BYTES // 2)
    )


def moe_expert_stride_elements(N: int, K: int) -> int:
    """Per-expert `uint16`-element stride the production MoE grouped-matmul
    MXFP6 decode uses to address expert `e`'s B tile flatly as `B + e *
    b_expert_stride` (`grouped_matmul_ragged_kernel.mojo`'s `b_form="mxfp6"`
    branch, `grouped_matmul_ragged_dispatch`, commit `3a91d9b918f:434-449`).

    Equal, by construction, to ONE expert's own `pack_caller_packed_crouton`
    output size flattened (`packed_crouton_shape(N, K)`'s row*col product) --
    this is what makes "pack each expert independently, then concatenate
    along the tile axis in expert order" the correct construction for the
    MoE stacked tensor: it reproduces exactly this flat per-expert stride.
    Cross-checked against a literal transcription of the kernel's own
    formula in `_verify_moe_expert_packing_stride` below.
    """
    num_tiles, cols = packed_crouton_shape(N, K)
    return num_tiles * cols


def _grouped_matmul_kernel_b_expert_stride_literal(N: int, K: int) -> int:
    """Literal transcription of `grouped_matmul_ragged_kernel.mojo`'s
    `b_form="mxfp6"` per-expert stride formula (commit `3a91d9b918f`,
    `grouped_matmul_ragged_kernel.mojo:434-449`):

        CHUNK_K = MXFP6_NUM_ELEMENTS_PER_CHUNK // MXFP6_BLOCK_SIZE  # 128
        num_row_tiles = ceildiv(N, MXFP6_BLOCK_SIZE)                # 32
        num_chunks_per_tile = ceildiv(K, CHUNK_K)                   # 128
        b_expert_stride = (num_row_tiles * num_chunks_per_tile
                            * MXFP6_NUM_BYTES_PER_CHUNK
                            // size_of[uint16]())                   # //2

    Used only to cross-check `moe_expert_stride_elements` (below) against an
    independently-typed-out copy of the kernel's own formula -- this script
    has no import dependency on that Mojo file; the two are kept separately
    derived and cross-checked instead, the same discipline this module
    already applies to `mxfp6_quantize_block`/`pack_caller_packed_crouton`
    via their own scalar-transcription self-checks above.
    """
    chunk_k = MXFP6_CHUNK_K_ELEMENTS  # kernel's CHUNK_K; both are 128.
    num_row_tiles = -(-N // MXFP6_TILE_ROWS)
    num_chunks_per_tile = -(-K // chunk_k)
    return num_row_tiles * num_chunks_per_tile * MXFP6_CHUNK_BYTES // 2


def mxfp6_quantize_pack_moe_stack(
    stacked: np.ndarray,
) -> tuple[np.ndarray, int]:
    """Quantize + pack a `[num_experts, N, K]` MoE stacked expert tensor
    (`experts.gate_up_proj`/`experts.down_proj`) into ONE combined packed
    tensor, by looping over the expert axis and calling
    `mxfp6_quantize_block` + `pack_caller_packed_crouton` on each expert's
    `[N, K]` slice INDEPENDENTLY (verbatim, no changes to either function --
    the per-expert quantization math is identical to the dense per-layer
    case), then concatenating the per-expert packed tiles along axis 0
    (the tile axis) in expert-index order.

    This ordering is addressing-critical, not cosmetic: the on-device
    grouped-matmul MXFP6 decode addresses expert `e`'s B tile as `B + e *
    b_expert_stride` (see `moe_expert_stride_elements`), a FLAT per-expert
    stride over the whole packed tensor. Concatenating independently-packed
    per-expert tiles along axis 0, in expert order, reproduces exactly that
    flat stride (verified in `_verify_moe_expert_packing_stride` below) --
    each expert's `mxfp6_num_tiles(N)` packed tile-rows land at a fixed
    offset that is a multiple of `moe_expert_stride_elements(N, K)`.

    Args:
        stacked: `[E, N, K]` array of logical (pre-quantization) values.
            `K` must be a multiple of `MXFP6_BLOCK` (this quantizer's
            unconditional precondition, same as the dense path) -- note this
            does NOT require `K` to be a multiple of
            `MXFP6_CHUNK_K_ELEMENTS` (128): unlike every dense Gemma4-31B
            matmul weight, `down_proj`'s real K=704 is NOT a multiple of 128
            (704 % 128 == 64), so its last per-expert chunk is genuinely
            partial (filler-padded) on real Gemma4-26B-A4B data. This is a
            real, production-triggered ragged case, not merely a defensive
            path -- see `_verify_moe_expert_packing_stride`'s down_proj-shaped
            case.

    Returns:
        `(packed, num_saturated_total)`: `packed` is
        `[E * mxfp6_num_tiles(N), get_compressed_k_d32_size(K) // 2]` uint16
        (one combined tensor for the whole expert stack); `num_saturated_total`
        is the sum of `mxfp6_quantize_block`'s per-expert saturation counts.
    """
    E, _N, K = stacked.shape
    if K % MXFP6_BLOCK != 0:
        raise ValueError(
            f"mxfp6_quantize_pack_moe_stack: K={K} is not a multiple of "
            f"MXFP6_BLOCK={MXFP6_BLOCK}"
        )
    per_expert_packed = []
    num_saturated_total = 0
    for e in range(E):
        codes, scale_bytes, num_saturated, _ = mxfp6_quantize_block(
            stacked[e].astype(np.float64)
        )
        per_expert_packed.append(pack_caller_packed_crouton(codes, scale_bytes))
        num_saturated_total += num_saturated
    packed = np.concatenate(per_expert_packed, axis=0)
    return packed, num_saturated_total


def _unpack_caller_packed_crouton_for_self_check(
    packed: np.ndarray, N: int, K: int
) -> tuple[np.ndarray, np.ndarray]:
    """Inverts `pack_caller_packed_crouton` for its own round-trip self-check
    only (`_verify_pack_caller_packed_crouton_roundtrip`, below) -- production
    code never needs to unpack this format; the real consumer is the
    on-device decode kernel. Returns `(codes[N, K], scale_bytes[N, K //
    MXFP6_BLOCK])`, trimmed to the real `(N, K)` (filler past that is
    dropped, not verified -- it is never read by a correct consumer).

    `code0..code7`'s formula is the real production vector-unpack
    (`_unpack8_x8_vec`, matmul_universal_impl_mxfp6.mojo) scalarized -- the
    same independently-derived inverse this plugin's other MXFP6 test/design
    artifacts use, so this self-check exercises two independently written
    formulas against each other, not a formula against its own algebraic
    inverse. (This inverse is unchanged by the tile-grouping correction --
    it only inverts the v0/v1/v2 bit formula, which this task's correction
    also leaves unchanged; only the surrounding reshape/transpose is new.)
    """
    num_tiles = mxfp6_num_tiles(N)
    num_chunks = mxfp6_chunks_per_tile(K)
    chunk_bytes = packed.reshape(
        num_tiles, num_chunks, MXFP6_CHUNK_BYTES // 2
    ).view(np.uint8)
    scale_region = chunk_bytes[:, :, :MXFP6_CHUNK_SCALE_BYTES].reshape(
        num_tiles, num_chunks, MXFP6_CHUNK_K_BLOCKS, MXFP6_TILE_ROWS
    )  # [tile, chunk, g_local, row]
    code_region = chunk_bytes[:, :, MXFP6_CHUNK_SCALE_BYTES:].reshape(
        num_tiles,
        num_chunks,
        MXFP6_PACKS_PER_CHUNK,
        3 * MXFP6_LANES_PER_PACK * 2,
    )  # (tile, chunk, pack, 384 bytes)
    code_words = code_region.view(np.uint16)  # (tile, chunk, pack, 192)
    v0 = code_words[..., 0:MXFP6_LANES_PER_PACK].astype(np.uint32)
    v1 = code_words[
        ..., MXFP6_LANES_PER_PACK : 2 * MXFP6_LANES_PER_PACK
    ].astype(np.uint32)
    v2 = code_words[..., 2 * MXFP6_LANES_PER_PACK :].astype(np.uint32)

    code0 = ((v0 & 0x8000) >> 10) | ((v0 >> 7) & 0x1F)
    code1 = ((v1 & 0x8000) >> 10) | ((v1 >> 7) & 0x1F)
    code2 = ((v2 & 0x8000) >> 10) | ((v2 >> 7) & 0x1F)
    code3 = ((v0 & 0x02) << 4) | ((v0 >> 2) & 0x1F)
    code4 = ((v0 & 0x01) << 5) | ((v1 >> 2) & 0x1F)
    code5 = ((v2 & 0x1000) >> 7) | ((v2 >> 2) & 0x1F)
    code6 = (
        ((v2 & 0x02) << 4) | (((v2 >> 13) & 0x03) << 3) | ((v0 >> 12) & 0x07)
    )
    code7 = ((v2 & 0x01) << 5) | ((v1 & 0x03) << 3) | ((v1 >> 12) & 0x07)
    # (tile, chunk, pack, lane) per slot -> (tile, chunk, pack, slot, lane).
    codes_by_slot = np.stack(
        [code0, code1, code2, code3, code4, code5, code6, code7], axis=3
    )  # [tile, chunk, pack, slot, lane]
    # lane(64) = row*2+k2 -> split; [tile,chunk,p,s,row,k2]
    c = codes_by_slot.reshape(
        num_tiles,
        num_chunks,
        MXFP6_PACKS_PER_CHUNK,
        MXFP6_SLOTS_PER_PACK,
        MXFP6_TILE_ROWS,
        2,
    )
    # -> [tile, row, chunk, p, s, k2] -> merge (p,s,k2) -> k_local(128).
    c = np.transpose(c, (0, 4, 1, 2, 3, 5)).reshape(
        num_tiles, MXFP6_TILE_ROWS, num_chunks, MXFP6_CHUNK_K_ELEMENTS
    )
    codes_padded = c.reshape(
        num_tiles * MXFP6_TILE_ROWS, num_chunks * MXFP6_CHUNK_K_ELEMENTS
    ).astype(np.uint8)
    scale_padded = np.transpose(scale_region, (0, 3, 1, 2)).reshape(
        num_tiles * MXFP6_TILE_ROWS, num_chunks * MXFP6_CHUNK_K_BLOCKS
    )
    return codes_padded[:N, :K], scale_padded[:N, : K // MXFP6_BLOCK]


def _verify_pack_caller_packed_crouton_roundtrip() -> None:
    """Belt-and-suspenders check, run once at the start of every invocation:
    `pack_caller_packed_crouton` followed by
    `_unpack_caller_packed_crouton_for_self_check` must recover the exact
    input `(codes, scale_bytes)` over the real, valid `(N, K)` range, across
    shapes that exercise a whole number of tiles/chunks, a ragged K-tail
    (mid-tile), a ragged N-tail (mid-tile-rows), AND both simultaneously --
    the byte-size/addressing correctness this task's tile-based rewrite most
    needs a hard guarantee on. Raises loudly on any mismatch.
    """
    rng = np.random.default_rng(0xB0B0FFE)
    # (N, K): exact tile/chunk multiples; a ragged K-tail (K=160 -> 1 full
    # chunk (128) + 32 filler elements, still block-aligned); a ragged N-tail
    # (N=40 -> 1 full tile (32 rows) + 8 filler rows); both ragged at once;
    # the real Gemma4-31B QKV_sliding K=5376 (chunk-exact at 128-granularity,
    # per the module docstring, but N=8192 here just exercises a large exact
    # multiple).
    for N, K in (
        (32, 128),
        (64, 256),
        (40, 160),
        (5, 32),
        (33, 160),
        (8192, 5376),
    ):
        codes = rng.integers(0, 64, size=(N, K), dtype=np.uint8)
        scale_bytes = rng.integers(
            0, 255, size=(N, K // MXFP6_BLOCK), dtype=np.uint8
        )
        packed = pack_caller_packed_crouton(codes, scale_bytes)
        if packed.shape != packed_crouton_shape(N, K):
            raise AssertionError(
                f"pack_caller_packed_crouton roundtrip (N={N}, K={K}): "
                f"packed shape {packed.shape} != "
                f"packed_crouton_shape {packed_crouton_shape(N, K)}"
            )
        got_codes, got_scale = _unpack_caller_packed_crouton_for_self_check(
            packed, N, K
        )
        if not np.array_equal(got_codes, codes) or not np.array_equal(
            got_scale, scale_bytes
        ):
            raise AssertionError(
                f"pack_caller_packed_crouton roundtrip mismatch at N={N}, "
                f"K={K} (codes_match={np.array_equal(got_codes, codes)}, "
                f"scale_match={np.array_equal(got_scale, scale_bytes)})"
            )
    print(
        "self-check: pack_caller_packed_crouton round-trips exactly through "
        "its own independent unpack formula (whole-tile, ragged-K-tail, "
        "ragged-N-tail, and both-ragged shapes)"
    )


def _verify_moe_expert_packing_stride() -> None:
    """Belt-and-suspenders check, run once at the start of every invocation:
    confirms `mxfp6_quantize_pack_moe_stack`'s per-expert-pack-then-
    concatenate output actually matches what the production grouped-matmul
    MXFP6 kernel's fixed per-expert byte stride expects -- i.e. that `B + e *
    b_expert_stride` (flat `uint16`-element addressing into the combined
    packed tensor) recovers exactly expert `e`'s own independently-packed
    tile, for every `e`, for both (1) `moe_expert_stride_elements`'s value
    and (2) a literal transcription of the kernel's own formula
    (`_grouped_matmul_kernel_b_expert_stride_literal`) -- so a bug in either
    formula, not just a mismatch between this script's packer and the
    kernel's addressing, would be caught.

    Exercises a chunk-and-tile-exact shape (mirroring `gate_up_proj`'s real
    N=1408, K=2816 -- both exact multiples of the tile/chunk granularity)
    AND a ragged-K-tail shape matching `down_proj`'s real K=704 (NOT a
    multiple of `MXFP6_CHUNK_K_ELEMENTS`=128; 704 % 128 == 64) -- a
    genuinely production-triggered partial last chunk, unlike every dense
    Gemma4-31B tensor (all chunk-exact, per this module's other docstrings).
    Raises loudly on any mismatch.
    """
    rng = np.random.default_rng(0xB0B0FFE7)
    # (E, N, K): gate_up_proj-shaped (chunk/tile-exact), down_proj-shaped
    # (real ragged K-tail), and a small shape with BOTH a ragged K-tail and a
    # ragged N-tail simultaneously (stresses the tile-boundary interaction
    # the flat per-expert stride most needs to get right).
    for E, N, K in ((3, 1408, 2816), (3, 2816, 704), (4, 40, 160)):
        stacked = rng.uniform(-6.0, 6.0, size=(E, N, K)).astype(np.float16)
        packed, _ = mxfp6_quantize_pack_moe_stack(stacked)

        stride = moe_expert_stride_elements(N, K)
        stride_literal = _grouped_matmul_kernel_b_expert_stride_literal(N, K)
        if stride != stride_literal:
            raise AssertionError(
                f"moe_expert_stride_elements(N={N}, K={K})={stride} != "
                f"literal kernel-formula transcription={stride_literal}"
            )

        num_tiles, cols = packed_crouton_shape(N, K)
        expected_shape = (E * num_tiles, cols)
        if packed.shape != expected_shape:
            raise AssertionError(
                f"mxfp6_quantize_pack_moe_stack(E={E}, N={N}, K={K}): "
                f"packed shape {packed.shape} != expected {expected_shape}"
            )

        flat = packed.reshape(-1)
        for e in range(E):
            codes_e, scale_e, _, _ = mxfp6_quantize_block(
                stacked[e].astype(np.float64)
            )
            expected = pack_caller_packed_crouton(codes_e, scale_e).reshape(-1)
            got = flat[e * stride : (e + 1) * stride]
            if not np.array_equal(got, expected):
                raise AssertionError(
                    f"MoE expert-stride addressing mismatch at E={E}, "
                    f"N={N}, K={K}, expert={e}: `B + e * b_expert_stride` "
                    "does not recover that expert's own independent packing"
                )
    print(
        "self-check: mxfp6_quantize_pack_moe_stack's per-expert concatenation "
        "matches the grouped-matmul kernel's flat b_expert_stride addressing "
        "(chunk/tile-exact, ragged-K-tail, and both-ragged shapes)"
    )


def read_tensor_data(shard_path: Path, info: dict) -> np.ndarray:
    """Read one tensor's raw payload out of a safetensors shard (given its
    header `info`) and return it as a numpy array with `info`'s shape."""
    dtype = info["dtype"]
    if dtype not in _ST_TO_NP:
        raise ValueError(f"{shard_path.name}: unhandled dtype {dtype!r}")
    start, end = info["data_offsets"]
    with open(shard_path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        data_start = 8 + header_len
        f.seek(data_start + start)
        raw = f.read(end - start)
    arr = np.frombuffer(raw, dtype=_ST_TO_NP[dtype]).copy()
    return arr.reshape(info["shape"])


def read_moe_expert_slice(
    shard_path: Path, info: dict, expert_idx: int
) -> np.ndarray:
    """Read ONE expert's `[N, K]` slice out of a stacked `[E, N, K]` MoE
    tensor's safetensors payload, without reading the other `E - 1` experts'
    bytes off disk. Experts are the tensor's leading (outermost,
    C-contiguous) axis, so expert `e`'s byte range is a simple sub-slice of
    the tensor's own `data_offsets` -- this mirrors `read_tensor_data`'s raw-
    offset reading convention, just scoped to one expert, so validating a
    handful of real experts never requires reading a whole 1GB+ stacked
    tensor off disk.
    """
    dtype = info["dtype"]
    if dtype not in _ST_TO_NP:
        raise ValueError(f"{shard_path.name}: unhandled dtype {dtype!r}")
    e_total, n, k = info["shape"]
    if not (0 <= expert_idx < e_total):
        raise ValueError(f"expert_idx={expert_idx} out of range [0, {e_total})")
    np_dtype = _ST_TO_NP[dtype]
    itemsize = np.dtype(np_dtype).itemsize
    expert_bytes = n * k * itemsize
    start, end = info["data_offsets"]
    if end - start != e_total * expert_bytes:
        raise ValueError(
            f"{shard_path.name}: tensor byte range {end - start} != "
            f"declared shape byte count {e_total * expert_bytes}"
        )
    expert_start = start + expert_idx * expert_bytes
    with open(shard_path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        data_start = 8 + header_len
        f.seek(data_start + expert_start)
        raw = f.read(expert_bytes)
    return np.frombuffer(raw, dtype=np_dtype).copy().reshape(n, k)


# Gemma4 TIES the vocab projection to the embedding table, so a checkpoint
# carries no `lm_head` tensor of its own -- yet at `vocab x hidden` it is the
# largest single weight a decode step reads. The conversion un-ties it: the
# fp16 embedding table is quantized and packed under the head's name, which
# `weight_adapters.has_mxfp6_packed_lm_head` detects and
# `Mxfp6VocabProjection` consumes. Packing it reads 2.56x fewer bytes.
#
# The embedding table itself is left untouched and exact: its gather reads one
# row per token on the host, so compressing it would buy nothing and would
# perturb every layer's input.
#
# It lands in its own shard rather than inside one of the converted ones so
# that `add_mxfp6_lm_head.py` can add exactly this tensor to a checkpoint that
# predates this step, writing the same bytes under the same name.
MXFP6_LM_HEAD_SHARD_NAME = "model-mxfp6-lm-head.safetensors"
INDEX_NAME = "model.safetensors.index.json"
_EMBED_LEAF = "embed_tokens.weight"
_LM_HEAD_LEAF = "lm_head"

# Rows per quantize+pack batch. A packed tensor has one row per 32-row tile and
# chunks run K-major within it, so concatenating the packed output of
# tile-aligned row ranges is byte-identical to packing the whole tensor at once
# (the property `Mxfp6StackedLinear` already relies on for its tile-aligned
# concat). Keeps peak memory in the hundreds of MB instead of the ~24 GB the
# float64 intermediates of a whole `262144 x 2816` table would need.
_LM_HEAD_ROWS_PER_BATCH = 8192


def find_embedding_tensor(names: Iterable[str]) -> str:
    """Returns the one tensor name ending in the embedding leaf."""
    embeds = [name for name in names if name.endswith(_EMBED_LEAF)]
    if len(embeds) != 1:
        raise SystemExit(
            f"expected exactly one tensor ending in {_EMBED_LEAF!r}, found "
            f"{len(embeds)}: {sorted(embeds)}"
        )
    return embeds[0]


def lm_head_tensor_name(embed_name: str) -> str:
    """Returns the packed head's name, under the embedding's own prefix."""
    return (
        embed_name[: -len(_EMBED_LEAF)]
        + _LM_HEAD_LEAF
        + MXFP6_CROUTON_TENSOR_SUFFIX
    )


def shard_of_tensor(src: Path) -> dict[str, tuple[Path, dict]]:
    """Maps every tensor under `src` to its shard and header entry."""
    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no .safetensors files found in {src}")
    return {
        name: (shard, info)
        for shard in shards
        for name, info in read_safetensors_header(shard).items()
    }


def resolve_lm_head_source(
    tensors: Mapping[str, tuple[Path, dict]],
) -> tuple[str, Path, dict]:
    """Returns the embedding table to pack the head from: name, shard, header.

    Every check here is decidable from the headers, so both routes run it
    before they create anything: a conversion rewrites tens of GB and an
    in-place upgrade builds a symlink farm before they would otherwise reach
    a refusal, leaving a half-written checkpoint behind.
    """
    # A source that already carries a head of either kind would end up with
    # two -- its own and ours -- so refuse rather than pick between them.
    if any(name.endswith(f"{_LM_HEAD_LEAF}.weight") for name in tensors):
        raise SystemExit(
            "source carries its own lm_head.weight; this converter packs the "
            "head from the TIED embedding table and would write a second one"
        )
    embed_name = find_embedding_tensor(tensors)
    head_name = lm_head_tensor_name(embed_name)
    if head_name in tensors:
        raise SystemExit(f"source already carries {head_name}")

    shard, info = tensors[embed_name]
    if info["dtype"] != "F16":
        raise SystemExit(
            f"{embed_name}: expected an F16 embedding table, got "
            f"{info['dtype']!r} -- this does not silently cast"
        )
    hidden = info["shape"][1]
    if hidden % MXFP6_BLOCK:
        raise SystemExit(
            f"hidden={hidden} is not a multiple of MXFP6_BLOCK={MXFP6_BLOCK}"
        )
    return embed_name, shard, info


class PackedLmHead(NamedTuple):
    """A packed vocab projection plus the worst round-trip error behind it."""

    packed: np.ndarray
    max_block_rel_err: float
    block_rel_err_bound: float
    max_abs_err: float
    num_saturated: int


def pack_lm_head(weight: np.ndarray) -> PackedLmHead:
    """Quantizes and packs `[vocab, hidden]` fp16 into the chunk grid.

    The gate on the returned error is `validate_tensor_roundtrip`'s own
    `max_block_rel_err` (error as a fraction of its own block's max magnitude)
    against the E2M3 bound; see that function's docstring for why per-element
    relative error is not a usable gate for a shared-scale format.
    """
    vocab, hidden = weight.shape
    if hidden % MXFP6_BLOCK:
        raise SystemExit(
            f"hidden={hidden} is not a multiple of MXFP6_BLOCK={MXFP6_BLOCK}"
        )
    if _LM_HEAD_ROWS_PER_BATCH % MXFP6_TILE_ROWS:
        raise SystemExit(
            f"_LM_HEAD_ROWS_PER_BATCH={_LM_HEAD_ROWS_PER_BATCH} must be a "
            f"whole number of {MXFP6_TILE_ROWS}-row tiles"
        )

    batches: list[np.ndarray] = []
    max_block_rel_err = 0.0
    max_abs_err = 0.0
    bound = 0.0
    saturated = 0
    for lo in range(0, vocab, _LM_HEAD_ROWS_PER_BATCH):
        hi = min(lo + _LM_HEAD_ROWS_PER_BATCH, vocab)
        rows = weight[lo:hi]
        stats = validate_tensor_roundtrip(f"lm_head[{lo}:{hi}]", rows)
        bound = float(stats["block_rel_err_bound"])
        saturated += int(stats["num_saturated"])
        max_block_rel_err = max(
            max_block_rel_err, float(stats["max_block_rel_err"])
        )
        max_abs_err = max(max_abs_err, float(stats["max_abs_err"]))
        codes, scale_bytes, _, _ = mxfp6_quantize_block(rows.astype(np.float64))
        batches.append(pack_caller_packed_crouton(codes, scale_bytes))
        print(f"  packed rows {lo}..{hi}", flush=True)

    packed = np.concatenate(batches, axis=0)
    expected = packed_crouton_shape(vocab, hidden)
    if packed.shape != expected:
        raise SystemExit(
            f"packed shape {packed.shape} != expected {expected} -- the "
            "batched pack+concat is not equivalent to a whole-tensor pack"
        )
    return PackedLmHead(
        packed=packed,
        max_block_rel_err=max_block_rel_err,
        block_rel_err_bound=bound,
        max_abs_err=max_abs_err,
        num_saturated=saturated,
    )


def write_packed_lm_head(
    out_dir: Path, embed_name: str, shard: Path, info: dict
) -> str:
    """Packs `shard`'s fp16 embedding table into `out_dir`'s head shard.

    Takes a source `resolve_lm_head_source` has already checked. Returns the
    packed tensor's name, for the caller's `weight_map`.
    """
    head_name = lm_head_tensor_name(embed_name)
    print(f"from: {embed_name} {tuple(info['shape'])} in {shard.name}")
    print(f"to:   {head_name}")
    result = pack_lm_head(read_tensor_data(shard, info))
    print(
        f"round-trip: max_block_rel_err={result.max_block_rel_err:.6f} "
        f"(bound {result.block_rel_err_bound:.6f}), "
        f"max_abs_err={result.max_abs_err:.3e}, "
        f"saturated={result.num_saturated}"
    )
    if result.max_block_rel_err > result.block_rel_err_bound:
        raise SystemExit(
            "round-trip error exceeds the E2M3 per-block bound -- the packed "
            "head was NOT written"
        )
    out_path = out_dir / MXFP6_LM_HEAD_SHARD_NAME
    save_file({head_name: result.packed}, str(out_path))
    print(
        f"wrote {out_path} ({result.packed.nbytes / 1024**2:.1f} MiB, "
        f"shape {result.packed.shape})"
    )
    return head_name


def write_shard(
    shard_path: Path,
    dst_path: Path,
    headers: dict[str, dict],
    selected: set[str],
    selected_moe: set[str],
) -> None:
    """Build one output shard: passthrough tensors copied byte-identical,
    dense selected tensors quantized + crouton-packed into a single combined
    tensor (see `pack_caller_packed_crouton`), MoE stacked-expert selected
    tensors quantized + packed per-expert-slice then concatenated (see
    `mxfp6_quantize_pack_moe_stack`).
    """
    shard_header = read_safetensors_header(shard_path)
    out: dict[str, np.ndarray] = {}
    for name, info in shard_header.items():
        if name in selected_moe:
            stacked = read_tensor_data(shard_path, info)  # [E, N, K], fp16
            # `mxfp6_quantize_pack_moe_stack` casts each expert's own slice
            # to float64 internally (matching `mxfp6_quantize_block`'s own
            # precondition) -- casting the WHOLE stacked tensor here first
            # would needlessly double a real 1GB+ tensor's memory footprint.
            packed, _ = mxfp6_quantize_pack_moe_stack(stacked)
            out[crouton_output_tensor_name(name)] = packed
            continue
        if name not in selected:
            out[name] = read_tensor_data(shard_path, info)
            continue
        weight = read_tensor_data(shard_path, info)  # [N, K], fp16
        codes, scale_bytes, _, _ = mxfp6_quantize_block(
            weight.astype(np.float64)
        )
        out[crouton_output_tensor_name(name)] = pack_caller_packed_crouton(
            codes, scale_bytes
        )
    save_file(out, str(dst_path))


def write_checkpoint(
    src: Path,
    dst: Path,
    headers: dict[str, dict],
    selected: set[str],
    selected_moe: set[str],
) -> None:
    """Full checkpoint writer: passthrough copy + selected-tensor quantize
    +pack (dense and MoE), shard by shard, plus `config.json`/
    `model.safetensors.index.json` rewrite.
    """
    import shutil

    shards = sorted(src.glob("*.safetensors"))
    tensor_src = shard_of_tensor(src)
    # Resolve the vocab projection's source first (see
    # `MXFP6_LM_HEAD_SHARD_NAME`): a source this converter cannot un-tie must
    # be refused before the shard loop below rewrites the whole checkpoint.
    head_src = resolve_lm_head_source(tensor_src)

    dst.mkdir(parents=True, exist_ok=True)
    for shard in shards:
        write_shard(shard, dst / shard.name, headers, selected, selected_moe)

    weight_map: dict[str, str] = {}
    for name, (shard, _) in tensor_src.items():
        if name in selected or name in selected_moe:
            weight_map[crouton_output_tensor_name(name)] = shard.name
        else:
            weight_map[name] = shard.name

    head_name = write_packed_lm_head(dst, *head_src)
    weight_map[head_name] = MXFP6_LM_HEAD_SHARD_NAME
    # Every MoE tensor shares one checkpoint-wide expert count (a model
    # config invariant), so any one selected MoE tensor's leading dim gives
    # it -- `None` when the checkpoint has no MoE tensors at all (dense
    # Gemma4-31B).
    moe_num_experts = None
    if selected_moe:
        example = next(iter(selected_moe))
        moe_num_experts = headers[example]["shape"][0]
    index = {
        "metadata": crouton_index_metadata(moe_num_experts),
        "weight_map": weight_map,
    }
    (dst / INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")

    for p in src.iterdir():
        if not p.is_file() or p.suffix == ".safetensors":
            continue
        if p.name == INDEX_NAME:
            continue
        # MXFP6 is an internal weight-storage detail, not a graph-level
        # quantization -- the model's advertised compute dtype is unchanged,
        # so config.json is copied as-is (unlike `convert_bf16_to_fp16.py`,
        # which retargets dtype fields because THAT conversion changes the
        # actual compute dtype).
        shutil.copy2(p, dst / p.name)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        default="/mnt/weights/gemma-4-31b-it-fp16",
        help="Source float16 checkpoint dir.",
    )
    ap.add_argument(
        "--dst",
        default="~/gemma-4-31b-it-mxfp6-crouton",
        help="Output directory for the MXFP6+crouton checkpoint.",
    )
    ap.add_argument(
        "--chip",
        choices=sorted(_QAIC_ARCH),
        default="ai100",
        help="Chip whose matmul tile sizes the summary reports.",
    )
    ap.add_argument(
        "--sample",
        type=int,
        default=None,
        help=(
            "Round-trip-validate only the first N selected tensors (fast "
            "dev-mode iteration). Default: validate all selected tensors "
            "(full-checkpoint mode)."
        ),
    )
    ap.add_argument(
        "--validate-only",
        action="store_true",
        help=(
            "Skip the checkpoint-write step entirely. Useful for iterating "
            "on the quantize/validate pipeline without writing a full "
            "checkpoint every run."
        ),
    )
    args = ap.parse_args()

    _verify_bvonhofe_quantize_matches_scalar_reference()
    _verify_pack_caller_packed_crouton_roundtrip()
    _verify_moe_expert_packing_stride()

    src = resolve_src(args.src)
    dst = Path(args.dst).expanduser()
    print(f"src: {src}\ndst: {dst} (not created yet -- no output written)")

    headers = load_all_headers(src)
    print(f"total tensors in checkpoint: {len(headers)}")

    selected: list[str] = []
    selected_moe: list[str] = []
    passthrough_count = 0
    for name in headers:
        if _SELECTED_PATTERN.match(name):
            selected.append(name)
        elif _SELECTED_PATTERN_MOE.match(name):
            selected_moe.append(name)
        else:
            passthrough_count += 1
    print(f"selected (dense matmul weight): {len(selected)}")
    print(
        "selected (MoE stacked expert weight): "
        f"{len(selected_moe)} (router.proj.weight left FP16/passthrough -- "
        "see the module's router-weight comment near _SELECTED_PATTERN_MOE)"
    )
    print(f"passthrough (unchanged fp16, not yet copied): {passthrough_count}")

    # (K, N) per selected tensor: safetensors shape is [N, K] (PyTorch
    # out_features, in_features), so K is the trailing (contraction) dim.
    tensor_shapes: dict[str, tuple[int, int]] = {}
    shape_examples: dict[tuple[int, int], str] = {}
    for name in selected:
        n, k = headers[name]["shape"]
        tensor_shapes[name] = (k, n)
        shape_examples.setdefault((k, n), name)

    unique_shapes = sorted(shape_examples)
    print(
        f"distinct (K, N) shapes among selected tensors: {len(unique_shapes)}"
    )

    triples = sorted(
        {(k, n, m) for (k, n) in unique_shapes for m in (_M_SMALL, _M_LARGE)}
    )
    params = query_matmul_params(triples, args.chip)

    print(
        "\nrepresentative sample (one tensor per distinct (K, N) shape, "
        f"KC at M={_M_SMALL} vs M={_M_LARGE}):"
    )
    for k, n in unique_shapes:
        example = shape_examples[(k, n)]
        _, kc_small, _ = params[(k, n, _M_SMALL)]
        _, kc_large, _ = params[(k, n, _M_LARGE)]
        print(
            f"  {example}: K={k} N={n} "
            f"KC(M={_M_SMALL})={kc_small} KC(M={_M_LARGE})={kc_large}"
        )

    # MoE stacked-expert shape summary. No `query_matmul_params` call here --
    # `grouped_matmul_ragged_kernel.mojo`'s "mxfp6" b_form uses a fixed
    # per-expert byte stride keyed only on that expert's own (N, K), not on
    # this dispatch's (KC, NC) tile choice (verified by that kernel's own
    # commit message: the scheduler's MC=512 is structurally below the
    # M-pinning threshold, so (KC, NC) is M-independent there) -- so there is
    # nothing for this converter to query per MoE shape.
    if selected_moe:
        moe_shape_examples: dict[tuple[int, int, int], str] = {}
        for name in selected_moe:
            moe_shape_examples.setdefault(tuple(headers[name]["shape"]), name)
        print(
            "\nMoE stacked expert-weight shapes "
            f"(one tensor per distinct (experts, N, K) shape, "
            f"{len(moe_shape_examples)} of {len(selected_moe)} tensors):"
        )
        for (e_total, n, k), example in sorted(moe_shape_examples.items()):
            ragged_note = (
                ""
                if k % MXFP6_CHUNK_K_ELEMENTS == 0
                else f" (K not a multiple of {MXFP6_CHUNK_K_ELEMENTS} -- "
                "ragged last chunk per expert)"
            )
            stride = moe_expert_stride_elements(n, k)
            print(
                f"  {example}: experts={e_total} N={n} K={k} "
                f"per_expert_stride_u16={stride}{ragged_note}"
            )

    # Quantize + dequantize round-trip validation against real checkpoint
    # data (not synthetic values) for every selected tensor (or the first
    # `--sample` of them, for fast iteration).
    src_shards = sorted(src.glob("*.safetensors"))
    shard_of: dict[str, Path] = {}
    for shard in src_shards:
        for name in read_safetensors_header(shard):
            shard_of[name] = shard

    to_validate = selected[: args.sample] if args.sample else selected
    print(
        f"\n---- quantize+dequant round-trip validation ({len(to_validate)}"
        f" of {len(selected)} selected tensors, format=E2M3) ----"
    )
    results = []
    saturated_tensors: list[tuple[str, int]] = []
    failed_tensors: list[str] = []
    for name in to_validate:
        info = headers[name]
        dtype = info["dtype"]
        if dtype != "F16":
            raise SystemExit(
                f"{name}: unexpected dtype {dtype!r} for a selected matmul "
                "weight (expected F16) -- checkpoint assumption violated, "
                "not silently special-cased"
            )
        n, k = info["shape"]
        if k % MXFP6_BLOCK != 0:
            raise SystemExit(
                f"{name}: K={k} does not divide evenly into "
                f"MXFP6_BLOCK={MXFP6_BLOCK} -- checkpoint assumption "
                "violated, not silently special-cased"
            )
        weight = read_tensor_data(shard_of[name], info)
        r = validate_tensor_roundtrip(name, weight)
        results.append(r)
        if r["num_saturated"]:
            saturated_tensors.append((name, r["num_saturated"]))
        if not r["passed"]:
            failed_tensors.append(name)
        print(
            f"   {name}: shape={r['shape']} max_abs_err={r['max_abs_err']:.6f}"
            f" mean_abs_err={r['mean_abs_err']:.6f}"
            f" max_rel_err={r['max_rel_err']:.4f}"
            f" max_block_rel_err={r['max_block_rel_err']:.4f}"
            f" saturated={r['num_saturated']}"
            f" -> {'PASS' if r['passed'] else 'FAIL'}"
        )

    if results:
        agg_max_abs = max(r["max_abs_err"] for r in results)
        agg_mean_abs = sum(r["mean_abs_err"] for r in results) / len(results)
        agg_max_block_rel = max(r["max_block_rel_err"] for r in results)
        bound = results[0]["block_rel_err_bound"]
        print(
            "\naggregate:"
            f" max_abs_err={agg_max_abs:.6f} mean_of_means_abs_err={agg_mean_abs:.6f} max_block_rel_err={agg_max_block_rel:.4f} block_rel_err_bound={bound:.4f} ({len(results) - len(failed_tensors)}/{len(results)} tensors"
            " PASS)"
        )
    if saturated_tensors:
        print(
            "\nWARNING: some elements saturated to the max representable "
            f"MXFP6 code ({len(saturated_tensors)} tensors affected):"
        )
        for name, count in saturated_tensors:
            print(f"  {name}: {count} saturated elements")
    if failed_tensors:
        print(
            f"\nWARNING: {len(failed_tensors)} tensors exceeded the "
            "block-relative-error bound "
            f"({results[0]['block_rel_err_bound']:.4f}):"
        )
        for name in failed_tensors:
            print(f"  {name}")

    # MoE expert round-trip validation: bounded independently of --sample
    # (unlike the dense loop above) -- a full sweep would be 30 layers x 128
    # experts x 2 tensor types, a separate, much slower, later step (see the
    # module docstring's --sample discussion). Samples a handful of REAL
    # experts, read directly off disk per-expert (`read_moe_expert_slice`),
    # from a small, fixed number of stacked tensors, regardless of whether
    # `--sample` is set/unset/large.
    if selected_moe:
        moe_to_validate = selected_moe[:_MOE_VALIDATE_MAX_TENSORS]
        print(
            f"\n---- MoE expert quantize+dequant round-trip validation "
            f"({len(moe_to_validate)} of {len(selected_moe)} stacked "
            f"tensors, {_MOE_VALIDATE_EXPERTS_PER_TENSOR} experts sampled "
            "per tensor) ----"
        )
        moe_results = []
        moe_saturated: list[tuple[str, int]] = []
        moe_failed: list[str] = []
        for name in moe_to_validate:
            info = headers[name]
            dtype = info["dtype"]
            if dtype != "F16":
                raise SystemExit(
                    f"{name}: unexpected dtype {dtype!r} for a selected MoE "
                    "expert weight (expected F16) -- checkpoint assumption "
                    "violated, not silently special-cased"
                )
            e_total, n, k = info["shape"]
            if k % MXFP6_BLOCK != 0:
                raise SystemExit(
                    f"{name}: K={k} does not divide evenly into "
                    f"MXFP6_BLOCK={MXFP6_BLOCK} -- checkpoint assumption "
                    "violated, not silently special-cased"
                )
            num_sample = min(_MOE_VALIDATE_EXPERTS_PER_TENSOR, e_total)
            # Evenly spaced expert indices, not just the first few: experts
            # are otherwise arbitrary/unordered, so this costs nothing and
            # hedges against a hypothetical per-expert-index data pattern.
            expert_indices = np.linspace(
                0, e_total - 1, num_sample, dtype=np.int64
            )
            shard = shard_of[name]
            for e in expert_indices:
                expert_slice = read_moe_expert_slice(shard, info, int(e))
                r = validate_tensor_roundtrip(
                    f"{name}[expert={e}]", expert_slice
                )
                moe_results.append(r)
                if r["num_saturated"]:
                    moe_saturated.append((r["name"], r["num_saturated"]))
                if not r["passed"]:
                    moe_failed.append(r["name"])
                print(
                    f"   {r['name']}: shape={r['shape']}"
                    f" max_abs_err={r['max_abs_err']:.6f}"
                    f" mean_abs_err={r['mean_abs_err']:.6f}"
                    f" max_rel_err={r['max_rel_err']:.4f}"
                    f" max_block_rel_err={r['max_block_rel_err']:.4f}"
                    f" saturated={r['num_saturated']}"
                    f" -> {'PASS' if r['passed'] else 'FAIL'}"
                )
        if moe_results:
            agg_max_abs = max(r["max_abs_err"] for r in moe_results)
            agg_mean_abs = sum(r["mean_abs_err"] for r in moe_results) / len(
                moe_results
            )
            agg_max_block_rel = max(r["max_block_rel_err"] for r in moe_results)
            bound = moe_results[0]["block_rel_err_bound"]
            print(
                "\nMoE aggregate:"
                f" max_abs_err={agg_max_abs:.6f}"
                f" mean_of_means_abs_err={agg_mean_abs:.6f}"
                f" max_block_rel_err={agg_max_block_rel:.4f}"
                f" block_rel_err_bound={bound:.4f}"
                f" ({len(moe_results) - len(moe_failed)}/{len(moe_results)}"
                " sampled experts PASS)"
            )
        if moe_saturated:
            print(
                "\nWARNING: some MoE elements saturated to the max "
                f"representable MXFP6 code ({len(moe_saturated)} sampled "
                "experts affected):"
            )
            for name, count in moe_saturated:
                print(f"  {name}: {count} saturated elements")
        if moe_failed:
            print(
                f"\nWARNING: {len(moe_failed)} sampled MoE experts exceeded "
                "the block-relative-error bound "
                f"({moe_results[0]['block_rel_err_bound']:.4f}):"
            )
            for name in moe_failed:
                print(f"  {name}")

    # The packed vocab projection is the one selected tensor with no source
    # tensor of its own, so the loops above never reach it. Its structural
    # checks are header-only, so `--validate-only` runs them: a source this
    # cannot un-tie is worth hearing about now, not after a full write.
    resolve_lm_head_source(shard_of_tensor(src))

    if args.validate_only:
        print("\n--validate-only set: skipping the checkpoint-write attempt.")
        return

    # Writes ALL `len(selected)`/`len(selected_moe)` selected tensors
    # (ignores `--sample`, which only scopes the round-trip validation loops
    # above) -- a full run is a large, slow, separate step; validate with
    # `--sample N --validate-only` first. See `pack_caller_packed_crouton`'s
    # docstring: this output will not decode correctly until the concurrent
    # kernel-side chunk-grid decode task lands.
    selected_set = set(selected)
    selected_moe_set = set(selected_moe)
    print(f"\nwriting checkpoint to {dst} ...")
    write_checkpoint(src, dst, headers, selected_set, selected_moe_set)


if __name__ == "__main__":
    main()

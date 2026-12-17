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
"""Ground-truth tower cos-dist gate for the vision-preprocess resize (S1).

Validates the design's #1 unproven correctness risk on the metric that actually
matters: whether the all-Rust CPU bicubic resize (`image` crate `CatmullRom`,
a=-0.5, ratio-scaled AA) is logit-equivalent to PIL's antialiased `BICUBIC`
(the resample MAX's gemma4 path uses) *through the gemma4 vision tower*, not
just at the pixel level. The pixel proxy (`resize_parity_reference.py`) is a
cheap upper bound on an adversarial synthetic; this is the real gate on real
images.

For each case it:

  1. Reads the Rust `VPPX` dump (patches produced by `image`-crate CatmullRom +
     rescale + patchify) and the `VPRG` dump (the same run's post-resize RGB),
     both from `dump_preprocess_patches` (`VP_PATCHES_OUT` / `VP_PATCHES_RGB_OUT`).
  2. SELF-VALIDATES the host patchify: re-patchifies `VPRG` here and asserts the
     bytes equal the Rust `VPPX` patches. This proves the only remaining
     difference between the two tower inputs below is the resample filter, so a
     nonzero cos-dist is attributable to resize alone (not a host-port bug).
  3. Builds the PIL path: decodes the raw image, resizes it with PIL `BICUBIC`
     to the identical target, and patchifies with the SAME host patchify.
  4. Reports the pixel proxy (max-abs / RMSE, Rust-resize vs PIL-resize RGB).
  5. Runs the gemma4 vision MEF (real weights) on BOTH patch sets with the
     shared geometry from `VPPX`, and reports embedding cos-dist.

PASS bar (floor-RELATIVE, two axes): (1) the producer's resize cos-dist to the
PIL BICUBIC reference must land within the legitimate-resampler spread -- no
further from PIL BICUBIC than the closest other accepted PIL resampler (LANCZOS
/ HAMMING / BILINEAR) is, through this same tower (see FLOOR_*). An absolute
<= 1e-3 bar is RETIRED: it was mis-borrowed from a same-input MEF-vs-HF numerics
check where both sides see identical pixels; here the two sides differ by an
entire resample FILTER, across which even PIL's own resamplers sit at 1e-2..6e-2
cos-dist, so 1e-3 would reject PIL itself. (2) The end-to-end arbiter is argmax
token-identity through the LLM (greedy decode of the injected embeddings must be
token-for-token identical to the PIL-resize path). The producer now ships
`fast_image_resize` Convolution(Catmull-Rom, a=-0.5, ratio-scaled AA); never
MAX's GPU `ops.resize`, which is a=-0.75/half-pixel/non-AA.

The gemma4 vision arch (`vision_model`, `weight_adapters`, `model_config`) is on
main, so this builds the MEF itself; no separate exporter/crate is needed.

Producing the dumps (run in a checkout with the `vision-preprocess` crate):

    for img in /path/to/corpus/*.png; do
      name=$(basename "$img" .png)
      VP_PATCHES_IMAGE="$img" \
      VP_PATCHES_OUT="/tmp/cases/$name.vppx" \
      VP_PATCHES_RGB_OUT="/tmp/cases/$name.vprg" \
        cargo test -p vision-preprocess dump_preprocess_patches -- --ignored --nocapture
    done

Then run the gate under a MAX venv (e.g. the gemma4 export venv), one case:

    python tower_cos_dist.py --image img.png --vppx img.vppx --vprg img.vprg \
      --checkpoint <gemma-4-31B snapshot> --gpu 1

or many via a manifest ([{"image","vppx","vprg"}, ...]):

    python tower_cos_dist.py --manifest cases.json --checkpoint <snap> --gpu 1

Add `--no-mef` to run only the host-side steps (self-validation + pixel proxy);
that path is CPU-only and needs no GPU/MAX (useful to validate the harness).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from dataclasses import dataclass
from types import SimpleNamespace

import ml_dtypes
import numpy as np
from PIL import Image

# torch + MAX are the heavy GPU-only deps and are only needed for the MEF path.
# They are imported here (not inside the functions) so the module keeps to the
# repo's top-level-import convention, but behind a guard so `--no-mef` — the
# host-only self-validation + pixel proxy — still runs on a machine without
# MAX/torch installed (e.g. a Mac, for CI-able harness validation).
try:
    import torch
    from max.driver import Accelerator, Buffer
    from max.dtype import DType
    from max.engine import InferenceSession
    from max.graph import DeviceRef, Graph
    from max.pipelines.architectures.gemma4.model_config import (
        _HIDDEN_ACTIVATION_MAP as ACT_MAP,
    )
    from max.pipelines.architectures.gemma4.vision_model.vision_model import (
        Gemma4VisionModel,
    )
    from max.pipelines.architectures.gemma4.weight_adapters import (
        GEMMA4_WEIGHT_RULES,
    )
    from max.pipelines.lib import WeightRenaming
    from safetensors import safe_open
    from transformers import AutoConfig

    MEF_IMPORT_ERROR: str | None = None
except ImportError as exc:  # pragma: no cover - depends on the environment
    MEF_IMPORT_ERROR = str(exc)


def _require_mef_deps() -> None:
    """Fail with an actionable message when the MEF path lacks its deps."""
    if MEF_IMPORT_ERROR is not None:
        raise SystemExit(
            "the MEF path needs torch + a MAX install (run under a MAX venv, "
            f"or pass --no-mef for the host-only checks): {MEF_IMPORT_ERROR}"
        )


# gemma4 preprocessing constants (Gemma4ImageProcessor defaults; do_normalize
# is False, so the only pixel op before patchify is rescale by 1/255).
PATCH_SIZE = 16
RESCALE = 1.0 / 255.0

# Floor-RELATIVE acceptance gate through the tower.
#
# An absolute cos-dist bar (the retired 1e-3) is wrong for this comparison: it
# was mis-borrowed from a same-input MEF-vs-HF numerics check where both sides
# see identical pixels. Here the two sides differ by an entire resample FILTER,
# so even universally-accepted resamplers (PIL's own LANCZOS / HAMMING /
# BILINEAR) sit at 1e-2..6e-2 cos-dist from PIL BICUBIC through the tower --
# 10-60x above 1e-3. Gating the producer's Catmull-Rom against 1e-3 would reject
# PIL itself.
#
# The defensible bar is floor-relative: the producer's resize is acceptable iff
# it is at least as close to the PIL BICUBIC reference (the resample MAX's
# gemma4 path uses) as the closest OTHER legitimate PIL resampler is -- i.e. it
# lands inside the legitimate-resampler spread. FLOOR_SLACK absorbs per-run bf16
# jitter. This cos-dist gate is the fast pre-check; the end-to-end arbiter is
# argmax token-identity through the LLM (see the module docstring).
FLOOR_RESAMPLERS = {
    "LANCZOS": Image.Resampling.LANCZOS,
    "HAMMING": Image.Resampling.HAMMING,
    "BILINEAR": Image.Resampling.BILINEAR,
}
FLOOR_SLACK = 0.15

# Informational only (NOT a gate): the MEF's own measured noise floor vs HF
# (~2.3e-4 f32 / 3.7e-4 bf16). A resize cos-dist at this scale is within the
# tower's numerics; the floor-relative gate above is what decides pass/fail.
COSDIST_MEF_NOISE = 3.7e-4


@dataclass
class Vppx:
    num_patches: int
    patch_dim: int
    num_soft_tokens: int
    max_pool_patches: int
    max_seq_len: int
    patches_u16: np.ndarray  # [num_patches, patch_dim] bf16-bits as uint16
    pixel_position_ids: np.ndarray  # [num_patches, 2] int32
    cu_seqlens: np.ndarray  # [num_images + 1] uint32
    pool_gather_index: np.ndarray  # [num_soft_tokens, max_pool_patches] int32


def read_vppx(path: str) -> Vppx:
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"VPPX":
        raise SystemExit(f"{path}: bad magic {data[:4]!r} (expected b'VPPX')")
    version = struct.unpack_from("<I", data, 4)[0]
    if version != 1:
        raise SystemExit(f"{path}: unsupported VPPX version {version}")
    num_patches, patch_dim, num_soft, max_pool, max_seq, cu_len = (
        struct.unpack_from("<IIIIII", data, 8)
    )
    off = 32
    n_patch = num_patches * patch_dim
    patches = np.frombuffer(data, np.uint16, n_patch, off).reshape(
        num_patches, patch_dim
    )
    off += n_patch * 2
    pos = np.frombuffer(data, np.int32, num_patches * 2, off).reshape(
        num_patches, 2
    )
    off += num_patches * 2 * 4
    cu = np.frombuffer(data, np.uint32, cu_len, off).copy()
    off += cu_len * 4
    n_gather = num_soft * max_pool
    gather = np.frombuffer(data, np.int32, n_gather, off).reshape(
        num_soft, max_pool
    )
    return Vppx(
        num_patches=num_patches,
        patch_dim=patch_dim,
        num_soft_tokens=num_soft,
        max_pool_patches=max_pool,
        max_seq_len=max_seq,
        patches_u16=patches.copy(),
        pixel_position_ids=pos.copy(),
        cu_seqlens=cu,
        pool_gather_index=gather.copy(),
    )


def read_vprg(path: str) -> np.ndarray:
    """Returns the Rust post-resize RGB as an ``(h, w, 3)`` uint8 array."""
    with open(path, "rb") as f:
        data = f.read()
    if data[:4] != b"VPRG":
        raise SystemExit(f"{path}: bad magic {data[:4]!r} (expected b'VPRG')")
    version, w, h = struct.unpack_from("<III", data, 4)
    if version != 1:
        raise SystemExit(f"{path}: unsupported VPRG version {version}")
    rgb = np.frombuffer(data, np.uint8, w * h * 3, 16).reshape(h, w, 3)
    return rgb.copy()


def patchify_u16(rgb: np.ndarray) -> np.ndarray:
    """Host port of the Rust `patchify`: RGB uint8 -> [num_patches, patch_dim]
    bf16-bits (uint16). Must byte-match the crate, which is asserted by the
    VPRG self-validation. gemma4: rescale by 1/255, no normalize; patch order
    row-major over the grid (p = y*grid_w + x); within-patch (dy, dx, c).
    """
    h, w, _ = rgb.shape
    if h % PATCH_SIZE or w % PATCH_SIZE:
        raise SystemExit(
            f"resized {w}x{h} not a multiple of patch {PATCH_SIZE}"
        )
    grid_h, grid_w = h // PATCH_SIZE, w // PATCH_SIZE
    f = rgb.astype(np.float32) * RESCALE
    # (py, dy, px, dx, c) -> (py, px, dy, dx, c) -> [num_patches, patch_dim].
    blocks = f.reshape(grid_h, PATCH_SIZE, grid_w, PATCH_SIZE, 3)
    blocks = blocks.transpose(0, 2, 1, 3, 4)
    patches = blocks.reshape(grid_h * grid_w, PATCH_SIZE * PATCH_SIZE * 3)
    # Round-to-nearest-even bf16, matching Rust half::bf16::from_f32.
    return patches.astype(ml_dtypes.bfloat16).view(np.uint16)


def decode_rgb_pil(path: str) -> np.ndarray:
    """Decode to (h, w, 3) uint8, transparent -> white (matches `decode_rgb`)."""
    im = Image.open(path)
    has_alpha = im.mode in ("RGBA", "LA") or (
        im.mode == "P" and "transparency" in im.info
    )
    if has_alpha:
        im = im.convert("RGBA")
        bg = Image.new("RGBA", im.size, (255, 255, 255, 255))
        im = Image.alpha_composite(bg, im).convert("RGB")
    else:
        im = im.convert("RGB")
    return np.asarray(im, dtype=np.uint8)


@dataclass
class CaseResult:
    name: str
    grid: tuple[int, int]
    resized: tuple[int, int]
    self_valid_mismatch: int
    self_valid_max_ulp: int
    pix_maxabs: float
    pix_rmse: float
    cosdist_flat: float | None
    cosdist_token_mean: float | None
    cosdist_token_max: float | None
    floor_min: float | None = None
    floor_detail: dict[str, float] | None = None
    passed: bool | None = None


def run_host(
    name: str, image: str, vppx: Vppx, vprg: np.ndarray
) -> tuple[CaseResult, np.ndarray, dict[str, np.ndarray]]:
    th, tw, _ = vprg.shape
    grid_h, grid_w = th // PATCH_SIZE, tw // PATCH_SIZE
    if grid_w * grid_h != vppx.num_patches:
        raise SystemExit(
            f"{name}: VPRG grid {grid_w}x{grid_h} != VPPX num_patches "
            f"{vppx.num_patches}"
        )

    # Self-validation: host patchify of the Rust-resized RGB must equal the
    # crate's VPPX patches. This is what makes the tower delta below a pure
    # resample comparison.
    host_from_rust = patchify_u16(vprg)
    mismatch_mask = host_from_rust != vppx.patches_u16
    n_mismatch = int(mismatch_mask.sum())
    max_ulp = (
        int(
            np.abs(
                host_from_rust.astype(np.int32)
                - vppx.patches_u16.astype(np.int32)
            ).max()
        )
        if n_mismatch
        else 0
    )

    # PIL reference path: decode raw bytes, PIL BICUBIC resize to the identical
    # target, same host patchify. NB: this compares the full producer paths
    # (Rust image-crate decode+resize vs PIL decode+resize), not resize in
    # isolation; for 8-bit JPEG/PNG the decode step is effectively identical, so
    # the tower delta is dominated by the resample filter.
    src = decode_rgb_pil(image)
    pil_resized = np.asarray(
        Image.fromarray(src).resize((tw, th), Image.Resampling.BICUBIC),
        dtype=np.uint8,
    )
    pil_patches = patchify_u16(pil_resized)

    # Floor-relative references: the SAME PIL decode resized with other
    # legitimate resamplers. The producer's nonzero cos-dist is only a problem
    # if it exceeds the disagreement among these accepted filters (FLOOR_*).
    floor_patches = {
        label: patchify_u16(
            np.asarray(
                Image.fromarray(src).resize((tw, th), resampler),
                dtype=np.uint8,
            )
        )
        for label, resampler in FLOOR_RESAMPLERS.items()
    }

    # Pixel proxy on normalized pixels (Rust resize vs PIL resize).
    diff = (
        np.abs(vprg.astype(np.float64) - pil_resized.astype(np.float64)) / 255.0
    )
    pix_maxabs = float(diff.max())
    pix_rmse = float(np.sqrt((diff**2).mean()))

    return (
        CaseResult(
            name=name,
            grid=(grid_w, grid_h),
            resized=(tw, th),
            self_valid_mismatch=n_mismatch,
            self_valid_max_ulp=max_ulp,
            pix_maxabs=pix_maxabs,
            pix_rmse=pix_rmse,
            cosdist_flat=None,
            cosdist_token_mean=None,
            cosdist_token_max=None,
        ),
        pil_patches,
        floor_patches,
    )


# --- MEF build + run (guarded; needs a MAX venv + GPU) --------------------- #


def build_vision_mef(
    checkpoint: str, gpu: int, mef_path: str | None = None
) -> tuple[object, int, object]:
    """Compile (or load) the real gemma4 vision-tower MEF. Mirrors
    gen_fixture.py's real-weights + graph build; returns
    (compiled, text_hidden, dev). If ``mef_path`` is given, loads that
    pre-compiled MEF instead of building the graph."""
    _require_mef_deps()
    index_path = os.path.join(checkpoint, "model.safetensors.index.json")
    try:
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
    except FileNotFoundError:
        raise SystemExit(
            f"{index_path} not found: --checkpoint must point at a sharded "
            "gemma-4 snapshot directory (the one holding "
            "model.safetensors.index.json)"
        ) from None
    want = {
        k: shard
        for k, shard in weight_map.items()
        if k.startswith(("model.vision_tower.", "model.embed_vision."))
    }
    by_shard: dict[str, list[str]] = {}
    for k, shard in want.items():
        by_shard.setdefault(shard, []).append(k)
    raw: dict[str, torch.Tensor] = {}
    for shard, keys in by_shard.items():
        with safe_open(
            os.path.join(checkpoint, shard), framework="pt", device="cpu"
        ) as f:
            for k in keys:
                raw[k] = f.get_tensor(k)

    def to_max_name(name: str) -> str:
        for rule in GEMMA4_WEIGHT_RULES:
            if isinstance(rule, WeightRenaming):
                name = re.sub(rule.pattern, rule.replacement, name)
        return name

    weights = {
        to_max_name(k): v.to(torch.bfloat16).contiguous()
        for k, v in raw.items()
    }

    hf = AutoConfig.from_pretrained(checkpoint)
    vc = hf.vision_config
    rope = vc.rope_parameters
    rope_theta = rope.get("rope_theta") or rope["full_attention"]["rope_theta"]
    act = ACT_MAP.get(vc.hidden_activation, vc.hidden_activation)
    max_vc = SimpleNamespace(
        hidden_size=vc.hidden_size,
        num_attention_heads=vc.num_attention_heads,
        num_key_value_heads=vc.num_key_value_heads,
        head_dim=vc.head_dim,
        intermediate_size=vc.intermediate_size,
        patch_size=vc.patch_size,
        position_embedding_size=vc.position_embedding_size,
        num_hidden_layers=vc.num_hidden_layers,
        pooling_kernel_size=vc.pooling_kernel_size,
        rms_norm_eps=vc.rms_norm_eps,
        rope_theta=rope_theta,
        standardize=getattr(vc, "standardize", False),
        hidden_activation=act,
        attention_bias=getattr(vc, "attention_bias", False),
    )
    text_hidden = hf.text_config.hidden_size

    config = SimpleNamespace(
        vision_config=max_vc,
        text_config=SimpleNamespace(hidden_size=text_hidden),
        unquantized_dtype=DType.bfloat16,
        devices=[DeviceRef.GPU()],
    )
    model = Gemma4VisionModel(config, device=DeviceRef.GPU())
    model.load_state_dict(
        weights,
        override_quantization_encoding=True,
        weight_alignment=1,
        strict=True,
    )
    dev = Accelerator(gpu)
    session = InferenceSession(devices=[dev])
    registry = model.state_dict()
    if mef_path is not None:
        # Load a pre-compiled MEF (dynamic-shape) instead of building the graph.
        # This skips build-time custom-op verification, which needs the Mojo
        # kernel-package env that `bazelw run` sets but a direct venv python
        # lacks; execution uses the kernels compiled into the MEF. Weight names
        # match model.state_dict() because the MEF was exported from the same
        # Gemma4VisionModel + checkpoint.
        compiled = session.load(mef_path, weights_registry=registry)
    else:
        with Graph("gemma4_vision", input_types=model.input_types()) as graph:
            inp = graph.inputs
            outs = model(
                [inp[0].tensor],
                [inp[1].tensor],
                [inp[2].tensor],
                [inp[3].tensor],
                inp[4].tensor,
            )
            graph.output(*outs)
        compiled = session.load(graph, weights_registry=registry)
    return compiled, text_hidden, dev


def tower_embed(
    compiled: object,
    text_hidden: int,
    dev: object,
    patches_u16: np.ndarray,
    vppx: Vppx,
) -> np.ndarray:
    """Execute the MEF on host patches (uint16 bf16-bits) + VPPX geometry;
    returns a float32 [num_soft_tokens, hidden] embedding."""
    _require_mef_deps()
    patches_t = (
        torch.from_numpy(patches_u16)
        .view(torch.bfloat16)
        .reshape(vppx.num_patches, vppx.patch_dim)
        .contiguous()
    )
    max_seq = np.array(vppx.max_seq_len, dtype=np.uint32)
    (out,) = compiled.execute(
        Buffer.from_dlpack(patches_t).to(dev),
        Buffer.from_numpy(np.ascontiguousarray(vppx.pixel_position_ids)).to(
            dev
        ),
        Buffer.from_numpy(np.ascontiguousarray(vppx.cu_seqlens)).to(dev),
        Buffer.from_numpy(np.ascontiguousarray(vppx.pool_gather_index)).to(dev),
        Buffer.from_numpy(max_seq),
    )
    emb = (
        torch.from_dlpack(out)
        .cpu()
        .float()
        .reshape(vppx.num_soft_tokens, text_hidden)
    )
    return emb.numpy()


def cos_dist(a: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    af, bf = a.reshape(-1).astype(np.float64), b.reshape(-1).astype(np.float64)
    flat = 1.0 - float(
        np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30)
    )
    an = np.linalg.norm(a, axis=1) + 1e-30
    bn = np.linalg.norm(b, axis=1) + 1e-30
    tok = 1.0 - (a * b).sum(axis=1) / (an * bn)
    return flat, float(tok.mean()), float(tok.max())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", help="JSON list of {image, vppx, vprg}")
    ap.add_argument("--image")
    ap.add_argument("--vppx")
    ap.add_argument("--vprg")
    ap.add_argument("--checkpoint", help="gemma-4 snapshot dir (for the MEF)")
    ap.add_argument(
        "--mef",
        help="pre-compiled vision-tower MEF to load instead of self-baking "
        "the graph (avoids the build-time Mojo-kernel-package env)",
    )
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument(
        "--no-mef",
        action="store_true",
        help="host-only: self-validation + pixel proxy (no GPU/MAX)",
    )
    ap.add_argument("--out-json")
    args = ap.parse_args()

    if args.manifest:
        with open(args.manifest) as f:
            cases = json.load(f)
    elif args.image and args.vppx and args.vprg:
        cases = [{"image": args.image, "vppx": args.vppx, "vprg": args.vprg}]
    else:
        raise SystemExit("provide --manifest or --image/--vppx/--vprg")

    run_mef = not args.no_mef
    if run_mef and not args.checkpoint:
        raise SystemExit("--checkpoint required unless --no-mef")

    compiled = text_hidden = dev = None
    if run_mef:
        compiled, text_hidden, dev = build_vision_mef(
            args.checkpoint, args.gpu, mef_path=args.mef
        )

    results: list[CaseResult] = []
    all_valid = True
    for c in cases:
        name = c.get("name") or c["image"].rsplit("/", 1)[-1]
        vppx = read_vppx(c["vppx"])
        vprg = read_vprg(c["vprg"])
        res, pil_patches, floor_patches = run_host(name, c["image"], vppx, vprg)
        if res.self_valid_mismatch:
            all_valid = False
        if run_mef:
            emb_rust = tower_embed(
                compiled, text_hidden, dev, vppx.patches_u16, vppx
            )
            emb_pil = tower_embed(compiled, text_hidden, dev, pil_patches, vppx)
            res.cosdist_flat, res.cosdist_token_mean, res.cosdist_token_max = (
                cos_dist(emb_rust, emb_pil)
            )
            # Floor: each alternate legitimate resampler vs the SAME PIL BICUBIC
            # reference, through the tower. The producer passes iff it is no
            # further from PIL BICUBIC than the closest of these (+ bf16 slack).
            floor: dict[str, float] = {}
            for label, fp in floor_patches.items():
                emb_alt = tower_embed(compiled, text_hidden, dev, fp, vppx)
                floor[label] = cos_dist(emb_pil, emb_alt)[0]
            res.floor_detail = floor
            res.floor_min = min(floor.values())
            res.passed = res.cosdist_flat <= res.floor_min * (1.0 + FLOOR_SLACK)
        results.append(res)

    print("\n=== resize tower cos-dist gate ===")
    worst_cos = 0.0
    for r in results:
        sv = (
            "OK"
            if r.self_valid_mismatch == 0
            else f"MISMATCH {r.self_valid_mismatch} (max_ulp {r.self_valid_max_ulp})"
        )
        line = (
            f"{r.name}: grid {r.grid[0]}x{r.grid[1]} resized {r.resized[0]}x"
            f"{r.resized[1]} | self-valid {sv} | pixel max-abs "
            f"{r.pix_maxabs * 255:.2f}/255 rmse {r.pix_rmse * 255:.2f}/255"
        )
        if r.cosdist_flat is not None:
            worst_cos = max(worst_cos, r.cosdist_token_max)
            line += (
                f" | cos-dist flat {r.cosdist_flat:.2e} "
                f"tok_mean {r.cosdist_token_mean:.2e} "
                f"tok_max {r.cosdist_token_max:.2e}"
            )
        print(line)

    if not all_valid:
        print(
            "\nSELF-VALIDATION FAILED: host patchify != Rust VPPX patches. The "
            "cos-dist below is NOT a pure resample comparison — fix the host "
            "port before trusting it."
        )
    if run_mef:
        all_pass = all(bool(r.passed) for r in results)
        n_pass = sum(bool(r.passed) for r in results)
        print(
            "\n--- floor-relative resize gate "
            "(flat cos-dist to PIL BICUBIC through the tower) ---"
        )
        for r in results:
            fd = " ".join(
                f"{k}={v:.2e}" for k, v in (r.floor_detail or {}).items()
            )
            bar = r.floor_min * (1.0 + FLOOR_SLACK)
            print(
                f"{r.name}: producer={r.cosdist_flat:.2e} "
                f"floor_min={r.floor_min:.2e} "
                f"bar(x{1.0 + FLOOR_SLACK:.2f})={bar:.2e} -> "
                f"{'PASS' if r.passed else 'FAIL'}  [floor {fd}]"
            )
        print(
            f"\nWORST token cos-dist {worst_cos:.2e} (informational; token_max "
            "is noisy and is NOT the gate)."
        )
        print(
            f"RESULT: {'PASS' if all_pass else 'FAIL'} -- producer resize is "
            f"within the legitimate-resampler spread on {n_pass}/{len(results)} "
            "cases. End-to-end arbiter: argmax token-identity through the LLM."
        )

    if args.out_json:
        with open(args.out_json, "w") as f:
            json.dump([r.__dict__ for r in results], f, indent=2)

    if not all_valid:
        return 2
    if run_mef and not all(bool(r.passed) for r in results):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

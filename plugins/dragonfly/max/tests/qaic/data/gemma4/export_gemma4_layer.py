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
"""Extract a single Gemma 4 decoder layer's real weights into a compact `.npz`.

The Dragonfly Gemma 4 single-layer accuracy test (`test_gemma4.py`) compares one
real decoder layer's QAIC kernels against a numpy fp16 reference. Both consume
the same real fp16 weights, keyed by the MAX FQNs a standalone
`Gemma4TextDecoderLayer` exposes (no `layers.N.` prefix).

The full 31B checkpoint is ~62 GB; one decoder layer is ~1 GB and far too large
to commit. So this is an *offline producer*: run it once against a local
checkpoint, then point the test at the output dir (`GEMMA4_LAYER_WEIGHTS_DIR`,
default `../models`). The output files are git-ignored.

This reads safetensors with a tiny built-in reader (header + memmap slice) so it
needs no `safetensors`/`torch` dependency — only numpy. It reads lazily, so only
the requested layer's tensors are materialized, not the whole 62 GB.

Norm weights are copied verbatim — NO `+1` offset. Gemma4's `Gemma4RMSNorm` wires
`mo.CompositeReduceRmsNormOp` with `weight_offset=0` (it computes `weight * rmsnorm(x)`)
and the production weight adapter adds no `+1`, so the raw checkpoint weight is
the effective scale. (Unlike gemma2/3's `(1 + w)` convention; gemma4's real norm
weights are large, not centered near 0, confirming raw use.)

Usage:
    python export_gemma4_layer.py \
        --checkpoint ~/.cache/huggingface/models-fp16/gemma-4-31B-it-fp16 \
        --sliding-layer 0 --full-layer 5 --out-dir ../models
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import BinaryIO

import numpy as np

# HF tensor-name prefix for the text decoder stack.
_HF_PREFIX = "model.language_model.layers"

# HF leaf name -> MAX FQN on a standalone Gemma4TextDecoderLayer. (Names match
# 1:1 here, but the map also defines exactly which tensors to extract.)
_LEAF_MAP: dict[str, str] = {
    "input_layernorm.weight": "input_layernorm.weight",
    "post_attention_layernorm.weight": "post_attention_layernorm.weight",
    "pre_feedforward_layernorm.weight": "pre_feedforward_layernorm.weight",
    "post_feedforward_layernorm.weight": "post_feedforward_layernorm.weight",
    "self_attn.q_norm.weight": "self_attn.q_norm.weight",
    "self_attn.k_norm.weight": "self_attn.k_norm.weight",
    "self_attn.q_proj.weight": "self_attn.q_proj.weight",
    "self_attn.k_proj.weight": "self_attn.k_proj.weight",
    "self_attn.v_proj.weight": "self_attn.v_proj.weight",
    "self_attn.o_proj.weight": "self_attn.o_proj.weight",
    "mlp.gate_proj.weight": "mlp.gate_proj.weight",
    "mlp.up_proj.weight": "mlp.up_proj.weight",
    "mlp.down_proj.weight": "mlp.down_proj.weight",
    "layer_scalar": "layer_scalar",
}

# safetensors dtype string -> numpy dtype. Only the dtypes Gemma fp16 uses.
_ST_DTYPE = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32}


def _read_header(f: BinaryIO) -> tuple[dict, int]:
    """Read a safetensors JSON header; return (header, data_start_offset)."""
    (header_len,) = struct.unpack("<Q", f.read(8))
    header = json.loads(f.read(header_len))
    return header, 8 + header_len


def _load_index(checkpoint: Path) -> dict[str, str]:
    """Map every tensor name to its shard file (single- or multi-shard)."""
    index = checkpoint / "model.safetensors.index.json"
    if index.exists():
        return json.load(open(index))["weight_map"]
    # Single-shard checkpoint: one file holds every tensor.
    (only,) = list(checkpoint.glob("*.safetensors"))
    with open(only, "rb") as f:
        header, _ = _read_header(f)
    return {name: only.name for name in header if name != "__metadata__"}


def _read_tensor(checkpoint: Path, shard: str, name: str) -> np.ndarray:
    """Read one tensor from a shard by name (lazy: only this tensor's bytes)."""
    path = checkpoint / shard
    with open(path, "rb") as f:
        header, data_start = _read_header(f)
        meta = header[name]
        dtype = _ST_DTYPE[meta["dtype"]]
        begin, end = meta["data_offsets"]
        f.seek(data_start + begin)
        raw = f.read(end - begin)
    arr = np.frombuffer(raw, dtype=dtype).reshape(meta["shape"])
    if meta["dtype"] == "BF16":
        # Widen bf16 (stored as uint16) to fp32, then to fp16 below.
        arr = (arr.astype(np.uint32) << 16).view(np.float32)
    return arr


def export_layer(
    checkpoint: Path, layer_idx: int, out_path: Path
) -> dict[str, tuple[int, ...]]:
    """Extract decoder layer `layer_idx` into `out_path` as an fp16 `.npz`.

    Returns the extracted FQN -> shape map (for logging). Every tensor is copied
    verbatim as fp16 (no norm `+1` offset — see module docstring).
    """
    weight_map = _load_index(checkpoint)
    out: dict[str, np.ndarray] = {}
    prefix = f"{_HF_PREFIX}.{layer_idx}."
    for leaf, fqn in _LEAF_MAP.items():
        hf_name = prefix + leaf
        if hf_name not in weight_map:
            # Full-attention (k_eq_v) layers have no v_proj; that is expected.
            if leaf == "self_attn.v_proj.weight":
                continue
            raise KeyError(f"{hf_name} not found in checkpoint index")
        out[fqn] = _read_tensor(
            checkpoint, weight_map[hf_name], hf_name
        ).astype(np.float16)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **out)
    return {k: v.shape for k, v in out.items()}


def main() -> None:
    default_ckpt = (
        Path.home() / ".cache/huggingface/models-fp16/gemma-4-31B-it-fp16"
    )
    default_out = Path(__file__).resolve().parent.parent / "models"

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=default_ckpt)
    p.add_argument("--sliding-layer", type=int, default=0)
    p.add_argument("--full-layer", type=int, default=5)
    p.add_argument("--out-dir", type=Path, default=default_out)
    args = p.parse_args()

    for kind, idx in (
        ("sliding", args.sliding_layer),
        ("full", args.full_layer),
    ):
        out_path = args.out_dir / f"gemma4-31b-{kind}-layer.npz"
        shapes = export_layer(args.checkpoint, idx, out_path)
        print(f"[{kind}] layer {idx} -> {out_path}")
        for fqn, shape in shapes.items():
            print(f"    {fqn:40s} {shape}")


if __name__ == "__main__":
    main()

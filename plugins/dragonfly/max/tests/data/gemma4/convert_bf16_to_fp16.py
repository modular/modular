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

"""Convert a bf16/f32 safetensors checkpoint into a native float16 checkpoint.

Casts BF16/F32/F64 tensors to F16, rewrites the HF ``config.json`` dtype
fields to ``float16`` so the config matches the weights (MAX resolves the
compute dtype from this field), and copies everything else (integer/bool
tensors, tokenizer, ...) unchanged. Uses only numpy + safetensors: bf16 is
the top 16 bits of an fp32, so uint16<<16 viewed as float32 reconstructs the
value before the fp16 round.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from pathlib import Path

import numpy as np
from safetensors.numpy import save_file

# safetensors dtype string -> numpy dtype (BF16 has no numpy type).
_ST_TO_NP = {
    "F64": np.float64,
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

# HF config dtype strings we retarget to float16 (mirrors the tensor cast).
# Non-float dtypes (e.g. quantization scale types) are left untouched.
_FLOAT_DTYPE_STRINGS = {"bfloat16", "float64", "float32", "float16"}


def retarget_config_dtypes(obj: object, stats: dict) -> object:
    """Recursively rewrite ``dtype`` / ``torch_dtype`` float strings to float16.

    Walks the whole config (top-level plus nested ``text_config`` /
    ``vision_config`` / ...) so the advertised precision matches the weights.
    """
    if isinstance(obj, dict):
        out: dict = {}
        for key, value in obj.items():
            if (
                key in ("dtype", "torch_dtype")
                and isinstance(value, str)
                and value in _FLOAT_DTYPE_STRINGS
            ):
                if value != "float16":
                    stats["config_dtypes"] += 1
                out[key] = "float16"
            else:
                out[key] = retarget_config_dtypes(value, stats)
        return out
    if isinstance(obj, list):
        return [retarget_config_dtypes(v, stats) for v in obj]
    return obj


def resolve_src(src: str) -> Path:
    """Return a local checkpoint dir for `src` (a path or a cached HF repo id)."""
    p = Path(src).expanduser()
    if p.is_dir():
        return p
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(src, local_files_only=True))


def convert_shard(src_path: Path, dst_path: Path, stats: dict) -> None:
    """Write `src_path` to `dst_path` with float tensors cast to float16."""
    with open(src_path, "rb") as f:
        (header_len,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(header_len))
        data_start = 8 + header_len
        metadata = header.pop("__metadata__", None)
        out: dict[str, np.ndarray] = {}
        for name, info in header.items():
            dtype = info["dtype"]
            start, end = info["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            if dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16)
                arr = (u16.astype(np.uint32) << 16).view(np.float32)
                arr = arr.astype(np.float16)
                stats["converted"] += 1
            elif dtype in ("F32", "F64"):
                arr = np.frombuffer(raw, dtype=_ST_TO_NP[dtype])
                arr = arr.astype(np.float16)
                stats["converted"] += 1
            elif dtype in _ST_TO_NP:
                arr = np.frombuffer(raw, dtype=_ST_TO_NP[dtype]).copy()
                stats["kept"] += 1
            else:
                raise ValueError(f"{src_path.name}: unhandled dtype {dtype!r}")
            arr = np.ascontiguousarray(arr.reshape(info["shape"]))
            if arr.dtype == np.float16 and arr.size:
                bad = int(np.isinf(arr).sum()) + int(np.isnan(arr).sum())
                if bad:
                    stats["bad"].append((name, bad))
            out[name] = arr
    save_file(out, str(dst_path), metadata=metadata)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        default="google/gemma-4-31B-it",
        help="Source checkpoint dir or cached HF repo id.",
    )
    ap.add_argument(
        "--dst",
        default="~/gemma-4-31B-it-fp16",
        help="Output directory for the float16 checkpoint.",
    )
    args = ap.parse_args()

    src = resolve_src(args.src)
    dst = Path(args.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    print(f"src: {src}\ndst: {dst}")

    shards = sorted(src.glob("*.safetensors"))
    if not shards:
        raise SystemExit(f"no .safetensors files found in {src}")

    stats = {"converted": 0, "kept": 0, "config_dtypes": 0, "bad": []}
    for shard in shards:
        print(f"converting {shard.name} ...", flush=True)
        convert_shard(shard, dst / shard.name, stats)

    # Rewrite config.json dtypes; copy other non-weight files (tokenizer, ...).
    # shutil.copy2 follows HF-cache symlinks.
    for p in src.iterdir():
        if not p.is_file() or p.suffix == ".safetensors":
            continue
        if p.name == "config.json":
            cfg = retarget_config_dtypes(json.loads(p.read_text()), stats)
            (dst / p.name).write_text(json.dumps(cfg, indent=2) + "\n")
            print(
                f"rewrote {p.name} ({stats['config_dtypes']} dtype fields -> float16)"
            )
        else:
            shutil.copy2(p, dst / p.name)
            print(f"copied {p.name}")

    print(
        f"\ndone: {stats['converted']} tensors -> float16, {stats['kept']} kept"
    )
    if stats["bad"]:
        print("WARNING: fp16 cast produced non-finite values:")
        for name, count in stats["bad"]:
            print(f"  {name}: {count} inf/nan")
    else:
        print("all converted tensors are finite")


if __name__ == "__main__":
    main()

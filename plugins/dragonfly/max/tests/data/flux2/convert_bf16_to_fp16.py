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
"""Converts a bf16/f32 diffusers checkpoint into a native float16 checkpoint.

Copied from ``plugins/dragonfly/max/tests/data/gemma4/convert_bf16_to_fp16.py``
at 7782e528524, changed to walk a diffusers layout: every subfolder
(``transformer/``, ``text_encoder/``, ``vae/``, ...) keeps its path, and its
shards keep their names, so each ``*.safetensors.index.json`` is copied as-is.

Casts BF16/F32/F64 tensors to F16, rewrites the ``config.json`` dtype fields
to ``float16`` so the configs match the weights, and copies everything else
(integer/bool tensors, ``model_index.json``, tokenizer, scheduler, ...)
unchanged. Uses only numpy + safetensors: bf16 is the top 16 bits of an fp32,
so uint16<<16 viewed as float32 reconstructs the value before the fp16 round.

The FLUX.2 repos also ship the transformer and the autoencoder as single files
at the top level (``flux2-dev.safetensors``, ``ae.safetensors``). The
diffusers pipeline does not read them, so when ``model_index.json`` is
present the top-level ``*.safetensors`` are skipped, not converted or copied.
"""

from __future__ import annotations

import argparse
import json
import shutil
import struct
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from huggingface_hub import snapshot_download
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


class ConvertStats(TypedDict):
    """Counts from one conversion, for the summary."""

    converted: int
    kept: int
    config_dtypes: int
    skipped: list[str]
    bad: list[tuple[str, int]]


def retarget_config_dtypes(obj: object, stats: ConvertStats) -> object:
    """Rewrites every ``dtype`` / ``torch_dtype`` float string to float16.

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
    """Returns the local checkpoint dir for a path or a cached HF repo id."""
    p = Path(src).expanduser()
    if p.is_dir():
        return p
    return Path(snapshot_download(src, local_files_only=True))


def convert_shard(src_path: Path, dst_path: Path, stats: ConvertStats) -> None:
    """Writes ``src_path`` to ``dst_path`` with float tensors cast to float16."""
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
            # Already C-contiguous. np.ascontiguousarray would also turn a 0-d
            # tensor (a VAE's bn.num_batches_tracked) into shape [1].
            arr = arr.reshape(info["shape"])
            if arr.dtype == np.float16 and arr.size:
                bad = int(np.isinf(arr).sum()) + int(np.isnan(arr).sum())
                if bad:
                    stats["bad"].append((name, bad))
            out[name] = arr
    save_file(out, str(dst_path), metadata=metadata)


def _checkpoint_files(src: Path) -> Iterator[Path]:
    """Yields every file under ``src``, skipping hidden directories.

    A ``huggingface-cli download --local-dir`` leaves its download state in
    ``.cache/``, which does not belong in the converted checkpoint.
    """
    for p in sorted(src.rglob("*")):
        rel = p.relative_to(src)
        if any(part.startswith(".") for part in rel.parts[:-1]):
            continue
        # is_file() follows the HF-cache symlinks into blobs/.
        if p.is_file():
            yield p


def convert_checkpoint(src: Path, dst: Path) -> ConvertStats:
    """Writes the float16 copy of the checkpoint at ``src`` into ``dst``."""
    is_diffusers = (src / "model_index.json").is_file()
    stats: ConvertStats = {
        "converted": 0,
        "kept": 0,
        "config_dtypes": 0,
        "skipped": [],
        "bad": [],
    }
    num_shards = 0
    for p in _checkpoint_files(src):
        rel = p.relative_to(src)
        out = dst / rel
        if p.suffix == ".safetensors":
            if is_diffusers and len(rel.parts) == 1:
                stats["skipped"].append(str(rel))
                print(f"skipped {rel} (not part of the diffusers layout)")
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            print(f"converting {rel} ...", flush=True)
            convert_shard(p, out, stats)
            num_shards += 1
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        if p.name == "config.json":
            before = stats["config_dtypes"]
            cfg = retarget_config_dtypes(json.loads(p.read_text()), stats)
            out.write_text(json.dumps(cfg, indent=2) + "\n")
            print(
                f"rewrote {rel}"
                f" ({stats['config_dtypes'] - before} dtype fields -> float16)"
            )
        else:
            # shutil.copy2 follows HF-cache symlinks.
            shutil.copy2(p, out)
            print(f"copied {rel}")
    if not num_shards:
        raise ValueError(f"no .safetensors files to convert in {src}")
    return stats


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--src",
        default="black-forest-labs/FLUX.2-dev",
        help="Source checkpoint dir or cached HF repo id.",
    )
    ap.add_argument(
        "--dst",
        default="~/FLUX.2-dev-fp16",
        help="Output directory for the float16 checkpoint.",
    )
    args = ap.parse_args(argv)

    src = resolve_src(args.src)
    dst = Path(args.dst).expanduser()
    dst.mkdir(parents=True, exist_ok=True)
    print(f"src: {src}\ndst: {dst}")

    stats = convert_checkpoint(src, dst)

    print(
        f"\ndone: {stats['converted']} tensors -> float16,"
        f" {stats['kept']} kept,"
        f" {len(stats['skipped'])} top-level files skipped"
    )
    if stats["bad"]:
        print("WARNING: fp16 cast produced non-finite values:")
        for name, count in stats["bad"]:
            print(f"  {name}: {count} inf/nan")
    else:
        print("all converted tensors are finite")


if __name__ == "__main__":
    main()

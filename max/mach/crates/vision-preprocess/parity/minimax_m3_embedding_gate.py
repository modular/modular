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
"""Runs paired MAX encoder forwards on the saved before/after pixel tensors.

Run in MAX's test_vision_model environment with GPU visibility restricted
to the devices allocated to this job. Compiles the complete encoder and
loads real checkpoint weights.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from max.driver import (
    Accelerator,
    Buffer,
    Device,
    DLPackArray,
    float32_array_to_buffer,
)
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType
from max.graph.buffer_utils import cast_tensor_to
from max.graph.weights import WeightData
from minimax_m3.vision.config import MiniMaxM3VisionConfig
from minimax_m3.vision.rope import GridTHW, rope_pos_ids, vision_cu_seqlens
from minimax_m3.vision.vision_model import MiniMaxM3VisionModel
from minimax_m3.vision.weight_loader import load_vision_state_dict
from minimax_m3_pixel_metrics import EMBEDDING_COSINE_MIN, embedding_stats


def build_vision_model(
    config: MiniMaxM3VisionConfig,
    state_dict: Mapping[str, DLPackArray | WeightData],
) -> tuple[Model, Device]:
    """Compiles the vision model graph with the given weights."""
    device = Accelerator()
    session = InferenceSession(devices=[device])
    model = MiniMaxM3VisionModel(config)
    model.load_state_dict(state_dict, weight_alignment=1, strict=True)
    input_types = [
        TensorType(
            DType.bfloat16,
            shape=["seq", config.patch_dim],
            device=DeviceRef.GPU(),
        ),
        TensorType(
            DType.int32,
            shape=["seq", 3],
            device=DeviceRef.GPU(),
        ),
        TensorType(DType.int32, shape=[], device=DeviceRef.CPU()),
        TensorType(DType.uint32, shape=["n_offsets"], device=DeviceRef.GPU()),
        TensorType(DType.uint32, shape=[1], device=DeviceRef.CPU()),
    ]
    with Graph("minimax_m3_vision", input_types=input_types) as graph:
        hidden, embeds = model(*(v.tensor for v in graph.inputs))
        graph.output(hidden, embeds)
    compiled = session.load(graph, weights_registry=model.state_dict())
    return compiled, device


def execute_vision_model(
    compiled: Model,
    device: Device,
    pixel_values: np.ndarray,
    grid_thw: list[GridTHW],
) -> tuple[np.ndarray, np.ndarray]:
    """Runs the compiled vision model and returns fp32 numpy outputs."""
    pos_ids = rope_pos_ids(grid_thw).astype(np.int32)
    # Sizes the in-graph frequency table; covers the largest position id.
    max_grid_size = np.array(int(pos_ids.max()) + 1, dtype=np.int32)
    cu = vision_cu_seqlens(grid_thw)
    max_seqlen = np.array(
        [int(np.diff(cu.astype(np.int64)).max())], dtype=np.uint32
    )
    outs = compiled.execute(
        float32_array_to_buffer(
            pixel_values, dtype=DType.bfloat16, device=device
        ),
        Buffer.from_numpy(pos_ids).to(device),
        Buffer.from_numpy(max_grid_size),
        Buffer.from_numpy(cu).to(device),
        Buffer.from_numpy(max_seqlen),
    )
    hidden, embeds = outs
    assert isinstance(hidden, Buffer) and isinstance(embeds, Buffer)
    return (
        cast_tensor_to(hidden, DType.float32).to_numpy(),
        cast_tensor_to(embeds, DType.float32).to_numpy(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hf_config = json.loads((args.checkpoint / "config.json").read_text())
    config = MiniMaxM3VisionConfig.from_hf_vision_config(
        SimpleNamespace(**hf_config["vision_config"]),
        text_hidden_size=hf_config["text_config"]["hidden_size"],
    )
    compiled, device = build_vision_model(
        config, load_vision_state_dict(str(args.checkpoint))
    )
    manifest = json.loads((args.references / "manifest.json").read_text())
    results = []
    for case in manifest["cases"]:
        if "source" not in case:
            continue
        grid = tuple(case["grid_thw"])
        before = np.fromfile(
            args.references / case["before.f32"]["file"], dtype="<f4"
        ).reshape(-1, config.patch_dim)
        after = np.fromfile(
            args.references / case["pixels.f32"]["file"], dtype="<f4"
        ).reshape(-1, config.patch_dim)
        before_hidden, before_embeds = execute_vision_model(
            compiled, device, before, [grid]
        )
        after_hidden, after_embeds = execute_vision_model(
            compiled, device, after, [grid]
        )
        result = {
            "name": case["name"],
            "hidden": embedding_stats(after_hidden, before_hidden),
            "projected": embedding_stats(after_embeds, before_embeds),
        }
        results.append(result)
        print(json.dumps(result), flush=True)
    if not results:
        raise ValueError("no runtime media cases in manifest")
    passed = all(
        result[stage]["global_cosine"] >= EMBEDDING_COSINE_MIN
        for result in results
        for stage in ("hidden", "projected")
    )
    args.out.write_text(
        json.dumps(
            {
                "checkpoint": str(args.checkpoint),
                "checkpoint_config_sha256": hashlib.sha256(
                    (args.checkpoint / "config.json").read_bytes()
                ).hexdigest(),
                "pixel_manifest_sha256": hashlib.sha256(
                    (args.references / "manifest.json").read_bytes()
                ).hexdigest(),
                "max_revision": manifest["max_revision"],
                "global_cosine_min": EMBEDDING_COSINE_MIN,
                "passed": passed,
                "cases": results,
            },
            indent=2,
        )
        + "\n"
    )

    if not passed:
        raise AssertionError(
            f"global encoder cosine below {EMBEDDING_COSINE_MIN}; see {args.out}"
        )


if __name__ == "__main__":
    main()

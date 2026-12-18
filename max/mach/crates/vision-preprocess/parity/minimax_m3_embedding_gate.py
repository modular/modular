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

Run as ``//max/mach/internal/tools/m3-pixel-gates:embedding_gate``, with GPU
visibility restricted to the devices allocated to this job. Compiles the
ModuleV3 vision tower that MiniMax-M3 serves and loads real checkpoint
weights through the architecture's weight rules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import numpy.typing as npt
from max import functional as F
from max import tree
from max.driver import Accelerator, Buffer, Device, float32_array_to_buffer
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef
from max.graph.buffer_utils import cast_tensor_to
from max.graph.weights import WeightData, load_weights
from max.pipelines.lib import WeightTransform
from max.tensor import default_device, default_dtype
from max.tensor.sharding import DeviceMesh
from minimax_m3.registered import vision_input_tree
from minimax_m3.vision import VisionModel
from minimax_m3.vision_config import MiniMaxM3VisionConfig
from minimax_m3.vision_rope import GridTHW, rope_pos_ids, vision_cu_seqlens
from minimax_m3.weight_adapters import (
    VISION_PREFIX,
    minimax_m3_weight_rules,
    weights_under,
)
from minimax_m3_pixel_metrics import EMBEDDING_COSINE_MIN, embedding_stats
from transformers import PretrainedConfig

TRANSFORMER_PREFIX = "vision_model."
"""Where the tower's weights put the ViT's own parameters."""


def load_vision_weights(
    checkpoint: Path, hf_config: Mapping[str, object]
) -> dict[str, WeightData]:
    """Returns the tower's weights, named as :class:`VisionModel` declares
    them, by the rules the serving pipeline applies."""
    text_config = hf_config["text_config"]
    assert isinstance(text_config, dict)
    rules = WeightTransform(
        minimax_m3_weight_rules(PretrainedConfig(**text_config))
    )
    weights = load_weights(sorted(checkpoint.glob("*.safetensors")))
    return weights_under(rules(dict(weights.items())), VISION_PREFIX)


def build_vision_models(
    config: MiniMaxM3VisionConfig, weights: Mapping[str, WeightData]
) -> tuple[Model, Model, Device]:
    """Compiles the ViT alone and the whole tower, which share weights.

    Returns:
        The ViT's model, whose output is the hidden stage, the tower's
        model, whose output is the merged embeddings the language model
        reads, and their device.
    """
    device = Accelerator()
    session = InferenceSession(devices=[device])
    input_types = tree.leaves(
        vision_input_tree(config.patch_dim, DeviceRef.from_device(device))
    )
    with (
        F.lazy(),
        default_dtype(DType.bfloat16),
        default_device(DeviceMesh.single(device)),
    ):
        tower = VisionModel(config, [device])
        hidden = tower.vision_model.compile(
            *input_types,
            weights=weights_under(weights, TRANSFORMER_PREFIX),
            session=session,
        )
        embeddings = tower.compile(
            *input_types, weights=weights, session=session
        )
    return hidden.engine_model, embeddings.engine_model, device


def execute_vision_models(
    models: tuple[Model, Model],
    device: Device,
    config: MiniMaxM3VisionConfig,
    pixel_values: npt.NDArray[np.float32],
    grid_thw: list[GridTHW],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """Runs both compiled models and returns their fp32 numpy outputs."""
    pos_ids = rope_pos_ids(
        grid_thw,
        merge_size=config.spatial_merge_size,
        max_frames=config.vision_segment_max_frames,
    ).astype(np.int32)
    # Sizes the in-graph frequency table; covers the largest position id.
    max_grid_size = np.array(int(pos_ids.max()) + 1, dtype=np.int32)
    cu = vision_cu_seqlens(grid_thw, config.vision_segment_max_frames)
    max_seqlen = np.array(
        [int(np.diff(cu.astype(np.int64)).max())], dtype=np.uint32
    )
    inputs = (
        float32_array_to_buffer(
            pixel_values, dtype=DType.bfloat16, device=device
        ),
        Buffer.from_numpy(pos_ids).to(device),
        Buffer.from_numpy(max_grid_size),
        Buffer.from_numpy(cu).to(device),
        Buffer.from_numpy(max_seqlen),
    )
    outputs = []
    for model in models:
        (out,) = model.execute(*inputs)
        assert isinstance(out, Buffer)
        outputs.append(cast_tensor_to(out, DType.float32).to_numpy())
    hidden, embeds = outputs
    return hidden, embeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--references", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    hf_config = json.loads((args.checkpoint / "config.json").read_text())
    config = MiniMaxM3VisionConfig.from_hf_vision_config(
        PretrainedConfig(**hf_config["vision_config"]),
        text_hidden_size=hf_config["text_config"]["hidden_size"],
    )
    hidden_model, embeddings_model, device = build_vision_models(
        config, load_vision_weights(args.checkpoint, hf_config)
    )
    models = (hidden_model, embeddings_model)
    manifest = json.loads((args.references / "manifest.json").read_text())
    results = []
    for case in manifest["cases"]:
        if "source" not in case:
            continue
        grid_t, grid_h, grid_w = case["grid_thw"]
        grid = (int(grid_t), int(grid_h), int(grid_w))
        before = np.fromfile(
            args.references / case["before.f32"]["file"], dtype="<f4"
        ).reshape(-1, config.patch_dim)
        after = np.fromfile(
            args.references / case["pixels.f32"]["file"], dtype="<f4"
        ).reshape(-1, config.patch_dim)
        before_hidden, before_embeds = execute_vision_models(
            models, device, config, before, [grid]
        )
        after_hidden, after_embeds = execute_vision_models(
            models, device, config, after, [grid]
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

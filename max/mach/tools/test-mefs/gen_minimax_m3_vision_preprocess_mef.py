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
"""Exports MiniMax-M3's ``vision_preprocess`` or ``vision_preprocess_video``
graph as a CPU MEF, built by the model's own spec method as ``max export``
builds the role, for the vision config Mach's preprocessing goldens use.

Usage: ``gen_minimax_m3_vision_preprocess_mef.py <out.mef> <graph>``. Its
own script, because MiniMax-M3 builds only on Linux.
"""

import sys
from types import SimpleNamespace
from typing import Any

from max.driver import CPU
from max.engine import InferenceSession
from max.pipelines.lib.graph_specs import GraphRole, compile_and_init_graphs
from minimax_m3.model import MiniMaxM3Model
from minimax_m3.vision.config import MiniMaxM3VisionConfig


def _model() -> Any:
    """A stand-in for a MiniMax-M3 model whose checkpoint states the default
    vision config, with what the spec methods read."""
    config = MiniMaxM3VisionConfig()
    vision_config = SimpleNamespace(
        hidden_size=config.hidden_size,
        num_attention_heads=config.num_attention_heads,
        num_hidden_layers=config.num_hidden_layers,
        intermediate_size=config.intermediate_size,
        patch_size=config.patch_size,
        img_token_compression_config={
            "temporal_patch_size": config.temporal_patch_size,
            "spatial_merge_size": config.spatial_merge_size,
        },
        num_channels=config.num_channels,
        layer_norm_eps=config.layer_norm_eps,
        rope_theta=config.rope_theta,
        vision_segment_max_frames=config.vision_segment_max_frames,
    )
    return SimpleNamespace(
        huggingface_config=SimpleNamespace(vision_config=vision_config),
        _text_config=SimpleNamespace(hidden_size=config.text_hidden_size),
    )


def main() -> None:
    out, name = sys.argv[1:]
    if name == "minimax_m3_vision_preprocess":
        role = GraphRole.VISION_PREPROCESS
        spec = MiniMaxM3Model.vision_preprocess_spec(_model())
    else:
        assert name == "minimax_m3_vision_preprocess_video", name
        role = GraphRole.VISION_PREPROCESS_VIDEO
        spec = MiniMaxM3Model.vision_preprocess_video_spec(_model())
    assert spec is not None
    compiled = compile_and_init_graphs(
        InferenceSession(devices=[CPU()]), {role: spec}
    )
    compiled[role].export_mef(out)


if __name__ == "__main__":
    main()

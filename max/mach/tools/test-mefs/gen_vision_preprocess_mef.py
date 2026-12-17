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
"""Exports a Gemma 4, Qwen3.5 or GLM-5.3-Flash ``vision_preprocess`` or
``vision_preprocess_video`` graph as a CPU MEF, built by the model's own spec
method as ``max export`` builds the role, for the checkpoint settings Mach's
preprocessing goldens use.

Usage: ``gen_vision_preprocess_mef.py <out.mef> <graph>``, the graph named
``<family>_vision_preprocess[_video]``. MiniMax-M3's graphs build only on
Linux, so ``gen_minimax_m3_vision_preprocess_mef.py`` exports them.
"""

import json
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

from max.driver import CPU
from max.dtype import DType
from max.engine import InferenceSession
from max.pipelines.architectures.gemma4.model import Gemma3_MultiModalModel
from max.pipelines.architectures.gemma4.model_config import (
    Gemma4ForConditionalGenerationConfig,
)
from max.pipelines.architectures.glm5_next.arch import glm5_next_arch
from max.pipelines.architectures.qwen3_5.model import Qwen3_5Model
from max.pipelines.lib.graph_specs import (
    GraphRole,
    GraphSpec,
    compile_and_init_graphs,
)


def _gemma4(checkpoint: Path) -> tuple[Any, Any]:
    """Stand-ins for the pipeline config and model config Gemma 4's spec
    method reads: a checkpoint whose processor config takes the image
    processor's defaults."""
    (checkpoint / "processor_config.json").write_text(
        json.dumps({"image_processor": {}})
    )
    pipeline_config = SimpleNamespace(
        model=SimpleNamespace(
            model_path=str(checkpoint), huggingface_model_revision=None
        )
    )
    config = Mock(
        spec=Gemma4ForConditionalGenerationConfig,
        vision_config=SimpleNamespace(),
        unquantized_dtype=DType.bfloat16,
    )
    return pipeline_config, config


def _qwen3_5(_: Path) -> tuple[Any, Any]:
    """A stand-in for the pipeline config Qwen3.5's spec methods read, with
    the checkpoints' vision config."""
    pipeline_config = SimpleNamespace(
        model=SimpleNamespace(
            huggingface_config=SimpleNamespace(
                vision_config=SimpleNamespace(
                    patch_size=16,
                    temporal_patch_size=2,
                    spatial_merge_size=2,
                    num_position_embeddings=2304,
                )
            )
        )
    )
    return pipeline_config, None


# GLM-5.3-Flash's processor_config.json, whose sections the processors read.
_GLM5_NEXT_PROCESSOR_CONFIG = {
    "image_processor": {
        "do_rescale": True,
        "patch_expand_factor": 1,
        "merge_size": 2,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "temporal_patch_size": 2,
        "patch_size": 14,
        "min_image_tokens": 16,
        "max_image_tokens": 8000,
    },
    "video_processor": {"max_image_tokens": 240000, "fps": 2},
}


def _glm5_next(checkpoint: Path) -> tuple[Any, Any]:
    """Stand-ins for the pipeline config and model config GLM-5.3-Flash's
    registered tower reads: a checkpoint with the published processor
    config, and a config with a vision tower."""
    (checkpoint / "processor_config.json").write_text(
        json.dumps(_GLM5_NEXT_PROCESSOR_CONFIG)
    )
    pipeline_config = SimpleNamespace(
        model=SimpleNamespace(
            model_path=str(checkpoint), huggingface_model_revision=None
        )
    )
    return pipeline_config, SimpleNamespace(vision_config=object())


_GLM5_NEXT: Any = glm5_next_arch.pipeline_model

SPECS: dict[str, Callable[[Path], GraphSpec | None]] = {
    "gemma4_vision_preprocess": lambda d: (
        Gemma3_MultiModalModel.vision_preprocess_spec_for(*_gemma4(d))
    ),
    "qwen3_5_vision_preprocess": lambda d: (
        Qwen3_5Model.vision_preprocess_spec_for(*_qwen3_5(d))
    ),
    "qwen3_5_vision_preprocess_video": lambda d: (
        Qwen3_5Model.vision_preprocess_video_spec_for(*_qwen3_5(d))
    ),
    "glm5_next_vision_preprocess": lambda d: (
        _GLM5_NEXT.vision_preprocess_spec_for(*_glm5_next(d))
    ),
    "glm5_next_vision_preprocess_video": lambda d: (
        _GLM5_NEXT.vision_preprocess_video_spec_for(*_glm5_next(d))
    ),
}


def export(out: str, spec: GraphSpec | None) -> None:
    """Compiles a preprocessing role's graph for the CPU and writes its MEF."""
    assert spec is not None, "the stand-in model has no such graph"
    role = (
        GraphRole.VISION_PREPROCESS_VIDEO
        if spec.name.endswith("_video")
        else GraphRole.VISION_PREPROCESS
    )
    compiled = compile_and_init_graphs(
        InferenceSession(devices=[CPU()]), {role: spec}
    )
    compiled[role].export_mef(out)


def main() -> None:
    out, name = sys.argv[1:]
    with tempfile.TemporaryDirectory() as checkpoint:
        export(out, SPECS[name](Path(checkpoint)))


if __name__ == "__main__":
    main()

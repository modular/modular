# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""CPU-only snapshot of the vision metadata each model exports.

Mach lays out a model's media from the ``vision_config.json`` its artifact
carries rather than from its model registry, and its tests check each entry of
``testdata/vision_metadata.json``, one model's file, against the layout
profiles its router shares. Regenerate it deliberately with::

    UPDATE_VISION_METADATA_SNAPSHOT=1 ./bazelw test \
        //max/tests/tests/pipelines:test_vision_metadata \
        --test_env=UPDATE_VISION_METADATA_SNAPSHOT --strategy=TestRunner=local
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from max._artifact import ArtifactError
from max._artifact.export import model_artifact
from max._artifact.pipeline_modules import PipelineModules
from max._artifact.value_types import ArtifactFile
from max._artifact.vision import DeepseekV41Letterbox, VisionMetadata
from max.pipelines.architectures.deepseekV41_modulev3.registration import (
    DeepseekV41VisionEncoder,
    deepseek_v41_vision_metadata,
)
from max.pipelines.architectures.gemma4.image_processor import (
    Gemma4ImageProcessor,
)
from max.pipelines.architectures.gemma4.video_processor import (
    Gemma4VideoProcessor,
)
from max.pipelines.architectures.gemma4.vision_model.vision_spec import (
    gemma4_vision_metadata,
)
from max.pipelines.architectures.glm5_next.vision.artifact import (
    glm5_next_media_layout,
)
from max.pipelines.architectures.hy_v4.image_processor import (
    HYV4VLImageProcessor,
)
from max.pipelines.architectures.hy_v4.vision_preprocess import (
    vision_metadata as hy_v4_vl_vision_metadata,
)
from max.pipelines.architectures.muse_glimmer.image_processor import (
    MuseGlimmerImageProcessor,
)
from max.pipelines.architectures.muse_glimmer.modules import (
    muse_glimmer_vision_metadata,
)
from max.pipelines.architectures.qwen3_5.model import qwen3_5_vision_metadata

_SNAPSHOT = Path(__file__).parent / "testdata" / "vision_metadata.json"


def _config(**attrs: object) -> Any:
    return SimpleNamespace(**attrs)


def _gemma4(config: Any) -> VisionMetadata | None:
    return gemma4_vision_metadata(
        config, Gemma4ImageProcessor(), Gemma4VideoProcessor()
    )


def _gemma4_31b() -> VisionMetadata | None:
    """The ids `google/gemma-4-31B-it`'s `config.json` states, at the
    processors' default budgets."""
    return _gemma4(
        _config(
            vision_config=_config(patch_size=16, pooling_kernel_size=3),
            image_token_id=258_880,
            video_token_id=258_884,
            boi_token_id=255_999,
            eoi_token_id=258_882,
        )
    )


def _qwen3_5() -> VisionMetadata | None:
    """The ids `RadixArk/Qwen3.8-27B-NVFP4`'s `config.json` states."""
    return qwen3_5_vision_metadata(
        _config(
            vision_config=_config(
                patch_size=16, spatial_merge_size=2, temporal_patch_size=2
            ),
            image_token_id=248_056,
            video_token_id=248_057,
            vision_start_token_id=248_053,
            vision_end_token_id=248_054,
        )
    )


# `zai-org/GLM-5.3-Flash`'s `processor_config.json`, the keys MAX reads.
_GLM5_NEXT_PROCESSOR_CONFIG = {
    section: {
        "merge_size": 2,
        "temporal_patch_size": 2,
        "patch_size": 14,
        "min_image_tokens": 16,
        "max_image_tokens": tokens,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    }
    for section, tokens in (
        ("image_processor", 8000),
        ("video_processor", 240000),
    )
}


def _glm5_next() -> VisionMetadata:
    """The ids `zai-org/GLM-5.3-Flash`'s `config.json` states, at the
    serving default of 8192 batch input tokens."""
    return glm5_next_media_layout(
        _config(
            image_token_id=154_854,
            image_start_token_id=154_830,
            image_end_token_id=154_831,
            video_start_token_id=154_832,
            video_end_token_id=154_833,
        ),
        _GLM5_NEXT_PROCESSOR_CONFIG,
        8192,
    )


def _muse_glimmer() -> VisionMetadata | None:
    """The ids and processor block `meta-models/Muse-Glimmer-30B` states."""
    return muse_glimmer_vision_metadata(
        MuseGlimmerImageProcessor(
            {
                "patch_size": 14,
                "merge_size": 2,
                "temporal_patch_size": 2,
                "max_image_tokens": 4096,
                "rescale_factor": 0.00392156862745098,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            }
        ),
        image_token_id=200_092,
        image_start_id=200_080,
        image_end_id=200_081,
    )


def _deepseek_v41() -> VisionMetadata | None:
    """The values `deepseek-ai/DeepSeek-V4.1-Flash-1017`'s `config.json`
    states."""
    return deepseek_v41_vision_metadata(
        _config(
            vision_config=_config(
                patch_size=14,
                downsample_ratio=3,
                min_pixels=295_936,
                max_image_tokens=1024,
                max_wh_ratio=None,
            ),
            image_token_id=129_264,
        )
    )


def _hy_v4_vl() -> VisionMetadata | None:
    """The ids and processor block `tencent/Hy4-FP8` states."""
    return hy_v4_vl_vision_metadata(
        _config(
            model=_config(
                huggingface_config=_config(
                    image_token_id=120_120,
                    image_start_token_id=120_118,
                    image_end_token_id=120_119,
                )
            )
        ),
        HYV4VLImageProcessor(
            patch_size=16,
            merge_size=2,
            min_pixels=4096,
            max_pixels=4_194_304,
            image_mean=(0.5, 0.5, 0.5),
            image_std=(0.5, 0.5, 0.5),
            rescale_factor=0.00392156862745098,
        ),
    )


_CASES: dict[str, Callable[[], VisionMetadata | None]] = {
    "gemma4": _gemma4_31b,
    "glm5_next": _glm5_next,
    "muse_glimmer": _muse_glimmer,
    "qwen3_5": _qwen3_5,
    "deepseek_v41": _deepseek_v41,
    "hy_v4_vl": _hy_v4_vl,
}


def _encode(name: str) -> object:
    """Returns the decoded ``vision_config.json`` the case writes."""
    metadata = _CASES[name]()
    assert metadata is not None
    file = metadata.__serialize__()["config"]
    assert isinstance(file, ArtifactFile)
    assert file.name == "vision_config.json"
    assert isinstance(file.content, str)
    return json.loads(file.content)


def test_snapshot_covers_every_case() -> None:
    if os.environ.get("UPDATE_VISION_METADATA_SNAPSHOT"):
        cases = {name: _encode(name) for name in _CASES}
        _SNAPSHOT.resolve().write_text(json.dumps(cases, indent=2) + "\n")
    assert set(json.loads(_SNAPSHOT.read_text())) == set(_CASES)


@pytest.mark.parametrize("name", list(_CASES))
def test_vision_metadata_matches_snapshot(name: str) -> None:
    assert _encode(name) == json.loads(_SNAPSHOT.read_text())[name]


@pytest.mark.parametrize("name", list(_CASES))
def test_vision_metadata_round_trips(name: str, tmp_path: Path) -> None:
    metadata = _CASES[name]()
    assert metadata is not None
    serialized = metadata.__serialize__()
    assert VisionMetadata.__deserialize__(serialized) == metadata
    # Read from an artifact, the file's content is its path.
    file = serialized["config"]
    assert isinstance(file, ArtifactFile)
    path = tmp_path / file.name
    file.write_to(path)
    stored = {"config": ArtifactFile(file.name, path)}
    assert VisionMetadata.__deserialize__(stored) == metadata


def test_a_text_only_checkpoint_has_no_vision_metadata() -> None:
    assert _gemma4(_config(vision_config=None)) is None
    assert qwen3_5_vision_metadata(_config()) is None


@pytest.mark.parametrize(
    ("min_pixels", "max_span_tokens"),
    [(0, 4), (64 * 1024 * 1024, 2**32 - 1)],
)
def test_the_deepseek_v41_letterbox_takes_what_mach_takes(
    min_pixels: int, max_span_tokens: int
) -> None:
    DeepseekV41Letterbox(min_pixels=min_pixels, max_span_tokens=max_span_tokens)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("min_pixels", -1),
        ("min_pixels", 64 * 1024 * 1024 + 1),
        ("min_pixels", True),
        ("min_pixels", 1.0),
        ("max_span_tokens", 3),
        ("max_span_tokens", 2**32),
        ("max_span_tokens", True),
    ],
)
def test_the_deepseek_v41_letterbox_refuses_what_mach_refuses(
    field: str, value: object
) -> None:
    """Values past Mach's checks or its u64 and u32 fields would export a
    file Mach refuses at boot."""
    fields: dict[str, Any] = {"min_pixels": 295_936, "max_span_tokens": 1024}
    fields[field] = value
    with pytest.raises(ValueError, match=field):
        DeepseekV41Letterbox(**fields)


def test_export_refuses_the_deepseek_v41_layout_without_preprocessing() -> None:
    """V4.1 declares its image layout but no ``vision_preprocess`` graph, so
    ``max export`` refuses its vision graph."""
    assert not hasattr(DeepseekV41VisionEncoder, "vision_preprocess_spec")
    pipeline_model = _config(
        vision_metadata=_deepseek_v41,
        vision_preprocess_spec=lambda: None,
        vision_preprocess_video_spec=lambda: None,
    )
    graphs = PipelineModules({"decoder": _config(), "vision": _config()})
    with pytest.raises(ArtifactError, match="no vision_preprocess graph"):
        model_artifact(graphs, pipeline_model, None)

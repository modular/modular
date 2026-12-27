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
from max._artifact.vision import (
    DeepseekV41Letterbox,
    Lfm2VlTiles,
    VisionMetadata,
)
from max.pipelines.architectures.deepseekV41.registration import (
    deepseek_v41_vision_metadata,
)
from max.pipelines.architectures.gemma4_modulev3.image_processor import (
    Gemma4ImageProcessor,
)
from max.pipelines.architectures.gemma4_modulev3.video_processor import (
    Gemma4VideoProcessor,
)
from max.pipelines.architectures.gemma4_modulev3.vision_model.vision_spec import (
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
from max.pipelines.architectures.lfm2_vl.vision_preprocess import (
    Lfm2VlProcessorConfig,
    lfm2_vl_vision_metadata,
    tile_marker,
)
from max.pipelines.architectures.muse_glimmer.image_processor import (
    MuseGlimmerImageProcessor,
)
from max.pipelines.architectures.muse_glimmer.modules import (
    muse_glimmer_vision_metadata,
)
from max.pipelines.architectures.qwen3_5_modulev3.vision.preprocess import (
    qwen3_5_vision_metadata,
)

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


class _Lfm2VlTokenizer:
    """`LiquidAI/d1-3B`'s ids for the markers the layout resolves."""

    def __init__(self, ids: dict[str, int]) -> None:
        self.ids = ids

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        assert not add_special_tokens
        return [self.ids[text]]


def _d1_3b_tokenizer() -> _Lfm2VlTokenizer:
    tiles = {
        tile_marker(row, col): 124_908 + (row - 1) * 10 + (col - 1)
        for row in range(1, 11)
        for col in range(1, 11)
    }
    return _Lfm2VlTokenizer(
        {
            "<|image_start|>": 125_009,
            "<|image_end|>": 125_010,
            "<|img_thumbnail|>": 125_008,
            **tiles,
        }
    )


# The `image_processor` section of `LiquidAI/d1-3B`'s `processor_config.json`,
# the fields the layout reads. Its `config.json` repeats them at the top level.
_D1_3B_IMAGE_PROCESSOR: dict[str, object] = {
    "encoder_patch_size": 16,
    "downsample_factor": 2,
    "min_image_tokens": 64,
    "max_image_tokens": 256,
    "min_tiles": 2,
    "max_tiles": 10,
    "tile_size": 512,
    "max_pixels_tolerance": 2.0,
    "do_image_splitting": True,
    "use_thumbnail": True,
}


def _d1_3b_tower(**overrides: object) -> Any:
    """The `config.json` fields of `LiquidAI/d1-3B` the vision layout reads."""
    fields: dict[str, object] = {
        "image_token_id": 124_907,
        "vision_position_grid": 16,
        "patch_size": 16,
        "downsample_factor": 2,
    }
    return _config(**{**fields, **overrides})


def _lfm2_vl_config(**json_settings: object) -> VisionMetadata:
    """d1-3B's metadata with ``json_settings`` replacing its processor's."""
    image_processor = {**_D1_3B_IMAGE_PROCESSOR, **json_settings}
    return lfm2_vl_vision_metadata(
        Lfm2VlProcessorConfig.from_checkpoint_files(
            image_processor,
            _config(**image_processor, use_image_special_tokens=True),
        ),
        _d1_3b_tower(),
        _d1_3b_tokenizer(),
        max_images=1,
    )


def _lfm2_vl() -> VisionMetadata:
    """The values `LiquidAI/d1-3B`'s processor config and tokenizer state."""
    return _lfm2_vl_config()


def test_lfm2_vl_reads_the_processor_config_before_config_json() -> None:
    processor = Lfm2VlProcessorConfig.from_checkpoint_files(
        {**_D1_3B_IMAGE_PROCESSOR, "max_tiles": 4},
        _config(**_D1_3B_IMAGE_PROCESSOR, use_image_special_tokens=True),
    )
    assert processor.max_tiles == 4


def test_lfm2_vl_reads_the_checkpoints_processor_config(
    tmp_path: Path,
) -> None:
    (tmp_path / "processor_config.json").write_text(
        json.dumps(
            {"image_processor": {**_D1_3B_IMAGE_PROCESSOR, "max_tiles": 4}}
        )
    )
    config = _config(**_D1_3B_IMAGE_PROCESSOR, use_image_special_tokens=True)
    processor = Lfm2VlProcessorConfig.from_checkpoint(
        str(tmp_path), None, config
    )
    assert processor.max_tiles == 4


def test_lfm2_vl_falls_back_to_config_json_without_a_processor_config(
    tmp_path: Path,
) -> None:
    config = _config(**_D1_3B_IMAGE_PROCESSOR, use_image_special_tokens=True)
    processor = Lfm2VlProcessorConfig.from_checkpoint(
        str(tmp_path), None, config
    )
    assert processor.max_tiles == 10


def test_lfm2_vl_refuses_a_setting_neither_file_sets() -> None:
    image_processor = dict(_D1_3B_IMAGE_PROCESSOR)
    del image_processor["tile_size"]
    with pytest.raises(ValueError, match="tile_size"):
        Lfm2VlProcessorConfig.from_checkpoint_files(
            image_processor,
            _config(use_image_special_tokens=True),
        )


def test_lfm2_vl_refuses_a_marker_table_with_a_gap() -> None:
    tokenizer = _d1_3b_tokenizer()
    tokenizer.ids[tile_marker(3, 4)] += 1
    with pytest.raises(ValueError, match="contiguous"):
        lfm2_vl_vision_metadata(
            Lfm2VlProcessorConfig(),
            _d1_3b_tower(),
            tokenizer,
            max_images=1,
        )


def test_lfm2_vl_refuses_a_split_image_without_a_thumbnail() -> None:
    with pytest.raises(ValueError, match="use_thumbnail"):
        lfm2_vl_vision_metadata(
            Lfm2VlProcessorConfig(use_thumbnail=False),
            _d1_3b_tower(),
            _d1_3b_tokenizer(),
            max_images=1,
        )


def test_lfm2_vl_refuses_a_span_without_markers() -> None:
    with pytest.raises(ValueError, match="use_image_special_tokens"):
        lfm2_vl_vision_metadata(
            Lfm2VlProcessorConfig(use_image_special_tokens=False),
            _d1_3b_tower(),
            _d1_3b_tokenizer(),
            max_images=1,
        )


class _SplitThumbnailTokenizer(_Lfm2VlTokenizer):
    """Encodes the thumbnail marker to two tokens."""

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        ids = super().encode(text, add_special_tokens=add_special_tokens)
        return ids * 2 if text == "<|img_thumbnail|>" else ids


def test_lfm2_vl_refuses_a_marker_of_more_than_one_token() -> None:
    tokenizer = _SplitThumbnailTokenizer(_d1_3b_tokenizer().ids)
    with pytest.raises(ValueError, match="not one token"):
        lfm2_vl_vision_metadata(
            Lfm2VlProcessorConfig(),
            _d1_3b_tower(),
            tokenizer,
            max_images=1,
        )


@pytest.mark.parametrize(
    ("setting", "value", "match"),
    [
        ("max_tiles", 2.5, "max_tiles"),
        ("max_tiles", True, "max_tiles"),
        ("use_thumbnail", 1, "use_thumbnail"),
        ("max_pixels_tolerance", "2.0", "max_pixels_tolerance"),
        ("max_pixels_tolerance", True, "max_pixels_tolerance"),
    ],
)
def test_lfm2_vl_refuses_a_setting_of_the_wrong_type(
    setting: str, value: object, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        _lfm2_vl_config(**{setting: value})


@pytest.mark.parametrize(
    ("tower", "settings", "match"),
    [
        ({"patch_size": 14}, {}, "encoder_patch_size"),
        ({"downsample_factor": 4}, {}, "downsample_factor"),
        ({"downsample_factor": 4}, {"downsample_factor": 4}, "is not 2"),
        ({}, {"tile_size": 500}, "tile_size"),
    ],
)
def test_lfm2_vl_refuses_a_processor_the_tower_disagrees_with(
    tower: dict[str, object], settings: dict[str, object], match: str
) -> None:
    """The layout reads the processor's sizes and the tower reads
    ``config.json``'s, so a mismatch would serve a wrong layout."""
    image_processor = {**_D1_3B_IMAGE_PROCESSOR, **settings}
    with pytest.raises(ValueError, match=match):
        lfm2_vl_vision_metadata(
            Lfm2VlProcessorConfig.from_checkpoint_files(
                image_processor,
                _config(**image_processor, use_image_special_tokens=True),
            ),
            _d1_3b_tower(**tower),
            _d1_3b_tokenizer(),
            max_images=1,
        )


def test_lfm2_vl_without_splitting_serves_one_run() -> None:
    """``do_image_splitting=False`` is the one path to Mach's unsplit
    (``max_tiles == 1``) layout: a one-column marker table, and no
    thumbnail needed."""
    metadata = _lfm2_vl_config(do_image_splitting=False, use_thumbnail=False)
    file = metadata.__serialize__()["config"]
    assert isinstance(file, ArtifactFile)
    assert isinstance(file.content, str)
    strategy = json.loads(file.content)["image"]["strategy"]
    assert strategy["min_tiles"] == 1
    assert strategy["max_tiles"] == 1
    assert strategy["tile_marker_stride"] == 1
    assert strategy["tile_marker_base"] == 124_908


_D1_3B_TILES: dict[str, int] = {
    "min_image_tokens": 64,
    "max_image_tokens": 256,
    "split_pixels": 524_288,
    "min_tiles": 2,
    "max_tiles": 10,
    "tile_size": 512,
    "tile_marker_base": 124_908,
    "tile_marker_stride": 10,
    "thumbnail_marker": 125_008,
}


def test_the_lfm2_vl_tiles_take_d1_3bs_values() -> None:
    Lfm2VlTiles(**_D1_3B_TILES)


@pytest.mark.parametrize(
    ("changes", "match"),
    [
        ({"split_pixels": 2**64}, "split_pixels"),
        ({"max_image_tokens": 0}, "max_image_tokens"),
        ({"tile_size": True}, "tile_size"),
        ({"thumbnail_marker": 2**31}, "thumbnail_marker"),
        ({"max_tiles": 65, "tile_marker_stride": 65}, "max_tiles"),
        ({"min_image_tokens": 300}, "image token range"),
        ({"min_tiles": 11}, "tile range"),
        ({"min_tiles": 1}, "1x1 split"),
        ({"tile_marker_stride": 9}, "tile_marker_stride"),
        ({"tile_marker_base": 2**31 - 50}, "past i32"),
    ],
)
def test_the_lfm2_vl_tiles_refuse_what_mach_refuses(
    changes: dict[str, object], match: str
) -> None:
    """Values past Mach's ``check_lfm2_vl_tiles`` or its field widths would
    export a file Mach refuses at boot."""
    fields: dict[str, Any] = {**_D1_3B_TILES, **changes}
    with pytest.raises(ValueError, match=match):
        Lfm2VlTiles(**fields)


_CASES: dict[str, Callable[[], VisionMetadata | None]] = {
    "gemma4": _gemma4_31b,
    "glm5_next": _glm5_next,
    "muse_glimmer": _muse_glimmer,
    "qwen3_5": _qwen3_5,
    "deepseek_v41": _deepseek_v41,
    "hy_v4_vl": _hy_v4_vl,
    "lfm2_vl": _lfm2_vl,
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


def test_export_refuses_a_declared_layout_without_preprocessing() -> None:
    """A model that declares V4.1's image layout but returns no
    ``vision_preprocess`` graph has its vision graph refused by
    ``max export``."""
    pipeline_model = _config(
        vision_metadata=_deepseek_v41,
        vision_preprocess_spec=lambda: None,
        vision_preprocess_video_spec=lambda: None,
    )
    graphs = PipelineModules({"decoder": _config(), "vision": _config()})
    with pytest.raises(ArtifactError, match="no vision_preprocess graph"):
        model_artifact(graphs, pipeline_model, None)

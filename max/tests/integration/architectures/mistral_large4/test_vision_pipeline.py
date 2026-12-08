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
"""Mistral Large 4's vision pipeline: registration, preprocessing, wiring.

* the architecture registers its decoder and vision tower by role, the
  vision tokenizer, the vision context and image input, and its batch
  processor implements the ``SupportsVisionEncoding`` protocol the pipeline's
  vision cache drives;
* the processor grows each image placeholder into rows of image tokens
  closed by break tokens and one end token, sizes like the HF reference
  (shrink past 1540 with floor, round every side up to a token multiple,
  never upscale), and its token layout is exact against the S1 golden
  prompts, through the real tokenizer, wherever the fixture is present;
* the vision encoder cache is enabled: the arch config sizes its worst-case
  entry, so the pipeline reserves a budget instead of silently re-encoding;
* the decoder declares the image rows only when the tower is built, which a
  pipeline artifact and the fused DSpark graph don't, and a checkpoint
  without a tower is refused while it loads.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.legacy.transformer import ReturnLogits
from max.pipelines.architectures.mistral_large4_modulev3.arch import (
    mistral_large4_modulev3_arch,
)
from max.pipelines.architectures.mistral_large4_modulev3.batch_processor import (
    MistralLarge4BatchProcessor,
)
from max.pipelines.architectures.mistral_large4_modulev3.config import (
    MistralLarge4Config,
    build_kv_params,
)
from max.pipelines.architectures.mistral_large4_modulev3.context import (
    MistralLarge4VisionContext,
)
from max.pipelines.architectures.mistral_large4_modulev3.model_config import (
    MistralLarge4NormalizedConfig,
)
from max.pipelines.architectures.mistral_large4_modulev3.modules import (
    MistralLarge4Decoder,
    MistralLarge4VisionTower,
)
from max.pipelines.architectures.mistral_large4_modulev3.processor import (
    MistralLarge4Processor,
)
from max.pipelines.architectures.mistral_large4_modulev3.tokenizer import (
    MistralLarge4VisionTokenizer,
)
from max.pipelines.architectures.mistral_large4_modulev3.vision import (
    MistralLarge4VisionConfig,
)
from max.pipelines.context import TextAndVisionContext
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.graph_specs import GraphRole
from max.pipelines.lib.interfaces import arch_has_vision_tower
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.pipelines.lib.memory_plan import _vision_row, vision_cache_plan
from max.pipelines.lib.vision_encoder_cache import (
    SupportsVisionEncoding,
    VisionEncoderCache,
)
from max.pipelines.modeling.types import InputModality
from max.tensor.sharding import DeviceMesh
from safetensors import safe_open
from transformers import PretrainedConfig

_TESTDATA = Path("max/tests/integration/architectures/mistral_large4/testdata")
FIXTURE_ROOT = Path(
    os.environ.get("M4_FIXTURE_ROOT", "/home/ubuntu/m4-fixture")
)
MODELS_ROOT = Path(os.environ.get("M4_MODELS_ROOT", "/home/ubuntu/models"))
GOLDEN = FIXTURE_ROOT / "golden" / "vision" / "bf16"
CKPT = MODELS_ROOT / "Mistral-Large-4-mini-NVFP4"

# The processor constants, as the checkpoint's processor_config.json spells
# them: one image token covers a merged 2x2 square of 14-pixel patches.
PROCESSOR_CONFIG = {
    "image_token": "[IMG]",
    "image_break_token": "[IMG_BREAK]",
    "image_end_token": "[IMG_END]",
    "patch_size": 14,
    "spatial_merge_size": 2,
    "image_processor": {
        "size": {"longest_edge": 1540},
        "resample": 3,
        "rescale_factor": 0.00392156862745098,
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
    },
}

# The checkpoint's vision geometry, as test_vision_graph pins it against the
# committed headers.
VISION_CONFIG = MistralLarge4VisionConfig(
    dtype=DType.bfloat16,
    num_channels=3,
    patch_size=14,
    image_size=1540,
    vision_hidden_size=2048,
    vision_num_attention_heads=16,
    vision_head_dim=128,
    vision_rope_theta=10000.0,
    vision_num_hidden_layers=30,
    vision_intermediate_size=6144,
    spatial_merge_size=2,
    hidden_size=6144,
    rms_norm_eps=1e-5,
)

_TOKEN_IDS = {"[IMG]": 10, "[IMG_BREAK]": 12, "[IMG_END]": 13}


class _StubDelegate:
    """The token ids a processor needs, without a tokenizer behind them."""

    def convert_tokens_to_ids(self, tokens: list[str]) -> list[int]:
        return [_TOKEN_IDS[token] for token in tokens]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        # One token per character, with the placeholder tokens recognized
        # whole, as a real tokenizer maps them.
        ids: list[int] = []
        i = 0
        while i < len(text):
            for token, token_id in _TOKEN_IDS.items():
                if text.startswith(token, i):
                    ids.append(token_id)
                    i += len(token)
                    break
            else:
                ids.append(ord(text[i]) % 256)
                i += 1
        return ids


def _processor() -> MistralLarge4Processor:
    return MistralLarge4Processor(_StubDelegate(), PROCESSOR_CONFIG)


def test_the_architecture_registers_the_vision_pipeline() -> None:
    """The arch serves text and image through the vision tokenizer."""
    assert mistral_large4_modulev3_arch.input_modalities == {
        InputModality.TEXT,
        InputModality.IMAGE,
    }
    assert (
        mistral_large4_modulev3_arch.tokenizer is MistralLarge4VisionTokenizer
    )
    assert (
        mistral_large4_modulev3_arch.context_type is MistralLarge4VisionContext
    )
    assert issubclass(MistralLarge4VisionContext, TextAndVisionContext)
    # The decoder and the tower register by role, and the batch processor
    # encodes the images the pipeline's vision cache selects.
    assert mistral_large4_modulev3_arch.modules == {
        GraphRole.DECODER: MistralLarge4Decoder,
        GraphRole.VISION: MistralLarge4VisionTower,
    }
    assert issubclass(MistralLarge4BatchProcessor, SupportsVisionEncoding)


def test_the_context_stores_its_own_scatter_indices() -> None:
    """The stored indices shadow the span-derived property.

    An image span holds break and end tokens, which embed as text, so the
    scatter indices are the image tokens' own positions -- not every
    position of the span.
    """
    context = MistralLarge4VisionContext.new_padding_context(
        max_length=16, model_name="m"
    )
    assert context.image_token_indices.shape == (0,)
    context.image_token_indices = np.array([3, 7], dtype=np.int32)
    np.testing.assert_array_equal(
        context.image_token_indices, np.array([3, 7], dtype=np.int32)
    )


def test_the_processor_grows_each_placeholder_into_rows() -> None:
    """Rows of image tokens, break separators, one end token; pixels [3,H,W].

    A 56x56 image is two token rows of two image tokens: one break token
    after the first row, the end token where the last row's break would be.
    """
    from PIL import Image

    processor = _processor()
    image = Image.new("RGB", (56, 56))
    processed = processor(text="[IMG]", images=[image])
    ids = processed["input_ids"][0]
    assert ids == [10, 10, 12, 10, 10, 13]
    pixels = processed["pixel_values"][0][0]
    assert pixels.shape == (3, 56, 56)
    assert pixels.dtype == np.float32
    # Two placeholders take two images, in order: each 56x56 image grows
    # into two rows of two image tokens.
    two = processor(text="[IMG] and [IMG]", images=[image, image])
    assert two["input_ids"][0].count(10) == 8
    assert two["input_ids"][0].count(13) == 2
    with pytest.raises(ValueError):
        processor(text="[IMG] and [IMG]", images=[image])


@pytest.mark.parametrize(
    ("original", "resized"),
    [
        ((20, 20), (28, 28)),
        ((500, 333), (504, 336)),
        ((1536, 2048), (1176, 1540)),
        ((1540, 1540), (1540, 1540)),
        ((56, 56), (56, 56)),
        ((57, 57), (84, 84)),
    ],
    ids=["c1", "c2", "c3", "c4", "c5", "c6"],
)
def test_the_processor_resizes_like_the_reference(
    original: tuple[int, int], resized: tuple[int, int]
) -> None:
    """The S1 golden sizing table: shrink past 1540 with floor, round every
    side up to a 28-pixel token, never upscale."""
    assert _processor()._resized_shape(*original) == resized


def _golden_cases() -> list[dict[str, Any]]:
    manifest_path = GOLDEN / "manifest.json"
    if not manifest_path.is_file():
        # Without the fixture there is no case to parametrize with; an
        # empty set skips these tests instead of failing at collection.
        return []
    manifest = json.loads(manifest_path.read_text())
    cases = manifest["cases"]
    if isinstance(cases, dict):
        cases = list(cases.values())
    assert cases, f"{GOLDEN} holds no golden case"
    return cases


def _golden_array(case_id: str, stem: str, key: str) -> np.ndarray:
    path = GOLDEN / f"{case_id}.{stem}.safetensors"
    with safe_open(str(path), "numpy") as handle:
        return np.asarray(handle.get_tensor(key))


def _fake_pipeline_config() -> Any:
    """The config reads a tokenizer performs, over a text-only pipeline."""
    return SimpleNamespace(
        model=SimpleNamespace(
            kv_cache=SimpleNamespace(enable_prefix_caching=False),
            huggingface_config=PretrainedConfig(
                eos_token_id=None,
                text_config=PretrainedConfig(vocab_size=204800),
            ),
            generation_config=SimpleNamespace(eos_token_id=None),
        ),
        draft_model=None,
    )


def _image_request(case: dict[str, Any]) -> Any:
    """A chat request carrying the case's golden PNG images."""
    from max.pipelines.modeling.types import TextGenerationRequest
    from PIL import Image

    paths = [
        GOLDEN.parent / "images" / f"{name}.png" for name in case["images"]
    ]
    images = [Image.open(path) for path in paths]
    content: list[dict[str, str]] = [{"type": "image"} for _ in images]
    content.append({"type": "text", "text": case["text"]})
    conversation = [{"role": "user", "content": content}]
    return TextGenerationRequest(
        request_id="req-" + case["id"],
        model_name="m",
        messages=cast(Any, conversation),
        # The base tokenizer gates on `images` holding the encoded bytes;
        # the pre-decoded PIL objects ride beside them.
        images=[path.read_bytes() for path in paths],
        decoded_images=cast(Any, images),
    )


@pytest.fixture(scope="module")
def fixture_tokenizer() -> MistralLarge4VisionTokenizer | None:
    """The tokenizer over the fixture checkpoint's own files, when present."""
    if not (CKPT / "tokenizer.json").is_file() or not GOLDEN.is_dir():
        return None
    return MistralLarge4VisionTokenizer(str(CKPT), _fake_pipeline_config())


@pytest.mark.skipif(
    not (CKPT / "tokenizer.json").is_file() or not GOLDEN.is_dir(),
    reason="the fixture checkpoint or the S1 goldens are not on this box",
)
@pytest.mark.parametrize(
    "case",
    _golden_cases(),
    ids=lambda case: case["id"] if isinstance(case, dict) else "none",
)
def test_the_token_layout_matches_the_s1_goldens(
    case: dict[str, Any], fixture_tokenizer: MistralLarge4VisionTokenizer
) -> None:
    """The whole tokenizer path, exact against the reference record.

    The chat template renders the case's messages, the processor grows the
    placeholders, and the context records the image spans and the image
    tokens' own positions -- every one of which the S1 golden run recorded.
    """
    tokenizer = fixture_tokenizer
    context = asyncio.run(tokenizer.new_context(_image_request(case)))

    golden_ids = _golden_array(case["id"], "inputs", "input_ids")
    tokens = np.asarray(context.tokens.all)
    assert tokens.shape == golden_ids.shape, "token count"
    np.testing.assert_array_equal(tokens, golden_ids)

    pos_image = _golden_array(case["id"], "tokens", "pos_image")
    np.testing.assert_array_equal(
        np.asarray(context.image_token_indices, dtype=pos_image.dtype),
        pos_image,
    )

    sizes = _golden_array(case["id"], "inputs", "image_sizes")
    rows = _golden_array(case["id"], "embeddings", "per_image_rows")
    assert len(context.images) == len(sizes)
    total_rows = 0
    for image, (height, width), count in zip(
        context.images, sizes, rows, strict=True
    ):
        assert image.pixel_values.shape == (3, int(height), int(width))
        assert image.num_embedding_rows == int(count)
        assert image.image_hash is not None
        span = tokens[image.start_idx : image.end_idx]
        # The span holds the image tokens plus one separator per row but
        # the last; the end token sits outside, after the span.
        assert (span == 10).sum() == int(count)
        assert (span == 12).sum() == int(height) // 28 - 1
        assert tokens[image.end_idx] == 13
        total_rows += int(count)
    assert total_rows == int(pos_image.shape[0])
    assert context.needs_vision_encoding


@pytest.mark.skipif(
    not GOLDEN.is_dir(),
    reason="the S1 goldens are not on this box",
)
@pytest.mark.parametrize(
    "case",
    _golden_cases(),
    ids=lambda case: case["id"] if isinstance(case, dict) else "none",
)
def test_the_processor_pixels_match_the_goldens(case: dict[str, Any]) -> None:
    """The pixel path measured against the S1 golden pixel arrays.

    An image that keeps its size agrees with the recorded pixels to
    float32 rounding (the reference normalize rounds differently by at
    most 2 ulp, whichever order the two paths round in); a resized image
    carries the PIL-versus-torchvision bicubic delta, bounded far under
    what a wrong mean, std, rescale or channel order would show. A ragged
    golden batch records a padded rectangle; the image owns the leading
    window of it.
    """
    from PIL import Image

    processor = _processor()
    golden_px = _golden_array(case["id"], "inputs", "pixel_values")
    sizes = _golden_array(case["id"], "inputs", "image_sizes")
    per_golden = (
        [golden_px[i] for i in range(golden_px.shape[0])]
        if golden_px.ndim == 4
        else [golden_px]
    )
    paths = [
        GOLDEN.parent / "images" / f"{name}.png" for name in case["images"]
    ]
    for path, size, golden in zip(paths, sizes, per_golden, strict=True):
        image = Image.open(path)
        ours = processor._pixels(image)
        height, width = int(size[0]), int(size[1])
        assert ours.shape == (3, height, width), case["id"]
        window = golden[:, :height, :width]
        max_diff = float(
            np.abs(ours.astype(np.float64) - window.astype(np.float64)).max()
        )
        if processor._resized_shape(image.height, image.width) == (
            image.height,
            image.width,
        ):
            np.testing.assert_allclose(ours, window, rtol=0, atol=1e-6)
        else:
            print(
                f"{case['id']}: resized-image pixel maxdiff {max_diff:.2e}",
                flush=True,
            )
            assert max_diff <= 0.05, case["id"]


def _vision_hf_config() -> Any:
    """The multimodal HF config shape the vision-cache facts read."""
    return PretrainedConfig(
        text_config=PretrainedConfig(hidden_size=6144),
        vision_config=PretrainedConfig(patch_size=14, image_size=1540),
        spatial_merge_size=2,
    )


def test_ml4_reserves_a_vision_encoder_cache() -> None:
    """Both vision-cache facts published, so the cache runs enabled.

    ``arch_has_vision_tower`` needs the per-entry estimate beside the row
    spec; without the estimate the pipeline would serve with the cache
    silently disabled -- every chunked-prefill chunk of an image prompt
    re-running the tower, every request re-encoding its images. The worst
    case is the largest image the processor admits: 1540 pixels on a side
    is 110 patches of 14, 55x55 merged rows, one BF16 row each at the text
    hidden width.
    """
    hf_config = _vision_hf_config()
    tokens_per_side = 1540 // (14 * 2)
    entry = MistralLarge4Config.estimate_vision_cache_entry_bytes(hf_config)
    assert entry == tokens_per_side**2 * 6144 * 2
    assert entry > 0
    assert arch_has_vision_tower(MistralLarge4Config, hf_config)

    # The stubs carry only the fields the planner reads; the calls are the
    # production ones, so the arguments stay Any for the stub block.
    arch: Any = SimpleNamespace(
        name="MistralLarge4ForConditionalGeneration_ModuleV3",
        config=MistralLarge4Config,
    )
    pipeline_config: Any = SimpleNamespace(
        runtime=SimpleNamespace(vision_cache_utilization=0.05),
        model=SimpleNamespace(huggingface_config=hf_config),
    )
    row = _vision_row(pipeline_config, arch)
    reserved, plan = vision_cache_plan(
        pipeline_config,
        row,
        cache_bytes=256 * 1024**2,
        n_devices=1,
    )
    assert reserved > 0
    assert plan is not None
    cache: VisionEncoderCache[Any] = VisionEncoderCache(plan, devices=[CPU()])
    assert cache.enabled


def _params() -> dict[str, Any]:
    """The checkpoint's own geometry, cut down to two text layers."""
    params = copy.deepcopy(
        json.loads((_TESTDATA / "ml4_nvfp4_params.json").read_text())
    )
    params["n_layers"] = 2
    params["nope"] = "rope,rope"
    dsa = params["dsa"]
    dsa["sharing"] = "full,full"
    kv_sharing = params["kv_sharing"]
    kv_sharing["source_layers_str"] = "0,1"
    moe = params["moe"]
    moe["first_k_dense_replace"] = 1
    return params


def _config(vision: MistralLarge4VisionConfig | None) -> MistralLarge4Config:
    """A two-layer config over one device, with or without the tower."""
    normalized = MistralLarge4NormalizedConfig.from_params_json(_params())
    devices = [DeviceRef.GPU(0)]
    kv_params = build_kv_params(
        rope_layers=list(normalized.layers.rope),
        kv_source_layers=list(normalized.layers.kv_source),
        indexer_types=[
            "full" if owns else "shared"
            for owns in normalized.layers.owns_indexer
        ],
        num_attention_heads=normalized.n_heads,
        index_head_dim=normalized.index_head_dim,
        index_topk=normalized.index_topk,
        devices=devices,
        kv_cache_config=KVCacheConfig(kv_cache_page_size=128),
        cache_dtype=DType.float8_e4m3fn,
    )
    config = MistralLarge4Config.from_normalized(
        normalized, kv_params=kv_params, devices=devices, max_seq_len=256
    )
    config.vision = vision
    config.encodes_images = vision is not None
    return config


def test_the_decoder_merges_image_rows_only_when_the_tower_is_built() -> None:
    """The decoder declares the image rows exactly when the tower is built.

    A pipeline artifact and the fused DSpark graph build no tower, so their
    decoder takes no image rows; MAX Serve builds both. The rows arrive
    replicated on every device of the decoder's mesh.
    """
    config = _config(VISION_CONFIG)
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    assert MistralLarge4VisionTower.is_enabled(config)
    vision = MistralLarge4Decoder.vision_input_types(config, mesh)
    assert vision is not None
    assert vision.embeddings.dtype == VISION_CONFIG.dtype
    assert int(vision.embeddings.shape[-1]) == config.hidden_size
    assert vision.scatter_indices.dtype == DType.int32

    config.encodes_images = False
    assert not MistralLarge4VisionTower.is_enabled(config)
    assert MistralLarge4Decoder.vision_input_types(config, mesh) is None


def test_finalize_refuses_a_towerless_checkpoint() -> None:
    """A checkpoint without a vision tower never starts serving.

    The architecture has no text-only mode to fall back to: its tokenizer
    expands image placeholders, which only the tower's rows fill. The
    refusal lands when the config is finalized against the checkpoint,
    while the pipeline loads. With a tower, finalizing loads the routed
    experts as NVFP4 and returns the outputs the pipeline asks for.
    """
    with pytest.raises(ValueError, match="vision_config"):
        _config(None).finalize(None, {}, ModelOutputConfig())

    config = _config(VISION_CONFIG)
    config.finalize(
        None,
        {},
        ModelOutputConfig(return_logits=ReturnLogits.VARIABLE),
    )
    assert config.quant_config is not None
    assert config.quant_config.is_nvfp4
    assert config.return_logits is ReturnLogits.VARIABLE

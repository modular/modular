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
"""Checks the Muse Spark image preprocessing graph against MAX serve's.

The graph comes from the registered ``vision_preprocess_spec`` hook, so the
test covers the hook, the Spark-specific stage overrides and the compiled
graph, bit for bit against what Spark's host ``vision_inputs`` packs.

The parity test compiles the graph on the CPU in presubmit, an exception to
the presubmit test policy: each stage passes Glimmer's dtype and rank check
alone, but only a compiled run catches the stages combining off Spark's host
reference, and that drift must be caught before merge.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import pytest
from max import functional as F
from max import tree
from max._artifact.value_types import ArtifactFile
from max.driver import CPU, Buffer, DeviceSpec
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef
from max.nn.outputs import ReturnLogits
from max.pipelines.architectures import hf_config_shims  # noqa: F401
from max.pipelines.architectures.muse_glimmer.batch_vision_inputs import (
    IMAGE_GRID_THW,
)
from max.pipelines.architectures.muse_glimmer.image_processor import (
    MuseGlimmerImageProcessor,
)
from max.pipelines.architectures.muse_glimmer.model_config import (
    MuseGlimmerVisionConfig,
)
from max.pipelines.architectures.muse_spark import model_config
from max.pipelines.architectures.muse_spark.arch import muse_spark_arch
from max.pipelines.architectures.muse_spark.batch_processor import (
    MuseSparkBatchProcessor,
)
from max.pipelines.architectures.muse_spark.batch_vision_inputs import (
    pack_uncached_images,
)
from max.pipelines.architectures.muse_spark.model_config import MuseSparkConfig
from max.pipelines.architectures.muse_spark.modules import (
    MuseSparkDecoder,
    MuseSparkVision,
)
from max.pipelines.context import ImageMetadata, TextAndVisionContext
from max.pipelines.lib import KVCacheConfig
from max.pipelines.lib.graph_specs import (
    GraphRole,
    GraphSpec,
    compile_and_init_graphs,
)
from max.pipelines.lib.interfaces.batch_processor import BatchProcessorRuntime
from max.pipelines.lib.module_registration import module_pipeline_model
from max.tensor import default_device, default_dtype
from max.tensor.compilation import CompiledCallable
from max.tensor.sharding import DeviceMesh
from PIL import Image
from test_common.vision_preprocess_parity import (
    check,
    gradient,
    graph_inputs,
    noise,
    scene,
)
from transformers import AutoConfig, AutoTokenizer

TESTDATA = Path(__file__).parent / "testdata"

_PROCESSOR = MuseGlimmerImageProcessor(
    json.loads((TESTDATA / "processor_config.json").read_text())[
        "image_processor"
    ]
)


def _pipeline_config() -> Mock:
    """A minimal pipeline config the hooks read the processor block by."""
    model = Mock()
    model.model_path = str(TESTDATA)
    model.huggingface_model_revision = None
    model.trust_remote_code = False
    config = Mock()
    config.model = model
    return config


def _checkpoint_config() -> MuseSparkConfig:
    """The checkpoint's NVFP4 config, on a CPU device.

    The tokenizer bound of the vocab tail mask needs the hub; the hooks
    only read the config's geometry.
    """
    hf = AutoConfig.from_pretrained(str(TESTDATA / "config_nvfp4.json"))
    with patch.object(
        model_config,
        "unpadded_vocab_size",
        lambda _: hf.text_config.vocab_size,
    ):
        model = Mock()
        model.kv_cache = KVCacheConfig()
        model.quantization_encoding = "float4_e2m1fnx2"
        model.weight_path = [Path("model.safetensors")]
        model.device_specs = [DeviceSpec.cpu()]
        model.data_parallel_degree = 1
        pipeline_config = Mock()
        pipeline_config.model = model
        pipeline_config.speculative = None
        config = MuseSparkConfig.initialize_from_config(
            pipeline_config, hf, max_seq_len=8192
        )
    return replace(config, devices=[DeviceRef.CPU()])


def _config(vision: MuseGlimmerVisionConfig) -> MuseSparkConfig:
    """The checkpoint's config, with the test's window."""
    return replace(_checkpoint_config(), vision_config=vision)


@pytest.fixture(
    scope="module",
    params=[
        "identity_560x420",
        "extreme_1000x40",
        "round_501x333",
        "tiny_9x13",
        "rgba",
    ],
)
def case(request: pytest.FixtureRequest) -> str:
    """The image case the parity test runs."""
    return request.param


@pytest.fixture(scope="module")
def vision() -> MuseGlimmerVisionConfig:
    """The checkpoint's vision config."""
    return _checkpoint_config().vision_config


def _spec(vision: MuseGlimmerVisionConfig) -> GraphSpec:
    return MuseSparkVision.vision_preprocess_spec(
        _pipeline_config(), _config(vision)
    )


@pytest.fixture(scope="module")
def preprocess(
    vision: MuseGlimmerVisionConfig,
) -> CompiledCallable[..., object]:
    role = GraphRole.VISION_PREPROCESS
    session = InferenceSession(devices=[CPU()])
    return compile_and_init_graphs(session, {role: _spec(vision)})[role]


# Kept cases, each with a distinct boundary or dispatch: identity resize,
# extreme aspect, non-multiple resize, one-tile grid, true alpha.
_CASES: dict[str, Callable[[], Image.Image]] = {
    "identity_560x420": lambda: noise(420, 560, "RGB"),
    "extreme_1000x40": lambda: gradient(40, 1000),
    "round_501x333": lambda: scene(333, 501),
    "tiny_9x13": lambda: gradient(9, 13),
    "rgba": lambda: scene(300, 202, "RGBA"),
}


def _served(
    image: Image.Image, vision: MuseGlimmerVisionConfig
) -> tuple[tuple[int, int], list[Buffer]]:
    """The image's resized size, and what MAX serve feeds the tower for it."""
    pixel_values, grid_thw = _PROCESSOR(image)
    _, grid_h, grid_w = (int(n) for n in grid_thw)
    tokens = grid_h * grid_w // _PROCESSOR.merge_size**2
    marker = ImageMetadata(
        start_idx=0, end_idx=tokens, pixel_values=pixel_values
    )
    context = Mock(spec=TextAndVisionContext)
    context.images = [marker]
    context.extra_model_args = {IMAGE_GRID_THW: grid_thw[None]}
    packed = pack_uncached_images(
        [(context, [marker])], CPU(), vision, DType.bfloat16
    )
    assert packed is not None
    patch = _PROCESSOR.patch_size
    return (grid_h * patch, grid_w * patch), packed


def test_matches_the_served_inputs(
    preprocess: CompiledCallable[..., object],
    vision: MuseGlimmerVisionConfig,
    case: str,
) -> None:
    image = _CASES[case]()
    size, served = _served(image, vision)
    outputs = preprocess.execute_raw(*graph_inputs(image, size))
    check(preprocess, case, outputs, served)


def test_vision_execute_passes_the_packed_buffers_in_order(
    vision: MuseGlimmerVisionConfig,
) -> None:
    """The raw call passes the packed leaves in tree order and returns the
    graph's first output as the batch's embedding."""
    image = _CASES["identity_560x420"]()
    _, packed = _served(image, vision)

    embedding = Buffer.from_numpy(np.zeros((2, 3), np.float32))
    calls: list[tuple[Buffer, ...]] = []

    class _Recorder(CompiledCallable[[Buffer], Buffer]):
        def execute_raw(self, *buffers: Buffer) -> list[Buffer]:
            calls.append(buffers)
            return [embedding]

    recorder = _Recorder.__new__(_Recorder)
    runtime = BatchProcessorRuntime(
        pipeline_config=_pipeline_config(),
        devices=[CPU()],
        return_logits=ReturnLogits.LAST_TOKEN,
        max_batch_size=1,
        max_seq_len=128,
        max_batch_input_tokens=16,
    )
    processor = MuseSparkBatchProcessor(_config(vision), runtime)
    processor.bind_vision_encoder(
        vision_model=recorder, session=InferenceSession(devices=[CPU()])
    )
    result = processor.vision_execute([], [CPU()], packed)
    assert len(calls) == 1
    assert len(calls[0]) == 12
    for got, want in zip(calls[0], packed, strict=True):
        assert got is want
    (moved,) = result.embeddings
    np.testing.assert_array_equal(moved.to_numpy(), embedding.to_numpy())


def test_returns_the_vision_inputs_by_path(
    vision: MuseGlimmerVisionConfig,
    preprocess: CompiledCallable[..., object],
) -> None:
    """A serving engine feeds the preprocess graph's outputs to the tower by
    path, so they are the tower's one-device inputs for an image."""
    out_paths = preprocess.out_tree.leaf_paths
    out_layouts = preprocess.out_layouts
    mesh = DeviceMesh((CPU(),), (1,), ("tp",))
    with F.lazy(), default_dtype(DType.bfloat16), default_device(mesh):
        tower = MuseSparkVision(_config(vision))
    inputs, in_tree = tree.flatten(tower.input_types())
    assert out_paths == in_tree.leaf_paths
    for path, output, want in zip(out_paths, out_layouts, inputs, strict=True):
        assert (output.dtype, output.rank) == (want.dtype, want.rank), path
        assert output.device == CPU(), path


def test_vision_metadata_hook(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hook returns the checkpoint's image layout, and the registration
    accepts it as a classmethod."""
    monkeypatch.setattr(
        AutoTokenizer,
        "from_pretrained",
        lambda *a, **k: SimpleNamespace(
            convert_tokens_to_ids=lambda names: [
                {"<|image_start|>": 200_080, "<|image_end|>": 200_081}[n]
                for n in names
            ]
        ),
    )
    metadata = MuseSparkVision.vision_metadata(
        _pipeline_config(), _checkpoint_config()
    )
    image = metadata.config["image"]
    assert isinstance(image, dict)
    assert image["patch_size"] == 14
    assert image["merge_size"] == 2
    assert image["strategy"] == {
        "rule": "muse_smart_resize",
        "max_tokens": 4096,
    }
    assert image["span"] == {
        "static": {
            "image_token_id": 200_092,
            "begin_marker": 200_080,
            "end_marker": 200_081,
        }
    }
    file = metadata.__serialize__()["config"]
    assert isinstance(file, ArtifactFile)
    assert file.name == "vision_config.json"
    assert isinstance(file.content, str)
    assert json.loads(file.content)["image"] == image

    # A fresh subclass misses the arch's cached registration, so the
    # build runs the registration's vision checks on the current class.
    class _SparkVision(MuseSparkVision):
        pass

    model = module_pipeline_model(
        muse_spark_arch.config,
        (
            (GraphRole.DECODER, MuseSparkDecoder),
            (GraphRole.VISION, _SparkVision),
        ),
        muse_spark_arch.batching,
    )
    assert model.vision_cls is _SparkVision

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
"""Checks the DeepSeek-V4.1 ``vision_preprocess`` graph against MAX serve's.

A serving engine that runs the exported graph must feed the encoder what
MAX serve and Mach's registry preprocessing do: the image processor's
letterboxed bf16 patches and the host tables ``vision_inputs`` builds. The
patches, segments, aligner gather and span codes match MAX serve bit for
bit. The RoPE tables are the float32 angles' correctly rounded cosine and
sine, which Mach's registry preprocessing pins against
``max/mach/crates/vision-preprocess/testdata/deepseek_v41/goldens.json``; MAX
serve's numpy tables are at most one ulp from them. Everything runs on the
CPU.
"""

from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any, cast

import abi_contract
import numpy as np
import numpy.typing as npt
import pytest
from max import tree
from max.driver import CPU, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.nn.legacy.image_preprocess import image_preprocess_input_types
from max.pipelines.architectures.deepseekV41.image_processor import (
    DeepseekV41ImageProcessor,
)
from max.pipelines.architectures.deepseekV41.registration import (
    DeepseekV41VisionEncoder,
)
from max.pipelines.architectures.deepseekV41.vision_encoder import (
    span_row_index,
    vision_input_types,
)
from max.pipelines.architectures.deepseekV41.vision_inputs import (
    span_tokens,
    vision_inputs,
)
from max.pipelines.architectures.deepseekV41.vision_preprocess import (
    DeepseekV41ImagePreprocess,
)
from max.pipelines.lib.graph_specs import (
    GraphRole,
    GraphSpec,
    compile_and_init_graphs,
)
from max.tensor import Tensor
from max.tensor.compilation import CompiledCallable
from PIL import Image
from test_common.vision_preprocess_parity import (
    bits,
    chart,
    gradient,
    graph_inputs,
    noise,
    palette_with_transparency,
    scene,
)
from vision_fixtures import IMAGE, registered_config, vision_config

# The full checkpoint's `vision_config`, as the image processor reads it.
_HF_VISION = SimpleNamespace(**abi_contract.hf_config("full")["vision_config"])
_PROCESSOR = DeepseekV41ImageProcessor(_HF_VISION)
_VISION = vision_config()


def _spec() -> GraphSpec:
    return GraphSpec(
        DeepseekV41ImagePreprocess(_PROCESSOR, _VISION),
        "deepseek_v41_vision_preprocess",
        image_preprocess_input_types(),
        weights={},
    )


@pytest.fixture(scope="module")
def preprocess() -> CompiledCallable[..., Any]:
    role = GraphRole.VISION_PREPROCESS
    session = InferenceSession(devices=[CPU()])
    return compile_and_init_graphs(session, {role: _spec()})[role]


# The sizes of the registry preprocessing's goldens: the `min_pixels`
# upscale, padding rows and columns, an exact fit, the token cap and a long
# strip; and the modes a serving engine decodes to RGBA.
_CASES: dict[str, Callable[[], Image.Image]] = {
    "upscale_80x60": lambda: noise(60, 80, "RGB"),
    # Already whole patches over `min_pixels`: the resize is the identity.
    "exact_588x588": lambda: scene(588, 588),
    "pad_rows_640x420": lambda: chart(420, 640),
    "pad_cols_300x900": lambda: scene(900, 300),
    "wide_1500x400": lambda: gradient(400, 1500),
    # Every pixel differs, so any rounding difference in the resize shows.
    "token_cap_3000x2200": lambda: noise(2200, 3000, "RGB"),
    "strip_2000x30": lambda: gradient(30, 2000),
    "tall_strip_25x1800": lambda: scene(1800, 25),
    "rgba": lambda: scene(300, 202, "RGBA"),
    "gray": lambda: scene(200, 320, "L"),
    "palette_transparency": palette_with_transparency,
}


def _rope_exact(
    grid: tuple[int, int],
) -> tuple[npt.NDArray[np.float32], npt.NDArray[np.float32]]:
    """The correctly rounded RoPE tables of ``rope_tables``' angles."""
    h, w = grid
    dim = _VISION.rope_dim
    exponents = np.arange(0, dim, 2, dtype=np.float32) / np.float32(dim)
    inv_freq = np.float32(1.0) / np.float32(_VISION.rope_theta) ** exponents
    rows, cols = np.divmod(np.arange(h * w), w)
    positions = np.stack([rows, cols], axis=-1).astype(np.float32)
    angles = (positions[:, :, None] * inv_freq).reshape(h * w, dim)
    exact = angles.astype(np.float64)
    return np.cos(exact).astype(np.float32), np.sin(exact).astype(np.float32)


def _ulps(a: npt.NDArray[np.float32], b: npt.NDArray[np.float32]) -> int:
    diff = a.view(np.int32).astype(np.int64) - b.view(np.int32).astype(np.int64)
    return int(np.abs(diff).max(initial=0))


@pytest.mark.parametrize("case", sorted(_CASES))
def test_matches_the_served_inputs(
    preprocess: CompiledCallable[..., Any], case: str
) -> None:
    image = _CASES[case]()
    patches, grid = _PROCESSOR(image)
    _, width, height = _PROCESSOR.plan(image.width, image.height)
    outputs = preprocess.execute_raw(*graph_inputs(image, (height, width)))
    shape = (grid.n_vit_h, grid.n_vit_w)
    host = vision_inputs([shape], _VISION)
    # The encoder's leaf order (`test_returns_the_vision_inputs_by_path`).
    names = (
        "patches", "rot_cos", "rot_sin", "cu_seqlens", "max_seqlen",
        "aligner_index", "span_layout",
    )  # fmt: skip
    by_name = dict(zip(names, outputs, strict=True))
    np.testing.assert_array_equal(
        bits(by_name["patches"]),
        patches.reshape(len(patches), -1),
        err_msg=f"{case}: patches",
    )
    for name in ("cu_seqlens", "max_seqlen", "aligner_index", "span_layout"):
        want = getattr(host, name)
        out = by_name[name]
        assert out.dtype == DType.from_numpy(want.dtype), f"{case}: {name}"
        np.testing.assert_array_equal(
            out.to_numpy(), want, err_msg=f"{case}: {name}"
        )
    assert len(host.span_layout) == span_tokens(*shape, 3) == grid.num_tokens
    for name, exact, served in zip(
        ("rot_cos", "rot_sin"),
        _rope_exact(shape),
        (host.rot_cos, host.rot_sin),
        strict=True,
    ):
        table = by_name[name].to_numpy()
        np.testing.assert_array_equal(table, exact, err_msg=f"{case}: {name}")
        assert _ulps(table, served) <= 1, f"{case}: {name}"


def test_returns_the_vision_inputs_by_path(
    preprocess: CompiledCallable[..., Any],
) -> None:
    """A serving engine feeds the preprocess graph's outputs to the encoder
    by path, so they are the encoder's inputs for one image."""
    inputs, in_tree = tree.flatten(
        vision_input_types(_VISION, DeviceRef.CPU(), DType.bfloat16)
    )
    assert preprocess.out_tree.leaf_paths == in_tree.leaf_paths
    image = scene(60, 80)
    _, width, height = _PROCESSOR.plan(image.width, image.height)
    outputs = preprocess.execute_raw(*graph_inputs(image, (height, width)))
    for output, want in zip(outputs, inputs, strict=True):
        assert (output.dtype, len(output.shape)) == (want.dtype, want.rank)


def test_registration_exports_the_graph_with_the_layout() -> None:
    """``max export`` ships the graph beside the image layout, and neither
    when the checkpoint names no image token."""
    pipeline_config: Any = SimpleNamespace(
        model=SimpleNamespace(
            huggingface_config=SimpleNamespace(
                vision_config=_HF_VISION, image_token_id=IMAGE
            ),
            vision_config_overrides={},
        )
    )
    config = registered_config(vision=_VISION)
    spec = DeepseekV41VisionEncoder.vision_preprocess_spec(
        pipeline_config, config
    )
    assert spec is not None
    assert spec.name == "deepseek_v41_vision_preprocess"
    assert spec.weights == {}
    assert (
        DeepseekV41VisionEncoder.vision_metadata(pipeline_config, config)
        is not None
    )
    no_image: Any = SimpleNamespace(
        model=SimpleNamespace(
            huggingface_config=SimpleNamespace(vision_config=_HF_VISION),
            vision_config_overrides={},
        )
    )
    assert (
        DeepseekV41VisionEncoder.vision_preprocess_spec(no_image, config)
        is None
    )
    assert DeepseekV41VisionEncoder.vision_metadata(no_image, config) is None


class _SpanRows(Module[[Tensor], Tensor]):
    def forward(self, span_layout: Tensor) -> Tensor:
        return span_row_index(span_layout)


def test_span_codes_read_the_rows_of_the_old_span_gather() -> None:
    """The encoder turns two packed images' span codes into the rows of
    ``concat(delimiters, aligner rows)``: the delimiters first, then each
    image's aligner rows in order, as the two spans' gather read them."""
    compiled = cast(
        CompiledCallable[..., Any],
        _SpanRows().compile(
            TensorType(DType.int64, ["span_tokens"], device=DeviceRef.CPU())
        ),
    )
    # A 2x2 block grid, then a 1x1 one: aligner rows 0-3, then 4.
    host = vision_inputs([(4, 5), (3, 3)], _VISION)
    (rows,) = compiled.execute_raw(Buffer.from_numpy(host.span_layout))
    aligner = [3, 4, 5, 6, 7]
    start, newline, end = 0, 1, 2
    assert rows.to_numpy().tolist() == [
        start, aligner[0], aligner[1], newline, aligner[2], aligner[3],
        newline, end,
        start, aligner[4], newline, end,
    ]  # fmt: skip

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
"""Numerical correctness of `mo.pad.constant` on Dragonfly.

These tests compile a lone constant pad for the device, which selects the
Dragonfly kernel registered under the stock name, and compare against numpy, at
the two pads FLUX.2 emits and at pads on both sides with a nonzero fill.
"""

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops


def _run_pad(
    data: npt.NDArray[np.generic],
    graph_shape: Sequence[int | str],
    paddings: Sequence[int],
    value: float = 0.0,
) -> npt.NDArray[np.generic]:
    dev = Accelerator(0)
    input_type = TensorType(
        dtype=DType.from_numpy(data.dtype),
        shape=graph_shape,
        device=DeviceRef.from_device(dev),
    )
    with Graph("qaic_pad_constant", input_types=[input_type]) as graph:
        graph.output(
            ops.pad(
                graph.inputs[0].tensor, paddings, mode="constant", value=value
            )
        )

    model = InferenceSession(devices=[dev]).load(graph)
    (result,) = model.execute(Buffer.from_numpy(data).to(dev))
    assert isinstance(result, Buffer)
    return result.to_numpy()


def _numpy_pad(
    data: npt.NDArray[np.generic], paddings: Sequence[int], value: float = 0.0
) -> npt.NDArray[np.generic]:
    pad_width = list(zip(paddings[0::2], paddings[1::2], strict=True))
    return np.pad(data, pad_width, mode="constant", constant_values=value)


@pytest.mark.parametrize(
    "batch_dim",
    [
        pytest.param("batch", id="dynamic_batch"),
        pytest.param(2, id="static_batch"),
    ],
)
def test_pad_timestep_embedding_matches_numpy(batch_dim: int | str) -> None:
    # The odd-width sinusoidal timestep embedding gets one trailing zero.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((2, 255), dtype=np.float32)
    paddings = [0, 0, 0, 1]

    result = _run_pad(data, (batch_dim, 255), paddings)

    np.testing.assert_array_equal(result, _numpy_pad(data, paddings))


@pytest.mark.parametrize(
    "spatial_dims",
    [
        pytest.param(("height", "width"), id="dynamic_hw"),
        pytest.param((32, 32), id="static_hw"),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_pad_vae_downsample_matches_numpy(
    spatial_dims: tuple[int | str, int | str], dtype: type[np.floating]
) -> None:
    # The VAE pads the bottom and right of [N, C, H, W] before its
    # stride-2 downsampling conv.
    rng = np.random.default_rng(0)
    data = rng.standard_normal((1, 128, 32, 32), dtype=np.float32).astype(dtype)
    paddings = [0, 0, 0, 0, 0, 1, 0, 1]

    result = _run_pad(data, (1, 128, *spatial_dims), paddings)

    np.testing.assert_array_equal(result, _numpy_pad(data, paddings))


@pytest.mark.parametrize(
    "paddings",
    [
        pytest.param([2, 0, 0, 0], id="before_outer"),
        pytest.param([0, 0, 3, 5], id="both_sides_inner"),
        pytest.param([1, 2, 3, 4], id="all_sides"),
    ],
)
@pytest.mark.parametrize("dtype", [np.float16, np.float32])
def test_pad_nonzero_fill_matches_numpy(
    paddings: list[int], dtype: type[np.floating]
) -> None:
    data = np.arange(4 * 64, dtype=np.float32).reshape(4, 64).astype(dtype)

    result = _run_pad(data, data.shape, paddings, value=-1.5)

    np.testing.assert_array_equal(result, _numpy_pad(data, paddings, -1.5))

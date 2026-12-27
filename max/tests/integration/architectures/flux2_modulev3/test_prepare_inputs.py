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
"""CPU tests for the inputs FLUX.2-dev's executor builds from a request."""

from __future__ import annotations

import numpy as np
from max.driver import CPU
from max.dtype import DType
from max.pipelines.architectures.flux2_modulev3.flux2_executor import FLUXModule
from max.pipelines.context import PixelContext, TokenBuffer

_HEIGHT = _WIDTH = 64
_VAE_SCALE_FACTOR = 8
_LATENT_CHANNELS = 32


def _module() -> FLUXModule:
    """A FLUXModule with only the state ``prepare_inputs`` reads."""
    module = object.__new__(FLUXModule)
    module._vae_scale_factor = _VAE_SCALE_FACTOR
    module._latent_channels = _LATENT_CHANNELS
    module._model_dtype = DType.float32
    module._text_encoder_device = CPU()
    module._vae_device = CPU()
    module._transformer_device = CPU()
    return module


def test_prepare_inputs_accepts_a_request_without_a_seed() -> None:
    """A request without a seed takes the noise its tokenizer sampled.

    ``max benchmark --dataset-name synthetic-pixel`` sends no seed.
    """
    latent = _HEIGHT // _VAE_SCALE_FACTOR
    noise = np.random.default_rng(0).standard_normal(
        (1, _LATENT_CHANNELS, latent, latent), dtype=np.float32
    )
    context = PixelContext(
        tokens=TokenBuffer(np.zeros(8, dtype=np.int64)),
        height=_HEIGHT,
        width=_WIDTH,
        num_inference_steps=4,
        sigmas=np.linspace(1.0, 0.0, 5, dtype=np.float32),
        latents=noise,
        latent_image_ids=np.zeros((1, (latent // 2) ** 2, 4), dtype=np.int64),
        text_ids=np.zeros((1, 8, 4), dtype=np.int64),
        seed=None,
    )

    inputs = _module().prepare_inputs([context])

    packed = (latent // 2) ** 2
    assert inputs.latents.shape == (1, packed, _LATENT_CHANNELS * 4)
    # The first packed token holds the 2x2 patch at the latent origin.
    np.testing.assert_array_equal(
        inputs.latents.to_numpy()[0, 0, :4], noise[0, 0, :2, :2].reshape(-1)
    )

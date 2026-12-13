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
"""Tests which layers the Mistral3 ModuleV3 text encoder builds.

FLUX.2 reads hidden states from the middle of the encoder, so the layers
after the last selected one never run. This checks that the encoder does
not build them.
"""

from __future__ import annotations

from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.pipelines.architectures.mistral3_modulev3.text_encoder.mistral3 import (
    Mistral3TextEncoderTransformer,
)
from max.pipelines.architectures.mistral3_modulev3.text_encoder.model_config import (
    Mistral3TextEncoderConfig,
)
from max.tensor import default_device, default_dtype

_SELECTED_LAYERS = [1, 2]


def _encoder(num_hidden_layers: int) -> Mistral3TextEncoderTransformer:
    config = Mistral3TextEncoderConfig(
        hidden_size=32,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=num_hidden_layers,
        head_dim=8,
        vocab_size=64,
        intermediate_size=64,
        max_seq_len=16,
        devices=[DeviceRef.CPU()],
        hidden_state_layers=_SELECTED_LAYERS,
    )
    with F.lazy(), default_dtype(DType.bfloat16), default_device(CPU()):
        return Mistral3TextEncoderTransformer(config)


def _parameter_names(encoder: Mistral3TextEncoderTransformer) -> set[str]:
    return {name for name, _ in encoder.parameters}


def test_builds_no_layer_after_the_last_selected() -> None:
    encoder = _encoder(num_hidden_layers=4)
    assert len(encoder.layers) == max(_SELECTED_LAYERS)
    assert _parameter_names(encoder) == _parameter_names(
        _encoder(num_hidden_layers=2)
    )

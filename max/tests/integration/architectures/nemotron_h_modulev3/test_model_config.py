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
"""Parsing Nemotron-H's per-layer block types."""

from __future__ import annotations

from unittest.mock import Mock

import pytest
from _tiny_config import TINY, TINY_LAYERS, model_config
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.nn.outputs import TapSpec
from max.pipelines.architectures.nemotron_h_modulev3.model_config import (
    LayerKind,
    parse_layer_kinds,
)
from max.pipelines.architectures.nemotron_h_modulev3.nemotron_h import NemotronH
from max.pipelines.lib.interfaces.arch_config import ModelOutputConfig
from max.tensor import default_dtype


def test_both_block_type_spellings_parse_to_layer_kinds() -> None:
    assert parse_layer_kinds(
        [
            "mamba",
            "linear_attention",
            "attention",
            "full_attention",
            "moe",
            "mlp",
        ]
    ) == [
        LayerKind.MAMBA,
        LayerKind.MAMBA,
        LayerKind.ATTENTION,
        LayerKind.ATTENTION,
        LayerKind.MOE,
        LayerKind.MLP,
    ]


def test_an_unknown_block_type_is_refused_by_name() -> None:
    with pytest.raises(ValueError, match="'mamab'"):
        parse_layer_kinds(["mamba", "mamab"])


def _tapped(layers: tuple[int, ...]) -> NemotronH:
    config = model_config(TINY_LAYERS, TINY)
    config.finalize(
        Mock(),
        {},
        ModelOutputConfig(
            target_layer_ids=layers, taps=(TapSpec(layers=layers),)
        ),
    )
    # A tap names the layer whose output it reads, so the config keeps it.
    assert config.taps[0].layers == layers
    with F.lazy(), default_dtype(DType.bfloat16):
        model = NemotronH(config)
        model.to(CPU())
    return model


def test_a_tap_on_the_last_layer_is_accepted() -> None:
    _tapped((1, len(TINY_LAYERS) - 1))


def test_a_tap_past_the_last_layer_is_refused() -> None:
    with pytest.raises(ValueError, match="below the layer count"):
        _tapped((1, len(TINY_LAYERS)))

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
"""The weight rules bind each checkpoint tensor where the converter did.

``ml4_nvfp4_contract.json`` is the table the retired converter produced from
the NVFP4 checkpoint's headers: the text tensors it bound, and the vision and
drafter tensors it left to their own tables. CPU only: names and declared
shapes, no compile.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from max import functional as F
from max.dtype import DType
from max.graph.weights import WeightData
from max.nn._weight_utils import declaring_parameters
from max.nn.quant_config import QuantConfig
from max.pipelines.architectures.mistral_large4_modulev3.dspark import (
    DSPARK_MODULE_PREFIX,
)
from max.pipelines.architectures.mistral_large4_modulev3.layers.fp8_block import (
    ModelOptFP8BlockTensor,
    checkpoint_linear,
)
from max.pipelines.architectures.mistral_large4_modulev3.weight_adapters import (
    dspark_weight_rules,
    mistral_large4_weight_rules,
)
from max.pipelines.lib import WeightRule, WeightTransform
from transformers import PretrainedConfig

_TESTDATA = Path("max/tests/integration/architectures/mistral_large4/testdata")


def _bound(
    rules: Callable[[PretrainedConfig], Sequence[WeightRule]],
) -> dict[str, str]:
    """Each checkpoint tensor the rules bind, mapped to its module name.

    Renaming reads names only, so each tensor is a one-element stand-in.
    """
    headers = json.loads((_TESTDATA / "ml4_nvfp4_headers.json").read_text())
    named = WeightTransform(rules(PretrainedConfig())).apply_data(
        {
            name: WeightData.from_numpy(np.zeros(1, dtype=np.float32), name)
            for name in headers
        }
    )
    # A bound weight keeps the checkpoint's name as its own.
    return {data.name: name for name, data in named.items()}


def test_the_rules_bind_every_tensor_the_converter_bound() -> None:
    """Every checkpoint tensor binds once, under the converter's module name.

    The FP8 block scales keep the checkpoint's name, which the module declares
    with ModelOpt's 4-D layout. The vision tower keeps the checkpoint's names,
    except the conv patch embed, a raw tensor that drops ``.weight``. The
    drafter's block binds through the draft's own rules, its prefix stripped.
    """
    golden = json.loads((_TESTDATA / "ml4_nvfp4_contract.json").read_text())
    expected: dict[str, str] = {}
    for tensor in golden["tensors"]:
        name = tensor["name"]
        if tensor["role"] == "fp8_scale":
            name = name.removesuffix("_inv")
        expected[tensor["source"]] = name
    skipped: dict[str, set[str]] = {"vision": set(), "dspark": set()}
    for tensor in golden["skipped"]:
        skipped[tensor["reason"]].add(tensor["source"])
    for source in skipped["vision"]:
        expected[source] = (
            "vision_encoder.patch_conv"
            if source == "vision_encoder.patch_conv.weight"
            else source
        )
    assert _bound(mistral_large4_weight_rules) == expected
    assert _bound(dspark_weight_rules) == {
        source: source.removeprefix(DSPARK_MODULE_PREFIX)
        for source in skipped["dspark"]
    }


def test_an_fp8_projection_declares_the_stored_scales() -> None:
    """ModelOpt's 4-D block scales load under the checkpoint's own name.

    A stack keeps them behind its expert axis, and a scale dtype change keeps
    the ModelOpt layout rather than returning the base class's 2-D scales.
    """
    fp8 = QuantConfig.blockscaled_fp8(
        mlp_quantized_layers=range(1), attn_quantized_layers=range(1)
    )
    with declaring_parameters():
        linear = checkpoint_linear(512, 384, fp8)
    assert isinstance(linear.weight, ModelOptFP8BlockTensor)
    shapes = {
        name: tuple(int(dim) for dim in parameter.shape)
        for name, parameter in linear.parameters
    }
    assert shapes == {"weight": (384, 512), "weight_scale": (3, 1, 4, 1)}

    with F.lazy():
        stacked = ModelOptFP8BlockTensor.stacked_zeros(
            2, (384, 512), scale_dtype=DType.bfloat16
        )
        assert list(stacked.weight.shape) == [2, 384, 512]
        assert list(stacked.weight_scale.shape) == [2, 3, 1, 4, 1]
        assert list(stacked.weight_scale_inv.shape) == [2, 3, 4]
        assert stacked.with_scale_dtype(DType.bfloat16) is stacked
        cast = stacked.with_scale_dtype(DType.float32)
        assert isinstance(cast, ModelOptFP8BlockTensor)
        assert cast.weight_scale.dtype == DType.float32
        assert list(cast.weight_scale.shape) == [2, 3, 1, 4, 1]

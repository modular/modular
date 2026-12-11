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
"""Tests the names and dtypes the Laguna ModuleV3 weight rules bind.

An NVFP4 projection carries its packed data and three scales under the names
the checkpoint uses; a bfloat16 projection carries a plain ``weight``. Which is
which varies per layer in S-2.1, so both kinds appear in one checkpoint here.
"""

from __future__ import annotations

import numpy as np
from max.driver import Buffer
from max.dtype import DType
from max.graph.weights import WeightData
from max.pipelines.architectures.laguna_modulev3.weight_adapters import (
    laguna_weight_rules,
)
from max.pipelines.lib.weight_transform import WeightTransform

_NVFP4 = "layers.1.mlp.experts.0.gate_proj"


def _data(arr: np.ndarray, name: str) -> WeightData:
    return WeightData.from_numpy(arr, name)


def test_rules_bind_the_decoder_names() -> None:
    """The names the decoder declares, as S-2.1 and M.1 store them.

    The scalar global scales pass through as stored; the block scales are
    relabeled float8 without a copy.
    """
    packed = _data(np.zeros((2, 8), np.uint8), "w")
    weight_global_scale = _data(np.ones((), np.float32), "wg")
    checkpoint = {
        "model.embed_tokens.weight": _data(np.zeros((4, 2), np.float32), "e"),
        "lm_head.weight": _data(np.zeros((4, 2), np.float32), "l"),
        "model.layers.1.self_attn.q_proj.weight": _data(
            np.zeros((2, 2), np.float32), "q"
        ),
        "model.layers.1.self_attn.k_scale": _data(np.ones((), np.float32), "k"),
        "model.layers.1.self_attn.v_scale": _data(np.ones((), np.float32), "v"),
        "model.layers.1.mlp.gate.weight": _data(
            np.zeros((4, 2), np.float32), "g"
        ),
        "model.layers.1.mlp.experts.e_score_correction_bias": _data(
            np.zeros((4,), np.float32), "b"
        ),
        "model.layers.1.mlp.shared_expert.gate_proj.weight": _data(
            np.zeros((2, 2), np.float32), "s"
        ),
        f"model.{_NVFP4}.weight_packed": packed,
        f"model.{_NVFP4}.weight_scale": _data(np.zeros((2, 1), np.uint8), "ws"),
        f"model.{_NVFP4}.weight_global_scale": weight_global_scale,
        f"model.{_NVFP4}.input_global_scale": _data(
            np.ones((), np.float32), "ig"
        ),
        "model.layers.40.mlp.experts.0.gate_proj.weight": _data(
            np.zeros((2, 16), np.float32), "bf16"
        ),
        # Only the leading ``model.`` is a prefix.
        "model.layers.2.mlp.model.weight": _data(
            np.zeros((1,), np.float32), "m"
        ),
    }

    out = WeightTransform(laguna_weight_rules()).apply_data(checkpoint)

    assert set(out) == {
        f"language_model.{name}"
        for name in (
            "embed_tokens.weight",
            "lm_head.weight",
            "layers.1.self_attn.q_proj.weight",
            "layers.1.mlp.gate.gate_score.weight",
            "layers.1.mlp.gate.e_score_correction_bias",
            "layers.1.mlp.shared_experts.gate_proj.weight",
            f"{_NVFP4}.weight",
            f"{_NVFP4}.weight_scale",
            f"{_NVFP4}.weight_global_scale",
            f"{_NVFP4}.input_global_scale",
            "layers.40.mlp.experts.0.gate_proj.weight",
            "layers.2.mlp.model.weight",
        )
    }
    proj = f"language_model.{_NVFP4}"
    assert out[f"{proj}.weight"] is packed
    assert out[f"{proj}.weight_global_scale"] is weight_global_scale
    scale = out[f"{proj}.weight_scale"]
    assert scale.dtype == DType.float8_e4m3fn
    assert Buffer.from_dlpack(scale.data).dtype == DType.float8_e4m3fn
    assert list(scale.shape) == [2, 1]

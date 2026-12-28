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
"""CPU tests for the FLUX.2 ModuleV3 model config's quant-plan selection.

Pins the int8 W8A8 trim: the V3 executors implement neither the RTN
weight requant nor the load-time consistency guard, so the V3 config
must never select int8. The ``APPLE_FLUX2_INT8_W8A8`` override and the
klein-on-M5 default both stay V2-only.
"""

from __future__ import annotations

import pytest
from max.driver import CPU as HostCPU
from max.driver import Device
from max.dtype import DType
from max.nn.quant_config import QuantFormat
from max.pipelines.architectures.flux2_modulev3.model_config import Flux2Config

# Klein transformer configs ship an explicit ``"guidance_embeds": false``.
KLEIN_CONFIG = {"guidance_embeds": False}


def _devices() -> list[Device]:
    return [HostCPU()]


def test_bf16_klein_stays_bf16_with_int8_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A bf16 klein checkpoint builds no quant plan, env override or not."""
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "1")
    cfg = Flux2Config.initialize_from_config(
        KLEIN_CONFIG, "bfloat16", _devices()
    )
    assert cfg.quant_config is None
    assert cfg.dtype == DType.bfloat16


def test_nvfp4_encoding_keeps_nvfp4_plan_with_int8_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The NVFP4 encoding builds the NVFP4 plan; the int8 override is inert."""
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "1")
    cfg = Flux2Config.initialize_from_config(
        KLEIN_CONFIG, "float4_e2m1fnx2", _devices()
    )
    assert cfg.quant_config is not None
    assert cfg.quant_config.format == QuantFormat.NVFP4
    assert not cfg.quant_config.is_int8_w8a8
    # FP4 is weight-only: compute stays bfloat16.
    assert cfg.dtype == DType.bfloat16

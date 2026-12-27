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
"""Tests for the FLUX.2 int8 W8A8 selection.

The int8 W8A8 path defaults ON only for klein (guidance-distilled,
``guidance_embeds: false``) checkpoints when every device is an Apple
M5 GPU; ``APPLE_FLUX2_INT8_W8A8`` is a two-way override (the deprecated
``FLUX2_KLEIN_INT8_W8A8`` alias still works, with a warning). FLUX.2-dev and
non-M5 devices stay bf16 by default, and a force-on request on a non-M5
device must warn and fall back to bf16 (the int8 op is M5-only), never raise.
The weights quantize as they load, so only a bf16 checkpoint selects int8.
"""

from __future__ import annotations

import logging
from unittest.mock import Mock, PropertyMock

import pytest
from max.driver import CPU as HostCPU
from max.driver import ArchitectureVersion, Device
from max.dtype import DType
from max.nn.quant_config import QuantConfig, QuantFormat, WeightSource
from max.pipelines.architectures.flux2_modulev3 import model_config
from max.pipelines.architectures.flux2_modulev3.model_config import (
    Flux2BlockQuant,
    Flux2Config,
    _int8_w8a8_enabled,
    _int8_w8a8_forced,
    _is_apple_m5_or_newer,
    _make_int8_w8a8_config,
)

# Klein transformer configs ship an explicit ``"guidance_embeds": false``;
# dev configs omit the key entirely (Flux2Config defaults it to True).
KLEIN_CONFIG = {"guidance_embeds": False}
DEV_CONFIG: dict[str, object] = {}

M5 = Mock(api="metal", architecture_version=ArchitectureVersion(5, 0))
M6 = Mock(api="metal", architecture_version=ArchitectureVersion(6, 0))
M4 = Mock(api="metal", architecture_version=ArchitectureVersion(4, 0))
# A major of 10 passes the generation check; only the ``api`` gate rejects it.
CUDA = Mock(api="cuda", architecture_version=ArchitectureVersion(10, 0))
CPU = Mock(api="cpu")


def test_is_apple_m5_or_newer() -> None:
    assert _is_apple_m5_or_newer(M5)
    assert _is_apple_m5_or_newer(M6)
    assert not _is_apple_m5_or_newer(M4)
    assert not _is_apple_m5_or_newer(CUDA)
    assert not _is_apple_m5_or_newer(CPU)
    # Metal device whose architecture lookup raises (unknown device name).
    unknown = Mock(api="metal")
    type(unknown).architecture_version = PropertyMock(
        side_effect=ValueError("Unknown device name")
    )
    assert not _is_apple_m5_or_newer(unknown)


def _delenv_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    """Clears both the primary env override and its deprecated alias."""
    monkeypatch.delenv("APPLE_FLUX2_INT8_W8A8", raising=False)
    monkeypatch.delenv("FLUX2_KLEIN_INT8_W8A8", raising=False)


def test_default_on_for_klein_on_m5(monkeypatch: pytest.MonkeyPatch) -> None:
    _delenv_overrides(monkeypatch)
    assert _int8_w8a8_enabled(KLEIN_CONFIG, [M5])


def test_default_off_outside_klein_m5(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _delenv_overrides(monkeypatch)
    # dev (no guidance_embeds key) stays bf16 even on M5.
    assert not _int8_w8a8_enabled(DEV_CONFIG, [M5])
    assert not _int8_w8a8_enabled({"guidance_embeds": True}, [M5])
    # klein on anything that is not exclusively M5 stays bf16.
    assert not _int8_w8a8_enabled(KLEIN_CONFIG, [M4])
    assert not _int8_w8a8_enabled(KLEIN_CONFIG, [CUDA])
    assert not _int8_w8a8_enabled(KLEIN_CONFIG, [CPU])
    assert not _int8_w8a8_enabled(KLEIN_CONFIG, [M5, CUDA])
    assert not _int8_w8a8_enabled(KLEIN_CONFIG, [])


def test_env_override_forces_on(monkeypatch: pytest.MonkeyPatch) -> None:
    # On M5 the force-on bypasses the klein gate (dev config enables too).
    for value in ("1", "true", "yes", "TRUE"):
        monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", value)
        assert _int8_w8a8_enabled(DEV_CONFIG, [M5])
        assert _int8_w8a8_enabled(KLEIN_CONFIG, [M5])


def test_env_override_force_on_non_m5_falls_back(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Force-on with a non-M5 device warns and falls back to bf16, no raise.

    The int8 W8A8 matmul op is Apple-M5-only; honoring the force-on
    elsewhere would raise at graph build.
    """
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "1")
    device_cases: list[list[Device]] = [[CUDA], [M4], [CPU], [M5, CUDA], []]
    for devices in device_cases:
        with caplog.at_level(logging.WARNING, logger="max.pipelines"):
            caplog.clear()
            assert not _int8_w8a8_enabled(KLEIN_CONFIG, devices)
        assert any(
            "only implemented for Apple M5" in r.message for r in caplog.records
        )


def test_env_override_forces_off(monkeypatch: pytest.MonkeyPatch) -> None:
    for value in ("0", "false", "off", ""):
        monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", value)
        assert not _int8_w8a8_enabled(KLEIN_CONFIG, [M5])


def test_int8_w8a8_forced_tri_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """``_int8_w8a8_forced``: None unset, False off, True on-M5 only."""
    _delenv_overrides(monkeypatch)
    assert _int8_w8a8_forced([M5]) is None
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "0")
    assert _int8_w8a8_forced([M5]) is False
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "1")
    assert _int8_w8a8_forced([M5]) is True
    assert _int8_w8a8_forced([CUDA]) is False


def test_deprecated_env_alias(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The deprecated ``FLUX2_KLEIN_INT8_W8A8`` name still works and warns.

    The warning fires once per process, and the primary
    ``APPLE_FLUX2_INT8_W8A8`` takes precedence when both are set.
    """
    _delenv_overrides(monkeypatch)
    monkeypatch.setenv("FLUX2_KLEIN_INT8_W8A8", "1")
    monkeypatch.setattr(model_config, "_warned_deprecated_env_var", False)
    with caplog.at_level(logging.WARNING, logger="max.pipelines"):
        assert _int8_w8a8_forced([M5]) is True
    assert any(
        "deprecated" in r.message and "APPLE_FLUX2_INT8_W8A8" in r.message
        for r in caplog.records
    )
    # One-time: a second read honors the alias without warning again.
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="max.pipelines"):
        assert _int8_w8a8_forced([M5]) is True
    assert not any("deprecated" in r.message for r in caplog.records)
    # The old name forces off too (full value semantics, not just on).
    monkeypatch.setenv("FLUX2_KLEIN_INT8_W8A8", "0")
    assert _int8_w8a8_forced([M5]) is False
    # The primary name wins when both are set.
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "0")
    monkeypatch.setenv("FLUX2_KLEIN_INT8_W8A8", "1")
    assert _int8_w8a8_forced([M5]) is False


def test_bf16_klein_on_m5_quantizes_every_block_linear_on_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _delenv_overrides(monkeypatch)
    monkeypatch.setattr(model_config, "_is_apple_m5_or_newer", lambda d: True)
    cfg = Flux2Config.initialize_from_config(
        KLEIN_CONFIG, "bfloat16", [HostCPU()]
    )
    assert cfg.quant_config is not None
    assert cfg.quant_config.is_int8_w8a8
    assert cfg.quant_config.source == WeightSource.QUANTIZE
    # The int8 matmul takes and returns bfloat16 activations.
    assert cfg.dtype == DType.bfloat16
    plan = model_config.Flux2BlockQuant.resolve(
        0, cfg.quant_config, frozenset()
    )
    assert all(quant == cfg.quant_config for quant in _linear_plans(plan))


def test_bf16_klein_off_m5_stays_bf16_with_int8_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "1")
    cfg = Flux2Config.initialize_from_config(
        KLEIN_CONFIG, "bfloat16", [HostCPU()]
    )
    assert cfg.quant_config is None
    assert cfg.dtype == DType.bfloat16


def test_nvfp4_encoding_int8_requant_selection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NVFP4 encoding: unset keeps W4A16 NVFP4; force-on on M5 requants int8.

    Force-on with a non-M5 device falls back to the NVFP4 W4A16 config
    (with a warning), never the Apple-only int8 op.
    """
    devices: list[Device] = [HostCPU()]

    _delenv_overrides(monkeypatch)
    cfg = Flux2Config.initialize_from_config({}, "float4_e2m1fnx2", devices)
    assert cfg.quant_config is not None
    assert cfg.quant_config.format == QuantFormat.NVFP4

    monkeypatch.setenv("APPLE_FLUX2_INT8_W8A8", "1")
    monkeypatch.setattr(model_config, "_is_apple_m5_or_newer", lambda d: True)
    cfg = Flux2Config.initialize_from_config({}, "float4_e2m1fnx2", devices)
    assert cfg.quant_config is not None
    assert cfg.quant_config.is_int8_w8a8
    assert cfg.quant_config.source == WeightSource.QUANTIZE
    assert cfg.quant_config.source_format == "nvfp4"

    monkeypatch.setattr(model_config, "_is_apple_m5_or_newer", lambda d: False)
    cfg = Flux2Config.initialize_from_config({}, "float4_e2m1fnx2", devices)
    assert cfg.quant_config is not None
    assert cfg.quant_config.format == QuantFormat.NVFP4


def test_nvfp4_requant_decodes_only_the_linears_stored_in_nvfp4() -> None:
    """Every block Linear runs int8; only NVFP4-stored ones decode NVFP4.

    Without per-layer metadata the dev checkpoint stores the image stream
    in NVFP4 and the text stream's attention in bf16.
    """
    requant = _make_int8_w8a8_config(1, 1, source_format="nvfp4")

    plan = Flux2BlockQuant.resolve(0, requant, frozenset())

    assert all(
        quant is not None and quant.is_int8_w8a8
        for quant in _linear_plans(plan)
    )
    sources = {
        name: getattr(plan, name).source_format
        for name in ("attn_qkv", "attn_out", "ff", "ff_context")
    }
    assert sources == dict.fromkeys(sources, "nvfp4")
    assert plan.added_attn_qkv is not None
    assert plan.added_attn_qkv.source_format is None
    assert plan.added_attn_out is not None
    assert plan.added_attn_out.source_format is None


def _linear_plans(plan: Flux2BlockQuant) -> list[QuantConfig | None]:
    return [
        plan.attn_qkv,
        plan.attn_out,
        plan.added_attn_qkv,
        plan.added_attn_out,
        plan.ff,
        plan.ff_context,
    ]

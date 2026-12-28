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
"""Tests the model worker's memory manager cap on unified memory."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from max.driver import Device
from max.pipelines.lib import memory_ledger
from max.serve.pipelines import model_worker

GIB = 1 << 30
SIZE_ENV = model_worker._MEMORY_MANAGER_SIZE_ENV
PERCENT_ENV = model_worker._MEMORY_MANAGER_PERCENT_ENV
ONLY_ENV = model_worker._MEMORY_MANAGER_ONLY_ENV


def _config(utilization: float) -> MagicMock:
    config = MagicMock()
    config.model.device_specs = [MagicMock()]
    config.model.kv_cache.device_memory_utilization = utilization
    return config


def _device(unified: bool) -> MagicMock:
    device = MagicMock(spec=Device)
    device.is_host = False
    device.api = "cuda"
    device.is_host_unified = unified
    device.stats = {"total_memory": 100 * GIB, "free_memory": 90 * GIB}
    return device


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(model_worker, "_set_for_worker", {})
    # setenv first, so teardown also removes what the code under test sets.
    for name in (SIZE_ENV, PERCENT_ENV, ONLY_ENV):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)


def test_unified_gpu_caps_the_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model_worker, "load_device", lambda _: _device(unified=True)
    )
    model_worker._cap_unified_memory_manager_for_worker(_config(0.9))
    # 100 * 0.9 - 10 in use - the host reserve.
    expected = 80 * GIB - memory_ledger._UNIFIED_HOST_RESERVE_BYTES
    assert int(model_worker.os.environ[SIZE_ENV]) == expected
    assert model_worker.os.environ[ONLY_ENV] == "1"


def test_discrete_gpu_is_unchanged(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        model_worker, "load_device", lambda _: _device(unified=False)
    )
    model_worker._cap_unified_memory_manager_for_worker(_config(0.9))
    assert SIZE_ENV not in model_worker.os.environ
    assert ONLY_ENV not in model_worker.os.environ


@pytest.mark.parametrize("name", [SIZE_ENV, PERCENT_ENV])
def test_user_size_wins(monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    monkeypatch.setenv(name, "50")
    load = MagicMock()
    monkeypatch.setattr(model_worker, "load_device", load)
    model_worker._cap_unified_memory_manager_for_worker(_config(0.9))
    load.assert_not_called()
    assert model_worker.os.environ[name] == "50"


def test_user_manager_only_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(ONLY_ENV, "0")
    monkeypatch.setattr(
        model_worker, "load_device", lambda _: _device(unified=True)
    )
    model_worker._cap_unified_memory_manager_for_worker(_config(0.9))
    assert SIZE_ENV in model_worker.os.environ
    assert model_worker.os.environ[ONLY_ENV] == "0"


def test_a_later_worker_recomputes_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    device = _device(unified=True)
    monkeypatch.setattr(model_worker, "load_device", lambda _: device)
    model_worker._cap_unified_memory_manager_for_worker(_config(0.9))
    device.stats = {"total_memory": 100 * GIB, "free_memory": 50 * GIB}
    model_worker._cap_unified_memory_manager_for_worker(_config(0.9))
    expected = 40 * GIB - memory_ledger._UNIFIED_HOST_RESERVE_BYTES
    assert int(model_worker.os.environ[SIZE_ENV]) == expected

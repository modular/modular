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
"""Mach availability, with the runtime extension faked."""

from __future__ import annotations

import importlib.machinery
from collections.abc import Iterator
from types import SimpleNamespace

import pytest
from max.experimental.cascade.mach import availability


@pytest.fixture(autouse=True)
def _clear_cache() -> Iterator[None]:
    availability.mach_unavailable_reason.cache_clear()
    yield
    availability.mach_unavailable_reason.cache_clear()


def _fake_runtime(
    monkeypatch: pytest.MonkeyPatch, import_module: object
) -> None:
    monkeypatch.setattr(
        availability.importlib.util,
        "find_spec",
        lambda name: importlib.machinery.ModuleSpec(name, None),
    )
    monkeypatch.setattr(availability.importlib, "import_module", import_module)


def test_missing_runtime_is_a_reason(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        availability.importlib.util, "find_spec", lambda name: None
    )
    assert (
        availability.mach_unavailable_reason()
        == "the cascade Rust runtime is not part of this build"
    )


def test_runtime_without_mach_is_a_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_runtime(
        monkeypatch,
        lambda name: SimpleNamespace(registered_workers=lambda: ["Adder"]),
    )
    assert (
        availability.mach_unavailable_reason()
        == "the cascade Rust runtime was built without the mach feature"
    )


def test_runtime_with_mach_is_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _fake_runtime(
        monkeypatch,
        lambda name: SimpleNamespace(
            registered_workers=lambda: ["Adder", "MachModelWorker"]
        ),
    )
    assert availability.mach_unavailable_reason() is None


def test_runtime_that_fails_to_load_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail(name: str) -> object:
        raise ImportError("libmax.so: cannot open shared object file")

    _fake_runtime(monkeypatch, fail)
    with pytest.raises(RuntimeError, match=r"failed to load: libmax\.so"):
        availability.mach_unavailable_reason()

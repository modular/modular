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
"""Importing max.serve.fast_tokenizer without its extension, as max installs it
without max-serve-libs."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import sys
from collections.abc import Sequence
from types import ModuleType

import pytest

PACKAGE = "max.serve.fast_tokenizer"
EXTENSION = f"{PACKAGE}._fast_tokenizer"


class _FailingFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Fails the extension's import with a missing dependency of its own."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None,
        target: ModuleType | None = None,
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname != EXTENSION:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(
        self, spec: importlib.machinery.ModuleSpec
    ) -> ModuleType | None:
        return None

    def exec_module(self, module: ModuleType) -> None:
        raise ModuleNotFoundError("No module named 'numpy'", name="numpy")


@pytest.fixture
def fresh_import(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (PACKAGE, EXTENSION):
        monkeypatch.delitem(sys.modules, name, raising=False)


@pytest.mark.usefixtures("fresh_import")
def test_a_missing_extension_reads_as_a_missing_package(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, EXTENSION, None)
    with pytest.raises(ModuleNotFoundError) as caught:
        importlib.import_module(PACKAGE)
    assert caught.value.name == PACKAGE


@pytest.mark.usefixtures("fresh_import")
def test_a_missing_dependency_of_the_extension_propagates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(sys, "meta_path", [_FailingFinder(), *sys.meta_path])
    with pytest.raises(ModuleNotFoundError) as caught:
        importlib.import_module(PACKAGE)
    assert caught.value.name == "numpy"

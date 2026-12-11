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
"""Tests for the import-to-dependency matching of ``pydeps_test``."""

from pathlib import Path

from import_dependency_compare import check_dependencies_against_imports

_LOCK = "@@rules_pycross++lock_file+modular_pip_lock_file_repo//deps:"
_PYTEST = _LOCK + "pytest@8.2.2"
_PYYAML = _LOCK + "pyyaml@6.0.2"


def test_every_name_of_a_multi_name_import_marks_its_dep_used(
    tmp_path: Path,
) -> None:
    (tmp_path / "module.py").write_text("import pytest, yaml\n")
    unresolved, unused = check_dependencies_against_imports(
        working_dir=tmp_path,
        sources={Path("module.py")},
        absolute_srcs=set(),
        third_party_deps={_PYTEST, _PYYAML},
        ignore_extra_deps=set(),
        ignore_unresolved_imports=set(),
        deps_info={},
        no_src_deps=set(),
    )
    assert unresolved == set()
    assert unused == set()

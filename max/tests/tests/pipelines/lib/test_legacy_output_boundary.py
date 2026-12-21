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
"""No ModuleV3, shared pipeline, serve or contrib code names the legacy enums.

``ReturnLogits`` and ``ReturnHiddenStates`` survive only in the legacy layer
and in the graph-API architecture packages named below, which build their own
outputs. The test parses every staged architecture package, the shared
pipeline, sampling and speculative code, ``max.nn`` outside its legacy layer,
``max.serve`` and the contrib architectures, and fails on any other import or
use. A new architecture is scanned by default, so the guard fails closed.
"""

import ast
import os
from pathlib import Path

_ENUMS = ("ReturnLogits", "ReturnHiddenStates")

_ARCHITECTURES = "max/python/max/pipelines/architectures/"

# The graph-API architecture packages, which still build the legacy outputs.
_GRAPH_API = frozenset(
    {
        "deepseekV3_common",
        "deepseekV3_2",
        "deepseekV4",
        "dflash2_qwen3_5",
        "eagle_common",
        "eagle_llama3",
        "gemma4",
        "gemma4_assistant",
        "gemma_common",
        "kimik2_5",
        "laguna",
        "llama3",
        "mamba",
        "minimax_m2",
        "qwen2_5vl",
        "qwen3_5",
    }
)

_SCAN_PREFIXES = (
    _ARCHITECTURES,
    "max/python/max/pipelines/lib/",
    "max/python/max/pipelines/sampling/",
    "max/python/max/pipelines/speculative/",
    "max/python/max/serve/",
    "max/python/max/nn/",
    "max/contrib/python/max_contrib/architectures/",
)
_LEGACY = "max/python/max/nn/legacy/"


def _workspace_root() -> Path:
    """Locates the workspace without importing any of the scanned code.

    Under bazel the sources arrive as ``data`` in the runfiles tree, whose
    root ``TEST_SRCDIR`` names. Outside bazel, walk up from this file.
    """
    srcdir = os.environ.get("TEST_SRCDIR")
    if srcdir:
        roots = sorted(Path(srcdir).glob("*/max/python/max"))
        if roots:
            return roots[0].parents[2]
        if os.environ.get("RUNFILES_MANIFEST_FILE"):
            # A manifest-only tree lists the files but materializes none.
            return Path(srcdir) / "_main"
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "max" / "python" / "max").is_dir():
            return parent
    raise AssertionError(f"could not locate the workspace from {here}")


_ROOT = _workspace_root()


def _architecture_packages() -> list[str]:
    """Returns every architecture package the build lists.

    Bazel passes the packages it stages; outside bazel, every directory of
    the architectures tree with a ``BUILD.bazel`` is one.
    """
    staged = os.environ.get("ARCHITECTURE_PACKAGES")
    if staged is not None:
        return staged.split()
    return sorted(
        path.parent.relative_to(_ROOT / _ARCHITECTURES).as_posix()
        for path in (_ROOT / _ARCHITECTURES).glob("**/BUILD.bazel")
        if path.parent != _ROOT / _ARCHITECTURES
    )


def _is_scanned(name: str) -> bool:
    if name.startswith(_ARCHITECTURES):
        return name.removeprefix(_ARCHITECTURES).split("/")[0] not in _GRAPH_API
    return name.startswith(_SCAN_PREFIXES) and not name.startswith(_LEGACY)


def _staged_files() -> list[tuple[str, Path]]:
    """Returns each staged source as its workspace path and real path."""
    found: list[tuple[str, Path]] = []
    for root in (_ROOT / "max" / "python" / "max", _ROOT / "max" / "contrib"):
        for dirpath, _, names in os.walk(root, followlinks=True):
            for name in sorted(names):
                if name.endswith(".py"):
                    path = Path(dirpath) / name
                    found.append((path.relative_to(_ROOT).as_posix(), path))
    if found:
        return found
    manifest = os.environ.get("RUNFILES_MANIFEST_FILE")
    if not manifest:
        return []
    entries: dict[str, Path] = {}
    for line in Path(manifest).read_text().splitlines():
        name, _, real = line.partition(" ")
        if name.startswith("_main/"):
            entries[name.removeprefix("_main/")] = Path(real)
    return [
        (name, path)
        for name, path in sorted(entries.items())
        if name.endswith(".py")
    ]


def _enum_uses(tree: ast.Module) -> list[str]:
    """Returns each import or attribute use of the two enums the tree holds."""
    uses: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in (
            "max.nn.outputs",
            "max.nn.legacy.outputs",
        ):
            uses.extend(
                f"import {alias.name}"
                for alias in node.names
                if alias.name in _ENUMS
            )
        elif isinstance(node, ast.Attribute) and node.attr in _ENUMS:
            uses.append(f"attribute {node.attr}")
        elif isinstance(node, ast.Name) and node.id in _ENUMS:
            uses.append(f"name {node.id}")
    return uses


def test_every_scanned_tree_is_staged() -> None:
    """A runfiles change must not turn the guard green while nothing is read,
    and the allowlist names only packages that exist."""
    names = {name for name, _ in _staged_files()}
    packages = _architecture_packages()
    unstaged = [
        package
        for package in packages
        if not any(
            name.startswith(f"{_ARCHITECTURES}{package}/") for name in names
        )
    ]
    assert not unstaged, f"architecture packages not staged: {unstaged}"
    assert _GRAPH_API <= set(packages), sorted(_GRAPH_API - set(packages))
    for prefix in _SCAN_PREFIXES:
        assert any(name.startswith(prefix) for name in names), prefix


def test_no_shared_code_names_the_legacy_enums() -> None:
    """Every scanned file parses and is enum-free."""
    offenders: list[str] = []
    for name, path in _staged_files():
        if not _is_scanned(name):
            continue
        uses = _enum_uses(ast.parse(path.read_text(), filename=name))
        if uses:
            offenders.append(f"{name}: {', '.join(sorted(set(uses)))}")
    assert not offenders, (
        "files outside the legacy boundary name the output enums:\n  "
        + "\n  ".join(offenders)
    )

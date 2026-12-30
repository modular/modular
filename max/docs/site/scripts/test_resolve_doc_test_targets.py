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
"""Unit tests for resolve-doc-test-targets.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parent / "resolve-doc-test-targets.py"
_PKG = "//max/docs/site/code/demo"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "resolve_doc_test_targets", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def res() -> ModuleType:
    return _load()


def _rule(
    name: str,
    rule_class: str,
    inputs: list[str],
    tags: list[str] | None = None,
    compatible_with: list[str] | None = None,
) -> str:
    attributes = [
        {"name": "tags", "stringListValue": tags or []},
        {
            "name": "target_compatible_with",
            "stringListValue": compatible_with or [],
        },
    ]
    return json.dumps(
        {
            "type": "RULE",
            "rule": {
                "name": f"{_PKG}:{name}",
                "ruleClass": rule_class,
                "attribute": attributes,
                "ruleInput": inputs,
            },
        }
    )


def _source(name: str) -> str:
    return json.dumps(
        {"type": "SOURCE_FILE", "sourceFile": {"name": f"{_PKG}:{name}"}}
    )


def _binary_and_test(
    stem: str,
    *,
    tags: list[str] | None = None,
    binary_compatible_with: list[str] | None = None,
    test_compatible_with: list[str] | None = None,
) -> list[str]:
    return [
        _source(f"{stem}.py"),
        _rule(
            stem,
            "py_binary",
            [f"{_PKG}:{stem}.py", "//max/python/max:tensor"],
            compatible_with=binary_compatible_with,
        ),
        _rule(
            f"{stem}_test",
            "binary_test",
            [f"{_PKG}:{stem}"],
            tags=tags,
            compatible_with=test_compatible_with,
        ),
        # Lint tests depend on the source too, but CI does not run the code.
        _rule(
            f"{stem}.pydeps_test",
            "pydeps_test",
            [f"{_PKG}:{stem}.py"],
            tags=["pydeps"],
        ),
    ]


def _query_lines() -> list[str]:
    return [
        # Incompatible only on macOS: select() flattens to this label.
        *_binary_and_test(
            "cpu",
            tags=["skip-ci-asan"],
            test_compatible_with=["@platforms//:incompatible"],
        ),
        # The CPU lane still runs a gpu-tagged test with no GPU constraint.
        *_binary_and_test("tagged_gpu", tags=["gpu"]),
        *_binary_and_test(
            "constrained_gpu",
            tags=["gpu"],
            binary_compatible_with=["//:has_gpu"],
        ),
        *_binary_and_test(
            "untagged_gpu", binary_compatible_with=["//:has_gpu"]
        ),
        *_binary_and_test("manual", tags=["gpu", "manual"]),
        _source("helper.py"),
        _source("README.md"),
    ]


def test_build_test_map_statuses(res: ModuleType, tmp_path: Path) -> None:
    rules, source_files = res.parse_query_output(_query_lines())
    code = tmp_path / "max" / "docs" / "site" / "code" / "demo"
    code.mkdir(parents=True)
    (code / "no_build.mojo").write_text("def main():\n    pass\n")

    test_map = res.build_test_map(rules, source_files, tmp_path)
    statuses = {
        Path(path).name: entry["status"]
        for path, entry in test_map["sources"].items()
    }
    assert statuses == {
        "cpu.py": "ci",
        "tagged_gpu.py": "ci",
        "constrained_gpu.py": "gpu_only",
        "untagged_gpu.py": "gpu_only",
        "manual.py": "manual_only",
        "helper.py": "no_test",
        "no_build.mojo": "no_test",
    }
    assert test_map["sources"]["max/docs/site/code/demo/cpu.py"]["tests"] == [
        f"{_PKG}:cpu_test"
    ]
    assert f"{_PKG}:cpu.pydeps_test" not in test_map["tests"]
    untagged = test_map["tests"][f"{_PKG}:untagged_gpu_test"]
    assert untagged["needs_gpu"] and untagged["gpu_untagged"]
    tagged = test_map["tests"][f"{_PKG}:tagged_gpu_test"]
    assert not tagged["needs_gpu"] and not tagged["gpu_untagged"]
    constrained = test_map["tests"][f"{_PKG}:constrained_gpu_test"]
    assert constrained["needs_gpu"] and not constrained["gpu_untagged"]
    summary = res.summarize(test_map, Path("test-map.json"))
    assert "Wrote the test map to test-map.json." in summary
    assert "  2 are tested in CI" in summary
    assert "  2 have no test" in summary
    assert 'not tagged "gpu"' in summary
    assert f"  {_PKG}:untagged_gpu_test" in summary


def test_status_prefers_strongest_test(res: ModuleType) -> None:
    def test(manual: bool, needs_gpu: bool) -> object:
        return res.TestTarget(
            label="//x:t",
            tags=(),
            manual=manual,
            needs_gpu=needs_gpu,
            gpu_untagged=False,
        )

    assert res.status_for([test(True, False), test(False, False)]) == "ci"
    assert res.status_for([test(True, False), test(False, True)]) == (
        "gpu_only"
    )
    assert res.status_for([test(True, True)]) == "manual_only"
    assert res.status_for([]) == "no_test"


def test_label_to_path(res: ModuleType) -> None:
    assert (
        res.label_to_path("//max/examples/custom_ops:kernels/add_one.mojo")
        == "max/examples/custom_ops/kernels/add_one.mojo"
    )
    assert res.label_to_path("@platforms//:incompatible") is None


def test_main_reads_saved_query(res: ModuleType, tmp_path: Path) -> None:
    for package in res.SCOPE_PACKAGES:
        (tmp_path / package).mkdir(parents=True)
    query = tmp_path / "query.jsonl"
    query.write_text("\n".join(_query_lines()) + "\n")
    output = tmp_path / "test-map.json"
    assert (
        res.main(
            [
                "--query-output",
                str(query),
                "--output",
                str(output),
                "--repo-root",
                str(tmp_path),
            ]
        )
        == 0
    )
    payload = json.loads(output.read_text())
    assert payload["schema_version"] == 1
    assert len(payload["sources"]) == 6


def test_main_explains_bad_inputs(
    res: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "test-map.json"
    assert (
        res.main(["--repo-root", str(tmp_path), "--output", str(output)]) == 1
    )
    assert "does not look like the modular repo" in capsys.readouterr().err

    for package in res.SCOPE_PACKAGES:
        (tmp_path / package).mkdir(parents=True)
    missing = tmp_path / "nope.jsonl"
    args = ["--repo-root", str(tmp_path), "--output", str(output)]
    assert res.main([*args, "--query-output", str(missing)]) == 1
    assert "does not exist" in capsys.readouterr().err

    empty = tmp_path / "empty.jsonl"
    empty.write_text(_source("helper.py") + "\n")
    assert res.main([*args, "--query-output", str(empty)]) == 1
    assert "found no test targets" in capsys.readouterr().err

    assert res.main([*args, "--bazel", "./no-such-bazel"]) == 1
    assert "Could not run Bazel" in capsys.readouterr().err
    assert not output.exists()


def test_failed_query_shows_bazel_output(
    res: ModuleType, tmp_path: Path
) -> None:
    bazel = tmp_path / "fake-bazel"
    bazel.write_text(
        "#!/bin/sh\necho 'ERROR: BUILD.bazel:3: bad rule' >&2\nexit 7\n"
    )
    bazel.chmod(0o755)
    with pytest.raises(res.ResolveError, match="bad rule"):
        res.run_query(tmp_path, str(bazel))

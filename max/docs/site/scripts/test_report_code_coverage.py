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
"""Unit tests for report-code-coverage.py."""

from __future__ import annotations

import importlib.util
import io
import json
import shutil
import subprocess
import sys
import tarfile
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parent / "report-code-coverage.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "report_code_coverage", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def cov() -> ModuleType:
    return _load()


def _block(
    cov: ModuleType,
    status: str,
    *,
    ratio: float = 1.0,
    source: str | None = None,
    ci_status: str | None = None,
    ignore_reason: str | None = None,
    line: int = 1,
) -> object:
    return cov.BlockResult(
        line=line,
        language="python",
        status=status,
        match_ratio=0.0 if status == "ignored" else ratio,
        source=source,
        ci_status=ci_status,
        ignore_reason=ignore_reason,
    )


_LINES = ("alpha = 1", "beta = 2", "gamma = 3", "delta = 4")
_BLOCK_TEXT = "\n".join(_LINES) + "\n"


def test_extract_blocks_filters_language(cov: ModuleType) -> None:
    text = """\
Intro.

```python
print("py")
```

```mojo
print("mojo")
```

```bash
echo hi
```

```text
not code
```
"""
    blocks = cov.extract_blocks(text)
    assert [(b.language, b.line) for b in blocks] == [
        ("python", 3),
        ("mojo", 7),
    ]


def test_extract_blocks_keeps_fence_attributes(cov: ModuleType) -> None:
    text = """\
```python title="foo.py" {11-17}
x = 1
```
"""
    blocks = cov.extract_blocks(text)
    assert len(blocks) == 1
    assert blocks[0].language == "python"
    assert blocks[0].line == 1
    assert blocks[0].text == "x = 1\n"


def test_extract_blocks_handles_indented_fences(cov: ModuleType) -> None:
    text = """\
1. First step:

   ```python
   value = 2
   ```
"""
    blocks = cov.extract_blocks(text)
    assert len(blocks) == 1
    assert blocks[0].language == "python"
    assert "value = 2" in blocks[0].text
    assert not blocks[0].text.startswith("   ")


def test_normalize_lines_drops_comments_and_blanks(cov: ModuleType) -> None:
    text = """\
# license
# DOC: develop/broadcasting.mdx

from max.tensor import Tensor

# Output:
#   [Dim(4)]

activations = Tensor.zeros([4, 8])
"""
    assert cov.normalize_lines(text) == [
        "from max.tensor import Tensor",
        "activations = Tensor.zeros([4, 8])",
    ]


def test_match_block_covers_excerpt_without_comments(cov: ModuleType) -> None:
    source = cov.SourceFile(
        path=Path("max/docs/site/code/develop/broadcasting/auto_broadcast.py"),
        doc_ref="develop/broadcasting.mdx",
        lines=tuple(
            cov.normalize_lines(
                """\
# license header
# DOC: develop/broadcasting.mdx

# Output:
#   [Dim(4), Dim(8)]

from max.tensor import Tensor

activations = Tensor.zeros([4, 8])
bias = Tensor.ones([8])
result = activations + bias
print(result.shape)
"""
            )
        ),
    )
    block = cov.CodeBlock(
        line=86,
        language="python",
        text="""\
from max.tensor import Tensor

activations = Tensor.zeros([4, 8])
bias = Tensor.ones([8])
result = activations + bias
print(result.shape)
""",
    )
    result = cov.match_block(block, "develop/broadcasting.mdx", [source])
    assert result.status == "tested"
    assert result.match_ratio == 1.0
    assert result.source == str(source.path)


def test_match_block_partial_when_half_the_lines_hit(cov: ModuleType) -> None:
    source = cov.SourceFile(
        path=Path("max/docs/site/code/develop/example.py"),
        doc_ref="develop/example.mdx",
        lines=("from max.tensor import Tensor", "print(x.shape)"),
    )
    block = cov.CodeBlock(
        line=10,
        language="python",
        text="""\
from max.tensor import Tensor
x = Tensor.zeros([2])
y = x + x
print(x.shape)
""",
    )
    result = cov.match_block(block, "develop/example.mdx", [source])
    assert result.status == "partial"
    assert result.match_ratio == 0.5


def test_match_block_prefers_doc_tagged_source(cov: ModuleType) -> None:
    tagged = cov.SourceFile(
        path=Path("max/docs/site/code/develop/page/a.py"),
        doc_ref="develop/page.mdx",
        lines=("alpha = 1", "beta = 2", "gamma = 3", "delta = 4"),
    )
    other = cov.SourceFile(
        path=Path("max/examples/other.py"),
        doc_ref="develop/other.mdx",
        lines=("alpha = 1", "beta = 2", "gamma = 3", "delta = 4"),
    )
    block = cov.CodeBlock(
        line=4,
        language="python",
        text="alpha = 1\nbeta = 2\ngamma = 3\ndelta = 4\n",
    )
    result = cov.match_block(block, "develop/page.mdx", [other, tagged])
    assert result.status == "tested"
    assert result.source == str(tagged.path)
    assert result.header_warning is None


def test_parse_doc_header_strips_site_prefix(cov: ModuleType) -> None:
    assert (
        cov.parse_doc_header("# DOC: develop/basic-ops.mdx extra")
        == "develop/basic-ops.mdx"
    )
    assert (
        cov.parse_doc_header("# DOC: max/docs/site/docs/develop/basic-ops.mdx")
        == "develop/basic-ops.mdx"
    )
    assert cov.parse_doc_header("# DOC: Mojo/docs/site/manual.mdx") is None
    assert cov.parse_doc_header("print(1)") is None


def test_discover_pages_excludes_configured_trees(
    cov: ModuleType, tmp_path: Path
) -> None:
    site = tmp_path / "docs"
    (site / "develop").mkdir(parents=True)
    (site / "_includes").mkdir()
    (site / "develop" / "page.mdx").write_text("# Page\n")
    (site / "_includes" / "install.mdx").write_text("# include\n")
    (site / "README.md").write_text("# readme\n")

    pages = [p.relative_to(site).as_posix() for p in cov.discover_pages(site)]
    assert pages == ["develop/page.mdx"]


def test_classify_page_categories(cov: ModuleType) -> None:
    empty = cov.classify_page("empty.mdx", [])
    assert empty.category == "no_examples"

    unmatched = _block(cov, "unmatched", ratio=0.0)
    assert cov.classify_page("none.mdx", [unmatched]).category == "no_tests"

    partial = _block(cov, "partial", ratio=0.5, source="code/a.py")
    assert cov.classify_page("partial.mdx", [partial]).category == "no_tests"

    untested = _block(cov, "matched_untested", source="code/a.py")
    assert cov.classify_page("untested.mdx", [untested]).category == (
        "no_tests"
    )

    tested = _block(cov, "tested", source="code/a.py")
    assert cov.classify_page("some.mdx", [tested, partial]).category == (
        "with_tests"
    )

    ignored = _block(cov, "ignored", ignore_reason="live inference client")
    only_ignored = cov.classify_page("openai.mdx", [ignored])
    assert only_ignored.category == "ignored_only"
    assert only_ignored.total == 0
    mixed = cov.classify_page("mixed.mdx", [ignored, unmatched])
    assert mixed.category == "no_tests"
    assert mixed.total == 1


def test_openai_import_skips_inference_block(cov: ModuleType) -> None:
    block = cov.CodeBlock(
        line=117,
        language="python",
        text="""\
from openai import OpenAI

client = OpenAI(
    base_url="http://0.0.0.0:8000/v1",
    api_key="EMPTY",
)
""",
    )
    result = cov.match_block(block, "container.mdx", [])
    assert result.status == "ignored"
    assert result.ignore_reason == "live inference client"

    py_alias = cov.CodeBlock(
        line=10,
        language="py",
        text=(
            "from openai import OpenAI\n"
            "client = OpenAI(api_key='EMPTY')\n"
            "print(client)\n"
            "print(1)\n"
        ),
    )
    assert cov.match_block(py_alias, "serve/text-to-text.mdx", []).status == (
        "ignored"
    )


def test_short_block_is_skipped(cov: ModuleType) -> None:
    block = cov.CodeBlock(
        line=833,
        language="mojo",
        text="# INCORRECT\nshared_counter[0] += my_value\n",
    )
    result = cov.match_block(block, "gpu/block-and-warp.mdx", [])
    assert result.status == "ignored"
    assert result.ignore_reason == "3 or fewer lines"


@pytest.mark.parametrize(
    ("ci_status", "expected"),
    [
        ("ci", "tested"),
        ("gpu_only", "tested"),
        ("unknown", "tested"),
        ("manual_only", "matched_untested"),
        ("no_test", "matched_untested"),
    ],
)
def test_full_match_status_follows_ci_status(
    cov: ModuleType, ci_status: str, expected: str
) -> None:
    source = cov.SourceFile(
        path=Path("max/docs/site/code/develop/page/a.py"),
        doc_ref="develop/page.mdx",
        lines=_LINES,
        ci_status=ci_status,
    )
    block = cov.CodeBlock(line=4, language="python", text=_BLOCK_TEXT)
    result = cov.match_block(block, "develop/page.mdx", [source])
    assert result.status == expected
    assert result.ci_status == ci_status
    assert result.source == str(source.path)


def test_partial_and_unmatched_ignore_ci_status(cov: ModuleType) -> None:
    source = cov.SourceFile(
        path=Path("max/docs/site/code/develop/page/a.py"),
        doc_ref="develop/page.mdx",
        lines=_LINES[:2],
        ci_status="ci",
    )
    half = cov.CodeBlock(line=4, language="python", text=_BLOCK_TEXT)
    assert cov.match_block(half, "develop/page.mdx", [source]).status == (
        "partial"
    )

    other = cov.CodeBlock(
        line=9,
        language="python",
        text="one = 1\ntwo = 2\nthree = 3\nalpha = 1\n",
    )
    result = cov.match_block(other, "develop/page.mdx", [source])
    assert result.status == "unmatched"
    assert result.source is None
    assert result.match_ratio == 0.25


def _write_tree(root: Path) -> None:
    site = root / "max" / "docs" / "site"
    (site / "docs" / "develop").mkdir(parents=True)
    (site / "docs" / "develop" / "page.mdx").write_text(
        "# Page\n\n```python\n" + _BLOCK_TEXT + "```\n\n"
        "```python\nprint(1)\n```\n"
    )
    (site / "docs" / "develop" / "empty.mdx").write_text("# Empty\n")
    code = site / "code" / "develop" / "page"
    code.mkdir(parents=True)
    (code / "a.py").write_text("# DOC: develop/page.mdx\n" + _BLOCK_TEXT)
    (code / "unused.py").write_text("print('never shown')\n")
    (root / "max" / "examples").mkdir(parents=True)


def _write_test_map(path: Path, statuses: dict[str, str]) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "sources": {
                    source: {"status": status, "tests": [f"//x:{status}"]}
                    for source, status in statuses.items()
                },
            }
        )
    )


def test_load_sources_reads_test_map(cov: ModuleType, tmp_path: Path) -> None:
    _write_tree(tmp_path)
    test_map_path = tmp_path / "test-map.json"
    _write_test_map(
        test_map_path,
        {"max/docs/site/code/develop/page/a.py": "gpu_only"},
    )
    test_map = cov.load_test_map(test_map_path)
    sources = {
        str(source.path): source
        for source in cov.load_sources(tmp_path, test_map=test_map)
    }
    tested = sources["max/docs/site/code/develop/page/a.py"]
    assert tested.ci_status == "gpu_only"
    assert tested.test_labels == ("//x:gpu_only",)
    # A file the map leaves out has no test.
    assert sources["max/docs/site/code/develop/page/unused.py"].ci_status == (
        "no_test"
    )

    unchecked = cov.load_sources(tmp_path)
    assert {source.ci_status for source in unchecked} == {"unknown"}


def test_load_test_map_rejects_unknown_status(
    cov: ModuleType, tmp_path: Path
) -> None:
    path = tmp_path / "test-map.json"
    _write_test_map(path, {"a.py": "sometimes"})
    with pytest.raises(cov.ReportError, match="sometimes"):
        cov.load_test_map(path)


def test_warnings_for_untested_and_unmatched_files(cov: ModuleType) -> None:
    untested = cov.SourceFile(
        path=Path("max/docs/site/code/develop/page/a.py"),
        doc_ref="develop/page.mdx",
        lines=_LINES,
        ci_status="manual_only",
    )
    orphan = cov.SourceFile(
        path=Path("max/docs/site/code/develop/page/orphan.py"),
        doc_ref=None,
        lines=("zeta = 6",),
        ci_status="ci",
    )
    block = cov.CodeBlock(line=4, language="python", text=_BLOCK_TEXT)
    result = cov.match_block(block, "develop/page.mdx", [untested, orphan])
    page = cov.classify_page("develop/page.mdx", [result, result])
    warnings = cov.collect_warnings(
        [page], [untested, orphan], ["develop/page.mdx"]
    )
    kinds = [(warning.kind, warning.source) for warning in warnings]
    assert kinds == [
        ("doc_file_without_test", str(untested.path)),
        ("test_without_doc_match", str(orphan.path)),
    ]
    assert "manual" in (warnings[0].detail or "")


def test_report_counts_and_markdown(cov: ModuleType) -> None:
    pages = [
        cov.classify_page("empty.mdx", []),
        cov.classify_page(
            "none.mdx",
            [
                _block(cov, "unmatched", ratio=0.0),
                _block(
                    cov,
                    "matched_untested",
                    source="code/b.py",
                    ci_status="no_test",
                    line=2,
                ),
            ],
        ),
        cov.classify_page(
            "some.mdx",
            [
                _block(cov, "tested", source="code/a.py", ci_status="ci"),
                _block(cov, "partial", ratio=0.5, source="code/a.py", line=2),
                _block(
                    cov, "ignored", ignore_reason="3 or fewer lines", line=3
                ),
            ],
        ),
        cov.classify_page(
            "full.mdx",
            [_block(cov, "tested", source="code/g.mojo", ci_status="gpu_only")],
        ),
    ]
    report = cov.Report(
        generated_at=datetime(2026, 12, 21, tzinfo=timezone.utc),
        pages=pages,
        warnings=[],
        test_map_used=True,
    )
    assert report.block_total == 5
    assert report.block_count("tested") == 2
    assert report.blocks_gpu_only == 1
    assert report.ignored_by_reason == {"3 or fewer lines": 1}
    assert report.tested_percent == 40.0
    assert pages[1].untested_sources == ["code/b.py"]

    text = cov.render_markdown(report)
    assert "- Tested: 2/5 (40%) code blocks" in text
    assert "  - Of those, tested only on GPU CI lanes: 1" in text
    assert "- Matched, but CI does not run the file: 1" in text
    assert "- Ignored (not counted): 1 (3 or fewer lines: 1)" in text
    assert "- Pages with no tests: 1" in text
    assert (
        text.index("## Summary")
        < text.index("## Pages with no tests")
        < text.index("## Pages with some tests")
        < text.index("## Pages with full coverage")
    )
    assert "empty.mdx" not in text
    assert "`none.mdx` (0/2 tested, 1 matched but not run in CI)" in text
    assert "`some.mdx` (1/2 tested, 1 partial)" in text
    assert "`full.mdx` (1/1 tested)" in text
    assert "Line 3 (python): ignored, 3 or fewer lines" in text
    assert (
        "tested (100% of lines found) in `code/g.mojo`, tested only on GPU "
        "CI lanes" in text
    )
    assert (
        "matched, but CI does not run the file (100% of lines found) in "
        "`code/b.py`, no test" in text
    )
    assert "CI was not checked" not in text

    report.test_map_used = False
    unchecked = cov.render_markdown(report)
    assert "CI was not checked" in unchecked
    assert "Of those, tested only on GPU CI lanes" not in unchecked


def test_main_prints_markdown_and_writes_json(
    cov: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tree(tmp_path)
    assert cov.main(["--repo-root", str(tmp_path)]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith("# Docs code coverage\n")
    assert "CI was not checked" in printed
    assert not list(tmp_path.glob("*.json"))

    test_map_path = tmp_path / "test-map.json"
    _write_test_map(
        test_map_path,
        {"max/docs/site/code/develop/page/a.py": "no_test"},
    )
    markdown_path = tmp_path / "report.md"
    json_path = tmp_path / "report.json"
    exit_code = cov.main(
        [
            "--repo-root",
            str(tmp_path),
            "--test-map",
            str(test_map_path),
            "--markdown",
            str(markdown_path),
            "--json",
            str(json_path),
        ]
    )
    assert exit_code == 0
    assert capsys.readouterr().out == ""
    assert "- Tested: 0/1 (0%) code blocks" in markdown_path.read_text()

    payload = json.loads(json_path.read_text())
    assert payload["schema_version"] == 2
    assert payload["test_map"] is True
    summary = payload["summary"]
    assert summary["blocks"] == 1
    assert summary["blocks_matched_untested"] == 1
    assert summary["blocks_ignored"] == 1
    assert summary["ignored_by_reason"] == [
        {"reason": "3 or fewer lines", "blocks": 1}
    ]
    assert summary["source_files"] == 2
    assert summary["source_files_no_test"] == 2
    page = next(p for p in payload["pages"] if p["path"] == "develop/page.mdx")
    assert page["untested_sources"] == ["max/docs/site/code/develop/page/a.py"]
    assert [block["status"] for block in page["block_details"]] == [
        "matched_untested",
        "ignored",
    ]


def test_main_explains_bad_inputs(
    cov: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cov.main(["--repo-root", str(tmp_path)]) == 1
    assert "No MAX docs pages found" in capsys.readouterr().err

    _write_tree(tmp_path)
    args = ["--repo-root", str(tmp_path), "--test-map"]
    assert cov.main([*args, str(tmp_path / "missing.json")]) == 1
    err = capsys.readouterr().err
    assert "does not exist" in err
    assert "resolve-doc-test-targets.py" in err

    binary = tmp_path / "binary.json"
    binary.write_bytes(b"\xff\xfe\x00")
    assert cov.main([*args, str(binary)]) == 1
    err = capsys.readouterr().err
    assert "is not UTF-8 text" in err
    assert "resolve-doc-test-targets.py" in err

    broken = tmp_path / "broken.json"
    broken.write_text("{")
    assert cov.main([*args, str(broken)]) == 1
    assert "is not valid JSON" in capsys.readouterr().err

    other = tmp_path / "other.json"
    other.write_text('{"schema_version": 2, "pages": []}')
    assert cov.main([*args, str(other)]) == 1
    assert "not a test map" in capsys.readouterr().err

    foreign = tmp_path / "foreign.json"
    _write_test_map(foreign, {"somewhere/else.py": "ci"})
    assert cov.main([*args, str(foreign)]) == 1
    assert "different checkout" in capsys.readouterr().err


def test_main_warns_about_files_missing_from_test_map(
    cov: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tree(tmp_path)
    test_map = tmp_path / "test-map.json"
    _write_test_map(test_map, {"max/docs/site/code/develop/page/a.py": "ci"})
    assert (
        cov.main(["--repo-root", str(tmp_path), "--test-map", str(test_map)])
        == 0
    )
    err = capsys.readouterr().err
    assert "1 docs code files are not in the test map" in err
    assert "max/docs/site/code/develop/page/unused.py" in err


_CODE_A = "max/docs/site/code/develop/page/a.py"
_PAGE = "max/docs/site/docs/develop/page.mdx"


def _base_and_head(tmp_path: Path) -> tuple[Path, Path]:
    base, head = tmp_path / "base", tmp_path / "head"
    _write_tree(base)
    _write_tree(head)
    return base, head


def test_compare_flags_code_change(cov: ModuleType, tmp_path: Path) -> None:
    base, head = _base_and_head(tmp_path)
    (head / _CODE_A).write_text(
        "# DOC: develop/page.mdx\nalpha = 1\nbeta = 2\nchanged = 3\n"
    )
    drifts = cov.compare_pages(
        cov.match_pages(base), cov.match_pages(head), [_CODE_A]
    )
    assert len(drifts) == 1
    drift = drifts[0]
    assert drift.page == "develop/page.mdx"
    assert drift.line == 3
    assert (drift.base_level, drift.head_level) == (2, 1)
    assert drift.base_source == _CODE_A

    assert (
        cov.compare_pages(cov.match_pages(base), cov.match_pages(head), [])
        == []
    )


def test_compare_flags_edited_snippet(cov: ModuleType, tmp_path: Path) -> None:
    base, head = _base_and_head(tmp_path)
    (head / _PAGE).write_text(
        "# Page\n\nNew intro.\n\n```python\n"
        "alpha = 1\nsomething = 2\nelse_ = 3\nentirely = 4\n```\n\n"
        "```python\nprint(1)\n```\n\n"
        "```python\nbrand = 1\nnew = 2\nblock = 3\nhere = 4\n```\n"
    )
    drifts = cov.compare_pages(
        cov.match_pages(base), cov.match_pages(head), [_PAGE]
    )
    assert [(d.line, d.base_level, d.head_level) for d in drifts] == [(5, 2, 0)]
    assert drifts[0].head_source is None


def test_unused_changed_sources(cov: ModuleType, tmp_path: Path) -> None:
    _write_tree(tmp_path)
    unused = "max/docs/site/code/develop/page/unused.py"
    head = cov.match_pages(tmp_path)
    assert cov.unused_changed_sources(
        tmp_path, head, [_CODE_A, unused, "max/docs/site/code/gone.py"]
    ) == [unused]


def test_render_drift_markdown(cov: ModuleType) -> None:
    clean = cov.DriftReport(
        base_ref="origin/main", changed_files=[], drifts=[], unused_sources=[]
    )
    assert "No drift: this change touches no" in cov.render_drift_markdown(
        clean
    )
    checked = cov.DriftReport(
        base_ref="origin/main",
        changed_files=[_CODE_A],
        drifts=[],
        unused_sources=[],
        checked_pages=["develop/page.mdx"],
    )
    text = cov.render_drift_markdown(checked)
    assert "No drift: every code block on the 1 page below" in text
    assert "1 changed docs file, 1 page checked" in text
    assert "- `develop/page.mdx`" in text
    assert f"- `{_CODE_A}`" in text

    report = cov.DriftReport(
        base_ref="origin/main",
        changed_files=[_CODE_A],
        drifts=[
            cov.Drift(
                page="develop/page.mdx",
                line=3,
                language="python",
                base_source=_CODE_A,
                head_source=_CODE_A,
                base_ratio=1.0,
                head_ratio=0.75,
                base_level=2,
                head_level=1,
            )
        ],
        unused_sources=["max/docs/site/code/x.py"],
    )
    text = cov.render_drift_markdown(report)
    assert "This change makes 1 code block on" in text
    assert (
        f"- `develop/page.mdx` line 3 (python): went from a full match (100% "
        f"of lines found) in `{_CODE_A}` to a partial match (75% of lines "
        "found)\n" in text
    )
    assert "no `# DOC:` header" in text
    assert "- `max/docs/site/code/x.py`" in text


def test_extract_files_skips_unsafe_paths(
    cov: ModuleType, tmp_path: Path
) -> None:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for name in ["max/docs/a.md", "../escape.md"]:
            info = tarfile.TarInfo(name)
            info.size = 2
            tar.addfile(info, io.BytesIO(b"hi"))
    root = tmp_path / "root"
    cov._extract_files(buffer.getvalue(), root)
    assert (root / "max" / "docs" / "a.md").read_text() == "hi"
    assert not (tmp_path / "escape.md").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_main_compare_base(
    cov: ModuleType, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _write_tree(tmp_path)

    def git(*args: str) -> None:
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    git("init", "-q")
    git("add", "-A")
    git("commit", "-q", "-m", "base")
    args = ["--repo-root", str(tmp_path), "--compare-base", "HEAD"]
    assert cov.main(args) == 0
    assert "No drift: this change touches no" in capsys.readouterr().out

    (tmp_path / _CODE_A).write_text("# DOC: develop/page.mdx\nalpha = 1\n")
    assert cov.main(args) == 1
    assert "went from a full match" in capsys.readouterr().out

    assert cov.main([*args[:-1], "no-such-ref"]) == 2
    assert "names no commit" in capsys.readouterr().err

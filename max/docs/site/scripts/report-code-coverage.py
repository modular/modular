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
"""Reports how many MAX docs Python and Mojo code blocks CI tests.

Scans the pages under max/docs/site/docs/, takes each Python and Mojo code
block, and looks for it in the files under max/docs/site/code/ and the files
under max/examples/ that have a "# DOC:" header. With --test-map, a block
counts as tested only when a CI test runs the file it matches. Without
--test-map, CI is not checked, and every block found in a file counts as
tested; the report says so.

Prints the report as Markdown, or writes it to the --markdown file. Needs
only python3, not a Bazel build.

With --compare-base REF, it checks for drift instead: it compares the docs
on REF with the working tree and lists code blocks that match their code
file less well than before. The docs sync workflow runs this on each PR.

Example, from the root of the modular repo:
    python3 max/docs/site/scripts/resolve-doc-test-targets.py \\
        --output /tmp/test-map.json
    python3 max/docs/site/scripts/report-code-coverage.py \\
        --test-map /tmp/test-map.json --markdown /tmp/code-coverage.md
"""

from __future__ import annotations

import argparse
import difflib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import textwrap
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = Path(
    os.environ.get(
        "BUILD_WORKSPACE_DIRECTORY",
        SCRIPT_DIR.parent.parent.parent.parent,
    )
)

SITE_REL = Path("max/docs/site/docs")
CODE_REL = Path("max/docs/site/code")
EXAMPLES_REL = Path("max/examples")

# Directories under max/docs/site/docs/ that are not published pages. README
# files are repo notes, and the docs build leaves them out too.
PAGE_EXCLUDE_DIRS = frozenset({"_includes"})
PAGE_EXCLUDE_NAMES = frozenset({"README.md", "README.INTERNAL.md"})

CODE_EXTENSIONS = frozenset({".py", ".mojo"})
BLOCK_LANGUAGES = frozenset({"python", "py", "mojo"})

SCHEMA_VERSION = 2
PARTIAL_THRESHOLD = 0.5
# Fences with this many normalized lines or fewer are not required to
# have a test. They are usually fragments, not runnable examples.
MIN_TESTABLE_LINES = 4


# A block does not require a test when any of these lines appear in it
# (after the same whitespace normalization used for matching). Add a row
# when a class of snippet cannot be tested in docs CI. ``py`` is treated
# as ``python``. An empty ``languages`` set applies to every language.
@dataclass(frozen=True)
class SkipTestLine:
    """A line that exempts a docs code block from needing a test."""

    line: str
    languages: frozenset[str]
    reason: str


SKIP_TEST_LINES: tuple[SkipTestLine, ...] = (
    SkipTestLine(
        line="from openai import OpenAI",
        languages=frozenset({"python"}),
        reason="live inference client",
    ),
)

DOC_HEADER_RE = re.compile(r"#\s*DOC:\s*(\S+)")
FENCE_RE = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>`{3,})(?P<info>[^\n]*)\n"
    r"(?P<body>.*?)"
    r"^(?P=indent)(?P=fence)[ \t]*$",
    re.MULTILINE | re.DOTALL,
)

Category = Literal["no_examples", "no_tests", "with_tests", "ignored_only"]
BlockStatus = Literal[
    "tested", "matched_untested", "partial", "unmatched", "ignored"
]
# Values written by resolve-doc-test-targets.py, plus "unknown" when the
# report runs without a test map.
CiStatus = Literal["ci", "gpu_only", "manual_only", "no_test", "unknown"]
# Maps the test map's status strings to CiStatus values.
MAP_STATUSES: dict[str, CiStatus] = {
    "ci": "ci",
    "gpu_only": "gpu_only",
    "manual_only": "manual_only",
    "no_test": "no_test",
}
TestMapEntry = tuple[CiStatus, tuple[str, ...]]
"""A source file's CI status and the labels of the tests that run it."""
TestMap = Mapping[str, TestMapEntry]

CI_TESTED = frozenset({"ci", "gpu_only", "unknown"})
CI_UNTESTED = frozenset({"manual_only", "no_test"})
CI_LABELS: dict[str, str] = {
    "ci": "tested in CI",
    "gpu_only": "tested only on GPU CI lanes",
    "manual_only": "only manual tests, which CI skips",
    "no_test": "no test",
    "unknown": "CI not checked",
}


@dataclass(frozen=True)
class CodeBlock:
    """A Python or Mojo fence extracted from a docs page."""

    line: int
    language: str
    text: str


@dataclass(frozen=True)
class SourceFile:
    """A source file that may match one or more docs blocks."""

    path: Path
    doc_ref: str | None
    lines: tuple[str, ...]
    ci_status: CiStatus = "unknown"
    test_labels: tuple[str, ...] = ()


@dataclass
class BlockResult:
    """Match result for one code block on a page."""

    line: int
    language: str
    status: BlockStatus
    match_ratio: float
    source: str | None
    ci_status: CiStatus | None = None
    header_warning: str | None = None
    ignore_reason: str | None = None


@dataclass
class PageResult:
    """Coverage classification for one docs page."""

    path: str
    category: Category
    blocks: list[BlockResult] = field(default_factory=list)

    @property
    def countable(self) -> list[BlockResult]:
        return [block for block in self.blocks if block.status != "ignored"]

    @property
    def total(self) -> int:
        return len(self.countable)

    def count(self, status: BlockStatus) -> int:
        return sum(1 for block in self.blocks if block.status == status)

    @property
    def tested(self) -> int:
        return self.count("tested")

    @property
    def tested_percent(self) -> float:
        if not self.countable:
            return 100.0
        return 100.0 * self.tested / self.total

    @property
    def untested_sources(self) -> list[str]:
        return sorted(
            {
                block.source
                for block in self.blocks
                if block.status == "matched_untested" and block.source
            }
        )


@dataclass(frozen=True)
class Warning:
    """A source-to-page inconsistency the report should surface."""

    kind: str
    source: str
    doc: str | None = None
    detail: str | None = None


@dataclass
class Report:
    """Full coverage report for the MAX docs tree."""

    generated_at: datetime
    pages: list[PageResult]
    warnings: list[Warning]
    sources: list[SourceFile] = field(default_factory=list)
    test_map_used: bool = False

    def pages_in(self, category: Category) -> list[PageResult]:
        return [page for page in self.pages if page.category == category]

    @property
    def pages_full_coverage(self) -> list[PageResult]:
        return [
            page
            for page in self.pages_in("with_tests")
            if page.tested == page.total
        ]

    @property
    def pages_some_tests(self) -> list[PageResult]:
        return [
            page
            for page in self.pages_in("with_tests")
            if page.tested < page.total
        ]

    @property
    def block_total(self) -> int:
        return sum(page.total for page in self.pages)

    def block_count(self, status: BlockStatus) -> int:
        return sum(page.count(status) for page in self.pages)

    @property
    def blocks_gpu_only(self) -> int:
        return sum(
            1
            for page in self.pages
            for block in page.blocks
            if block.status == "tested" and block.ci_status == "gpu_only"
        )

    @property
    def ignored_by_reason(self) -> dict[str, int]:
        counts = Counter(
            block.ignore_reason or "unspecified"
            for page in self.pages
            for block in page.blocks
            if block.status == "ignored"
        )
        return dict(
            sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        )

    @property
    def tested_percent(self) -> float:
        if self.block_total == 0:
            return 100.0
        return 100.0 * self.block_count("tested") / self.block_total

    @property
    def sources_without_test(self) -> list[SourceFile]:
        return [s for s in self.sources if s.ci_status in CI_UNTESTED]


def discover_pages(site_root: Path) -> list[Path]:
    """Returns Markdown pages under ``site_root``, applying the exclusions."""
    pages: list[Path] = []
    for path in site_root.rglob("*"):
        if not path.is_file() or path.suffix not in {".md", ".mdx"}:
            continue
        rel = path.relative_to(site_root)
        if rel.parts and rel.parts[0] in PAGE_EXCLUDE_DIRS:
            continue
        if rel.name in PAGE_EXCLUDE_NAMES:
            continue
        pages.append(path)
    return sorted(pages)


def extract_blocks(text: str) -> list[CodeBlock]:
    """Extracts Python and Mojo fenced blocks, including indented fences."""
    blocks: list[CodeBlock] = []
    for match in FENCE_RE.finditer(text):
        info = match.group("info").strip()
        language = info.split()[0].casefold() if info else ""
        if language not in BLOCK_LANGUAGES:
            continue
        line = text.count("\n", 0, match.start()) + 1
        body = match.group("body")
        indent = match.group("indent")
        if indent:
            stripped = [
                (body_line.removeprefix(indent))
                for body_line in body.splitlines()
            ]
            joined = "\n".join(stripped)
            if body.endswith("\n"):
                joined += "\n"
            body = textwrap.dedent(joined)
        blocks.append(CodeBlock(line=line, language=language, text=body))
    return blocks


def parse_doc_header(text: str) -> str | None:
    """Returns the first ``# DOC:`` page ref, or None if there isn't one.

    Refs that start with ``Mojo/`` belong to the Mojo docs tree and are
    ignored. A ``max/docs/site/docs/`` prefix is stripped so callers always see
    a path relative to the MAX site root.
    """
    for line in text.splitlines():
        match = DOC_HEADER_RE.search(line)
        if match is None:
            continue
        ref = match.group(1)
        if ref.startswith("Mojo/"):
            return None
        prefix = "max/docs/site/docs/"
        if ref.startswith(prefix):
            return ref[len(prefix) :]
        return ref
    return None


def normalize_lines(text: str) -> list[str]:
    """Dedents ``text`` and drops blanks, comments, and extra whitespace."""
    lines: list[str] = []
    for raw in textwrap.dedent(text).splitlines():
        stripped = raw.rstrip()
        if not stripped:
            continue
        if stripped.lstrip().startswith("#"):
            continue
        lines.append(" ".join(stripped.split()))
    return lines


def _canonical_language(language: str) -> str:
    if language == "py":
        return "python"
    return language


def skip_reason_for(block: CodeBlock) -> str | None:
    """Returns the skip reason when ``block`` does not require a test."""
    block_lines = normalize_lines(block.text)
    if len(block_lines) < MIN_TESTABLE_LINES:
        return "3 or fewer lines"
    language = _canonical_language(block.language)
    line_set = set(block_lines)
    for rule in SKIP_TEST_LINES:
        if rule.languages and language not in rule.languages:
            continue
        normalized = normalize_lines(rule.line)
        if normalized and normalized[0] in line_set:
            return rule.reason
    return None


def subsequence_hit_count(
    needle: Sequence[str], haystack: Sequence[str]
) -> int:
    """Returns how many ``needle`` lines appear in order in ``haystack``.

    Block lines with no source match are skipped so later lines can still
    count toward coverage.
    """
    if not needle or not haystack:
        return 0
    haystack_index = 0
    hits = 0
    for needle_line in needle:
        search = haystack_index
        while search < len(haystack):
            if haystack[search] == needle_line:
                hits += 1
                haystack_index = search + 1
                break
            search += 1
    return hits


def _source_from_path(
    path: Path,
    repo_root: Path,
    test_map: TestMap | None,
) -> SourceFile | None:
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    rel = path.relative_to(repo_root)
    ci_status: CiStatus = "unknown"
    test_labels: tuple[str, ...] = ()
    if test_map is not None:
        ci_status, test_labels = test_map.get(rel.as_posix(), ("no_test", ()))
    return SourceFile(
        path=rel,
        doc_ref=parse_doc_header(text),
        lines=tuple(normalize_lines(text)),
        ci_status=ci_status,
        test_labels=test_labels,
    )


class ReportError(Exception):
    """A problem with the script's inputs, explained for the person who ran it."""


REGENERATE_HINT = (
    "Create a fresh test map from the repo root with:\n"
    "  python3 max/docs/site/scripts/resolve-doc-test-targets.py "
    "--output /tmp/test-map.json\n"
    "then pass --test-map /tmp/test-map.json, or leave out --test-map to "
    "skip the CI check."
)


def load_test_map(
    path: Path,
) -> dict[str, TestMapEntry]:
    """Reads ``test-map.json`` into ``{source path: (status, test labels)}``.

    Raises:
        ReportError: The file is missing, is not JSON, or is not a test map.
    """
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise ReportError(
            f"The test map file {path} does not exist.\n{REGENERATE_HINT}"
        ) from None
    except OSError as error:
        raise ReportError(
            f"Could not read the test map file {path}: {error.strerror}."
        ) from None
    except UnicodeDecodeError:
        raise ReportError(
            f"The test map file {path} is not UTF-8 text, so it is not a "
            f"test map.\n{REGENERATE_HINT}"
        ) from None
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as error:
        raise ReportError(
            f"The test map file {path} is not valid JSON (line {error.lineno}: "
            f"{error.msg}). It may be truncated or not a test map.\n"
            f"{REGENERATE_HINT}"
        ) from None
    sources = payload.get("sources") if isinstance(payload, dict) else None
    if not isinstance(sources, dict):
        raise ReportError(
            f"The file {path} is JSON but not a test map: it has no "
            '"sources" object. --test-map expects the output of '
            f"resolve-doc-test-targets.py.\n{REGENERATE_HINT}"
        )
    result: dict[str, TestMapEntry] = {}
    for source, entry in sources.items():
        raw = entry.get("status") if isinstance(entry, dict) else None
        status = MAP_STATUSES.get(str(raw))
        if status is None:
            raise ReportError(
                f"The test map {path} gives {source} the status {raw!r}, "
                f"which this script does not know. Valid statuses are "
                f"{', '.join(MAP_STATUSES)}. The map was probably written by "
                f"a different version of resolve-doc-test-targets.py.\n"
                f"{REGENERATE_HINT}"
            )
        result[source] = (status, tuple(entry.get("tests", [])))
    return result


def load_sources(
    repo_root: Path,
    code_root: Path | None = None,
    examples_root: Path | None = None,
    test_map: TestMap | None = None,
) -> list[SourceFile]:
    """Loads every ``code/`` file and the DOC-tagged example files.

    With a ``test_map``, a file missing from it gets status ``no_test``.
    Without one, every file's status is ``unknown``.
    """
    code_dir = code_root if code_root is not None else repo_root / CODE_REL
    examples_dir = (
        examples_root if examples_root is not None else repo_root / EXAMPLES_REL
    )
    sources: list[SourceFile] = []

    if code_dir.is_dir():
        for path in sorted(code_dir.rglob("*")):
            if not path.is_file() or path.suffix not in CODE_EXTENSIONS:
                continue
            source = _source_from_path(path, repo_root, test_map)
            if source is not None:
                sources.append(source)

    if examples_dir.is_dir():
        for path in sorted(examples_dir.rglob("*")):
            if not path.is_file() or path.suffix not in CODE_EXTENSIONS:
                continue
            source = _source_from_path(path, repo_root, test_map)
            if source is not None and source.doc_ref is not None:
                sources.append(source)

    return sources


def _best_match(
    block_lines: Sequence[str], sources: Sequence[SourceFile]
) -> tuple[SourceFile, float] | None:
    best: tuple[SourceFile, float] | None = None
    for source in sources:
        hits = subsequence_hit_count(block_lines, source.lines)
        ratio = hits / len(block_lines) if block_lines else 0.0
        if best is None or ratio > best[1]:
            best = (source, ratio)
    return best


def match_block(
    block: CodeBlock, page_ref: str, sources: Sequence[SourceFile]
) -> BlockResult:
    """Matches ``block`` against ``sources``, preferring this page's files.

    A full match is ``tested`` only when CI tests the matched file;
    otherwise it is ``matched_untested``.
    """
    reason = skip_reason_for(block)
    if reason is not None:
        return BlockResult(
            line=block.line,
            language=block.language,
            status="ignored",
            match_ratio=0.0,
            source=None,
            ignore_reason=reason,
        )
    block_lines = normalize_lines(block.text)
    preferred = [src for src in sources if src.doc_ref == page_ref]
    others = [src for src in sources if src.doc_ref != page_ref]

    best_preferred = _best_match(block_lines, preferred)
    best_other = _best_match(block_lines, others)

    chosen: tuple[SourceFile, float] | None
    header_warning: str | None = None
    if best_preferred and (
        best_other is None or best_preferred[1] >= best_other[1]
    ):
        chosen = best_preferred
    else:
        chosen = best_other
        if best_other is not None and best_other[1] > 0:
            other, _ratio = best_other
            if other.doc_ref is None:
                header_warning = "missing_doc_header"
            elif other.doc_ref != page_ref:
                header_warning = "wrong_doc_header"

    if chosen is None or chosen[1] < PARTIAL_THRESHOLD:
        return BlockResult(
            line=block.line,
            language=block.language,
            status="unmatched",
            match_ratio=chosen[1] if chosen is not None else 0.0,
            source=None,
        )

    source, ratio = chosen
    status: BlockStatus
    if ratio < 1.0:
        status = "partial"
    elif source.ci_status in CI_TESTED:
        status = "tested"
    else:
        status = "matched_untested"

    return BlockResult(
        line=block.line,
        language=block.language,
        status=status,
        match_ratio=ratio,
        source=str(source.path),
        ci_status=source.ci_status,
        header_warning=header_warning,
    )


def classify_page(page_ref: str, blocks: Sequence[BlockResult]) -> PageResult:
    """Assigns a page to no-examples, ignored-only, no-tests, or with-tests."""
    countable = [block for block in blocks if block.status != "ignored"]
    if not blocks:
        category: Category = "no_examples"
    elif not countable:
        category = "ignored_only"
    elif any(block.status == "tested" for block in countable):
        category = "with_tests"
    else:
        category = "no_tests"
    return PageResult(path=page_ref, category=category, blocks=list(blocks))


def collect_warnings(
    pages: Sequence[PageResult],
    sources: Sequence[SourceFile],
    page_refs: Iterable[str],
) -> list[Warning]:
    """Finds header problems, stale sources, and files CI does not test."""
    known_pages = set(page_refs)
    used_by_page: dict[str, set[str]] = {ref: set() for ref in known_pages}
    used_anywhere: set[str] = set()
    warnings: list[Warning] = []

    for page in pages:
        for block in page.blocks:
            if block.source:
                used_by_page.setdefault(page.path, set()).add(block.source)
                used_anywhere.add(block.source)
            if block.header_warning == "missing_doc_header" and block.source:
                warnings.append(
                    Warning(
                        kind="missing_doc_header",
                        source=block.source,
                        doc=page.path,
                        detail=f"add `# DOC: {page.path}` near the top",
                    )
                )
            elif block.header_warning == "wrong_doc_header" and block.source:
                warnings.append(
                    Warning(
                        kind="wrong_doc_header",
                        source=block.source,
                        doc=page.path,
                        detail="its # DOC: header names a different page",
                    )
                )

    for source in sources:
        rel = str(source.path)
        if source.ci_status in CI_UNTESTED:
            if source.ci_status == "manual_only":
                detail = (
                    'only tests tagged "manual", which CI skips: '
                    + ", ".join(f"`{label}`" for label in source.test_labels)
                )
            else:
                detail = "no Bazel test target runs this file"
            warnings.append(
                Warning(
                    kind="doc_file_without_test",
                    source=rel,
                    doc=source.doc_ref,
                    detail=detail,
                )
            )
        if source.doc_ref is None:
            if source.ci_status in {"ci", "gpu_only"} and (
                rel not in used_anywhere
            ):
                warnings.append(
                    Warning(
                        kind="test_without_doc_match",
                        source=rel,
                        detail="matches no Python or Mojo block on any page",
                    )
                )
            continue
        if source.doc_ref not in known_pages:
            warnings.append(
                Warning(
                    kind="missing_page",
                    source=rel,
                    doc=source.doc_ref,
                    detail=f"no page at max/docs/site/docs/{source.doc_ref}",
                )
            )
        elif rel not in used_by_page.get(source.doc_ref, set()):
            warnings.append(
                Warning(
                    kind="stale_source",
                    source=rel,
                    doc=source.doc_ref,
                    detail="matches no Python or Mojo block on its page",
                )
            )

    return list(dict.fromkeys(warnings))


def build_report(
    repo_root: Path,
    site_root: Path | None = None,
    code_root: Path | None = None,
    examples_root: Path | None = None,
    test_map: TestMap | None = None,
) -> Report:
    """Builds the coverage report for the tree under ``repo_root``."""
    site = site_root if site_root is not None else repo_root / SITE_REL
    page_paths = discover_pages(site)
    sources = load_sources(repo_root, code_root, examples_root, test_map)

    pages: list[PageResult] = []
    page_refs: list[str] = []
    for path in page_paths:
        page_ref = path.relative_to(site).as_posix()
        page_refs.append(page_ref)
        blocks = extract_blocks(path.read_text(encoding="utf-8"))
        results = [match_block(block, page_ref, sources) for block in blocks]
        pages.append(classify_page(page_ref, results))

    return Report(
        generated_at=datetime.now(timezone.utc),
        pages=pages,
        warnings=collect_warnings(pages, sources, page_refs),
        sources=sources,
        test_map_used=test_map is not None,
    )


MATCH_LEVELS: dict[BlockStatus, int] = {
    "unmatched": 0,
    "partial": 1,
    "matched_untested": 2,
    "tested": 2,
}
MATCH_LABELS = {0: "no match", 1: "a partial match", 2: "a full match"}


@dataclass(frozen=True)
class PageBlock:
    """A code block on a page and how well it matches the docs code."""

    block: CodeBlock
    result: BlockResult

    @property
    def key(self) -> tuple[str, ...]:
        return tuple(normalize_lines(self.block.text))


@dataclass(frozen=True)
class Drift:
    """A block that matches its docs code file less on head than on base."""

    page: str
    line: int
    language: str
    base_source: str | None
    head_source: str | None
    base_ratio: float
    head_ratio: float
    base_level: int
    head_level: int


@dataclass
class DriftReport:
    """The result of comparing the docs on a base ref with the working tree."""

    base_ref: str
    changed_files: list[str]
    drifts: list[Drift]
    unused_sources: list[str]
    checked_pages: list[str] = field(default_factory=list)


def match_pages(repo_root: Path) -> dict[str, list[PageBlock]]:
    """Matches every block on every page, keeping each block's text."""
    site = repo_root / SITE_REL
    sources = load_sources(repo_root)
    pages: dict[str, list[PageBlock]] = {}
    for path in discover_pages(site):
        page_ref = path.relative_to(site).as_posix()
        pages[page_ref] = [
            PageBlock(block, match_block(block, page_ref, sources))
            for block in extract_blocks(path.read_text(encoding="utf-8"))
        ]
    return pages


def _paired_blocks(
    base: Sequence[PageBlock], head: Sequence[PageBlock]
) -> list[tuple[PageBlock, PageBlock]]:
    """Pairs each head block with the base block it most likely came from.

    Blocks with the same text pair up in order. Within a run of changed
    blocks, the blocks pair by position, so an edited block pairs with its
    old version. Added and removed blocks have no pair.
    """
    matcher = difflib.SequenceMatcher(
        a=[block.key for block in base],
        b=[block.key for block in head],
        autojunk=False,
    )
    pairs: list[tuple[PageBlock, PageBlock]] = []
    for tag, a0, a1, b0, b1 in matcher.get_opcodes():
        if tag in {"equal", "replace"}:
            pairs.extend(zip(base[a0:a1], head[b0:b1], strict=False))
    return pairs


def touched_pages(
    base: Mapping[str, Sequence[PageBlock]],
    head: Mapping[str, Sequence[PageBlock]],
    changed_files: Iterable[str],
) -> list[str]:
    """Returns head pages the change edits or whose blocks match a changed file.

    A block's match counts on either side, so a page whose snippet matched a
    file on base but no file on head is still touched.
    """
    changed = set(changed_files)
    pages: list[str] = []
    for page, head_blocks in head.items():
        used = {
            pb.result.source
            for pb in [*base.get(page, []), *head_blocks]
            if pb.result.source
        }
        if f"{SITE_REL.as_posix()}/{page}" in changed or used & changed:
            pages.append(page)
    return pages


def compare_pages(
    base: Mapping[str, Sequence[PageBlock]],
    head: Mapping[str, Sequence[PageBlock]],
    changed_files: Iterable[str],
) -> list[Drift]:
    """Finds blocks whose match gets worse on pages the change touches.

    A page is touched when the change edits the page or a file that one of
    its blocks matches on either side. A block drifts when it drops from a
    full match to a partial or no match, or from a partial match to no
    match. Ignored blocks and blocks the change adds or removes never drift.
    """
    drifts: list[Drift] = []
    for page in touched_pages(base, head, changed_files):
        base_blocks = base.get(page, [])
        head_blocks = head[page]
        for old, new in _paired_blocks(base_blocks, head_blocks):
            if "ignored" in {old.result.status, new.result.status}:
                continue
            old_level = MATCH_LEVELS[old.result.status]
            new_level = MATCH_LEVELS[new.result.status]
            if new_level >= old_level:
                continue
            drifts.append(
                Drift(
                    page=page,
                    line=new.block.line,
                    language=new.block.language,
                    base_source=old.result.source,
                    head_source=new.result.source,
                    base_ratio=old.result.match_ratio,
                    head_ratio=new.result.match_ratio,
                    base_level=old_level,
                    head_level=new_level,
                )
            )
    return drifts


def unused_changed_sources(
    repo_root: Path,
    head: Mapping[str, Sequence[PageBlock]],
    changed_files: Iterable[str],
) -> list[str]:
    """Returns changed docs code files with no # DOC: header and no match."""
    used = {
        pb.result.source
        for blocks in head.values()
        for pb in blocks
        if pb.result.source
    }
    code_prefix = f"{CODE_REL.as_posix()}/"
    unused: list[str] = []
    for rel in sorted(set(changed_files)):
        path = repo_root / rel
        if (
            not rel.startswith(code_prefix)
            or path.suffix not in CODE_EXTENSIONS
            or not path.is_file()
            or rel in used
        ):
            continue
        source = _source_from_path(path, repo_root, None)
        if source is not None and source.doc_ref is None:
            unused.append(rel)
    return unused


def _git(repo_root: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(
            ["git", *args],
            cwd=repo_root,
            capture_output=True,
            check=False,
        )
    except FileNotFoundError:
        raise ReportError(
            "--compare-base needs git, but git was not found on PATH."
        ) from None
    if result.returncode != 0:
        stderr = result.stderr.decode("utf-8", "replace").strip()
        raise ReportError(
            f"git {' '.join(args)} failed in {repo_root}:\n{stderr}"
        )
    return result.stdout


def changed_paths(repo_root: Path, base_ref: str) -> list[str]:
    """Lists docs files that differ between ``base_ref`` and the working tree.

    Includes untracked files, so a local run sees new files before they are
    committed.
    """
    output = _git(
        repo_root,
        "diff",
        "--name-only",
        "--no-renames",
        base_ref,
        "--",
        *(rel.as_posix() for rel in (SITE_REL, CODE_REL, EXAMPLES_REL)),
    )
    untracked = _git(
        repo_root,
        "ls-files",
        "--others",
        "--exclude-standard",
        "--",
        *(rel.as_posix() for rel in (SITE_REL, CODE_REL, EXAMPLES_REL)),
    )
    lines = (output + untracked).decode("utf-8").splitlines()
    return sorted({line for line in lines if line})


def _extract_files(archive: bytes, root: Path) -> None:
    """Writes the regular files in a ``git archive`` tarball under ``root``."""
    if not archive:
        return
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        for member in tar.getmembers():
            if not member.isfile() or Path(member.name).is_absolute():
                continue
            if ".." in Path(member.name).parts:
                continue
            data = tar.extractfile(member)
            if data is None:
                continue
            target = root / member.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data.read())


def compare_with_base(repo_root: Path, base_ref: str) -> DriftReport:
    """Compares the docs on ``base_ref`` with the working tree.

    Reads the base side from ``git archive``, so it needs only the base
    commit, not a second checkout.
    """
    try:
        _git(repo_root, "rev-parse", "--verify", f"{base_ref}^{{commit}}")
    except ReportError:
        raise ReportError(
            f"--compare-base {base_ref} names no commit in {repo_root}. "
            "Pass a branch, tag, or commit that this checkout has, such as "
            "origin/main. In a shallow clone, fetch the base commit first "
            "(for example, git fetch --depth=1 origin main)."
        ) from None
    changed = changed_paths(repo_root, base_ref)
    # git archive fails on a pathspec that names nothing at base_ref.
    present = _git(
        repo_root,
        "ls-tree",
        "--name-only",
        base_ref,
        "--",
        *(rel.as_posix() for rel in (SITE_REL, CODE_REL, EXAMPLES_REL)),
    )
    folders = present.decode("utf-8").split()
    archive = (
        _git(repo_root, "archive", "--format=tar", base_ref, "--", *folders)
        if folders
        else b""
    )
    head = match_pages(repo_root)
    with tempfile.TemporaryDirectory() as tmp:
        _extract_files(archive, Path(tmp))
        base = match_pages(Path(tmp))
    return DriftReport(
        base_ref=base_ref,
        changed_files=changed,
        drifts=compare_pages(base, head, changed),
        unused_sources=unused_changed_sources(repo_root, head, changed),
        checked_pages=touched_pages(base, head, changed),
    )


def _match_text(level: int, ratio: float, source: str | None) -> str:
    label = MATCH_LABELS[level]
    if source is None:
        return f"{label} ({_percent(round(ratio * 100, 1))} of lines found)"
    return (
        f"{label} ({_percent(round(ratio * 100, 1))} of lines found) "
        f"in `{source}`"
    )


def _count(number: int, noun: str) -> str:
    return f"{number} {noun}{'' if number == 1 else 's'}"


def _checked_section(report: DriftReport) -> list[str]:
    """Lists what the check compared, so a reader can judge its scope."""
    lines = [
        "<details>",
        f"<summary>Compared with <code>{report.base_ref}</code>: "
        f"{_count(len(report.changed_files), 'changed docs file')}, "
        f"{_count(len(report.checked_pages), 'page')} checked</summary>",
        "",
    ]
    if report.checked_pages:
        lines.append("Pages checked:")
        lines.append("")
        lines.extend(f"- `{page}`" for page in report.checked_pages)
        lines.append("")
    if report.changed_files:
        lines.append("Changed docs files:")
        lines.append("")
        lines.extend(f"- `{path}`" for path in report.changed_files)
        lines.append("")
    lines.extend(["</details>", ""])
    return lines


def render_drift_markdown(report: DriftReport) -> str:
    """Renders the drift check result as a PR comment."""
    lines = ["## Docs code drift check", ""]
    if not report.drifts:
        if report.checked_pages:
            lines.append(
                f"No drift: every code block on the "
                f"{_count(len(report.checked_pages), 'page')} below matches "
                f"its docs code file at least as well as on "
                f"`{report.base_ref}`."
            )
        else:
            lines.append(
                "No drift: this change touches no MAX docs page and no file "
                "that a code block on a page matches."
            )
        lines.append("")

    if report.drifts:
        lines.extend(
            [
                textwrap.fill(
                    f"This change makes {len(report.drifts)} code "
                    f"block{'s' if len(report.drifts) != 1 else ''} on the "
                    "MAX docs match the files under `max/docs/site/code/` "
                    "or `max/examples/` less well than before. A docs "
                    "snippet should match a file that a test runs, so "
                    "readers copy code that works. Update the snippet or "
                    "the file so they match again.",
                    width=80,
                ),
                "",
            ]
        )
        for drift in report.drifts:
            head_source = (
                None
                if drift.head_source == drift.base_source
                else drift.head_source
            )
            before = _match_text(
                drift.base_level, drift.base_ratio, drift.base_source
            )
            after = _match_text(drift.head_level, drift.head_ratio, head_source)
            lines.append(
                f"- `{drift.page}` line {drift.line} ({drift.language}): "
                f"went from {before} to {after}"
            )
        lines.append("")

    if report.unused_sources:
        lines.extend(
            [
                textwrap.fill(
                    "These changed files under `max/docs/site/code/` have "
                    "no `# DOC:` header and match no code block on any "
                    "page, so the check cannot tell which page they back. "
                    "Add `# DOC: <page path>.mdx` near the top of each "
                    "one, using the page's path under "
                    "`max/docs/site/docs/`.",
                    width=80,
                ),
                "",
            ]
        )
        lines.extend(f"- `{path}`" for path in report.unused_sources)
        lines.append("")
    lines.extend(_checked_section(report))
    return "\n".join(lines)


def _percent(value: float) -> str:
    if value == int(value):
        return f"{int(value)}%"
    return f"{value:.1f}%"


def _page_line(page: PageResult) -> str:
    extra = []
    partial = page.count("partial")
    untested = page.count("matched_untested")
    if untested:
        extra.append(f"{untested} matched but not run in CI")
    if partial:
        extra.append(f"{partial} partial")
    suffix = f", {', '.join(extra)}" if extra else ""
    return f"- `{page.path}` ({page.tested}/{page.total} tested{suffix})"


def _append_page_list(lines: list[str], pages: Sequence[PageResult]) -> None:
    if not pages:
        lines.append("None.")
    for page in pages:
        lines.append(_page_line(page))
    lines.append("")


@dataclass(frozen=True)
class WarningHelp:
    """The heading and fix shown above one kind of warning in the report."""

    title: str
    explanation: str


WARNING_HELP: dict[str, WarningHelp] = {
    "doc_file_without_test": WarningHelp(
        "Docs code files that CI does not run",
        "No CI test runs these files under `max/docs/site/code/` or "
        "`max/examples/`. If a docs page shows their code, a broken example "
        "would go unnoticed. Add a "
        "`modular_run_binary_test` for the file in its `BUILD.bazel` (see "
        "`max/docs/site/code/README.md`), or remove the `manual` tag from "
        "its test if the test can run in CI.",
    ),
    "test_without_doc_match": WarningHelp(
        "Tested files that no page shows",
        "CI tests these files, but no code block on any page matches them. "
        "Either the page changed and the file no longer matches it, or no "
        "page uses the file. Update the page or the file so they match, "
        "and add a `# DOC: <page>` header naming the page, or delete the "
        "file and its test if no page needs it.",
    ),
    "stale_source": WarningHelp(
        "Files that no longer match the page their DOC header names",
        "Each file's `# DOC:` header names a page, but no Python or Mojo "
        "block on that page matches the file. The page or the file changed "
        "without the other. Update one to match the other, or fix the "
        "header if the code moved to another page.",
    ),
    "missing_page": WarningHelp(
        "DOC headers that name a page that does not exist",
        "A `# DOC:` header holds a page path relative to "
        "`max/docs/site/docs/`, such as `develop/tensors.mdx`. These paths "
        "match no page, usually because the page moved or was renamed. "
        "Fix the path in the header.",
    ),
    "missing_doc_header": WarningHelp(
        "Files used by a page but missing a DOC header",
        "These files match a code block on the page shown, but have no "
        "`# DOC:` header. Without it, the docs sync check cannot tell the "
        "author of a code change which page to update. Add the header "
        "near the top of the file.",
    ),
    "wrong_doc_header": WarningHelp(
        "Files used by a page that their DOC header does not name",
        "These files match a code block on the page shown, but their "
        "`# DOC:` header names another page. A file can name only one "
        "page: update the header if the code now belongs to this page, or "
        "copy the code into a separate file for this page.",
    ),
}

STATUS_LABELS: dict[str, str] = {
    "tested": "tested",
    "matched_untested": "matched, but CI does not run the file",
    "partial": "partly matched",
    "unmatched": "no matching file",
    "ignored": "ignored",
}


def render_markdown(report: Report) -> str:
    """Renders ``report`` as a grouped Markdown document."""
    ignored = report.ignored_by_reason
    ignored_detail = ", ".join(
        f"{reason}: {count}" for reason, count in ignored.items()
    )
    if report.test_map_used:
        ci_note = (
            "This report checks every Python and Mojo code block on the MAX "
            "docs pages. A block counts as tested when every line of it "
            "appears in a file under `max/docs/site/code/` or "
            "`max/examples/`, and a CI test runs that file."
        )
    else:
        ci_note = (
            "This report checks every Python and Mojo code block on the MAX "
            "docs pages. CI was not checked, because no `--test-map` was "
            "given: a block counts as tested when every line of it appears "
            "in a file under `max/docs/site/code/` or `max/examples/`, "
            "whether or not CI runs that file. To check CI, run "
            "`resolve-doc-test-targets.py` and pass its output to "
            "`--test-map`."
        )
    tested = report.block_count("tested")
    lines = [
        "# Docs code coverage",
        "",
        f"Generated at {report.generated_at.strftime('%Y-%m-%d %H:%M UTC')}.",
        ci_note,
        "",
        "## Summary",
        "",
        (
            f"- Tested: {tested}/{report.block_total} "
            f"({_percent(report.tested_percent)}) code blocks"
        ),
    ]
    if report.test_map_used:
        lines.extend(
            [
                (
                    "  - Of those, tested only on GPU CI lanes: "
                    f"{report.blocks_gpu_only}"
                ),
                (
                    "- Matched, but CI does not run the file: "
                    f"{report.block_count('matched_untested')}"
                ),
            ]
        )
    lines.extend(
        [
            (f"- Partly matched: {report.block_count('partial')}"),
            f"- No matching file: {report.block_count('unmatched')}",
            (
                "- Ignored (not counted): "
                f"{report.block_count('ignored')}"
                + (f" ({ignored_detail})" if ignored_detail else "")
            ),
            f"- Pages with no tests: {len(report.pages_in('no_tests'))}",
        ]
    )
    if report.test_map_used:
        lines.append(
            "- Docs code files that CI does not run: "
            f"{len(report.sources_without_test)}/{len(report.sources)}"
        )
    lines.append("")

    lines.extend(
        [
            "## How to read this report",
            "",
            "Each code block gets one status:",
            "",
            (
                "- Tested: every line of the block appears in a source file "
                + (
                    "that a CI test runs."
                    if report.test_map_used
                    else "(CI not checked)."
                )
            ),
            (
                "- Matched, but CI does not run the file: every line appears "
                "in a source file, but no CI test runs that file."
            ),
            (
                "- Partly matched: half or more of the lines, but not all, "
                "appear in one source file. Usually the page or the file was "
                "edited without the other."
            ),
            "- No matching file: less than half of the lines appear in any "
            "source file.",
            (
                "- Ignored: the block needs no test, such as a fragment of 3 "
                "lines or fewer. Ignored blocks are not counted."
            ),
            "",
            (
                "Comments and blank lines are not compared. Matching prefers "
                "files whose `# DOC:` header names the page. Line numbers "
                "are where the block starts in the page's source file."
            ),
            "",
            "## Pages with no tests",
            "",
        ]
    )
    _append_page_list(lines, report.pages_in("no_tests"))
    lines.extend(["## Pages with some tests", ""])
    _append_page_list(lines, report.pages_some_tests)
    lines.extend(["## Pages with full coverage", ""])
    _append_page_list(lines, report.pages_full_coverage)

    detailed = [page for page in report.pages if page.blocks]
    if detailed:
        lines.extend(["## Block details", ""])
        for page in detailed:
            lines.append(f"### `{page.path}` ({page.tested}/{page.total})")
            lines.append("")
            for block in page.blocks:
                lines.append(f"- {_block_line(block)}")
            lines.append("")

    lines.extend(["## Warnings", ""])
    if not report.warnings:
        lines.extend(["None.", ""])
    by_kind: dict[str, list[Warning]] = {}
    for warning in report.warnings:
        by_kind.setdefault(warning.kind, []).append(warning)
    for kind in [*WARNING_HELP, *sorted(set(by_kind) - set(WARNING_HELP))]:
        group = by_kind.get(kind)
        if not group:
            continue
        help_text = WARNING_HELP.get(kind)
        lines.extend([f"### {help_text.title if help_text else kind}", ""])
        if help_text:
            lines.extend([help_text.explanation, ""])
        for warning in group:
            doc = f" (page `{warning.doc}`)" if warning.doc else ""
            detail = f": {warning.detail}" if warning.detail else ""
            lines.append(f"- `{warning.source}`{doc}{detail}")
        lines.append("")

    return "\n".join(lines)


def _block_line(block: BlockResult) -> str:
    where = f"Line {block.line} ({block.language})"
    if block.status == "ignored":
        return f"{where}: ignored, {block.ignore_reason}"
    label = STATUS_LABELS[block.status]
    ratio = f"{_percent(100.0 * block.match_ratio)} of lines found"
    if block.source is None:
        return f"{where}: {label} ({ratio})"
    # The status already implies "tested in CI" or "no CI test", so only
    # the details it hides are added.
    ci = ""
    if block.status == "tested" and block.ci_status == "gpu_only":
        ci = f", {CI_LABELS['gpu_only']}"
    elif block.status == "matched_untested" and block.ci_status:
        ci = f", {CI_LABELS[block.ci_status]}"
    return f"{where}: {label} ({ratio}) in `{block.source}`{ci}"


def render_json(report: Report) -> str:
    """Renders ``report`` as a versioned JSON document."""
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": report.generated_at.isoformat(),
        "test_map": report.test_map_used,
        "summary": {
            "pages": len(report.pages),
            "pages_with_blocks": sum(1 for page in report.pages if page.total),
            "pages_no_tests": len(report.pages_in("no_tests")),
            "blocks": report.block_total,
            "blocks_tested": report.block_count("tested"),
            "blocks_matched_untested": report.block_count("matched_untested"),
            "blocks_partial": report.block_count("partial"),
            "blocks_unmatched": report.block_count("unmatched"),
            "blocks_ignored": report.block_count("ignored"),
            "ignored_by_reason": [
                {"reason": reason, "blocks": count}
                for reason, count in report.ignored_by_reason.items()
            ],
            "blocks_gpu_only": report.blocks_gpu_only,
            "tested_percent": report.tested_percent,
            "source_files": len(report.sources),
            "source_files_no_test": len(report.sources_without_test),
            "warnings": len(report.warnings),
        },
        "pages": [
            {
                "path": page.path,
                "category": page.category,
                "blocks": page.total,
                "blocks_tested": page.tested,
                "blocks_matched_untested": page.count("matched_untested"),
                "blocks_partial": page.count("partial"),
                "blocks_unmatched": page.count("unmatched"),
                "blocks_ignored": page.count("ignored"),
                "tested_percent": page.tested_percent,
                "untested_sources": page.untested_sources,
                "block_details": [
                    {
                        "line": block.line,
                        "language": block.language,
                        "status": block.status,
                        "match_ratio": block.match_ratio,
                        "source": block.source,
                        "ci_status": block.ci_status,
                        "ignore_reason": block.ignore_reason,
                    }
                    for block in page.blocks
                ],
            }
            for page in report.pages
        ],
        "sources": [
            {
                "path": str(source.path),
                "doc": source.doc_ref,
                "ci_status": source.ci_status,
                "tests": list(source.test_labels),
            }
            for source in report.sources
        ],
        "warnings": [
            {
                "kind": warning.kind,
                "source": warning.source,
                "doc": warning.doc,
                "detail": warning.detail,
            }
            for warning in report.warnings
        ],
    }
    return json.dumps(payload, indent=2) + "\n"


def _user_path(path: Path) -> Path:
    """Resolves ``path`` against the caller's directory under ``bazel run``."""
    if path.is_absolute():
        return path
    return Path(os.environ.get("BUILD_WORKING_DIRECTORY", Path.cwd())) / path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--test-map",
        type=Path,
        metavar="PATH",
        help=(
            "The JSON file written by resolve-doc-test-targets.py. With it, a "
            "block counts as tested only if CI runs the file it matches. "
            "Without it, CI is not checked."
        ),
    )
    parser.add_argument(
        "--markdown",
        type=Path,
        metavar="PATH",
        help="Write the Markdown report to this file instead of printing it.",
    )
    parser.add_argument(
        "--json",
        type=Path,
        metavar="PATH",
        help="Also write the report as JSON to this file.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        metavar="PATH",
        default=REPO_ROOT,
        help=(
            "Root of the modular repo (default: found from this script's "
            "location)."
        ),
    )
    parser.add_argument(
        "--compare-base",
        metavar="REF",
        help=(
            "Check for drift instead of writing the coverage report: "
            "compare the docs on this git ref with the working tree, and "
            "list code blocks that match their docs code file less well "
            "than before. Exits with 1 when it finds any. Ignores "
            "--test-map and --json."
        ),
    )
    args = parser.parse_args(argv)

    if args.compare_base is not None:
        return _run_compare(args)

    try:
        report = _run(args)
    except ReportError as error:
        print(f"report-code-coverage.py: error: {error}", file=sys.stderr)
        return 1

    markdown = render_markdown(report)
    if args.markdown is None:
        sys.stdout.write(markdown)
    else:
        markdown_path = _user_path(args.markdown)
        markdown_path.write_text(markdown, encoding="utf-8")
        print(f"Wrote the Markdown report to {markdown_path}.", file=sys.stderr)
    if args.json is not None:
        json_path = _user_path(args.json)
        json_path.write_text(render_json(report), encoding="utf-8")
        print(f"Wrote the JSON report to {json_path}.", file=sys.stderr)
    return 0


def _run_compare(args: argparse.Namespace) -> int:
    repo_root = _user_path(args.repo_root).resolve()
    try:
        if not (repo_root / SITE_REL).is_dir():
            raise ReportError(
                f"No MAX docs pages found: {repo_root / SITE_REL} does not "
                "exist. Pass --repo-root with the path to your modular "
                "checkout."
            )
        report = compare_with_base(repo_root, args.compare_base)
    except ReportError as error:
        print(f"report-code-coverage.py: error: {error}", file=sys.stderr)
        return 2

    markdown = render_drift_markdown(report)
    if args.markdown is None:
        sys.stdout.write(markdown)
    else:
        markdown_path = _user_path(args.markdown)
        markdown_path.write_text(markdown, encoding="utf-8")
        print(
            f"Wrote the drift check result to {markdown_path}.",
            file=sys.stderr,
        )
    return 1 if report.drifts else 0


def _run(args: argparse.Namespace) -> Report:
    repo_root = args.repo_root.resolve()
    site = repo_root / SITE_REL
    if not site.is_dir():
        raise ReportError(
            f"No MAX docs pages found: {site} does not exist. Pass "
            "--repo-root with the path to your modular checkout. Without "
            "it, the script uses the checkout it is in."
        )
    test_map = (
        load_test_map(_user_path(args.test_map))
        if args.test_map is not None
        else None
    )
    report = build_report(repo_root, test_map=test_map)
    if test_map is not None:
        missing = [
            str(source.path)
            for source in report.sources
            if source.path.as_posix() not in test_map
        ]
        if missing and len(missing) == len(report.sources):
            raise ReportError(
                f"The test map {args.test_map} lists none of the "
                f"{len(missing)} docs code files in this checkout, so it "
                "was probably made from a different checkout or branch.\n"
                f"{REGENERATE_HINT}"
            )
        if missing:
            print(
                f"report-code-coverage.py: warning: {len(missing)} docs code "
                "files are not in the test map, so the report counts them "
                "as untested. The map is probably older than this checkout; "
                "make a fresh one to fix this. Missing files:\n  "
                + "\n  ".join(missing),
                file=sys.stderr,
            )
    return report


if __name__ == "__main__":
    sys.exit(main())

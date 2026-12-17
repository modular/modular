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
"""Builds the Mojo IR reference page from mlir-tblgen dialect docs."""

from __future__ import annotations

import argparse
import html
import re
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

SECTION_KINDS = {
    "Operations": "op",
    "Attributes": "attr",
    "Types": "type",
    "Enums": "enum",
    "Type constraints": "constraint",
}
KIND_LABEL = {
    "op": "Operations",
    "attr": "Attributes",
    "type": "Types",
    "enum": "Enums",
    "constraint": "Type constraints",
    "iface": "Interfaces",
}
ORDER = ["op", "attr", "type", "enum", "constraint", "iface"]
BY_KIND = ["iface", "enum", "attr", "type"]

LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s+(.*)$")
FENCE = re.compile(r"^(\s*)```\s*([\w+-]*)")
HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
CUSTOM = re.compile(r"custom<(\w+)>\s*\(")
INTERFACE_DEF = re.compile(
    r"^def\s+(\w+)\s*:\s*\w*Interface<\s*\"(\w+)\"", re.MULTILINE
)
TD_DEF = re.compile(r"^def\s+\w+\s*:\s*(\w+)[^{;]*?\{", re.MULTILINE)
STRING_LITERAL = re.compile(r'"((?:[^"\\]|\\.)*)"')
# TableGen joins adjacent string literals, so a format may span several.
ASM_FORMAT = re.compile(
    r'let\s+assemblyFormat\s*=\s*(?:((?:"(?:[^"\\]|\\.)*"\s*)+)|\[\{(.*?)\}\])',
    re.DOTALL,
)
TABLE_RULE = re.compile(r"^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$")


@dataclass
class Entry:
    id: str
    name: str
    cls: str
    summary: str
    html: str
    kind: str = ""
    # Name and argument count of each custom<...> directive in the entry's
    # assembly format.
    customs: list[tuple[str, int]] = field(default_factory=list)


@dataclass
class Dialect:
    key: str
    id: str
    tagline: str
    intro: str
    # Source directory name, such as KGENDialect, for picking the dialect's
    # own custom directive functions.
    src_dir: str = ""
    kinds: dict[str, list[Entry]] = field(default_factory=dict)

    def size(self) -> int:
        return sum(len(v) for v in self.kinds.values())


class Ids:
    """Hands out unique anchor ids made of ASCII letters, digits and hyphens."""

    def __init__(self) -> None:
        self.used: set[str] = set()

    def make(self, *parts: str) -> str:
        base = re.sub(r"[^a-z0-9]+", "-", "-".join(parts).lower()).strip("-")
        cand, i = base, 2
        while cand in self.used:
            cand = f"{base}-{i}"
            i += 1
        self.used.add(cand)
        return cand


def render_inline(text: str) -> str:
    """Renders the inline Markdown mlir-tblgen passes through: code spans,
    emphasis, links and backslash escapes. Everything else is escaped text."""
    out: list[str] = []
    for i, part in enumerate(re.split(r"(`+)(.+?)\1", text, flags=re.DOTALL)):
        if i % 3 == 2:
            out.append(f"<code>{html.escape(part.strip())}</code>")
        elif i % 3 == 0:
            out.append(_inline_text(part))
    return "".join(out)


def _inline_text(text: str) -> str:
    escaped: list[str] = []

    def keep(m: re.Match[str]) -> str:
        escaped.append(html.escape(m.group(1)))
        return f"\x00{len(escaped) - 1}\x00"

    def link(m: re.Match[str]) -> str:
        escaped.append(
            f'<a href="{html.escape(m.group(2))}">{html.escape(m.group(1))}</a>'
        )
        return f"\x00{len(escaped) - 1}\x00"

    text = re.sub(r"\\([\\`*_{}\[\]()#+\-.!|<>])", keep, text)
    # Links are cut out before escaping so their URLs are escaped only once.
    text = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", link, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(\S.*?\S|\S)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(\S.*?\S|\S)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"(?<!\w)_(\S.*?\S|\S)_(?!\w)", r"<em>\1</em>", text)
    return re.sub("\x00(\\d+)\x00", lambda m: escaped[int(m.group(1))], text)


def _cells(line: str) -> list[str]:
    line = line.strip()
    line = line.removeprefix("|")
    line = (
        line[:-1] if line.endswith("|") and not line.endswith("\\|") else line
    )
    return [c.strip() for c in re.split(r"(?<!\\)\|", line)]


def _starts_block(lines: Sequence[str], i: int) -> bool:
    ln = lines[i]
    return bool(
        FENCE.match(ln)
        or HEADING.match(ln)
        or LIST_ITEM.match(ln)
        or ln.lstrip().startswith(">")
        or (
            ln.lstrip().startswith("|")
            and i + 1 < len(lines)
            and TABLE_RULE.match(lines[i + 1])
        )
    )


def _render_list(lines: Sequence[str], i: int) -> tuple[str, int]:
    first = LIST_ITEM.match(lines[i])
    assert first
    indent = len(first.group(1))
    tag = "ol" if first.group(2)[0].isdigit() else "ul"
    items: list[list[str]] = []
    while i < len(lines):
        ln = lines[i]
        m = LIST_ITEM.match(ln)
        if m and len(m.group(1)) == indent:
            items.append([m.group(3)])
        elif not ln.strip():
            nxt = next((x for x in lines[i + 1 :] if x.strip()), "")
            nm = LIST_ITEM.match(nxt)
            if not (nm and len(nm.group(1)) >= indent) and not nxt.startswith(
                " " * (indent + 2)
            ):
                break
            items[-1].append("")
        elif m and len(m.group(1)) < indent:
            break
        elif (
            m
            or ln.startswith(" " * (indent + 2))
            or not _starts_block(lines, i)
        ):
            # A nested item or a continuation line of the current item.
            items[-1].append(
                ln[indent + 2 :]
                if ln.startswith(" " * (indent + 2))
                else ln.strip()
            )
        else:
            break
        i += 1
    body = []
    for item in items:
        inner = render_blocks(item)
        if inner.startswith("<p>") and inner.count("<p>") == 1:
            inner = inner[3:].replace("</p>", "", 1)
        body.append(f"<li>{inner.strip()}</li>")
    return f"<{tag}>\n" + "\n".join(body) + f"\n</{tag}>", i


def render_blocks(lines: Sequence[str]) -> str:
    """Renders the block Markdown that mlir-tblgen emits: headings, fenced and
    indented code, pipe tables, lists, quotes and paragraphs."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        if not ln.strip():
            i += 1
            continue
        if fence := FENCE.match(ln):
            pad, lang = len(fence.group(1)), fence.group(2)
            code: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].lstrip().startswith("```"):
                code.append(
                    lines[i][pad:]
                    if not lines[i][:pad].strip()
                    else lines[i].lstrip()
                )
                i += 1
            i += 1
            cls = f' class="language-{html.escape(lang)}"' if lang else ""
            out.append(
                f"<pre><code{cls}>{html.escape(chr(10).join(code))}\n</code></pre>"
            )
        elif heading := HEADING.match(ln):
            n = len(heading.group(1))
            out.append(f"<h{n}>{render_inline(heading.group(2))}</h{n}>")
            i += 1
        elif (
            ln.lstrip().startswith("|")
            and i + 1 < len(lines)
            and TABLE_RULE.match(lines[i + 1])
        ):
            head = _cells(ln)
            rows: list[list[str]] = []
            i += 2
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                rows.append(_cells(lines[i]))
                i += 1
            th = "".join(f"<th>{render_inline(c)}</th>" for c in head)
            trs = "".join(
                "<tr>"
                + "".join(f"<td>{render_inline(c)}</td>" for c in r)
                + "</tr>\n"
                for r in rows
            )
            out.append(
                f"<table>\n<thead>\n<tr>{th}</tr>\n</thead>\n<tbody>\n{trs}</tbody>\n</table>"
            )
        elif LIST_ITEM.match(ln):
            block, i = _render_list(lines, i)
            out.append(block)
        elif ln.lstrip().startswith(">"):
            quote: list[str] = []
            while i < len(lines) and lines[i].lstrip().startswith(">"):
                quote.append(re.sub(r"^\s*> ?", "", lines[i]))
                i += 1
            out.append(f"<blockquote>\n{render_blocks(quote)}\n</blockquote>")
        elif ln.startswith("    ") and (not out or not lines[i - 1].strip()):
            code = []
            while i < len(lines) and (
                lines[i].startswith("    ") or not lines[i].strip()
            ):
                code.append(lines[i][4:])
                i += 1
            while code and not code[-1].strip():
                code.pop()
            out.append(
                f"<pre><code>{html.escape(chr(10).join(code))}\n</code></pre>"
            )
        else:
            para = [ln.strip()]
            i += 1
            while (
                i < len(lines)
                and lines[i].strip()
                and not _starts_block(lines, i)
            ):
                para.append(lines[i].strip())
                i += 1
            out.append(f"<p>{render_inline(chr(10).join(para))}</p>")
    return "\n".join(out)


def html_tables(lines: Sequence[str]) -> list[str]:
    """Rewrites mlir-tblgen's HTML attribute tables as Markdown tables."""
    out: list[str] = []
    i = 0
    while i < len(lines):
        if lines[i].strip() != "<table>":
            out.append(lines[i])
            i += 1
            continue
        j = i + 1
        rows: list[list[str]] = []
        while j < len(lines) and lines[j].strip() != "</table>":
            cells = re.findall(r"<t[hd]>(.*?)</t[hd]>", lines[j])
            if cells:
                rows.append(
                    [
                        html.unescape(re.sub(r"</?code>", "`", c))
                        .replace("|", "\\|")
                        .strip()
                        for c in cells
                    ]
                )
            j += 1
        if rows:
            out.append("| " + " | ".join(rows[0]) + " |")
            out.append("|" + "---|" * len(rows[0]))
            out.extend("| " + " | ".join(r) + " |" for r in rows[1:])
        i = j + 1
    return out


def render_md(lines: Sequence[str]) -> str:
    prepared: list[str] = []
    fence = False
    for ln in html_tables(lines):
        if ln.lstrip().startswith("```"):
            fence = not fence
        elif (
            not fence
            and re.match(r"\s{0,3}#", ln)
            and not re.match(r"#{4,6} ", ln)
        ):
            # Only tblgen's own sub-headings stay headings; a stray `#` line in
            # a description is text.
            ln = "\\" + ln.lstrip()
        prepared.append(ln)
    out = render_blocks(prepared)
    out = out.replace("<table>", '<div class="scroll"><table>').replace(
        "</table>", "</table></div>"
    )
    for src, dst in (("h5", "h6"), ("h4", "h5")):
        out = out.replace(f"<{src}>", f"<{dst}>").replace(
            f"</{src}>", f"</{dst}>"
        )
    return re.sub(r"<h5>([A-Za-z ]+):</h5>", r"<h5>\1</h5>", out)


def split_blocks(
    lines: Sequence[str], level: int
) -> tuple[list[str], list[tuple[str, list[str]]]]:
    """Splits on headings of exactly `level` hashes, outside fenced code."""
    pre: list[str] = []
    blocks: list[tuple[str, list[str]]] = []
    mark = "#" * level + " "
    fence = False
    blank = 0
    for ln in lines:
        if ln.lstrip().startswith("```"):
            fence = not fence
        # Some definitions leave a fence unclosed. tblgen puts two blank lines
        # before each heading, so a heading after them ends the entry.
        if fence and blank >= 2 and ln.startswith(mark):
            fence = False
        blank = blank + 1 if not ln.strip() else 0
        if not fence and ln.startswith(mark):
            blocks.append((ln[len(mark) :].strip(), []))
        elif blocks:
            blocks[-1][1].append(ln)
        else:
            pre.append(ln)
    return pre, blocks


def fix_fences(body: list[str]) -> list[str]:
    fences = [i for i, ln in enumerate(body) if ln.lstrip().startswith("```")]
    if len(fences) % 2 == 0:
        return body
    last = fences[-1]
    if not "".join(body[last:]).strip("`\n "):
        return body[:last] + body[last + 1 :]
    return body + ["```"]


def split_params(text: str) -> list[str]:
    """Splits a parameter or argument list on its top-level commas."""
    parts: list[str] = []
    depth = 0
    cur = ""
    for ch in text:
        if ch in "(<[{":
            depth += 1
        elif ch in ")>]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        parts.append(cur)
    return [p.strip() for p in parts]


def find_customs(text: str) -> list[tuple[str, int]]:
    """Returns each custom<...> directive in `text` with its argument count."""
    found: dict[str, int] = {}
    for m in CUSTOM.finditer(text):
        end = _close(text, m.end() - 1, "(", ")")
        found.setdefault(m.group(1), len(split_params(text[m.end() : end - 1])))
    return list(found.items())


def make_entry(
    ids: Ids, dialect: str, kind: str, head: str, body: list[str]
) -> Entry:
    # Ops read "`name` (CppClass)"; interfaces read "Name (`CppName`)".
    m = re.match(r"`([^`]+)`\s*\((.+)\)", head) or re.match(
        r"(\S+)\s*\(`(.+)`\)", head
    )
    name, cls = (m.group(1), m.group(2)) if m else (head, "")
    if cls == name:
        cls = ""
    while body and not body[0].strip():
        body = body[1:]
    summary = ""
    if body and re.fullmatch(r"_.*_", body[0].strip()):
        summary = body[0].strip()[1:-1]
        body = body[1:]
    elif (
        body
        and body[0].startswith("_")
        and (
            end := next(
                (
                    i
                    for i, ln in enumerate(body)
                    if i and ln.rstrip().endswith("_")
                ),
                0,
            )
        )
    ):
        # A description written into the summary field spans several lines.
        first = body[0][1:]
        rest = body[1:end] + [body[end].rstrip()[:-1]]
        body = (
            [first]
            + textwrap.dedent("\n".join(rest)).splitlines()
            + body[end + 1 :]
        )
    body = fix_fences(body)
    if kind == "iface":
        body = [
            re.sub(r"^### ", "#### ", re.sub(r"^#### ", "##### ", ln))
            for ln in body
        ]
    short = name.removeprefix(dialect + ".")
    return Entry(
        id=ids.make(dialect, "" if kind == "op" else kind, short),
        name=name,
        cls=cls.strip("`").strip(),
        summary=summary,
        html=render_md(body),
        kind=kind,
        customs=find_customs("\n".join(body)),
    )


def _td_body_end(text: str, i: int) -> int:
    """Returns the index past the `}` that closes the TableGen body opening
    at `i`.

    Code blocks `[{ ... }]` are skipped whole and only `"` delimits strings,
    since descriptions are prose full of apostrophes.
    """
    depth = 0
    while i < len(text):
        if text.startswith("[{", i):
            end = text.find("}]", i + 2)
            i = len(text) if end < 0 else end + 2
            continue
        if text.startswith("//", i):
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = len(text) if end < 0 else end + 2
            continue
        ch = text[i]
        if ch == '"':
            i = _skip_literal(text, i)
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def attr_type_formats(text: str) -> dict[str, str]:
    """Maps the C++ class name of each attribute and type defined in a
    TableGen file to its assembly format.

    The class name, which `-gen-dialect-doc` uses as the heading, is the def's
    name argument plus "Attr" or "Type", whichever comes last in its base
    class name (`LITTypedAttr` is an attribute). Defs whose base names
    neither, such as ops, are skipped.
    """
    formats: dict[str, str] = {}
    for m in TD_DEF.finditer(text):
        start = m.end() - 1
        body = text[start : _td_body_end(text, start)]
        fmt = ASM_FORMAT.search(body)
        name = re.search(r'"(\w+)"', text[m.start() : start])
        if not fmt or not name:
            continue
        cpp = re.search(r'let\s+cppClassName\s*=\s*"(\w+)"', body)
        base = m.group(1)
        suffix = max(("Attr", "Type"), key=base.rfind)
        if suffix not in base:
            continue
        cls = cpp.group(1) if cpp else name.group(1) + suffix
        formats[cls] = (
            "".join(STRING_LITERAL.findall(fmt.group(1)))
            if fmt.group(1)
            else fmt.group(2) or ""
        )
    return formats


def attach_formats(
    dialects: Sequence[Dialect], td_files: Sequence[Path]
) -> list[str]:
    """Records the custom directives in attribute and type assembly formats,
    which `-gen-dialect-doc` does not print, on their entries. Returns the
    definitions that use a directive but have no entry."""
    problems: list[str] = []
    for path in td_files:
        owner = next(
            (
                d
                for d in dialects
                if d.src_dir and f"/{d.src_dir}/" in str(path)
            ),
            None,
        )
        if owner is None:
            continue
        entries = {
            e.name: e
            for kind in ("attr", "type")
            for e in owner.kinds.get(kind, [])
        }
        for cls, fmt in attr_type_formats(path.read_text()).items():
            if "custom<" not in fmt:
                continue
            if cls in entries:
                entries[cls].customs = find_customs(fmt)
            else:
                problems.append(
                    f"{path}: {cls} uses a custom directive but has no entry "
                    "on the page"
                )
    return problems


def clean(path: Path) -> list[str]:
    return [
        ln
        for ln in path.read_text().splitlines()
        if ln.strip() != "[TOC]" and not ln.startswith("<!--")
    ]


def parse_dialect(
    ids: Ids, key: str, src_dir: str, doc: Path, ifaces: Sequence[Path]
) -> Dialect:
    pre, sections = split_blocks(clean(doc), 2)
    intro = [ln for ln in pre if not ln.startswith("# ")]
    while intro and not intro[0].strip():
        intro = intro[1:]
    tagline = ""
    if intro and re.fullmatch(r"_.*_", intro[0].strip()):
        tagline = intro[0].strip()[1:-1]
        intro = intro[1:]
    dialect = Dialect(
        key=key,
        id=ids.make(key),
        tagline=tagline,
        intro=render_md(intro),
        src_dir=src_dir,
    )
    for title, body in sections:
        if title not in SECTION_KINDS:
            raise SystemExit(
                f"error: {doc}: unknown section '{title}' in the {key} "
                "dialect doc; add it to SECTION_KINDS"
            )
        kind = SECTION_KINDS[title]
        _, ents = split_blocks(body, 3)
        dialect.kinds[kind] = [
            make_entry(ids, key, kind, h, b) for h, b in ents
        ]
    for path in ifaces:
        lines = [ln for ln in clean(path) if not ln.startswith("# ")]
        _, ents = split_blocks(lines, 2)
        dialect.kinds.setdefault("iface", []).extend(
            make_entry(ids, key, "iface", h, b) for h, b in ents
        )
    return dialect


DECL_PREFIX = re.compile(
    r"^\s*(?:(?:static|inline|template\s*<[^>]*>)\s+)*(?:[\w:<>,]+[\s*&]+)?$"
)


@dataclass
class CppFunction:
    """One C++ definition of a custom directive's parse or print function."""

    kind: str
    path: str
    line: int
    code: str
    doc: str
    # Parameter count, and how many of them have no default value.
    params: int
    required: int

    def accepts(self, count: int) -> bool:
        return self.required <= count <= self.params


@dataclass
class Directive:
    name: str
    id: str
    dialects: list[str]
    printers: list[CppFunction]
    parsers: list[CppFunction]
    doc: str
    users: list[Entry] = field(default_factory=list)
    # Argument count of the first use, which selected the overloads.
    nargs: int = 0
    # Whether the uses are in op formats, whose printers also take the op.
    in_op: bool = True
    # What sets this variant apart from others of the same name besides the
    # dialect, such as "3 arguments"; empty when only the dialect differs.
    variant: str = ""


def _skip_literal(text: str, i: int) -> int:
    quote = text[i]
    i += 1
    while i < len(text) and text[i] != quote:
        i += 2 if text[i] == "\\" else 1
    return i + 1


def _close(text: str, i: int, open_ch: str, close_ch: str) -> int:
    """Returns the index past the bracket that closes the one at `i`."""
    depth = 0
    while i < len(text):
        if text.startswith("//", i):
            nl = text.find("\n", i)
            i = len(text) if nl < 0 else nl
            continue
        if text.startswith("/*", i):
            end = text.find("*/", i + 2)
            i = len(text) if end < 0 else end + 2
            continue
        ch = text[i]
        if ch in "\"'":
            i = _skip_literal(text, i)
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return len(text)


def _doc_above(lines: Sequence[str], index: int) -> str:
    doc: list[str] = []
    while index > 0 and lines[index - 1].strip().startswith("//"):
        index -= 1
        doc.insert(0, re.sub(r"^\s*/{2,}!?\s?", "", lines[index]))
    return "\n".join(doc).strip()


class CppIndex:
    """Finds the parse and print functions behind custom<...> directives."""

    def __init__(self, paths: Sequence[Path]) -> None:
        self.files = {
            str(p): p.read_text(errors="replace")
            for p in paths
            if p.suffix in (".cpp", ".h")
        }

    def find(
        self, name: str
    ) -> tuple[list[CppFunction], list[tuple[str, str]]]:
        """Returns the definitions for `name`, and the path and doc comment of
        each of its declarations."""
        pattern = re.compile(r"\b(?:\w+::)*(parse|print)" + name + r"\s*\(")
        found: list[CppFunction] = []
        decls: list[tuple[str, str]] = []
        for path, text in self.files.items():
            if name not in text:
                continue
            lines = text.split("\n")
            for m in pattern.finditer(text):
                params = _signature_params(text, m)
                if params is None:
                    continue
                plist, params_end = params
                row = _signature_start(lines, text.count("\n", 0, m.start()))
                rest = text[params_end:].lstrip()
                rest = re.sub(r"^(?:(?:const|override|final)\b\s*)*", "", rest)
                if rest.startswith(";"):
                    decls.append((path, _doc_above(lines, row)))
                elif rest.startswith("{"):
                    start = sum(len(ln) + 1 for ln in lines[:row])
                    end = _close(text, text.index("{", params_end), "{", "}")
                    found.append(
                        CppFunction(
                            kind=m.group(1),
                            path=path,
                            line=row + 1,
                            code=textwrap.dedent(text[start:end]),
                            doc=_doc_above(lines, row),
                            params=len(plist),
                            required=sum(1 for q in plist if "=" not in q),
                        )
                    )
        return found, decls


def _signature_params(
    text: str, m: re.Match[str]
) -> tuple[list[str], int] | None:
    """Returns the parameters of the function whose name `m` matched and the
    index past its `)`, or None when the match is not a parse or print
    function: a call, or a name used in some other statement."""
    line_start = text.rfind("\n", 0, m.start()) + 1
    if not DECL_PREFIX.match(text[line_start : m.start()]):
        return None
    params_end = _close(text, m.end() - 1, "(", ")")
    plist = split_params(text[m.end() : params_end - 1])
    # The first parameter must be declared as a parser or printer, which also
    # rules out calls such as `printFoo(odsPrinter, x)`.
    first = plist[0] if plist else ""
    if not re.fullmatch(
        r"(?:const\s+)?[\w:]*(?:Parser|Printer)\s*[&*]\s*\w*", first
    ):
        return None
    return plist, params_end


def _signature_start(lines: Sequence[str], row: int) -> int:
    """Returns the first line of the signature whose name is on `row`.

    The return type and a template header may sit on the lines above the
    name; take every line up to the previous statement, comment or blank
    line.
    """
    while row > 0:
        prev = lines[row - 1].strip()
        if (
            not prev
            or prev.startswith(("//", "/*", "*", "#"))
            or prev.endswith((";", "{", "}"))
            or (prev.endswith(":") and not prev.endswith("::"))
        ):
            break
        row -= 1
    return row


def matching_overloads(
    funcs: Sequence[CppFunction], kind: str, nargs: int
) -> list[CppFunction]:
    """Keeps the overloads the generated code can call for a directive with
    `nargs` arguments.

    A parse function takes the parser and one parameter per directive argument;
    a print function takes the printer, the same parameters and, for an op, the
    `Operation *`.
    """
    extra = {"parse": 1, "print": 2 if kind == "op" else 1}
    picked: list[CppFunction] = []
    for fkind, count in extra.items():
        same = [f for f in funcs if f.kind == fkind]
        fit = [f for f in same if f.accepts(nargs + count)]
        # Show every overload rather than none when no signature fits.
        picked.extend(fit or same)
    return picked


def resolve_directives(
    ids: Ids, dialects: Sequence[Dialect], index: CppIndex
) -> tuple[list[Directive], dict[tuple[str, str], Directive]]:
    """Returns every directive variant, sorted by name, and a map from (entry
    id, directive name) to the variant that entry uses.

    A dialect uses its own definitions when it has any, and otherwise every
    definition found, since shared helpers live in another dialect's sources.
    """
    ids.used.add("custom-directives")
    variants: dict[tuple[str, tuple[tuple[str, int], ...]], Directive] = {}
    by_use: dict[tuple[str, str], Directive] = {}
    cache: dict[str, tuple[list[CppFunction], list[tuple[str, str]]]] = {}
    uses = (
        (d, e, name, nargs)
        for d in dialects
        for kind in ORDER
        for e in d.kinds.get(kind, [])
        for name, nargs in e.customs
    )
    for d, e, name, nargs in uses:
        if name not in cache:
            cache[name] = index.find(name)
        funcs, decls = cache[name]
        own = [f for f in funcs if f"/{d.src_dir}/" in f.path]
        # A declaration documents the pair only for its own dialect's
        # functions.
        decl_doc = next(
            (
                doc
                for path, doc in decls
                if doc and (not own or f"/{d.src_dir}/" in path)
            ),
            "",
        )
        chosen = matching_overloads(own or funcs, e.kind, nargs)
        key = (name, tuple((f.path, f.line) for f in chosen))
        if key not in variants:
            variants[key] = Directive(
                name=name,
                id="",
                dialects=[],
                printers=[f for f in chosen if f.kind == "print"],
                parsers=[f for f in chosen if f.kind == "parse"],
                doc=decl_doc or _directive_doc(chosen),
                nargs=nargs,
                in_op=e.kind == "op",
            )
        directive = variants[key]
        if d.key not in directive.dialects:
            directive.dialects.append(d.key)
        directive.users.append(e)
        by_use[(e.id, name)] = directive
    same_name: dict[str, list[Directive]] = {}
    for c in variants.values():
        same_name.setdefault(c.name, []).append(c)
    multi = {name for name, group in same_name.items() if len(group) > 1}
    for name in multi:
        label_variants(same_name[name])
    ordered = sorted(
        variants.values(),
        key=lambda c: (c.name.lower(), not c.in_op, c.nargs, c.dialects),
    )
    for c in ordered:
        suffix = (c.variant or c.dialects[0]) if c.name in multi else ""
        c.id = ids.make("custom", c.name, suffix)
    return ordered, by_use


def _directive_doc(funcs: Sequence[CppFunction]) -> str:
    """Returns the doc comment of the printer, or else of the parser, for a
    directive whose header declaration has none."""
    by_kind = sorted(funcs, key=lambda f: f.kind != "print")
    return next((f.doc for f in by_kind if f.doc), "")


def label_variants(group: Sequence[Directive]) -> None:
    """Labels variants of one directive name by the argument count and the
    kind of definition using them, where those differ. The dialect is shown
    beside the label, so it is not part of it."""
    many_counts = len({c.nargs for c in group}) > 1
    many_uses = len({c.in_op for c in group}) > 1
    for c in group:
        parts = []
        if many_counts:
            parts.append(f"{c.nargs} argument{'s' if c.nargs != 1 else ''}")
        if many_uses:
            parts.append("ops" if c.in_op else "attributes and types")
        c.variant = ", ".join(parts)


def _render_functions(funcs: Sequence[CppFunction]) -> str:
    return "".join(
        f'<p class="src"><code>{html.escape(f.path)}:{f.line}</code></p>'
        f'<pre><code class="language-cpp">{html.escape(f.code)}\n</code></pre>'
        for f in funcs
    )


def render_directives(directives: Sequence[Directive]) -> str:
    sec = [
        '<section class="dialect" id="custom-directives"><header class="dh">'
        "<h2>Custom directives</h2>"
        '<p class="tag">The C++ behind <code>custom&lt;...&gt;</code> in '
        "assembly formats</p></header>"
        '<div class="prose"><p>An assembly format hands each '
        "<code>custom&lt;Name&gt;</code> directive to the functions "
        "<code>parseName</code> and <code>printName</code>. The printer shows "
        "the text the directive stands for. Paths are relative to the "
        "repository root.</p></div>"
    ]
    for c in directives:
        doc = "".join(
            f"<p>{render_inline(par)}</p>"
            for par in re.split(r"\n\s*\n", c.doc)
            if par.strip()
        )
        users = ", ".join(
            f'<a href="#{e.id}"><code>{html.escape(e.name)}</code></a>'
            for e in c.users
        )
        parts = [doc]
        if c.printers:
            parts.append("<h5>Printer</h5>" + _render_functions(c.printers))
        if c.parsers:
            parts.append(
                '<details class="parser"><summary>Parser</summary>'
                + _render_functions(c.parsers)
                + "</details>"
            )
        parts.append(f"<h5>Used by</h5><p>{users}</p>")
        title = f"custom&lt;{html.escape(c.name)}&gt;"
        tag = directive_tag(c)
        sec.append(
            f'<article class="e" id="{c.id}"><h4><a href="#{c.id}">'
            f"<code>{title}</code></a>"
            f'<span class="cls">{html.escape(tag)}</span></h4>'
            f'<div class="prose">{"".join(parts)}</div></article>'
        )
    sec.append("</section>")
    return "".join(sec)


def link_directives(e: Entry, by_use: dict[tuple[str, str], Directive]) -> str:
    """Returns the entry's HTML with links to its custom directives placed
    under its syntax block."""
    if not e.customs:
        return e.html
    links = ", ".join(
        f'<a href="#{by_use[(e.id, n)].id}"><code>custom&lt;{html.escape(n)}&gt;</code></a>'
        for n, _ in e.customs
    )
    line = f'<p class="cd">Custom directives: {links}</p>'
    end = e.html.find("</pre>")
    if end < 0:
        return line + e.html
    end += len("</pre>")
    return e.html[:end] + line + e.html[end:]


def render_dialect(
    ids: Ids, d: Dialect, by_use: dict[tuple[str, str], Directive]
) -> tuple[str, str]:
    """Returns the dialect's contents entry and its section of the page."""
    toc: list[str] = []
    sec = [
        f'<section class="dialect" id="{d.id}"><header class="dh">'
        f"<h2><code>{d.key}</code> dialect</h2>"
        f'<p class="tag">{html.escape(d.tagline)}</p></header>'
        f'<div class="prose">{d.intro}</div>'
    ]
    for kind in ORDER:
        ents = d.kinds.get(kind)
        if not ents:
            continue
        kid = ids.make(d.key, kind, "s")
        items = "".join(
            f'<li><a href="#{e.id}" data-n="{html.escape(e.name.lower())}">'
            f"{html.escape(e.name)}</a></li>"
            for e in ents
        )
        toc.append(
            f'<details><summary><a href="#{kid}">{KIND_LABEL[kind]}</a> '
            f"<span>{len(ents)}</span></summary><ul>{items}</ul></details>"
        )
        sec.append(
            f'<h3 class="kh" id="{kid}">{KIND_LABEL[kind]} <span>{len(ents)}</span></h3>'
        )
        for e in ents:
            cls = (
                f'<span class="cls">{html.escape(e.cls)}</span>'
                if e.cls
                else ""
            )
            summ = (
                f'<p class="sum">{render_inline(e.summary)}</p>'
                if e.summary
                else ""
            )
            sec.append(
                f'<article class="e" id="{e.id}"><h4><a href="#{e.id}">'
                f"<code>{html.escape(e.name)}</code></a>{cls}</h4>"
                f'{summ}<div class="prose">{link_directives(e, by_use)}</div></article>'
            )
    sec.append("</section>")
    entry = (
        f'<li class="td"><details><summary><a href="#{d.id}"><code>{d.key}</code></a> '
        f"<span>{d.size()}</span></summary>{''.join(toc)}</details></li>"
    )
    return entry, "".join(sec)


def render_by_kind(dialects: Sequence[Dialect]) -> str:
    groups: list[str] = []
    for kind in BY_KIND:
        ents = sorted(
            ((e, d.key) for d in dialects for e in d.kinds.get(kind, [])),
            key=lambda x: (x[0].name.lower(), x[1]),
        )
        items = "".join(
            f'<li><a href="#{e.id}" data-n="{html.escape((key + " " + e.name).lower())}">'
            f"{html.escape(e.name)} <em>{key}</em></a></li>"
            for e, key in ents
        )
        groups.append(
            f'<li class="td"><details class="kg"><summary>{KIND_LABEL[kind]} '
            f"<span>{len(ents)}</span></summary><ul>{items}</ul></details></li>"
        )
    return "".join(groups)


def directive_tag(c: Directive) -> str:
    """Returns the dialects that use the directive, and its variant label."""
    tag = ", ".join(c.dialects)
    return f"{tag} · {c.variant}" if c.variant else tag


def render_page(
    template: str,
    dialects: Sequence[Dialect],
    ids: Ids,
    directives: Sequence[Directive],
    by_use: dict[tuple[str, str], Directive],
) -> str:
    toc = ['<li class="gh">By dialect</li>']
    main: list[str] = []
    for d in dialects:
        entry, section = render_dialect(ids, d, by_use)
        toc.append(entry)
        main.append(section)
    toc.append('<li class="gh">By kind</li>')
    toc.append(render_by_kind(dialects))
    if directives:
        items = "".join(
            f'<li><a href="#{c.id}" data-n="custom&lt;{html.escape(c.name.lower())}&gt;">'
            f"{html.escape(c.name)} <em>{html.escape(directive_tag(c))}</em></a></li>"
            for c in directives
        )
        toc.append(
            '<li class="td"><details class="kg"><summary>'
            '<a href="#custom-directives">Custom directives</a> '
            f"<span>{len(directives)}</span></summary><ul>{items}</ul></details></li>"
        )
        main.append(render_directives(directives))
    subs = {"@@TOC@@": "".join(toc), "@@MAIN@@": "".join(main)}
    return re.sub(
        "|".join(map(re.escape, subs)), lambda m: subs[m.group(0)], template
    )


def check_coverage(
    dialects: Sequence[Dialect],
    td_files: Sequence[Path],
    directives: Sequence[Directive],
) -> list[str]:
    """Returns what the page is missing: interfaces defined in
    `td_files` without an entry, and custom directives whose parser or
    printer was not found."""
    problems: list[str] = []
    documented = {
        n
        for d in dialects
        for e in d.kinds.get("iface", [])
        for n in (e.name, e.cls)
        if n
    }
    for path in td_files:
        for m in INTERFACE_DEF.finditer(path.read_text()):
            if not {m.group(1), m.group(2)} & documented:
                problems.append(
                    f"{path}: interface {m.group(2)} has no entry; add an "
                    "interface doc target for this file"
                )
    for c in directives:
        if not c.printers or not c.parsers:
            problems.append(
                f"no parse or print function found for custom<{c.name}>"
            )
    return problems


def dialect_arg(value: str) -> tuple[str, str, Path]:
    key, src_dir, path = (value.split("=", 2) + ["", ""])[:3]
    if not path:
        raise argparse.ArgumentTypeError(
            f"expected DIALECT=SRC_DIR=PATH, got {value!r}"
        )
    return key, src_dir, Path(path)


def pair(value: str) -> tuple[str, Path]:
    key, sep, path = value.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(
            f"expected DIALECT=PATH, got {value!r}"
        )
    return key, Path(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--dialect",
        type=dialect_arg,
        action="append",
        default=[],
        help=(
            "DIALECT=SRC_DIR=PATH: the dialect's source directory name and its"
            " -gen-dialect-doc output, in page order."
        ),
    )
    parser.add_argument(
        "--interfaces",
        type=pair,
        action="append",
        default=[],
        help="DIALECT=PATH to an -gen-*-interface-docs output for that dialect.",
    )
    parser.add_argument(
        "--td-files",
        type=Path,
        nargs="*",
        action="extend",
        default=[],
        help=(
            "The dialects' TableGen files, for attribute and type assembly"
            " formats and to check that every interface is on the page."
        ),
    )
    parser.add_argument(
        "--sources",
        type=Path,
        nargs="*",
        action="extend",
        default=[],
        help="C++ files to search for custom directive parsers and printers.",
    )
    args = parser.parse_args()

    ifaces: dict[str, list[Path]] = {}
    for key, path in args.interfaces:
        ifaces.setdefault(key, []).append(path)
    unknown = set(ifaces) - {key for key, _, _ in args.dialect}
    if unknown:
        parser.error(
            f"interfaces given for unknown dialects: {sorted(unknown)}"
        )

    ids = Ids()
    dialects = [
        parse_dialect(ids, key, src_dir, path, ifaces.get(key, []))
        for key, src_dir, path in args.dialect
    ]
    problems = attach_formats(dialects, args.td_files)
    directives, by_use = resolve_directives(
        ids, dialects, CppIndex(args.sources)
    )
    problems += check_coverage(dialects, args.td_files, directives)
    if problems:
        parser.exit(1, "".join(f"error: {p}\n" for p in problems))
    args.out.write_text(
        render_page(
            args.template.read_text(), dialects, ids, directives, by_use
        )
    )


if __name__ == "__main__":
    main()

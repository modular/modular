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
"""Unit tests for build_ir_reference.py."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPT = Path(__file__).resolve().parent / "build_ir_reference.py"


def _load() -> ModuleType:
    spec = importlib.util.spec_from_file_location("build_ir_reference", _SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def ref() -> ModuleType:
    return _load()


def _render(ref: ModuleType, text: str) -> str:
    return ref.render_blocks(text.split("\n"))


def test_table(ref: ModuleType) -> None:
    out = _render(ref, "| Name | Type |\n| :--: | ---- |\n| `x` | i1 |")
    assert "<table>" in out
    assert "<th>Name</th>" in out
    assert "<td><code>x</code></td>" in out


def test_unknown_section_names_the_doc(ref: ModuleType, tmp_path: Path) -> None:
    doc = tmp_path / "Foo.md"
    doc.write_text("# 'foo' Dialect\n\n## Widgets\n\n### `foo.w` (W)\n")
    with pytest.raises(SystemExit, match=r"Foo\.md: unknown section 'Widgets'"):
        ref.parse_dialect(ref.Ids(), "foo", "FooDialect", doc, [])


def test_nested_list(ref: ModuleType) -> None:
    out = _render(ref, "* one\n  * inner\n* two")
    assert out.count("<ul>") == 2
    assert "inner" in out


def test_unclosed_fence_ends_at_next_entry(ref: ModuleType) -> None:
    lines = ["### `a.op` (A)", "```mlir", "%0 = a.op", "", "", "### `b.op` (B)"]
    _, entries = ref.split_blocks(lines, 3)
    assert [head for head, _ in entries] == ["`a.op` (A)", "`b.op` (B)"]
    body = ref.fix_fences(entries[0][1])
    assert sum(ln.startswith("```") for ln in body) == 2
    assert "<pre><code" in ref.render_md(body)


def test_fence_at_column_zero_keeps_indentation(ref: ModuleType) -> None:
    out = _render(ref, "```mlir\nfunc {\n  op\n}\n```")
    assert "func {\n  op\n}" in out


def test_unclosed_summary_is_left_as_text(ref: ModuleType) -> None:
    body = ["_foo is a prefix", "and more text"]
    e = ref.make_entry(ref.Ids(), "d", "op", "`d.x` (X)", body)
    assert e.summary == ""
    assert e.html.count("_foo is a prefix") == 1


def test_multi_line_summary(ref: ModuleType) -> None:
    body = ["_First line", "  second line_", "", "Body."]
    e = ref.make_entry(ref.Ids(), "d", "op", "`d.x` (X)", body)
    assert "First line" in e.html and "second line" in e.html
    assert "line_" not in e.html


def test_stray_hash_is_text(ref: ModuleType) -> None:
    out = ref.render_md(["# not a heading", "", "#### Example:"])
    assert "<h1>" not in out
    assert "# not a heading" in out
    assert "<h5>Example</h5>" in out


def test_link_url_is_not_escaped_twice(ref: ModuleType) -> None:
    out = ref.render_inline("see [a](https://x.org/?a=1&b=2)")
    assert 'href="https://x.org/?a=1&amp;b=2"' in out


def test_find_customs_counts_arguments(ref: ModuleType) -> None:
    text = "$a custom<Callee>($callee, type($x)) custom<Other>($y)"
    assert ref.find_customs(text) == [("Callee", 2), ("Other", 1)]


def test_cpp_index_find(ref: ModuleType, tmp_path: Path) -> None:
    src = tmp_path / "Ops.cpp"
    src.write_text(
        "\n".join(
            [
                "/// Prints the callee.",
                "template <typename T>",
                "static void",
                "mlir::detail::printCallee(OpAsmPrinter &p, Operation *, T x) {",
                "  p << x;",
                "}",
                "",
                "static ParseResult parseCallee(OpAsmParser &parser, Attribute &a,",
                "                               int extra = 0) {",
                "  return success();",
                "}",
                "",
                "void use() {",
                "  printCallee(odsPrinter, op, x);",
                "}",
            ]
        )
    )
    (tmp_path / "Ops.cpp.inc").write_text(
        "void printCallee(OpAsmPrinter &p, Operation *, T x) {}"
    )
    index = ref.CppIndex(list(tmp_path.iterdir()))
    funcs, _ = index.find("Callee")
    by_kind = {f.kind: f for f in funcs}
    assert sorted(by_kind) == ["parse", "print"]
    assert len(funcs) == 2

    printer = by_kind["print"]
    assert printer.line == 2
    assert printer.code.startswith("template <typename T>\nstatic void\n")
    assert printer.doc == "Prints the callee."

    parser = by_kind["parse"]
    assert parser.accepts(2) and parser.accepts(3)
    assert not parser.accepts(4)


def test_matching_overloads_by_arity(ref: ModuleType) -> None:
    def fn(kind: str, params: int) -> object:
        return ref.CppFunction(kind, "f.cpp", 1, "", "", params, params)

    funcs = [fn("print", 2), fn("print", 3), fn("parse", 2), fn("parse", 3)]
    op = ref.matching_overloads(funcs, "op", 1)
    assert [(f.kind, f.params) for f in op] == [("parse", 2), ("print", 3)]
    attr = ref.matching_overloads(funcs, "attr", 1)
    assert [(f.kind, f.params) for f in attr] == [("parse", 2), ("print", 2)]


def test_check_coverage(ref: ModuleType, tmp_path: Path) -> None:
    td = tmp_path / "Ifaces.td"
    td.write_text(
        'def Documented : OpInterface<"DocumentedOpInterface"> {}\n'
        'def Missing : TypeInterface<"MissingTypeInterface"> {}\n'
    )
    iface = ref.Entry("x", "Documented", "DocumentedOpInterface", "", "")
    dialect = ref.Dialect("d", "d", "", "", kinds={"iface": [iface]})
    printer = ref.CppFunction("print", "f.cpp", 1, "", "", 2, 2)
    missing = ref.Directive("Foo", "", [], [printer], [], "")
    problems = ref.check_coverage([dialect], [td], [missing])
    assert len(problems) == 2
    assert "MissingTypeInterface" in problems[0]
    assert "custom<Foo>" in problems[1]
    assert ref.check_coverage([dialect], [], []) == []


def test_two_arities_in_one_dialect(ref: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "Ops.cpp").write_text(
        "\n".join(
            [
                "static ParseResult parseSpec(AsmParser &p, A &a) {}",
                "static ParseResult parseSpec(AsmParser &p, A &a, B &b) {}",
                "static void printSpec(AsmPrinter &p, Operation *op, A a) {}",
                "static void printSpec(AsmPrinter &p, Operation *op, A a, B b) {}",
            ]
        )
    )
    one = ref.Entry("d-one", "d.one", "", "", "", "op", [("Spec", 1)])
    two = ref.Entry("d-two", "d.two", "", "", "", "op", [("Spec", 2)])
    dialect = ref.Dialect("d", "d", "", "", kinds={"op": [two, one]})
    index = ref.CppIndex([tmp_path / "Ops.cpp"])
    directives, by_use = ref.resolve_directives(ref.Ids(), [dialect], index)
    assert [c.id for c in directives] == [
        "custom-spec-1-argument",
        "custom-spec-2-arguments",
    ]
    assert [ref.directive_tag(c) for c in directives] == [
        "d · 1 argument",
        "d · 2 arguments",
    ]
    assert by_use[("d-one", "Spec")] is directives[0]
    assert by_use[("d-two", "Spec")] is directives[1]
    for c, params in zip(directives, (2, 3), strict=True):
        assert [f.params for f in c.parsers] == [params]
        assert [f.params for f in c.printers] == [params + 1]


def test_label_variants(ref: ModuleType) -> None:
    by_dialect = [
        ref.Directive("X", "", [d], [], [], "", nargs=2)
        for d in ("kgen", "lit")
    ]
    ref.label_variants(by_dialect)
    assert [ref.directive_tag(c) for c in by_dialect] == ["kgen", "lit"]

    mixed = [
        ref.Directive("X", "", [d], [], [], "", nargs=n, in_op=op)
        for d, n, op in (("lit", 2, True), ("lit", 3, True), ("kgen", 3, False))
    ]
    ref.label_variants(mixed)
    assert [ref.directive_tag(c) for c in mixed] == [
        "lit · 2 arguments, ops",
        "lit · 3 arguments, ops",
        "kgen · 3 arguments, attributes and types",
    ]


def test_op_and_type_uses_pick_their_printers(
    ref: ModuleType, tmp_path: Path
) -> None:
    (tmp_path / "Utils.cpp").write_text(
        "\n".join(
            [
                "void printIdx(AsmPrinter &p, Operation *op, Attribute v) {}",
                "void printIdx(AsmPrinter &p, Attribute v) {}",
                "ParseResult parseIdx(AsmParser &p, TypedAttr &v) {}",
            ]
        )
    )
    op = ref.Entry("d-op", "d.op", "", "", "", "op", [("Idx", 1)])
    ty = ref.Entry("d-ty", "TyType", "", "", "", "type", [("Idx", 1)])
    dialect = ref.Dialect("d", "d", "", "", kinds={"op": [op], "type": [ty]})
    index = ref.CppIndex([tmp_path / "Utils.cpp"])
    directives, by_use = ref.resolve_directives(ref.Ids(), [dialect], index)
    assert [c.id for c in directives] == [
        "custom-idx-ops",
        "custom-idx-attributes-and-types",
    ]
    assert [f.line for f in by_use[("d-op", "Idx")].printers] == [1]
    assert [f.line for f in by_use[("d-ty", "Idx")].printers] == [2]


def test_attr_type_formats(ref: ModuleType) -> None:
    text = "\n".join(
        [
            'def D_FooAttr : DTypedAttr<"Foo", "foo"> {',
            '  let assemblyFormat = "`<` custom<A>($a, $b) `>`";',
            "}",
            'def D_BarType : DType<"Bar", "bar"> {',
            "  let assemblyFormat = [{ `<` custom<B>($x) `>` }];",
            "}",
            'def D_Renamed : DType<"Old", "old"> {',
            '  let cppClassName = "NewType";',
            '  let assemblyFormat = "$x";',
            "}",
            'def D_SomeOp : D_Op<"some"> {',
            '  let assemblyFormat = "custom<C>($y) attr-dict";',
            "}",
        ]
    )
    formats = ref.attr_type_formats(text)
    assert sorted(formats) == ["BarType", "FooAttr", "NewType"]
    assert "custom<A>" in formats["FooAttr"]
    assert "custom<B>" in formats["BarType"]


def test_attr_type_format_joins_adjacent_literals(ref: ModuleType) -> None:
    text = "\n".join(
        [
            'def D_PairAttr : DTypedAttr<"Pair", "pair"> {',
            "  let assemblyFormat =",
            '      "`<` custom<A>($a) `,` "',
            '      "custom<B>($b) `>`";',
            "}",
        ]
    )
    fmt = ref.attr_type_formats(text)["PairAttr"]
    assert fmt == "`<` custom<A>($a) `,` custom<B>($b) `>`"
    assert [n for n, _ in ref.find_customs(fmt)] == ["A", "B"]


def test_attach_formats(ref: ModuleType, tmp_path: Path) -> None:
    td = tmp_path / "DDialect" / "DAttrs.td"
    td.parent.mkdir()
    td.write_text(
        'def D_FooAttr : DAttr<"Foo", "foo"> {\n'
        '  let assemblyFormat = "`<` custom<A>($a, $b) `>`";\n'
        "}\n"
        'def D_GoneAttr : DAttr<"Gone", "gone"> {\n'
        '  let assemblyFormat = "custom<A>($a)";\n'
        "}\n"
    )
    foo = ref.Entry("d-attr-foo", "FooAttr", "", "", "", "attr")
    dialect = ref.Dialect(
        "d", "d", "", "", src_dir="DDialect", kinds={"attr": [foo]}
    )
    problems = ref.attach_formats([dialect], [td])
    assert foo.customs == [("A", 2)]
    assert len(problems) == 1 and "GoneAttr" in problems[0]


def test_td_body_with_apostrophes(ref: ModuleType) -> None:
    text = "\n".join(
        [
            'def D_FooAttr : DAttr<"Foo", "foo"> {',
            "  let description = [{ It's the attr's doc; don't stop here. }];",
            '  let assemblyFormat = "`<` custom<A>($a) `>`";',
            "}",
            'def D_BarAttr : DAttr<"Bar", "bar"> {',
            "  let description = [{ Bar's doc. }];",
            "}",
            'def D_BazAttr : DAttr<"Baz", "baz"> {',
            '  let assemblyFormat = "custom<B>($b)";',
            "}",
        ]
    )
    formats = ref.attr_type_formats(text)
    assert sorted(formats) == ["BazAttr", "FooAttr"]
    assert "custom<A>" in formats["FooAttr"]


def test_signature_helpers(ref: ModuleType) -> None:
    text = "template <typename T>\nstatic void\nprintX(AsmPrinter &p, T v) {}"
    m = re.search(r"printX\s*\(", text)
    assert m
    params = ref._signature_params(text, m)
    assert params is not None and params[0] == ["AsmPrinter &p", "T v"]
    lines = text.split("\n")
    assert ref._signature_start(lines, 2) == 0
    call = "  printX(odsPrinter, x);"
    assert ref._signature_params(call, re.search(r"printX\s*\(", call)) is None


def test_link_directives_placement(ref: ModuleType) -> None:
    target = ref.Directive("A", "custom-a", ["d"], [], [], "")
    with_code = ref.Entry(
        "d-x",
        "d.x",
        "",
        "",
        "<p>Syntax:</p><pre>x</pre><p>Rest</p>",
        "op",
        [("A", 1)],
    )
    out = ref.link_directives(with_code, {("d-x", "A"): target})
    assert (
        out.index("</pre>")
        < out.index('href="#custom-a"')
        < out.index("<p>Rest</p>")
    )
    no_code = ref.Entry("d-y", "d.y", "", "", "<p>Text</p>", "op", [("A", 1)])
    out = ref.link_directives(no_code, {("d-y", "A"): target})
    assert out.startswith('<p class="cd">') and out.endswith("<p>Text</p>")
    plain = ref.Entry("d-z", "d.z", "", "", "<p>Text</p>", "op")
    assert ref.link_directives(plain, {}) == "<p>Text</p>"


def test_render_page_fills_template(ref: ModuleType) -> None:
    entry = ref.Entry("d-x", "d.x", "X", "Does x.", "<pre>x</pre>", "op")
    dialect = ref.Dialect("d", "d", "tag", "", kinds={"op": [entry]})
    page = ref.render_page(
        "<nav>@@TOC@@</nav><main>@@MAIN@@</main>", [dialect], ref.Ids(), [], {}
    )
    assert "@@" not in page
    assert '<a href="#d-x"' in page.split("<main>")[0]
    assert 'id="d-x"' in page.split("<main>")[1]


def test_declaration_doc_stays_with_its_dialect(
    ref: ModuleType, tmp_path: Path
) -> None:
    for d in ("ADialect", "BDialect"):
        (tmp_path / d).mkdir()
        (tmp_path / d / "Ops.h").write_text(
            f"/// {d} spelling.\nvoid printX(AsmPrinter &p, Attribute v);\n"
        )
        (tmp_path / d / "Ops.cpp").write_text(
            "void printX(AsmPrinter &p, Attribute v) {}\n"
            "ParseResult parseX(AsmParser &p, Attribute &v) {}\n"
        )
    dialects = []
    for key, src in (("a", "ADialect"), ("b", "BDialect")):
        e = ref.Entry(f"{key}-t", "TType", "", "", "", "type", [("X", 1)])
        dialects.append(
            ref.Dialect(key, key, "", "", src_dir=src, kinds={"type": [e]})
        )
    index = ref.CppIndex(sorted(tmp_path.rglob("Ops.*")))
    directives, _ = ref.resolve_directives(ref.Ids(), dialects, index)
    assert {c.dialects[0]: c.doc for c in directives} == {
        "a": "ADialect spelling.",
        "b": "BDialect spelling.",
    }

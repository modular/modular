#!/usr/bin/env python3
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
"""Generate the committed Kimi K2.5 tool-declaration goldens.

K2.5 does not render tools from its Jinja template: `tokenization_kimi.py`
runs `tool_declaration_ts.encode_tools_to_typescript_style` first and passes the
result in as `tools_ts_str`, falling back to the template's raw-JSON branch when
that renderer raises. So the tool declaration is a whole JSON-Schema-to-
TypeScript language that `corpus.jsonl` cannot reach: its tool schemas are flat
`{"type": "string"}` properties, which is the one shape every renderer agrees
on.

Each case here aims at one schema feature (nesting, `$defs`/`$ref`, `anyOf`,
type unions, enum validation, constraints, `additionalProperties`, defaults,
multi-line descriptions), plus the shapes that send the reference down its JSON
fallback. The goldens carry HF's token ids so
`k25_tool_declaration_parity_vs_hf_goldens` in
`crates/tokenizer-models/src/kimi_k25.rs` guards them offline on every
presubmit.

Regenerate (needs `transformers` + network or a warm HF cache):

    python gen_kimi_k25_tool_goldens.py
    python gen_kimi_k25_tool_goldens.py --repo moonshotai/Kimi-K2.5 --out /tmp/g.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

DEFAULT_REPO = "moonshotai/Kimi-K2.5"
DEFAULT_OUT = (
    Path(__file__).resolve().parents[2]
    / "crates/tokenizer-models/testdata/kimi_k25_tool_goldens.json"
)

MESSAGES = [{"role": "user", "content": "Call the tool."}]


def tool(name: str, parameters: Any, description: str | None = None) -> dict[str, Any]:
    function: dict[str, Any] = {"name": name, "parameters": parameters}
    if description is not None:
        function["description"] = description
    return {"type": "function", "function": function}


# (case name, tools). One schema feature per case; `fallback_*` names the shapes
# whose schema the reference renderer refuses, sending the template to its
# raw-JSON branch.
TOOL_SETS: list[tuple[str, Any]] = [
    (
        "nested_object",
        [
            tool(
                "nested",
                {
                    "type": "object",
                    "properties": {
                        "nested": {
                            "type": "object",
                            "properties": {
                                "a": {
                                    "type": "object",
                                    "properties": {"b": {"type": "string"}},
                                }
                            },
                        }
                    },
                },
            )
        ],
    ),
    (
        "nested_object_required_and_described",
        [
            tool(
                "nested_req",
                {
                    "type": "object",
                    "properties": {
                        "o": {
                            "type": "object",
                            "description": "An object.",
                            "properties": {
                                "x": {"type": "string", "description": "Ex."},
                                "y": {"type": "integer"},
                            },
                            "required": ["y"],
                        }
                    },
                    "required": ["o"],
                },
            )
        ],
    ),
    (
        "nested_object_four_deep",
        [
            tool(
                "deep",
                {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "object",
                            "properties": {
                                "b": {
                                    "type": "object",
                                    "properties": {
                                        "c": {
                                            "type": "object",
                                            "properties": {
                                                "d": {
                                                    "type": "string",
                                                    "description": "deep",
                                                }
                                            },
                                        }
                                    },
                                }
                            },
                        }
                    },
                },
            )
        ],
    ),
    (
        "array_of_objects",
        [
            tool(
                "rows",
                {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"k": {"type": "string"}},
                            },
                        }
                    },
                },
            )
        ],
    ),
    (
        "array_item_carries_a_docstring",
        [
            tool(
                "described_items",
                {
                    "type": "object",
                    "properties": {
                        "a": {
                            "type": "array",
                            "items": {
                                "type": "string",
                                "description": "an item",
                                "maxLength": 3,
                            },
                        }
                    },
                },
            )
        ],
    ),
    (
        "array_of_arrays_and_bare_array",
        [
            tool(
                "arrays",
                {
                    "type": "object",
                    "properties": {
                        "matrix": {
                            "type": "array",
                            "items": {"type": "array", "items": {"type": "integer"}},
                        },
                        "bare": {"type": "array"},
                        "bounded": {
                            "type": "array",
                            "items": {"type": "string"},
                            "minItems": 1,
                            "maxItems": 4,
                        },
                    },
                },
            )
        ],
    ),
    (
        "scalar_constraints",
        [
            tool(
                "constrained",
                {
                    "type": "object",
                    "properties": {
                        "s": {
                            "type": "string",
                            "maxLength": 10,
                            "minLength": 2,
                            "pattern": "^a",
                        },
                        "n": {"type": "integer", "minimum": 1, "maximum": 9},
                        "f": {"type": "number", "minimum": 1e-7, "maximum": 1.5},
                    },
                },
            )
        ],
    ),
    (
        "additional_properties_open_closed_and_typed",
        [
            tool(
                "open",
                {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": True,
                },
            ),
            tool(
                "closed",
                {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": False,
                },
            ),
            tool(
                "typed",
                {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": {
                        "type": "object",
                        "properties": {"z": {"type": "string"}},
                    },
                },
            ),
        ],
    ),
    (
        "any_of",
        [
            tool(
                "either",
                {
                    "type": "object",
                    "properties": {
                        "v": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                        "w": {
                            "anyOf": [
                                {
                                    "type": "object",
                                    "properties": {"q": {"type": "string"}},
                                },
                                {"type": "null"},
                            ]
                        },
                    },
                },
            )
        ],
    ),
    (
        "type_union",
        [
            tool(
                "unions",
                {
                    "type": "object",
                    "properties": {
                        "v": {"type": ["string", "null"]},
                        "w": {
                            "type": [
                                "object",
                                "array",
                                "boolean",
                                "integer",
                                "number",
                                "string",
                                "null",
                            ]
                        },
                    },
                },
            )
        ],
    ),
    (
        "enum_values_of_every_scalar_type",
        [
            tool(
                "enums",
                {
                    "type": "object",
                    "properties": {
                        "mixed": {"enum": ["a", 1, True, None]},
                        "typed": {"type": "string", "enum": ["a", None]},
                        "int_with_bool": {"type": "integer", "enum": [1, True]},
                        "floats": {"enum": [1.0, 1e21, 1e-7, -0.5]},
                    },
                },
            )
        ],
    ),
    (
        "defaults",
        [
            tool(
                "defaulted",
                {
                    "type": "object",
                    "properties": {
                        "d": {"type": "string", "default": "x"},
                        "n": {"type": "integer", "default": 3},
                        "b": {"type": "boolean", "default": True},
                        "f": {"type": "number", "default": 1.0},
                        "u": {"type": "string", "default": "héllo☃"},
                        "l": {
                            "type": "array",
                            "items": {"type": "string"},
                            "default": ["x", "y"],
                        },
                        "o": {
                            "type": "object",
                            "properties": {"k": {"type": "string"}},
                            "default": {"k": "v", "a": 1},
                        },
                        "null_default_is_no_default": {
                            "type": "string",
                            "default": None,
                        },
                    },
                },
            )
        ],
    ),
    (
        "defs_and_ref",
        [
            tool(
                "refs",
                {
                    "type": "object",
                    "$defs": {
                        "B": {
                            "type": "object",
                            "description": "bee",
                            "properties": {"b": {"type": "string"}},
                        },
                        "A": {
                            "type": "object",
                            "properties": {"a": {"type": "string"}},
                        },
                    },
                    "properties": {
                        "p": {"$ref": "#/$defs/A"},
                        "q": {"$ref": "#/$defs/B"},
                    },
                },
            )
        ],
    ),
    (
        "self_ref_becomes_a_named_interface",
        [
            tool(
                "tree",
                {
                    "type": "object",
                    "properties": {
                        "name": {"type": "string"},
                        "child": {"$ref": "#"},
                    },
                    "required": ["name"],
                },
            )
        ],
    ),
    (
        "self_ref_inside_a_definition_names_nothing",
        [
            tool(
                "buried_self_ref",
                {
                    "type": "object",
                    "$defs": {"P": {"$ref": "#"}},
                    "properties": {"p": {"$ref": "#/$defs/P"}},
                },
            )
        ],
    ),
    (
        "multi_line_descriptions",
        [
            tool(
                "described",
                {
                    "type": "object",
                    "properties": {
                        "a": {"type": "string", "description": "line1\nline2"},
                        "b": {"type": "string", "description": "one\n\nthree"},
                    },
                },
                "top1\ntop2",
            )
        ],
    ),
    (
        "unicode_property_names",
        [
            tool(
                "unicode",
                {
                    "type": "object",
                    "properties": {
                        "ключ": {"type": "string", "description": "ключ описание"},
                        "名前": {"type": "integer"},
                    },
                    "required": ["名前"],
                },
            )
        ],
    ),
    (
        "empty_and_boolean_schemas",
        [
            tool("no_parameters", {}),
            tool("no_properties", {"type": "object"}),
            tool("empty_properties", {"type": "object", "properties": {}}),
            tool(
                "boolean_schemas",
                {"type": "object", "properties": {"a": True, "b": False, "c": {}}},
            ),
        ],
    ),
    (
        "required_spelled_as_a_string_marks_its_characters",
        [
            tool(
                "stringy_required",
                {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "required": "a",
                },
            )
        ],
    ),
    (
        "flat_schema_shared_with_the_live_corpus",
        [
            tool(
                "get_weather",
                {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string", "description": "City name"}
                    },
                    "required": ["city"],
                },
                "Get the current weather for a city",
            )
        ],
    ),
    (
        "fallback_property_without_a_type",
        [
            tool(
                "untyped",
                {"type": "object", "properties": {"a": {"description": "no type"}}},
            )
        ],
    ),
    (
        "fallback_enum_value_contradicts_its_type",
        [
            tool(
                "bad_enum",
                {"type": "object", "properties": {"e": {"type": "string", "enum": ["a", 1]}}},
            )
        ],
    ),
    (
        "fallback_unknown_type_name_in_a_union",
        [
            tool(
                "bad_union",
                {"type": "object", "properties": {"v": {"type": ["string", "widget"]}}},
            )
        ],
    ),
    (
        "fallback_ref_to_a_missing_definition",
        [tool("missing_ref", {"type": "object", "properties": {"p": {"$ref": "#/$defs/Nope"}}})],
    ),
    (
        "fallback_additional_properties_is_not_a_schema",
        [
            tool(
                "bad_additional",
                {
                    "type": "object",
                    "properties": {"a": {"type": "string"}},
                    "additionalProperties": "yes",
                },
            )
        ],
    ),
    (
        "additional_properties_is_not_a_schema_but_never_rendered",
        [
            tool(
                "unrendered_additional",
                {
                    "type": "object",
                    "properties": {"p": {"$ref": "#"}},
                    "additionalProperties": "yes",
                },
            )
        ],
    ),
    (
        "fallback_one_bad_schema_takes_the_whole_list",
        [
            tool(
                "fine",
                {"type": "object", "properties": {"a": {"type": "string"}}},
            ),
            tool("untyped", {"type": "object", "properties": {"a": {"description": "x"}}}),
        ],
    ),
    (
        "fallback_no_tool_is_a_function",
        [{"type": "_plugin", "function": {"name": "skipme", "parameters": {}}}],
    ),
    ("no_tool_declaration_for_an_empty_list", []),
]


def hf_ids_for(tok, tools: Any) -> list[int]:
    ids = tok.apply_chat_template(
        MESSAGES,
        tools=tools,
        add_generation_prompt=True,
        tokenize=True,
    )
    if hasattr(ids, "input_ids"):
        ids = ids["input_ids"]
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    return list(ids)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(prog="gen_kimi_k25_tool_goldens", description=__doc__)
    p.add_argument("--repo", default=DEFAULT_REPO, help="HuggingFace repo to load")
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="goldens file to write")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    names = [name for name, _ in TOOL_SETS]
    dupes = {n for n in names if names.count(n) > 1}
    if dupes:
        print(f"duplicate case names: {sorted(dupes)}", file=sys.stderr)
        return 1

    tok = AutoTokenizer.from_pretrained(args.repo, trust_remote_code=True)
    cases = [
        {
            "name": name,
            "messages": MESSAGES,
            "tools": tools,
            "hf_ids": hf_ids_for(tok, tools),
        }
        for name, tools in TOOL_SETS
    ]
    args.out.write_text(json.dumps(cases), encoding="utf-8")
    print(f"{len(cases)} cases -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

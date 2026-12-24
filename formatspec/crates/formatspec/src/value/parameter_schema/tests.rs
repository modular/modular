//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

use serde_json::{Value, json};

use super::*;

fn plan(schema: Value) -> ParameterPlan {
    ParameterPlan::from_schema(&schema).expect("schema resolves")
}

fn property(schema: Value, name: &str) -> ValuePlan {
    plan(schema)
        .properties
        .remove(name)
        .expect("property exists")
}

fn cause(schema: Value) -> SchemaPlanCause {
    ParameterPlan::from_schema(&schema)
        .expect_err("schema is refused")
        .cause
}

/// Wraps one property schema in the closed object a tool declares.
fn closed(property_schema: Value) -> Value {
    json!({
        "type": "object",
        "properties": {"value": property_schema},
        "additionalProperties": false
    })
}

#[test]
fn resolves_direct_enum_const_refs_combinators_and_type_arrays() {
    let plan = plan(json!({
        "type": "object",
        "properties": {
            "direct": {"type": "boolean"},
            "integer": {"type": "integer"},
            "number": {"type": "number"},
            "enum": {"enum": ["x", "y"]},
            "const": {"const": 7},
            "defs_ref": {"$ref": "#/$defs/count"},
            "definitions_ref": {"$ref": "#/definitions/label"},
            "any": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
            "one": {"anyOf": [{"const": true}, {"const": null}]},
            "array": {"type": ["integer", "null"]}
        },
        "$defs": {"count": {"type": "integer"}},
        "definitions": {"label": {"type": "string"}},
        "additionalProperties": false
    }));
    assert_eq!(plan.properties["direct"].decode("true"), Some(json!(true)));
    assert_eq!(plan.properties["integer"].decode("1.5"), None);
    assert_eq!(plan.properties["number"].decode("1"), Some(json!(1)));
    assert_eq!(plan.properties["number"].decode("1.5"), Some(json!(1.5)));
    assert_eq!(plan.properties["enum"].decode("x"), Some(json!("x")));
    assert_eq!(plan.properties["const"].decode("7"), Some(json!(7)));
    assert_eq!(plan.properties["defs_ref"].decode("8"), Some(json!(8)));
    assert_eq!(
        plan.properties["definitions_ref"].decode("True"),
        Some(json!("True"))
    );
    assert_eq!(plan.properties["any"].decode("null"), Some(Value::Null));
    assert_eq!(plan.properties["one"].decode("true"), Some(json!(true)));
    assert_eq!(plan.properties["array"].decode("9"), Some(json!(9)));
}

#[test]
fn uri_fragments_decode_once_before_json_pointer_escapes() {
    let root = json!({"definitions":{
        "foo\"bar":{"type":"number"},
        "ä":{"const":"unicode"},
        "a/b":{"const":"slash"},
        "a~b":{"const":"tilde"},
        "%22":{"const":"percent"}
    }});
    for (reference, key) in [
        ("#/definitions/foo%22bar", "foo\"bar"),
        ("#%2Fdefinitions%2Ffoo%22bar", "foo\"bar"),
        ("#/definitions/%c3%a4", "ä"),
        ("#/definitions/a%7E1b", "a/b"),
        ("#/definitions/a%7e0b", "a~b"),
        ("#/definitions/%2522", "%22"),
    ] {
        assert_eq!(
            resolve::resolve_reference(&root, reference).unwrap(),
            &root["definitions"][key],
            "{reference}"
        );
    }
    assert_eq!(resolve::resolve_reference(&root, "#").unwrap(), &root);
    for invalid in [
        "#/%",
        "#/%2",
        "#/%GG",
        "#/%FF",
        "#anchor",
        "foreign#/definitions/ä",
    ] {
        assert!(
            resolve::resolve_reference(&root, invalid).is_err(),
            "{invalid}"
        );
    }
}

/// A tool opened after admission failure reads its references the way the
/// planner does, so a percent-encoded fragment still reaches its target.
#[test]
fn an_opened_tool_follows_percent_encoded_references() {
    let by_root = json!({
        "$ref": "#/definitions/foo%22bar",
        "definitions": {"foo\"bar": {"properties": {"count": {"type": "integer"}}}}
    });
    assert_eq!(
        opened::opened_schema(&by_root),
        Some(json!({
            "type": "object",
            "properties": {"count": {"type": ["integer"]}}
        }))
    );

    let by_property = json!({
        "type": "object",
        "properties": {"count": {"$ref": "#/definitions/foo%22bar"}},
        "definitions": {"foo\"bar": {"type": "integer"}}
    });
    assert_eq!(
        opened::opened_schema(&by_property),
        Some(json!({
            "type": "object",
            "properties": {"count": {"type": ["integer"]}}
        }))
    );
}

/// A guarded reading inlines the references under the arm it checks, which
/// must resolve the same fragment the planner did: a reference left as
/// written is never decided, so it would admit what its target refuses.
#[test]
fn a_guard_follows_percent_encoded_references() {
    let items = property(
        json!({
            "type": "object",
            "properties": {"value": {
                "type": ["string", "array"],
                "maxItems": 2,
                "items": {"$ref": "#/definitions/foo%22bar"}
            }},
            "definitions": {"foo\"bar": {"type": "integer"}},
            "additionalProperties": false
        }),
        "value",
    );
    assert_eq!(items.decode("[1]"), Some(json!([1])));
    assert_eq!(items.decode(r#"["x"]"#), Some(json!(r#"["x"]"#)));
}

#[test]
fn exact_strings_cannot_contain_the_parameter_terminator() {
    for (property_schema, keyword) in [
        (json!({"const": "a</parameter>b"}), "const"),
        (json!({"enum": ["safe", "a</parameter>b"]}), "enum"),
    ] {
        assert_eq!(
            cause(closed(property_schema)),
            SchemaPlanCause::UnsupportedKeyword(keyword)
        );
    }
}

/// Templates that render a call's history with `| string` write `True`,
/// `False` and `None`, and the model copies them back (AGENT-920). A typed
/// arm reads them as the values they spell, so a union with a string arm, or
/// a call no grammar held, returns `false` rather than the text `"False"`.
#[test]
fn python_literal_spellings_read_as_the_typed_values() {
    let plan = plan(json!({
        "type": "object",
        "properties": {
            "flag": {"type": "boolean"},
            "empty": {"type": "null"},
            "either": {"type": ["string", "boolean", "null"]}
        },
        "additionalProperties": false
    }));
    assert_eq!(plan.properties["flag"].decode("True"), Some(json!(true)));
    assert_eq!(plan.properties["flag"].decode("False"), Some(json!(false)));
    assert_eq!(plan.properties["flag"].decode("TRUE"), None);
    assert_eq!(plan.properties["empty"].decode("None"), Some(json!(null)));
    assert_eq!(
        plan.properties["either"].decode("False"),
        Some(json!(false))
    );
    assert_eq!(plan.properties["either"].decode("None"), Some(json!(null)));
    assert_eq!(
        plan.properties["either"].decode("none"),
        Some(json!("none"))
    );
}

/// An `enum` whose only string is not `None` reads `None` as the `null` it
/// lists, as the grammar admits it there (AGENT-920).
#[test]
fn a_mixed_enum_reads_none_as_its_null() {
    let plan = plan(json!({
        "type": "object",
        "properties": {"e": {"enum": ["on", null]}},
        "additionalProperties": false
    }));
    assert_eq!(plan.properties["e"].decode("None"), Some(json!(null)));
    assert_eq!(plan.properties["e"].decode("on"), Some(json!("on")));
}

/// A value whose schema names no type, declared or not, is any JSON value,
/// so a scalar reads as the JSON it spells, and only text that spells none
/// stays a string (AGENT-920).
#[test]
fn an_untyped_value_reads_its_scalars_as_json() {
    let plan = plan(json!({
        "type": "object",
        "properties": {"value": {}},
        "additionalProperties": true
    }));
    for (raw, want) in [
        ("37", json!(37)),
        ("-0.75", json!(-0.75)),
        ("false", json!(false)),
        ("False", json!(false)),
        ("None", json!(null)),
        (" None", json!(null)),
        ("null", json!(null)),
        (" False\n", json!(false)),
        ("[1]", json!([1])),
        ("hello", json!("hello")),
    ] {
        assert_eq!(plan.properties["value"].decode(raw), Some(want), "{raw}");
    }
    // A key only the open object admits reads the same way.
    let open = plan.additional.as_ref().expect("open");
    assert_eq!(open.decode("37"), Some(json!(37)));
}

#[test]
fn a_nullable_string_reads_null_as_the_null_and_anything_else_as_text() {
    for property_schema in [
        json!({"type": ["string", "null"]}),
        json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
    ] {
        let plan = property(closed(property_schema.clone()), "value");
        assert_eq!(plan.decode("null"), Some(json!(null)), "{property_schema}");
        assert_eq!(
            plan.decode("/etc/hostname"),
            Some(json!("/etc/hostname")),
            "{property_schema}"
        );
    }
}

#[test]
fn a_value_two_arms_could_claim_takes_the_self_identifying_reading() {
    for (property_schema, raw, want) in [
        (json!({"type": ["string", "integer"]}), "5", json!(5)),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "integer"}]}),
            "5",
            json!(5),
        ),
        (
            json!({"oneOf": [{"type": "string"}, {"type": "integer"}]}),
            "5",
            json!(5),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "array"}]}),
            "[1]",
            json!([1]),
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "object"}]}),
            "{\"a\":1}",
            json!({"a": 1}),
        ),
        (
            json!({"anyOf": [{"const": "5"}, {"const": 5}]}),
            "5",
            json!(5),
        ),
        (
            json!({"anyOf": [{"const": "[1]"}, {"type": "array"}]}),
            "[1]",
            json!([1]),
        ),
    ] {
        let plan = property(closed(property_schema.clone()), "value");
        assert_eq!(plan.decode(raw), Some(want), "{property_schema}");
    }

    // A value only the string arm can claim still reads as the string.
    let plan = property(closed(json!({"type": ["string", "integer"]})), "value");
    assert_eq!(plan.decode("5x"), Some(json!("5x")));
}

#[test]
fn a_reading_that_skips_a_narrowing_is_taken_only_when_it_validates() {
    for (property_schema, valid, invalid) in [
        (
            json!({"type": ["string", "array"], "maxItems": 2}),
            "[1,2]",
            "[1,2,3]",
        ),
        (
            json!({"type": ["string", "array"], "minItems": 1}),
            "[1]",
            "[]",
        ),
        (
            json!({"type": ["string", "object"], "properties": {"foo": true, "bar": false}}),
            r#"{"foo":1}"#,
            r#"{"bar":1}"#,
        ),
        (
            json!({
                "type": ["string", "object"],
                "properties": {"foo": {}, "bar": {}},
                "additionalProperties": {"type": "boolean"}
            }),
            r#"{"foo":1,"x":true}"#,
            r#"{"x":1}"#,
        ),
        (
            json!({
                "type": ["string", "object"],
                "required": ["__proto__", "toString", "constructor"]
            }),
            r#"{"__proto__":1,"toString":2,"constructor":3}"#,
            r#"{"toString":2}"#,
        ),
        // The string arm admits "42", which the integer arm reads as 42.
        (
            json!({"type": ["string", "integer"], "maximum": 5}),
            "3",
            "42",
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"type": "array", "maxItems": 2}]}),
            "[1]",
            "[1,2,3]",
        ),
    ] {
        let plan = property(closed(property_schema.clone()), "value");
        let json: Value = serde_json::from_str(valid).expect("valid is JSON");
        assert_eq!(plan.decode(valid), Some(json), "{property_schema}");
        assert_eq!(
            plan.decode(invalid),
            Some(Value::String(invalid.to_string())),
            "{property_schema}"
        );
    }

    // A keyword the check cannot decide is never taken on trust.
    let plan = property(
        closed(json!({"type": ["string", "object"], "propertyNames": {"enum": ["foo", "bar"]}})),
        "value",
    );
    assert_eq!(plan.decode(r#"{"foo":1}"#), Some(json!(r#"{"foo":1}"#)));
}

/// What the check decides beyond the arm's own keywords: references followed
/// into their targets, unions and conjunctions inside the arm, a format on a
/// value that is not a string, and the keywords that constrain nothing. The
/// valid readings are the ones that used to come back as text.
#[test]
fn a_valid_reading_through_references_combinators_and_annotations_is_taken() {
    let defs = json!({
        "Item": {
            "type": "object",
            "title": "Item",
            "properties": {"name": {"type": "string", "description": "the name"}},
            "required": ["name"]
        }
    });
    for (property_schema, valid, invalid) in [
        (
            json!({"anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"$ref": "#/$defs/Item"}}
            ]}),
            r#"[{"name":"x"}]"#,
            r#"[{"nam":"x"}]"#,
        ),
        (
            json!({"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Item"}]}),
            r#"{"name":"x"}"#,
            r#"{"nam":"x"}"#,
        ),
        (
            json!({"anyOf": [
                {"type": "string"},
                {"type": "object", "properties": {"a": {
                    "anyOf": [{"type": "integer"}, {"type": "null"}],
                    "default": null
                }}}
            ]}),
            r#"{"a":1}"#,
            r#"{"a":"1"}"#,
        ),
        (
            json!({"anyOf": [
                {"type": "string"},
                {"type": "integer", "format": "int32", "minimum": 0}
            ]}),
            "3",
            "-3",
        ),
        (
            json!({"anyOf": [
                {"type": "string"},
                {"type": "array", "nullable": true, "maxItems": 3, "$id": "x"}
            ]}),
            "[1]",
            "[1,2,3,4]",
        ),
        (
            json!({"anyOf": [
                {"type": "string"},
                {"type": "array", "maxItems": 2, "contentMediaType": "text/plain"}
            ]}),
            "[1]",
            "[1,2,3]",
        ),
        (
            json!({"anyOf": [
                {"type": "string"},
                {"type": "object", "properties": {"m": {
                    "type": "string", "enum": ["a"], "enumDescriptions": ["A"]
                }}}
            ]}),
            r#"{"m":"a"}"#,
            r#"{"m":"b"}"#,
        ),
        (
            json!({"type": ["string", "array"], "items": {"oneOf": [
                {"type": "integer"}, {"type": "boolean"}
            ]}}),
            "[1,true]",
            r#"[1,"a"]"#,
        ),
    ] {
        let schema = json!({
            "type": "object",
            "properties": {"value": property_schema},
            "additionalProperties": false,
            "$defs": defs
        });
        let plan = property(schema, "value");
        let json: Value = serde_json::from_str(valid).expect("valid is JSON");
        assert_eq!(plan.decode(valid), Some(json), "{property_schema}");
        assert_eq!(
            plan.decode(invalid),
            Some(Value::String(invalid.to_string())),
            "{property_schema}"
        );
    }
}

/// A recursive reference is followed only so deep, and a `$ref` left as
/// written is never decided, so a value nested past it reads as the text.
#[test]
fn a_recursive_reference_is_followed_to_a_bound() {
    let schema = json!({
        "type": "object",
        "properties": {"value": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Node"}]}},
        "additionalProperties": false,
        "$defs": {"Node": {
            "type": "object",
            "properties": {"next": {"$ref": "#/$defs/Node"}},
            "additionalProperties": false
        }}
    });
    let plan = property(schema, "value");
    let nested = |depth: usize| {
        let mut text = "{}".to_string();
        for _ in 0..depth {
            text = format!(r#"{{"next":{text}}}"#);
        }
        text
    };
    let followed = nested(guard::MAX_INLINE_DEPTH);
    assert_eq!(
        plan.decode(&followed),
        Some(serde_json::from_str(&followed).expect("JSON"))
    );
    assert_eq!(plan.decode(r#"{"other":1}"#), Some(json!(r#"{"other":1}"#)));
    let past = nested(guard::MAX_INLINE_DEPTH + 1);
    assert_eq!(plan.decode(&past), Some(Value::String(past.clone())));
}

/// A `#` pointer under a subschema that names its own base resolves against
/// that base, not the document, so none is followed. Draft 4 names a base with
/// `id`; the current draft, which a schema without `$schema` is, does not.
#[test]
fn a_reference_under_an_embedded_base_is_not_followed() {
    let with_item = |item: Value, dialect: Option<&str>| {
        let mut schema = json!({
            "type": "object",
            "properties": {"value": {"anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"$ref": "#/$defs/Item"}}
            ]}},
            "additionalProperties": false,
            "$defs": {"Item": item}
        });
        if let Some(dialect) = dialect {
            schema["$schema"] = json!(dialect);
        }
        property(schema, "value")
    };
    let based = with_item(
        json!({"$id": "https://example.com/item", "type": "integer"}),
        None,
    );
    assert_eq!(based.decode("[1]"), Some(json!("[1]")));
    let legacy = json!({"id": "urn:example:item", "type": "integer"});
    assert_eq!(
        with_item(legacy.clone(), None).decode("[1]"),
        Some(json!([1]))
    );
    assert_eq!(
        with_item(
            legacy.clone(),
            Some("https://json-schema.org/draft/2020-12/schema")
        )
        .decode("[1]"),
        Some(json!([1]))
    );
    assert_eq!(
        with_item(legacy, Some("http://json-schema.org/draft-04/schema#")).decode("[1]"),
        Some(json!("[1]"))
    );
}

/// The grammar compiler types a node that no typing keyword names by the
/// kinds its keywords imply. One kind plans only that kind, so there is no
/// string arm for the reading to fall back to; none or several plan open.
#[test]
fn an_untyped_value_is_typed_by_its_keywords_like_the_compiler_types_it() {
    for (property_schema, raw, want) in [
        (json!({"minimum": 0}), "3", json!(3)),
        (json!({"minLength": 1}), "[1]", json!("[1]")),
        (json!({"format": "date"}), "2026-10-01", json!("2026-10-01")),
        (json!({"maxItems": 2}), "[1,2,3]", json!([1, 2, 3])),
        (
            json!({"items": {"$ref": "#/$defs/Item"}}),
            r#"[{"name":"x"}]"#,
            json!([{"name": "x"}]),
        ),
        (
            json!({"items": {"type": "string", "format": "date"}}),
            r#"["2026-10-01"]"#,
            json!(["2026-10-01"]),
        ),
        (
            json!({"propertyNames": {"enum": ["foo", "bar"]}}),
            r#"{"foo":1}"#,
            json!({"foo": 1}),
        ),
        (
            json!({"anyOf": [{"maxItems": 2}, {"type": "null"}]}),
            "[1]",
            json!([1]),
        ),
        // Any JSON value: the scalar reads as the number it spells.
        (json!({"description": "free-form"}), "3", json!(3)),
    ] {
        let schema = json!({
            "type": "object",
            "properties": {"value": property_schema},
            "additionalProperties": false,
            "$defs": {"Item": {"type": "object"}}
        });
        let plan = ParameterPlan::from_schema(&schema)
            .unwrap_or_else(|error| panic!("{property_schema}: {error}"));
        assert_eq!(
            plan.properties["value"].decode(raw),
            Some(want),
            "{property_schema}"
        );
        let seed = serde_json::to_string(&plan).expect("a plan serializes");
        assert!(!seed.contains("guard"), "{property_schema}: {seed}");
    }
    let number = property(closed(json!({"minimum": 0})), "value");
    assert_eq!(number.decode("abc"), None);

    // A union's base folds into each branch, so the branch is typed by both,
    // unless the base names a type of its own.
    let folded = property(
        closed(json!({"anyOf": [{"description": "x"}, {"type": "null"}], "maxItems": 2})),
        "value",
    );
    assert_eq!(folded.decode("abc"), None);
    let typed_base = property(
        closed(json!({"type": ["string", "array"], "anyOf": [{"maxItems": 2}, {"minItems": 4}]})),
        "value",
    );
    assert_eq!(typed_base.decode("abc"), Some(json!("abc")));
    assert_eq!(typed_base.decode("[1,2,3]"), Some(json!("[1,2,3]")));
    assert_eq!(typed_base.decode("[1]"), Some(json!([1])));

    // Merged into an allOf, a node is typed by what it merges with.
    let merged = property(
        closed(json!({"allOf": [{"type": ["string", "array"], "maxItems": 3}, {"minItems": 2}]})),
        "value",
    );
    assert_eq!(merged.decode("abc"), Some(json!("abc")));
    let ambiguous = property(closed(json!({"minItems": 1, "minimum": 0})), "value");
    assert_eq!(ambiguous.decode("abc"), Some(json!("abc")));

    // A property two root conjuncts declare is merged before it is typed.
    let declared_twice = property(
        json!({"allOf": [
            {"type": "object", "properties": {"value": {"maxItems": 2}}},
            {"type": "object", "properties": {"value": {"type": ["string", "array"]}}}
        ]}),
        "value",
    );
    assert_eq!(declared_twice.decode("abc"), Some(json!("abc")));
    assert_eq!(declared_twice.decode("[1,2,3]"), Some(json!("[1,2,3]")));
    let declared_alike = property(
        json!({"allOf": [
            {"type": "object", "properties": {"value": {"maxItems": 2}}},
            {"type": "object", "properties": {"value": {"maxItems": 2}}}
        ]}),
        "value",
    );
    assert_eq!(declared_alike.decode("abc"), None);
}

/// The fallback is the string reading, so it has to be one the string arm
/// admits whatever the text: an exact or narrowed string arm keeps the refusal.
#[test]
fn a_reading_the_string_arm_cannot_take_over_is_still_refused() {
    for property_schema in [
        json!({"anyOf": [{"const": "7"}, {"type": "integer", "minimum": 10}]}),
        json!({"type": ["string", "null"], "not": {"const": "x"}}),
        json!({"anyOf": [
            {"type": "string", "pattern": "^[a-z]+$"},
            {"type": "array", "maxItems": 2}
        ]}),
        json!({"type": ["string", "array"], "maxItems": 2, "maxLength": 5}),
        json!({"type": ["string", "integer"], "maximum": 5, "minLength": 1}),
        json!({"type": ["string", "object"], "required": ["a"], "format": "uri"}),
    ] {
        assert_eq!(
            cause(closed(property_schema.clone())),
            SchemaPlanCause::AmbiguousValue,
            "{property_schema}"
        );
    }
}

/// Only an arm the refusal used to fire on is guarded, so every plan that was
/// served before writes the same seed as before.
#[test]
fn a_plan_served_before_carries_no_guard() {
    for property_schema in [
        json!({}),
        json!({"type": ["string", "integer"]}),
        json!({"type": ["array", "null"], "maxItems": 2}),
        json!({"type": "integer", "maximum": 5}),
        json!({"anyOf": [{"const": "x"}, {"type": "integer", "minimum": 10}]}),
        json!({"type": ["string", "null"], "maxLength": 64}),
        json!({"type": "array", "items": {"type": "string", "maxLength": 8}}),
        json!({"anyOf": [{"const": 5}, {"const": 6}, {"type": "string"}]}),
    ] {
        let seed = serde_json::to_string(&plan(closed(property_schema.clone())))
            .expect("a plan serializes");
        assert!(!seed.contains("guard"), "{property_schema}: {seed}");
    }
    let seed = serde_json::to_string(&plan(closed(
        json!({"type": ["string", "array"], "maxItems": 2}),
    )))
    .expect("serializes");
    assert!(seed.contains("guard"), "{seed}");
}

#[test]
fn a_guard_follows_unions_intersections_and_references() {
    let union = property(
        closed(json!({"anyOf": [
            {"type": "string"},
            {"type": "array", "maxItems": 1},
            {"type": "array", "minItems": 3}
        ]})),
        "value",
    );
    assert_eq!(union.decode("[1]"), Some(json!([1])));
    assert_eq!(union.decode("[1,2,3]"), Some(json!([1, 2, 3])));
    assert_eq!(union.decode("[1,2]"), Some(json!("[1,2]")));

    // Each branch's narrowing holds only within its own members.
    let exact = property(
        closed(json!({"anyOf": [
            {"type": "string"},
            {"const": [1, 2, 3]},
            {"type": "array", "maxItems": 1}
        ]})),
        "value",
    );
    assert_eq!(exact.decode("[1,2,3]"), Some(json!([1, 2, 3])));
    assert_eq!(exact.decode("[5]"), Some(json!([5])));
    assert_eq!(exact.decode("[1,2]"), Some(json!("[1,2]")));

    let all = property(
        closed(json!({"allOf": [
            {"type": ["string", "array"], "maxItems": 3},
            {"minItems": 2}
        ]})),
        "value",
    );
    assert_eq!(all.decode("[1,2]"), Some(json!([1, 2])));
    assert_eq!(all.decode("[1]"), Some(json!("[1]")));
    assert_eq!(all.decode("[1,2,3,4]"), Some(json!("[1,2,3,4]")));

    let referenced = property(
        json!({
            "type": "object",
            "properties": {"value": {"$ref": "#/$defs/short"}},
            "$defs": {"short": {"type": ["string", "array"], "maxItems": 1}},
            "additionalProperties": false
        }),
        "value",
    );
    assert_eq!(referenced.decode("[1]"), Some(json!([1])));
    assert_eq!(referenced.decode("[1,2]"), Some(json!("[1,2]")));

    let additional = plan(json!({
        "type": "object",
        "additionalProperties": {"type": ["string", "array"], "maxItems": 1}
    }))
    .additional
    .expect("the object stays open");
    assert_eq!(additional.decode("[1]"), Some(json!([1])));
    assert_eq!(additional.decode("[1,2]"), Some(json!("[1,2]")));

    // An arm that the same node narrows by every path that reaches it holds
    // that node's fragment once.
    let diamond = property(
        json!({
            "type": "object",
            "properties": {"value": {"allOf": [{"$ref": "#/$defs/a"}, {"$ref": "#/$defs/a"}]}},
            "$defs": {"a": {"type": ["string", "array"], "maxItems": 1}}
        }),
        "value",
    );
    let seed = serde_json::to_string(&diamond).expect("serializes");
    assert_eq!(seed.matches("maxItems").count(), 1, "{seed}");
    assert_eq!(diamond.decode("[1,2]"), Some(json!("[1,2]")));
}

/// A narrowing past what a guard may carry cannot be checked, so the value
/// keeps the refusal rather than reading every value as the text.
#[test]
fn a_narrowing_past_its_bounds_keeps_the_refusal() {
    let rows: Vec<Value> = (0..=MAX_NARROWING_ROWS)
        .map(|count| json!({"type": "array", "minItems": count, "maxItems": count}))
        .chain([json!({"type": "string"})])
        .collect();
    assert_eq!(
        cause(closed(json!({"anyOf": rows}))),
        SchemaPlanCause::AmbiguousValue
    );

    let members: Vec<Value> = (0..=MAX_ROW_FRAGMENTS)
        .map(|count| json!({"maxItems": count + 1}))
        .collect();
    assert_eq!(
        cause(closed(
            json!({"type": ["string", "array"], "allOf": members})
        )),
        SchemaPlanCause::AmbiguousValue
    );

    // What every guard of one tool carries is bounded too.
    let big: serde_json::Map<String, Value> = (0..600)
        .map(|index| (format!("p{index}"), json!({"type": "integer"})))
        .collect();
    let properties: serde_json::Map<String, Value> = (0..10)
        .map(|index| (format!("v{index}"), json!({"$ref": "#/$defs/Big"})))
        .collect();
    let error = ParameterPlan::from_schema(&json!({
        "type": "object",
        "properties": properties,
        "$defs": {"Big": {"type": ["string", "object"], "properties": big}}
    }))
    .expect_err("the guards outgrow the budget");
    assert_eq!(error.cause, SchemaPlanCause::AmbiguousValue);
}

/// What references may expand to is bounded per tool too, but past that a
/// `$ref` only stays as written, and a value that reaches it reads as the text.
/// A copy abandoned for want of room ends inlining for the tool, so no later
/// reference, however small, pays for another attempt.
#[test]
fn a_reference_past_the_expansion_budget_stays_undecided() {
    let wide: serde_json::Map<String, Value> = (0..600)
        .map(|index| (format!("p{index}"), json!({"type": "integer"})))
        .collect();
    let referring = |target: &str| {
        json!({
            "type": ["string", "object"],
            "properties": {"inner": {"$ref": format!("#/$defs/{target}")}}
        })
    };
    let wide_first = plan(json!({
        "type": "object",
        "properties": {"v0": referring("Wide"), "v1": referring("Wide"), "v2": referring("Small")},
        "$defs": {
            "Wide": {"type": "object", "properties": wide},
            "Small": {"type": "object", "properties": {"p0": {"type": "integer"}}}
        }
    }));
    let value = r#"{"inner":{"p0":1}}"#;
    assert_eq!(
        wide_first.properties["v0"].decode(value),
        Some(json!({"inner": {"p0": 1}}))
    );
    assert_eq!(
        wide_first.properties["v1"].decode(value),
        Some(json!(value))
    );
    assert_eq!(
        wide_first.properties["v2"].decode(value),
        Some(json!(value))
    );

    // A target too deep to copy ends inlining just the same, with room left.
    let mut deep = json!({"type": "integer"});
    for _ in 0..100 {
        deep = json!({"items": deep});
    }
    let deep_first = plan(json!({
        "type": "object",
        "properties": {"v0": referring("Deep"), "v1": referring("Small")},
        "$defs": {
            "Deep": {"type": "object", "properties": {"p0": deep}},
            "Small": {"type": "object", "properties": {"p0": {"type": "integer"}}}
        }
    }));
    assert_eq!(
        deep_first.properties["v1"].decode(value),
        Some(json!(value))
    );
}

/// Plans `schema` on its own thread, failing rather than hanging when the
/// walk takes longer than `within`.
#[track_caller]
fn plan_within(
    schema: Value,
    within: std::time::Duration,
) -> Result<ParameterPlan, SchemaPlanError> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = sender.send(ParameterPlan::from_schema(&schema));
    });
    receiver
        .recv_timeout(within)
        .unwrap_or_else(|_| panic!("planning took longer than {within:?}"))
}

/// A `$ref` target is planned once per typing and reused, so an `allOf` of two
/// references to the level below, at every level, walks each level once and
/// guards it with one fragment per level.
#[test]
fn a_reference_diamond_walks_each_target_once() {
    let mut definitions = serde_json::Map::new();
    definitions.insert(
        "d0".to_string(),
        json!({"type": ["string", "array"], "maxItems": 5}),
    );
    for level in 1..=30 {
        let below = format!("#/$defs/d{}", level - 1);
        definitions.insert(
            format!("d{level}"),
            json!({"allOf": [{"$ref": below}, {"$ref": below}], "minItems": level % 2}),
        );
    }
    let plan = plan_within(
        json!({
            "type": "object",
            "properties": {"value": {"$ref": "#/$defs/d30"}},
            "$defs": definitions
        }),
        std::time::Duration::from_secs(5),
    )
    .expect("the diamond plans");
    let value = &plan.properties["value"];
    assert_eq!(value.decode("[1]"), Some(json!([1])));
    assert_eq!(value.decode("[]"), Some(json!("[]")));
    assert_eq!(value.decode("[1,2,3,4,5,6]"), Some(json!("[1,2,3,4,5,6]")));
    let seed = serde_json::to_string(&plan).expect("serializes");
    assert_eq!(seed.matches("minItems").count(), 30, "{seed}");
}

/// A target many parameters share is planned once, so a tool whose every
/// parameter names the same wide union plans however many parameters it has.
#[test]
fn a_union_many_parameters_share_is_planned_once() {
    let countries: Vec<Value> = (0..200)
        .map(|index| json!({"const": format!("c{index}"), "description": "a country"}))
        .collect();
    let properties: serde_json::Map<String, Value> = (0..40)
        .map(|index| (format!("p{index}"), json!({"$ref": "#/$defs/Country"})))
        .collect();
    let plan = plan_within(
        json!({
            "type": "object",
            "properties": properties,
            "$defs": {"Country": {"oneOf": countries}}
        }),
        std::time::Duration::from_secs(5),
    )
    .expect("the shared union plans");
    assert_eq!(plan.properties["p39"].decode("c7"), Some(json!("c7")));
    assert_eq!(plan.properties["p0"].decode("x"), None);
}

/// Two root conjuncts' `additionalProperties` merge before either is typed,
/// and one of only annotations constrains nothing, as `true` does.
#[test]
fn root_additional_properties_are_typed_as_the_compiler_merges_them() {
    let merged = plan(json!({"type": "object", "allOf": [
        {"additionalProperties": {"maxItems": 3}},
        {"additionalProperties": {"type": ["array", "string"]}}
    ]}))
    .additional
    .expect("the object stays open");
    assert_eq!(merged.decode("hello"), Some(json!("hello")));
    assert_eq!(merged.decode("[1]"), Some(json!([1])));
    assert_eq!(merged.decode("[1,2,3,4]"), Some(json!("[1,2,3,4]")));

    let declared = plan(json!({"allOf": [
        {"properties": {"p": {"minimum": 0}}},
        {"additionalProperties": {}}
    ]}));
    assert_eq!(declared.properties["p"].decode("3"), Some(json!(3)));
    let annotated = plan(json!({"allOf": [
        {"additionalProperties": {"minimum": 0}},
        {"additionalProperties": {"description": "x"}}
    ]}))
    .additional
    .expect("the object stays open");
    assert_eq!(annotated.decode("3"), Some(json!(3)));
    let scalar = plan(json!({"allOf": [
        {"properties": {"p": {"type": ["integer", "array"]}}},
        {"additionalProperties": {"title": "anything"}}
    ]}));
    assert_eq!(scalar.properties["p"].decode("5"), Some(json!(5)));
}

#[test]
fn a_narrowed_arm_the_string_cannot_reach_still_plans() {
    for property_schema in [
        json!({}),
        json!({"description": "free-form"}),
        json!({"type": ["string", "null"]}),
        json!({"type": ["string", "number"]}),
        json!({"type": ["array", "null"], "maxItems": 2}),
        json!({"type": "integer", "maximum": 5}),
        json!({"anyOf": [{"const": "x"}, {"type": "integer", "minimum": 10}]}),
    ] {
        assert!(
            ParameterPlan::from_schema(&closed(property_schema.clone())).is_ok(),
            "{property_schema}"
        );
    }
    assert!(
        ParameterPlan::from_schema(&json!({"type": "object", "additionalProperties": {}})).is_ok()
    );
    // `maxLength` narrows only the string arm, so the null reading stays
    // exact. Whether the bound itself plans is the string surface's call.
    let nullable_bounded = closed(json!({"type": ["string", "null"], "maxLength": 64}));
    assert!(
        !ParameterPlan::from_schema(&nullable_bounded)
            .is_err_and(|error| error.cause == SchemaPlanCause::AmbiguousValue)
    );
}

#[test]
fn root_pattern_properties_are_rejected() {
    for schema in [
        json!({"type": "object", "patternProperties": {"^count$": {"type": "integer"}}}),
        json!({"allOf": [{
            "type": "object",
            "patternProperties": {"^count$": {"type": "integer"}}
        }]}),
        json!({
            "$ref": "#/$defs/args",
            "$defs": {"args": {
                "type": "object",
                "patternProperties": {"^count$": {"type": "integer"}}
            }}
        }),
    ] {
        assert_eq!(
            cause(schema),
            SchemaPlanCause::UnsupportedKeyword("patternProperties")
        );
    }
}

#[test]
fn numbers_larger_than_64_bits_survive_decoding() {
    let integer = property(closed(json!({"type": "integer"})), "value");
    let number = property(closed(json!({"type": "number"})), "value");

    for (plan, raw) in [
        (&integer, "18446744073709551616"),
        (&integer, "-9223372036854775809"),
        (&number, "1e400"),
    ] {
        let value = plan
            .decode(raw)
            .expect("the grammar-admitted number decodes");
        let expected: Value = serde_json::from_str(raw).expect("raw is JSON");
        assert_eq!(value, expected);
    }
}

#[test]
fn integer_values_are_classified_by_numeric_value() {
    let integer = property(closed(json!({"type": "integer"})), "value");
    for (token, expected) in [("1.0", 1), ("1e3", 1000), ("1.5e1", 15)] {
        assert_eq!(integer.decode(token), Some(json!(expected)), "{token}");
    }
    assert_eq!(integer.decode("1.5"), None);
    assert_eq!(integer.decode("1e-1"), None);

    let constant = property(
        closed(serde_json::from_str(r#"{"type":"integer","const":1.0}"#).unwrap()),
        "value",
    );
    assert_eq!(
        constant.decode("1.0"),
        serde_json::from_str("1.0").expect("1.0 is JSON")
    );
    assert_eq!(constant.decode("1"), Some(json!(1)));

    let members = property(
        closed(serde_json::from_str(r#"{"type":"integer","enum":[1e3]}"#).unwrap()),
        "value",
    );
    assert_eq!(
        members.decode("1e3"),
        serde_json::from_str("1e3").expect("1e3 is JSON")
    );
    assert_eq!(members.decode("1000"), Some(json!(1000)));
}

/// A union reads an integral exponent as the integer it names, exactly, at
/// any size an integer type holds: a client parsing `7e17` gets a float.
#[test]
fn a_union_reads_a_large_integral_exponent_as_an_exact_integer() {
    let nullable = property(
        closed(json!({"anyOf": [{"type": "integer"}, {"type": "null"}]})),
        "value",
    );
    assert_eq!(
        nullable.decode("7e17"),
        Some(json!(700_000_000_000_000_000_u64))
    );
    assert_eq!(
        nullable.decode("-12345678901234567e2"),
        Some(json!(-1_234_567_890_123_456_700_i64))
    );
    assert_eq!(nullable.decode("1e3"), Some(json!(1000)));
    assert_eq!(nullable.decode("null"), Some(Value::Null));
}

#[test]
fn any_of_and_one_of_resolve_to_the_same_union() {
    for keyword in ["anyOf", "oneOf"] {
        let plan = property(
            closed(json!({keyword: [{"type": "integer"}, {"type": "null"}]})),
            "value",
        );
        assert_eq!(plan.decode("5"), Some(json!(5)), "{keyword}");
        assert_eq!(plan.decode("null"), Some(Value::Null), "{keyword}");
        assert_eq!(plan.decode("Paris"), None, "{keyword}");
    }
}

#[test]
fn a_union_the_compiler_cannot_separate_still_plans_here() {
    let plan = property(
        closed(json!({"oneOf": [{"type": "object"}, {"type": "object"}]})),
        "value",
    );
    assert_eq!(plan.decode(r#"{"k":1}"#), Some(json!({"k": 1})));
}

#[test]
fn all_of_intersects_its_branches() {
    let plan = property(
        closed(json!({"allOf": [{"type": "number"}, {"type": "integer"}]})),
        "value",
    );
    assert_eq!(plan.decode("5"), Some(json!(5)));
    assert_eq!(plan.decode("1.5"), None);

    assert_eq!(
        cause(closed(
            json!({"allOf": [{"type": "string"}, {"type": "integer"}]})
        )),
        SchemaPlanCause::UnsupportedKeyword("allOf")
    );
}

#[test]
fn constrained_string_unions_are_allowed_when_lexemes_do_not_overlap() {
    let plan = property(
        closed(json!({"anyOf": [{"enum": ["x"]}, {"type": "integer"}]})),
        "value",
    );
    assert_eq!(plan.decode("x"), Some(json!("x")));
    assert_eq!(plan.decode("5"), Some(json!(5)));
}

#[test]
fn a_narrowed_level_one_string_plans_and_reads_back_as_text() {
    // The grammar compiler enforces these against the value itself; the plan only has to
    // read the run back, which it does exactly as it does for any bare string.
    for (keyword, value) in [
        ("pattern", json!("^[a-z]+$")),
        ("format", json!("date-time")),
        ("minLength", json!(1)),
        ("maxLength", json!(80)),
    ] {
        let plan = property(
            json!({
                "type": "object",
                "properties": {"path": {"type": "string", keyword: value}},
                "additionalProperties": false
            }),
            "path",
        );
        assert_eq!(plan.decode("abc"), Some(json!("abc")), "{keyword}");
    }
}

#[test]
fn a_narrowed_string_nested_in_a_container_still_plans() {
    let plan = property(
        json!({
            "type": "object",
            "properties": {
                "paths": {"type": "array", "items": {"type": "string", "maxLength": 8}}
            },
            "additionalProperties": false
        }),
        "paths",
    );
    assert_eq!(plan.decode(r#"["a"]"#), Some(json!(["a"])));
}

#[test]
fn a_root_all_of_folds_every_branch_into_one_object() {
    let plan = plan(json!({
        "type": "object",
        "properties": {"own": {"type": "boolean"}},
        "allOf": [
            {"$ref": "#/definitions/Query"},
            {"type": "object", "properties": {"extra": {"type": "number"}}, "required": ["extra"]}
        ],
        "definitions": {"Query": {
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "required": ["count"]
        }}
    }));
    assert_eq!(plan.properties["own"].decode("true"), Some(json!(true)));
    assert_eq!(plan.properties["count"].decode("7"), Some(json!(7)));
    assert_eq!(plan.properties["extra"].decode("1.5"), Some(json!(1.5)));
    assert_eq!(
        plan.required,
        ["count", "extra"].map(str::to_string).into_iter().collect()
    );
    assert!(plan.additional.is_some());
}

#[test]
fn a_root_all_of_with_a_contradictory_key_is_refused_by_name() {
    let error = ParameterPlan::from_schema(&json!({"allOf": [
        {"type": "object", "properties": {"v": {"type": "integer"}}},
        {"type": "object", "properties": {"v": {"type": "string"}}}
    ]}))
    .expect_err("the branches contradict");
    assert_eq!(error.parameter.as_deref(), Some("v"));
    assert_eq!(error.cause, SchemaPlanCause::UnsupportedKeyword("allOf"));
}

#[test]
fn a_closed_all_of_branch_closes_the_object() {
    let plan = plan(json!({"allOf": [{
        "type": "object",
        "properties": {"count": {"type": "integer"}},
        "additionalProperties": false
    }]}));
    assert_eq!(plan.properties["count"].decode("7"), Some(json!(7)));
    assert!(plan.additional.is_none());
}

#[test]
fn all_of_applies_sibling_additional_rules_to_properties() {
    for branches in [
        json!([
            {"type": "object", "properties": {"a": {"type": "integer"}},
             "additionalProperties": false},
            {"type": "object", "properties": {"b": {"type": "string"}}}
        ]),
        json!([
            {"type": "object", "properties": {"b": {"type": "string"}}},
            {"type": "object", "properties": {"a": {"type": "integer"}},
             "additionalProperties": false}
        ]),
    ] {
        let plan = plan(json!({"allOf": branches}));
        assert!(plan.properties.contains_key("a"));
        assert!(!plan.properties.contains_key("b"));
        assert!(plan.additional.is_none());
    }

    for branches in [
        json!([
            {"type": "object", "additionalProperties": {"type": "integer"}},
            {"type": "object", "properties": {"value": {"type": "number"}}}
        ]),
        json!([
            {"type": "object", "properties": {"value": {"type": "number"}}},
            {"type": "object", "additionalProperties": {"type": "integer"}}
        ]),
    ] {
        let value = property(json!({"allOf": branches}), "value");
        assert_eq!(value.decode("7"), Some(json!(7)));
        assert_eq!(value.decode("1.5"), None);
    }
}

#[test]
fn a_required_property_forbidden_by_an_all_of_branch_is_rejected() {
    let error = ParameterPlan::from_schema(&json!({"allOf": [
        {"type": "object", "properties": {"a": {"type": "integer"}},
         "additionalProperties": false},
        {"type": "object", "properties": {"b": {"type": "string"}},
         "required": ["b"]}
    ]}))
    .expect_err("a required forbidden property makes the schema impossible");
    assert_eq!(error.parameter.as_deref(), Some("b"));
    assert_eq!(error.cause, SchemaPlanCause::UnsupportedKeyword("required"));
}

#[test]
fn a_root_the_plan_cannot_follow_is_refused_by_name() {
    let object = json!({"type": "object", "properties": {"v": {"type": "integer"}}});
    for (schema, keyword) in [
        (json!({"anyOf": [object.clone()]}), "anyOf"),
        (json!({"oneOf": [object.clone()]}), "oneOf"),
        (json!({"allOf": [{"anyOf": [object.clone()]}]}), "anyOf"),
        (json!({"const": {"v": 7}}), "const"),
        (json!({"enum": [{"v": 7}, {"v": 8}]}), "enum"),
        (json!("hello"), "type"),
        (json!(42), "type"),
        (json!([1, 2]), "type"),
        (json!(false), "type"),
        (Value::Null, "type"),
    ] {
        assert_eq!(
            cause(schema.clone()),
            SchemaPlanCause::UnsupportedKeyword(keyword),
            "{schema}"
        );
    }
}

#[test]
fn a_true_root_schema_is_the_open_object() {
    assert_eq!(
        ParameterPlan::from_schema(&json!(true)),
        ParameterPlan::from_schema(&json!({"type": "object"}))
    );
}

#[test]
fn an_all_of_reference_cycle_is_bounded() {
    assert_eq!(
        cause(json!({
            "$ref": "#/$defs/a",
            "$defs": {"a": {"type": "object", "allOf": [{"$ref": "#/$defs/a"}]}}
        })),
        SchemaPlanCause::TooDeep
    );
}

#[test]
fn an_unspellable_required_name_is_refused_by_name() {
    let error = ParameterPlan::from_schema(&json!({
        "type": "object",
        "properties": {"ok": {"type": "string"}},
        "required": ["a\"b"]
    }))
    .expect_err("a name the tag cannot carry is refused");
    assert_eq!(error.parameter.as_deref(), Some("a\"b"));
    assert_eq!(error.cause, SchemaPlanCause::UnspellableKey);
}

#[test]
fn an_unspellable_property_name_is_refused_by_name() {
    let error = ParameterPlan::from_schema(&json!({
        "type": "object",
        "properties": {"a\" | \"b": {"type": "string"}},
        "additionalProperties": false
    }))
    .expect_err("a name the tag cannot carry is refused");
    assert_eq!(error.parameter.as_deref(), Some("a\" | \"b"));
    assert_eq!(error.cause, SchemaPlanCause::UnspellableKey);
    assert!(error.to_string().contains("a\\\" | \\\"b"));
}

fn reference_chain(reference_count: usize) -> Value {
    let definitions = (0..reference_count)
        .map(|index| {
            let schema = if index + 1 == reference_count {
                json!({"type": "integer"})
            } else {
                json!({"$ref": format!("#/$defs/r{}", index + 1)})
            };
            (format!("r{index}"), schema)
        })
        .collect();
    json!({
        "type": "object",
        "properties": {"value": {"$ref": "#/$defs/r0"}},
        "additionalProperties": false,
        "$defs": Value::Object(definitions)
    })
}

#[test]
fn reference_depth_accepts_its_limit_and_rejects_the_next_link() {
    assert!(ParameterPlan::from_schema(&reference_chain(state::MAX_REFERENCE_DEPTH)).is_ok());
    assert_eq!(
        cause(reference_chain(state::MAX_REFERENCE_DEPTH + 1)),
        SchemaPlanCause::TooDeep
    );
}

#[test]
fn active_reference_cycles_are_rejected() {
    assert_eq!(
        cause(json!({
            "type": "object",
            "properties": {"value": {"$ref": "#/$defs/a"}},
            "additionalProperties": false,
            "$defs": {
                "a": {"$ref": "#/$defs/b"},
                "b": {"$ref": "#/$defs/a"}
            }
        })),
        SchemaPlanCause::TooDeep
    );
}

fn schema_with_properties(count: usize) -> Value {
    let properties = (0..count)
        .map(|index| (format!("p{index}"), json!({"type": "integer"})))
        .collect();
    json!({
        "type": "object",
        "properties": Value::Object(properties),
        "additionalProperties": false
    })
}

#[test]
fn a_large_but_legal_tool_schema_plans() {
    let near_limit = (state::MAX_SCHEMA_NODES - 4) / 2;
    assert!(ParameterPlan::from_schema(&schema_with_properties(near_limit)).is_ok());
    assert_eq!(
        cause(schema_with_properties(near_limit + 1)),
        SchemaPlanCause::TooLarge
    );
}

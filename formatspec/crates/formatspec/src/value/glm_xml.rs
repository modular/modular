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

//! Decode GLM XML argument pairs, mirroring `glm5_1_modulev3/tool_parser.py`.
//!
//! A call's arguments are `key-open K key-close value-open V value-close`
//! pairs. String values are emitted bare by the template, every other type
//! as JSON, so a value decodes JSON-first and falls back to the raw text;
//! a payload that decodes to a JSON string keeps its raw bytes, or a
//! length-bounded value padded with spaces (valid content bytes) would
//! drop below its `minLength`. A value the schema types as a string but
//! that decoded to something else is coerced back to its on-wire text —
//! the raw bytes, which a bare value's are — across
//! `allOf`/`anyOf`/`oneOf`/`properties`/`items`/`$ref`, so the
//! round-tripped arguments never contradict the schema the grammar
//! enforced.
//!
//! Hy4's dialect shares the pair framing under `:opensource` markers and
//! types its values in [`super::hy_v4_xml`] instead.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::{DecodedArgs, hy_v4_xml};
use crate::spec::GlmXmlDialect;

const EMPTY_OBJECT: &str = "{}";

/// The `\s*` the parity parser allows between a key close and a value open.
/// Python's `\s` over `str` is Unicode-aware; so is [`char::is_whitespace`].
fn is_ws(c: char) -> bool {
    c.is_whitespace()
}

/// Decodes one call's pair body into a JSON object, coercing values toward the
/// tool's `parameters` schema when `schema` is given (the tool's own
/// `parameters` object, or `None` for a tool that declared none).
pub(crate) fn decode_glm_xml(
    body: &str,
    schema: Option<&Value>,
    dialect: GlmXmlDialect,
) -> DecodedArgs {
    let [key_open, ..] = dialect.tags();
    let mut values = Map::new();
    let mut partial = false;
    let mut rest = body;
    let index = schema
        .filter(|_| dialect == GlmXmlDialect::Glm)
        .map(ref_index);
    while let Some(open_at) = rest.find(key_open) {
        let after_key = &rest[open_at + key_open.len()..];
        match split_pair(after_key, dialect) {
            Some((key, value, consumed)) => {
                match dialect {
                    // An empty key binds nothing; the pairs around it are
                    // still what the model meant.
                    GlmXmlDialect::Glm => {
                        let key = key.trim();
                        if !key.is_empty() {
                            let value = decode_value(value, schema, key, index.as_ref());
                            values.insert(key.to_string(), value);
                        }
                    }
                    // vLLM's `hy_v4` reads the key as the exact property
                    // name, whitespace included.
                    GlmXmlDialect::HyV4 => {
                        values.insert(key.to_string(), hy_v4_xml::type_value(value, schema, key));
                    }
                }
                rest = &after_key[consumed..];
            }
            // The pair never completed. `finditer` would skip forward, but any
            // later `key-open` in a truncated value's text is part of that
            // value, so the pair is what a cut stream left behind and the call
            // is partial rather than silently short one argument.
            None => {
                partial = true;
                break;
            }
        }
    }
    let coerced = match (schema, index.as_ref()) {
        (Some(schema), Some(index)) if !values.is_empty() => {
            coerce_to_schema(Value::Object(values), schema, index, None)
        }
        _ => Value::Object(values),
    };
    DecodedArgs {
        json: serde_json::to_string(&coerced).unwrap_or_else(|_| EMPTY_OBJECT.to_string()),
        partial,
    }
}

/// One `K key-close \s* value-open V value-close` at the head of `text`,
/// returning the key text, the raw value text, and how much of `text` the
/// pair consumed. Non-greedy: the value ends at its *first* value close,
/// as the parity parser's regex does.
fn split_pair(text: &str, dialect: GlmXmlDialect) -> Option<(&str, &str, usize)> {
    let [_, key_close, value_open, value_close] = dialect.tags();
    let key_end = text.find(key_close)?;
    let after_close = &text[key_end + key_close.len()..];
    let ws_len = after_close.len() - after_close.trim_start_matches(is_ws).len();
    let value_start = key_end + key_close.len() + ws_len;
    let value_body = text.get(value_start..)?.strip_prefix(value_open)?;
    let value_end = value_body.find(value_close)?;
    let consumed = value_start + value_open.len() + value_end + value_close.len();
    let key = &text[..key_end];
    let value = &value_body[..value_end];
    Some((key, value, consumed))
}

/// A value the template emits bare for strings and as JSON for everything
/// else: JSON-first, raw text as the fallback, and the *raw* payload kept
/// when it decodes to a string. The coercion runs with the raw text in
/// scope, so a value coerced back to a string keeps the bytes the model
/// wrote rather than a re-serialization of what they decoded to.
pub(crate) fn decode_value(
    raw: &str,
    schema: Option<&Value>,
    key: &str,
    index: Option<&BTreeMap<String, Value>>,
) -> Value {
    if raw.is_empty() {
        return Value::String(String::new());
    }
    let decoded = match serde_json::from_str::<Value>(raw) {
        Ok(Value::String(_)) => Value::String(raw.to_string()),
        Ok(other) => other,
        Err(_) => Value::String(raw.to_string()),
    };
    match (schema.and_then(|s| property_schema(s, key)), index) {
        (Some(schema), Some(index)) => coerce_to_schema(decoded, schema, index, Some(raw)),
        _ => decoded,
    }
}

/// The JSON Schema primitive a decoded value is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum JsonType {
    Boolean,
    Integer,
    Number,
    String,
    Null,
    Array,
    Object,
}

fn json_type(value: &Value) -> JsonType {
    match value {
        Value::Bool(_) => JsonType::Boolean,
        Value::Number(number) if number_is_integer(number) => JsonType::Integer,
        Value::Number(_) => JsonType::Number,
        Value::String(_) => JsonType::String,
        Value::Null => JsonType::Null,
        Value::Array(_) => JsonType::Array,
        Value::Object(_) => JsonType::Object,
    }
}

/// An integer literal as the grammar writes one: no fraction or exponent, so
/// `2.0` is a number, as Python's `json.loads` reads it.
fn number_is_integer(number: &serde_json::Number) -> bool {
    !number.to_string().contains(['.', 'e', 'E'])
}

/// The schema's `properties` entry for `key`, or its `additionalProperties`
/// one. The parity parser resolves the property through the schema tree the
/// same way before coercing.
pub(crate) fn property_schema<'a>(schema: &'a Value, key: &str) -> Option<&'a Value> {
    schema
        .pointer("/properties")
        .and_then(|p| p.get(key))
        .or_else(|| schema.get("additionalProperties").filter(|v| v.is_object()))
}

/// The types a schema declares: by `type`, by its `const`, by its `enum`, or
/// by the string-only facets a string-less schema still constrains a string
/// with. A schema that declares nothing admits everything.
pub(crate) fn schema_types(schema: &Value) -> Vec<JsonType> {
    match schema.get("type") {
        Some(Value::String(one)) => name_type(one).into_iter().collect(),
        Some(Value::Array(many)) => many
            .iter()
            .filter_map(|t| t.as_str().and_then(name_type))
            .collect(),
        Some(other) => vec![json_type(other)],
        None => {
            if let Some(constant) = schema.get("const") {
                return vec![json_type(constant)];
            }
            if let Some(values) = schema
                .get("enum")
                .and_then(Value::as_array)
                .filter(|values| !values.is_empty())
            {
                return values.iter().map(json_type).collect();
            }
            if ["minLength", "maxLength", "pattern", "format"]
                .iter()
                .any(|k| schema.get(*k).is_some())
            {
                return vec![JsonType::String];
            }
            Vec::new()
        }
    }
}

fn name_type(name: &str) -> Option<JsonType> {
    match name {
        "boolean" => Some(JsonType::Boolean),
        "integer" => Some(JsonType::Integer),
        "number" => Some(JsonType::Number),
        "string" => Some(JsonType::String),
        "null" => Some(JsonType::Null),
        "array" => Some(JsonType::Array),
        "object" => Some(JsonType::Object),
        _ => None,
    }
}

/// An integer also satisfies a `number` type.
fn value_matches(value: &Value, types: &[JsonType]) -> bool {
    let t = json_type(value);
    types.contains(&t) || (t == JsonType::Integer && types.contains(&JsonType::Number))
}

/// The on-wire bare-string form of a decoded value: the raw text when this
/// layer has it, else the value re-serialized.
fn as_string(value: &Value, raw: Option<&str>) -> Value {
    Value::String(match (raw, value) {
        (Some(raw), _) => raw.to_string(),
        (None, Value::String(s)) => s.clone(),
        (None, other) => other.to_string(),
    })
}

/// A schema's referenceable subschemas, for local `$ref` resolution: the
/// `#/$defs` and `#/definitions` pointers, plus `$id`-anchored nodes by full
/// id, URI path and filename, so draft-7 base-URI refs resolve without a full
/// resolver.
pub(crate) fn ref_index(schema: &Value) -> BTreeMap<String, Value> {
    let mut index = BTreeMap::new();
    for defs in ["$defs", "definitions"] {
        if let Some(map) = schema.get(defs).and_then(Value::as_object) {
            for (name, sub) in map {
                index.insert(format!("#/{defs}/{name}"), sub.clone());
            }
        }
    }
    fn walk(node: &Value, index: &mut BTreeMap<String, Value>) {
        match node {
            Value::Array(items) => items.iter().for_each(|item| walk(item, index)),
            Value::Object(map) => {
                if let Some(Value::String(id)) = map.get("$id") {
                    index.entry(id.to_string()).or_insert_with(|| node.clone());
                    if let Some(path) = id.split_once("://").map(|(_, p)| p) {
                        if let Some((_, tail)) = path.split_once('/') {
                            index
                                .entry(format!("/{tail}"))
                                .or_insert_with(|| node.clone());
                        }
                        index
                            .entry(
                                id.trim_end_matches('/')
                                    .rsplit('/')
                                    .next()
                                    .unwrap_or(id)
                                    .to_string(),
                            )
                            .or_insert_with(|| node.clone());
                    }
                }
                map.values().for_each(|sub| walk(sub, index));
            }
            _ => {}
        }
    }
    walk(schema, &mut index);
    index
}

/// Follow a local `$ref` chain through a precomputed [`ref_index`].
pub(crate) fn resolve_ref<'a>(schema: &'a Value, index: &'a BTreeMap<String, Value>) -> &'a Value {
    let mut current = schema;
    let mut seen = 0usize;
    while let Some(reference) = current.get("$ref").and_then(Value::as_str) {
        if seen == MAX_REF_HOPS {
            break;
        }
        seen += 1;
        let target = index
            .get(reference)
            .or_else(|| {
                (!reference.starts_with('#'))
                    .then(|| index.get(reference.trim_start_matches('/').rsplit('/').next()?))
                    .flatten()
            })
            .filter(|t| !std::ptr::eq(*t, current));
        match target {
            Some(next) if next.get("$ref").is_none() => return next,
            Some(next) => current = next,
            None => break,
        }
    }
    current
}

const MAX_REF_HOPS: usize = 16;

/// Coerce a decoded value back toward the type its schema declares, the
/// parity parser's `_coerce_to_schema`: `allOf` in order, then the
/// string-vs-declared check, then `anyOf`/`oneOf` branch selection (by
/// declared type, by required keys, by touched properties), then
/// `properties`/`items` recursion. `raw` is the value's own on-wire text
/// while it holds the whole value — a top-level pair's, or what an `allOf`
/// or union member still coerces — and `None` inside a container's members,
/// which are JSON the model quoted itself.
fn coerce_to_schema(
    value: Value,
    schema: &Value,
    index: &BTreeMap<String, Value>,
    raw: Option<&str>,
) -> Value {
    let schema = resolve_ref(schema, index);
    let mut value = value;
    if let Some(all_of) = schema
        .get("allOf")
        .and_then(Value::as_array)
        .filter(|all_of| !all_of.is_empty())
    {
        for sub in all_of {
            value = coerce_to_schema(value, sub, index, raw);
        }
    }
    let types = schema_types(schema);
    // The schema admits a string here and the value decoded to another type:
    // the grammar only produced a bare string, so treat it as that string.
    if types.contains(&JsonType::String) && !value_matches(&value, &types) {
        return as_string(&value, raw);
    }
    for key in ["anyOf", "oneOf"] {
        let Some(branches) = schema.get(key).and_then(Value::as_array) else {
            continue;
        };
        if branches.is_empty() {
            continue;
        }
        let resolved: Vec<&Value> = branches.iter().map(|b| resolve_ref(b, index)).collect();
        for branch in &resolved {
            let branch_types = schema_types(branch);
            if !branch_types.is_empty() && value_matches(&value, &branch_types) {
                return coerce_to_schema(value, branch, index, raw);
            }
        }
        // Object branches usually omit `"type": "object"` and only declare
        // `properties`/`required`, so the type check above cannot pick one:
        // take the branch whose required keys all appear, else one whose
        // properties the value touches.
        if let Value::Object(map) = &value {
            for branch in &resolved {
                if branch
                    .get("required")
                    .and_then(Value::as_array)
                    .is_some_and(|required| {
                        !required.is_empty()
                            && required
                                .iter()
                                .all(|k| k.as_str().is_some_and(|k| map.contains_key(k)))
                    })
                {
                    return coerce_to_schema(value, branch, index, raw);
                }
            }
            for branch in &resolved {
                if branch
                    .get("properties")
                    .and_then(Value::as_object)
                    .is_some_and(|props| props.keys().any(|k| map.contains_key(k)))
                {
                    return coerce_to_schema(value, branch, index, raw);
                }
            }
        }
        let allows_string = resolved
            .iter()
            .any(|b| schema_types(b).contains(&JsonType::String));
        if allows_string && !value.is_string() {
            return as_string(&value, raw);
        }
        return value;
    }
    match &value {
        Value::Object(map) => {
            let Some(props) = schema.get("properties").and_then(Value::as_object) else {
                return value;
            };
            Value::Object(
                map.iter()
                    .map(|(k, v)| {
                        let coerced = match props.get(k) {
                            Some(sub) => coerce_to_schema(v.clone(), sub, index, None),
                            None => v.clone(),
                        };
                        (k.clone(), coerced)
                    })
                    .collect(),
            )
        }
        Value::Array(items) => match schema.get("items").filter(|i| i.is_object()) {
            Some(item) => Value::Array(
                items
                    .iter()
                    .map(|v| coerce_to_schema(v.clone(), item, index, None))
                    .collect(),
            ),
            None => value,
        },
        _ => value,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const KEY_OPEN: &str = "<arg_key>";
    const KEY_CLOSE: &str = "</arg_key>";
    const VALUE_OPEN: &str = "<arg_value>";
    const VALUE_CLOSE: &str = "</arg_value>";

    /// `k v` stands for one `key-open k key-close value-open v value-close`
    /// pair, so a body reads the way the model writes it.
    fn pair(k: &str, v: &str) -> String {
        format!("{KEY_OPEN}{k}{KEY_CLOSE}{VALUE_OPEN}{v}{VALUE_CLOSE}")
    }

    fn decode(body: &str, schema: Option<&Value>) -> Value {
        let decoded = decode_glm_xml(body, schema, GlmXmlDialect::Glm);
        assert!(!decoded.partial, "{body}: {decoded:?}");
        serde_json::from_str(&decoded.json).expect("decoded args are JSON")
    }

    fn partial(body: &str, schema: Option<&Value>) -> Value {
        let decoded = decode_glm_xml(body, schema, GlmXmlDialect::Glm);
        assert!(decoded.partial, "{body}: {decoded:?}");
        serde_json::from_str(&decoded.json).expect("decoded args are JSON")
    }

    /// Strings arrive bare; every other type arrives as JSON, and a payload
    /// that decodes to a string keeps its raw bytes.
    #[test]
    fn values_decode_json_first_and_keep_raw_strings() {
        let args = decode(
            &format!(
                "{}{}{}",
                pair("loc", "Paris"),
                pair("n", "5"),
                format_args!("{}{}", pair("ok", "true"), pair("quoted", "\"b\""))
            ),
            None,
        );
        assert_eq!(
            args,
            json!({"loc": "Paris", "n": 5, "ok": true, "quoted": "\"b\""})
        );
    }

    /// A schema-typed string field that decoded to a number, boolean or
    /// container comes back as its on-wire string.
    #[test]
    fn a_string_typed_field_is_coerced_back_to_its_wire_form() {
        let schema = json!({
            "type": "object",
            "properties": {
                "v": {"type": "string"},
                "w": {"type": "integer"},
            }
        });
        let args = decode(
            &format!("{}{}", pair("v", "123"), pair("w", "5")),
            Some(&schema),
        );
        assert_eq!(args, json!({"v": "123", "w": 5}));
    }

    /// A string `const` pins the type the way `type` does, so a bare `2.0`
    /// under it is not reported as the number the raw text decodes to.
    #[test]
    fn a_const_pins_the_value_type() {
        let schema = json!({
            "type": "object",
            "properties": {"version": {"const": "2.0"}}
        });
        let args = decode(&pair("version", "2.0"), Some(&schema));
        assert_eq!(args, json!({"version": "2.0"}));

        let enum_schema = json!({
            "type": "object",
            "properties": {"unit": {"enum": ["celsius", "1.5"]}}
        });
        let args = decode(&pair("unit", "1.5"), Some(&enum_schema));
        assert_eq!(args, json!({"unit": "1.5"}));
    }

    /// `anyOf` and `oneOf` branches are selected by declared type first,
    /// then by required keys, then by touched properties, and nested
    /// properties recurse.
    #[test]
    fn unions_select_their_branch_and_nest() {
        let schema = json!({
            "type": "object",
            "properties": {
                "v": {"anyOf": [{"type": "string"}, {"type": "integer"}]},
                "o": {"oneOf": [
                    {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]},
                    {"type": "object"}
                ]}
            }
        });
        let args = decode(
            &format!("{}{}", pair("v", "123"), pair("o", "{\"a\": 12}")),
            Some(&schema),
        );
        assert_eq!(args, json!({"v": 123, "o": {"a": "12"}}));
    }

    /// A `$ref` resolves locally, including through `$defs`.
    #[test]
    fn refs_resolve_through_defs() {
        let schema = json!({
            "type": "object",
            "$defs": {"s": {"type": "string"}},
            "properties": {"v": {"$ref": "#/$defs/s"}}
        });
        let args = decode(&pair("v", "123"), Some(&schema));
        assert_eq!(args, json!({"v": "123"}));
    }

    /// An empty key binds nothing; the pairs around it survive. An empty
    /// body is an empty object, and a truncated final pair marks the call
    /// partial and is dropped.
    #[test]
    fn empty_keys_are_skipped_and_truncation_is_partial() {
        assert_eq!(decode(&pair("", "x"), None), json!({}));
        assert_eq!(decode("", None), json!({}));
        assert_eq!(
            partial(
                &format!(
                    "{}{}",
                    pair("a", "1"),
                    format_args!("{KEY_OPEN}b{KEY_CLOSE}{VALUE_OPEN}2")
                ),
                None
            ),
            json!({"a": 1})
        );
    }

    /// A later pair with the same key wins, as the parity parser's dict
    /// assignment does.
    #[test]
    fn a_repeated_key_takes_the_later_value() {
        let args = decode(&format!("{}{}", pair("a", "1"), pair("a", "2")), None);
        assert_eq!(args, json!({"a": 2}));
    }

    /// The parity parser's regex allows `\s*` between a key close and a value
    /// open, so the template's seamless spelling is not the only one that
    /// decodes.
    #[test]
    fn whitespace_between_the_markers_of_a_pair_still_decodes() {
        let spaced = format!("{KEY_OPEN}city{KEY_CLOSE}  {VALUE_OPEN}Paris{VALUE_CLOSE}");
        assert_eq!(decode(&spaced, None), json!({"city": "Paris"}));
    }

    /// A string the schema asks for is the bytes the model wrote, not a
    /// re-serialization of what they decoded to: a pretty-printed JSON file
    /// keeps its layout, and a space-padded value keeps its padding.
    #[test]
    fn a_coerced_string_keeps_the_bytes_the_model_wrote() {
        let schema = json!({
            "type": "object",
            "properties": {"content": {"type": "string"}, "padded": {"type": "string"}}
        });
        let pretty = "{\n  \"name\": \"demo\",\n  \"version\": \"1.0.0\"\n}\n";
        let args = decode(
            &format!("{}{}", pair("content", pretty), pair("padded", " 5 ")),
            Some(&schema),
        );
        assert_eq!(args["content"], pretty, "the layout survives");
        assert_eq!(args["padded"], " 5 ", "the padding survives");
    }

    /// A union with a string branch coerces through the raw text too: a list
    /// the schema could take as a string keeps its spacing.
    #[test]
    fn a_union_s_string_branch_keeps_the_raw_text() {
        let schema = json!({
            "type": "object",
            "properties": {"v": {"anyOf": [{"type": "string"}, {"type": "integer"}]}}
        });
        let args = decode(&pair("v", "[1, 2]"), Some(&schema));
        assert_eq!(args["v"], "[1, 2]");
    }

    /// `allOf` coerces through its members and then the schema's own checks
    /// still run, the parity parser's way: a `$ref` target that types a string
    /// beside an `allOf` still coerces a bare number back to its text.
    #[test]
    fn all_of_continues_into_the_schema_s_own_checks() {
        let schema = json!({
            "type": "object",
            "$defs": {"s": {"type": "string", "allOf": [{"description": "d"}]}},
            "properties": {"v": {"$ref": "#/$defs/s"}}
        });
        let args = decode(&pair("v", "123"), Some(&schema));
        assert_eq!(args["v"], "123", "the target's own type still coerces");
    }

    /// `2.0` and `1e2` are numbers, not integers: the grammar's integer rule
    /// never emits them, so a bare one under a string-or-integer schema is
    /// the string, as Python's `json.loads` reads it.
    #[test]
    fn a_fractional_literal_is_a_number_not_an_integer() {
        let schema = json!({
            "type": "object",
            "properties": {"a": {"type": ["integer", "string"]}, "b": {"type": ["integer", "string"]}}
        });
        let args = decode(
            &format!("{}{}", pair("a", "2.0"), pair("b", "1e2")),
            Some(&schema),
        );
        assert_eq!(args, json!({"a": "2.0", "b": "1e2"}));
        let integral = decode(&pair("a", "2"), Some(&schema));
        assert_eq!(integral["a"], 2, "an integer literal stays a number");
    }

    /// A base-URI relative `$ref` resolves through its trailing path
    /// segment, and a `#`-rooted pointer that misses does not retry against
    /// `$id` file names, as the parity parser does.
    #[test]
    fn only_a_relative_ref_retries_by_trailing_segment() {
        let schema = json!({
            "type": "object",
            "$defs": {
                "s": {
                    "$id": "https://example.com/schemas/name",
                    "type": "string"
                }
            },
            "properties": {
                "rel": {"$ref": "schemas/name"},
                "miss": {"$ref": "#/defs/s"}
            }
        });
        let args = decode(
            &format!("{}{}", pair("rel", "123"), pair("miss", "456")),
            Some(&schema),
        );
        assert_eq!(args["rel"], "123", "the relative ref resolves by filename");
        assert_eq!(
            args["miss"], 456,
            "a #/ pointer that misses does not retry by filename"
        );
    }
}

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

//! Types a Hy4 `glm_xml` value by its parameter's schema, mirroring MAX
//! Serve's `hy_v4` `_coerce`, so it keeps its own schema helpers rather than
//! GLM's, whose null and alias rules differ. One step is left out: a value no
//! reading fits and JSON cannot decode is not tried as a Python literal
//! (`ast.literal_eval`), so `{'a': 1}` stays text.
//! vLLM's `hy_v4` at 7bce843 adds two rules kept here: `null` is null where
//! the schema admits it, and a `$ref` may be `#`, an escaped pointer or an
//! `#anchor`, followed at most three hops.
//!
//! The template writes string values bare and every other value as JSON, so a
//! value has no type of its own: the first reading the schema admits wins, and
//! a value with no schema stays text. Unlike GLM's JSON-first reading, `5` for
//! a parameter the tool does not declare is the string `"5"`.

use std::collections::BTreeSet;

use serde_json::{Map, Value};

/// The value of argument `key` from its `raw` text, typed by `schema`, the
/// tool's `parameters` object, or `None` for a tool the request did not
/// declare.
pub(crate) fn type_value(raw: &str, schema: Option<&Value>, key: &str) -> Value {
    let Some(root) = schema else {
        return Value::String(raw.to_string());
    };
    let empty = Value::Object(Map::new());
    let property = root
        .get("properties")
        .and_then(|properties| properties.get(key))
        .or_else(|| {
            root.get("additionalProperties")
                .filter(|extra| extra.is_object() || extra.is_boolean())
        })
        .unwrap_or(&empty);
    parse_value(raw, property, root)
}

/// The first reading of `raw` the schema admits; text when none does and the
/// schema admits a string, else whatever `raw` decodes to as JSON.
fn parse_value(raw: &str, schema: &Value, root: &Value) -> Value {
    // vLLM's `hy_v4` reads `null` as null wherever the schema admits it.
    if raw == "null" && allows_null(schema, root, &mut Vec::new()) {
        return Value::Null;
    }
    let types = schema_types(schema, root, &mut Vec::new());
    if let Some(value) = readings(raw, &types)
        .into_iter()
        .find(|value| admits(value, schema, root, &mut Vec::new()))
    {
        return value;
    }
    if types.contains("string") {
        return Value::String(raw.to_string());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

/// vLLM's `hy_v4` follows at most this many `$ref`s from a property, and
/// looks for an `$anchor` at most this deep.
const MAX_REF_HOPS: usize = 3;
const MAX_ANCHOR_DEPTH: usize = 8;

/// `%XX` escapes decoded, as Python's `urllib.parse.unquote` does.
fn unquote(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = bytes
            .get(i + 1..i + 3)
            .filter(|h| h.iter().all(u8::is_ascii_hexdigit))
            .and_then(|h| std::str::from_utf8(h).ok())
            .and_then(|h| u8::from_str_radix(h, 16).ok());
        match (bytes[i], hex) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    // As Python's unquote does, invalid UTF-8 becomes U+FFFD.
    String::from_utf8_lossy(&out).into_owned()
}

/// The node in `root` whose `$anchor` is `anchor`.
fn find_anchor<'a>(root: &'a Value, anchor: &str) -> Option<&'a Value> {
    let mut stack = vec![(root, 0)];
    while let Some((node, depth)) = stack.pop() {
        if depth > MAX_ANCHOR_DEPTH {
            continue;
        }
        match node {
            Value::Object(fields)
                if fields.get("$anchor").and_then(Value::as_str) == Some(anchor) =>
            {
                return Some(node);
            }
            Value::Object(fields) => stack.extend(fields.values().map(|v| (v, depth + 1))),
            Value::Array(items) => stack.extend(items.iter().map(|v| (v, depth + 1))),
            _ => {}
        }
    }
    None
}

/// A same-document `$ref` resolved in `root`: `#`, a `#/...` pointer, or an
/// `#anchor`. Another document is never fetched.
fn resolve<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    let fragment = reference.strip_prefix('#')?;
    let node = match fragment.strip_prefix('/') {
        Some(path) => {
            let mut node = root;
            for part in path.split('/') {
                let part = unquote(part).replace("~1", "/").replace("~0", "~");
                node = match node {
                    Value::Array(items) => items.get(part.parse::<usize>().ok()?)?,
                    _ => node.get(part)?,
                };
            }
            node
        }
        None if fragment.is_empty() => root,
        None => find_anchor(root, &unquote(fragment))?,
    };
    (node.is_object() || node.is_boolean()).then_some(node)
}

/// The `$ref` of `schema` resolved, once per path and at most
/// [`MAX_REF_HOPS`] deep: a cycle or a longer chain reads as no ref.
fn follow<'a>(schema: &Value, root: &'a Value, seen: &mut Vec<String>) -> Option<&'a Value> {
    let reference = schema.get("$ref")?.as_str()?;
    if seen.len() >= MAX_REF_HOPS || seen.iter().any(|s| s == reference) {
        return None;
    }
    let target = resolve(reference, root)?;
    seen.push(reference.to_string());
    Some(target)
}

fn normalize_type(raw: &str) -> String {
    let alias = match raw {
        "str" | "text" | "varchar" | "char" | "enum" => "string",
        "bool" | "binary" => "boolean",
        "int" => "integer",
        "float" | "double" => "number",
        "list" => "array",
        "dict" | "map" => "object",
        _ => {
            let lower = raw.to_lowercase();
            if ["int", "uint", "long", "short", "unsigned"]
                .iter()
                .any(|p| lower.starts_with(p))
            {
                "integer"
            } else if ["num", "float"].iter().any(|p| lower.starts_with(p)) {
                "number"
            } else {
                raw
            }
        }
    };
    alias.to_string()
}

fn declared_types(declared: &Value) -> BTreeSet<String> {
    match declared {
        Value::Array(names) => names
            .iter()
            .filter_map(Value::as_str)
            .map(normalize_type)
            .collect(),
        Value::String(name) => BTreeSet::from([normalize_type(name)]),
        _ => BTreeSet::new(),
    }
}

/// The JSON type name a value has, as Python's `type` maps it.
fn literal_type(value: &Value) -> &'static str {
    match value {
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Null => "null",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn literals(schema: &Value) -> Option<Vec<&Value>> {
    match (schema.get("enum"), schema.get("const")) {
        (Some(Value::Array(values)), _) => Some(values.iter().collect()),
        (Some(other), _) => Some(vec![other]),
        (None, Some(constant)) => Some(vec![constant]),
        (None, None) => None,
    }
}

/// The JSON types a parameter schema admits. A declared `null` is dropped
/// (`parse_value` reads `null` first); a schema that types nothing admits a
/// string.
fn schema_types(schema: &Value, root: &Value, seen: &mut Vec<String>) -> BTreeSet<String> {
    if !schema.is_object() {
        return BTreeSet::from(["string".to_string()]);
    }
    if let Some(target) = follow(schema, root, seen) {
        return schema_types(target, root, seen);
    }
    if let Some(declared) = schema.get("type") {
        let mut types = declared_types(declared);
        types.remove("null");
        return types;
    }
    if let Some(values) = literals(schema) {
        return values
            .into_iter()
            .map(|v| literal_type(v).to_string())
            .collect();
    }
    if let Some(options) = any_of(schema) {
        return options
            .iter()
            .flat_map(|option| schema_types(option, root, &mut seen.clone()))
            .collect();
    }
    BTreeSet::from(["string".to_string()])
}

/// Whether the schema, or a branch of it, declares the `null` type.
fn allows_null(schema: &Value, root: &Value, seen: &mut Vec<String>) -> bool {
    if let Some(target) = follow(schema, root, seen) {
        return allows_null(target, root, seen);
    }
    if let Some(declared) = schema.get("type") {
        return declared_types(declared).contains("null");
    }
    any_of(schema).is_some_and(|options| {
        options
            .iter()
            .any(|option| allows_null(option, root, &mut seen.clone()))
    })
}

/// `anyOf`, else `oneOf`, when it lists anything.
fn any_of(schema: &Value) -> Option<&Vec<Value>> {
    ["anyOf", "oneOf"].iter().find_map(|key| {
        schema
            .get(*key)
            .and_then(Value::as_array)
            .filter(|options| !options.is_empty())
    })
}

/// Python's `==` between JSON values: numbers by value, a bool never a number.
fn same(a: &Value, b: &Value) -> bool {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) => x.as_f64() == y.as_f64(),
        (Value::Array(x), Value::Array(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(a, b)| same(a, b))
        }
        (Value::Object(x), Value::Object(y)) => {
            x.len() == y.len() && x.iter().all(|(k, a)| y.get(k).is_some_and(|b| same(a, b)))
        }
        _ => a == b,
    }
}

/// Whether `schema` admits `value`: its type, its `enum`/`const` literals,
/// following `$ref` and each `anyOf`/`oneOf` branch.
fn admits(value: &Value, schema: &Value, root: &Value, seen: &mut Vec<String>) -> bool {
    if !schema.is_object() {
        return schema.as_bool().unwrap_or(false);
    }
    if let Some(target) = follow(schema, root, seen) {
        return admits(value, target, root, seen);
    }
    let typed = schema.get("type");
    if let Some(declared) = typed {
        let types = declared_types(declared);
        let kind = literal_type(value);
        if !types.contains(kind) && !(kind == "integer" && types.contains("number")) {
            return false;
        }
    }
    if let Some(values) = literals(schema) {
        return values.into_iter().any(|literal| same(value, literal));
    }
    if typed.is_some() {
        return true;
    }
    match any_of(schema) {
        Some(options) => options
            .iter()
            .any(|option| admits(value, option, root, &mut seen.clone())),
        None => true,
    }
}

fn parse_int(raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    trimmed
        .parse::<i64>()
        .map(Value::from)
        .or_else(|_| trimmed.parse::<u64>().map(Value::from))
        .ok()
}

/// Python's `float` for text with a `.`, `e` or `E`, else its `int`.
fn parse_number(raw: &str) -> Option<Value> {
    if raw.contains(['.', 'e', 'E']) {
        let number = raw.trim().parse::<f64>().ok()?;
        serde_json::Number::from_f64(number).map(Value::Number)
    } else {
        parse_int(raw)
    }
}

/// The readings of a bare value that `types` admit, best first.
fn readings(raw: &str, types: &BTreeSet<String>) -> Vec<Value> {
    let mut out = Vec::new();
    let lower = raw.to_lowercase();
    if types.contains("boolean") && (lower == "true" || lower == "false") {
        out.push(Value::Bool(lower == "true"));
    }
    if types.contains("integer") {
        out.extend(parse_int(raw));
    }
    if types.contains("number") {
        out.extend(parse_number(raw));
    }
    let scalar = ["string", "boolean", "integer", "number"];
    if types.iter().any(|t| !scalar.contains(&t.as_str()))
        && let Ok(value) = serde_json::from_str::<Value>(raw)
    {
        let kind = literal_type(&value);
        if types.contains(kind) || (kind == "integer" && types.contains("number")) {
            out.push(value);
        }
    }
    if types.contains("string") {
        out.push(Value::String(raw.to_string()));
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn typed(raw: &str, schema: &Value, key: &str) -> Value {
        type_value(raw, Some(schema), key)
    }

    /// Cases from `test_tool_call_grammar.py`'s
    /// `test_every_value_kind_accepted_and_typed` and the module's docstring.
    #[test]
    fn values_take_the_type_their_schema_declares() {
        let schema = json!({"type": "object", "properties": {
            "s": {"type": "string"},
            "i": {"type": "integer"},
            "n": {"type": "number"},
            "b": {"type": "boolean"},
            "a": {"type": "array", "items": {"type": "integer"}},
            "o": {"type": "object"},
            "z": {"type": "null"},
            "e": {"enum": ["x", 2]},
            "c": {"const": 1.5},
            "u": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
        }});
        assert_eq!(typed("5", &schema, "s"), json!("5"));
        assert_eq!(typed("5", &schema, "i"), json!(5));
        assert_eq!(typed("2.5", &schema, "n"), json!(2.5));
        assert_eq!(typed("3", &schema, "n"), json!(3));
        assert_eq!(typed("True", &schema, "b"), json!(true));
        assert_eq!(typed("[1, 2]", &schema, "a"), json!([1, 2]));
        assert_eq!(typed("{\"k\": 1}", &schema, "o"), json!({"k": 1}));
        assert_eq!(typed("null", &schema, "z"), Value::Null);
        assert_eq!(typed("2", &schema, "e"), json!(2));
        assert_eq!(typed("x", &schema, "e"), json!("x"));
        assert_eq!(typed("1.5", &schema, "c"), json!(1.5));
        assert_eq!(typed("7", &schema, "u"), json!(7));
        assert_eq!(typed("seven", &schema, "u"), json!("seven"));
    }

    /// Without a schema every value stays text, unlike GLM's JSON-first read.
    #[test]
    fn a_value_without_a_schema_stays_text() {
        assert_eq!(type_value("5", None, "k"), json!("5"));
        let schema = json!({"type": "object", "properties": {}});
        assert_eq!(typed("true", &schema, "undeclared"), json!("true"));
    }

    /// An undeclared key follows `additionalProperties`
    /// (`test_undeclared_argument_follows_additional_properties`).
    #[test]
    fn an_undeclared_key_follows_additional_properties() {
        let schema = json!({"type": "object", "additionalProperties": {"type": "integer"}});
        assert_eq!(typed("4", &schema, "extra"), json!(4));
    }

    /// A local `$ref` resolves against the `parameters` schema, and a cyclic
    /// one reads as a string.
    #[test]
    fn a_local_ref_types_the_value() {
        let schema = json!({
            "type": "object",
            "properties": {"s": {"$ref": "#/$defs/S"}, "loop": {"$ref": "#/$defs/L"}},
            "$defs": {
                "S": {"type": "object", "properties": {"on": {"type": "boolean"}}},
                "L": {"$ref": "#/$defs/L"},
            },
        });
        assert_eq!(typed("{\"on\": true}", &schema, "s"), json!({"on": true}));
        assert_eq!(typed("1", &schema, "loop"), json!("1"));
    }

    /// A value no reading fits keeps its text when a string is admitted, and
    /// decodes as JSON when it is not: a wrong type beats a lost argument.
    #[test]
    fn a_value_no_reading_fits_is_kept() {
        let schema = json!({"type": "object", "properties": {
            "i": {"type": "integer"},
            "e": {"enum": [1, 2]},
        }});
        assert_eq!(typed("five", &schema, "i"), json!("five"));
        assert_eq!(typed("3", &schema, "e"), json!(3));
        assert_eq!(typed("2.0", &schema, "e"), json!(2.0));
    }
}

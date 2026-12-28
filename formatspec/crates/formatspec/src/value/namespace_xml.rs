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

//! Decode a namespace-XML invoke body into a JSON object.
//!
//! Tags carry a namespace prefix: `NS<key>VALUE NS</key>`. Objects use member
//! tags; arrays use `NS<item>` tags. The template's `to_xml` renderer leaves
//! values untyped, so the body is read into an element tree first and the tool
//! schema's [`NestedPlan`] types it. Judged calls prefer the schema and mark
//! mismatches partial; lenient calls preserve off-schema container structure.
//! A leaf whose schema names no kind, an undeclared one included, reads as
//! the JSON its whole text spells, as MAX Serve reads it, and stays the text
//! otherwise; so does every leaf once the schema-directed readings run out.

use std::collections::HashMap;

use serde_json::{Map, Value};

use super::{
    DecodedArgs, decoded,
    parameter_schema::{NestedPlan, ValueKind},
};

const ITEM_TAG: &str = "item";
/// Bounds recursion over a body the model controls.
pub(crate) const MAX_DEPTH: usize = 64;

/// A tag at the head of a body.
pub(crate) enum Tag<'a> {
    Open(&'a str),
    Close(&'a str),
}

/// What [`lex_tag`] made of the text after a namespace.
pub(crate) enum Lexed<'a> {
    /// A tag, ending `len` bytes into the text.
    Tag { tag: Tag<'a>, len: usize },
    /// Not yet a tag or anything else: it could still become one given more
    /// text.
    Pending,
    /// No tag starts here.
    Text,
}

/// Reads the tag that starts `after`, the text following a namespace `ns`.
/// A tag's `>` comes within `bound` bytes, and no tag name holds the
/// namespace; anything else is not a tag.
pub(crate) fn lex_tag<'a>(after: &'a str, ns: &str, bound: usize) -> Lexed<'a> {
    let Some(tag) = after.strip_prefix('<') else {
        return Lexed::Text;
    };
    let (closing, tag) = match tag.strip_prefix('/') {
        Some(tag) => (true, tag),
        None => (false, tag),
    };
    let Some(gt) = tag.bytes().take(bound).position(|b| b == b'>') else {
        return if tag.len() < bound && !tag.contains(ns) {
            Lexed::Pending
        } else {
            Lexed::Text
        };
    };
    let name = &tag[..gt];
    if name.contains(ns) {
        return Lexed::Text;
    }
    Lexed::Tag {
        tag: if closing {
            Tag::Close(name)
        } else {
            Tag::Open(name)
        },
        len: usize::from(closing) + "<".len() + gt + ">".len(),
    }
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Text(String),
    Elements(Vec<Element>),
}

#[derive(Debug, Clone, PartialEq)]
struct Element {
    name: String,
    value: Node,
}

/// Decodes one invoke body, typing each leaf by `schema` (the tool's
/// `parameters`). `partial` is set when the body was truncated or malformed,
/// or, when `judged`, what it holds does not pass the schema; what did parse
/// is kept either way. Unjudged, a repeated member reads as an array rather
/// than losing its repeats.
pub(crate) fn decode_namespace_xml(
    body: &str,
    ns: &str,
    schema: Option<&Value>,
    judged: bool,
) -> DecodedArgs {
    let mut reader = Reader {
        rest: body,
        ns,
        ended: false,
        dropped_text: false,
    };
    let elements = reader.top_level();
    let mut plan = NestedPlan::new(schema);
    let root = plan.root();
    let (object, holds) = read_container(&mut plan, &elements, &root, true, !judged);
    decoded(
        object,
        reader.ended || reader.dropped_text || (judged && !holds),
    )
}

struct Reader<'a> {
    rest: &'a str,
    ns: &'a str,
    /// The body was cut off or malformed, so reading stopped.
    ended: bool,
    /// Text beside an element's children, which the renderer never writes,
    /// was dropped rather than invented as a member.
    dropped_text: bool,
}

impl<'a> Reader<'a> {
    /// The body's own elements. Whitespace between them is the template's
    /// seam; any other text ends the body, keeping what came before it.
    fn top_level(&mut self) -> Vec<Element> {
        let mut elements = Vec::new();
        while !self.ended {
            self.rest = self.rest.trim_start();
            if self.rest.is_empty() {
                break;
            }
            match self.element(0) {
                Some(element) => elements.push(element),
                None => self.ended = true,
            }
        }
        elements
    }

    /// The opening tag's name, when `rest` starts with one.
    fn open_tag(&mut self) -> Option<String> {
        let after = self.rest.strip_prefix(self.ns)?;
        let Lexed::Tag {
            tag: Tag::Open(name),
            len,
        } = lex_tag(after, self.ns, usize::MAX)
        else {
            return None;
        };
        if name.trim().is_empty() {
            return None;
        }
        self.rest = &after[len..];
        Some(name.to_string())
    }

    /// What follows the close tag of element `name`, when `rest` starts with it.
    fn close_tag(&self, name: &str) -> Option<&'a str> {
        let after = self.rest.strip_prefix(self.ns)?;
        match lex_tag(after, self.ns, usize::MAX) {
            Lexed::Tag {
                tag: Tag::Close(closing),
                len,
            } if closing == name => Some(&after[len..]),
            _ => None,
        }
    }

    /// One `NS<name>…NS</name>` element. A truncated one keeps what it read and
    /// ends the body; `None` means `rest` does not open an element.
    fn element(&mut self, depth: usize) -> Option<Element> {
        let name = self.open_tag()?;
        if depth >= MAX_DEPTH {
            self.ended = true;
            return Some(Element {
                name,
                value: Node::Text(String::new()),
            });
        }
        let mut text = String::new();
        let mut children = Vec::new();
        while !self.ended {
            let Some(at) = self.rest.find(self.ns) else {
                // Truncated inside the value: the rest is its text so far.
                text.push_str(self.rest);
                self.rest = "";
                self.ended = true;
                break;
            };
            text.push_str(&self.rest[..at]);
            self.rest = &self.rest[at..];
            if let Some(after) = self.close_tag(&name) {
                self.rest = after;
                break;
            }
            match self.element(depth + 1) {
                Some(child) => children.push(child),
                None => {
                    // A close tag for some other element, or a bare namespace:
                    // neither can continue this one.
                    self.rest = "";
                    self.ended = true;
                }
            }
        }
        let value = if children.is_empty() {
            Node::Text(text)
        } else {
            self.dropped_text |= !text.trim().is_empty();
            Node::Elements(children)
        };
        Some(Element { name, value })
    }
}

/// A value read from `node`, and whether it passes `schema`.
fn read<'a>(
    plan: &mut NestedPlan<'a>,
    node: &Node,
    schema: &[&'a Value],
    lenient: bool,
) -> (Value, bool) {
    match node {
        Node::Text(text) if !plan.has_readings() => (NestedPlan::untyped(text), false),
        Node::Text(text) => {
            let (value, holds) = plan.decode(schema, text);
            // An object whose only members were `null` renders as an empty
            // element, which reads here rather than as members: read it as a
            // container with none, under each branch, so a member an `allOf`
            // or `anyOf` branch requires is filled in too.
            if value.as_object().is_some_and(Map::is_empty) {
                return read_container(plan, &[], schema, true, lenient);
            }
            (value, holds)
        }
        Node::Elements(children) => {
            let emitted_object = !children.iter().all(|child| child.name == ITEM_TAG);
            if !plan.has_readings() {
                return (
                    read_members(plan, children, &[], emitted_object, true).0,
                    false,
                );
            }
            let admits_object = plan.admits(schema, ValueKind::Object);
            let admits_array = plan.admits(schema, ValueKind::Array);
            let object = match (admits_object, admits_array) {
                (true, false) => true,
                (false, true) => false,
                // `item` children are the renderer's array spelling.
                _ => emitted_object,
            };
            let decoded = read_container(plan, children, schema, object, lenient);
            if !decoded.1
                && plan.has_readings()
                && admits_object
                && admits_array
                && (!lenient || !emitted_object)
            {
                let alternate = read_container(plan, children, schema, !object, lenient);
                if alternate.1 {
                    return alternate;
                }
            }
            // An `item` member can also belong to an object, so a valid
            // schema reading disambiguates it. Named children must keep
            // their keys even if discarding them would satisfy an array schema.
            if lenient && object != emitted_object && (emitted_object || !decoded.1) {
                return read_container(plan, children, &[], emitted_object, lenient);
            }
            decoded
        }
    }
}

/// Reads a container under each of its schema's branches in turn and keeps
/// the first reading that passes the schema whole, or else the first one.
fn read_container<'a>(
    plan: &mut NestedPlan<'a>,
    children: &[Element],
    schema: &[&'a Value],
    object: bool,
    lenient: bool,
) -> (Value, bool) {
    if !plan.has_readings() {
        return (read_members(plan, children, &[], object, true).0, false);
    }
    let mut first = None;
    for branch in plan.branches(schema) {
        if !plan.take_reading() {
            break;
        }
        let (value, holds) = read_members(plan, children, &branch, object, lenient);
        if holds && plan.fits(schema, &value) {
            return (value, true);
        }
        first.get_or_insert(value);
    }
    match first {
        Some(value) => (value, false),
        None => {
            if !plan.take_reading() {
                return (read_members(plan, children, &[], object, true).0, false);
            }
            let (value, holds) = read_members(plan, children, schema, object, lenient);
            let holds = holds && plan.fits(schema, &value);
            (value, holds)
        }
    }
}

fn read_members<'a>(
    plan: &mut NestedPlan<'a>,
    children: &[Element],
    schema: &[&'a Value],
    object: bool,
    lenient: bool,
) -> (Value, bool) {
    #[cfg(test)]
    tests::CONTAINER_READINGS.with(|readings| readings.set(readings.get() + 1));
    if object {
        let (members, holds) = read_object(plan, children, schema, lenient);
        return (Value::Object(members), holds);
    }
    let nodes: Vec<&Node> = children.iter().map(|child| &child.value).collect();
    read_items(plan, &nodes, schema, lenient)
}

fn read_items<'a>(
    plan: &mut NestedPlan<'a>,
    nodes: &[&Node],
    schema: &[&'a Value],
    lenient: bool,
) -> (Value, bool) {
    let mut holds = true;
    let mut items = Vec::with_capacity(nodes.len());
    for (index, node) in nodes.iter().enumerate() {
        let item = if plan.has_readings() {
            plan.item(schema, index)
        } else {
            Vec::new()
        };
        let (value, held) = read(plan, node, &item, lenient);
        holds &= held;
        items.push(value);
    }
    (Value::Array(items), holds)
}

/// A key the body repeats is an array where its schema admits one, or the
/// reading is `lenient` or its budget is exhausted, each repeat an item;
/// elsewhere the first is kept and the rest do not hold.
fn read_object<'a>(
    plan: &mut NestedPlan<'a>,
    children: &[Element],
    schema: &[&'a Value],
    lenient: bool,
) -> (Map<String, Value>, bool) {
    let mut grouped: Vec<(&str, Vec<&Node>)> = Vec::new();
    let mut at: HashMap<&str, usize> = HashMap::new();
    for child in children {
        let group = *at.entry(&child.name).or_insert_with(|| {
            grouped.push((&child.name, Vec::new()));
            grouped.len() - 1
        });
        grouped[group].1.push(&child.value);
    }
    let mut holds = true;
    let mut members = Map::new();
    for (name, nodes) in grouped {
        let member = if plan.has_readings() {
            plan.member(schema, name)
        } else {
            Vec::new()
        };
        let (value, held) = if let [node] = nodes.as_slice() {
            read(plan, node, &member, lenient)
        } else if lenient || !plan.has_readings() || plan.admits(&member, ValueKind::Array) {
            read_items(plan, &nodes, &member, lenient)
        } else {
            (read(plan, nodes[0], &member, lenient).0, false)
        };
        holds &= held;
        members.insert(name.to_string(), value);
    }
    fill_omitted_nulls(plan, schema, &mut members);
    (members, holds)
}

/// MiniMax-M3's template leaves a `null` argument out of the call it renders
/// (its convention is to omit the field), so the model, copying a call,
/// omits it too, and the client's required `null` came back missing
/// (AGENT-920). A required member whose whole schema admits `null` and that
/// the model left out reads as the `null` its omission stands for.
fn fill_omitted_nulls<'a>(
    plan: &NestedPlan<'a>,
    schema: &[&'a Value],
    members: &mut Map<String, Value>,
) {
    if !plan.has_readings() {
        return;
    }
    for name in plan.required(schema) {
        if !members.contains_key(name) && plan.admits_null(&plan.member(schema, name)) {
            members.insert(name.to_string(), Value::Null);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const NS: &str = "]<]minimax[>[";

    std::thread_local! {
        pub(super) static CONTAINER_READINGS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    #[test]
    fn exhausted_readings_keep_untyped_structure_and_repeated_members() {
        let schema = json!({
            "type": "object",
            "properties": {
                "named": {"type": "array", "items": {"type": "integer"}},
                "list": {"type": "object"},
                "repeat": {"type": "integer"},
                "item": {"type": "integer"},
            },
        });
        let body = element("named", &element("actual_key", "3"))
            + &element("list", &(element("item", "4") + &element("item", "5")))
            + &element("repeat", "6")
            + &element("repeat", "7")
            + &element("item", "8");
        let mut reader = Reader {
            rest: &body,
            ns: NS,
            ended: false,
            dropped_text: false,
        };
        let elements = reader.top_level();
        let mut plan = NestedPlan::new(Some(&schema));
        while plan.take_reading() {}
        let root = plan.root();
        CONTAINER_READINGS.set(0);
        let (value, holds) = read_container(&mut plan, &elements, &root, true, false);
        assert_eq!(
            value,
            json!({
                "named": {"actual_key": 3},
                "list": [4, 5],
                "repeat": [6, 7],
                "item": 8,
            })
        );
        assert!(!holds);
        assert_eq!(CONTAINER_READINGS.get(), 3);
    }

    #[test]
    fn recursive_container_readings_are_bounded_even_when_both_shapes_fail() {
        let schema = json!({
            "type": "object",
            "properties": {
                "value": {"$ref": "#/$defs/node"},
                "repeat": {"type": "integer"},
                "typed": {"type": "integer"},
            },
            "$defs": {"node": {
                "type": ["object", "array"],
                "items": {"$ref": "#/$defs/node"},
                "additionalProperties": {"$ref": "#/$defs/node"},
            }},
        });
        for depth in [14, 40] {
            let mut body = "nonempty".to_string();
            let mut expected = json!("nonempty");
            for _ in 0..depth {
                body = element("item", &body);
                expected = json!([expected]);
            }
            let body = element("value", &body)
                + &element("repeat", "3")
                + &element("repeat", "4")
                + &element("typed", "5");
            for judged in [false, true] {
                CONTAINER_READINGS.set(0);
                let decoded = decode_namespace_xml(&body, NS, Some(&schema), judged);
                let readings = CONTAINER_READINGS.get();
                // Untyped recovery adds a single traversal to the 2048 schema readings.
                assert!(
                    readings <= 4096,
                    "depth={depth}, judged={judged}, readings={readings}"
                );
                assert_eq!(
                    serde_json::from_str::<Value>(&decoded.json).unwrap(),
                    json!({
                        "value": expected, "repeat": [3, 4], "typed": 5,
                    })
                );
                assert_eq!(decoded.partial, judged);
            }
        }
    }

    fn element(name: &str, body: &str) -> String {
        format!("{NS}<{name}>{body}{NS}</{name}>")
    }

    fn decode(body: &str, schema: &Value) -> (Value, bool) {
        let decoded = decode_namespace_xml(body, NS, Some(schema), true);
        (
            serde_json::from_str(&decoded.json).expect("the decoder emits JSON"),
            decoded.partial,
        )
    }

    #[test]
    fn judged_container_mismatches_keep_schema_directed_reading() {
        let array = json!({"properties": {"value": {
            "type": "array", "items": {"type": "string"},
        }}});
        assert_eq!(
            decode(&element("value", &element("actual_key", "value")), &array),
            (json!({"value": ["value"]}), false),
        );
        let object = json!({"properties": {"value": {
            "type": "object", "required": ["count"], "additionalProperties": false,
        }}});
        assert_eq!(
            decode(&element("value", &element("item", "value")), &object),
            (json!({"value": {"item": "value"}}), true),
        );
    }

    /// vLLM's `create_order` fixture
    /// (`rust/src/parser/src/tool/minimax_m3.rs`, `m3_test_tools`).
    fn order_schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "user_id": {"type": "integer"},
                "urgent": {"type": "boolean"},
                "note": {"type": "string"},
                "shipping": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "zip": {"type": "integer"}}
                },
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}
                    }
                },
                "metadata": {"type": "object", "additionalProperties": {"type": "integer"}},
                "duplicate_demo": {"type": "object"},
                "schema_mismatch_array": {"type": "array", "items": {"type": "integer"}}
            }
        })
    }

    /// vLLM's `minimax_m3_parse_complete_converts_nested_arguments`, but with
    /// `duplicate_demo` open: vLLM declares its `tag` a string, so repeats
    /// read as an array only there, which [`repeats_are_an_array_only_where_the_schema_admits_one`]
    /// holds against. `unknown_struct`'s leaves are undeclared, so they read
    /// as numbers, as MAX Serve reads them, where vLLM keeps strings.
    #[test]
    fn nested_arguments_convert_by_schema_like_vllm() {
        let body = [
            element("user_id", "42"),
            element("urgent", "true"),
            element("note", "Please leave at front desk."),
            element(
                "shipping",
                &(element("city", "Singapore") + &element("zip", "018956")),
            ),
            element(
                "items",
                &(element("item", &(element("sku", "book-001") + &element("qty", "2")))
                    + &element("item", &(element("sku", "pen-007") + &element("qty", "5")))),
            ),
            element(
                "metadata",
                &(element("score", "42") + &element("rank", "7")),
            ),
            element(
                "duplicate_demo",
                &(element("tag", "a") + &element("tag", "b")),
            ),
            element(
                "schema_mismatch_array",
                &(element("x", "1") + &element("x", "2")),
            ),
            element("unknown_struct", &(element("a", "1") + &element("a", "2"))),
        ]
        .concat();
        assert_eq!(
            decode(&body, &order_schema()),
            (
                json!({
                    "user_id": 42,
                    "urgent": true,
                    "note": "Please leave at front desk.",
                    "shipping": {"city": "Singapore", "zip": 18956},
                    "items": [{"sku": "book-001", "qty": 2}, {"sku": "pen-007", "qty": 5}],
                    "metadata": {"score": 42, "rank": 7},
                    "duplicate_demo": {"tag": ["a", "b"]},
                    "schema_mismatch_array": [1, 2],
                    "unknown_struct": {"a": [1, 2]}
                }),
                false
            )
        );
    }

    /// vLLM's `minimax_m3_parse_complete_converts_schema_types` and
    /// `…_handles_multiline_leaf_parameters`: JSON text still types a container,
    /// and a string keeps its own newlines.
    #[test]
    fn leaves_convert_by_declared_type() {
        let schema = json!({
            "type": "object",
            "properties": {
                "whole": {"type": "number"},
                "flag": {"type": "boolean"},
                "payload": {"type": "object"},
                "items": {"type": "array"},
                "empty": {"type": "string"},
                "shape": {"type": "string"},
                "precision": {"type": "integer"}
            }
        });
        let body = [
            element("whole", "5.0"),
            element("flag", "true"),
            element("payload", r#"{"nested":true}"#),
            element("items", "[1,2]"),
            element("empty", "42"),
            element("shape", "\nrectangle\n"),
            element("precision", "2"),
        ]
        .concat();
        assert_eq!(
            decode(&body, &schema),
            (
                json!({
                    "whole": 5.0,
                    "flag": true,
                    "payload": {"nested": true},
                    "items": [1, 2],
                    "empty": "42",
                    "shape": "\nrectangle\n",
                    "precision": 2
                }),
                false
            )
        );
    }

    /// The renderer writes no text beside child elements, so stray text is
    /// dropped rather than invented as a member, the call is partial, and
    /// the elements after it still read.
    #[test]
    fn text_beside_children_is_dropped_and_partial() {
        let schema = json!({"type": "object"});
        let body = element(
            "payload",
            &format!("text before {} text after", element("child", "value")),
        ) + &element("next", "1");
        assert_eq!(
            decode(&body, &schema),
            (json!({"payload": {"child": "value"}, "next": 1}), true)
        );
        let body = element("payload", &format!(" \n{}\n", element("child", "value")));
        assert_eq!(
            decode(&body, &schema),
            (json!({"payload": {"child": "value"}}), false)
        );
    }

    /// Text that spells another admitted kind's JSON reads as that kind
    /// before the string, as vLLM's MiniMax parser and MAX Serve's
    /// `json.loads` read it: the template writes `123` and `"123"` alike,
    /// and the string-first reading lost every typed value a union with a
    /// string arm carried (AGENT-920).
    #[test]
    fn a_union_reads_text_that_spells_another_kind_as_that_kind() {
        let schema = json!({
            "type": "object",
            "properties": {
                "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "word": {"type": ["string", "null"]},
                "flag": {"type": ["string", "boolean"]},
                "n": {"type": ["string", "integer"]},
                "pinned": {"type": ["string", "integer"], "enum": ["a", 5]},
                "none": {"type": ["integer", "null"]}
            }
        });
        let body = [
            element("maybe", "null"),
            element("word", "null"),
            element("flag", "true"),
            element("n", "123"),
            element("pinned", "5"),
            element("none", "null"),
        ]
        .concat();
        assert_eq!(
            decode(&body, &schema),
            (
                json!({
                    "maybe": null,
                    "word": null,
                    "flag": true,
                    "n": 123,
                    "pinned": 5,
                    "none": null
                }),
                false
            )
        );
    }

    /// The template omits a `null` argument, so a required member that admits
    /// `null` and is absent reads as `null`, at the top and nested; one that
    /// does not admit it, or is optional, stays absent (AGENT-920).
    #[test]
    fn an_omitted_required_nullable_member_reads_as_null() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "phone": {"type": ["string", "null"]},
                "limit": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                "note": {"type": ["string", "null"]},
                "count": {"type": "integer"},
                "inner": {
                    "type": "object",
                    "properties": {"x": {"type": ["boolean", "null"]}},
                    "required": ["x"]
                }
            },
            "required": ["name", "phone", "limit", "count", "inner"]
        });
        let body = [element("name", "Ada"), element("inner", "")].concat();
        let (value, _) = decode(&body, &schema);
        assert_eq!(
            value,
            json!({
                "name": "Ada",
                "inner": {"x": null},
                "phone": null,
                "limit": null
            })
        );
    }

    /// An empty element whose object schema requires a nullable member only
    /// through an `allOf` branch reads that member as `null` too, as the
    /// grammar lets it be omitted there (AGENT-920).
    #[test]
    fn an_empty_composed_object_fills_its_omitted_nullable_member() {
        let schema = json!({
            "type": "object",
            "properties": {"inner": {"allOf": [{
                "type": "object",
                "properties": {"x": {"type": ["integer", "null"]}},
                "required": ["x"]
            }]}},
            "required": ["inner"]
        });
        assert_eq!(
            decode(&element("inner", ""), &schema),
            (json!({"inner": {"x": null}}), false)
        );
    }

    /// A member whose `type` names `null` but whose `enum` or `allOf`
    /// refuses it is not filled in: the `null` would not pass the schema,
    /// and the grammar keeps such a member required.
    #[test]
    fn an_omitted_member_whose_schema_refuses_null_stays_absent() {
        let schema = json!({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "phone": {"type": ["string", "null"], "enum": ["keep"]},
                "n": {"type": ["integer", "null"], "allOf": [{"type": "integer"}]}
            },
            "required": ["name", "phone", "n"]
        });
        let (value, _) = decode(&element("name", "Ada"), &schema);
        assert_eq!(value, json!({"name": "Ada"}));
    }

    /// A repeated key is an array where the schema admits one there, each
    /// repeat read as an item; elsewhere the first stays and the call is
    /// partial.
    #[test]
    fn repeats_are_an_array_only_where_the_schema_admits_one() {
        let schema = json!({
            "type": "object",
            "properties": {
                "tag": {"type": "string"},
                "ns": {"type": "array", "items": {"type": "integer"}},
                "nested": {"type": "object", "properties": {"tag": {"type": "string"}}}
            }
        });
        let repeated = |name: &str| element(name, "1") + &element(name, "2");
        assert_eq!(
            decode(&repeated("tag"), &schema),
            (json!({"tag": "1"}), true)
        );
        assert_eq!(
            decode(&repeated("ns"), &schema),
            (json!({"ns": [1, 2]}), false)
        );
        assert_eq!(
            decode(&repeated("open"), &schema),
            (json!({"open": [1, 2]}), false)
        );
        assert_eq!(
            decode(&element("nested", &repeated("tag")), &schema),
            (json!({"nested": {"tag": "1"}}), true)
        );
    }

    /// A reading no kind the schema admits passes keeps its first reading,
    /// and the call is partial rather than passed on as if it held.
    #[test]
    fn a_reading_the_schema_refuses_is_partial() {
        let schema = json!({
            "type": "object",
            "properties": {
                "days": {"type": "integer"},
                "level": {"type": "integer", "enum": [1, 2]},
                "box": {"type": "object", "required": ["w"]}
            }
        });
        assert_eq!(
            decode(&element("days", "five"), &schema),
            (json!({"days": "five"}), true)
        );
        assert_eq!(
            decode(&element("level", "+3"), &schema),
            (json!({"level": 3}), true)
        );
        assert_eq!(
            decode(&element("box", r#"{"h": 1}"#), &schema),
            (json!({"box": {"h": 1}}), true)
        );
        assert_eq!(
            decode(
                &(element("days", " +7 ") + &element("box", r#"{"w": 1}"#)),
                &schema
            ),
            (json!({"days": 7, "box": {"w": 1}}), false)
        );
    }

    #[test]
    fn plain_text_scalars_read_leniently_but_never_rewrite_a_string() {
        let schema = json!({
            "type": "object",
            "properties": {
                "zip": {"type": ["string", "integer"]},
                "id": {"anyOf": [{"type": "integer"}, {"type": "string"}]},
                "n": {"type": ["string", "integer"]},
                "days": {"type": "integer"},
                "k": {"type": "integer"},
                "on": {"type": "boolean"},
                "off": {"type": "boolean"}
            }
        });
        let body = [
            element("zip", "007"),
            element("id", "+5"),
            element("n", "42"),
            element("days", "007"),
            element("k", "1e3"),
            element("on", "True"),
            element("off", "FALSE"),
        ]
        .concat();
        assert_eq!(
            decode(&body, &schema),
            (
                // Only text that is the JSON reads before the string arm:
                // `007` and `+5` stay the strings they were written as.
                json!({
                    "zip": "007",
                    "id": "+5",
                    "n": 42,
                    "days": 7,
                    "k": 1000,
                    "on": true,
                    "off": false
                }),
                false
            )
        );
    }

    #[test]
    fn undeclared_values_read_as_the_json_they_spell_and_item_runs_are_arrays() {
        let body = [
            element("n", "5"),
            element("xs", &(element("item", "1") + &element("item", "2"))),
            element("o", &element("k", "v")),
        ]
        .concat();
        let decoded = decode_namespace_xml(&body, NS, None, true);
        assert_eq!(
            serde_json::from_str::<Value>(&decoded.json).unwrap(),
            json!({"n": 5, "xs": [1, 2], "o": {"k": "v"}})
        );
        assert!(!decoded.partial);
    }

    /// MAX Serve's MiniMax-M3 parser reads a leaf no schema types with
    /// `json.loads`, keeping the text where that fails. `NaN` and `Infinity`,
    /// which `json.loads` also takes, would write arguments that are not JSON,
    /// so they stay text.
    #[test]
    fn an_undeclared_leaf_reads_as_the_json_its_whole_text_spells() {
        let schema = json!({"type": "object"});
        for (text, expected) in [
            ("true", json!(true)),
            ("false", json!(false)),
            ("null", json!(null)),
            ("5", json!(5)),
            ("-2.5", json!(-2.5)),
            ("2024", json!(2024)),
            (" 7\n", json!(7)),
            ("\ttrue\r\n", json!(true)),
            (r#"{"a": [1, true]}"#, json!({"a": [1, true]})),
            ("[1, 2]", json!([1, 2])),
            (r#""quoted""#, json!("quoted")),
            (r#" " spaced " "#, json!(" spaced ")),
            ("hello", json!("hello")),
            (" padded ", json!(" padded ")),
            ("draft 2", json!("draft 2")),
            ("True", json!("True")),
            ("007", json!("007")),
            ("+5", json!("+5")),
            (".5", json!(".5")),
            ("1 2", json!("1 2")),
            ("NaN", json!("NaN")),
            ("-Infinity", json!("-Infinity")),
            ("\u{a0}true", json!("\u{a0}true")),
            ("", json!("")),
            ("  ", json!("  ")),
        ] {
            assert_eq!(
                decode(&element("v", text), &schema),
                (json!({ "v": expected }), false),
                "{text:?}"
            );
        }
        // A number keeps its digits past what an f64 holds, where MAX's float
        // would write `Infinity`.
        let decoded = decode_namespace_xml(
            &(element("big", "1e400") + &element("exact", "1.50")),
            NS,
            Some(&schema),
            true,
        );
        assert_eq!(decoded.json, r#"{"big":1e+400,"exact":1.50}"#);
    }

    /// Every position whose schema names no kind reads the same way: no tool
    /// schema, an open object's members, an untyped array's items, a
    /// declaration that only describes, and a reference that names nothing.
    #[test]
    fn every_position_whose_schema_names_no_kind_reads_json() {
        let schema = json!({
            "type": "object",
            "properties": {
                "described": {"description": "anything"},
                "empty": {},
                "list": {"type": "array"},
                "open": {"type": "object", "additionalProperties": {}},
                "dangling": {"$ref": "#/$defs/missing"},
            },
        });
        let body = [
            element("described", "true"),
            element("empty", "null"),
            element("list", &(element("item", "1") + &element("item", "x"))),
            element("open", &element("k", "3")),
            element("dangling", "4"),
            element("undeclared", "5"),
        ]
        .concat();
        let expected = json!({
            "described": true,
            "empty": null,
            "list": [1, "x"],
            "open": {"k": 3},
            "dangling": 4,
            "undeclared": 5,
        });
        assert_eq!(decode(&body, &schema), (expected.clone(), false));
        let decoded = decode_namespace_xml(&body, NS, None, true);
        assert_eq!(
            serde_json::from_str::<Value>(&decoded.json).unwrap(),
            expected
        );
    }

    /// A kind the schema declares still decides, at any depth: a declared
    /// string keeps text that spells a number, and so does an undeclared
    /// member whose `additionalProperties` is a string (where MAX Serve's
    /// parser, which types only declared `properties`, reads the number).
    #[test]
    fn a_declared_kind_still_types_text_that_spells_json() {
        let schema = json!({
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "meta": {"type": "object", "properties": {"title": {"type": "string"}}},
                "labels": {"type": "object", "additionalProperties": {"type": "string"}},
            },
        });
        let body = [
            element("title", "2024"),
            element(
                "meta",
                &(element("title", "true") + &element("year", "2024")),
            ),
            element("labels", &element("v", "5")),
        ]
        .concat();
        assert_eq!(
            decode(&body, &schema),
            (
                json!({
                    "title": "2024",
                    "meta": {"title": "true", "year": 2024},
                    "labels": {"v": "5"},
                }),
                false
            )
        );
    }

    /// What the template renders for each JSON type reads back as that type:
    /// `tojson` booleans, Python's `str` for numbers, and an empty pair for an
    /// empty container or a `None` inside a list.
    #[test]
    fn the_templates_own_renderings_round_trip() {
        let schema = json!({
            "type": "object",
            "properties": {
                "f": {"type": "number"},
                "big": {"type": "number"},
                "b": {"type": "boolean"},
                "none_list": {"type": "array", "items": {"type": ["integer", "null"]}},
                "empty_list": {"type": "array"},
                "empty_map": {"type": "object"},
                "word": {"type": ["string", "null"]}
            }
        });
        let body = [
            element("f", "0.1"),
            element("big", "1e+30"),
            element("b", "false"),
            element(
                "none_list",
                &(element("item", "1") + &element("item", "") + &element("item", "2")),
            ),
            element("empty_list", ""),
            element("empty_map", ""),
            element("word", "None"),
        ]
        .concat();
        assert_eq!(
            decode(&body, &schema).0,
            json!({
                "f": 0.1,
                "big": 1e30,
                "b": false,
                "none_list": [1, null, 2],
                "empty_list": [],
                "empty_map": {},
                "word": "None"
            })
        );
    }

    #[test]
    fn a_parameter_named_like_a_structural_tag_is_just_a_parameter() {
        let schema = json!({"type": "object", "properties": {"invoke": {"type": "integer"}}});
        assert_eq!(
            decode(&element("invoke", "3"), &schema).0,
            json!({"invoke": 3})
        );
    }

    #[test]
    fn refs_and_enums_type_their_leaves() {
        let schema = json!({
            "type": "object",
            "$defs": {"level": {"enum": [1, 2, "high"]}},
            "properties": {
                "a": {"$ref": "#/$defs/level"},
                "b": {"$ref": "#/$defs/level"},
                "c": {"$ref": "#/$defs/missing"}
            }
        });
        let body = [element("a", "2"), element("b", "high"), element("c", "7")].concat();
        assert_eq!(
            decode(&body, &schema).0,
            json!({"a": 2, "b": "high", "c": 7})
        );
    }

    #[test]
    fn a_truncated_body_keeps_what_it_read_and_is_partial() {
        let schema = order_schema();
        let body = format!("{}{NS}<shipping>{NS}<city>Sing", element("user_id", "42"));
        assert_eq!(
            decode(&body, &schema),
            (json!({"user_id": 42, "shipping": {"city": "Sing"}}), true)
        );
    }

    #[test]
    fn junk_between_parameters_ends_the_body_partial() {
        // vLLM's `minimax_m3_invoke_body_junk_drops_rest_of_invoke`.
        let schema = json!({"type": "object", "properties": {"days": {"type": "integer"}}});
        let body = [
            element("city", "Seattle"),
            "I need to use the city above.".to_string(),
            element("days", "5"),
        ]
        .concat();
        assert_eq!(decode(&body, &schema), (json!({"city": "Seattle"}), true));
    }

    #[test]
    fn a_missing_required_parameter_is_partial() {
        let schema = json!({"type": "object", "required": ["city"]});
        assert_eq!(
            decode(&element("days", "5"), &schema),
            (json!({"days": 5}), true)
        );
    }

    #[test]
    fn a_missing_required_member_at_any_depth_is_partial() {
        let schema = json!({
            "type": "object",
            "properties": {
                "shipping": {"$ref": "#/$defs/address"},
                "stops": {"type": "array", "items": {"$ref": "#/$defs/address"}},
            },
            "$defs": {"address": {"type": "object", "required": ["city"]}},
        });
        let shipping = |body: &str| element("shipping", body);
        let stops = |body: &str| element("stops", &element("item", body));
        assert_eq!(
            decode(&shipping(&element("zip", "1")), &schema),
            (json!({"shipping": {"zip": 1}}), true)
        );
        assert_eq!(
            decode(&stops(&element("zip", "1")), &schema),
            (json!({"stops": [{"zip": 1}]}), true)
        );
        assert!(!decode(&shipping(&element("city", "SF")), &schema).1);
        assert!(!decode(&stops(&element("city", "SF")), &schema).1);
    }

    /// Every `allOf` member's `required` applies; a union's only when no
    /// branch is satisfied.
    #[test]
    fn required_follows_conjunctions_and_unions() {
        let all_of = json!({"allOf": [
            {"type": "object", "required": ["a"]},
            {"type": "object", "required": ["b"]},
        ]});
        assert!(decode(&element("a", "1"), &all_of).1);
        assert!(!decode(&(element("a", "1") + &element("b", "2")), &all_of).1);
        let any_of = json!({"type": "object", "properties": {"v": {"anyOf": [
            {"type": "object", "required": ["a"]},
            {"type": "object", "required": ["b"]},
        ]}}});
        assert!(!decode(&element("v", &element("b", "2")), &any_of).1);
        assert!(decode(&element("v", &element("c", "3")), &any_of).1);
    }

    /// Branches that refer back to the node holding them reach it along
    /// exponentially many paths; typing a value and checking `required`
    /// still visit each node a bounded number of times.
    #[test]
    fn a_self_referencing_schema_is_walked_in_bounded_time() {
        let schema = json!({
            "type": "object",
            "properties": {"a": {"allOf": [
                {"$ref": "#/properties/a"},
                {"$ref": "#/properties/a"},
            ]}},
        });
        assert_eq!(
            decode(&element("a", "x"), &schema),
            (json!({"a": "x"}), false)
        );
    }

    /// Properties a tool declares inside a composed branch still type the
    /// leaves they name.
    #[test]
    fn members_declared_in_a_composed_branch_are_typed() {
        for key in ["oneOf", "anyOf", "allOf"] {
            let schema = json!({
                "type": "object",
                key: [{"properties": {"days": {"type": "integer"}}}],
            });
            assert_eq!(
                decode(&element("days", "3"), &schema).0,
                json!({"days": 3}),
                "{key}"
            );
        }
    }

    #[test]
    fn composed_containers_select_a_viable_whole_branch() {
        for key in ["anyOf", "oneOf"] {
            let object = json!({key: [
                {"type": "object", "properties": {"x": {"type": "boolean"}}},
                {"type": "object", "properties": {"x": {"type": "integer"}}}
            ]});
            assert_eq!(decode(&element("x", "3"), &object).0, json!({"x": 3}));
            let array = json!({"properties": {"xs": {key: [
                {"type": "array", "items": {"type": "boolean"}},
                {"type": "array", "items": {"type": "integer"}}
            ]}}});
            assert_eq!(
                decode(&element("xs", &element("item", "3")), &array).0,
                json!({"xs": [3]})
            );
        }
    }

    #[test]
    fn mixed_container_branches_select_the_shape_that_fits() {
        for key in ["anyOf", "oneOf"] {
            let schema = json!({"properties": {"v": {key: [
                {"type": "array", "items": {"type": "boolean"}},
                {"type": "object", "properties": {"item": {"type": "integer"}},
                 "required": ["item"], "additionalProperties": false}
            ]}}});
            assert_eq!(
                decode(&element("v", &element("item", "3")), &schema),
                (json!({"v": {"item": 3}}), false),
                "{key}"
            );
            assert_eq!(
                decode(&element("v", &element("item", "true")), &schema),
                (json!({"v": [true]}), false),
                "{key}"
            );
        }
    }

    #[test]
    fn container_branches_preserve_siblings_and_do_not_mix_members() {
        let schema = json!({"allOf": [
            {"properties": {"other": {"type": "integer"}}},
            {"anyOf": [
                {"properties": {"x": {"type": "boolean"}}},
                {"properties": {"x": {"type": "integer"}}}
            ]}
        ]});
        assert_eq!(
            decode(&(element("x", "3") + &element("other", "4")), &schema).0,
            json!({"x": 3, "other": 4})
        );
        let schema = json!({"anyOf": [
            {"properties": {"x": {"type": "boolean"}, "y": {"type": "integer"}}},
            {"properties": {"x": {"type": "integer"}, "y": {"type": "boolean"}}}
        ]});
        assert_ne!(
            decode(&(element("x", "3") + &element("y", "4")), &schema).0,
            json!({"x": 3, "y": 4})
        );
    }

    #[test]
    fn container_branch_selection_resolves_references() {
        let schema = json!({
            "$defs": {
                "bools": {"type": "array", "items": {"type": "boolean"}},
                "ints": {"type": "array", "items": {"type": "integer"}}
            },
            "properties": {"xs": {"anyOf": [
                {"$ref": "#/$defs/bools"}, {"$ref": "#/$defs/ints"}
            ]}}
        });
        assert_eq!(
            decode(&element("xs", &element("item", "3")), &schema).0,
            json!({"xs": [3]})
        );
    }

    #[test]
    fn composed_member_declarations_are_conjoined() {
        for outer in [
            json!({"properties": {"x": {}}, "allOf": [
                {"properties": {"x": {"type": "integer"}}}
            ]}),
            json!({"allOf": [
                {"properties": {"x": {"type": ["integer", "string"]}}},
                {"properties": {"x": {"const": 3}}}
            ]}),
        ] {
            assert_eq!(decode(&element("x", "3"), &outer).0, json!({"x": 3}));
            let nested = json!({"properties": {"nested": outer}});
            assert_eq!(
                decode(&element("nested", &element("x", "3")), &nested).0,
                json!({"nested": {"x": 3}})
            );
        }
    }

    #[test]
    fn nested_objects_keep_composed_property_schemas() {
        let schema = json!({"properties": {"nested": {"allOf": [
            {"type": "object"},
            {"properties": {"count": {"type": "integer"}}, "required": ["count"]}
        ]}}});
        assert_eq!(
            decode(&element("nested", &element("count", "3")), &schema),
            (json!({"nested": {"count": 3}}), false)
        );
        assert!(decode(&element("nested", &element("other", "3")), &schema).1);
    }

    #[test]
    fn composed_explicit_properties_precede_generic_fallbacks() {
        for schema in [
            json!({"type": "object", "additionalProperties": {}, "allOf": [
                {"properties": {"count": {"type": "integer"}}}
            ]}),
            json!({"type": "object", "allOf": [
                {"additionalProperties": {}},
                {"properties": {"count": {"type": "integer"}}}
            ]}),
        ] {
            assert_eq!(
                decode(&element("count", "3"), &schema).0,
                json!({"count": 3})
            );
        }
    }

    /// A union branch the value cannot satisfy by type does not vouch for
    /// its `required`.
    #[test]
    fn a_branch_of_another_type_does_not_satisfy_required() {
        let schema = json!({
            "type": "object",
            "properties": {"to": {"anyOf": [
                {"type": "string"},
                {"type": "object", "required": ["city"]},
            ]}},
        });
        assert!(decode(&element("to", &element("zip", "1")), &schema).1);
        assert!(!decode(&element("to", &element("city", "SF")), &schema).1);
        assert!(!decode(&element("to", "SF"), &schema).1);
    }

    #[test]
    fn composed_array_items_keep_their_json_types() {
        for constraint in [
            json!({"items": {"type": "integer"}}),
            json!({"prefixItems": [{"type": "integer"}], "items": {"type": "boolean"}}),
        ] {
            let schema = json!({"properties": {"values": {
                "type": "array", "allOf": [constraint]
            }}});
            let body = element("values", &element("item", "1"));
            assert_eq!(decode(&body, &schema).0, json!({"values": [1]}));
        }
    }

    #[test]
    fn union_constants_preserve_numbers_and_booleans() {
        for key in ["anyOf", "oneOf"] {
            let schema = json!({"properties": {"value": {
                key: [{"enum": [1, 2]}, {"const": 3}, {"const": true}]
            }}});
            for value in [json!(1), json!(3), json!(true)] {
                let body = element("value", &value.to_string());
                assert_eq!(decode(&body, &schema).0, json!({"value": value}));
            }
        }
    }

    #[test]
    fn false_union_branches_do_not_satisfy_required() {
        for key in ["anyOf", "oneOf"] {
            let schema = json!({key: [{"type": "object", "required": ["city"]}, false]});
            assert!(decode(&element("zip", "1"), &schema).1);
            assert!(!decode(&element("city", "SF"), &schema).1);
            assert!(!decode(&element("zip", "1"), &json!({key: [true, false]})).1);
        }
    }

    #[test]
    fn composed_prefix_items_override_unconstrained_items() {
        let schema = json!({"properties": {"values": {
            "type": "array", "items": {},
            "allOf": [{"prefixItems": [{"type": "integer"}]}]
        }}});
        let body = element("values", &(element("item", "1") + &element("item", "tail")));
        assert_eq!(decode(&body, &schema).0, json!({"values": [1, "tail"]}));
    }

    #[test]
    fn union_literal_kinds_require_a_matching_literal() {
        for key in ["anyOf", "oneOf"] {
            for literals in [
                json!([{"const": 2}, {"const": "1"}]),
                json!([{"enum": [2, 3]}, {"enum": ["1", "true"]}, {"const": false}]),
            ] {
                let schema = json!({"properties": {"value": {key: literals}}});
                for value in [json!("1"), json!(2)] {
                    let text = value
                        .as_str()
                        .map_or_else(|| value.to_string(), str::to_string);
                    let body = element("value", &text);
                    assert_eq!(decode(&body, &schema).0, json!({"value": value}));
                }
            }
        }
    }

    #[test]
    fn cyclic_composed_array_items_reach_the_declared_fallback() {
        let schema = json!({"properties": {"values": {
            "type": "array", "items": {"type": "integer"},
            "allOf": [{"$ref": "#/properties/values"}]
        }}});
        let body = element("values", &element("item", "1"));
        assert_eq!(decode(&body, &schema).0, json!({"values": [1]}));
    }

    #[test]
    fn parent_types_do_not_override_exact_union_literals() {
        for key in ["anyOf", "oneOf"] {
            for literal in [json!({"const": "1"}), json!({"enum": ["1"]})] {
                for string_branch in [literal.clone(), json!({"$ref": "#/$defs/string"})] {
                    let schema = json!({
                        "properties": {"value": {
                            "type": ["integer", "string"],
                            key: [{"const": 2}, string_branch],
                        }},
                        "$defs": {"string": literal},
                    });
                    assert_eq!(
                        decode(&element("value", "1"), &schema).0,
                        json!({"value": "1"})
                    );
                    assert_eq!(
                        decode(&element("value", "2"), &schema).0,
                        json!({"value": 2})
                    );
                }
            }
        }
    }

    #[test]
    fn composed_prefix_items_are_not_hidden_by_a_sibling_fallback() {
        for cyclic in [false, true] {
            let fallback = if cyclic {
                json!({"items": {}, "allOf": [{"$ref": "#/properties/values"}]})
            } else {
                json!({"items": {}})
            };
            for branches in [
                json!([fallback, {"prefixItems": [{"type": "integer"}]}]),
                json!([{"prefixItems": [{"type": "integer"}]}, fallback]),
            ] {
                let schema = json!({"properties": {"values": {
                    "type": "array", "allOf": branches,
                }}});
                let body = element("values", &(element("item", "1") + &element("item", "tail")));
                assert_eq!(decode(&body, &schema).0, json!({"values": [1, "tail"]}));
            }
        }
    }

    #[test]
    fn composed_literals_use_exact_numeric_equality() {
        let schema = json!({"properties": {"value": {
            "type": ["number", "string"],
            "allOf": [{"enum": [1.0, "2"]}],
        }}});
        assert_eq!(
            decode(&element("value", "1"), &schema).0,
            json!({"value": 1})
        );
        assert_eq!(
            decode(&element("value", "2"), &schema).0,
            json!({"value": "2"})
        );
    }

    #[test]
    fn composed_leaf_checks_preserve_leniency_and_bound_shared_references() {
        let schema = json!({"properties": {"value": {
            "oneOf": [{"type": "integer"}, {"type": "integer", "minimum": 2}],
        }}});
        assert_eq!(
            decode(&element("value", "1"), &schema).0,
            json!({"value": 1})
        );

        let mut definitions = Map::new();
        definitions.insert("leaf".into(), json!({"const": "1"}));
        let mut pointer = "#/$defs/leaf".to_string();
        // Each level doubles the paths to the leaf, so only the walk's
        // bounds let this finish.
        for index in 0..40 {
            definitions.insert(
                format!("level{index}"),
                json!({"allOf": [
                    {"$ref": pointer}, {"$ref": pointer},
                ]}),
            );
            pointer = format!("#/$defs/level{index}");
        }
        let schema = json!({"$defs": definitions, "properties": {"value": {
            "type": ["integer", "string"], "allOf": [{"$ref": pointer}],
        }}});
        // The bounded check decides nothing, so the integer reading, first
        // in order, stands.
        assert_eq!(
            decode(&element("value", "1"), &schema),
            (json!({"value": 1}), false)
        );
    }

    #[test]
    fn depth_is_bounded() {
        let open = format!("{NS}<n>").repeat(MAX_DEPTH + 8);
        let close = format!("{NS}</n>").repeat(MAX_DEPTH + 8);
        let decoded = decode_namespace_xml(&format!("{open}leaf{close}"), NS, None, true);
        assert!(decoded.partial);
        assert!(serde_json::from_str::<Value>(&decoded.json).is_ok());
    }
}

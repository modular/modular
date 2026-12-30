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

//! The reading plan for a value that nests, as a `namespace_xml` argument
//! does: the kinds its schema admits at each object member and array
//! position, the branches a container reads under, and the check a reading
//! must pass.
//!
//! Unlike a [`ParameterPlan`](super::ParameterPlan) it refuses no schema,
//! since the grammar compiler takes the schema whole: it follows what it can
//! and leaves the rest unconstrained. The reader asks it as it descends, so
//! the schema is never copied.
//!
//! The schema and the body are both the client's, and references can reach
//! one node along exponentially many paths, so the resolver's own bounds
//! hold here too. One walk, typing a value or listing a container's
//! branches, enters at most [`MAX_SCHEMA_NODES`] nodes at most
//! [`MAX_SCHEMA_NESTING_DEPTH`] deep and follows a `$ref` chain at most
//! [`MAX_REFERENCE_DEPTH`] hops; one body tries at most [`MAX_SCHEMA_NODES`]
//! schema-directed container readings, then recovers remaining values
//! untyped. What a walk does not reach constrains nothing.

use std::collections::HashSet;

use serde_json::{Map, Value};

use super::{
    ValueKind, decode_json_text, decode_plain_text, kind_from_name, kind_of,
    resolve::{Kinds, resolve_reference},
    state::{MAX_REFERENCE_DEPTH, MAX_SCHEMA_NESTING_DEPTH, MAX_SCHEMA_NODES},
    validate::{Verdict, validate_resolved, validate_shape},
};

/// The schema of one value: every node holds, so a member that several
/// `allOf` branches declare keeps each declaration. Empty admits anything.
pub(crate) type Schema<'a> = Vec<&'a Value>;

static UNCONSTRAINED: Value = Value::Bool(true);

pub(crate) struct NestedPlan<'a> {
    root: &'a Value,
    readings: usize,
}

impl<'a> NestedPlan<'a> {
    /// The plan of `root`, a tool's whole `parameters` schema; `None` reads
    /// every value as untyped.
    pub(crate) fn new(root: Option<&'a Value>) -> Self {
        Self {
            root: root.unwrap_or(&UNCONSTRAINED),
            readings: MAX_SCHEMA_NODES,
        }
    }

    pub(crate) fn root(&self) -> Schema<'a> {
        vec![self.resolve(self.root)]
    }

    pub(crate) fn has_readings(&self) -> bool {
        self.readings > 0
    }

    /// Reserves one schema-directed container reading before descending,
    /// including a reading that uses no composed branch.
    pub(crate) fn take_reading(&mut self) -> bool {
        let Some(remaining) = self.readings.checked_sub(1) else {
            return false;
        };
        self.readings = remaining;
        true
    }

    /// A leaf's text read without a kind to read it as, as MAX Serve's
    /// MiniMax-M3 parser reads every leaf before typing it: the JSON value the
    /// whole text spells, or else the text itself.
    pub(crate) fn untyped(text: &str) -> Value {
        // MAX's `json.loads` also takes `NaN` and `Infinity`. RFC 8259 has
        // neither, so serde_json leaves them text and the arguments stay JSON.
        serde_json::from_str(text).unwrap_or_else(|_| Value::String(text.into()))
    }

    /// Reads a leaf's text, and whether the reading passes the schema; where
    /// none does, the first reading is kept. Text that spells a value of a
    /// kind the schema admits reads as that value before it reads as a
    /// string, the order vLLM's MiniMax parser and MAX Serve's `json.loads`
    /// heuristic both read it in: the renderer writes `-4200` and `"-4200"`
    /// alike, and a union with a string arm lost every typed value it
    /// carried (AGENT-920). Empty text stays an empty string where the
    /// schema admits one, ahead of `null` and the empty containers. A schema
    /// that names no kind reads it [untyped](Self::untyped).
    pub(crate) fn decode(&self, schema: &[&'a Value], text: &str) -> (Value, bool) {
        let kinds = self.kinds(schema);
        if kinds.is_empty() {
            let reading = Self::untyped(text);
            let holds = self.fits(schema, &reading);
            return (reading, holds);
        }
        // Text that spells a JSON value of an admitted kind reads as it
        // first, then the text as a string, then the lenient spellings
        // (`True`, `007`, an empty element) of the other kinds.
        let strict = kinds
            .iter()
            .filter(|kind| **kind != ValueKind::String)
            .filter_map(|kind| decode_json_text(*kind, text));
        let string = kinds
            .contains(&ValueKind::String)
            .then(|| Value::String(text.to_string()));
        let lenient = kinds
            .iter()
            .filter(|kind| **kind != ValueKind::String)
            .filter_map(|kind| decode_plain_text(*kind, text));
        let mut first = None;
        for reading in strict.chain(string.clone()).chain(lenient) {
            if self.fits(schema, &reading) {
                return (reading, true);
            }
            first.get_or_insert(reading);
        }
        // Where no reading passes, the text stays the string it was written
        // as, if the schema admits one.
        (
            string
                .or(first)
                .unwrap_or_else(|| Value::String(text.to_string())),
            false,
        )
    }

    /// The kinds `schema` admits, in reading order: `null`, the numbers and
    /// booleans before a string, and an empty object before an empty list,
    /// as the renderer writes both alike.
    fn kinds(&self, schema: &[&'a Value]) -> Vec<ValueKind> {
        let mut walk = Walk::default();
        let mut kinds = Vec::new();
        for node in schema {
            self.collect_kinds(node, 0, &mut walk, &mut kinds);
        }
        kinds.sort_by_key(|kind| match kind {
            ValueKind::Null => 0,
            ValueKind::Integer => 1,
            ValueKind::Number => 2,
            ValueKind::Boolean => 3,
            ValueKind::Object => 4,
            ValueKind::Array => 5,
            ValueKind::String => 6,
        });
        kinds.dedup();
        kinds
    }

    /// Whether `schema` admits values of `kind`; one that names no kind
    /// admits every kind.
    pub(crate) fn admits(&self, schema: &[&'a Value], kind: ValueKind) -> bool {
        let kinds = self.kinds(schema);
        kinds.is_empty() || kinds.contains(&kind)
    }

    /// The readings a container's schema offers: with one branch of every
    /// `anyOf` and `oneOf` chosen, the nodes that then hold. A member takes
    /// its schema from one reading, since mixing branches would admit
    /// containers no branch does. Offers at most the remaining budget;
    /// the caller reserves each reading before descending into its members.
    pub(crate) fn branches(&self, schema: &[&'a Value]) -> Vec<Schema<'a>> {
        let mut walk = Walk::default();
        let mut readings = vec![Vec::new()];
        for node in schema {
            if let Some(branches) = self.branches_of(node, 0, &mut walk) {
                readings = self.product(&readings, &branches);
            }
        }
        readings.truncate(self.readings);
        readings
    }

    /// Member `name`'s schema in `schema`: every declaration of it, or, where
    /// none declares it, every `additionalProperties`.
    pub(crate) fn member(&self, schema: &[&'a Value], name: &str) -> Schema<'a> {
        self.declared(schema, |object| object.get("properties")?.get(name))
            .unwrap_or_else(|| {
                self.collect(schema, |object| {
                    object
                        .get("additionalProperties")
                        .filter(|member| member.is_object())
                })
            })
    }

    /// The names `schema` requires an object to carry.
    pub(crate) fn required(&self, schema: &[&'a Value]) -> Vec<&'a str> {
        let mut names: Vec<&'a str> = schema
            .iter()
            .filter_map(|node| node.as_object()?.get("required")?.as_array())
            .flatten()
            .filter_map(Value::as_str)
            .collect();
        names.sort_unstable();
        names.dedup();
        names
    }

    /// Whether a declared `schema` admits `null` whole, as the grammar
    /// decides which required members may be omitted: a `type` that names
    /// `null` beside an `allOf` or `enum` that refuses it does not. A check
    /// that cannot decide does not admit it.
    pub(crate) fn admits_null(&self, schema: &[&'a Value]) -> bool {
        !schema.is_empty()
            && schema
                .iter()
                .all(|node| validate_resolved(node, self.root, &Value::Null) == Verdict::Valid)
    }

    /// The schema of the item at `index`: every positional declaration, or,
    /// where none reaches it, every `items`.
    pub(crate) fn item(&self, schema: &[&'a Value], index: usize) -> Schema<'a> {
        self.declared(schema, |object| object.get("prefixItems")?.get(index))
            .unwrap_or_else(|| {
                self.collect(schema, |object| {
                    object.get("items").filter(|items| !items.is_boolean())
                })
            })
    }

    /// Whether `value` may pass `schema`.
    pub(crate) fn fits(&self, schema: &[&'a Value], value: &Value) -> bool {
        schema
            .iter()
            .all(|node| validate_shape(node, self.root, value) != Verdict::Invalid)
    }

    /// Follows `$ref`s to the node they name. One that names nothing, or a
    /// chain past the bound, constrains nothing.
    fn resolve(&self, mut node: &'a Value) -> &'a Value {
        for _ in 0..MAX_REFERENCE_DEPTH {
            let Some(reference) = node.get("$ref").and_then(Value::as_str) else {
                return node;
            };
            match resolve_reference(self.root, reference) {
                Ok(target) => node = target,
                Err(_) => return &UNCONSTRAINED,
            }
        }
        &UNCONSTRAINED
    }

    fn enter(
        &self,
        node: &'a Value,
        depth: usize,
        walk: &mut Walk,
    ) -> Option<(&'a Value, &'a Map<String, Value>)> {
        let node = self.resolve(node);
        let object = node.as_object()?;
        (depth <= MAX_SCHEMA_NESTING_DEPTH
            && walk.visits < MAX_SCHEMA_NODES
            && walk.entered.insert(std::ptr::from_ref(node)))
        .then(|| {
            walk.visits += 1;
            (node, object)
        })
    }

    /// Each node counts once, however many paths reach it.
    fn collect_kinds(
        &self,
        node: &'a Value,
        depth: usize,
        walk: &mut Walk,
        kinds: &mut Vec<ValueKind>,
    ) {
        let Some((_, object)) = self.enter(node, depth, walk) else {
            return;
        };
        match object.get("type") {
            Some(Value::String(name)) => kinds.extend(kind_from_name(name).ok()),
            Some(Value::Array(names)) => kinds.extend(
                names
                    .iter()
                    .filter_map(Value::as_str)
                    .filter_map(|name| kind_from_name(name).ok()),
            ),
            Some(_) => {}
            None => match pinned(object) {
                Some(values) => kinds.extend(values.iter().map(kind_of)),
                None => kinds.extend(Kinds::implied_by(object).single()),
            },
        }
        for key in ["anyOf", "oneOf", "allOf"] {
            for branch in branches(object, key) {
                self.collect_kinds(branch, depth + 1, walk, kinds);
            }
        }
    }

    /// A node reached again along the path to it adds nothing.
    fn branches_of(
        &self,
        node: &'a Value,
        depth: usize,
        walk: &mut Walk,
    ) -> Option<Vec<Schema<'a>>> {
        let (node, object) = self.enter(node, depth, walk)?;
        let mut readings = vec![vec![node]];
        for member in branches(object, "allOf") {
            if let Some(member) = self.branches_of(member, depth + 1, walk) {
                readings = self.product(&readings, &member);
            }
        }
        for key in ["anyOf", "oneOf"] {
            let union: Vec<Schema<'a>> = branches(object, key)
                .filter_map(|branch| self.branches_of(branch, depth + 1, walk))
                .flatten()
                .collect();
            if !union.is_empty() {
                readings = self.product(&readings, &union);
            }
        }
        walk.entered.remove(&std::ptr::from_ref(node));
        Some(readings)
    }

    fn product(&self, left: &[Schema<'a>], right: &[Schema<'a>]) -> Vec<Schema<'a>> {
        left.iter()
            .flat_map(|left| {
                right
                    .iter()
                    .map(move |right| [left.as_slice(), right].concat())
            })
            .take(self.readings)
            .collect()
    }

    fn declared(
        &self,
        schema: &[&'a Value],
        pick: impl Fn(&'a Map<String, Value>) -> Option<&'a Value>,
    ) -> Option<Schema<'a>> {
        Some(self.collect(schema, pick)).filter(|declared| !declared.is_empty())
    }

    fn collect(
        &self,
        schema: &[&'a Value],
        pick: impl Fn(&'a Map<String, Value>) -> Option<&'a Value>,
    ) -> Schema<'a> {
        schema
            .iter()
            .filter_map(|node| node.as_object())
            .filter_map(pick)
            .map(|node| self.resolve(node))
            .collect()
    }
}

#[derive(Default)]
struct Walk {
    entered: HashSet<*const Value>,
    visits: usize,
}

fn pinned(object: &Map<String, Value>) -> Option<&[Value]> {
    match object.get("const") {
        Some(value) => Some(std::slice::from_ref(value)),
        None => object
            .get("enum")
            .and_then(Value::as_array)
            .map(Vec::as_slice),
    }
}

fn branches<'a>(object: &'a Map<String, Value>, key: &str) -> impl Iterator<Item = &'a Value> {
    object
        .get(key)
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
}

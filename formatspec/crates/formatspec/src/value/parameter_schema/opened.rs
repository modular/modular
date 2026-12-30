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

//! The schema a tool's arguments are opened to: once the strict plan refuses
//! the tool's own, and on the open-tools re-plan the orchestrator asks for
//! after an engine grammar failure (DISTINF-657).
//!
//! An opened tool's grammar declares every name a root position declares, each
//! typed by the kinds its occurrences rule in; no name is required, so the
//! open grammar forces no name. A root every position closes — each with
//! `additionalProperties: false`, none declaring `patternProperties` or
//! `propertyNames` — keeps that closure in the synthesized schema: a closed
//! object still forces no name, while the names the tool never declared stay
//! refused. The strict planner plans the synthesized schema, so the grammar
//! the fold splices and the plan the seed carries agree by construction: a
//! declared string's value that spells the parameter close literal ends there
//! for the grammar, and the reader makes the same split.

use std::collections::{BTreeSet, HashSet};

use serde_json::{Map, Value, json};

use super::{
    ValueKind, declared_parameter_name_is_valid, dynamic_parameter_name_is_valid, kind_from_name,
    kind_of,
    resolve::{Kinds, resolve_reference},
    state::MAX_SCHEMA_NODES,
};

/// The kinds one name's occurrences rule in. Once an occurrence cannot be
/// read, no kind can be ruled out.
#[derive(Clone, Copy, Default)]
struct DeclaredKinds {
    kinds: u8,
    unconstrained: bool,
}

impl DeclaredKinds {
    fn of_kind(kind: ValueKind) -> Self {
        Self {
            kinds: 1 << kind as u8,
            unconstrained: false,
        }
    }

    fn union(self, other: Self) -> Self {
        Self {
            kinds: self.kinds | other.kinds,
            unconstrained: self.unconstrained || other.unconstrained,
        }
    }

    /// The kinds schema for one name: `{"type": [names]}`, or `{}` when no
    /// kind can be ruled out — the plan's own reading of an unconstrained
    /// value, which every kind may claim.
    fn schema(self) -> Value {
        if self.unconstrained || self.kinds == 0 {
            return json!({});
        }
        let names: Vec<&'static str> = [
            ValueKind::Integer,
            ValueKind::Number,
            ValueKind::Boolean,
            ValueKind::Null,
            ValueKind::Array,
            ValueKind::Object,
            ValueKind::String,
        ]
        .into_iter()
        .filter(|kind| self.kinds & (1 << *kind as u8) != 0)
        .map(kind_name)
        .collect();
        json!({ "type": names })
    }
}

fn kind_name(kind: ValueKind) -> &'static str {
    match kind {
        ValueKind::Integer => "integer",
        ValueKind::Number => "number",
        ValueKind::Boolean => "boolean",
        ValueKind::Null => "null",
        ValueKind::Array => "array",
        ValueKind::Object => "object",
        ValueKind::String => "string",
    }
}

/// Collects the names a tool's schema declares and the kinds each rules in,
/// best effort within the planner's node budget. The names keep first-seen
/// order — the fold's grammar enforces schema property order, so the
/// synthesized schema must declare the names the way the tool's own schema
/// declared them.
struct Collector<'a> {
    root: &'a Value,
    names: Vec<(&'a str, DeclaredKinds)>,
    /// Local `$ref`s the root-position walk already followed.
    followed: HashSet<&'a str>,
    budget: usize,
    /// Whether every root position closes its object with
    /// `additionalProperties: false` and none declares `patternProperties` or
    /// `propertyNames`: the root then admits no name the walk did not
    /// collect, so the synthesized schema may keep the closure without
    /// refusing anything the original language held.
    closed: bool,
}

impl<'a> Collector<'a> {
    fn new(root: &'a Value) -> Self {
        Self {
            root,
            names: Vec::new(),
            followed: HashSet::new(),
            budget: MAX_SCHEMA_NODES,
            closed: true,
        }
    }

    fn spend(&mut self) -> bool {
        if self.budget == 0 {
            return false;
        }
        self.budget -= 1;
        true
    }

    /// Records one occurrence, keeping the name's first-seen position; the
    /// lookup scans the names collected so far, never more than the walk's
    /// node budget admits.
    fn record(&mut self, name: &'a str, kinds: DeclaredKinds) {
        match self
            .names
            .iter_mut()
            .find(|(declared, _)| *declared == name)
        {
            Some((_, declared)) => *declared = declared.union(kinds),
            None => self.names.push((name, kinds)),
        }
    }

    /// Names one root position declares: its `properties`, the members a
    /// root `const`/`enum` value holds, and — recursively — its `$ref` chain
    /// and its `allOf`/`anyOf`/`oneOf` members.
    fn collect(&mut self, schema: &'a Value) {
        if !self.spend() {
            // Past the node budget the walk saw only part of the root, so
            // no conclusion about every position holds.
            self.closed = false;
            return;
        }
        let Value::Object(object) = schema else {
            // A `false` position admits nothing, so it closes vacuously; any
            // other non-object admits everything.
            self.closed &= schema.as_bool() == Some(false);
            return;
        };
        // A position declaring `patternProperties` or `propertyNames` admits
        // names the collected declarations do not cover, and only an
        // `additionalProperties: false` closes; anything less leaves the
        // synthesized schema open, as the design's default.
        if object.contains_key("patternProperties")
            || object.contains_key("propertyNames")
            || !matches!(object.get("additionalProperties"), Some(Value::Bool(false)))
        {
            self.closed = false;
        }
        if let Some(reference) = object.get("$ref").and_then(Value::as_str)
            && self.followed.insert(reference)
            && let Ok(target) = resolve_reference(self.root, reference)
        {
            self.collect(target);
        }
        for keyword in ["const", "enum"] {
            let Some(values) = object.get(keyword) else {
                continue;
            };
            let values: &[Value] = match values {
                Value::Array(values) => values,
                other => std::slice::from_ref(other),
            };
            for value in values {
                self.declare_instance(value);
            }
        }
        if let Some(Value::Object(properties)) = object.get("properties") {
            for (name, schema) in properties {
                // A `false` occurrence forbids the name outright, so it
                // declares nothing to admit: collecting it would synthesize
                // the forbidden name back into the open grammar.
                if schema.as_bool() == Some(false) {
                    continue;
                }
                if declared_parameter_name_is_valid(name) {
                    let kinds = self.kinds_of_occurrence(schema);
                    self.record(name, kinds);
                }
            }
        }
        for keyword in ["allOf", "anyOf", "oneOf"] {
            if let Some(Value::Array(members)) = object.get(keyword) {
                for member in members {
                    self.collect(member);
                }
            }
        }
    }

    /// The members an exact instance of the root object holds, typed by each
    /// member's own kind: a root `const`/`enum` value names the arguments the
    /// root object takes, as a `properties` map names them by schema.
    fn declare_instance(&mut self, value: &'a Value) {
        if !self.spend() {
            return;
        }
        if let Value::Object(members) = value {
            for (name, member) in members {
                if declared_parameter_name_is_valid(name) {
                    self.record(name, DeclaredKinds::of_kind(kind_of(member)));
                }
            }
        }
    }

    /// The kinds one occurrence of a name rules in, mirroring how the planner
    /// types the node; [`None`] when no kind can be ruled out.
    fn kinds_of_occurrence(&mut self, schema: &'a Value) -> DeclaredKinds {
        self.kinds_of_node(schema, &mut HashSet::new())
            .unwrap_or(DeclaredKinds {
                kinds: 0,
                unconstrained: true,
            })
    }

    fn kinds_of_node(
        &mut self,
        schema: &'a Value,
        followed: &mut HashSet<&'a str>,
    ) -> Option<DeclaredKinds> {
        if !self.spend() {
            return None;
        }
        let Value::Object(object) = schema else {
            // `true`, `{}` once nothing types it, and anything the planner
            // cannot read: no kind can be ruled out.
            return None;
        };
        let mut kinds = DeclaredKinds::default();
        let mut typed = false;

        if let Some(schema_type) = object.get("type") {
            typed = true;
            let names: Vec<&str> = match schema_type {
                Value::String(name) => vec![name],
                Value::Array(names) => names.iter().map(Value::as_str).collect::<Option<_>>()?,
                _ => return None,
            };
            for name in names {
                kinds = kinds.union(DeclaredKinds::of_kind(kind_from_name(name).ok()?));
            }
        }

        for keyword in ["const", "enum"] {
            let Some(values) = object.get(keyword) else {
                continue;
            };
            typed = true;
            let values: &[Value] = match (keyword, values) {
                ("const", value) => std::slice::from_ref(value),
                ("enum", Value::Array(values)) => values,
                // An `enum` the schema did not spell as an array is one the
                // planner refuses; no kind can be ruled out.
                _ => return None,
            };
            for value in values {
                if !self.spend() {
                    return None;
                }
                kinds = kinds.union(DeclaredKinds::of_kind(kind_of(value)));
            }
        }

        for keyword in ["allOf", "anyOf", "oneOf"] {
            let Some(members) = object.get(keyword) else {
                continue;
            };
            typed = true;
            let Value::Array(members) = members else {
                return None;
            };
            for member in members {
                kinds = kinds.union(self.kinds_of_node(member, followed)?);
            }
        }

        if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
            typed = true;
            if followed.insert(reference) {
                let target = resolve_reference(self.root, reference).ok()?;
                kinds = kinds.union(self.kinds_of_node(target, followed)?);
            }
        }

        if !typed {
            // An untyped node is typed by the one kind its keywords imply;
            // none or several leave every kind possible.
            return Kinds::implied_by(object)
                .single()
                .map(DeclaredKinds::of_kind);
        }
        Some(kinds)
    }
}

/// Whether a tool's declared parameters are already the language its opening
/// would synthesize, so the open-tools re-plan cannot change what the engine
/// is asked for it: no name to declare and nothing to close. Conservative,
/// and exactly these shapes — `{}`, `{"type":"object"}`,
/// `{"type":"object","properties":{}}` and
/// `{"type":"object","additionalProperties":true}` — whose synthesized
/// grammar is today's no-schema pair; every other shape still opens and
/// reports.
pub(crate) fn is_trivially_open(schema: &Value) -> bool {
    let Value::Object(object) = schema else {
        return false;
    };
    let bare_object =
        || matches!(object.get("type"), Some(Value::String(kind)) if kind == "object");
    match object.len() {
        0 => true,
        1 => bare_object(),
        2 => {
            bare_object()
                && (matches!(object.get("properties"), Some(Value::Object(members)) if members.is_empty())
                    || matches!(object.get("additionalProperties"), Some(Value::Bool(true))))
        }
        _ => false,
    }
}

/// The schema a tool's arguments are opened to: its declared names, in the
/// order the schema first declared them, each typed by its declared kinds,
/// with no name required. A root every position closed keeps its
/// `additionalProperties: false`, which still forces no name while refusing
/// the names the tool never declared. `None` when no declared name survives
/// the filter, which is today's no-schema pair.
pub(crate) fn opened_schema(schema: &Value) -> Option<Value> {
    let mut collector = Collector::new(schema);
    collector.collect(schema);
    if collector.names.is_empty() {
        return None;
    }
    // A `serde_json` `Map` is insertion-ordered under the workspace's
    // `preserve_order`, so the wire form declares the names in this order —
    // which the object grammar on the other side enforces.
    let mut properties = Map::new();
    for (name, kinds) in &collector.names {
        properties.insert(name.to_string(), kinds.schema());
    }
    if collector.closed {
        Some(json!({
            "type": "object",
            "properties": properties,
            "additionalProperties": false,
        }))
    } else {
        Some(json!({
            "type": "object",
            "properties": properties,
        }))
    }
}

/// A root `anyOf`/`oneOf` with exactly one branch means the same as an `allOf`
/// holding it, so under relaxed planning the branch moves into the root's
/// `allOf` (created when absent) and the union goes away. The rewrite is
/// exact, so nothing is reported — unless the merged root would hit the
/// converter's boundary refusal, which is skipped: the planner then refuses
/// the original root union and the tool opens on the first attempt, rather
/// than planning unreported and serving only after the engine refuses the
/// merge. A malformed `allOf` beside it is left for the strict planner to
/// refuse; a multi-branch union is never rewritten.
pub(crate) fn rewrite_single_branch_union(schema: &mut Value) {
    let Value::Object(object) = schema else {
        return;
    };
    for keyword in ["anyOf", "oneOf"] {
        if !matches!(object.get(keyword), Some(Value::Array(members)) if members.len() == 1) {
            continue;
        }
        if !matches!(object.get("allOf"), None | Some(Value::Array(_))) {
            continue;
        }
        if merged_root_refuses(object, keyword) {
            continue;
        }
        let Some(Value::Array(mut members)) = object.remove(keyword) else {
            continue;
        };
        let branch = members.swap_remove(0);
        match object.get_mut("allOf") {
            Some(Value::Array(all_of)) => all_of.push(branch),
            _ => {
                object.insert("allOf".to_string(), Value::Array(vec![branch]));
            }
        }
    }
}

/// Whether moving the single `keyword` branch into the root's `allOf` hits
/// the converter's boundary refusal: the root's own half, and each member
/// its `allOf` already holds, are checked pairwise against the branch — the
/// sides the converter reads once its flatten groups them. Anything the
/// check cannot prove safe keeps the union, so the planner refuses the root
/// and the tool opens on the first attempt.
fn merged_root_refuses(object: &Map<String, Value>, keyword: &str) -> bool {
    let Some(branch) = object
        .get(keyword)
        .and_then(Value::as_array)
        .and_then(|members| members.first())
        .and_then(Value::as_object)
    else {
        return false;
    };
    let mut base = object.clone();
    base.remove(keyword);
    base.remove("allOf");
    if flatten_refuses_boundaries(&base, branch) {
        return true;
    }
    matches!(object.get("allOf"), Some(Value::Array(members)) if members
        .iter()
        .filter_map(Value::as_object)
        .any(|member| flatten_refuses_boundaries(member, branch)))
}

/// The converter's boundary check over the two sides a flatten merges
/// (`CheckFlattenPreservesBoundaries`, `xgrammar.patch`): a side
/// that closes its object must still list every name the other side
/// declares, a side that closes its array must still list every
/// `prefixItems` the other side sets, and a restricting
/// `unevaluatedProperties` cannot be flattened under at all.
fn flatten_refuses_boundaries(base: &Map<String, Value>, branch: &Map<String, Value>) -> bool {
    let sides = [base, branch];
    let mut object_closed = [false, false];
    let mut array_closed = [false, false];
    let mut pattern_properties = 0;
    let mut prefix_items = 0;
    for (index, side) in sides.iter().enumerate() {
        if side
            .get("additionalProperties")
            .is_some_and(|value| !subschema_is_no_op(value))
        {
            object_closed[index] = true;
        }
        for keyword in ["items", "additionalItems", "unevaluatedItems"] {
            if side
                .get(keyword)
                .is_some_and(|value| !subschema_is_no_op(value))
            {
                array_closed[index] = true;
            }
        }
        pattern_properties += usize::from(side.contains_key("patternProperties"));
        prefix_items += usize::from(side.contains_key("prefixItems"));
    }
    let declared = [
        declared_property_names(base),
        declared_property_names(branch),
    ];
    let all_names: BTreeSet<&str> = declared[0].union(&declared[1]).copied().collect();
    for (index, side) in sides.iter().enumerate() {
        if side
            .get("unevaluatedProperties")
            .is_some_and(|value| !subschema_is_no_op(value))
        {
            return true;
        }
        if object_closed[index] {
            if pattern_properties > usize::from(side.contains_key("patternProperties")) {
                return true;
            }
            if all_names.iter().any(|name| !declared[index].contains(name)) {
                return true;
            }
        }
        if array_closed[index] && prefix_items > usize::from(side.contains_key("prefixItems")) {
            return true;
        }
    }
    false
}

/// Every property name a side puts in scope (`DeclaredPropertyNames`,
/// `xgrammar.patch`): its own `properties`, and anything its
/// applicators declare, since a flattened applicator names a property just as
/// a sibling `properties` does. A `$ref` is not seen through, matching the
/// converter.
fn declared_property_names(side: &Map<String, Value>) -> BTreeSet<&str> {
    let mut names = BTreeSet::new();
    if let Some(properties) = side.get("properties").and_then(Value::as_object) {
        names.extend(properties.keys().map(String::as_str));
    }
    for applicator in ["anyOf", "oneOf", "allOf"] {
        let Some(branches) = side.get(applicator).and_then(Value::as_array) else {
            continue;
        };
        for branch in branches {
            if let Some(branch) = branch.as_object() {
                names.extend(declared_property_names(branch));
            }
        }
    }
    names
}

/// Whether a subschema imposes nothing (`SubschemaIsNoOp`,
/// `xgrammar.patch`): a boolean is its own truth, and an object
/// imposes nothing while no paired conditional sits on it and every key it
/// holds is pure annotation or bookkeeping.
fn subschema_is_no_op(subschema: &Value) -> bool {
    match subschema {
        Value::Bool(truth) => *truth,
        Value::Object(object) => {
            if object.contains_key("if")
                && (object.contains_key("then") || object.contains_key("else"))
            {
                return false;
            }
            object.keys().all(|key| {
                matches!(
                    key.as_str(),
                    "title"
                        | "description"
                        | "default"
                        | "examples"
                        | "$comment"
                        | "readOnly"
                        | "writeOnly"
                        | "deprecated"
                        | "$id"
                        | "$schema"
                        | "$anchor"
                        | "$vocabulary"
                        | "$dynamicAnchor"
                        | "$recursiveAnchor"
                        | "enumDescriptions"
                        | "id"
                        | "$defs"
                        | "definitions"
                        | "if"
                        | "then"
                        | "else"
                )
            })
        }
        _ => false,
    }
}

/// Whether the root, after its `$ref` chain and `allOf` members, carries a
/// `propertyNames` the parameter-tag reader cannot read back: one that is not
/// an `enum`/`const` whose every value is a key the grammar spells (see
/// [`spells_as_a_key_in_every_style`]). An all-spellable `enum`/`const` names
/// keys the reader takes back verbatim, so the strict plan's own enforcement
/// stays and the tool does not open; a pattern the planner cannot prove
/// spellable, a mixed combo, anything else admits names the reader cannot
/// attribute, so the tool is opened even though the plan itself succeeds.
pub(crate) fn has_root_property_names(schema: &Value) -> bool {
    fn visits(schema: &Value, root: &Value, seen: &mut HashSet<*const Value>) -> bool {
        if !seen.insert(std::ptr::from_ref(schema)) {
            return false;
        }
        let Value::Object(object) = schema else {
            return false;
        };
        if object
            .get("propertyNames")
            .is_some_and(admits_an_unreadable_name)
        {
            return true;
        }
        if let Some(reference) = object.get("$ref").and_then(Value::as_str)
            && let Ok(target) = resolve_reference(root, reference)
            && visits(target, root, seen)
        {
            return true;
        }
        if let Some(Value::Array(members)) = object.get("allOf") {
            for member in members {
                if visits(member, root, seen) {
                    return true;
                }
            }
        }
        false
    }
    visits(schema, schema, &mut HashSet::new())
}

/// Whether one `propertyNames` schema admits a name the parameter-tag reader
/// cannot read back: only an `enum`/`const` whose every value is a string
/// every XML style's grammar can spell as a key (see
/// [`spells_as_a_key_in_every_style`]) names keys the reader takes back
/// verbatim; an empty `enum` names none at all, which is readable the same
/// way. A pattern, a value that is not such a string, a `propertyNames` with
/// neither keyword: all keep today's opening.
fn admits_an_unreadable_name(names: &Value) -> bool {
    let Value::Object(names) = names else {
        return true;
    };
    let spells = |value: &Value| value.as_str().is_some_and(spells_as_a_key_in_every_style);
    match names.get("const") {
        Some(value) => !spells(value),
        None => match names.get("enum") {
            Some(Value::Array(values)) => values.iter().any(|value| !spells(value)),
            _ => true,
        },
    }
}

/// Whether the patched xgrammar spells `name` as a `propertyNames` key in
/// every XML style. The plan does not know the spec's style, and a value the
/// style cannot spell fails the grammar compile, so this is the intersection
/// of the styles' key alphabets: the `qwen_xml` one
/// ([`dynamic_parameter_name_is_valid`]) without a quote (the `name="KEY"`
/// styles), a leading slash (a MiniMax-M3 closing tag), the DSML bar U+FF5C, or
/// MiniMax-M3's reserved `invoke name="` start; and, since a stripping reader
/// would read it as another name, not one that ends in whitespace.
fn spells_as_a_key_in_every_style(name: &str) -> bool {
    dynamic_parameter_name_is_valid(name)
        && !name.ends_with(char::is_whitespace)
        && !name.contains(['"', '\u{ff5c}'])
        && !name.starts_with('/')
        && !name.starts_with("invoke name=\"")
}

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

//! How a channelled layout spells one top-level argument value.
//!
//! Muse's template writes a string value bare and every other type as JSON,
//! so a value schema splits into a bare-string part, which the fold spells as
//! text up to the parameter's close tag, and a JSON part the compiler builds.
//! The bare part can hold only a `const` or an `enum` of strings, and the
//! parameters object only its `properties`, `required`,
//! `additionalProperties`, and a property count when every declared property
//! is required; every other keyword there is dropped and reported,
//! so a strict tool carrying one is refused instead of served unenforced.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::unenforceable::{DroppedConstraint, DroppedConstraintSource, subschemas};
use crate::{
    constrain::ToolSchema,
    envelope::HarmonyEnvelope,
    value::{JsonType, ref_index, resolve_ref, schema_types},
};

/// What a bare string value may be.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BareString {
    Any,
    Literals(Vec<String>),
}

/// A value schema's two spellings; neither is set only when nothing
/// satisfies the schema.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Split {
    pub(crate) bare: Option<BareString>,
    pub(crate) json: Option<Value>,
}

/// Unions nest through `$ref`s, which may cycle.
const MAX_UNION_DEPTH: usize = 16;

/// The keywords of a bare string the fold cannot spell.
const UNSPELLED: [&str; 6] = [
    "pattern",
    "format",
    "minLength",
    "maxLength",
    "allOf",
    "not",
];

const UNSPELLED_REASON: &str =
    "a bare value is free text up to its close tag; only a string const or enum is spelled";

const FALSE_REASON: &str = "no value satisfies a `false` schema";

const DEPTH_REASON: &str = "unions nested past the fold's depth are spelled as free text";

const GHOST_REASON: &str = "a required name with no declared property has no tag to spell";

const HARMONY_REF_SIBLING_REASON: &str =
    "a reference is spelled as its target alone, so a keyword beside it holds nothing";

const HARMONY_UNSATISFIABLE_REASON: &str =
    "no value satisfies an empty enum, or a const its sibling enum does not list";

const HARMONY_NO_SPELLING_REASON: &str =
    "no listed value has a type the schema admits, so the value has no spelling";

const HARMONY_LITERAL_REASON: &str = "a bare literal holding a parameter or call delimiter ends the value or the call where it is written";

const HARMONY_SHADOW_REASON: &str = "a value's JSON part resolves definitions against the parameters' own, so one the value redefines reads differently there";

const HARMONY_ROOT_TYPE_REASON: &str =
    "a Harmony call's arguments are one tag per parameter, an object, whatever the root type names";

/// The longest parameter name a Harmony tag spells; the fold's name pattern
/// grows with it.
const MAX_HARMONY_NAME_BYTES: usize = 512;

const HARMONY_NAME_REASON: &str = "a parameter tag cannot spell an empty name, one holding a quote or a call close, or one past 512 bytes";

/// The longest call recipient, in bytes, the Harmony walker reads as one.
pub(crate) const HARMONY_MAX_RECIPIENT_BYTES: usize = 512;

const HARMONY_COUNT_REASON: &str =
    "two mandatory extra parameter tags could name one parameter, which a Harmony call reads once";

const HARMONY_UNION_REASON: &str =
    "a union value is spelled by its branches alone, so a keyword beside them holds nothing";

const HARMONY_ONE_OF_REASON: &str = "oneOf branches that take the same bare text cannot be told apart, so the text is held to any of them";

const HARMONY_ESCAPED_REF_REASON: &str = "the fold follows a definition reference by its text, so one whose name needs pointer escapes is spelled as free text";

const HARMONY_OTHER_REF_REASON: &str = "the checks that report what a value's tags drop follow only `$defs` and `definitions` references";

const HARMONY_REF_REASON: &str = "a value's tags resolve only `$defs`, `definitions` and `$id` references; another pointer is spelled as free text";

/// The root keywords beside a `$ref` that the referenced object, inlined,
/// keeps holding: definitions, annotations, and the object type.
const ROOT_REF_KEPT: [&str; 9] = [
    "$ref",
    "$defs",
    "definitions",
    "type",
    "title",
    "description",
    "$schema",
    "$id",
    "$comment",
];

/// The keywords that constrain a value, which [`split`] passes over beside a
/// union it follows.
const VALUE_KEYWORDS: [&str; 40] = [
    "type",
    "enum",
    "const",
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "properties",
    "additionalProperties",
    "unevaluatedProperties",
    "patternProperties",
    "propertyNames",
    "minProperties",
    "maxProperties",
    "required",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "items",
    "prefixItems",
    "additionalItems",
    "unevaluatedItems",
    "minItems",
    "maxItems",
    "uniqueItems",
    "contains",
    "minContains",
    "maxContains",
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
    "pattern",
    "minLength",
    "maxLength",
    "format",
];

/// The validation keywords of the parameters object the fold does not spell:
/// it writes one tag per property, by name.
const ROOT_UNSPELLED: [&str; 17] = [
    "allOf",
    "anyOf",
    "oneOf",
    "not",
    "if",
    "then",
    "else",
    "enum",
    "const",
    "minProperties",
    "maxProperties",
    "patternProperties",
    "propertyNames",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
    "unevaluatedProperties",
];

const ROOT_REASON: &str =
    "the parameters are one tag per declared property; no other object keyword is spelled";

/// The most extra parameter tags a property count is spelled with, each one a
/// copy of the extra tag in the grammar.
const MAX_SPELLED_EXTRAS: u64 = 32;

/// How many extra (undeclared) parameter tags the parameters object takes,
/// as `(min, max)`, or `None` when its property count cannot be spelled: only
/// with every declared property required is the count of extras exact.
pub(crate) fn extra_count(parameters: &Value) -> Option<(usize, Option<usize>)> {
    let declared = parameters
        .get("properties")
        .and_then(Value::as_object)
        .map_or(0, Map::len) as u64;
    let closed = parameters.get("additionalProperties") == Some(&Value::Bool(false));
    let min = parameters.get("minProperties").and_then(Value::as_u64);
    let max = parameters.get("maxProperties").and_then(Value::as_u64);
    if min.is_none() && max.is_none() {
        return Some((0, closed.then_some(0)));
    }
    let required: BTreeSet<&str> = parameters
        .get("required")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .collect();
    let all_required = parameters
        .get("properties")
        .and_then(Value::as_object)
        .is_none_or(|properties| properties.keys().all(|k| required.contains(k.as_str())));
    let lo = min.unwrap_or(0).saturating_sub(declared);
    let hi = match (max, closed) {
        (Some(max), _) => Some(
            max.checked_sub(declared)?
                .min(if closed { 0 } else { u64::MAX }),
        ),
        (None, true) => Some(0),
        (None, false) => None,
    };
    let spelled = all_required
        && lo <= MAX_SPELLED_EXTRAS
        && hi.is_none_or(|hi| lo <= hi && hi <= MAX_SPELLED_EXTRAS);
    spelled.then(|| (lo as usize, hi.map(|hi| hi as usize)))
}

pub(crate) fn split(schema: &Value, index: &BTreeMap<String, Value>) -> Split {
    split_at(schema, index, 0)
}

fn split_at(schema: &Value, index: &BTreeMap<String, Value>, depth: usize) -> Split {
    let schema = resolve_ref(schema, index);
    if schema == &Value::Bool(false) {
        return Split {
            bare: None,
            json: None,
        };
    }
    if let Some((key, branches)) = union(schema).filter(|_| depth < MAX_UNION_DEPTH) {
        let mut bare = None;
        let mut json = Vec::new();
        for branch in branches {
            let part = split_at(branch, index, depth + 1);
            bare = merge(bare, part.bare);
            json.extend(part.json);
        }
        let json = match json.len() {
            0 => None,
            1 => json.pop(),
            _ => Some(Value::Object(Map::from_iter([(
                key.to_string(),
                Value::Array(json),
            )]))),
        };
        return Split { bare, json };
    }
    let types = schema_types(schema);
    if types.is_empty() {
        return Split {
            bare: Some(BareString::Any),
            json: None,
        };
    }
    let others: Vec<JsonType> = types
        .iter()
        .copied()
        .filter(|t| *t != JsonType::String)
        .collect();
    Split {
        bare: types
            .contains(&JsonType::String)
            .then(|| literals(schema))
            .filter(|bare| *bare != BareString::Literals(Vec::new())),
        json: (!others.is_empty()).then(|| without_strings(schema, &others)),
    }
}

fn union(schema: &Value) -> Option<(&'static str, &Vec<Value>)> {
    ["anyOf", "oneOf"].into_iter().find_map(|key| {
        schema
            .get(key)
            .and_then(Value::as_array)
            .filter(|branches| !branches.is_empty())
            .map(|branches| (key, branches))
    })
}

fn literals(schema: &Value) -> BareString {
    if let Some(constant) = schema.get("const") {
        return BareString::Literals(constant.as_str().map(str::to_string).into_iter().collect());
    }
    match schema.get("enum").and_then(Value::as_array) {
        Some(values) => BareString::Literals(
            values
                .iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect(),
        ),
        None => BareString::Any,
    }
}

fn merge(a: Option<BareString>, b: Option<BareString>) -> Option<BareString> {
    match (a, b) {
        (None, x) | (x, None) => x,
        (Some(BareString::Literals(mut a)), Some(BareString::Literals(b))) => {
            a.extend(b.into_iter().filter(|v| !a.contains(v)).collect::<Vec<_>>());
            Some(BareString::Literals(a))
        }
        _ => Some(BareString::Any),
    }
}

/// `schema` narrowed to its non-string types.
fn without_strings(schema: &Value, others: &[JsonType]) -> Value {
    let mut narrowed = schema.clone();
    if let Some(values) = narrowed.get_mut("enum").and_then(Value::as_array_mut) {
        values.retain(|v| !v.is_string());
    }
    if narrowed.get("type").is_some() {
        let names: Vec<Value> = others.iter().map(|t| json!(type_name(*t))).collect();
        narrowed["type"] = match names.as_slice() {
            [one] => one.clone(),
            _ => Value::Array(names),
        };
    }
    narrowed
}

fn type_name(t: JsonType) -> &'static str {
    match t {
        JsonType::Boolean => "boolean",
        JsonType::Integer => "integer",
        JsonType::Number => "number",
        JsonType::String => "string",
        JsonType::Null => "null",
        JsonType::Array => "array",
        JsonType::Object => "object",
    }
}

/// `schema` with the root's definitions, so a JSON part's `$ref`s resolve
/// in the compiler.
pub(crate) fn with_definitions(schema: Value, root: &Value) -> Value {
    let Value::Object(mut fields) = schema else {
        return schema;
    };
    for key in ["$defs", "definitions"] {
        if let Some(defs) = root.get(key) {
            fields.entry(key).or_insert_with(|| defs.clone());
        }
    }
    Value::Object(fields)
}

/// Drops the keywords the fold cannot spell: the parameters object's own,
/// and those of every top-level value position, through `$ref`s and unions,
/// that admits a string; and reports a value position nothing satisfies.
pub(crate) fn drop_unspelled(tool: &mut ToolSchema) -> Vec<DroppedConstraint> {
    let Some(parameters) = tool.parameters.as_mut() else {
        return Vec::new();
    };
    let mut values: Vec<(String, Vec<String>)> = parameters
        .get("properties")
        .and_then(Value::as_object)
        .map(Map::keys)
        .into_iter()
        .flatten()
        .map(|name| (name.clone(), vec!["properties".into(), name.clone()]))
        .collect();
    if parameters
        .get("additionalProperties")
        .is_some_and(Value::is_object)
    {
        values.push((
            "additionalProperties".into(),
            vec!["additionalProperties".into()],
        ));
    }
    let counted = extra_count(parameters).is_some();
    let root: Vec<&'static str> = ROOT_UNSPELLED
        .into_iter()
        .filter(|k| !(counted && matches!(*k, "minProperties" | "maxProperties")))
        .collect();
    let index = ref_index(parameters);
    let ghosts = ghost_required(parameters);
    let mut deep = Vec::new();
    let mut groups = vec![(
        String::new(),
        vec![Vec::new()],
        &root[..],
        ROOT_REASON,
        false,
    )];
    for (name, pointer) in values {
        let unsatisfiable = resolve(parameters, &pointer).is_some_and(|schema| {
            let Split { bare, json } = split(schema, &index);
            bare.is_none() && json.is_none()
        });
        let mut sites = BTreeSet::new();
        let mut too_deep = false;
        bare_sites(parameters, pointer, 0, &index, &mut sites, &mut too_deep);
        if too_deep {
            deep.push(name.clone());
        }
        groups.push((
            name,
            sites.into_iter().collect(),
            &UNSPELLED[..],
            UNSPELLED_REASON,
            unsatisfiable,
        ));
    }
    let report = |parameter: &String, keyword, reason| {
        DroppedConstraint::new(
            DroppedConstraintSource::ToolParameters,
            tool.name.clone(),
            parameter.clone(),
            keyword,
            reason,
        )
    };
    let mut dropped: Vec<_> = ghosts
        .iter()
        .map(|ghost| report(ghost, "required", GHOST_REASON))
        .collect();
    dropped.extend(deep.iter().map(|name| report(name, "anyOf", DEPTH_REASON)));
    for (name, sites, keywords, reason, unsatisfiable) in groups {
        if unsatisfiable {
            dropped.push(report(&name, "false", FALSE_REASON));
        }
        for site in sites {
            let Some(Value::Object(schema)) = resolve_mut(parameters, &site) else {
                continue;
            };
            for &keyword in keywords {
                if schema.remove(keyword).is_some() {
                    dropped.push(report(&name, keyword, reason));
                }
            }
        }
    }
    dropped
}

/// The pointers of the schemas below `pointer` that [`split`] spells bare.
/// Only a local `#/` reference has a pointer to edit; [`resolve_ref`]'s
/// `$id` forms are left as they are.
fn bare_sites(
    root: &Value,
    pointer: Vec<String>,
    depth: usize,
    index: &BTreeMap<String, Value>,
    sites: &mut BTreeSet<Vec<String>>,
    too_deep: &mut bool,
) {
    let Some(schema) = resolve(root, &pointer) else {
        return;
    };
    if depth >= MAX_UNION_DEPTH {
        *too_deep = true;
        return;
    }
    if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
        if let Some(target) = reference.strip_prefix("#/") {
            let target = target
                .split('/')
                .map(|s| s.replace("~1", "/").replace("~0", "~"))
                .collect();
            bare_sites(root, target, depth + 1, index, sites, too_deep);
        }
        return;
    }
    if let Some((key, branches)) = union(schema) {
        // The union's own keywords constrain the strings its bare branch spells.
        if split(schema, index).bare.is_some() {
            sites.insert(pointer.clone());
        }
        for at in 0..branches.len() {
            let mut branch = pointer.clone();
            branch.extend([key.to_string(), at.to_string()]);
            bare_sites(root, branch, depth + 1, index, sites, too_deep);
        }
        return;
    }
    let types = schema_types(schema);
    if types.is_empty() || types.contains(&JsonType::String) {
        sites.insert(pointer);
    }
}

/// The most schema nodes planning one request's Harmony tools may build:
/// every `split` of a value (the fold's, once per parameter order, and the
/// unsatisfiable check's), the `split` [`bare_sites`] runs at each union it
/// reaches, once per path, and the definitions the fold copies into every
/// JSON part, times the copies the grammar holds. A union whose branches
/// share a `$ref` is split once per path, and each leaf copies its target,
/// so a small schema can cost its branch count raised to
/// [`MAX_UNION_DEPTH`], or a large definition times its uses. The reference
/// index and parameter tag charges draw on it too. A request past it is
/// refused, and served without a grammar when it promises nothing.
pub(crate) const HARMONY_SPLIT_BUDGET: usize = 1 << 20;

/// Charges `budget` with the nodes planning `tool`'s values on a Harmony
/// surface builds, and returns the first value that overdraws it, leaving
/// `budget` as it was. The fold spells each value once per parameter order,
/// the extra tag once per extra it allows, and the grammar holds the calls
/// twice when `repeated`. The count is memoized per schema and depth, so it
/// costs what the schema holds.
pub(crate) fn harmony_split_overdraw(
    tool: &ToolSchema,
    repeated: bool,
    budget: &mut usize,
) -> Option<String> {
    let parameters = tool.parameters.as_ref()?;
    let index = ref_index(parameters);
    let mut cost = SplitCost {
        root: parameters,
        index: &index,
        split: HashMap::new(),
        walk: HashMap::new(),
        nodes: HashMap::new(),
    };
    let values = value_pointers(parameters);
    let declared: Vec<&String> = values
        .iter()
        .filter(|(_, pointer)| pointer[0] == "properties")
        .map(|(name, _)| name)
        .collect();
    let orders = if declared.is_sorted() { 1 } else { 2 };
    let calls: usize = if repeated { 2 } else { 1 };
    // The fold's copies, and one more while each part is encoded. The extra
    // tag follows the order alternation, once per extra the count allows, as
    // `harmony_tags_overdraw` counts it.
    let copies = orders * calls + 1;
    let extras = match extra_count(parameters) {
        Some((_, Some(max))) => max,
        Some((min, None)) => min + 1,
        None => 1,
    };
    let mut spent = 0usize;
    for (name, pointer) in &values {
        let Some(schema) = resolve(parameters, pointer) else {
            continue;
        };
        let (copies, repeats) = if pointer[0] == "additionalProperties" {
            (calls + 1, extras)
        } else {
            (copies, 1)
        };
        let (split, _) = cost.split(schema, 0);
        let definitions = match reached_definitions(schema, &index) {
            Some(reached) => reached
                .iter()
                .filter_map(|key| index.get(key))
                .map(|definition| cost.nodes(definition))
                .fold(0usize, usize::saturating_add),
            None => ["$defs", "definitions"]
                .into_iter()
                .filter_map(|key| parameters.get(key))
                .map(|definitions| cost.nodes(definitions))
                .fold(0usize, usize::saturating_add),
        };
        let charge = split
            .saturating_add(definitions)
            .saturating_mul(copies)
            .saturating_mul(repeats)
            .saturating_add(split)
            .saturating_add(cost.walk(schema, 0));
        spent = spent.saturating_add(charge);
        if spent > *budget {
            return Some(name.clone());
        }
    }
    *budget -= spent;
    None
}

/// The `$defs` and `definitions` entries `schema` reaches through local
/// `$ref`s, transitively, by their [`ref_index`] keys; `None` when it holds a
/// reference of another form, or one that names no entry, which only every
/// definition is sure to keep.
fn reached_definitions(
    schema: &Value,
    index: &BTreeMap<String, Value>,
) -> Option<BTreeSet<String>> {
    let mut reached = BTreeSet::new();
    let mut pending = vec![schema];
    while let Some(node) = pending.pop() {
        match node {
            Value::Object(fields) => {
                if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                    let key = definition_key(reference)?;
                    let definition = index.get(&key)?;
                    if reached.insert(key) {
                        pending.push(definition);
                    }
                }
                pending.extend(fields.values());
            }
            Value::Array(items) => pending.extend(items),
            _ => {}
        }
    }
    Some(reached)
}

/// `root`'s definitions cut to those `schema` reaches, for a Harmony JSON
/// part that copies them in: one it never reaches is weight the compiler
/// never reads. Every definition stays when `schema` holds a reference this
/// cannot follow.
pub(crate) fn reached_root(schema: &Value, root: &Value, index: &BTreeMap<String, Value>) -> Value {
    let Some(reached) = reached_definitions(schema, index) else {
        return Value::Object(
            ["$defs", "definitions"]
                .into_iter()
                .filter_map(|key| Some((key.to_string(), root.get(key)?.clone())))
                .collect(),
        );
    };
    let mut kept = Map::new();
    for key in ["$defs", "definitions"] {
        let Some(definitions) = root.get(key).and_then(Value::as_object) else {
            continue;
        };
        let used: Map<String, Value> = definitions
            .iter()
            .filter(|(name, _)| reached.contains(&format!("#/{key}/{name}")))
            .map(|(name, definition)| (name.clone(), definition.clone()))
            .collect();
        if !used.is_empty() {
            kept.insert(key.to_string(), Value::Object(used));
        }
    }
    Value::Object(kept)
}

/// The bytes of a string or an object key one budget unit stands for, so a
/// long string costs what copying it costs, not one node.
const BYTES_PER_UNIT: usize = 32;

/// The most a request's Harmony tool schemas may weigh, in [`own_weight`]
/// units, before the planner folds them: past it the grammar would be too
/// large to send, and the planner's own passes too costly to run inline.
pub(crate) const HARMONY_SCHEMA_LIMIT: usize = 1 << 20;

/// What `tool`'s parameter schema weighs, every node by [`own_weight`].
pub(crate) fn harmony_schema_weight(tool: &ToolSchema) -> usize {
    let mut weight = 0usize;
    let mut pending: Vec<&Value> = tool.parameters.iter().collect();
    while let Some(node) = pending.pop() {
        weight = weight.saturating_add(own_weight(node));
        match node {
            Value::Object(fields) => pending.extend(fields.values()),
            Value::Array(items) => pending.extend(items),
            _ => {}
        }
    }
    weight
}

/// What copying `value` alone costs, its children aside: one unit, and one
/// per [`BYTES_PER_UNIT`] of its text or its keys.
fn own_weight(value: &Value) -> usize {
    let text = match value {
        Value::String(text) => text.len(),
        Value::Object(fields) => fields.keys().map(String::len).sum(),
        _ => 0,
    };
    1 + text / BYTES_PER_UNIT
}

/// The nodes the fold writes around each parameter tag of a Harmony call:
/// its separator, its `tag` with begin and end, its value's wrapper, and an
/// `optional` around it, with their keys.
const HARMONY_TAG_NODES: usize = 24;

/// Charges `budget` with the grammar the fold writes around `tool`'s
/// parameters, whatever their schemas: a tag per declared parameter, once per
/// parameter order, and one per extra a count allows, each named in its
/// begin text, times the copies the grammar holds. A tool whose values are
/// free (`free`) writes its declared names once when its object is closed,
/// and one extra tag otherwise. Returns whether that overdraws `budget`,
/// leaving it as it was.
pub(crate) fn harmony_tags_overdraw(
    tool: &ToolSchema,
    free: bool,
    repeated: bool,
    budget: &mut usize,
) -> bool {
    let empty = Value::Object(Map::new());
    let parameters = tool.parameters.as_ref().unwrap_or(&empty);
    let names: Vec<&String> = parameters
        .get("properties")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(Map::keys)
        .collect();
    let closed = parameters.get("additionalProperties") == Some(&Value::Bool(false));
    let named: usize = names
        .iter()
        .map(|name| HARMONY_TAG_NODES + name.len() / BYTES_PER_UNIT)
        .fold(0, usize::saturating_add);
    let tags = if free {
        if closed && !names.is_empty() {
            named
        } else {
            HARMONY_TAG_NODES
        }
    } else {
        let orders = if names.is_sorted() { 1 } else { 2 };
        let extras = match extra_count(parameters) {
            Some((_, Some(max))) => max,
            Some((min, None)) => min + 1,
            None if closed => 0,
            None => 1,
        };
        // Each extra tag's name pattern excludes every declared name, about
        // twenty bytes of pattern per byte of name.
        let pattern = names
            .iter()
            .map(|name| name.len())
            .fold(0usize, usize::saturating_add)
            .saturating_mul(20)
            / BYTES_PER_UNIT;
        named
            .saturating_mul(orders)
            .saturating_add(extras.saturating_mul(HARMONY_TAG_NODES.saturating_add(pattern)))
    };
    let copies: usize = if repeated { 2 } else { 1 } + 1;
    let charge = tags
        .saturating_add(HARMONY_TAG_NODES + tool.name.len() / BYTES_PER_UNIT)
        .saturating_mul(copies);
    match budget.checked_sub(charge) {
        Some(left) => {
            *budget = left;
            false
        }
        None => true,
    }
}

/// How many times planning one Harmony tool builds its [`ref_index`]: the
/// root inlining, the reference scope, the split budget, the union checks,
/// the shared drops, and the fold.
const HARMONY_INDEX_BUILDS: usize = 6;

/// Charges `budget` with the nodes planning `tool` copies into its
/// [`ref_index`], before anything builds one, and whether that overdraws it,
/// leaving `budget` as it was. An index copies each `$id` node's subtree, so
/// nested ids around a large value copy it once per id.
pub(crate) fn harmony_index_overdraw(tool: &ToolSchema, budget: &mut usize) -> bool {
    let Some(parameters) = &tool.parameters else {
        return false;
    };
    let charge = ref_index_cost(parameters).saturating_mul(HARMONY_INDEX_BUILDS);
    match budget.checked_sub(charge) {
        Some(left) => {
            *budget = left;
            false
        }
        None => true,
    }
}

/// `schema`'s [`ref_index`] when the nodes building it copies fit `budget`,
/// charged to it, else no index, so references read as untyped: a reader
/// that builds one index per tool it reads holds no more than the budget.
pub(crate) fn bounded_ref_index(schema: &Value, budget: &mut usize) -> BTreeMap<String, Value> {
    match budget.checked_sub(ref_index_cost(schema)) {
        Some(left) => {
            *budget = left;
            ref_index(schema)
        }
        None => BTreeMap::new(),
    }
}

/// The nodes [`ref_index`] copies from `schema`, counted without copying:
/// each definition, and each `$id` node once per key it files under.
fn ref_index_cost(schema: &Value) -> usize {
    fn size(node: &Value, ids: &mut usize) -> usize {
        let children: usize = match node {
            Value::Array(items) => items
                .iter()
                .map(|item| size(item, ids))
                .fold(0, usize::saturating_add),
            Value::Object(fields) => fields
                .values()
                .map(|field| size(field, ids))
                .fold(0, usize::saturating_add),
            _ => 0,
        };
        let total = children.saturating_add(own_weight(node));
        if node.get("$id").is_some_and(Value::is_string) {
            *ids = ids.saturating_add(total.saturating_mul(3));
        }
        total
    }
    let mut ids = 0;
    let mut cost = 0usize;
    size(schema, &mut ids);
    for key in ["$defs", "definitions"] {
        if let Some(definitions) = schema.get(key).and_then(Value::as_object) {
            for definition in definitions.values() {
                cost = cost.saturating_add(size(definition, &mut 0));
            }
        }
    }
    cost.saturating_add(ids)
}

/// Each top-level value position, by name, with its pointer in the
/// parameters object.
fn value_pointers(parameters: &Value) -> Vec<(String, Vec<String>)> {
    let mut values: Vec<(String, Vec<String>)> = parameters
        .get("properties")
        .and_then(Value::as_object)
        .into_iter()
        .flat_map(Map::keys)
        .map(|name| (name.clone(), vec!["properties".into(), name.clone()]))
        .collect();
    if parameters
        .get("additionalProperties")
        .is_some_and(Value::is_object)
    {
        values.push((
            "additionalProperties".into(),
            vec!["additionalProperties".into()],
        ));
    }
    values
}

/// A local `$ref`'s pointer below the document root.
fn reference_pointer(reference: &str) -> Option<Vec<String>> {
    let target = reference.strip_prefix("#/")?;
    Some(
        target
            .split('/')
            .map(|s| s.replace("~1", "/").replace("~0", "~"))
            .collect(),
    )
}

/// How many bare literals a [`split`] holds, as [`merge`] counts them.
#[derive(Debug, Clone, Copy)]
enum BareCount {
    Never,
    Literals(usize),
    Any,
}

/// What [`split_at`] and [`bare_sites`] cost, memoized.
struct SplitCost<'a> {
    root: &'a Value,
    index: &'a BTreeMap<String, Value>,
    split: HashMap<(*const Value, usize), (usize, BareCount)>,
    walk: HashMap<(*const Value, usize), usize>,
    nodes: HashMap<*const Value, usize>,
}

impl<'a> SplitCost<'a> {
    /// The work [`split_at`] does from `schema` at `depth`: a node per union
    /// it follows, a copy of every leaf, and the comparisons [`merge`] makes
    /// to keep each literal once, with the bare literals the split holds.
    fn split(&mut self, schema: &'a Value, depth: usize) -> (usize, BareCount) {
        let schema = resolve_ref(schema, self.index);
        let key = (std::ptr::from_ref(schema), depth);
        if let Some(&done) = self.split.get(&key) {
            return done;
        }
        // `split_at` spells nothing for a `false` schema, before any union.
        if schema == &Value::Bool(false) {
            self.split.insert(key, (1, BareCount::Never));
            return (1, BareCount::Never);
        }
        let done = match union(schema).filter(|_| depth < MAX_UNION_DEPTH) {
            Some((_, branches)) => {
                let mut cost = 1usize;
                let mut bare = BareCount::Never;
                for branch in branches {
                    let (work, part) = self.split(branch, depth + 1);
                    cost = cost.saturating_add(work);
                    bare = match (bare, part) {
                        (BareCount::Literals(held), BareCount::Literals(more)) => {
                            cost = cost.saturating_add(held.saturating_mul(more));
                            BareCount::Literals(held.saturating_add(more))
                        }
                        (BareCount::Never, one) | (one, BareCount::Never) => one,
                        _ => BareCount::Any,
                    };
                }
                (cost, bare)
            }
            None => {
                let types = schema_types(schema);
                let bare = if types.is_empty() {
                    BareCount::Any
                } else if !types.contains(&JsonType::String) {
                    BareCount::Never
                } else {
                    match literals(schema) {
                        BareString::Any => BareCount::Any,
                        BareString::Literals(held) if held.is_empty() => BareCount::Never,
                        BareString::Literals(held) => BareCount::Literals(held.len()),
                    }
                };
                (self.nodes(schema), bare)
            }
        };
        self.split.insert(key, done);
        done
    }

    /// The nodes [`bare_sites`] visits from `schema` at `depth`, with the
    /// `split` it runs at each union.
    fn walk(&mut self, schema: &'a Value, depth: usize) -> usize {
        let key = (std::ptr::from_ref(schema), depth);
        if let Some(&cost) = self.walk.get(&key) {
            return cost;
        }
        let cost = if depth >= MAX_UNION_DEPTH {
            1
        } else if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
            match reference_pointer(reference).and_then(|target| resolve(self.root, &target)) {
                Some(target) => 1usize.saturating_add(self.walk(target, depth + 1)),
                None => 1,
            }
        } else if let Some((_, branches)) = union(schema) {
            let mut cost = 1usize.saturating_add(self.split(schema, 0).0);
            for branch in branches {
                cost = cost.saturating_add(self.walk(branch, depth + 1));
            }
            cost
        } else {
            1
        };
        self.walk.insert(key, cost);
        cost
    }

    fn nodes(&mut self, value: &'a Value) -> usize {
        let key = std::ptr::from_ref(value);
        if let Some(&count) = self.nodes.get(&key) {
            return count;
        }
        let children: Vec<&'a Value> = match value {
            Value::Array(items) => items.iter().collect(),
            Value::Object(fields) => fields.values().collect(),
            _ => Vec::new(),
        };
        let mut count = own_weight(value);
        for child in children {
            count = count.saturating_add(self.nodes(child));
        }
        self.nodes.insert(key, count);
        count
    }
}

/// Inlines a Harmony tool's root `$ref`, so its tags spell the referenced
/// object's properties, before anything reads the root's; reports and removes
/// one that cannot be inlined.
pub(crate) fn inline_harmony_root(tool: &mut ToolSchema) -> Vec<DroppedConstraint> {
    match tool.parameters.as_mut().map(inline_root_ref) {
        Some(false) => vec![DroppedConstraint::new(
            DroppedConstraintSource::ToolParameters,
            tool.name.clone(),
            String::new(),
            "$ref",
            HARMONY_REF_REASON,
        )],
        _ => Vec::new(),
    }
}

/// The root keywords under which vLLM's `beam` grammar holds a call to the
/// declared parameters alone: its object keywords and annotations.
const STRICT_ROOT_KEYWORDS: [&str; 13] = [
    "type",
    "properties",
    "required",
    "$defs",
    "definitions",
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "$comment",
    "$schema",
    "$id",
];

/// Closes a Harmony tool's parameters object to its declared names where
/// vLLM's `beam` grammar does under strict tool calling, its default: a root
/// with `properties`, no `additionalProperties`, and nothing beyond
/// [`STRICT_ROOT_KEYWORDS`]; and a tool with no parameters object, or an empty
/// one, to none. Left open, Beam now and then writes a parameter the tool
/// never declared, which the reader hands back as an argument. Returns
/// whether it closed the root, rather than the request.
pub(crate) fn close_harmony_root(tool: &mut ToolSchema) -> bool {
    // vLLM reads `function.get("parameters") or {...}`, so a falsy object
    // declares no parameter either.
    let falsy = |value: &Value| match value {
        Value::Null => true,
        Value::Bool(flag) => !flag,
        Value::Number(number) => number.as_f64() == Some(0.0),
        Value::String(text) => text.is_empty(),
        Value::Array(items) => items.is_empty(),
        Value::Object(fields) => fields.is_empty(),
    };
    if tool.parameters.as_ref().is_none_or(falsy) {
        tool.parameters = Some(json!({"type": "object", "properties": {}}));
    }
    let Some(fields) = tool.parameters.as_mut().and_then(Value::as_object_mut) else {
        return false;
    };
    let closes = fields.get("properties").is_some_and(Value::is_object)
        && fields
            .keys()
            .all(|key| STRICT_ROOT_KEYWORDS.contains(&key.as_str()));
    if closes {
        fields.insert("additionalProperties".into(), Value::Bool(false));
    }
    closes
}

/// Whether a Harmony root holds a call to no parameter: closed, declaring no
/// name, and holding nothing else that could declare one. The open-tools
/// re-plan has nothing to open there, and opening would take any name.
pub(crate) fn harmony_closed_to_none(schema: &Value) -> bool {
    let Some(fields) = schema.as_object() else {
        return false;
    };
    fields.get("additionalProperties") == Some(&Value::Bool(false))
        && fields
            .get("properties")
            .is_none_or(|properties| properties.as_object().is_some_and(Map::is_empty))
        && fields.keys().all(|key| {
            key == "additionalProperties" || STRICT_ROOT_KEYWORDS.contains(&key.as_str())
        })
}

/// The names a Harmony tool's root `properties` declare that an extra name
/// could spell, a `false` one aside: none empty or holding a `"` or `|`.
pub(crate) fn harmony_root_names(tool: &ToolSchema) -> Vec<String> {
    tool.parameters
        .as_ref()
        .and_then(|schema| schema.get("properties"))
        .and_then(Value::as_object)
        .map(|properties| {
            properties
                .iter()
                .filter(|(name, schema)| {
                    schema.as_bool() != Some(false)
                        && !name.is_empty()
                        && !name.contains(['"', '|'])
                })
                .map(|(name, _)| name.clone())
                .collect()
        })
        .unwrap_or_default()
}

/// Opens again the root of a Harmony tool the open-tools re-plan opened, when
/// that dropped one of the `declared` names: the opened schema types only
/// names an open grammar can declare, and the tag spells the rest as extra
/// names, as it did before the planner closed the root. A name no extra name
/// spells is no reason to open, so the caller leaves it out of `declared`,
/// and a root the request closed stays closed.
pub(crate) fn reopen_dropped_names(tool: &mut ToolSchema, declared: &[String]) {
    let Some(Value::Object(root)) = tool.parameters.as_mut() else {
        return;
    };
    let kept = root.get("properties").and_then(Value::as_object);
    if declared
        .iter()
        .any(|name| !kept.is_some_and(|kept| kept.contains_key(name)))
    {
        root.remove("additionalProperties");
    }
}

/// The text a Harmony value's bare spelling holds none of: its parameter's
/// close tag, the next parameter's tag, and the call closes.
pub(crate) fn harmony_value_excludes(harmony: &HarmonyEnvelope) -> Vec<String> {
    let close = &harmony.param_close;
    let mut excludes = vec![
        close[close.find('<').unwrap_or(0)..].to_string(),
        harmony.param_prefix.clone(),
    ];
    excludes.extend(harmony.call_closes.iter().cloned());
    excludes
}

/// Drops what a Harmony call cannot read back that costs only a walk of the
/// schema, after [`inline_harmony_root`] and before the split budget charges
/// the tool, so the budget sees the schema the fold spells: a root `type`
/// that admits no object; a declared property whose name its tag cannot
/// spell, with its `required` entry; a `minProperties` that needs two
/// mandatory extra tags, which could name the same parameter; a local `$ref`
/// outside `#/$defs` and `#/definitions` anywhere in a value, which its JSON
/// part, compiled as a document of its own, would resolve against the wrong
/// root; and definitions a value redefines.
pub(crate) fn drop_harmony_unread(
    tool: &mut ToolSchema,
    call_closes: &[String],
) -> Vec<DroppedConstraint> {
    let name = tool.name.clone();
    let Some(parameters) = tool.parameters.as_mut() else {
        return Vec::new();
    };
    let report = |parameter: String, keyword, reason| {
        DroppedConstraint::new(
            DroppedConstraintSource::ToolParameters,
            name.clone(),
            parameter,
            keyword,
            reason,
        )
    };
    let mut dropped = Vec::new();
    if let Some(fields) = parameters.as_object_mut()
        && fields
            .get("type")
            .is_some_and(|types| !type_names(types).is_empty() && !admits_object(types))
    {
        fields.shift_remove("type");
        dropped.push(report(String::new(), "type", HARMONY_ROOT_TYPE_REASON));
    }
    dropped.extend(
        unspellable_names(parameters, call_closes)
            .into_iter()
            .map(|parameter| report(parameter, "properties", HARMONY_NAME_REASON)),
    );
    if extra_count(parameters).is_some_and(|(min, _)| min > 1)
        && let Some(fields) = parameters.as_object_mut()
        && fields.remove("minProperties").is_some()
    {
        dropped.push(report(String::new(), "minProperties", HARMONY_COUNT_REASON));
    }
    for (value, keyword, reason) in unscoped_references(parameters) {
        dropped.push(report(value, keyword, reason));
    }
    dropped
}

/// Drops what a Harmony call cannot read back through the unions and local
/// `$ref`s a value reaches, after the split budget passed the tool: a keyword
/// beside a union or a reference, which [`split`] passes over (a `type` beside
/// a union goes into each branch that names none instead), a `oneOf` whose
/// branches take the same bare text, a `$ref` the fold does not resolve, an
/// unsatisfiable `enum` or `const`, and a bare literal holding one of
/// `excludes`. The `oneOf` checks split past the tool's charge, so they draw
/// on `budget`, shared by the request.
pub(crate) fn drop_harmony_unions(
    tool: &mut ToolSchema,
    excludes: &[String],
    budget: &mut usize,
) -> Vec<DroppedConstraint> {
    let name = tool.name.clone();
    let Some(parameters) = tool.parameters.as_mut() else {
        return Vec::new();
    };
    unspelled_unions(parameters, excludes, budget)
        .into_iter()
        .map(|(value, keyword, reason)| {
            DroppedConstraint::new(
                DroppedConstraintSource::ToolParameters,
                name.clone(),
                value,
                keyword,
                reason,
            )
        })
        .collect()
}

/// Edits to one schema node, found by a read-only pass and applied after it.
#[derive(Default)]
struct NodeEdit {
    remove: Vec<&'static str>,
    add_type: Option<Value>,
}

/// Applies `edits`, keyed by the address each node had when they were found,
/// children first: editing a node moves the members of its own map, so its
/// descendants are edited before it is.
fn apply_edits(node: &mut Value, edits: &HashMap<*const Value, NodeEdit>) {
    let key = std::ptr::from_ref(&*node);
    match node {
        Value::Object(fields) => fields
            .values_mut()
            .for_each(|child| apply_edits(child, edits)),
        Value::Array(items) => items.iter_mut().for_each(|item| apply_edits(item, edits)),
        _ => {}
    }
    let (Some(edit), Value::Object(fields)) = (edits.get(&key), node) else {
        return;
    };
    for keyword in &edit.remove {
        fields.shift_remove(*keyword);
    }
    if let Some(types) = &edit.add_type {
        fields.insert("type".to_string(), types.clone());
    }
}

/// Removes every local `$ref` outside `#/$defs` and `#/definitions` from
/// the values and the definitions they reach, and reports each value that
/// held one or that redefines a definition the parameters hold. A value's
/// JSON part is compiled as a document of its own, so `#`, or a pointer into
/// the parameters, would name the wrong schema there, and a definition the
/// value carries would shadow the parameters' one its part is given; without
/// the reference the position admits any value.
fn unscoped_references(parameters: &mut Value) -> Vec<(String, &'static str, &'static str)> {
    let index = ref_index(parameters);
    let mut edits: HashMap<*const Value, NodeEdit> = HashMap::new();
    let mut found = Vec::new();
    {
        let root: &Value = parameters;
        let shadows = |fields: &Map<String, Value>| {
            ["$defs", "definitions"].into_iter().any(|key| {
                let (Some(own), Some(roots)) = (
                    fields.get(key).and_then(Value::as_object),
                    root.get(key).and_then(Value::as_object),
                ) else {
                    return false;
                };
                own.keys().any(|name| roots.contains_key(name))
            })
        };
        let mut walked = BTreeSet::new();
        for (name, pointer) in value_pointers(root) {
            let Some(value) = resolve(root, &pointer) else {
                continue;
            };
            let (mut held, mut shadowed) = (false, false);
            let mut pending = vec![value];
            while let Some(node) = pending.pop() {
                if let Value::Object(fields) = node {
                    if let Some(reference) = fields.get("$ref").and_then(Value::as_str) {
                        match definition_key(reference) {
                            Some(key) => {
                                if index.contains_key(&key)
                                    && walked.insert(key.clone())
                                    && let Some(definition) =
                                        resolve(root, &definition_pointer(&key))
                                {
                                    pending.push(definition);
                                }
                            }
                            None if reference.starts_with('#') => {
                                edits
                                    .entry(std::ptr::from_ref(node))
                                    .or_default()
                                    .remove
                                    .push("$ref");
                                held = true;
                            }
                            None => {}
                        }
                    }
                    shadowed |= shadows(fields);
                    // Only schema positions: a `const`, an `enum` or a
                    // default is data, whatever it spells.
                    pending.extend(subschemas(fields).into_iter().map(|(_, child)| child));
                }
            }
            if held {
                found.push((name.clone(), "$ref", HARMONY_REF_REASON));
            }
            if shadowed {
                found.push((name, "$defs", HARMONY_SHADOW_REASON));
            }
        }
    }
    if !edits.is_empty() {
        apply_edits(parameters, &edits);
    }
    found
}

/// The [`ref_index`] key of the `$defs` or `definitions` entry a local
/// `$ref` names, its pointer segment decoded; `None` for any other reference.
fn definition_key(reference: &str) -> Option<String> {
    ["#/$defs/", "#/definitions/"]
        .into_iter()
        .find_map(|prefix| {
            let segment = reference.strip_prefix(prefix)?.split('/').next()?;
            Some(format!("{prefix}{}", decode_segment(segment)))
        })
}

/// The pointer below the parameters object of a [`definition_key`].
fn definition_pointer(key: &str) -> Vec<String> {
    let (definitions, name) = key
        .trim_start_matches("#/")
        .split_once('/')
        .unwrap_or((key, ""));
    vec![definitions.to_string(), name.to_string()]
}

/// A JSON pointer segment as the name it spells: `%XX` escapes, then `~1`
/// and `~0`.
fn decode_segment(segment: &str) -> String {
    let bytes = segment.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut at = 0;
    while at < bytes.len() {
        let hex = bytes
            .get(at + 1..at + 3)
            .and_then(|hex| std::str::from_utf8(hex).ok())
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match (bytes[at], hex) {
            (b'%', Some(byte)) => {
                decoded.push(byte);
                at += 3;
            }
            (byte, _) => {
                decoded.push(byte);
                at += 1;
            }
        }
    }
    String::from_utf8_lossy(&decoded)
        .replace("~1", "/")
        .replace("~0", "~")
}

/// Whether a `type` admits an object.
fn admits_object(types: &Value) -> bool {
    type_names(types).contains(&"object")
}

/// The type names a `type` keyword lists.
fn type_names(types: &Value) -> Vec<&str> {
    match types {
        Value::String(one) => vec![one.as_str()],
        Value::Array(many) => many.iter().filter_map(Value::as_str).collect(),
        _ => Vec::new(),
    }
}

/// The JSON Schema type names a `type` lists, each once: `split` reads no
/// other name, and a union copies what is left into every branch.
fn known_types(types: &Value) -> Vec<String> {
    const KNOWN: [&str; 7] = [
        "array", "boolean", "integer", "null", "number", "object", "string",
    ];
    let mut known: Vec<String> = Vec::new();
    for name in type_names(types) {
        if KNOWN.contains(&name) && !known.iter().any(|seen| seen == name) {
            known.push(name.to_string());
        }
    }
    known
}

/// The types both `outer` and `inner` admit, `integer` being a `number`.
fn shared_types<'a>(outer: &[&str], inner: &[&'a str]) -> Vec<&'a str> {
    let mut shared = Vec::new();
    for &kind in inner {
        let kept = if outer.contains(&kind) {
            Some(kind)
        } else if (kind == "integer" && outer.contains(&"number"))
            || (kind == "number" && outer.contains(&"integer"))
        {
            Some("integer")
        } else {
            None
        };
        if let Some(kept) = kept
            && !shared.contains(&kept)
        {
            shared.push(kept);
        }
    }
    shared
}

/// [`shared_types`] over owned names.
fn shared_names(outer: &[String], inner: &[String]) -> Vec<String> {
    let outer: Vec<&str> = outer.iter().map(String::as_str).collect();
    let inner: Vec<&str> = inner.iter().map(String::as_str).collect();
    shared_types(&outer, &inner)
        .into_iter()
        .map(str::to_string)
        .collect()
}

/// Replaces a root `$ref` with the object it names, keeping the root's
/// definitions; false when the root has one that cannot be inlined, which is
/// then removed.
fn inline_root_ref(parameters: &mut Value) -> bool {
    if parameters.get("$ref").is_none() {
        return true;
    }
    let index = ref_index(parameters);
    let target = resolve_ref(parameters, &index);
    // A root `type` that admits no object is a restriction the target would
    // replace, so the root is left for its checks to report.
    let inlinable = !std::ptr::eq(target, &*parameters)
        && target.is_object()
        && parameters
            .as_object()
            .is_some_and(|root| root.keys().all(|key| ROOT_REF_KEPT.contains(&key.as_str())))
        && parameters.get("type").is_none_or(admits_object);
    if !inlinable {
        if let Some(root) = parameters.as_object_mut() {
            root.shift_remove("$ref");
        }
        return false;
    }
    let mut inlined = target.clone();
    if let (Some(fields), Some(root)) = (inlined.as_object_mut(), parameters.as_object()) {
        for key in ["$defs", "definitions"] {
            if let Some(defs) = root.get(key) {
                fields.entry(key).or_insert_with(|| defs.clone());
            }
        }
    }
    *parameters = inlined;
    true
}

/// What a value's tags cannot hold through the unions and local `$ref`s it
/// reaches, each with its value's name and why; the edits it makes are
/// described on [`drop_harmony_unions`].
fn unspelled_unions(
    parameters: &mut Value,
    excludes: &[String],
    budget: &mut usize,
) -> Vec<(String, &'static str, &'static str)> {
    let index = ref_index(parameters);
    let mut found = Vec::new();
    let mut edits: HashMap<*const Value, NodeEdit> = HashMap::new();
    {
        let root: &Value = parameters;
        let mut cost = SplitCost {
            root,
            index: &index,
            split: HashMap::new(),
            walk: HashMap::new(),
            nodes: HashMap::new(),
        };
        let mut seen: HashSet<*const Value> = HashSet::new();
        // The type a union inherits from the union it is a branch of, which
        // its own branches must keep: `split` reads no type beside a union.
        let mut inherited: HashMap<*const Value, Vec<String>> = HashMap::new();
        for (name, pointer) in value_pointers(root) {
            let Some(value) = resolve(root, &pointer) else {
                continue;
            };
            let mut pending = vec![value];
            while let Some(node) = pending.pop() {
                let Some(schema) = node.as_object() else {
                    continue;
                };
                if !seen.insert(std::ptr::from_ref(node)) {
                    continue;
                }
                if schema
                    .get("enum")
                    .and_then(Value::as_array)
                    .is_some_and(Vec::is_empty)
                {
                    found.push((name.clone(), "enum", HARMONY_UNSATISFIABLE_REASON));
                }
                if let (Some(constant), Some(listed)) = (
                    schema.get("const"),
                    schema.get("enum").and_then(Value::as_array),
                ) && !listed.contains(constant)
                {
                    found.push((name.clone(), "const", HARMONY_UNSATISFIABLE_REASON));
                }
                if let Some(reference) = schema.get("$ref").and_then(Value::as_str) {
                    let beside: Vec<&'static str> = VALUE_KEYWORDS
                        .into_iter()
                        .filter(|keyword| schema.contains_key(*keyword))
                        .collect();
                    for keyword in &beside {
                        found.push((name.clone(), *keyword, HARMONY_REF_SIBLING_REASON));
                    }
                    if !beside.is_empty() {
                        edits.entry(std::ptr::from_ref(node)).or_default().remove = beside;
                    }
                    // `split` and the walker look a reference up by its text,
                    // so one only its decoded name finds is free text to
                    // them, and a pointer below a definition finds nothing.
                    let Some((definitions, rest)) = ["$defs", "definitions"]
                        .into_iter()
                        .find_map(|key| Some((key, reference.strip_prefix(&format!("#/{key}/"))?)))
                    else {
                        found.push((name.clone(), "$ref", HARMONY_OTHER_REF_REASON));
                        continue;
                    };
                    if index.contains_key(reference) {
                        let target = [definitions.to_string(), rest.to_string()];
                        pending.extend(resolve(root, &target));
                    } else if !rest.contains('/')
                        && definition_key(reference).is_some_and(|key| index.contains_key(&key))
                    {
                        found.push((name.clone(), "$ref", HARMONY_ESCAPED_REF_REASON));
                    } else {
                        found.push((name.clone(), "$ref", HARMONY_REF_REASON));
                    }
                    continue;
                }
                let Some(union_key) = ["anyOf", "oneOf"].into_iter().find(|key| {
                    schema
                        .get(*key)
                        .and_then(Value::as_array)
                        .is_some_and(|branches| !branches.is_empty())
                }) else {
                    continue;
                };
                let branches = schema[union_key].as_array().map_or(&[][..], Vec::as_slice);
                if union_key == "oneOf" {
                    let work = branches
                        .iter()
                        .map(|branch| cost.split(branch, 0).0)
                        .fold(0, usize::saturating_add);
                    let checked = match budget.checked_sub(work) {
                        Some(left) => {
                            *budget = left;
                            !bares_overlap(
                                branches
                                    .iter()
                                    .filter_map(|branch| split(branch, &index).bare),
                            )
                        }
                        None => false,
                    };
                    if !checked {
                        found.push((name.clone(), "oneOf", HARMONY_ONE_OF_REASON));
                    }
                }
                // A `type` beside the union goes into each branch that names
                // none, so what the branches spell keeps it; a branch that is
                // a reference cannot take it, and the loss is reported.
                let mut remove = Vec::new();
                let own: Option<Vec<String>> = schema.get("type").map(known_types);
                if own.is_some() {
                    remove.push("type");
                }
                let from_above = inherited.get(&std::ptr::from_ref(node)).cloned();
                let outer: Option<Vec<String>> = match (own, from_above) {
                    (Some(own), Some(above)) => Some(shared_names(&above, &own)),
                    (Some(one), None) | (None, Some(one)) => Some(one),
                    (None, None) => None,
                };
                if let Some(outer) = outer {
                    let mut lost = outer.is_empty();
                    for branch in branches {
                        let Some(fields) = branch.as_object().filter(|f| !f.contains_key("$ref"))
                        else {
                            lost = true;
                            continue;
                        };
                        // A typed branch keeps what both types admit, and one
                        // they share nothing in admits what the union's type
                        // refused. A branch that is a union passes the type on
                        // to its own branches.
                        let declared: Option<Vec<String>> = fields.get("type").map(known_types);
                        let kept = match &declared {
                            None => outer.clone(),
                            Some(declared) => shared_names(&outer, declared),
                        };
                        if kept.is_empty() {
                            lost = true;
                        } else if union(branch).is_some() {
                            inherited.insert(std::ptr::from_ref(branch), kept);
                        } else if declared.as_ref() != Some(&kept) {
                            edits
                                .entry(std::ptr::from_ref(branch))
                                .or_default()
                                .add_type = Some(match kept.as_slice() {
                                [one] => json!(one),
                                _ => json!(kept),
                            });
                        }
                    }
                    if lost {
                        found.push((name.clone(), "type", HARMONY_UNION_REASON));
                    }
                }
                for keyword in VALUE_KEYWORDS {
                    if keyword != union_key && keyword != "type" && schema.contains_key(keyword) {
                        remove.push(keyword);
                        found.push((name.clone(), keyword, HARMONY_UNION_REASON));
                    }
                }
                if !remove.is_empty() {
                    edits.entry(std::ptr::from_ref(node)).or_default().remove = remove;
                }
                pending.extend(branches);
            }
        }
    }
    if !edits.is_empty() {
        apply_edits(parameters, &edits);
    }
    // What the fold spells each value as, read off the edited schema: a
    // literal it writes bare is written whole, delimiters and all, and a
    // value left with neither a bare spelling nor a JSON one the compiler
    // takes is free text to the fold.
    let index = ref_index(parameters);
    for (name, pointer) in value_pointers(parameters) {
        let Some(value) = resolve(parameters, &pointer) else {
            continue;
        };
        let Split { bare, json } = split(value, &index);
        match bare {
            Some(BareString::Literals(literals))
                if literals.iter().any(|literal| {
                    excludes
                        .iter()
                        .any(|exclude| literal.contains(exclude.as_str()))
                }) =>
            {
                found.push((name, "enum", HARMONY_LITERAL_REASON));
            }
            None if json.is_some_and(|json| spellable_json(json).is_none()) => {
                let keyword = if value.get("const").is_some() {
                    "const"
                } else {
                    "enum"
                };
                found.push((name, keyword, HARMONY_NO_SPELLING_REASON));
            }
            _ => {}
        }
    }
    found
}

/// A JSON part with the branches no JSON value satisfies left out, `None`
/// when none is left: an empty `enum`, or a string `const` the split kept
/// beside the non-string types.
pub(crate) fn spellable_json(json: Value) -> Option<Value> {
    let Value::Object(mut fields) = json else {
        return Some(json);
    };
    for key in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = fields.remove(key) {
            let kept: Vec<Value> = branches.into_iter().filter_map(spellable_json).collect();
            match kept.len() {
                0 => return None,
                _ => {
                    fields.insert(key.to_string(), Value::Array(kept));
                }
            }
        }
    }
    let empty_enum = fields
        .get("enum")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty);
    let string_const = fields.get("const").is_some_and(Value::is_string);
    (!empty_enum && !string_const).then_some(Value::Object(fields))
}

/// Whether two of `bares` take some text in common: a free string beside any
/// other, or one literal in two. Each literal is hashed once.
fn bares_overlap(bares: impl Iterator<Item = BareString>) -> bool {
    let mut seen = HashSet::new();
    let mut any = false;
    let mut count = 0;
    for bare in bares {
        count += 1;
        match bare {
            BareString::Any if count > 1 => return true,
            BareString::Any => any = true,
            BareString::Literals(_) if any => return true,
            BareString::Literals(held) => {
                let own: HashSet<String> = held.into_iter().collect();
                for literal in own {
                    if !seen.insert(literal) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Removes the declared properties no tag spells, and their `required`
/// entries, returning the names: one empty, holding a quote or a call close,
/// or longer than [`MAX_HARMONY_NAME_BYTES`].
fn unspellable_names(parameters: &mut Value, call_closes: &[String]) -> Vec<String> {
    let Some(properties) = parameters
        .get_mut("properties")
        .and_then(Value::as_object_mut)
    else {
        return Vec::new();
    };
    let unspellable = |name: &str| {
        name.is_empty()
            || name.contains('"')
            || name.len() > MAX_HARMONY_NAME_BYTES
            || call_closes
                .iter()
                .any(|close| name.contains(close.as_str()))
    };
    let unnamed: Vec<String> = properties
        .keys()
        .filter(|name| unspellable(name))
        .cloned()
        .collect();
    if unnamed.is_empty() {
        return unnamed;
    }
    // One ordered pass: the fold spells the rest in the order they keep.
    properties.retain(|name, _| !unspellable(name));
    let dropped: HashSet<&str> = unnamed.iter().map(String::as_str).collect();
    if let Some(required) = parameters.get_mut("required").and_then(Value::as_array_mut) {
        required.retain(|name| name.as_str().is_none_or(|name| !dropped.contains(name)));
    }
    unnamed
}

/// Removes the `required` names the parameters object declares no property
/// for, returning them.
fn ghost_required(parameters: &mut Value) -> Vec<String> {
    let declared: BTreeSet<String> = parameters
        .get("properties")
        .and_then(Value::as_object)
        .map(|properties| properties.keys().cloned().collect())
        .unwrap_or_default();
    let Some(required) = parameters.get_mut("required").and_then(Value::as_array_mut) else {
        return Vec::new();
    };
    let mut ghosts = Vec::new();
    required.retain(|name| match name.as_str() {
        Some(name) if !declared.contains(name) => {
            ghosts.push(name.to_string());
            false
        }
        _ => true,
    });
    ghosts
}

fn resolve<'a>(root: &'a Value, pointer: &[String]) -> Option<&'a Value> {
    pointer.iter().try_fold(root, |node, segment| match node {
        Value::Array(members) => members.get(segment.parse::<usize>().ok()?),
        node => node.as_object()?.get(segment),
    })
}

fn resolve_mut<'a>(root: &'a mut Value, pointer: &[String]) -> Option<&'a mut Value> {
    pointer.iter().try_fold(root, |node, segment| match node {
        Value::Array(members) => members.get_mut(segment.parse::<usize>().ok()?),
        node => node.as_object_mut()?.get_mut(segment),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split_of(schema: Value) -> Split {
        split(&schema, &ref_index(&schema))
    }

    #[test]
    fn a_string_is_bare_and_every_other_type_json() {
        assert_eq!(
            split_of(json!({"type": "string"})),
            Split {
                bare: Some(BareString::Any),
                json: None
            }
        );
        assert_eq!(
            split_of(json!({"type": "integer"})),
            Split {
                bare: None,
                json: Some(json!({"type": "integer"}))
            }
        );
        assert_eq!(
            split_of(json!({"type": ["string", "null"]})),
            Split {
                bare: Some(BareString::Any),
                json: Some(json!({"type": "null"}))
            }
        );
    }

    #[test]
    fn a_const_or_enum_string_is_spelled_and_unions_split_by_branch() {
        assert_eq!(
            split_of(json!({"const": "2.0"})).bare,
            Some(BareString::Literals(vec!["2.0".into()]))
        );
        assert_eq!(
            split_of(json!({"anyOf": [
                {"type": "string", "enum": ["low", "high"]},
                {"type": "integer"},
            ]})),
            Split {
                bare: Some(BareString::Literals(vec!["low".into(), "high".into()])),
                json: Some(json!({"type": "integer"}))
            }
        );
    }

    /// A property count is spelled only where the extras alone make it up.
    #[test]
    fn a_property_count_is_spelled_when_every_declared_property_is_required() {
        let open = |extra: Value| {
            let mut schema = json!({"type": "object",
                "properties": {"name": {"type": "string"}}, "required": ["name"]});
            schema
                .as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            extra_count(&schema)
        };
        assert_eq!(open(json!({})), Some((0, None)));
        assert_eq!(open(json!({"minProperties": 3})), Some((2, None)));
        assert_eq!(open(json!({"maxProperties": 2})), Some((0, Some(1))));
        assert_eq!(
            open(json!({"additionalProperties": false})),
            Some((0, Some(0)))
        );
        assert_eq!(
            open(json!({"minProperties": 3, "additionalProperties": false})),
            None
        );
        assert_eq!(open(json!({"maxProperties": 0})), None);
        assert_eq!(open(json!({"minProperties": 40})), None);
        assert_eq!(
            extra_count(&json!({"type": "object", "minProperties": 1,
                "properties": {"name": {"type": "string"}}})),
            None
        );
    }

    #[test]
    fn the_root_and_a_bare_string_lose_what_the_fold_cannot_spell() {
        let mut tool = ToolSchema {
            name: "f".into(),
            parameters: Some(json!({
                "type": "object",
                "minProperties": 1,
                "properties": {
                    "day": {"$ref": "#/$defs/Day"},
                    "n": {"anyOf": [{"type": "string", "maxLength": 3}, {"type": "integer"}]},
                    "list": {"type": "array", "items": {"type": "string", "pattern": "^a"}},
                },
                "$defs": {"Day": {"type": "string", "format": "date"}},
            })),
        };
        let dropped: Vec<_> = drop_unspelled(&mut tool)
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        assert_eq!(
            dropped,
            vec![
                (String::new(), "minProperties"),
                ("day".to_string(), "format"),
                ("n".to_string(), "maxLength"),
            ]
        );
        // A nested string is JSON the compiler builds, so its pattern stays.
        assert_eq!(
            tool.parameters.unwrap()["properties"]["list"]["items"]["pattern"],
            "^a"
        );
    }

    /// A union's own keywords, a union nested past the depth the fold reads,
    /// and a required name with no property are reported, not widened.
    #[test]
    fn a_union_keyword_the_depth_cap_and_a_ghost_required_are_reported() {
        let mut deep = json!({"type": "string"});
        for _ in 0..=MAX_UNION_DEPTH {
            deep = json!({"anyOf": [deep, {"type": "integer"}]});
        }
        let mut tool = ToolSchema {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {
                "code": {"anyOf": [{"type": "string"}, {"type": "integer"}], "pattern": "^[A-Z]{3}$"},
                "deep": deep,
            }, "required": ["code", "ghost"]})),
        };
        let dropped: Vec<_> = drop_unspelled(&mut tool)
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        assert_eq!(
            dropped,
            vec![
                ("ghost".to_string(), "required"),
                ("deep".to_string(), "anyOf"),
                ("code".to_string(), "pattern"),
            ]
        );
        assert_eq!(tool.parameters.unwrap()["required"], json!(["code"]));
    }

    /// A Harmony tag reads a name up to its closing quote, and a call reads
    /// each name once, so a name no tag spells and a count that needs two
    /// mandatory extras go, reported; a count one extra makes up stays.
    #[test]
    fn a_harmony_call_drops_what_it_cannot_read_back() {
        let mut tool = ToolSchema {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {
                "": {"type": "string"},
                "say \"hi\"": {"type": "string"},
                "city": {"type": "string"},
            }, "required": ["", "city"], "minProperties": 3})),
        };
        let dropped: Vec<_> = drop_harmony_unread(&mut tool, &[])
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        assert_eq!(
            dropped,
            vec![
                (String::new(), "properties"),
                ("say \"hi\"".to_string(), "properties"),
                (String::new(), "minProperties"),
            ]
        );
        assert_eq!(
            tool.parameters.unwrap(),
            json!({"type": "object", "properties": {"city": {"type": "string"}},
                "required": ["city"]})
        );

        let mut one_extra = ToolSchema {
            name: "f".into(),
            parameters: Some(json!({"type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"], "minProperties": 2})),
        };
        assert!(drop_harmony_unread(&mut one_extra, &[]).is_empty());
        assert_eq!(one_extra.parameters.unwrap()["minProperties"], 2);

        // The rest keep the order the template renders them in.
        let mut ordered = ToolSchema {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {
                "path": {}, "\"q\"": {}, "content": {}, "mode": {}}})),
        };
        drop_harmony_unread(&mut ordered, &[]);
        let parameters = ordered.parameters.unwrap();
        let keys: Vec<&String> = parameters["properties"]
            .as_object()
            .unwrap()
            .keys()
            .collect();
        assert_eq!(keys, ["path", "content", "mode"]);
    }

    /// A `type` beside a union reaches its branches as the known names it
    /// lists, each once, so a long list is not copied into every branch, and
    /// one listing no known name is reported.
    #[test]
    fn a_union_type_copies_each_known_name_once() {
        let mut types = vec![json!("integer"); 1000];
        types.push(json!("bogus"));
        let mut listed = tool(json!({"type": "object", "properties": {
            "x": {"type": types, "anyOf": [{}, {"type": ["integer", "string", "integer"]}]},
            "y": {"type": "bogus", "anyOf": [{}]}}}));
        let dropped: Vec<_> =
            drop_harmony_unions(&mut listed, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        assert_eq!(dropped, vec![("y".to_string(), "type")]);
        assert_eq!(
            listed.parameters.unwrap()["properties"]["x"],
            json!({"anyOf": [{"type": "integer"}, {"type": "integer"}]})
        );
    }

    /// The extra tag follows the parameter-order alternation, so its value is
    /// charged the same whatever the declared order, and only for the
    /// reading checks when the count allows no extra.
    #[test]
    fn an_extra_value_is_charged_outside_the_orders() {
        let wide: Map<String, Value> = (0..1000)
            .map(|i| (format!("p{i}"), json!({"type": "string"})))
            .collect();
        let extra = json!({"type": "object", "properties": wide});
        let spent = |parameters: Value| {
            let mut budget = HARMONY_SPLIT_BUDGET;
            assert!(harmony_split_overdraw(&tool(parameters), false, &mut budget).is_none());
            HARMONY_SPLIT_BUDGET - budget
        };
        let sorted = spent(json!({"type": "object", "properties": {"a": {}, "b": {}},
            "additionalProperties": extra}));
        let unsorted = spent(json!({"type": "object", "properties": {"b": {}, "a": {}},
            "additionalProperties": extra}));
        let none = spent(json!({"type": "object", "properties": {"a": {}, "b": {}},
            "required": ["a", "b"], "maxProperties": 2, "additionalProperties": extra}));
        assert!(
            unsorted - sorted < 100,
            "sorted {sorted}, unsorted {unsorted}"
        );
        assert!(none < sorted, "none {none}, sorted {sorted}");
    }

    fn tool(parameters: Value) -> ToolSchema {
        ToolSchema {
            name: "f".into(),
            parameters: Some(parameters),
        }
    }

    /// What planning a Harmony value splits, counted before anything splits
    /// it: a union whose branches share a `$ref`, through `$defs` or any other
    /// local pointer, and a large definition its branches each copy, all
    /// overdraw the budget; an ordinary union fits.
    #[test]
    fn a_union_that_fans_out_overdraws_the_split_budget() {
        let overdraws = |parameters: Value| {
            harmony_split_overdraw(&tool(parameters), true, &mut HARMONY_SPLIT_BUDGET.clone())
        };
        let looped = json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/L"}},
            "$defs": {"L": {"anyOf": [{"$ref": "#/$defs/L"}, {"$ref": "#/$defs/L"},
                {"$ref": "#/$defs/L"}, {"$ref": "#/$defs/L"}]}}});
        assert_eq!(overdraws(looped), Some("x".to_string()));

        let pointer = json!({"$ref": "#/properties/x"});
        let pointed = json!({"type": "object", "properties": {"x": {"anyOf": vec![pointer; 16]}}});
        assert_eq!(overdraws(pointed), Some("x".to_string()));

        let wide: Map<String, Value> = (0..1000)
            .map(|i| (format!("p{i}"), json!({"type": "string"})))
            .collect();
        let copy = json!({"$ref": "#/$defs/D"});
        let copied = json!({"type": "object",
            "properties": {"ok": {"type": "string"}, "x": {"anyOf": vec![copy; 600]}},
            "$defs": {"D": {"type": "object", "properties": wide}}});
        assert_eq!(overdraws(copied), Some("x".to_string()));

        let ordinary = json!({"type": "object",
            "properties": {"x": {"anyOf": [{"$ref": "#/$defs/A"}, {"type": "null"}]}},
            "additionalProperties": {"oneOf": [{"type": "string"}, {"type": "integer"}]},
            "$defs": {"A": {"type": "object"}}});
        let mut budget = HARMONY_SPLIT_BUDGET;
        assert_eq!(
            harmony_split_overdraw(&tool(ordinary.clone()), true, &mut budget),
            None
        );
        // The budget is the request's: what one tool spent, the next cannot.
        let spent = HARMONY_SPLIT_BUDGET - budget;
        assert!(spent > 0);
        let mut budget = spent;
        assert_eq!(
            harmony_split_overdraw(&tool(ordinary.clone()), true, &mut budget),
            None
        );
        assert_eq!(
            harmony_split_overdraw(&tool(ordinary), true, &mut budget),
            Some("x".to_string())
        );
    }

    /// The fold writes the extra tag once per extra a count allows, and
    /// `merge` compares every literal of a union's branches with those it
    /// holds, so both are charged; a tool that overdraws leaves the budget
    /// as it found it.
    #[test]
    fn extras_and_literal_merges_are_charged_and_an_overdraw_refunds() {
        let overdraws = |parameters: Value| {
            harmony_split_overdraw(&tool(parameters), true, &mut HARMONY_SPLIT_BUDGET.clone())
        };
        let wide: Map<String, Value> = (0..10_000)
            .map(|i| (format!("p{i}"), json!({"type": "string"})))
            .collect();
        let extras = |count: Value| {
            let mut parameters = json!({"type": "object",
                "additionalProperties": {"$ref": "#/$defs/D"},
                "$defs": {"D": {"type": "object", "properties": wide.clone()}}});
            if !count.is_null() {
                parameters["maxProperties"] = count;
            }
            parameters
        };
        assert_eq!(overdraws(extras(Value::Null)), None);
        assert_eq!(
            overdraws(extras(json!(32))),
            Some("additionalProperties".to_string())
        );

        let words =
            |from: usize| -> Vec<String> { (from..from + 2000).map(|i| format!("w{i}")).collect() };
        let merged = json!({"type": "object", "properties": {"x": {"anyOf": [
            {"enum": words(0)}, {"enum": words(2000)}]}}});
        assert_eq!(overdraws(merged), Some("x".to_string()));
        let beside_null = json!({"type": "object", "properties": {"x": {"anyOf": [
            {"enum": words(0)}, {"type": "null"}]}}});
        assert_eq!(overdraws(beside_null), None);
        // A `false` branch spells nothing, so the enums after it still merge.
        let after_false = json!({"type": "object", "properties": {"x": {"anyOf": [
            false, {"enum": words(0)}, {"enum": words(2000)}]}}});
        assert_eq!(overdraws(after_false), Some("x".to_string()));

        let mut budget = HARMONY_SPLIT_BUDGET;
        let half_then_too_much = json!({"type": "object", "properties": {
            "a": {"type": "string"}, "b": {"anyOf": [{"enum": words(0)}, {"enum": words(2000)}]}}});
        assert_eq!(
            harmony_split_overdraw(&tool(half_then_too_much), true, &mut budget),
            Some("b".to_string())
        );
        assert_eq!(budget, HARMONY_SPLIT_BUDGET);
    }

    /// A value's JSON part is a document of its own, so a local `$ref` outside
    /// the definitions, at any depth and in a definition it reaches, goes and
    /// is reported; a definition reference stays.
    #[test]
    fn a_reference_outside_the_definitions_is_removed_and_reported() {
        let mut tree = tool(json!({"type": "object", "properties": {
            "tree": {"type": "object", "properties": {
                "children": {"type": "array", "items": {"$ref": "#"}}}},
            "copy": {"type": "array", "items": {"$ref": "#/properties/tree"}},
            "node": {"$ref": "#/$defs/Node"},
            "plain": {"$ref": "#/$defs/Leaf"}},
            "$defs": {"Node": {"type": "object", "properties": {"up": {"$ref": "#"}}},
                "Leaf": {"type": "integer"}}}));
        let mut dropped: Vec<_> = drop_harmony_unread(&mut tree, &[])
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        dropped.sort();
        assert_eq!(
            dropped,
            vec![
                ("copy".to_string(), "$ref"),
                ("node".to_string(), "$ref"),
                ("tree".to_string(), "$ref"),
            ]
        );
        let parameters = tree.parameters.unwrap();
        assert_eq!(
            parameters["properties"]["tree"]["properties"]["children"]["items"],
            json!({})
        );
        assert_eq!(parameters["$defs"]["Node"]["properties"]["up"], json!({}));
        assert_eq!(
            parameters["properties"]["plain"],
            json!({"$ref": "#/$defs/Leaf"})
        );
    }

    /// `split` follows a reference by its text, so a value whose definition
    /// name needs escapes is free text there, and reported.
    #[test]
    fn an_escaped_definition_reference_is_reported() {
        let mut escaped = tool(json!({"type": "object", "properties": {
            "n": {"$ref": "#/$defs/a~1b"}, "m": {"$ref": "#/$defs/c"}},
            "$defs": {"a/b": {"type": "integer"}, "c": {"type": "integer"}}}));
        let dropped: Vec<_> =
            drop_harmony_unions(&mut escaped, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword, d.reason))
                .collect();
        assert_eq!(
            dropped,
            vec![("n".to_string(), "$ref", HARMONY_ESCAPED_REF_REASON)]
        );
    }

    /// Nested `$id`s around a large value copy it once per id into a
    /// reference index, so the cost is counted, without copying, before any
    /// index is built: it overdraws, leaves the budget as it was, and a
    /// reader builds no index for it.
    #[test]
    fn nested_ids_overdraw_before_any_index_is_built() {
        let mut nested = json!({"blob": vec![0; 20_000]});
        for level in 0..60 {
            nested = json!({"$id": format!("a://x/{level}"), "p": nested});
        }
        let ids = tool(json!({"type": "object", "properties": {"v": nested}}));
        let mut budget = HARMONY_SPLIT_BUDGET;
        assert!(harmony_index_overdraw(&ids, &mut budget));
        assert_eq!(budget, HARMONY_SPLIT_BUDGET);
        let mut reader = HARMONY_SPLIT_BUDGET;
        assert!(bounded_ref_index(ids.parameters.as_ref().unwrap(), &mut reader).is_empty());
        assert_eq!(reader, HARMONY_SPLIT_BUDGET);
        // A reader's indexes share one budget: once it is spent, no more build.
        let one = json!({"$defs": {"A": {"type": "integer"}}});
        let mut shared = ref_index_cost(&one) + 1;
        assert!(!bounded_ref_index(&one, &mut shared).is_empty());
        assert_eq!(shared, 1);
        assert!(bounded_ref_index(&one, &mut shared).is_empty());
        let plain = tool(
            json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "integer"}}}),
        );
        assert!(!harmony_index_overdraw(&plain, &mut budget));
        assert!(budget < HARMONY_SPLIT_BUDGET);
    }

    /// The union checks walk the definition `split` reads, named by the raw
    /// text after the prefix, and say why they cannot follow a pointer below a
    /// definition or a reference by `$id`.
    #[test]
    fn the_union_checks_walk_the_definition_split_reads() {
        let mut refs = tool(json!({"type": "object", "properties": {
            "slashed": {"$ref": "#/$defs/a/b"},
            "deep": {"$ref": "#/$defs/A/properties/x"},
            "id": {"$ref": "https://example.com/zip"}},
            "$defs": {"a/b": {"oneOf": [{"enum": ["x"]}, {"enum": ["x"]}]},
                "A": {"type": "object", "properties": {"x": {"type": "string"}}},
                "Zip": {"$id": "https://example.com/zip", "type": "string", "pattern": "^[0-9]{5}$"}}}));
        let mut dropped: Vec<_> =
            drop_harmony_unions(&mut refs, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword, d.reason))
                .collect();
        dropped.sort();
        assert_eq!(
            dropped,
            vec![
                ("deep".to_string(), "$ref", HARMONY_REF_REASON),
                ("id".to_string(), "$ref", HARMONY_OTHER_REF_REASON),
                ("slashed".to_string(), "oneOf", HARMONY_ONE_OF_REASON),
            ]
        );
    }

    /// A `oneOf` past the horizon the tool's charge covered is split from its
    /// branches only within a budget of the walk's own; one that fans out
    /// past it is reported unchecked rather than split.
    #[test]
    fn a_one_of_past_the_charged_horizon_is_reported_unsplit() {
        let mut defs = Map::new();
        for level in 0..40 {
            defs.insert(
                format!("C{level}"),
                json!({"anyOf": [{"$ref": format!("#/$defs/C{}", level + 1)}]}),
            );
        }
        defs.insert(
            "C40".into(),
            json!({"oneOf": [{"type": "integer"}, {"$ref": "#/$defs/L1"}]}),
        );
        let fan: Vec<Value> = (1..=4)
            .map(|i| json!({"$ref": format!("#/$defs/L{i}")}))
            .collect();
        for i in 1..=4 {
            defs.insert(format!("L{i}"), json!({"anyOf": fan.clone()}));
        }
        let mut deep = tool(json!({"type": "object",
            "properties": {"v": {"$ref": "#/$defs/C0"}}, "$defs": defs}));
        let dropped: Vec<_> =
            drop_harmony_unions(&mut deep, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        assert_eq!(dropped, vec![("v".to_string(), "oneOf")]);
    }

    /// A definition's name is read through its pointer escapes, and a
    /// reference that names no definition keeps them all.
    #[test]
    fn a_definition_name_is_read_through_its_escapes() {
        let root = json!({"$defs": {"a/b": {"type": "integer"}, "My Type": {"type": "string"},
            "c": {"type": "null"}}});
        let index = ref_index(&root);
        assert_eq!(
            reached_root(&json!({"$ref": "#/$defs/a~1b"}), &root, &index),
            json!({"$defs": {"a/b": {"type": "integer"}}})
        );
        assert_eq!(
            reached_root(&json!({"$ref": "#/$defs/My%20Type"}), &root, &index),
            json!({"$defs": {"My Type": {"type": "string"}}})
        );
        assert_eq!(
            reached_root(&json!({"$ref": "#/$defs/missing"}), &root, &index),
            root
        );
    }

    /// A union is spelled by its branches, so a keyword beside it holds
    /// nothing: it goes, reported, through a `$ref` too, while annotations
    /// and `nullable`, which constrain nothing or only widen, stay. A `type`
    /// beside it goes into each branch that names none instead, so an
    /// "either of these fields" object still spells as an object.
    #[test]
    fn a_keyword_beside_a_union_is_reported() {
        let mut both = tool(json!({"type": "object", "properties": {
            "x": {"type": "object", "properties": {"a": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                "description": "d", "nullable": true},
            "y": {"$ref": "#/$defs/U"}},
            "$defs": {"U": {"oneOf": [{"type": "integer"}, {"type": "string"}],
                "minimum": 1}}}));
        let dropped: Vec<_> =
            drop_harmony_unions(&mut both, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        assert_eq!(
            dropped,
            vec![
                ("x".to_string(), "properties"),
                ("y".to_string(), "minimum"),
            ]
        );
        let parameters = both.parameters.unwrap();
        assert_eq!(
            parameters["properties"]["x"],
            json!({"anyOf": [{"required": ["a"], "type": "object"},
                {"required": ["b"], "type": "object"}],
                "description": "d", "nullable": true})
        );
        assert_eq!(
            parameters["$defs"]["U"],
            json!({"oneOf": [{"type": "integer"}, {"type": "string"}]})
        );
    }

    /// A root `$ref` is inlined with the root's definitions, so the tags
    /// spell the object it names; one that cannot be inlined is reported.
    #[test]
    fn a_root_reference_is_inlined_or_reported() {
        let args = json!({"type": "object", "properties": {"x": {"type": "integer"}},
            "required": ["x"]});
        let mut referenced = tool(json!({"$ref": "#/$defs/Args", "$defs": {"Args": args}}));
        assert!(inline_harmony_root(&mut referenced).is_empty());
        assert_eq!(
            referenced.parameters.unwrap(),
            json!({"type": "object", "properties": {"x": {"type": "integer"}},
                "required": ["x"], "$defs": {"Args": args}})
        );
        for parameters in [
            json!({"$ref": "#/$defs/Missing"}),
            json!({"$ref": "#/$defs/Args", "properties": {"y": {}}, "$defs": {"Args": args}}),
        ] {
            let mut unread = tool(parameters);
            let dropped: Vec<_> = inline_harmony_root(&mut unread)
                .into_iter()
                .map(|d| d.keyword)
                .collect();
            assert_eq!(dropped, ["$ref"]);
            assert!(unread.parameters.unwrap().get("$ref").is_none());
        }
    }

    /// A pointer the fold does not resolve spells free text, and `oneOf`
    /// branches that take the same bare text cannot be told apart: both are
    /// reported, while branches that take different text are not.
    #[test]
    fn an_unresolved_pointer_and_an_overlapping_one_of_are_reported() {
        let mut unread = tool(json!({"type": "object", "properties": {
            "n": {"type": "integer"},
            "copy": {"$ref": "#/properties/n"},
            "overlap": {"oneOf": [{"enum": ["a", "b"]}, {"enum": ["b", "c"]}]},
            "apart": {"oneOf": [{"enum": ["a"]}, {"enum": ["b"]}, {"type": "integer"}]},
            "free": {"oneOf": [{"type": "string"}, {"enum": ["x"]}]}}}));
        let mut dropped: Vec<_> = drop_harmony_unread(&mut unread, &[])
            .into_iter()
            .chain(drop_harmony_unions(
                &mut unread,
                &[],
                &mut HARMONY_SPLIT_BUDGET.clone(),
            ))
            .map(|d| (d.parameter, d.keyword))
            .collect();
        dropped.sort();
        assert_eq!(
            dropped,
            vec![
                ("copy".to_string(), "$ref"),
                ("free".to_string(), "oneOf"),
                ("overlap".to_string(), "oneOf"),
            ]
        );
    }

    /// A JSON part keeps the definitions its value reaches, transitively,
    /// and every definition when a reference is not one it can follow.
    #[test]
    fn a_value_keeps_the_definitions_it_reaches() {
        let root = json!({"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"type": "integer"},
            "C": {"type": "string"}}, "definitions": {"D": {"type": "null"}}});
        let index = ref_index(&root);
        assert_eq!(
            reached_root(
                &json!({"anyOf": [{"$ref": "#/$defs/A"}, {"type": "null"}]}),
                &root,
                &index
            ),
            json!({"$defs": {"A": {"$ref": "#/$defs/B"}, "B": {"type": "integer"}}})
        );
        assert_eq!(
            reached_root(&json!({"type": "integer"}), &root, &index),
            json!({})
        );
        assert_eq!(
            reached_root(&json!({"$ref": "#/properties/x"}), &root, &index),
            root
        );
        // That fallback copies the definitions alone, never the properties.
        let mut wide = root.clone();
        wide["properties"] = json!({"x": {"type": "array", "items": {"$ref": "#"}}});
        assert_eq!(
            reached_root(&json!({"items": {"$ref": "#"}}), &wide, &ref_index(&wide)),
            root
        );
    }

    /// What a Harmony call cannot read back is reported: a root type other
    /// than an object, a name no tag spells (a call close in it, or past 512
    /// bytes), a keyword beside a reference, a definition a value redefines,
    /// an unsatisfiable enum or const, and a bare literal holding a delimiter.
    #[test]
    fn harmony_checks_report_what_the_tags_cannot_hold() {
        let closes = ["<|call|>".to_string()];
        let mut unread = tool(json!({"type": "array", "properties": {
            "a<|call|>b": {"type": "string"},
            "long": {"type": "string"},
            "shadow": {"type": "array", "items": {"$ref": "#/$defs/X"},
                "$defs": {"X": {"type": "string"}}}},
            "$defs": {"X": {"type": "integer"}}}));
        let long = "n".repeat(MAX_HARMONY_NAME_BYTES + 1);
        unread.parameters.as_mut().unwrap()["properties"]
            .as_object_mut()
            .unwrap()
            .insert(long.clone(), json!({}));
        let mut dropped: Vec<_> = drop_harmony_unread(&mut unread, &closes)
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        dropped.sort();
        assert_eq!(
            dropped,
            vec![
                (String::new(), "type"),
                ("a<|call|>b".to_string(), "properties"),
                (long, "properties"),
                ("shadow".to_string(), "$defs"),
            ]
        );

        let excludes = ["\n</rfl:parameter>".to_string()];
        let mut unions = tool(json!({"type": "object", "properties": {
            "beside": {"$ref": "#/$defs/N", "minimum": 5},
            "empty": {"enum": []},
            "apart": {"type": "string", "const": "a", "enum": ["b"]},
            "cut": {"enum": ["x\n</rfl:parameter>y"]}},
            "$defs": {"N": {"type": "integer"}}}));
        let mut dropped: Vec<_> =
            drop_harmony_unions(&mut unions, &excludes, &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        dropped.sort();
        assert_eq!(
            dropped,
            vec![
                ("apart".to_string(), "const"),
                ("beside".to_string(), "minimum"),
                ("cut".to_string(), "enum"),
                ("empty".to_string(), "enum"),
            ]
        );
        assert_eq!(
            unions.parameters.unwrap()["properties"]["beside"],
            json!({"$ref": "#/$defs/N"})
        );
    }

    /// A value the fold leaves no spelling for, once it drops the JSON no
    /// value satisfies, is reported; one a bare literal still spells is not.
    #[test]
    fn a_value_no_spelling_is_left_for_is_reported() {
        let mut unread = tool(json!({"type": "object", "properties": {
            "listed": {"type": "integer", "enum": ["a"]},
            "constant": {"type": "integer", "const": "a"},
            "kept": {"type": ["string", "integer"], "enum": ["a"]}}}));
        let mut dropped: Vec<_> =
            drop_harmony_unions(&mut unread, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        dropped.sort();
        assert_eq!(
            dropped,
            vec![
                ("constant".to_string(), "const"),
                ("listed".to_string(), "enum"),
            ]
        );
    }

    /// A root `$ref` beside a type that admits no object is not inlined over
    /// that type, so both are reported.
    #[test]
    fn a_root_reference_beside_a_non_object_type_stays() {
        let mut root = tool(json!({"$ref": "#/$defs/Args", "type": "string",
            "$defs": {"Args": {"type": "object", "properties": {"x": {"type": "integer"}}}}}));
        let mut dropped: Vec<_> = inline_harmony_root(&mut root)
            .into_iter()
            .chain(drop_harmony_unread(&mut root, &[]))
            .map(|d| d.keyword)
            .collect();
        dropped.sort();
        assert_eq!(dropped, ["$ref", "type"]);
    }

    /// A type beside a union keeps what each typed branch shares with it,
    /// `integer` being a `number`, and a branch that shares nothing is
    /// reported.
    #[test]
    fn a_union_type_meets_its_typed_branches() {
        let mut unions = tool(json!({"type": "object", "properties": {
            "apart": {"type": "object", "anyOf": [{"type": "integer"}, {"type": "object"}]},
            "met": {"type": "number", "anyOf": [{"type": "integer"},
                {"type": ["string", "number"]}]}}}));
        let dropped: Vec<_> =
            drop_harmony_unions(&mut unions, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        assert_eq!(dropped, vec![("apart".to_string(), "type")]);
        assert_eq!(
            unions.parameters.unwrap()["properties"]["met"],
            json!({"anyOf": [{"type": "integer"}, {"type": "number"}]})
        );
    }

    /// A type beside a union reaches the branches of a union nested in it,
    /// since `split` reads no type beside the nested one either.
    #[test]
    fn a_union_type_reaches_nested_branches() {
        let mut nested = tool(json!({"type": "object", "properties": {
            "x": {"type": "object", "anyOf": [
                {"anyOf": [{"required": ["a"]}, {"type": "integer"}]},
                {"required": ["b"]}]}}}));
        let dropped: Vec<_> =
            drop_harmony_unions(&mut nested, &[], &mut HARMONY_SPLIT_BUDGET.clone())
                .into_iter()
                .map(|d| (d.parameter, d.keyword))
                .collect();
        assert_eq!(dropped, vec![("x".to_string(), "type")]);
        assert_eq!(
            nested.parameters.unwrap()["properties"]["x"],
            json!({"anyOf": [
                {"anyOf": [{"required": ["a"], "type": "object"}, {"type": "integer"}]},
                {"required": ["b"], "type": "object"}]})
        );
    }

    /// The reference checks read schemas: a `const` that spells a `$ref` is
    /// data, left as it is.
    #[test]
    fn a_literal_is_data_not_a_schema() {
        let mut literal = tool(json!({"type": "object", "properties": {
            "x": {"type": "object", "const": {"$ref": "#"}}}}));
        assert!(drop_harmony_unread(&mut literal, &[]).is_empty());
        assert_eq!(
            literal.parameters.unwrap()["properties"]["x"]["const"],
            json!({"$ref": "#"})
        );
    }

    /// The `oneOf` checks draw on the budget the request passes in, so a
    /// request of many tools cannot split past it one tool at a time.
    #[test]
    fn the_one_of_checks_draw_on_the_requests_budget() {
        let overlapping = || {
            tool(json!({"type": "object", "properties": {
                "x": {"oneOf": [{"enum": ["a"]}, {"enum": ["b"]}]}}}))
        };
        let mut empty = 0;
        let dropped: Vec<_> = drop_harmony_unions(&mut overlapping(), &[], &mut empty)
            .into_iter()
            .map(|d| d.keyword)
            .collect();
        assert_eq!(dropped, ["oneOf"], "past the budget the oneOf is unchecked");
        let mut budget = HARMONY_SPLIT_BUDGET;
        assert!(drop_harmony_unions(&mut overlapping(), &[], &mut budget).is_empty());
        assert!(budget < HARMONY_SPLIT_BUDGET);
    }

    #[test]
    fn a_false_value_has_no_spelling_and_is_dropped() {
        let neither = Split {
            bare: None,
            json: None,
        };
        assert_eq!(split_of(json!(false)), neither);
        assert_eq!(split_of(json!({"anyOf": [false, false]})), neither);
        assert_eq!(
            split_of(json!({"anyOf": [false, {"type": "integer"}]})),
            Split {
                bare: None,
                json: Some(json!({"type": "integer"}))
            }
        );
        let mut tool = ToolSchema {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {
                "never": {"anyOf": [false, false]},
                "free": {},
            }})),
        };
        let dropped: Vec<_> = drop_unspelled(&mut tool)
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        assert_eq!(dropped, vec![("never".to_string(), "false")]);
    }
}

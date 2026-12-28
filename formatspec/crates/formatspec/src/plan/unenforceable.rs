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

//! Best effort for the keywords the grammar compiler cannot enforce.
//!
//! A `parameter_tags` tool's top-level values are bare: its parameters, a root
//! `additionalProperties` or `unevaluatedProperties` value, the properties of a
//! root `allOf`, `anyOf` or `oneOf` member, and a `$ref` target only those
//! reach. The compiler refuses a `pattern`, `format` or length bound on one it
//! cannot enforce exactly, failing the whole request with it. Every other
//! string, a quoted key included, is spelled as JSON or as a `key_value` tool's
//! delimited text, and the compiler builds a bounded one as `[^"\\\x00-\x1F]{N,M}`
//! or `[^\\\x00-\x1F]{N,M}`, neither of which can hold a backslash or a
//! newline; counting an escape as one character measured ~700x slower per mask
//! fill. So each such keyword is dropped before the fold and reported, and
//! everything the compiler does enforce is kept.
//!
//! The rules restate the compiler's refusals statically, because the host that
//! plans never links the compiler. The `xgrammar-e2e` tests in
//! `tests/parameter_values.rs` and `tests/escape_bounds.rs` pin each rule to it
//! at its boundary. A root union, which the front door refuses to read back,
//! is pinned by the unit tests alone.
//!
//! The compiler's plain-keyword refusals — the ones this module does not
//! restate — have their own rewrites in `super::converter_refusals`, which run
//! under the relaxed plan options before these drops, so a schema either
//! loses a keyword the compiler refuses on its own kind or keeps its language
//! and fails at the engine.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Value};

use super::converter_refusals::number_as_picojson_i64;
use crate::{ArgumentMarkers, constrain::ToolSchema};

/// The longest length bound the compiler's automaton budget affords on a bare
/// value closed by `</parameter>`. The compiler counts the bounded value's
/// automaton against a fixed state budget, and the automaton grows with the
/// close it excludes, so the bound is measured, not derived:
/// `tests/parameter_values.rs`'s
/// `the_front_door_drops_only_what_the_compiler_refuses` finds 87 built and
/// 88 refused.
const MAX_BARE_BOUND: u64 = 87;

/// [`MAX_BARE_BOUND`] for a `namespace_xml` value, closed by the shipped
/// namespace spelling, one byte longer than `</parameter>`.
/// `tests/e2e_minimax_m3_tokens.rs`'s
/// `the_planner_keeps_exactly_the_bounds_the_backend_builds` finds 84 built and
/// 85 refused. A longer namespace would make the compiler refuse a kept bound,
/// failing the request; a shorter one only drops, and reports, more than it
/// must.
const MAX_TAGGED_BOUND: u64 = 84;

/// [`MAX_BARE_BOUND`] for a `glm_xml` value whose `</arg_value>` close is
/// bytes rather than one token. The compiler builds that value as
/// `BoundedBareValue` (`xgrammar.patch`), whose `fits` check counts its
/// automaton against `TagDispatch::kMaxConstrainedStates`, 2048 states, and
/// refuses a bound over it. `tests/laguna_grammar.rs`'s
/// `the_planner_keeps_exactly_the_maxima_the_backend_builds` finds 87 built
/// and 88 refused. A token close is a counted run of content characters with
/// no such budget.
const MAX_TEXT_CLOSED_BOUND: u64 = 87;

/// The largest length bound the compiler accepts at all.
const MAX_BOUND: u64 = i32::MAX as u64;

const ESCAPE_REASON: &str =
    "a length bound on a string that may need a backslash or newline is not enforced";

const REGEX_REASON: &str = "a length bound beside a pattern or format is not enforced";

const MIN_LENGTH_REASON: &str =
    "a minimum length on a bare value closed by a marker is not enforced";

const TOO_LARGE_REASON: &str = "the bound is too large to enforce on a bare value";

/// The formats whose regex the compiler enforces on a bare value. The other
/// formats it knows (`email` and the two JSON pointers) can spell `<`.
const ENFORCED_FORMATS: [&str; 11] = [
    "date",
    "time",
    "date-time",
    "duration",
    "ipv4",
    "ipv6",
    "hostname",
    "uuid",
    "uri",
    "uri-reference",
    "uri-template",
];

const STRING_KEYWORDS: [&str; 4] = ["pattern", "format", "minLength", "maxLength"];

/// Where an unenforced constraint was declared in the request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DroppedConstraintSource {
    /// A function tool's parameter schema.
    ToolParameters,
    /// The response format's JSON schema.
    ResponseSchema,
}

/// A keyword a tool's parameter or response schema carried and the grammar
/// does not enforce.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct DroppedConstraint {
    /// The request branch whose schema carried this constraint.
    pub source: DroppedConstraintSource,
    pub tool: String,
    pub parameter: String,
    /// The JSON Schema keyword, such as `maxLength`.
    pub keyword: &'static str,
    pub reason: &'static str,
}

impl DroppedConstraint {
    /// Records a constraint with its request source; names never determine source.
    #[must_use]
    pub fn new(
        source: DroppedConstraintSource,
        tool: String,
        parameter: String,
        keyword: &'static str,
        reason: &'static str,
    ) -> Self {
        Self {
            source,
            tool,
            parameter,
            keyword,
            reason,
        }
    }
}

/// How a surface spells an object's keys. A `parameter_tags` tool's root keys
/// are parameter names, bare either way.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Keys {
    /// As a JSON string, whose bounded body is a value's.
    Quoted,
    /// As a bare name over a fixed alphabet, which the compiler bounds exactly.
    Bare,
    /// As a `namespace_xml` tag name, with every value below it, at any
    /// depth, bare text read up to the namespace spelling. The `<` checks
    /// answer for that spelling only when it holds a `<`.
    Tagged { namespace_has_lt: bool },
}

/// Drops the keywords the compiler would refuse on `tool`'s bare values, and
/// every length bound below them, and says which.
pub(crate) fn drop_unenforceable(tool: &mut ToolSchema) -> Vec<DroppedConstraint> {
    let mut dropped = Vec::new();
    if let Some(parameters) = tool.parameters.as_mut() {
        drop_below(
            &tool.name,
            parameters,
            Position::Tool,
            Keys::Quoted,
            Escapes::Admit,
            BareValues::Counted,
            &mut dropped,
        );
        drop_bounds_beside_a_merged_regex(&tool.name, parameters, &mut dropped);
    }
    dropped
}

/// Drops what the compiler would refuse on a `namespace_xml` tool's values,
/// all bare, and what would let one spell `namespace`, which ends it for the
/// reader, and says which. Unlike a `parameter_tags` value, a bare value here
/// takes a `pattern` not anchored at both ends, matched whole.
pub(crate) fn drop_unenforceable_tagged(
    tool: &mut ToolSchema,
    namespace: &str,
) -> Vec<DroppedConstraint> {
    let mut dropped = Vec::new();
    if let Some(parameters) = tool.parameters.as_mut() {
        drop_below(
            &tool.name,
            parameters,
            Position::Tool,
            Keys::Tagged {
                namespace_has_lt: namespace.contains('<'),
            },
            Escapes::Admit,
            BareValues::Counted,
            &mut dropped,
        );
        drop_bounds_beside_a_merged_regex(&tool.name, parameters, &mut dropped);
    }
    dropped
}

/// Drops what the compiler would refuse on a `glm_xml` tool's values: each
/// top-level value is bare, closed by the value-close marker, and everything
/// nested below it is JSON, quoted and escaping. `markers` is how this
/// checkpoint's vocabulary spells that marker, which decides whether a length
/// minimum on a bare value survives.
pub(crate) fn drop_unenforceable_token_closed(
    tool: &mut ToolSchema,
    markers: ArgumentMarkers,
) -> Vec<DroppedConstraint> {
    let mut dropped = Vec::new();
    if let Some(parameters) = tool.parameters.as_mut() {
        drop_below(
            &tool.name,
            parameters,
            Position::Tool,
            Keys::Quoted,
            Escapes::Admit,
            BareValues::TokenClosed(markers),
            &mut dropped,
        );
        drop_bounds_beside_a_merged_regex(&tool.name, parameters, &mut dropped);
    }
    dropped
}

/// Drops the length bounds the compiler cannot keep on the strings of a JSON or
/// `key_value` tool's or a `response_format`'s `schema`, reporting each under
/// `tool`.
pub(crate) fn drop_escape_length_bounds(
    tool: &str,
    schema: Option<&mut Value>,
    keys: Keys,
    dropped: &mut Vec<DroppedConstraint>,
) {
    if let Some(schema) = schema {
        drop_below(
            tool,
            schema,
            Position::Json,
            keys,
            Escapes::Admit,
            BareValues::Counted,
            dropped,
        );
    }
}

/// Drops only the length bounds the compiler refuses outright, those beside a
/// `pattern` or `format` in their subschema or one `allOf` merges into it, from
/// a `response_format` schema.
///
/// A bound the compiler builds without escapes is kept: a client validates the
/// answer against the schema it sent, and the model, which never sees the
/// bound, overruns a `maxLength` far more often than a bounded value needs a
/// backslash or newline.
pub(crate) fn drop_refused_length_bounds(
    tool: &str,
    schema: Option<&mut Value>,
    dropped: &mut Vec<DroppedConstraint>,
) {
    if let Some(schema) = schema {
        let first_drop = dropped.len();
        drop_below(
            tool,
            schema,
            Position::Json,
            Keys::Quoted,
            Escapes::Refuse,
            BareValues::Counted,
            dropped,
        );
        for constraint in &mut dropped[first_drop..] {
            constraint.source = DroppedConstraintSource::ResponseSchema;
        }
    }
}

/// Whether a bounded string spelled as JSON must admit escapes, at the cost of
/// its bounds, or keeps its bounds and refuses escapes.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Escapes {
    Admit,
    Refuse,
}

/// How a bare value's string keywords are dropped: the counted path the
/// `parameter_tags` style builds, or the token-closed one `glm_xml` builds,
/// carrying how the vocabulary spells its value-close marker.
#[derive(Clone, Copy, PartialEq, Eq)]
enum BareValues {
    Counted,
    TokenClosed(ArgumentMarkers),
}

/// What the compiler builds a subschema as.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Position {
    /// A `parameter_tags` tool's parameters object, or a schema the compiler
    /// merges into it or takes in its place.
    Tool,
    /// A `parameter_tags` top-level value: `loosen` keeps the bounds the
    /// compiler counts on a path that admits a backslash.
    Bare,
    /// A member of a bare value's `allOf` or union, which `loosen` on the value
    /// already covers.
    Member,
    /// A string spelled as JSON or delimited text, or a quoted key.
    Json,
    /// A schema below a nested M3 variable-key object, which the backend emits
    /// as JSON and escapes against the namespace delimiter.
    JsonLeaf,
}

const POSITIONS: [Position; 5] = [
    Position::Tool,
    Position::Bare,
    Position::Member,
    Position::Json,
    Position::JsonLeaf,
];

/// Every position the compiler builds one subschema at. A `$ref` target's
/// keywords serve every reference to it, built bare or nested for whichever the
/// compiler meets first, and a `$ref: "#"` builds the parameters object again
/// nested, so each position's rules apply to the one schema.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Positions(u8);

impl Positions {
    fn of(position: Position) -> Self {
        Self(1 << position as u8)
    }

    fn contains(self, position: Position) -> bool {
        self.0 & Self::of(position).0 != 0
    }

    fn is_empty(self) -> bool {
        self.0 == 0
    }

    fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    fn without(self, other: Self) -> Self {
        Self(self.0 & !other.0)
    }

    /// Where `field`'s subschemas sit under a schema at these positions.
    fn below(self, field: &str, keys: Keys, json_leaf_parent: bool) -> Self {
        POSITIONS
            .into_iter()
            .filter(|position| self.contains(*position))
            .filter_map(|position| {
                below(position, field, keys).map(|child| {
                    if json_leaf_parent && matches!(position, Position::Bare | Position::Member) {
                        Position::JsonLeaf
                    } else {
                        child
                    }
                })
            })
            .fold(Self::default(), |below, position| {
                below.union(Self::of(position))
            })
    }

    /// Where a `$ref` from a schema at these positions builds its target: a
    /// member of a bare value is the value.
    fn referenced(self) -> Self {
        if self.contains(Position::Member) {
            self.without(Self::of(Position::Member))
                .union(Self::of(Position::Bare))
        } else {
            self
        }
    }
}

/// The position of `field`'s subschemas under a schema at `position`, or `None`
/// where the grammar builds no value from them. `$defs` are reached through a
/// `$ref` alone. The compiler refuses `not` and an `if` paired with `then` or
/// `else`, and ignores the rest of those, so no bound below one is built.
fn below(position: Position, field: &str, keys: Keys) -> Option<Position> {
    match (position, field) {
        (Position::Tool, "properties" | "additionalProperties" | "unevaluatedProperties") => {
            Some(Position::Bare)
        }
        (Position::Tool, "allOf" | "anyOf" | "oneOf") => Some(Position::Tool),
        (Position::Bare | Position::Member, "allOf" | "anyOf" | "oneOf") => Some(Position::Member),
        (Position::JsonLeaf, "allOf" | "anyOf" | "oneOf") => Some(Position::JsonLeaf),
        // A root key is a bare name.
        (Position::Tool, "propertyNames") => None,
        (Position::JsonLeaf, "propertyNames") => Some(Position::JsonLeaf),
        // A tag name takes a bound alone but not one beside a regex, which
        // the JSON rules drop with every bound.
        (_, "propertyNames") => (keys != Keys::Bare).then_some(Position::Json),
        (
            Position::JsonLeaf,
            "properties"
            | "patternProperties"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "items"
            | "prefixItems"
            | "unevaluatedItems",
        ) => Some(Position::JsonLeaf),
        // Every `namespace_xml` value is bare, a nested one too.
        (Position::Bare | Position::Member, _) if matches!(keys, Keys::Tagged { .. }) => {
            below(Position::Tool, field, keys).map(|_| Position::Bare)
        }
        (
            _,
            "properties"
            | "patternProperties"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "items"
            | "prefixItems"
            | "unevaluatedItems"
            | "allOf"
            | "anyOf"
            | "oneOf",
        ) => Some(Position::Json),
        _ => None,
    }
}

/// Whether the subschema at `pointer` is one the compiler builds as a JSON
/// leaf, because its keys are variable and cannot be paired in XML.
fn json_map_parent(pointer: &[String], keys: Keys, leaves: &BTreeSet<Vec<String>>) -> bool {
    matches!(keys, Keys::Tagged { .. }) && leaves.contains(pointer)
}

/// The keywords from which the compiler infers an untyped schema is an object.
const OBJECT_KEYWORDS: [&str; 11] = [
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
];

/// Whether `object`, as the compiler builds it, is an object with variable
/// keys: an object by its type or inferred from its keywords.
fn variable_json_map(object: &Map<String, Value>) -> bool {
    match object.get("type") {
        Some(Value::String(kind)) if kind != "object" => return false,
        Some(Value::Array(types)) if !types.iter().any(|kind| kind == "object") => return false,
        None if !OBJECT_KEYWORDS.iter().any(|key| object.contains_key(*key)) => return false,
        _ => {}
    }

    // A `false` property forbids its key, so the compiler pairs no tag for it.
    let declared = object
        .get("properties")
        .and_then(Value::as_object)
        .map_or(0, |properties| {
            properties
                .values()
                .filter(|schema| **schema != Value::Bool(false))
                .count()
        });
    let allow_additional = match object.get("additionalProperties") {
        Some(Value::Bool(allow)) => *allow,
        Some(_) => true,
        None => true,
    };
    let allow_unevaluated = if object.contains_key("additionalProperties") {
        allow_additional
    } else {
        match object.get("unevaluatedProperties") {
            Some(Value::Bool(allow)) => *allow,
            Some(_) => true,
            None => true,
        }
    };

    let needs_extra = object
        .get("minProperties")
        .and_then(Value::as_u64)
        .is_some_and(|minimum| minimum > declared as u64);

    ((declared == 0 || needs_extra) && (allow_additional || allow_unevaluated))
        || matches!(object.get("additionalProperties"), Some(Value::Object(_)))
        || (!object.contains_key("additionalProperties")
            && matches!(object.get("unevaluatedProperties"), Some(Value::Object(_))))
        || object
            .get("patternProperties")
            .and_then(Value::as_object)
            .is_some_and(|properties| !properties.is_empty())
        || object.contains_key("propertyNames")
}

/// The compiler's marker for a JSON leaf. Every `x-modular-` keyword is
/// reserved for compiler metadata.
const JSON_LEAF: &str = "x-modular-json-leaf";
/// The compiler's marker for an object spelling one pinned container literal:
/// a style option that relaxes `required` leaves its members as they are.
const LITERAL: &str = "x-modular-literal";
const RESERVED_PREFIX: &str = "x-modular-";

/// The fields that hold subschemas, as a map of them, a list, or one.
const SCHEMA_MAPS: [&str; 5] = [
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
];
const SCHEMA_LISTS: [&str; 5] = ["allOf", "anyOf", "oneOf", "prefixItems", "items"];
const SCHEMA_VALUES: [&str; 11] = [
    "additionalProperties",
    "unevaluatedProperties",
    "propertyNames",
    "items",
    "contains",
    "not",
    "if",
    "then",
    "else",
    "unevaluatedItems",
    "additionalItems",
];

/// The subschemas directly below `object`, each with its path from `object`.
pub(super) fn subschemas(object: &Map<String, Value>) -> Vec<([String; 2], &Value)> {
    let mut found = Vec::new();
    for (field, value) in object {
        match value {
            Value::Object(children) if SCHEMA_MAPS.contains(&field.as_str()) => {
                for (key, child) in children {
                    found.push(([field.clone(), key.clone()], child));
                }
            }
            Value::Array(children) if SCHEMA_LISTS.contains(&field.as_str()) => {
                for (index, child) in children.iter().enumerate() {
                    found.push(([field.clone(), index.to_string()], child));
                }
            }
            Value::Object(_) if SCHEMA_VALUES.contains(&field.as_str()) => {
                found.push(([field.clone(), String::new()], value));
            }
            _ => {}
        }
    }
    found
}

/// Removes every reserved keyword a client wrote into `schema`, so only the
/// planner's own metadata reaches the compiler.
pub(crate) fn strip_reserved_keywords(schema: &mut Value) {
    let Value::Object(object) = schema else {
        return;
    };
    object.retain(|key, _| !key.starts_with(RESERVED_PREFIX));
    for (field, value) in object.iter_mut() {
        match value {
            Value::Object(children) if SCHEMA_MAPS.contains(&field.as_str()) => {
                children.values_mut().for_each(strip_reserved_keywords);
            }
            Value::Array(children) if SCHEMA_LISTS.contains(&field.as_str()) => {
                children.iter_mut().for_each(strip_reserved_keywords);
            }
            value if SCHEMA_VALUES.contains(&field.as_str()) => strip_reserved_keywords(value),
            _ => {}
        }
    }
}

/// The pointers of the subschemas the compiler builds as JSON leaves, each
/// decided on the object the compiler builds there: an `allOf` merged into its
/// parent, a union branch with its parent's other keywords folded in and then
/// its own `allOf` merged, and a property two merged members declare as the
/// conjunction of both. Composition members are decided through their parent
/// alone.
fn json_leaves(root: &Value) -> BTreeSet<Vec<String>> {
    let mut leaves = Leaves {
        root,
        alone: BTreeSet::new(),
        conjoined: BTreeMap::new(),
        deciding: Vec::new(),
        nested: MAX_NESTED_DECISIONS,
    };
    leaves.walk(root, &mut Vec::new(), true);
    let Leaves {
        alone, conjoined, ..
    } = leaves;
    let mut leaves: BTreeSet<_> = alone
        .into_iter()
        .filter(|pointer| !conjoined.contains_key(pointer))
        .collect();
    leaves.extend(
        conjoined
            .into_iter()
            .filter_map(|(pointer, leaf)| leaf.then_some(pointer)),
    );
    leaves
}

struct Leaves<'a> {
    root: &'a Value,
    /// Decided on the subschema as written.
    alone: BTreeSet<Vec<String>>,
    /// Decided inside a conjoined property, which the compiler builds only
    /// conjoined, so this outranks the subschema's decision alone.
    conjoined: BTreeMap<Vec<String>, bool>,
    /// The decisions in progress, by where each is marked, so a `$ref` cycle
    /// back into one is not followed.
    deciding: Vec<Vec<Vec<String>>>,
    /// How many more folds and conjunctions may be decided inside another.
    nested: usize,
}

/// How many union folds and conjoined properties the leaf decision builds
/// inside another fold or conjunction. The compiler builds one per path that
/// reaches it, which `$ref` members multiply; past this many the rest stay
/// unmarked and are built as member tags. Those directly below a walked
/// subschema grow only with the document, so they are not counted.
const MAX_NESTED_DECISIONS: usize = 1024;

impl<'a> Leaves<'a> {
    fn walk(&mut self, schema: &'a Value, pointer: &mut Vec<String>, own: bool) {
        let Value::Object(object) = schema else {
            return;
        };
        if own {
            let contributors = flatten(self.root, pointer, object);
            self.decide(vec![pointer.clone()], &contributors, false);
        }
        for (path, child) in subschemas(object) {
            let composed = matches!(path[0].as_str(), "allOf" | "anyOf" | "oneOf");
            let depth = pointer.len();
            pointer.extend(path.into_iter().filter(|segment| !segment.is_empty()));
            self.walk(child, pointer, !composed);
            pointer.truncate(depth);
        }
    }

    /// Decides the object the compiler builds from `contributors`, whose
    /// marker it reads at `marked`.
    fn decide(
        &mut self,
        marked: Vec<Vec<String>>,
        contributors: &[Contributor<'a>],
        conjoined: bool,
    ) {
        if self.deciding.contains(&marked) {
            return;
        }
        self.deciding.push(marked.clone());
        self.decide_merged(&marked, contributors, conjoined);
        self.deciding.pop();
    }

    fn nested(
        &mut self,
        marked: Vec<Vec<String>>,
        contributors: &[Contributor<'a>],
        conjoined: bool,
    ) {
        if self.deciding.len() > 1 {
            if self.nested == 0 {
                return;
            }
            self.nested -= 1;
        }
        self.decide(marked, contributors, conjoined);
    }

    fn decide_merged(
        &mut self,
        marked: &[Vec<String>],
        contributors: &[Contributor<'a>],
        conjoined: bool,
    ) {
        let merged = merge(contributors);
        if let Some((keyword, owner)) = merged.union {
            let base: Vec<Contributor<'a>> = contributors
                .iter()
                .map(|contributor| {
                    let mut contributor = contributor.clone();
                    contributor.folded.push(keyword);
                    contributor
                })
                .collect();
            let owner = &contributors[owner];
            let Some(Value::Array(branches)) = owner.object.get(keyword) else {
                return;
            };
            for (index, branch) in branches.iter().enumerate() {
                let Value::Object(branch) = branch else {
                    continue;
                };
                let mut at = owner.pointer.clone();
                at.extend([keyword.to_string(), index.to_string()]);
                let mut fold = flatten(self.root, &at, branch);
                fold.extend(base.iter().cloned());
                self.nested(vec![at], &fold, conjoined);
            }
            // Each branch builds the base's properties, so they are decided
            // in its fold.
            return;
        }
        let leaf = variable_json_map(&merged.object);
        for pointer in marked {
            if conjoined {
                *self.conjoined.entry(pointer.clone()).or_default() |= leaf;
            } else if leaf {
                self.alone.insert(pointer.clone());
            }
        }
        for declarations in merged.conjoined {
            let mut budget = MAX_ALL_OF_REF_INLINES;
            let mut conjunction = Vec::new();
            for (pointer, declaration) in &declarations {
                collect_member(
                    self.root,
                    pointer,
                    declaration,
                    &mut Vec::new(),
                    &mut budget,
                    &mut conjunction,
                );
            }
            let marked = declarations.into_iter().map(|(pointer, _)| pointer);
            self.nested(marked.collect(), &conjunction, true);
        }
    }
}

/// A schema the compiler conjoins, without its `allOf` and the unions a fold
/// already took apart.
#[derive(Clone)]
struct Contributor<'a> {
    pointer: Vec<String>,
    object: &'a Map<String, Value>,
    folded: Vec<&'static str>,
}

impl<'a> Contributor<'a> {
    fn keywords(&self) -> impl Iterator<Item = (&'a String, &'a Value)> {
        self.object
            .iter()
            .filter(|(key, _)| *key != "allOf" && !self.folded.contains(&key.as_str()))
    }
}

/// How many `$ref` members one merge inlines before the compiler refuses it.
const MAX_ALL_OF_REF_INLINES: usize = 64;

/// What the compiler conjoins for `object` at `pointer`: its own keywords,
/// then each `allOf` member's and theirs, a local `$ref` member as its target,
/// in document order.
fn flatten<'a>(
    root: &'a Value,
    pointer: &[String],
    object: &'a Map<String, Value>,
) -> Vec<Contributor<'a>> {
    let mut found = Vec::new();
    let mut budget = MAX_ALL_OF_REF_INLINES;
    collect(
        root,
        pointer,
        object,
        &mut Vec::new(),
        &mut budget,
        &mut found,
    );
    found
}

fn collect<'a>(
    root: &'a Value,
    pointer: &[String],
    object: &'a Map<String, Value>,
    references: &mut Vec<Vec<String>>,
    budget: &mut usize,
    found: &mut Vec<Contributor<'a>>,
) {
    found.push(Contributor {
        pointer: pointer.to_vec(),
        object,
        folded: Vec::new(),
    });
    let Some(Value::Array(members)) = object.get("allOf") else {
        return;
    };
    for (index, member) in members.iter().enumerate() {
        let mut at = pointer.to_vec();
        at.extend(["allOf".to_string(), index.to_string()]);
        collect_member(root, &at, member, references, budget, found);
    }
}

/// Collects one conjoined member. The compiler refuses a `$ref` member that
/// reaches itself or exceeds its inline budget, so neither is followed.
fn collect_member<'a>(
    root: &'a Value,
    pointer: &[String],
    member: &'a Value,
    references: &mut Vec<Vec<String>>,
    budget: &mut usize,
    found: &mut Vec<Contributor<'a>>,
) {
    let Value::Object(member) = member else {
        return;
    };
    let Some(target) = member
        .get("$ref")
        .and_then(Value::as_str)
        .and_then(local_pointer)
    else {
        return collect(root, pointer, member, references, budget, found);
    };
    if references.contains(&target) || *budget == 0 {
        return;
    }
    let Some(Value::Object(object)) = resolve(root, &target) else {
        return collect(root, pointer, member, references, budget, found);
    };
    *budget -= 1;
    references.push(target.clone());
    collect(root, &target, object, references, budget, found);
    references.pop();
}

/// The object the compiler merges from its contributors, as the leaf decision
/// reads it.
struct Merged<'a> {
    /// The merged keywords, a schema reduced to its kind: declared and pattern
    /// names join, a closed additional or unevaluated keyword closes, a schema
    /// one opens with a schema, and the largest `minProperties` holds.
    object: Map<String, Value>,
    /// Each property two contributors declare differently, which the compiler
    /// builds as the conjunction of its declarations.
    conjoined: Vec<Vec<Declaration<'a>>>,
    /// The union keyword the compiler dispatches on, and the contributor whose
    /// branches it builds.
    union: Option<(&'static str, usize)>,
}

/// A property's schema in one contributor, by its pointer.
type Declaration<'a> = (Vec<String>, &'a Value);

/// One property's declarations as the compiler conjoins them: a repeat keeps
/// the first, and `false` on either side wins.
#[derive(Clone, Copy)]
enum Declared<'a> {
    Unseen,
    Once(&'a Value),
    Conjoined,
    Forbidden,
}

fn merge<'a>(contributors: &[Contributor<'a>]) -> Merged<'a> {
    let mut object = Map::new();
    let mut properties: BTreeMap<&'a str, (Declared<'a>, Vec<Declaration<'a>>)> = BTreeMap::new();
    for contributor in contributors {
        for (key, value) in contributor.keywords() {
            if key == "properties" {
                object.entry(key.clone()).or_insert(Value::Null);
                for (name, schema) in value.as_object().into_iter().flatten() {
                    let (declared, declarations) = properties
                        .entry(name.as_str())
                        .or_insert((Declared::Unseen, Vec::new()));
                    *declared = match *declared {
                        _ if *schema == Value::Bool(false) => Declared::Forbidden,
                        Declared::Unseen => Declared::Once(schema),
                        Declared::Once(first) if first == schema => continue,
                        Declared::Once(_) | Declared::Conjoined => Declared::Conjoined,
                        Declared::Forbidden => Declared::Forbidden,
                    };
                    if schema.is_object() {
                        let mut at = contributor.pointer.clone();
                        at.extend(["properties".to_string(), name.clone()]);
                        declarations.push((at, schema));
                    }
                }
                continue;
            }
            let value = match (key.as_str(), value) {
                ("type", _) => value.clone(),
                ("patternProperties", Value::Object(names)) => Value::Object(
                    names
                        .keys()
                        .map(|name| (name.clone(), Value::Null))
                        .collect(),
                ),
                (_, Value::Object(_)) => Value::Object(Map::new()),
                (_, Value::Array(_)) => Value::Array(Vec::new()),
                _ => value.clone(),
            };
            match (key.as_str(), object.get_mut(key)) {
                (_, None) => {
                    object.insert(key.clone(), value);
                }
                ("patternProperties", Some(Value::Object(names))) => {
                    if let Value::Object(more) = value {
                        names.extend(more);
                    }
                }
                ("additionalProperties" | "unevaluatedProperties", Some(existing))
                    if *existing != Value::Bool(false)
                        && (value == Value::Bool(false) || value.is_object()) =>
                {
                    *existing = value;
                }
                ("minProperties", Some(existing)) if value.as_u64() > existing.as_u64() => {
                    *existing = value;
                }
                _ => {}
            }
        }
    }
    if object.contains_key("properties") {
        let names = properties
            .iter()
            .map(|(name, (declared, _))| {
                let allowed = !matches!(declared, Declared::Forbidden);
                (name.to_string(), Value::Bool(allowed))
            })
            .collect();
        object.insert("properties".to_string(), Value::Object(names));
    }
    let conjoined = properties
        .into_values()
        .filter(|(declared, _)| matches!(declared, Declared::Conjoined))
        .map(|(_, declarations)| declarations)
        .collect();
    let union = ["anyOf", "oneOf"].into_iter().find_map(|keyword| {
        contributors
            .iter()
            .position(|contributor| {
                contributor
                    .keywords()
                    .any(|(key, value)| key == keyword && value.is_array())
            })
            .map(|owner| (keyword, owner))
    });
    Merged {
        object,
        conjoined,
        union,
    }
}

/// Marks every subschema the compiler builds as a JSON leaf below a
/// `namespace_xml` call. The compiler reads an absent marker as false.
pub(crate) fn mark_xml_json_leaves(schema: &mut Value) {
    for pointer in json_leaves(schema) {
        if let Some(Value::Object(object)) = resolve_through_arrays_mut(schema, &pointer) {
            object.insert(JSON_LEAF.to_string(), Value::Bool(true));
        }
    }
}

/// Rewrites every object or array in a `const` or `enum` below a
/// `namespace_xml` call into the schema admitting exactly that value. The wire
/// spells an object as member tags and an array as `item` tags, so a container
/// literal has no text of its own and the compiler refuses one; pinned member
/// by member it compiles to that same spelling. An `enum`'s scalars stay one
/// `enum` branch beside the containers', as MAX Serve's M3 grammar rewrites
/// them.
pub(crate) fn expand_xml_container_literals(schema: &mut Value) {
    let Value::Object(object) = schema else {
        return;
    };
    for (field, value) in object.iter_mut() {
        match value {
            Value::Object(children) if SCHEMA_MAPS.contains(&field.as_str()) => {
                children
                    .values_mut()
                    .for_each(expand_xml_container_literals);
            }
            Value::Array(children) if SCHEMA_LISTS.contains(&field.as_str()) => {
                children.iter_mut().for_each(expand_xml_container_literals);
            }
            Value::Object(_) if SCHEMA_VALUES.contains(&field.as_str()) => {
                expand_xml_container_literals(value);
            }
            _ => {}
        }
    }
    let is_container = |value: &Value| value.is_object() || value.is_array();
    for key in ["const", "enum"] {
        let literals = match object.get(key) {
            Some(Value::Array(values)) if key == "enum" => values.clone(),
            Some(value) if key == "const" => vec![value.clone()],
            _ => continue,
        };
        if !literals.iter().any(is_container) {
            continue;
        }
        object.shift_remove(key);
        let (containers, scalars): (Vec<Value>, Vec<Value>) =
            literals.into_iter().partition(is_container);
        let mut branches: Vec<Value> = containers.iter().map(literal_schema).collect();
        if !scalars.is_empty() {
            branches.push(serde_json::json!({ "enum": scalars }));
        }
        // A union the schema already has must hold beside the literal's.
        if object.contains_key("anyOf") {
            let all_of = object
                .entry("allOf")
                .or_insert_with(|| Value::Array(Vec::new()));
            if let Value::Array(members) = all_of {
                members.push(serde_json::json!({ "anyOf": branches }));
            }
        } else {
            object.insert("anyOf".to_string(), Value::Array(branches));
        }
    }
}

/// The schema admitting exactly `value`, with no container literal in it.
/// Each object is marked as a literal, so `xml_nullable_members_optional`
/// keeps a `null` member required: the reader fills an omitted member only
/// from a declared schema's `required`, which a `const` has none of.
fn literal_schema(value: &Value) -> Value {
    match value {
        Value::Object(members) => serde_json::json!({
            "type": "object",
            "properties": members
                .iter()
                .map(|(key, member)| (key.clone(), literal_schema(member)))
                .collect::<Map<String, Value>>(),
            "required": members.keys().cloned().collect::<Vec<_>>(),
            "additionalProperties": false,
            LITERAL: true,
        }),
        Value::Array(items) => serde_json::json!({
            "type": "array",
            "prefixItems": items.iter().map(literal_schema).collect::<Vec<_>>(),
            "items": false,
            "minItems": items.len(),
            "maxItems": items.len(),
        }),
        scalar => serde_json::json!({ "const": scalar }),
    }
}

/// Whether the compiler reads `field` of `object` at all: it takes
/// `unevaluatedProperties` only without `additionalProperties`, and
/// `unevaluatedItems` only without `items`.
fn read(object: &Map<String, Value>, field: &str) -> bool {
    match field {
        "unevaluatedProperties" => !object.contains_key("additionalProperties"),
        "unevaluatedItems" => !object.contains_key("items"),
        _ => true,
    }
}

/// The name a report gives `field`'s subschemas under one named `name`. No
/// parameter names a position on a tool's parameters object, so its field
/// does, except where the field holds parameters.
fn prefix(tool: bool, field: &str, name: &str) -> String {
    match field {
        "properties" | "allOf" | "anyOf" | "oneOf" if tool => name.to_string(),
        "propertyNames" => join(name, field),
        _ if tool => join(name, field),
        _ => name.to_string(),
    }
}

fn drop_below(
    tool: &str,
    schema: &mut Value,
    start: Position,
    keys: Keys,
    escapes: Escapes,
    bare: BareValues,
    dropped: &mut Vec<DroppedConstraint>,
) {
    let start = Positions::of(start);
    let leaves = if matches!(keys, Keys::Tagged { .. }) {
        json_leaves(schema)
    } else {
        BTreeSet::new()
    };
    let Reached { positions, order } = Reach::of(schema, start, keys, &leaves);
    let mut walk = Walk {
        tool,
        keys,
        leaves: &leaves,
        escapes,
        bare,
        reached: &positions,
        walked: BTreeSet::new(),
        merges: Vec::new(),
        dropped,
    };
    walk.schema(schema, &mut Vec::new(), true, "", start);
    // A target below another is walked with it, so the outer one goes first.
    let mut targets: Vec<&Vec<String>> = order.iter().collect();
    targets.sort_by_key(|pointer| pointer.len());
    for pointer in targets {
        if walk.walked.contains(pointer) {
            continue;
        }
        let reached = positions[pointer];
        let name = if reached.contains(Position::Tool) {
            String::new()
        } else {
            pointer.join(".")
        };
        if let Some(target) = resolve_mut(schema, pointer) {
            walk.schema(target, &mut pointer.clone(), true, &name, reached);
        }
    }
    let Walk { merges, .. } = walk;
    drop_bounds_beside_an_all_of_regex(tool, schema, &merges, dropped);
}

/// The positions a local `$ref` reaches each target at, and the targets in the
/// order they were found. A target no reference reaches is never built, so its
/// bounds are left alone and not reported.
struct Reached {
    positions: BTreeMap<Vec<String>, Positions>,
    order: Vec<Vec<String>>,
}

/// Finds what [`Reached`] holds before anything is dropped.
struct Reach<'a> {
    root: &'a Value,
    keys: Keys,
    leaves: &'a BTreeSet<Vec<String>>,
    seen: BTreeMap<Vec<String>, Positions>,
    reached: Reached,
    pending: Vec<(Vec<String>, Positions)>,
}

impl<'a> Reach<'a> {
    fn of(
        root: &'a Value,
        start: Positions,
        keys: Keys,
        leaves: &'a BTreeSet<Vec<String>>,
    ) -> Reached {
        let mut reach = Self {
            root,
            keys,
            leaves,
            seen: BTreeMap::new(),
            reached: Reached {
                positions: BTreeMap::new(),
                order: Vec::new(),
            },
            pending: Vec::new(),
        };
        reach.schema(root, &mut Vec::new(), start);
        while let Some((mut pointer, positions)) = reach.pending.pop() {
            if let Some(target) = resolve(reach.root, &pointer) {
                reach.schema(target, &mut pointer, positions);
            }
        }
        reach.reached
    }

    fn schema(&mut self, schema: &'a Value, pointer: &mut Vec<String>, positions: Positions) {
        let seen = self.seen.entry(pointer.clone()).or_default();
        // Only the positions new here have anything below them left to find.
        let positions = positions.without(*seen);
        if positions.is_empty() {
            return;
        }
        *seen = seen.union(positions);
        let Value::Object(object) = schema else {
            return;
        };
        let json_leaf_parent = json_map_parent(pointer, self.keys, self.leaves);
        if let Some(target) = object
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(local_pointer)
        {
            let referenced = positions.referenced();
            match self.reached.positions.get_mut(&target) {
                Some(reached) => *reached = reached.union(referenced),
                None => {
                    self.reached.order.push(target.clone());
                    self.reached.positions.insert(target.clone(), referenced);
                }
            }
            self.pending.push((target, referenced));
        }
        for (field, value) in object {
            let below = positions.below(field, self.keys, json_leaf_parent);
            if below.is_empty() || !read(object, field) {
                continue;
            }
            pointer.push(field.clone());
            match value {
                Value::Object(map)
                    if matches!(field.as_str(), "properties" | "patternProperties") =>
                {
                    for (key, child) in map {
                        pointer.push(key.clone());
                        self.schema(child, pointer, below);
                        pointer.pop();
                    }
                }
                Value::Array(members) => {
                    for (index, child) in members.iter().enumerate() {
                        pointer.push(index.to_string());
                        self.schema(child, pointer, below);
                        pointer.pop();
                    }
                }
                child => self.schema(child, pointer, below),
            }
            pointer.pop();
        }
    }
}

/// Drops what each subschema's positions cannot keep, parents first so a bare
/// value's `allOf` is merged before its members are seen.
struct Walk<'a> {
    tool: &'a str,
    keys: Keys,
    /// The subschemas the compiler builds as JSON leaves.
    leaves: &'a BTreeSet<Vec<String>>,
    escapes: Escapes,
    bare: BareValues,
    reached: &'a BTreeMap<Vec<String>, Positions>,
    /// The pointers walked so far, of the subschemas a `$ref` could name: those
    /// not below an array.
    walked: BTreeSet<Vec<String>>,
    /// Under [`Escapes::Refuse`], the subschemas an `allOf` merges into.
    merges: Vec<(Vec<String>, String)>,
    dropped: &'a mut Vec<DroppedConstraint>,
}

impl Walk<'_> {
    fn schema(
        &mut self,
        schema: &mut Value,
        pointer: &mut Vec<String>,
        addressable: bool,
        name: &str,
        inherited: Positions,
    ) {
        let mut positions = inherited;
        if addressable {
            if !self.walked.insert(pointer.clone()) {
                return;
            }
            if let Some(reached) = self.reached.get(pointer.as_slice()) {
                positions = positions.union(*reached);
            }
        }
        let Value::Object(object) = schema else {
            return;
        };
        let json_leaf_parent = json_map_parent(pointer, self.keys, self.leaves);
        let mut drops = Vec::new();
        if positions.contains(Position::Bare) {
            drops.extend(match self.bare {
                BareValues::Counted => loosen(object, self.keys),
                BareValues::TokenClosed(markers) => loosen_token_closed(object, markers),
            });
        }
        if positions.contains(Position::Json) {
            drops.extend(drop_length_bounds(object, self.escapes));
            if self.escapes == Escapes::Refuse
                && object.get("allOf").is_some_and(Value::is_array)
                && !is_all_of_member(pointer)
            {
                self.merges.push((pointer.clone(), name.to_string()));
            }
        }
        if positions.contains(Position::JsonLeaf)
            && (object.contains_key("pattern") || object.contains_key("format"))
        {
            drops.extend(drop_length_bounds(object, self.escapes));
        }
        self.dropped
            .extend(drops.into_iter().map(|(keyword, reason)| {
                DroppedConstraint::new(
                    DroppedConstraintSource::ToolParameters,
                    self.tool.to_string(),
                    name.to_string(),
                    keyword,
                    reason,
                )
            }));
        let tool = positions.contains(Position::Tool);
        let fields: Vec<String> = object
            .keys()
            .filter(|field| read(object, field))
            .cloned()
            .collect();
        for field in fields {
            let below = positions.below(&field, self.keys, json_leaf_parent);
            let Some(value) = object.get_mut(&field).filter(|_| !below.is_empty()) else {
                continue;
            };
            let prefix = prefix(tool, &field, name);
            pointer.push(field.clone());
            match value {
                Value::Object(map)
                    if matches!(field.as_str(), "properties" | "patternProperties") =>
                {
                    for (key, child) in map {
                        pointer.push(key.clone());
                        self.schema(child, pointer, addressable, &join(&prefix, key), below);
                        pointer.pop();
                    }
                }
                Value::Array(members) => {
                    for (index, child) in members.iter_mut().enumerate() {
                        // The members of a root `allOf` or union are the one
                        // parameters object, so none adds to the name.
                        let name = if below.contains(Position::Tool) {
                            prefix.clone()
                        } else {
                            join(&prefix, &index.to_string())
                        };
                        pointer.push(index.to_string());
                        self.schema(child, pointer, false, &name, below);
                        pointer.pop();
                    }
                }
                child => {
                    if field == "propertyNames"
                        && !positions.contains(Position::JsonLeaf)
                        && let Keys::Tagged {
                            namespace_has_lt, ..
                        } = self.keys
                        && let Value::Object(names) = child
                    {
                        let mut dropped = Vec::new();
                        drop_namespace_patterns(names, namespace_has_lt, &mut dropped);
                        self.dropped
                            .extend(dropped.into_iter().map(|(keyword, reason)| {
                                DroppedConstraint::new(
                                    DroppedConstraintSource::ToolParameters,
                                    self.tool.to_string(),
                                    prefix.clone(),
                                    keyword,
                                    reason,
                                )
                            }));
                    }
                    self.schema(child, pointer, addressable, &prefix, below);
                }
            }
            pointer.pop();
        }
    }
}

/// The compiler merges a parameter that more than one of the root's `allOf`
/// contributors declares into one value, which `loosen` on each declaration
/// cannot see whole: a bound in one beside a pattern or format in another is a
/// pair it refuses. So when any declaration of such a parameter still carries
/// a regex after `loosen`, every declaration loses its bounds.
fn drop_bounds_beside_a_merged_regex(
    tool: &str,
    parameters: &mut Value,
    dropped: &mut Vec<DroppedConstraint>,
) {
    let mut declared: BTreeMap<String, Vec<Vec<String>>> = BTreeMap::new();
    let mut contributors = vec![Vec::new()];
    while let Some(contributor) = contributors.pop() {
        let Some(Value::Object(object)) = resolve_through_arrays(parameters, &contributor) else {
            continue;
        };
        if let Some(Value::Object(properties)) = object.get("properties") {
            for name in properties.keys() {
                let mut pointer = contributor.clone();
                pointer.extend(["properties".to_string(), name.clone()]);
                declared.entry(name.clone()).or_default().push(pointer);
            }
        }
        if let Some(Value::Array(members)) = object.get("allOf") {
            for index in 0..members.len() {
                let mut pointer = contributor.clone();
                pointer.extend(["allOf".to_string(), index.to_string()]);
                contributors.push(pointer);
            }
        }
    }
    for (name, pointers) in declared {
        let has_regex = pointers.iter().any(|pointer| {
            resolve_through_arrays(parameters, pointer)
                .and_then(Value::as_object)
                .is_some_and(|schema| {
                    schema.contains_key("pattern") || schema.contains_key("format")
                })
        });
        if pointers.len() < 2 || !has_regex {
            continue;
        }
        for pointer in &pointers {
            let Some(Value::Object(schema)) = resolve_through_arrays_mut(parameters, pointer)
            else {
                continue;
            };
            for keyword in ["minLength", "maxLength"] {
                if schema.remove(keyword).is_some() {
                    dropped.push(DroppedConstraint::new(
                        DroppedConstraintSource::ToolParameters,
                        tool.to_string(),
                        name.clone(),
                        keyword,
                        REGEX_REASON,
                    ));
                }
            }
        }
    }
}

fn resolve_through_arrays<'a>(root: &'a Value, pointer: &[String]) -> Option<&'a Value> {
    pointer.iter().try_fold(root, |node, segment| match node {
        Value::Array(members) => members.get(segment.parse::<usize>().ok()?),
        node => node.as_object()?.get(segment),
    })
}

fn resolve_through_arrays_mut<'a>(
    root: &'a mut Value,
    pointer: &[String],
) -> Option<&'a mut Value> {
    pointer.iter().try_fold(root, |node, segment| match node {
        Value::Array(members) => members.get_mut(segment.parse::<usize>().ok()?),
        node => node.as_object_mut()?.get_mut(segment),
    })
}

/// The compiler merges `allOf` members and their `$ref` targets before reading
/// the string keywords, so a bound that meets a regex there is a pair it refuses.
fn drop_bounds_beside_an_all_of_regex(
    tool: &str,
    schema: &mut Value,
    merges: &[(Vec<String>, String)],
    dropped: &mut Vec<DroppedConstraint>,
) {
    for (pointer, name) in merges {
        let mut contributors = Vec::new();
        all_of_contributors(schema, pointer, name, &mut contributors);
        let objects: Vec<&Map<String, Value>> = contributors
            .iter()
            .filter_map(|(pointer, _)| resolve_through_arrays(schema, pointer)?.as_object())
            .collect();
        let regex = objects
            .iter()
            .any(|object| object.contains_key("pattern") || object.contains_key("format"));
        if !regex
            || !objects.iter().all(|object| string_keywords_apply(object))
            || !merged_bounds_are_sound(&objects)
        {
            continue;
        }
        for (pointer, name) in &contributors {
            let Some(Value::Object(object)) = resolve_through_arrays_mut(schema, pointer) else {
                continue;
            };
            for keyword in ["minLength", "maxLength"] {
                if keyword == "minLength" && bound(object, keyword) == Some(Some(0)) {
                    continue;
                }
                if object.remove(keyword).is_some() {
                    dropped.push(DroppedConstraint::new(
                        DroppedConstraintSource::ToolParameters,
                        tool.to_string(),
                        name.clone(),
                        keyword,
                        REGEX_REASON,
                    ));
                }
            }
        }
    }
}

/// The subschema at `pointer` and everything its `allOf` merges into it, by
/// pointer and report name.
fn all_of_contributors(
    schema: &Value,
    pointer: &[String],
    name: &str,
    contributors: &mut Vec<(Vec<String>, String)>,
) {
    if contributors.iter().any(|(seen, _)| seen == pointer) {
        return;
    }
    contributors.push((pointer.to_vec(), name.to_string()));
    let Some(Value::Array(members)) =
        resolve_through_arrays(schema, pointer).and_then(|node| node.get("allOf"))
    else {
        return;
    };
    for (index, member) in members.iter().enumerate() {
        let mut member_pointer = pointer.to_vec();
        member_pointer.extend(["allOf".to_string(), index.to_string()]);
        all_of_contributors(
            schema,
            &member_pointer,
            &join(name, &index.to_string()),
            contributors,
        );
        if let Some(target) = member
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(local_pointer)
        {
            let target_name = target.join(".");
            all_of_contributors(schema, &target, &target_name, contributors);
        }
    }
}

/// The compiler builds an `allOf` member only merged into its parent.
fn is_all_of_member(pointer: &[String]) -> bool {
    matches!(pointer, [.., field, index] if field == "allOf" && index.parse::<usize>().is_ok())
}

/// Whether the merged bounds are well formed and satisfiable; the compiler
/// refuses any others with or without a regex, so they stay.
fn merged_bounds_are_sound(objects: &[&Map<String, Value>]) -> bool {
    let (mut min, mut max) = (0, MAX_BOUND);
    for object in objects {
        let (Some(low), Some(high)) = (
            bound(object, "minLength").unwrap_or(Some(0)),
            bound(object, "maxLength").unwrap_or(Some(MAX_BOUND)),
        ) else {
            return false;
        };
        (min, max) = (min.max(low), max.min(high));
    }
    min <= max
}

/// A length bound read as the compiler reads it, so `40.0` is 40; `Some(None)`
/// where the compiler refuses it as malformed.
fn bound(schema: &Map<String, Value>, keyword: &str) -> Option<Option<u64>> {
    schema
        .get(keyword)
        .map(|bound| read_bound(bound).filter(|bound| *bound <= MAX_BOUND))
}

/// A non-negative integral bound as the compiler's picojson reads the number.
fn read_bound(value: &Value) -> Option<u64> {
    value
        .as_number()
        .and_then(number_as_picojson_i64)
        .and_then(|bound| u64::try_from(bound).ok())
}

/// Drops the length bounds of a string spelled as JSON or delimited text, or of
/// a quoted key. A malformed or unsatisfiable bound is left for the compiler to
/// refuse, as it does with the bound in place.
fn drop_length_bounds(
    schema: &mut Map<String, Value>,
    escapes: Escapes,
) -> Vec<(&'static str, &'static str)> {
    if !string_keywords_apply(schema) {
        return Vec::new();
    }
    let (min, max) = (bound(schema, "minLength"), bound(schema, "maxLength"));
    if min == Some(None)
        || max == Some(None)
        || matches!((min, max), (Some(Some(min)), Some(Some(max))) if min > max)
    {
        return Vec::new();
    }
    let reason = if schema.contains_key("pattern") || schema.contains_key("format") {
        REGEX_REASON
    } else if escapes == Escapes::Refuse {
        return Vec::new();
    } else {
        ESCAPE_REASON
    };
    let mut dropped = Vec::new();
    // `minLength: 0` bounds nothing, and once `maxLength` is gone the compiler
    // builds the plain body for it.
    if min.is_some_and(|min| min != Some(0)) {
        schema.remove("minLength");
        dropped.push(("minLength", reason));
    }
    if max.is_some() {
        schema.remove("maxLength");
        dropped.push(("maxLength", reason));
    }
    dropped
}

/// The object keys a local `$ref` names from the document root, decoded as the
/// compiler decodes them, or `None` for one it refuses.
fn local_pointer(reference: &str) -> Option<Vec<String>> {
    let fragment = percent_decoded(reference.strip_prefix('#')?)?;
    if fragment.is_empty() {
        return Some(Vec::new());
    }
    fragment
        .strip_prefix('/')?
        .split('/')
        .map(pointer_token)
        .collect()
}

fn percent_decoded(text: &str) -> Option<String> {
    let bytes = text.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            let hex = bytes.get(index + 1..index + 3)?;
            if !hex.iter().all(u8::is_ascii_hexdigit) {
                return None;
            }
            decoded.push(u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?);
            index += 3;
        } else {
            decoded.push(bytes[index]);
            index += 1;
        }
    }
    String::from_utf8(decoded).ok()
}

/// One RFC 6901 reference token: `~1` is `/` and `~0` is `~`.
fn pointer_token(token: &str) -> Option<String> {
    let mut decoded = String::with_capacity(token.len());
    let mut characters = token.chars();
    while let Some(character) = characters.next() {
        decoded.push(match character {
            '~' => match characters.next()? {
                '0' => '~',
                '1' => '/',
                _ => return None,
            },
            character => character,
        });
    }
    Some(decoded)
}

fn resolve<'a>(root: &'a Value, pointer: &[String]) -> Option<&'a Value> {
    pointer
        .iter()
        .try_fold(root, |node, key| node.as_object()?.get(key))
}

fn resolve_mut<'a>(root: &'a mut Value, pointer: &[String]) -> Option<&'a mut Value> {
    pointer
        .iter()
        .try_fold(root, |node, key| node.as_object_mut()?.get_mut(key))
}

fn join(prefix: &str, segment: &str) -> String {
    if prefix.is_empty() {
        segment.to_string()
    } else {
        format!("{prefix}.{segment}")
    }
}

/// Drops from a `namespace_xml` tag-name schema the `pattern`s that could spell
/// the namespace. The reader ends a tag name at the namespace's first
/// occurrence, so a name holding one reads back as a different tag than the
/// grammar admitted. As for a value, the `<` check answers for a namespace that
/// holds a `<`, and under one that does not, every pattern goes.
fn drop_namespace_patterns(
    names: &mut Map<String, Value>,
    namespace_has_lt: bool,
    dropped: &mut Vec<(&'static str, &'static str)>,
) {
    if names
        .get("pattern")
        .and_then(Value::as_str)
        .is_some_and(|pattern| !namespace_has_lt || can_spell_close(pattern))
    {
        names.remove("pattern");
        dropped.push((
            "pattern",
            "the pattern can spell the namespace a tag name must not hold",
        ));
    }
    for union in ["allOf", "anyOf", "oneOf"] {
        if let Some(Value::Array(members)) = names.get_mut(union) {
            for member in members.iter_mut().filter_map(Value::as_object_mut) {
                drop_namespace_patterns(member, namespace_has_lt, dropped);
            }
        }
    }
}

fn loosen(schema: &mut Map<String, Value>, keys: Keys) -> Vec<(&'static str, &'static str)> {
    // A value that cannot be a string, or whose `enum`/`const` the compiler
    // takes over the string keywords, has nothing here to refuse.
    if !string_keywords_apply(schema) {
        return Vec::new();
    }
    let mut dropped = Vec::new();
    hoist_all_of(schema, &mut dropped);
    let tagged = matches!(keys, Keys::Tagged { .. });
    let close_unread = matches!(
        keys,
        Keys::Tagged {
            namespace_has_lt: false,
            ..
        }
    );

    if let Some(pattern) = schema.get("pattern").and_then(Value::as_str) {
        let reason = if !tagged && !is_whole_match(pattern) {
            Some("a pattern not anchored at both ends is not enforced on a bare value")
        } else if close_unread || can_spell_close(pattern) {
            Some("the pattern can spell the value's closing tag")
        } else {
            None
        };
        if let Some(reason) = reason {
            schema.remove("pattern");
            dropped.push(("pattern", reason));
        }
    }

    if let Some(format) = schema.get("format").and_then(Value::as_str) {
        let reason = if schema.contains_key("pattern") {
            Some("a format beside a pattern is not enforced")
        } else if close_unread || !ENFORCED_FORMATS.contains(&format) {
            Some("the format is not enforced on a bare value")
        } else {
            None
        };
        if let Some(reason) = reason {
            schema.remove("format");
            dropped.push(("format", reason));
        }
    }

    // Beside a pattern or format the compiler keeps a length bound only where
    // it forbids nothing the regex admits, so dropping it loses nothing the
    // grammar would have enforced.
    let regex = schema.contains_key("pattern") || schema.contains_key("format");
    let budget = if tagged {
        MAX_TAGGED_BOUND
    } else {
        MAX_BARE_BOUND
    };
    for keyword in ["minLength", "maxLength"] {
        let Some(bound) = schema.get(keyword) else {
            continue;
        };
        let reason = if regex {
            Some(REGEX_REASON)
        } else if read_bound(bound).is_some_and(|bound| bound > budget) {
            Some(TOO_LARGE_REASON)
        } else {
            None
        };
        if let Some(reason) = reason {
            schema.remove(keyword);
            dropped.push((keyword, reason));
        }
    }

    // A union's string arm is the same bare value, `Optional[constr(...)]`
    // among them.
    for union in ["anyOf", "oneOf"] {
        if let Some(Value::Array(members)) = schema.get_mut(union) {
            for member in members {
                if let Value::Object(member) = member {
                    dropped.extend(loosen(member, keys));
                }
            }
        }
    }
    dropped
}

/// A bare value a marker closes, as `glm_xml` spells it.
///
/// Byte-delimited values drop a positive minimum and any maximum above the
/// automaton budget. Token-delimited values keep their minimum, which the
/// backend ignores, and have no budget. Bounds beside a regex are dropped
/// whichever way the close is spelled. See [`ArgumentMarkers`] for why;
/// `tests/escape_bounds.rs`, `tests/glm5_3_grammar.rs` and
/// `tests/laguna_grammar.rs` pin it against the backend.
fn loosen_token_closed(
    schema: &mut Map<String, Value>,
    markers: ArgumentMarkers,
) -> Vec<(&'static str, &'static str)> {
    // A value that cannot be a string, or whose `enum`/`const` the compiler
    // takes over the string keywords, has nothing here to refuse.
    if !string_keywords_apply(schema) {
        return Vec::new();
    }
    let mut dropped = Vec::new();
    hoist_all_of(schema, &mut dropped);
    let regex = schema.contains_key("pattern") || schema.contains_key("format");
    // A malformed or unsatisfiable bound is left for the compiler to refuse,
    // as it does with the bound in place.
    let (min, max) = (bound(schema, "minLength"), bound(schema, "maxLength"));
    let conflicts =
        max == Some(None) || matches!((min, max), (Some(Some(min)), Some(Some(max))) if min > max);
    let unsatisfiable = min == Some(None) || conflicts;
    let text = markers == ArgumentMarkers::Text;
    // TODO(dbyrnes): the token-spelled half leaves a minimum the compiler
    // ignores in the schema, which is this file's one unreported
    // non-enforcement. Report it once the surfaces that would start refusing
    // requests over it have been measured.
    let traps = text && !conflicts && matches!(min, Some(Some(min)) if min > 0);
    // Beside a regex the compiler refuses the pair, whose lengths each forbid
    // the other's, whichever way the close is spelled, so both bounds go and
    // the regex still holds.
    let beside_a_regex = regex && !unsatisfiable && min.is_some_and(|min| min != Some(0));
    if traps || beside_a_regex {
        schema.remove("minLength");
        dropped.push((
            "minLength",
            if regex {
                REGEX_REASON
            } else {
                MIN_LENGTH_REASON
            },
        ));
    }
    if !unsatisfiable && max.is_some() {
        let reason = if regex {
            Some(REGEX_REASON)
        } else if text && matches!(max, Some(Some(max)) if max > MAX_TEXT_CLOSED_BOUND) {
            Some(TOO_LARGE_REASON)
        } else {
            None
        };
        if let Some(reason) = reason {
            schema.remove("maxLength");
            dropped.push(("maxLength", reason));
        }
    }
    // A union's string arm is the same bare value.
    for union in ["anyOf", "oneOf"] {
        if let Some(Value::Array(members)) = schema.get_mut(union) {
            for member in members.iter_mut().filter_map(Value::as_object_mut) {
                dropped.extend(loosen_token_closed(member, markers));
            }
        }
    }
    dropped
}

fn string_keywords_apply(schema: &Map<String, Value>) -> bool {
    if schema.contains_key("enum") || schema.contains_key("const") {
        return false;
    }
    match schema.get("type") {
        None => true,
        Some(Value::String(name)) => name == "string",
        Some(Value::Array(names)) => names.iter().any(|name| name == "string"),
        Some(_) => false,
    }
}

/// Moves the string keywords of `allOf`'s plain members onto the schema, so
/// the rules above see what the compiler merges. The compiler flattens a
/// member's own `allOf` into the same conjunction, so each member's is hoisted
/// into it first. Tighter bounds win; a second, different `pattern` or `format`
/// is one the compiler refuses as conflicting, so it is dropped and the first
/// kept.
fn hoist_all_of(schema: &mut Map<String, Value>, dropped: &mut Vec<(&'static str, &'static str)>) {
    let Some(Value::Array(members)) = schema.get_mut("allOf") else {
        return;
    };
    let mut hoisted = Vec::new();
    for member in members.iter_mut() {
        // A `$ref` member's siblings are ignored under draft 7, so they stay.
        let Value::Object(member) = member else {
            continue;
        };
        if member.contains_key("$ref") {
            continue;
        }
        hoist_all_of(member, dropped);
        for keyword in STRING_KEYWORDS {
            if let Some(value) = member.remove(keyword) {
                hoisted.push((keyword, value));
            }
        }
    }
    members.retain(|member| member.as_object().is_none_or(|member| !member.is_empty()));
    if members.is_empty() {
        schema.remove("allOf");
    }

    for (keyword, value) in hoisted {
        let Some(existing) = schema.get(keyword) else {
            schema.insert(keyword.to_string(), value);
            continue;
        };
        match (keyword, read_bound(existing), read_bound(&value)) {
            ("minLength", Some(existing), Some(incoming)) => {
                schema.insert(keyword.to_string(), existing.max(incoming).into());
            }
            ("maxLength", Some(existing), Some(incoming)) => {
                schema.insert(keyword.to_string(), existing.min(incoming).into());
            }
            ("pattern" | "format", _, _) if *existing != value => {
                dropped.push((keyword, "allOf members set conflicting values"));
            }
            _ => {}
        }
    }
}

/// Whether a pattern, which JSON Schema reads as a search, means the whole
/// match the compiler builds: anchored at both ends, with no top-level
/// alternation for an anchor to bind to one side of. The compiler's own test,
/// byte for byte.
fn is_whole_match(pattern: &str) -> bool {
    let bytes = pattern.as_bytes();
    let [b'^', .., b'$'] = bytes else {
        return false;
    };
    let trailing_backslashes = bytes[..bytes.len() - 1]
        .iter()
        .rev()
        .take_while(|&&byte| byte == b'\\')
        .count();
    if trailing_backslashes % 2 == 1 {
        return false;
    }
    let mut depth = 0i32;
    let mut in_class = false;
    let mut i = 1;
    while i + 1 < bytes.len() {
        match bytes[i] {
            b'\\' => i += 1,
            byte if in_class => in_class = byte != b']',
            b'[' => {
                in_class = true;
                if bytes.get(i + 1) == Some(&b'^') {
                    i += 1;
                }
                if bytes.get(i + 1) == Some(&b']') {
                    i += 1;
                }
            }
            b'(' => depth += 1,
            b')' => depth -= 1,
            b'|' if depth == 0 => return false,
            _ => {}
        }
        i += 1;
    }
    !in_class && depth == 0
}

/// Whether a pattern can spell `<`, the first character of `</parameter>`: a
/// wildcard (`.`, a negated class, `\D`, `\W`, `\S`), or a literal or class
/// member on it. A `\p` class is assumed to, as the compiler cannot read one.
fn can_spell_close(pattern: &str) -> bool {
    let mut chars = pattern.chars().peekable();
    while let Some(character) = chars.next() {
        match character {
            '.' | '<' => return true,
            '\\' => match escape(&mut chars) {
                Escaped::Wide | Escaped::Char('<') => return true,
                Escaped::Char(_) | Escaped::Narrow => {}
            },
            '[' => {
                if chars.next_if_eq(&'^').is_some() {
                    return true;
                }
                if class_admits_close(&mut chars) {
                    return true;
                }
            }
            _ => {}
        }
    }
    false
}

enum Escaped {
    Char(char),
    /// `\d`, `\w`, `\s`, an anchor or a back-reference: nothing that is `<`.
    Narrow,
    /// A class that admits `<`, or one this check cannot read.
    Wide,
}

fn escape(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> Escaped {
    let hex = |chars: &mut std::iter::Peekable<std::str::Chars<'_>>, digits: usize| {
        let code: String = (0..digits).filter_map(|_| chars.next()).collect();
        u32::from_str_radix(&code, 16)
            .ok()
            .and_then(char::from_u32)
            .map_or(Escaped::Wide, Escaped::Char)
    };
    match chars.next() {
        None => Escaped::Narrow,
        Some('D' | 'W' | 'S' | 'p' | 'P') => Escaped::Wide,
        Some('d' | 'w' | 's' | 'b' | 'B' | '0'..='9') => Escaped::Narrow,
        Some('x') => hex(chars, 2),
        Some('u') => hex(chars, 4),
        Some(character) => Escaped::Char(character),
    }
}

/// Reads a class up to its closing `]` and says whether it holds `<`.
fn class_admits_close(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    let mut admits = false;
    let mut previous: Option<char> = None;
    let mut first = true;
    while let Some(character) = chars.next() {
        let member = match character {
            ']' if !first => return admits,
            '\\' => match escape(chars) {
                Escaped::Char(character) => Some(character),
                Escaped::Narrow => None,
                Escaped::Wide => {
                    admits = true;
                    None
                }
            },
            '-' if previous.is_some() && chars.peek().is_some_and(|next| *next != ']') => {
                let low = previous.take().unwrap_or_default();
                let high = match chars.next() {
                    Some('\\') => match escape(chars) {
                        Escaped::Char(character) => character,
                        Escaped::Narrow | Escaped::Wide => char::MAX,
                    },
                    Some(character) => character,
                    None => char::MAX,
                };
                admits |= (low..=high).contains(&'<');
                first = false;
                continue;
            }
            character => Some(character),
        };
        admits |= member == Some('<');
        previous = member;
        first = false;
    }
    admits
}

#[cfg(test)]
mod tests {

    /// Every production construction site declares its source. Response-schema
    /// drops retag the shared walker, which the response-source tests exercise.
    #[test]
    fn every_drop_construction_site_requires_an_explicit_source() {
        for (name, source, count) in [
            ("plan", include_str!("../plan.rs"), 1),
            (
                "converter_refusals",
                include_str!("converter_refusals.rs"),
                4,
            ),
            ("unenforceable", include_str!("unenforceable.rs"), 4),
            ("channel_values", include_str!("channel_values.rs"), 4),
        ] {
            let production = source
                .split("#[cfg(test)]")
                .next()
                .expect("production source");
            let compact: String = production.chars().filter(|c| !c.is_whitespace()).collect();
            let sites: Vec<_> = compact.split("DroppedConstraint::new(").skip(1).collect();
            assert_eq!(
                sites.len(),
                count,
                "{name}: update the construction-site inventory"
            );
            assert!(
                sites
                    .iter()
                    .all(|site| site.starts_with("DroppedConstraintSource::ToolParameters,")),
                "{name}: every walker construction must declare its source"
            );
        }
    }
    use serde_json::json;

    use super::*;

    #[test]
    fn xml_container_literals_expand_to_the_schema_admitting_exactly_them() {
        let expanded = |mut schema: Value| {
            expand_xml_container_literals(&mut schema);
            schema
        };
        let pinned = json!({"type": "object", "properties": {"k": {"const": 1}},
            "required": ["k"], "additionalProperties": false, "x-modular-literal": true});
        assert_eq!(
            expanded(json!({"enum": ["a", {"k": 1}, 2]})),
            json!({"anyOf": [pinned, {"enum": ["a", 2]}]})
        );
        assert_eq!(
            expanded(json!({"const": [{"k": 1}]})),
            json!({"anyOf": [{"type": "array", "prefixItems": [pinned], "items": false,
                "minItems": 1, "maxItems": 1}]})
        );
        assert_eq!(
            expanded(json!({"anyOf": [{"type": "object"}], "enum": [{"k": 1}]})),
            json!({"anyOf": [{"type": "object"}], "allOf": [{"anyOf": [pinned]}]})
        );
        assert_eq!(
            expanded(json!({"properties": {"enum": {"enum": [{"k": 1}]}},
                "$defs": {"d": {"const": {"k": 1}}}})),
            json!({"properties": {"enum": {"anyOf": [pinned]}},
                "$defs": {"d": {"anyOf": [pinned]}}})
        );
        let scalars = json!({"enum": ["a", 1], "const": "a", "default": {"k": 1}});
        assert_eq!(expanded(scalars.clone()), scalars);
    }

    fn loosened(schema: Value) -> (Value, Vec<&'static str>) {
        let mut tool = ToolSchema {
            name: "f".to_string(),
            parameters: Some(json!({"type": "object", "properties": {"v": schema}})),
        };
        let dropped = drop_unenforceable(&mut tool)
            .into_iter()
            .map(|dropped| dropped.keyword)
            .collect();
        let parameters = tool.parameters.expect("the tool keeps its schema");
        (parameters["properties"]["v"].clone(), dropped)
    }

    const NAMESPACE: &str = "]<]ns[>[";

    /// What [`drop_unenforceable_tagged`] leaves of a property `v` declared as
    /// `schema` under `namespace`, and the drops it reports.
    fn tagged(schema: Value, namespace: &str) -> (Value, Vec<(String, &'static str)>) {
        let mut tool = ToolSchema {
            name: "f".to_string(),
            parameters: Some(json!({"type": "object", "properties": {"v": schema}})),
        };
        let dropped: Vec<_> = drop_unenforceable_tagged(&mut tool, namespace)
            .into_iter()
            .map(|dropped| (dropped.parameter, dropped.keyword))
            .collect();
        let parameters = tool.parameters.expect("the tool keeps its schema");
        (parameters["properties"]["v"].clone(), dropped)
    }

    /// A `namespace_xml` value is bare at every depth, so a bound the budget
    /// affords is kept nested too, as is a pattern not anchored at both ends;
    /// a bound past the budget or beside a regex goes, as on a
    /// `parameter_tags` value, and a tag name loses its bounds as a quoted
    /// key does.
    #[test]
    fn a_tagged_value_keeps_its_bounds_at_every_depth() {
        for schema in [
            json!({"type": "string", "maxLength": 84, "minLength": 84}),
            json!({"type": "string", "pattern": "^[a-z]+"}),
            json!({"type": "string", "format": "date"}),
            json!({"type": "object", "properties": {"c": {"type": "string", "maxLength": 3}}}),
            json!({"type": "array", "items": {"type": "string", "maxLength": 2}}),
            json!({"type": "object", "additionalProperties": {"type": "string", "maxLength": 2}}),
        ] {
            assert_eq!(
                tagged(schema.clone(), NAMESPACE),
                (schema.clone(), vec![]),
                "{schema}"
            );
        }
        for (schema, parameter, keyword) in [
            (json!({"type": "string", "maxLength": 85}), "v", "maxLength"),
            (
                json!({"type": "string", "format": "date", "maxLength": 5}),
                "v",
                "maxLength",
            ),
            (
                json!({"type": "object", "properties": {"c": {"type": "string", "maxLength": 85}}}),
                "v.c",
                "maxLength",
            ),
            (
                json!({"type": "array", "items": {"type": "string", "pattern": "^a$", "minLength": 1}}),
                "v",
                "minLength",
            ),
            (
                json!({"type": "object", "propertyNames": {"pattern": "^[a-z]+$", "maxLength": 3}}),
                "v.propertyNames",
                "maxLength",
            ),
        ] {
            let (_, dropped) = tagged(schema.clone(), NAMESPACE);
            assert_eq!(dropped, vec![(parameter.to_string(), keyword)], "{schema}");
        }
    }

    /// The reader ends a tagged value at the first namespace spelling, so a
    /// pattern or format that could spell it would read back as a different
    /// value than the grammar admitted. One that cannot spell the namespace's
    /// `<` cannot spell the namespace; under a namespace with no `<`, the
    /// check proves nothing and every regex goes.
    #[test]
    fn a_tagged_value_drops_a_regex_that_can_spell_the_namespace() {
        for (schema, dropped) in [
            (
                json!({"type": "string", "pattern": "^.*$"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^[^a]+$"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^[a-z<>\\[\\]]+$"}),
                vec!["pattern"],
            ),
            (json!({"type": "string", "pattern": "^[a-z]+$"}), vec![]),
            (json!({"type": "string", "format": "email"}), vec!["format"]),
            (json!({"type": "string", "format": "uri"}), vec![]),
            (
                json!({"type": "string", "format": "uri", "pattern": "^[a-z]+$"}),
                vec!["format"],
            ),
        ] {
            let (_, reported) = tagged(schema.clone(), NAMESPACE);
            let keywords: Vec<_> = reported.into_iter().map(|(_, keyword)| keyword).collect();
            assert_eq!(keywords, dropped, "{schema}");
        }
        for schema in [
            json!({"type": "string", "pattern": "^[a-z]+$"}),
            json!({"type": "string", "format": "date"}),
        ] {
            let (kept, _) = tagged(schema.clone(), "@ns@");
            assert_eq!(kept, json!({"type": "string"}), "{schema}");
        }
    }

    #[test]
    fn a_nested_json_map_keeps_regexes_safe_from_the_namespace() {
        let schema = json!({
            "type": "object",
            "additionalProperties": {
                "type": "string",
                "pattern": "^[^a]{2}$"
            }
        });
        let (kept, dropped) = tagged(schema.clone(), NAMESPACE);
        assert_eq!(kept, schema);
        assert!(dropped.is_empty());
    }

    #[test]
    fn a_shared_regex_ref_stays_unsafe_when_also_built_as_bare_xml() {
        let mut tool = ToolSchema {
            name: "f".to_string(),
            parameters: Some(json!({
                "type": "object",
                "properties": {
                    "m": {
                        "type": "object",
                        "additionalProperties": {"$ref": "#/$defs/S"}
                    },
                    "u": {"$ref": "#/$defs/S"}
                },
                "required": ["m", "u"],
                "$defs": {
                    "S": {"type": "string", "pattern": "^[^a]{2}$"}
                }
            })),
        };

        let dropped = drop_unenforceable_tagged(&mut tool, NAMESPACE);
        assert_eq!(dropped.len(), 1);
        assert_eq!(dropped[0].parameter, "$defs.S");
        assert_eq!(dropped[0].keyword, "pattern");
        assert!(
            tool.parameters.unwrap()["$defs"]["S"]
                .get("pattern")
                .is_none()
        );
    }

    /// A tag name is read up to the namespace, so a `propertyNames` pattern
    /// that could spell it is dropped like a value's; the backend builds a
    /// class listing the namespace's characters as written.
    #[test]
    fn a_tagged_property_name_drops_a_pattern_that_can_spell_the_namespace() {
        let names = |pattern: &str, namespace: &str| {
            tagged(
                json!({"type": "object", "propertyNames": {"pattern": pattern}}),
                namespace,
            )
        };
        let (kept, dropped) = names("^[a-z]+$", NAMESPACE);
        assert_eq!(kept["propertyNames"]["pattern"], json!("^[a-z]+$"));
        assert!(dropped.is_empty());
        for pattern in ["^[\\]<a-z\\[>]+$", "^.*$", "^[^a]+$"] {
            let (kept, dropped) = names(pattern, NAMESPACE);
            assert!(kept["propertyNames"].get("pattern").is_none(), "{pattern}");
            assert_eq!(
                dropped,
                vec![("v.propertyNames".to_string(), "pattern")],
                "{pattern}"
            );
        }
        let (kept, _) = names("^[a-z]+$", "@ns@");
        assert!(kept["propertyNames"].get("pattern").is_none());
        let (kept, _) = tagged(
            json!({"type": "object", "propertyNames": {"anyOf": [{"pattern": "^<$"}]}}),
            NAMESPACE,
        );
        assert!(kept["propertyNames"]["anyOf"][0].get("pattern").is_none());
    }

    #[test]
    fn what_the_compiler_enforces_is_kept() {
        for schema in [
            json!({"type": "string"}),
            json!({"type": "string", "maxLength": 87}),
            json!({"type": "string", "minLength": 87}),
            json!({"type": "string", "minLength": 1, "maxLength": 87}),
            json!({"type": ["string", "null"], "maxLength": 64}),
            json!({"type": "string", "pattern": "^[a-z0-9-]+$"}),
            json!({"type": "string", "pattern": "^(a|b)$"}),
            json!({"type": "string", "pattern": "^[\\w.-]+$"}),
            json!({"type": "string", "pattern": "^\\d{3}\\s?\\w+$"}),
            json!({"type": "string", "format": "uri"}),
            json!({"type": "string", "format": "uuid"}),
            json!({"type": "string", "enum": ["a", "b"], "maxLength": 1000}),
            json!({"type": "integer", "maxLength": 1000}),
        ] {
            assert_eq!(
                loosened(schema.clone()),
                (schema.clone(), vec![]),
                "{schema}"
            );
        }
    }

    /// An `items` length bound is dropped by the walker — the inner string is
    /// a nested JSON value, not the bare value the bare-value path covers.
    #[test]
    fn a_length_bound_on_an_items_string_is_dropped() {
        let schema = json!({"type": "array", "items": {"type": "string", "maxLength": 1000}});
        let (kept, dropped) = loosened(schema.clone());
        assert_eq!(dropped, vec!["maxLength"]);
        assert_eq!(
            kept["items"]["maxLength"],
            Value::Null,
            "the walker strips the bound"
        );
    }

    #[test]
    fn a_keyword_the_compiler_refuses_is_dropped_and_named() {
        for (schema, kept, dropped) in [
            (
                json!({"type": "string", "maxLength": 88}),
                json!({"type": "string"}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "minLength": 1, "maxLength": 1000}),
                json!({"type": "string", "minLength": 1}),
                vec!["maxLength"],
            ),
            (json!({"maxLength": 200}), json!({}), vec!["maxLength"]),
            (
                json!({"type": "string", "pattern": "^[a-z]+$", "maxLength": 64}),
                json!({"type": "string", "pattern": "^[a-z]+$"}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "format": "uri", "minLength": 1}),
                json!({"type": "string", "format": "uri"}),
                vec!["minLength"],
            ),
            (
                json!({"type": "string", "pattern": "^https://"}),
                json!({"type": "string"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^a|b$"}),
                json!({"type": "string"}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "pattern": "^\\S+$", "maxLength": 1000}),
                json!({"type": "string"}),
                vec!["pattern", "maxLength"],
            ),
            (
                json!({"type": "string", "format": "email"}),
                json!({"type": "string"}),
                vec!["format"],
            ),
            (
                json!({"type": "string", "format": "x-custom"}),
                json!({"type": "string"}),
                vec!["format"],
            ),
            (
                json!({"type": "string", "format": "uri", "pattern": "^https://[a-z.]+$"}),
                json!({"type": "string", "pattern": "^https://[a-z.]+$"}),
                vec!["format"],
            ),
            (
                json!({"type": "string", "allOf": [
                    {"pattern": "^[a-z]+$"},
                    {"pattern": "^[a-c]+$"}
                ]}),
                json!({"type": "string", "pattern": "^[a-z]+$"}),
                vec!["pattern"],
            ),
            (
                json!({"anyOf": [{"type": "string", "maxLength": 1000}, {"type": "null"}]}),
                json!({"anyOf": [{"type": "string"}, {"type": "null"}]}),
                vec!["maxLength"],
            ),
            (
                json!({"oneOf": [
                    {"type": "string", "pattern": "^https"},
                    {"type": "integer", "maxLength": 1000}
                ]}),
                json!({"oneOf": [{"type": "string"}, {"type": "integer", "maxLength": 1000}]}),
                vec!["pattern"],
            ),
            (
                json!({"type": "string", "allOf": [
                    {"maxLength": 40, "description": "short"},
                    {"maxLength": 20}
                ]}),
                json!({"type": "string", "allOf": [{"description": "short"}], "maxLength": 20}),
                vec![],
            ),
            (
                json!({"type": "string", "maxLength": 40, "allOf": [{"maxLength": 2.0}]}),
                json!({"type": "string", "maxLength": 2}),
                vec![],
            ),
            (
                json!({"type": "string", "minLength": 1, "allOf": [{"minLength": 3.0}]}),
                json!({"type": "string", "minLength": 3}),
                vec![],
            ),
            (
                json!({"type": "string", "maxLength": 4096.0}),
                json!({"type": "string"}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "allOf": [{"allOf": [{"maxLength": 1000}]}]}),
                json!({"type": "string"}),
                vec!["maxLength"],
            ),
        ] {
            assert_eq!(loosened(schema.clone()), (kept, dropped), "{schema}");
        }
    }

    #[test]
    fn a_pattern_that_can_spell_the_close_is_found() {
        for pattern in [
            "^.+$",
            "^<$",
            "^\\<$",
            "^\\x3c$",
            "^\\u003C$",
            "^[<]$",
            "^[^a]+$",
            "^[ -~]+$",
            "^[;-=]$",
            "^[\\x00-\\x7f]+$",
            "^\\W+$",
            "^\\D+$",
            "^\\S+$",
            "^\\p{L}+$",
        ] {
            assert!(can_spell_close(pattern), "{pattern}");
        }
        for pattern in [
            "^[a-z]+$",
            "^[a-z\\-]+$",
            "^[\\w.-]+$",
            "^\\d+$",
            "^\\s+$",
            "^[=-?]$",
            "^[]a]$",
            "^\\.$",
        ] {
            assert!(!can_spell_close(pattern), "{pattern}");
        }
    }

    #[test]
    fn only_a_pattern_anchored_at_both_ends_is_a_whole_match() {
        for pattern in ["^[a-z]+$", "^(a|b)$", "^[|]$", "^a\\\\$"] {
            assert!(is_whole_match(pattern), "{pattern}");
        }
        for pattern in [
            "^[a-z]+", "[a-z]+$", "^a|b$", "^a\\$", "^[a-z$", "^(a$", "$", "^",
        ] {
            assert!(!is_whole_match(pattern), "{pattern}");
        }
    }

    /// Each drop on `parameters` as `(parameter, keyword, reason)`, and what the
    /// walk left.
    fn walked(parameters: Value) -> (Value, Vec<(String, &'static str, &'static str)>) {
        let mut tool = ToolSchema {
            name: "f".to_string(),
            parameters: Some(parameters),
        };
        let dropped = drop_unenforceable(&mut tool)
            .into_iter()
            .map(|dropped| (dropped.parameter, dropped.keyword, dropped.reason))
            .collect();
        (tool.parameters.expect("the tool keeps its schema"), dropped)
    }

    /// The `glm_xml` pass over a vocabulary that spells the argument markers
    /// as single tokens, GLM-5.3's: a top-level value is bare, closed by that
    /// token, so it keeps the length bounds the compiler can hold; everything
    /// nested is JSON, whose bounds the escape rule drops.
    fn token_closed_walked(
        parameters: Value,
    ) -> (Value, Vec<(String, &'static str, &'static str)>) {
        walked_with_markers(parameters, ArgumentMarkers::Tokens)
    }

    /// The same pass over a vocabulary that spells them as bytes, Laguna's.
    fn byte_closed_walked(parameters: Value) -> (Value, Vec<(String, &'static str, &'static str)>) {
        walked_with_markers(parameters, ArgumentMarkers::Text)
    }

    fn walked_with_markers(
        parameters: Value,
        markers: ArgumentMarkers,
    ) -> (Value, Vec<(String, &'static str, &'static str)>) {
        let mut tool = ToolSchema {
            name: "f".to_string(),
            parameters: Some(parameters),
        };
        let dropped = drop_unenforceable_token_closed(&mut tool, markers)
            .into_iter()
            .map(|dropped| (dropped.parameter, dropped.keyword, dropped.reason))
            .collect();
        (tool.parameters.expect("the tool keeps its schema"), dropped)
    }

    #[test]
    fn glm_xml_keeps_a_top_level_bound_and_drops_a_nested_one() {
        let (kept, dropped) = token_closed_walked(json!({
            "type": "object",
            "properties": {
                "code": {"type": "string", "maxLength": 10},
                "nest": {"type": "object", "properties": {
                    "x": {"type": "string", "maxLength": 10}
                }}
            }
        }));
        assert_eq!(
            paths(&dropped, "maxLength"),
            vec!["nest.x"],
            "only the nested bound drops: {dropped:?}"
        );
        assert_eq!(kept["properties"]["code"]["maxLength"], json!(10));
        assert!(
            kept["properties"]["nest"]["properties"]["x"]
                .get("maxLength")
                .is_none(),
            "a nested string is quoted JSON, so the escape rule drops its bound"
        );
    }

    /// A lower bound on a bare value goes only where the argument markers are
    /// bytes, since only there does the backend enforce it, and enforcing it
    /// traps the model against a close it can no longer finish. The upper
    /// bound stays either way.
    #[test]
    fn glm_xml_drops_a_bare_value_minimum_where_the_close_is_bytes() {
        for spelling in [json!(2), json!(2.0)] {
            let (kept, dropped) = byte_closed_walked(json!({
                "type": "object",
                "properties": {
                    "value": {"type": "string", "minLength": spelling, "maxLength": 80},
                },
            }));
            assert_eq!(
                paths(&dropped, "minLength"),
                vec!["value"],
                "{spelling}: the minimum drops: {dropped:?}"
            );
            assert!(kept["properties"]["value"].get("minLength").is_none());
            assert_eq!(kept["properties"]["value"]["maxLength"], json!(80));
        }
    }

    /// Where they are single tokens the backend ignores the minimum instead,
    /// so there is nothing to rescue the model from and the keyword stays.
    /// GLM-5.3 is this half, and a drop here would report a constraint lost
    /// and refuse its `strict` tools at the front door over an inert bound.
    #[test]
    fn glm_xml_keeps_a_bare_value_minimum_where_the_close_is_a_token() {
        for spelling in [json!(2), json!(2.0)] {
            let (kept, dropped) = token_closed_walked(json!({
                "type": "object",
                "properties": {
                    "value": {"type": "string", "minLength": spelling, "maxLength": 80},
                },
            }));
            assert!(
                paths(&dropped, "minLength").is_empty(),
                "{spelling}: nothing drops: {dropped:?}"
            );
            assert_eq!(kept["properties"]["value"]["minLength"], spelling);
            assert_eq!(kept["properties"]["value"]["maxLength"], json!(80));
        }
    }

    /// `minLength: 0` bounds nothing, and a minimum that contradicts a
    /// maximum is still the compiler's to refuse as a pair.
    #[test]
    fn glm_xml_keeps_a_zero_minimum_and_a_contradictory_pair() {
        let (kept, dropped) = byte_closed_walked(json!({
            "type": "object",
            "properties": {
                "zero": {"type": "string", "minLength": 0},
                "backwards": {"type": "string", "minLength": 5, "maxLength": 2},
            },
        }));
        assert!(paths(&dropped, "minLength").is_empty(), "{dropped:?}");
        assert_eq!(kept["properties"]["zero"]["minLength"], json!(0));
        assert_eq!(kept["properties"]["backwards"]["minLength"], json!(5));
    }

    /// The compiler takes a token-closed value's pattern and format, and
    /// refuses only the pattern-beside-bound pair.
    #[test]
    fn glm_xml_drops_a_bound_beside_a_regex_and_keeps_each_alone() {
        let (kept, dropped) = token_closed_walked(json!({
            "type": "object",
            "properties": {
                "both": {"type": "string", "pattern": "^a+$", "maxLength": 10},
                "pat": {"type": "string", "pattern": "abc"},
                "fmt": {"type": "string", "format": "email"}
            }
        }));
        assert_eq!(paths(&dropped, "maxLength"), vec!["both"]);
        assert!(
            dropped.iter().all(|(_, _, reason)| *reason == REGEX_REASON),
            "{dropped:?}"
        );
        assert_eq!(kept["properties"]["pat"]["pattern"], json!("abc"));
        assert_eq!(kept["properties"]["fmt"]["format"], json!("email"));
    }

    /// Beside a regex the compiler refuses the pair, whose lengths each forbid
    /// the other's, so either both bounds go or neither does, however the
    /// minimum is spelled and whichever way the close is. Dropping only one
    /// would leave the other beside the pattern for the compiler to refuse,
    /// and the request with it.
    #[test]
    fn glm_xml_drops_both_bounds_beside_a_regex_whichever_way_the_minimum_reads() {
        for markers in [ArgumentMarkers::Text, ArgumentMarkers::Tokens] {
            for spelling in [json!(2), json!(2.0)] {
                let (kept, dropped) = walked_with_markers(
                    json!({
                        "type": "object",
                        "properties": {"value": {
                            "type": "string", "pattern": "^a+$",
                            "minLength": spelling, "maxLength": 40,
                        }},
                    }),
                    markers,
                );
                assert_eq!(
                    dropped,
                    vec![
                        ("value".to_string(), "minLength", REGEX_REASON),
                        ("value".to_string(), "maxLength", REGEX_REASON),
                    ],
                    "{spelling}: both bounds drop and are reported"
                );
                assert!(kept["properties"]["value"].get("minLength").is_none());
                assert!(kept["properties"]["value"].get("maxLength").is_none());
                assert_eq!(kept["properties"]["value"]["pattern"], json!("^a+$"));
            }
        }
    }

    /// A bound is read as the compiler reads it, so an integral decimal is
    /// the integer it spells: a trapping minimum still goes beside a decimal
    /// maximum, and a pair that contradicts itself is still left whole for
    /// the compiler to refuse. A non-integral minimum is malformed, so it is
    /// the compiler's to refuse too.
    #[test]
    fn glm_xml_reads_a_decimal_bound_as_the_compiler_does() {
        let (kept, dropped) = byte_closed_walked(json!({
            "type": "object",
            "properties": {
                "short": {"type": "string", "minLength": 2, "maxLength": 40.0},
                "backwards": {"type": "string", "minLength": 5.0, "maxLength": 2},
                "fractional": {"type": "string", "minLength": 2.5},
            },
        }));
        assert_eq!(
            dropped,
            vec![("short".to_string(), "minLength", MIN_LENGTH_REASON)],
            "{dropped:?}"
        );
        assert_eq!(kept["properties"]["short"]["maxLength"], json!(40.0));
        assert_eq!(kept["properties"]["backwards"]["minLength"], json!(5.0));
        assert_eq!(kept["properties"]["backwards"]["maxLength"], json!(2));
        assert_eq!(kept["properties"]["fractional"]["minLength"], json!(2.5));
    }

    /// A value whose close is bytes is counted against the compiler's
    /// automaton budget, which refuses a maximum over
    /// [`MAX_TEXT_CLOSED_BOUND`] and with it the request, so that maximum is
    /// dropped and reported. A token close has no budget, so it keeps any.
    #[test]
    fn glm_xml_drops_a_maximum_the_byte_close_cannot_afford() {
        let schema = json!({
            "type": "object",
            "properties": {
                "fits": {"type": "string", "maxLength": MAX_TEXT_CLOSED_BOUND},
                "over": {"type": "string", "maxLength": MAX_TEXT_CLOSED_BOUND + 1},
                "decimal": {"type": "string", "maxLength": 4096.0},
                "arm": {"anyOf": [{"type": "string", "maxLength": 4096}, {"type": "null"}]},
            },
        });
        let (kept, dropped) = byte_closed_walked(schema.clone());
        assert_eq!(paths(&dropped, "maxLength"), vec!["over", "decimal", "arm"]);
        assert!(
            dropped
                .iter()
                .all(|(_, _, reason)| *reason == TOO_LARGE_REASON),
            "{dropped:?}"
        );
        assert_eq!(
            kept["properties"]["fits"]["maxLength"],
            json!(MAX_TEXT_CLOSED_BOUND)
        );

        let (kept, dropped) = token_closed_walked(schema.clone());
        assert!(dropped.is_empty(), "{dropped:?}");
        assert_eq!(kept, schema);
    }

    /// The compiler flattens an `allOf` member's own `allOf` into the value
    /// too, so a minimum nested there traps a byte close as one written on the
    /// value does, and goes the same way. The merged pair is what the
    /// contradiction check reads, so a minimum only a nested maximum
    /// contradicts is still left whole for the compiler to refuse. A token
    /// close keeps the minimum, as it does unnested.
    #[test]
    fn glm_xml_drops_a_trapping_minimum_nested_in_all_of() {
        let schema = json!({
            "type": "object",
            "properties": {
                "short": {"type": "string", "allOf": [{"allOf": [{"minLength": 2}]}]},
                "backwards": {"type": "string", "minLength": 5,
                              "allOf": [{"allOf": [{"maxLength": 2}]}]},
            },
        });
        let (kept, dropped) = byte_closed_walked(schema.clone());
        assert_eq!(
            dropped,
            vec![("short".to_string(), "minLength", MIN_LENGTH_REASON)],
            "{dropped:?}"
        );
        assert_eq!(kept["properties"]["short"], json!({"type": "string"}));
        assert_eq!(
            kept["properties"]["backwards"],
            json!({"type": "string", "minLength": 5, "maxLength": 2})
        );

        let (kept, dropped) = token_closed_walked(schema);
        assert!(dropped.is_empty(), "{dropped:?}");
        assert_eq!(
            kept["properties"]["short"],
            json!({"type": "string", "minLength": 2})
        );
    }

    /// A maximum nested in an `allOf` member's `allOf` is counted against the
    /// byte close's budget as one on the value is, once merged with the
    /// value's own: the tighter bound is the one built, and a nested regex
    /// meets the value's bounds as a pair.
    #[test]
    fn glm_xml_drops_an_unaffordable_maximum_nested_in_all_of() {
        let schema = json!({
            "type": "object",
            "properties": {
                "over": {"type": "string",
                         "allOf": [{"allOf": [{"maxLength": MAX_TEXT_CLOSED_BOUND + 1}]}]},
                "tighter": {"type": "string", "maxLength": 40,
                            "allOf": [{"allOf": [{"maxLength": 4096}]}]},
                "regex": {"type": "string", "maxLength": 10,
                          "allOf": [{"allOf": [{"pattern": "^a+$"}]}]},
            },
        });
        let (kept, dropped) = byte_closed_walked(schema.clone());
        assert_eq!(
            dropped,
            vec![
                ("over".to_string(), "maxLength", TOO_LARGE_REASON),
                ("regex".to_string(), "maxLength", REGEX_REASON),
            ],
            "{dropped:?}"
        );
        assert_eq!(kept["properties"]["over"], json!({"type": "string"}));
        assert_eq!(
            kept["properties"]["tighter"],
            json!({"type": "string", "maxLength": 40})
        );
        assert_eq!(
            kept["properties"]["regex"],
            json!({"type": "string", "pattern": "^a+$"})
        );

        let (kept, dropped) = token_closed_walked(schema);
        assert_eq!(
            dropped,
            vec![("regex".to_string(), "maxLength", REGEX_REASON)],
            "{dropped:?}"
        );
        assert_eq!(
            kept["properties"]["over"],
            json!({"type": "string", "maxLength": MAX_TEXT_CLOSED_BOUND + 1})
        );
    }

    fn paths<'a>(
        dropped: &'a [(String, &'static str, &'static str)],
        keyword: &str,
    ) -> Vec<&'a str> {
        dropped
            .iter()
            .filter(|(_, dropped, _)| *dropped == keyword)
            .map(|(parameter, _, _)| parameter.as_str())
            .collect()
    }

    /// The length-bound walker drops `minLength`/`maxLength` from every nested
    /// string-capable subschema on a parameter_tags tool, and reports each
    /// under the dotted path. The top-level bare values, the root
    /// `additionalProperties` among them, keep the bounds the compiler counts.
    /// A union arm at the top level of a property is a bare value too, and is
    /// handled by `loosen`'s recursion (parameter named after the property,
    /// reason is the bare-value "too large").
    #[test]
    fn the_walker_drops_length_bounds_on_every_nested_string() {
        let (kept, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "o": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "maxLength": 10, "minLength": 2}
                    }
                },
                "a": {
                    "type": "object",
                    "properties": {
                        "items": {
                            "type": "array",
                            "items": {"type": "string", "maxLength": 5}
                        }
                    }
                },
                "u": {
                    "anyOf": [
                        {"type": "string", "maxLength": 100},
                        {"type": "integer"}
                    ]
                },
                "k": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "minLength": 1, "maxLength": 5}
                    }
                },
                "p": {
                    "type": "object",
                    "patternProperties": {
                        "^x": {"type": "string", "maxLength": 7}
                    }
                },
                "e": {
                    "type": "object",
                    "properties": {
                        "s": {"enum": ["a", "b"], "maxLength": 99}
                    }
                }
            },
            "additionalProperties": {"type": "string", "maxLength": 8}
        }));
        assert_eq!(
            paths(&dropped, "maxLength"),
            vec!["o.s", "a.items", "u", "k.s", "p.^x"],
            "maxLength paths"
        );
        assert_eq!(
            paths(&dropped, "minLength"),
            vec!["o.s", "k.s"],
            "minLength paths"
        );
        assert_eq!(
            kept["properties"]["e"]["properties"]["s"]["maxLength"],
            json!(99)
        );
        assert_eq!(kept["additionalProperties"]["maxLength"], json!(8));
    }

    /// `enum` and `const` keep their bounds (the compiler takes those over
    /// the string keywords).
    #[test]
    fn the_walker_leaves_enum_and_const_bounds_alone() {
        let (_, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "a": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "enum": ["x", "y"], "maxLength": 9}
                    }
                },
                "b": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "const": "z", "minLength": 3}
                    }
                }
            }
        }));
        assert_eq!(dropped, vec![], "no length-bound drops on enum/const");
    }

    /// A top-level union arm that is an object or array is a bare value at
    /// its root but its nested strings are not — those still carry the escape
    /// bug and are dropped. The arm-level string bound is kept and handled by
    /// the bare-value pass exactly as for a non-union top-level property.
    #[test]
    fn the_walker_drops_bounds_nested_inside_top_level_union_arms() {
        let (kept, dropped) = walked(json!({
            "type": "object",
            "properties": {"p": {"anyOf": [
                {"type": "string", "maxLength": 5},
                {"type": "object", "properties": {
                    "s": {"type": "string", "maxLength": 10}
                }}
            ]}}
        }));
        assert_eq!(
            dropped,
            vec![("p.1.s".to_string(), "maxLength", ESCAPE_REASON)]
        );
        assert_eq!(kept["properties"]["p"]["anyOf"][0]["maxLength"], json!(5));
    }

    /// The compiler refuses `not` and an `if` paired with `then` or `else`, so
    /// a bound under one never reaches a grammar and is left alone.
    #[test]
    fn the_walker_does_not_descend_into_not_if_then_else() {
        let (_, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "x": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "maxLength": 5}
                    },
                    "not": {"properties": {"s": {"maxLength": 1}}}
                },
                "y": {
                    "type": "object",
                    "properties": {
                        "s": {"type": "string", "minLength": 2}
                    },
                    "if": {"properties": {"s": {"maxLength": 1}}},
                    "then": {"properties": {"s": {"maxLength": 9}}}
                }
            }
        }));
        assert_eq!(paths(&dropped, "maxLength"), vec!["x.s"]);
        assert_eq!(paths(&dropped, "minLength"), vec!["y.s"]);
    }

    /// A `$defs` / `definitions` target is walked at the position of the
    /// `$ref`s that reach it, here nested JSON values, and its drop is named by
    /// the target's own path.
    #[test]
    fn the_walker_drops_bounds_on_ref_targets() {
        let (_, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "x": {
                    "type": "object",
                    "properties": {
                        "s": {"$ref": "#/$defs/S"}
                    }
                },
                "y": {
                    "type": "object",
                    "properties": {
                        "s": {"$ref": "#/definitions/S"}
                    }
                }
            },
            "$defs": {"S": {"type": "string", "maxLength": 4}},
            "definitions": {"S": {"type": "string", "minLength": 1}}
        }));
        assert_eq!(paths(&dropped, "maxLength"), vec!["$defs.S"]);
        assert_eq!(paths(&dropped, "minLength"), vec!["definitions.S"]);
    }

    /// The compiler merges a root `allOf` into the parameters object, takes a
    /// root union arm or `$ref` target in its place, and spells a root
    /// `additionalProperties` or `unevaluatedProperties` value bare, so each of
    /// those values, and a `$ref` target only they reach, gets the bare rules:
    /// a bound it counts is kept, and one it refuses is dropped and named.
    #[test]
    fn a_root_level_bare_value_keeps_what_the_compiler_enforces() {
        let short = json!({"type": "string", "maxLength": 5});
        let long = json!({"type": "string", "maxLength": 100});
        let too_large = "the bound is too large to enforce on a bare value";
        for (parameters, dropped) in [
            (
                json!({"type": "object", "additionalProperties": short}),
                vec![],
            ),
            (
                json!({"type": "object", "additionalProperties": long}),
                vec![("additionalProperties", too_large)],
            ),
            (
                json!({"type": "object", "unevaluatedProperties": short}),
                vec![],
            ),
            (
                json!({"type": "object", "unevaluatedProperties": long}),
                vec![("unevaluatedProperties", too_large)],
            ),
            (
                json!({"type": "object", "allOf": [{"properties": {"v": short}}]}),
                vec![],
            ),
            (
                json!({"type": "object", "allOf": [{"properties": {"v": long}}]}),
                vec![("v", too_large)],
            ),
            (
                json!({"type": "object", "anyOf": [{"properties": {"v": long}}]}),
                vec![("v", too_large)],
            ),
            (
                json!({"type": "object", "oneOf": [{"properties": {"v": long}}]}),
                vec![("v", too_large)],
            ),
            (
                json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/S"}},
                       "$defs": {"S": short}}),
                vec![],
            ),
            (
                json!({"type": "object", "properties": {"v": {"$ref": "#/$defs/S"}},
                       "$defs": {"S": long}}),
                vec![("$defs.S", too_large)],
            ),
            (
                json!({"type": "object",
                       "properties": {"v": {"anyOf": [{"$ref": "#/$defs/S"}, {"type": "null"}]}},
                       "$defs": {"S": long}}),
                vec![("$defs.S", too_large)],
            ),
            (
                json!({"$ref": "#/$defs/P", "$defs": {"P": {
                    "type": "object", "properties": {"v": short}
                }}}),
                vec![],
            ),
            (
                json!({"$ref": "#/$defs/P", "$defs": {"P": {
                    "type": "object", "properties": {"v": long}
                }}}),
                vec![("v", too_large)],
            ),
        ] {
            let (kept, actual) = walked(parameters.clone());
            let actual: Vec<(&str, &str)> = actual
                .iter()
                .map(|(parameter, _, reason)| (parameter.as_str(), *reason))
                .collect();
            assert_eq!(actual, dropped, "{parameters}");
            if dropped.is_empty() {
                assert_eq!(kept, parameters, "{parameters}");
            }
        }
    }

    /// A `$ref` target's keywords serve every reference to it, so a target any
    /// JSON position reaches loses its bound even where a bare value reaches it
    /// too, and so does one inside another target's JSON subtree. A pointer is
    /// decoded as the compiler decodes it, a cycle of references ends, and a
    /// target no reference names is left alone.
    #[test]
    fn a_ref_target_takes_the_strictest_position_that_reaches_it() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "v": {"$ref": "#/$defs/S"},
                "o": {"type": "object", "properties": {
                    "s": {"$ref": "#/$defs/S"},
                    "w": {"$ref": "#/$defs/a~1b%20c"}
                }},
                "n": {"$ref": "#/$defs/N"},
                "a": {"$ref": "#/$defs/A"},
                "t": {"$ref": "#/$defs/A/properties/t"}
            },
            "$defs": {
                "S": {"type": "string", "maxLength": 5},
                "a/b c": {"type": "string", "maxLength": 5},
                "N": {"type": "object", "properties": {
                    "next": {"$ref": "#/$defs/N"},
                    "s": {"type": "string", "maxLength": 5}
                }},
                "A": {"type": "object", "properties": {
                    "t": {"type": "string", "maxLength": 5}
                }},
                "U": {"type": "string", "maxLength": 5}
            }
        });
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || sender.send(walked(parameters)));
        let (kept, dropped) = receiver
            .recv_timeout(std::time::Duration::from_secs(10))
            .expect("the walk ends");
        assert_eq!(
            dropped,
            vec![
                ("$defs.S".to_string(), "maxLength", ESCAPE_REASON),
                ("$defs.a/b c".to_string(), "maxLength", ESCAPE_REASON),
                ("$defs.N.s".to_string(), "maxLength", ESCAPE_REASON),
                ("$defs.A.t".to_string(), "maxLength", ESCAPE_REASON),
            ]
        );
        assert_eq!(kept["$defs"]["U"]["maxLength"], json!(5));

        let (_, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "v": {"type": "string", "maxLength": 5},
                "child": {"type": "object", "properties": {"up": {"$ref": "#"}}}
            }
        }));
        assert_eq!(dropped, vec![("v".to_string(), "maxLength", ESCAPE_REASON)]);
    }

    /// A schema the compiler builds both bare and nested takes the rules of
    /// both, since a pattern the nested build keeps is one the bare build
    /// refuses.
    #[test]
    fn a_schema_built_bare_and_nested_is_loosened_and_loses_its_bounds() {
        let spells_close = "the pattern can spell the value's closing tag";
        for (parameters, dropped) in [
            (
                json!({"type": "object", "properties": {
                    "name": {"type": "string", "pattern": "^\\S+$", "maxLength": 5},
                    "kids": {"type": "array", "items": {"$ref": "#"}}
                }}),
                vec![
                    ("name", "pattern", spells_close),
                    ("name", "maxLength", ESCAPE_REASON),
                ],
            ),
            (
                json!({
                    "type": "object",
                    "properties": {
                        "v": {"$ref": "#/$defs/S"},
                        "o": {"type": "object", "properties": {"s": {"$ref": "#/$defs/S"}}}
                    },
                    "$defs": {"S": {"type": "string", "pattern": "^\\S+$", "maxLength": 5}}
                }),
                vec![
                    ("$defs.S", "pattern", spells_close),
                    ("$defs.S", "maxLength", ESCAPE_REASON),
                ],
            ),
        ] {
            let (_, actual) = walked(parameters.clone());
            let actual: Vec<(&str, &str, &str)> = actual
                .iter()
                .map(|(parameter, keyword, reason)| (parameter.as_str(), *keyword, *reason))
                .collect();
            assert_eq!(actual, dropped, "{parameters}");
        }
    }

    /// A parameter the root and a root `allOf` member both declare is one
    /// merged value, so its bounds go where any declaration carries a regex,
    /// and stay where none does: the compiler merges bounds alone exactly.
    #[test]
    fn a_parameter_declared_twice_loses_a_bound_beside_a_pattern_in_the_other() {
        let (kept, dropped) = walked(json!({
            "type": "object",
            "properties": {"v": {"type": "string", "pattern": "^[a-z]+$"}},
            "allOf": [{"properties": {"v": {"maxLength": 10}}}]
        }));
        assert_eq!(dropped, vec![("v".to_string(), "maxLength", REGEX_REASON)]);
        assert_eq!(kept["allOf"][0]["properties"]["v"], json!({}));

        let bounds = json!({
            "type": "object",
            "properties": {"v": {"type": "string", "maxLength": 40}},
            "allOf": [{"properties": {"v": {"maxLength": 20}}}]
        });
        let (kept, dropped) = walked(bounds.clone());
        assert_eq!(dropped, vec![]);
        assert_eq!(kept, bounds);
    }

    /// `loosen` on a bare value covers the members of its `allOf` and unions,
    /// so a member is not loosened alone: a string keyword beside an object
    /// type, which the compiler ignores, is not reported.
    #[test]
    fn a_member_of_a_bare_value_is_not_loosened_alone() {
        let parameters = json!({"type": "object", "properties": {
            "v": {"type": "object", "allOf": [{"maxLength": 100}]}
        }});
        let (kept, dropped) = walked(parameters.clone());
        assert_eq!(dropped, vec![]);
        assert_eq!(kept, parameters);
    }

    /// The compiler takes `unevaluatedProperties` and `unevaluatedItems` as
    /// value schemas, unless `additionalProperties` or `items` is beside them,
    /// and builds a quoted key from `propertyNames`, so their bounds go the way
    /// a nested string's do. A root key is a bare name, and so is every key of
    /// a `key_value` tool, which the compiler bounds exactly.
    #[test]
    fn the_walker_drops_bounds_on_unevaluated_values_and_quoted_keys() {
        let (kept, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "o": {"type": "object", "unevaluatedProperties": {"type": "string", "maxLength": 5}},
                "a": {"type": "array", "unevaluatedItems": {"type": "string", "minLength": 1}},
                "k": {"type": "object", "propertyNames": {"maxLength": 4}}
            },
            "propertyNames": {"maxLength": 9}
        }));
        assert_eq!(
            dropped,
            vec![
                ("o".to_string(), "maxLength", ESCAPE_REASON),
                ("a".to_string(), "minLength", ESCAPE_REASON),
                ("k.propertyNames".to_string(), "maxLength", ESCAPE_REASON),
            ]
        );
        assert_eq!(kept["propertyNames"]["maxLength"], json!(9));

        let (kept, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "o": {
                    "type": "object",
                    "additionalProperties": {"type": "string", "maxLength": 5},
                    "unevaluatedProperties": {"type": "string", "maxLength": 6}
                },
                "a": {
                    "type": "array",
                    "items": {"type": "string", "maxLength": 5},
                    "unevaluatedItems": {"type": "string", "maxLength": 6}
                }
            }
        }));
        assert_eq!(paths(&dropped, "maxLength"), vec!["o", "a"]);
        let properties = &kept["properties"];
        assert_eq!(
            properties["o"]["unevaluatedProperties"]["maxLength"],
            json!(6),
            "the compiler ignores it beside additionalProperties"
        );
        assert_eq!(
            properties["a"]["unevaluatedItems"]["maxLength"],
            json!(6),
            "the compiler ignores it beside items"
        );

        let keyed = json!({"type": "object", "properties": {
            "k": {"type": "object", "propertyNames": {"maxLength": 4}}
        }});
        for (keys, dropped) in [
            (Keys::Quoted, vec!["k.propertyNames"]),
            (Keys::Bare, vec![]),
        ] {
            let mut schema = keyed.clone();
            let mut actual = Vec::new();
            drop_escape_length_bounds("g", Some(&mut schema), keys, &mut actual);
            let actual: Vec<&str> = actual.iter().map(|d| d.parameter.as_str()).collect();
            assert_eq!(actual, dropped);
        }
    }

    /// A nested bound beside a pattern or format is dropped for the reason
    /// `loosen` gives, since that, not an escape, is why the compiler cannot
    /// keep it: it refuses the pair outright when the bound binds.
    #[test]
    fn a_nested_bound_beside_a_pattern_or_format_is_dropped_for_that_reason() {
        let (kept, dropped) = walked(json!({
            "type": "object",
            "properties": {"o": {"type": "object", "properties": {
                "s": {"type": "string", "pattern": "^[a-z]+$", "maxLength": 8},
                "t": {"type": "string", "format": "date", "minLength": 1}
            }}}
        }));
        assert_eq!(
            dropped,
            vec![
                ("o.s".to_string(), "maxLength", REGEX_REASON),
                ("o.t".to_string(), "minLength", REGEX_REASON),
            ]
        );
        assert_eq!(
            kept["properties"]["o"]["properties"]["s"]["pattern"],
            json!("^[a-z]+$")
        );
    }

    /// A bound the compiler refuses as malformed or unsatisfiable is left in
    /// place, so the request is refused as it was. `minLength: 0` bounds
    /// nothing and is neither dropped nor reported.
    #[test]
    fn a_bound_the_compiler_refuses_or_ignores_is_left_in_place() {
        for (string, dropped) in [
            (json!({"type": "string", "minLength": 0}), vec![]),
            (
                json!({"type": "string", "minLength": 0, "maxLength": 5}),
                vec!["maxLength"],
            ),
            (json!({"type": "string", "maxLength": "10"}), vec![]),
            (json!({"type": "string", "minLength": -1}), vec![]),
            (json!({"type": "string", "maxLength": 2.5}), vec![]),
            (
                json!({"type": "string", "maxLength": 2_147_483_648_u64}),
                vec![],
            ),
            (
                json!({"type": "string", "minLength": 1, "maxLength": "10"}),
                vec![],
            ),
            (
                json!({"type": "string", "minLength": 9, "maxLength": 3}),
                vec![],
            ),
            (
                json!({"type": "string", "maxLength": 2_147_483_647_u64}),
                vec!["maxLength"],
            ),
            (
                json!({"type": "string", "minLength": 3, "maxLength": 3}),
                vec!["minLength", "maxLength"],
            ),
        ] {
            let mut schema = json!({"type": "object", "properties": {"s": string.clone()}});
            let mut actual = Vec::new();
            drop_escape_length_bounds("g", Some(&mut schema), Keys::Quoted, &mut actual);
            let actual: Vec<&str> = actual.iter().map(|d| d.keyword).collect();
            assert_eq!(actual, dropped, "{string}");
            for keyword in ["minLength", "maxLength"] {
                if !dropped.contains(&keyword) {
                    assert_eq!(
                        schema["properties"]["s"].get(keyword),
                        string.get(keyword),
                        "{string}"
                    );
                }
            }
        }
    }

    /// `prefixItems` (tuple validation) is walked element by element.
    #[test]
    fn the_walker_walks_prefix_items() {
        let (_, dropped) = walked(json!({
            "type": "object",
            "properties": {
                "t": {
                    "type": "object",
                    "properties": {
                        "s": {
                            "prefixItems": [
                                {"type": "string", "maxLength": 3},
                                {"type": "integer"}
                            ]
                        }
                    }
                }
            }
        }));
        assert_eq!(paths(&dropped, "maxLength"), vec!["t.s.0"]);
    }

    /// On a JSON-argument surface, every string-capable subschema is walked
    /// from the root: the top-level schema is itself a string and gets its
    /// bounds dropped, and the report names the tool and parameter.
    #[test]
    fn the_walker_covers_json_argument_tools_from_the_root() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "s": {"type": "string", "maxLength": 8},
                "t": {"type": "object", "properties": {
                    "s": {"type": "string", "minLength": 1}
                }}
            },
            "required": ["s"]
        });
        let mut dropped = Vec::new();
        drop_escape_length_bounds("g", Some(&mut schema), Keys::Quoted, &mut dropped);
        let pairs: Vec<(String, &'static str)> = dropped
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        assert_eq!(
            pairs,
            vec![
                ("s".to_string(), "maxLength"),
                ("t.s".to_string(), "minLength")
            ]
        );
        assert_eq!(schema["properties"]["s"].get("maxLength"), None);
    }

    /// On the `response_format` surface, the walker reports the tool name as
    /// `response_format` and the parameter by its path in the schema.
    #[test]
    fn the_walker_covers_response_format_under_its_own_label() {
        let mut schema = json!({
            "type": "object",
            "properties": {"s": {"type": "string", "maxLength": 5}}
        });
        let mut dropped = Vec::new();
        drop_escape_length_bounds(
            "response_format",
            Some(&mut schema),
            Keys::Quoted,
            &mut dropped,
        );
        assert_eq!(
            dropped,
            vec![DroppedConstraint::new(
                DroppedConstraintSource::ToolParameters,
                "response_format".to_string(),
                "s".to_string(),
                "maxLength",
                ESCAPE_REASON
            )]
        );
    }

    /// Each drop `drop_refused_length_bounds` makes on a `response_format`
    /// schema, as `(parameter, keyword)`, and what it left.
    fn refused(mut schema: Value) -> (Value, Vec<(String, &'static str)>) {
        let mut dropped = Vec::new();
        drop_refused_length_bounds("response_format", Some(&mut schema), &mut dropped);
        assert!(
            dropped.iter().all(|d| d.reason == REGEX_REASON),
            "{dropped:?}"
        );
        assert!(
            dropped
                .iter()
                .all(|d| d.source == DroppedConstraintSource::ResponseSchema),
            "{dropped:?}"
        );
        let dropped = dropped
            .into_iter()
            .map(|d| (d.parameter, d.keyword))
            .collect();
        (schema, dropped)
    }

    fn string_property(s: Value) -> Value {
        json!({"type": "object", "properties": {"s": s}})
    }

    /// A bound and a pattern that meet only once `allOf` is merged are a pair
    /// the compiler refuses, however the members nest.
    #[test]
    fn a_response_format_bound_merged_beside_a_pattern_is_dropped() {
        let pattern = json!({"pattern": "^[a-z]+$"});
        for (s, dropped) in [
            (
                json!({"type": "string", "allOf": [pattern, {"maxLength": 8}]}),
                vec![("s.1", "maxLength")],
            ),
            (
                json!({"type": "string", "pattern": "^[a-z]+$", "allOf": [
                    {"minLength": 2, "maxLength": 8}
                ]}),
                vec![("s.0", "minLength"), ("s.0", "maxLength")],
            ),
            (
                json!({"type": "string", "maxLength": 8, "allOf": [{"allOf": [pattern]}]}),
                vec![("s", "maxLength")],
            ),
            (
                json!({"type": "string", "allOf": [pattern, {"allOf": [{"maxLength": 8}]}]}),
                vec![("s.1.0", "maxLength")],
            ),
            (
                json!({"type": "string", "allOf": [{"format": "date"}, {"minLength": 10}]}),
                vec![("s.1", "minLength")],
            ),
            (
                json!({"anyOf": [
                    {"type": "string", "allOf": [pattern, {"maxLength": 8}]},
                    {"type": "null"}
                ]}),
                vec![("s.0.1", "maxLength")],
            ),
        ] {
            let (kept, actual) = refused(string_property(s.clone()));
            let actual: Vec<(&str, &str)> = actual
                .iter()
                .map(|(parameter, keyword)| (parameter.as_str(), *keyword))
                .collect();
            assert_eq!(actual, dropped, "{s}");
            assert!(
                !kept.to_string().contains("Length"),
                "{s}: every merged bound is gone"
            );
        }
    }

    /// A member that is a `$ref` merges its target, whose bound goes with it.
    #[test]
    fn a_response_format_bound_merged_through_a_ref_member_is_dropped() {
        let (_, dropped) = refused(json!({
            "type": "object",
            "properties": {"s": {"allOf": [{"$ref": "#/$defs/Slug"}, {"maxLength": 8}]}},
            "$defs": {"Slug": {"type": "string", "pattern": "^[a-z]+$"}}
        }));
        assert_eq!(dropped, vec![("s.1".to_string(), "maxLength")]);

        let (kept, dropped) = refused(json!({
            "type": "object",
            "properties": {"s": {"type": "string", "pattern": "^[a-z]+$", "allOf": [
                {"$ref": "#/$defs/Short"}
            ]}},
            "$defs": {"Short": {"maxLength": 8}}
        }));
        assert_eq!(dropped, vec![("$defs.Short".to_string(), "maxLength")]);
        assert_eq!(kept["$defs"]["Short"], json!({}));
    }

    /// Bounds no merged pattern meets are kept, as are those of an `allOf` the
    /// compiler does not build as a string.
    #[test]
    fn a_response_format_bound_no_merged_pattern_meets_is_kept() {
        let schema = json!({
            "type": "object",
            "properties": {
                "s": {"type": "string", "allOf": [{"pattern": "^[a-z]+$"}, {"maxLength": 8}]},
                "t": {"type": "string", "maxLength": 5},
                "u": {"type": "string", "allOf": [{"minLength": 1}, {"maxLength": 4}]},
                "v": {"type": "integer", "allOf": [{"pattern": "^[a-z]+$"}, {"maxLength": 3}]},
                "w": {"allOf": [{"enum": ["a"]}, {"pattern": "^a$"}, {"maxLength": 3}]},
                "x": {"type": "integer", "allOf": [{"allOf": [{"pattern": "^a$"}, {"maxLength": 3}]}]}
            }
        });
        let (kept, dropped) = refused(schema.clone());
        assert_eq!(dropped, vec![("s.1".to_string(), "maxLength")]);
        let mut expected = schema;
        expected["properties"]["s"]["allOf"][1] = json!({});
        assert_eq!(kept, expected);
    }

    /// A merged bound the compiler refuses as malformed or unsatisfiable is
    /// left in place, so the request is refused as it was.
    #[test]
    fn a_response_format_merged_bound_the_compiler_refuses_is_left() {
        for s in [
            json!({"type": "string", "allOf": [{"pattern": "^[a-z]+$"}, {"maxLength": "8"}]}),
            json!({"type": "string", "pattern": "^[a-z]+$", "allOf": [
                {"minLength": 9}, {"maxLength": 3}
            ]}),
        ] {
            let schema = string_property(s.clone());
            assert_eq!(refused(schema.clone()), (schema, vec![]), "{s}");
        }
    }

    /// A tool's JSON arguments keep their rules: every nested bound goes for
    /// its escapes, a merged pattern or not.
    #[test]
    fn a_tool_bound_merged_beside_a_pattern_keeps_the_escape_rule() {
        let mut schema = string_property(json!({"type": "string", "allOf": [
            {"pattern": "^[a-z]+$"}, {"maxLength": 8}
        ]}));
        let mut dropped = Vec::new();
        drop_escape_length_bounds("g", Some(&mut schema), Keys::Quoted, &mut dropped);
        let dropped: Vec<(&str, &str, &str)> = dropped
            .iter()
            .map(|d| (d.parameter.as_str(), d.keyword, d.reason))
            .collect();
        assert_eq!(dropped, vec![("s.1", "maxLength", ESCAPE_REASON)]);
    }

    /// The leaf decision follows `allOf` `$ref` members through union folds,
    /// so a reference cycle stops where it re-enters a fold, and folds a
    /// chain of references multiplies are bounded.
    #[test]
    fn leaf_decisions_end_on_reference_cycles_and_multiplied_folds() {
        let cyclic = json!({"type": "object", "properties": {"m": {"$ref": "#/$defs/n"}},
        "$defs": {"n": {"anyOf": [
            {"allOf": [{"$ref": "#/$defs/n"}]},
            {"type": "object", "additionalProperties": {"type": "integer"}}
        ]}}});
        let leaves = json_leaves(&cyclic);
        assert!(leaves.contains(["$defs", "n", "anyOf", "1"].map(String::from).as_slice()));

        let mut defs = Map::new();
        let last = 5;
        for level in 0..=last {
            let branch = if level == last {
                json!({"type": "object", "additionalProperties": {"type": "integer"}})
            } else {
                json!({"allOf": [{"$ref": format!("#/$defs/x{}", level + 1)}]})
            };
            let branches: Vec<Value> = (0..8)
                .map(|index| {
                    let mut branch = branch.clone();
                    branch["description"] = json!(index.to_string());
                    branch
                })
                .collect();
            defs.insert(format!("x{level}"), json!({"anyOf": branches}));
        }
        let chain = json!({"type": "object", "properties": {"m": {"$ref": "#/$defs/x0"}},
            "$defs": defs});
        let leaves = json_leaves(&chain);
        assert!(leaves.contains(["$defs", "x5", "anyOf", "7"].map(String::from).as_slice()));
    }
}

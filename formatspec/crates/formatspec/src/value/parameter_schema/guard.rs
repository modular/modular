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

//! The schema a guarded arm's reading is checked against, copied out of the
//! document only once the arm needs a guard.
//!
//! A copy drops the annotations and replaces each local `$ref` with its
//! target, so the check needs neither the document nor a resolver. Copies are
//! bounded per tool twice over: past what guards may carry the parameter keeps
//! the plan's refusal, and once references have expanded as far as they may a
//! `$ref` stays as written, which the check never decides.

use serde_json::{Map, Value};

use super::{
    Rows,
    resolve::resolve_reference,
    state::{Fragment, FragmentId, MAX_SCHEMA_NODES, ResolverState},
    validate::is_annotation,
};

/// How many `$ref`s deep a copy follows; a recursive schema stops here.
pub(super) const MAX_INLINE_DEPTH: usize = 8;

/// How deep a copied fragment may nest, in JSON containers. It bounds the
/// copy's and the check's recursion, and keeps a seed carrying the guard
/// within the nesting serde reads back.
const MAX_FRAGMENT_NESTING: usize = 96;

/// What every guard of one tool may carry, in JSON nodes.
const MAX_GUARD_NODES: usize = 2 * MAX_SCHEMA_NODES;

/// What following references may copy for one tool, in JSON nodes.
const MAX_INLINED_NODES: usize = MAX_SCHEMA_NODES;

/// One tool's allowance for copying guards out of its schema.
pub(super) struct Budget {
    nodes: usize,
    inlined: usize,
    /// Whether a `$ref` may be followed: not once a subschema names its own
    /// base with `$id`, against which a `#` pointer under it would resolve.
    follows_references: Option<bool>,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            nodes: MAX_GUARD_NODES,
            inlined: MAX_INLINED_NODES,
            follows_references: None,
        }
    }
}

/// Guards larger or deeper than the tool's budget allows.
#[derive(Debug)]
pub(super) struct Exhausted;

/// The rows a guard checks, every fragment copied.
pub(super) fn materialize(
    rows: &[Vec<FragmentId>],
    root: &Value,
    state: &ResolverState<'_>,
    budget: &mut Budget,
) -> Result<Rows, Exhausted> {
    let follows = *budget
        .follows_references
        .get_or_insert_with(|| !embeds_a_base(root, true, base_keywords(root)));
    let mut copy = Copier {
        root,
        budget,
        follows,
    };
    let top = Place {
        references: 0,
        nesting: 0,
    };
    let mut copied = Vec::with_capacity(rows.len());
    for row in rows {
        let mut fragments = Vec::with_capacity(row.len());
        for &id in row {
            fragments.push(match state.fragment(id) {
                // The node's `$ref` and combinators are arms already, each
                // with fragments of its own.
                Fragment::Node(node) => {
                    copy.object(node, top, &["$ref", "anyOf", "oneOf", "allOf"])?
                }
                Fragment::Members(members) => {
                    let mut object = Map::new();
                    object.insert(
                        "enum".to_string(),
                        copy.data(&Value::Array(members.clone()), top.inner())?,
                    );
                    copy.spend(1, top)?;
                    Value::Object(object)
                }
            });
        }
        copied.push(fragments);
    }
    Ok(copied)
}

/// Where in a copy a value lands: how many references deep, and how deeply
/// nested in the fragment.
#[derive(Debug, Clone, Copy)]
struct Place {
    references: usize,
    nesting: usize,
}

impl Place {
    fn inner(self) -> Self {
        Self {
            nesting: self.nesting + 1,
            ..self
        }
    }
}

struct Copier<'r, 'b> {
    root: &'r Value,
    budget: &'b mut Budget,
    follows: bool,
}

impl Copier<'_, '_> {
    /// Nodes copied under a reference count against what references may
    /// expand to as well.
    fn spend(&mut self, nodes: usize, place: Place) -> Result<(), Exhausted> {
        if place.nesting > MAX_FRAGMENT_NESTING {
            return Err(Exhausted);
        }
        self.budget.nodes = self.budget.nodes.checked_sub(nodes).ok_or(Exhausted)?;
        if place.references > 0 {
            self.budget.inlined = self.budget.inlined.checked_sub(nodes).ok_or(Exhausted)?;
        }
        Ok(())
    }

    fn schema(&mut self, schema: &Value, place: Place) -> Result<Value, Exhausted> {
        match schema {
            Value::Object(object) => self.object(object, place, &[]),
            other => self.data(other, place),
        }
    }

    fn object(
        &mut self,
        object: &Map<String, Value>,
        place: Place,
        skipped: &[&str],
    ) -> Result<Value, Exhausted> {
        self.spend(1, place)?;
        let argument_place = place.inner();
        let member_place = argument_place.inner();
        let mut copied = Map::new();
        let mut target = None;
        for (keyword, argument) in object {
            if skipped.contains(&keyword.as_str()) || is_annotation(keyword) {
                continue;
            }
            // The target lands as the first member of an `allOf`.
            if keyword == "$ref"
                && let Some(inlined) = self.inline(argument, member_place)
            {
                target = Some(inlined);
                continue;
            }
            let argument = match shape(keyword, argument) {
                Shape::Schema => self.schema(argument, argument_place)?,
                Shape::Schemas(members) => {
                    self.spend(1, argument_place)?;
                    Value::Array(
                        members
                            .iter()
                            .map(|member| self.schema(member, member_place))
                            .collect::<Result<_, _>>()?,
                    )
                }
                Shape::Named(members) => {
                    self.spend(1, argument_place)?;
                    Value::Object(
                        members
                            .iter()
                            .map(|(name, member)| {
                                Ok((name.clone(), self.schema(member, member_place)?))
                            })
                            .collect::<Result<_, Exhausted>>()?,
                    )
                }
                Shape::Data => self.data(argument, argument_place)?,
            };
            copied.insert(keyword.clone(), argument);
        }
        // A `$ref` beside other keywords conjoins with them: the later drafts'
        // reading, and the stricter one.
        if let Some(target) = target {
            match copied.get_mut("allOf") {
                Some(Value::Array(members)) => members.insert(0, target),
                _ => {
                    self.spend(1, argument_place)?;
                    copied.insert("allOf".to_string(), Value::Array(vec![target]));
                }
            }
        }
        Ok(Value::Object(copied))
    }

    /// The copied target of a local reference, or `None` to keep the `$ref`
    /// as written: not followed, not found, too deep, or past the budget. A
    /// copy abandoned for want of room ends inlining for the tool, so a failed
    /// attempt is never paid for twice.
    fn inline(&mut self, reference: &Value, place: Place) -> Option<Value> {
        let reference = reference.as_str()?;
        if !self.follows || place.references >= MAX_INLINE_DEPTH || self.budget.inlined == 0 {
            return None;
        }
        let target = resolve_reference(self.root, reference).ok()?;
        let nodes = self.budget.nodes;
        let place = Place {
            references: place.references + 1,
            ..place
        };
        match self.schema(target, place) {
            Ok(copied) => Some(copied),
            Err(Exhausted) => {
                self.budget.nodes = nodes;
                self.budget.inlined = 0;
                None
            }
        }
    }

    /// A value copied whole, nested as deep as its own containers go.
    fn data(&mut self, value: &Value, place: Place) -> Result<Value, Exhausted> {
        let (nodes, nesting) = measure(value);
        self.spend(
            nodes,
            Place {
                nesting: place.nesting + nesting,
                ..place
            },
        )?;
        Ok(value.clone())
    }
}

/// Where a keyword's argument holds subschemas.
enum Shape<'v> {
    Schema,
    Schemas(&'v [Value]),
    Named(&'v Map<String, Value>),
    Data,
}

fn shape<'v>(keyword: &str, argument: &'v Value) -> Shape<'v> {
    match (keyword, argument) {
        ("prefixItems" | "items" | "allOf" | "anyOf" | "oneOf", Value::Array(members)) => {
            Shape::Schemas(members)
        }
        (
            "properties" | "patternProperties" | "dependentSchemas" | "$defs" | "definitions",
            Value::Object(members),
        ) => Shape::Named(members),
        (
            "items"
            | "additionalItems"
            | "unevaluatedItems"
            | "contains"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "propertyNames"
            | "not"
            | "if"
            | "then"
            | "else",
            _,
        ) => Shape::Schema,
        _ => Shape::Data,
    }
}

/// The keywords that name a schema's base under the dialect the root declares:
/// `$id`, and draft 4's `id` too where the dialect is not a later draft's.
/// Without a `$schema` the dialect is the current one, as the compiler reads it.
fn base_keywords(root: &Value) -> &'static [&'static str] {
    let modern = match root.get("$schema") {
        None => true,
        Some(dialect) => dialect.as_str().is_some_and(|uri| {
            let uri = uri.strip_suffix('#').unwrap_or(uri);
            let uri = uri
                .strip_prefix("https://")
                .or_else(|| uri.strip_prefix("http://"));
            matches!(
                uri,
                Some(
                    "json-schema.org/draft-06/schema"
                        | "json-schema.org/draft-07/schema"
                        | "json-schema.org/draft/2019-09/schema"
                        | "json-schema.org/draft/2020-12/schema"
                )
            )
        }),
    };
    if modern { &["$id"] } else { &["$id", "id"] }
}

/// Whether a subschema below the root names its own base, so a `#` pointer
/// inside it would not mean the document root.
fn embeds_a_base(schema: &Value, at_root: bool, keywords: &[&str]) -> bool {
    let Value::Object(object) = schema else {
        return false;
    };
    if !at_root
        && keywords
            .iter()
            .any(|key| object.get(*key).is_some_and(Value::is_string))
    {
        return true;
    }
    let below = |member: &Value| embeds_a_base(member, false, keywords);
    object
        .iter()
        .any(|(keyword, argument)| match shape(keyword, argument) {
            Shape::Schema => below(argument),
            Shape::Schemas(members) => members.iter().any(below),
            Shape::Named(members) => members.values().any(below),
            Shape::Data => false,
        })
}

/// A value's node count, and how many containers deep it nests below itself.
fn measure(value: &Value) -> (usize, usize) {
    let children: Box<dyn Iterator<Item = &Value>> = match value {
        Value::Array(values) => Box::new(values.iter()),
        Value::Object(members) => Box::new(members.values()),
        _ => return (1, 0),
    };
    children.fold((1, 1), |(nodes, nesting), child| {
        let (child_nodes, child_nesting) = measure(child);
        (nodes + child_nodes, nesting.max(child_nesting + 1))
    })
}

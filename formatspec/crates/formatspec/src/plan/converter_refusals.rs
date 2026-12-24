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

//! DISTINF-657: the keywords the grammar compiler refuses, dropped
//! from the schema before any other pass reads it.
//!
//! The fold marks every tool `json_schema` node `reject_unsupported`, so a
//! keyword the converter cannot enforce fails the whole request at the engine,
//! whatever the argument syntax. Under relaxed planning this pass runs over
//! every offered tool's schema first, on every syntax, so the unenforceable
//! drops, the relaxed planner and the fold all see the final shape — except
//! on the open-tools re-plan of `parameter_tags` or non-channelled
//! `namespace_xml`, which replaces every schema with
//! its opened one and so skips the pass: its rewrites are dead work. The keyword
//! drop removes a keyword the converter refuses outright —
//! on any node, or on a node whose explicit `type` names the kind it is
//! checked against, as a single name or a type-array member, or on a
//! `propertyNames` subschema, which the converter parses as a string — and
//! reports each drop. The `allOf` fold folds an `allOf` that mixes
//! `enum`/`const` with other constraints into the `enum` of the values the
//! planner's own validator does not rule out, absorbing the sibling
//! constraints into that filter. The language only widens or stays equal: a
//! dropped constraint admits at least what it admitted, and the annotations
//! among these a grammar cannot enforce anyway. `response_format` is never
//! touched: [`response_refusals`] runs the pass on a copy and only reports.
//! The strict entry point never runs this.
//!
//! The rules restate the converter's own predicates, from
//! `oss/modular/bazel/public-patches/xgrammar.patch`, because the host that
//! plans never links the compiler. The `xgrammar-e2e` rows in
//! `tests/schema_fallback.rs` pin each rule to it at its boundary: the schema
//! as declared refuses with the converter's message, the rewritten one
//! compiles, and a valid value round-trips. If xgrammar learns a keyword, the
//! refusal assertion fails, and that is the signal to delete the rule.
//!
//! The walk below is the pass's shared structure: it visits every schema
//! position the converter parses, once, by pointer, whether reached through
//! the schema's own fields or a local `$ref` target. The per-node rule
//! carries the keyword and `discriminator` drops; the unprovable-`oneOf`
//! rename — an unprovable `oneOf` renamed to the `anyOf` the compiler then
//! accepts — and the `allOf` fold — an `allOf` mixing `enum`/`const` with
//! other constraints, folded to the filtered `enum` — are decided per node
//! but evaluated only once the walk has finished, deepest node first, so
//! every drop and inner rewrite that the compiler would see is already in
//! place. The fold runs before the rename: a fold absorbs the node's whole
//! `allOf` and every constraint sibling, so a `oneOf` it deletes must not
//! be renamed and reported first. The fold judges the members as the walk
//! recorded them, before the keyword drop reached inside them — a keyword
//! the fold deletes wholesale must not be missing from the side the filter
//! reads — and the reports inside the node go with what they described, so
//! the rename passes over a candidate a fold left nothing that reaches:
//! the compiler never reads a position no walk reaches anymore.
//!
//! The section after the walk is not the walk's: it is the converter's `oneOf`
//! disjointness proof, `TryProvePairwiseDisjointOneOf` with the helpers it
//! calls, ported as the rename's observation point. A rule that renames an
//! unprovable `oneOf` must fire exactly when the converter refuses the schema
//! as non-provably-disjoint, so the verdict is restated rather than
//! approximated, and the `b2_port_agrees_with_the_converter` row pins it to
//! the converter on both verdict classes. The rename's simulation after it is
//! the same port for the checks the renamed form must pass: the union
//! base-fold `ParseAnyOf` runs on each folded branch, and every `allOf`
//! flatten group the node belongs to — its own, an enclosing chain's, or one
//! a bare local `$ref` member inlines it into — must merge and fold with the
//! new `anyOf` in place. The fold's section last is the fold itself: the
//! flatten group read for the sides the filter judges — the members as
//! declared, from the candidate's own
//! snapshot — and the planner's own `validate` as the filter, whose
//! `Invalid` is exact — so a value it does not rule out keeps at least
//! everything the schema admitted.
//!
//! The sibling fold is the `allOf` fold without the `allOf`: a node that
//! spells `enum`/`const` beside a constraint the values do not provably
//! meet — a `pattern`, a `format`, a vendor key — is refused by the
//! converter's dispatch (`"enum" takes dispatch priority over sibling ...`).
//! It runs after the `allOf` folds and before the rename, filters the values
//! through the same validator, and reports only when the validator could not
//! decide a kept value, since a decided sibling is absorbed exactly. The
//! verdict is taken when the walk records the node, before any drop or fold
//! below it: a subtree the fold deletes is judged as declared, so an exact
//! fold cannot hide a constraint a deeper rewrite had already loosened.
//! Permissive xgrammar, which MAX serves best-effort tools with, takes the
//! `enum` and drops the sibling outright; the fold also removes the values a
//! decidable sibling rules out.
//!
//! The rename reaches the tool root only where the argument syntax compiles
//! the root's unions (`rename_root_unions`): a `parameter_tags` tool's root
//! union is the relaxed planner's to open, so it stays held back there. A
//! branch that repeats a base keyword with the identical value is renamed
//! without the repeat: the converter refuses a key both sides set, and a
//! conjunction of the same keyword and value twice is that keyword once.
//!
//! Two passes follow in their own modules. After the `allOf` folds,
//! [`all_of_conflicts`] keeps one value of a keyword that two members of a
//! group set differently, which `MergeAllOf` cannot intersect: the exact
//! conjunction for `type` and the numeric bounds, the first value for the
//! rest. Last, after the renames, [`union_base`] folds a union's base into
//! its branches where `ParseAnyOf` refuses the fold, as the converter's
//! permissive mode does, and renames any unprovable `oneOf` the base had
//! kept the rename from.
//!
//! [`normalize_closed_object_one_ofs`] is neither a drop nor relaxed-only:
//! the plan runs it on every schema the grammar carries, just before the fold,
//! and it rewrites a `oneOf` the converter would refuse to an `anyOf` of the
//! same language, so it reports nothing.

use std::collections::{BTreeMap, BTreeSet};

use serde_json::{Map, Number, Value};

use super::unenforceable::{DroppedConstraint, DroppedConstraintSource};
use crate::{constrain::ToolSchema, value::parameter_schema::validate};

mod all_of_conflicts;
mod union_base;

/// The planner's own node budget (`value/parameter_schema/state.rs`): the
/// walk spends it on schema objects and on the `enum`/`const` values a node
/// holds, the way the planner's preflight counts every node — a 2000-value
/// enum is most of the budget, not one node of it. Past it nothing more is
/// rewritten; the residue falls to the open-tools re-plan.
const MAX_SCHEMA_NODES: usize = 2048;

/// Why a refused keyword is dropped: the converter hard-refuses it, so the
/// grammar would not have compiled at all.
const REFUSAL_REASON: &str = "the grammar compiler refuses this keyword";

/// Why a `format` beside a `pattern` is dropped: the converter refuses the
/// pair, and permissive xgrammar keeps the `pattern`.
const FORMAT_BESIDE_PATTERN_REASON: &str =
    "the grammar compiler refuses a format beside a pattern; the pattern is kept";

/// Why a `discriminator` is dropped: JSON Schema gives the OpenAPI annotation
/// no validation semantics, so no value's acceptance changes with it.
const DISCRIMINATOR_REASON: &str =
    "an OpenAPI annotation with no JSON Schema semantics; the language is unchanged";

/// Why an unprovable `oneOf` is renamed to an `anyOf`: the compiler cannot
/// prove the branches pairwise disjoint, so it refuses exactly-one outright;
/// at-least-one admits at least everything exactly-one did.
const ONE_OF_RENAME_REASON: &str = "the grammar compiler cannot prove the branches disjoint; \
     renamed to anyOf, widening exactly-one to at-least-one";

/// Why a mixed `allOf` is folded: the compiler refuses an `enum`/`const` it
/// flattens in mixed with other members' constraints, so the grammar would
/// not have compiled at all; the fold keeps the values the planner's own
/// validator does not rule out.
const ALL_OF_FOLD_REASON: &str = "the grammar compiler refuses an allOf mixing enum or const \
     with other constraints; folded to the enum of the values the planner's \
     own validator does not rule out";

/// Why an `enum`/`const` beside other constraints is folded: the compiler
/// refuses the pair, and the validator could not decide some kept value
/// against the siblings, so at least one sibling is no longer enforced.
const FINITE_SIBLING_FOLD_REASON: &str = "the grammar compiler refuses enum or const beside \
     another constraint; folded to the enum of the values the planner's own \
     validator does not rule out, leaving a sibling it cannot decide unenforced";

/// Why an `enum`/`const` no value of which meets its siblings is dropped: the
/// compiler refuses the pair, and the declared node admits nothing, so the
/// siblings alone are what the grammar can hold.
const UNSATISFIABLE_FINITE_REASON: &str = "the grammar compiler refuses enum or const beside \
     another constraint, and no value meets the other constraints; dropped, \
     keeping the other constraints";

/// Why an integer bound outside the 64-bit range, or not a whole number, goes:
/// `ParseInteger` converts each bound to a 64-bit integer and refuses one it
/// cannot.
const INTEGER_BOUND_REASON: &str =
    "the grammar compiler holds integer bounds only as whole 64-bit values";

/// The bounds `ParseInteger` converts to a 64-bit integer.
const INTEGER_BOUNDS: [&str; 4] = ["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"];

/// The string formats the converter's `ParseString` enforces. Every other
/// is a refusal on any node whose `type` names a string — a single name or
/// a type-array member, which the converter re-parses per named kind — and
/// on a `propertyNames` subschema, which it parses with a default type of
/// `string`. An untyped node keeps the keyword: the converter's inference
/// refuses a bare `format` by reading it as naming a string, but dropping
/// there could change the type it builds, which narrows — that shape is
/// left to the open-tools re-plan.
const SUPPORTED_FORMATS: [&str; 14] = [
    "email",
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
    "json-pointer",
    "relative-json-pointer",
];

/// The keywords the converter's `Parse` refuses on every node before it
/// dispatches on type, minus `multipleOf`, whose drop stays on
/// nodes whose `type` is explicit alone.
const ANY_NODE_KEYWORDS: [&str; 6] = [
    "not",
    "$dynamicRef",
    "$recursiveRef",
    "dependentRequired",
    "dependentSchemas",
    "dependencies",
];

/// The keywords `ParseArray` refuses whatever their value, on an explicitly
/// array node. `uniqueItems` it refuses only as literal `true`.
const ARRAY_KEYWORDS: [&str; 3] = ["contains", "minContains", "maxContains"];

/// Drops the keywords the converter refuses on `tool`'s schema, and says
/// which. `work` is the request's proof budget — one for every tool the
/// request plans, spent the way the converter spends its one per document —
/// so a schema that spends it fails its later `oneOf` proofs where the
/// converter's own ledger would. `rename_root_unions` lets the rename reach
/// the tool root and the members of a root union, for an argument syntax
/// whose root unions the converter compiles rather than the planner opens.
pub(crate) fn drop_refused_keywords(
    tool: &mut ToolSchema,
    work: &mut i64,
    rename_root_unions: bool,
) -> Vec<DroppedConstraint> {
    drop_and_report(tool, work, rename_root_unions, false)
}

/// Drops the `format` of every string node that also has a `pattern`, and says
/// where. Runs after the argument-syntax passes; see `plan_constraints_inner`.
pub(crate) fn drop_formats_beside_patterns(tool: &mut ToolSchema) -> Vec<DroppedConstraint> {
    let mut dropped: Vec<Located> = Vec::new();
    if let Some(parameters) = tool.parameters.as_mut() {
        let mut walk = Walk::new(&tool.name, Pass::FormatsBesidePatterns, &mut dropped, false);
        walk.tool_schema(parameters);
    }
    dropped.into_iter().map(|(_, record)| record).collect()
}

/// The refusals the converter makes on the `response_format` schema, found
/// by the tool pass on a copy, so the declared schema still reaches the
/// converter unchanged and the request is refused at planning instead of at
/// the engine. The rewrites carry no meaning here: an exact sibling fold is
/// reported, since the converter refuses the declared pair, and a
/// `discriminator` drop is not, since the converter accepts it alone. The
/// schema is its own document to the converter, so it has its own proof
/// budget, and its root is a converter-built node.
pub(crate) fn response_refusals(schema: &Value) -> Vec<DroppedConstraint> {
    let mut copy = schema.clone();
    response_pass(&mut copy, true)
}

/// The refusals [`response_refusals`] reports, dropped from `schema` itself, so
/// the engine compiles what the grammar can hold of it: what a best-effort
/// response-format policy serves. An exact sibling fold is applied and loses
/// nothing, so it is not reported.
pub(crate) fn drop_response_refusals(schema: &mut Value) -> Vec<DroppedConstraint> {
    response_pass(schema, false)
}

/// The tool pass over a `response_format` schema in place, its records
/// relabelled as the response's.
fn response_pass(schema: &mut Value, report_exact_folds: bool) -> Vec<DroppedConstraint> {
    let mut response = ToolSchema {
        name: "response_format".to_string(),
        parameters: Some(std::mem::take(schema)),
    };
    let mut work = PROOF_WORK_BUDGET;
    let refused = drop_and_report(&mut response, &mut work, true, report_exact_folds)
        .into_iter()
        .filter(|record| record.keyword != "discriminator")
        .map(|mut record| {
            record.reason = REFUSAL_REASON;
            record
        });
    // A response has no bare values, so nothing needs to run between the two.
    let dropped = refused
        .chain(drop_formats_beside_patterns(&mut response))
        .map(|mut record| {
            record.source = DroppedConstraintSource::ResponseSchema;
            record
        })
        .collect();
    if let Some(parameters) = response.parameters {
        *schema = parameters;
    }
    dropped
}

fn drop_and_report(
    tool: &mut ToolSchema,
    work: &mut i64,
    rename_root_unions: bool,
    report_exact_folds: bool,
) -> Vec<DroppedConstraint> {
    let mut dropped: Vec<Located> = Vec::new();
    let Some(parameters) = tool.parameters.as_mut() else {
        return Vec::new();
    };
    let (one_ofs, all_ofs, finites, ref_members, unions) = {
        let mut walk = Walk::new(&tool.name, Pass::Refusals, &mut dropped, rename_root_unions);
        walk.tool_schema(parameters);
        (
            walk.one_ofs,
            walk.all_ofs,
            walk.finites,
            walk.ref_members,
            walk.unions,
        )
    };
    // The fold runs before the rename, and both run once the walk has made
    // every drop it will make, deepest node first: a fold absorbs the node's
    // whole `allOf` and every constraint sibling, so a `oneOf` it deletes
    // must not be renamed and reported first, and a rewrite inside a branch
    // or an inlined `$ref` target is exactly what an outer node's own
    // evaluation must then see. Each fold judges the members the walk
    // recorded as declared, so a keyword dropped inside one is judged where
    // it sat, and the reports inside the folded node go with what they
    // described.
    let groups: Vec<(Vec<String>, String)> = all_ofs
        .iter()
        .map(|(pointer, name, _)| (pointer.clone(), name.clone()))
        .collect();
    for (pointer, name, declared) in all_ofs.into_iter().rev() {
        fold_all_of_enum(
            parameters,
            &pointer,
            &name,
            &tool.name,
            &declared,
            &mut dropped,
        );
    }
    // A group the enum fold replaced is gone; every other group with
    // members that set one keyword differently keeps one value of it.
    if !groups.is_empty() {
        let reached = reached_positions(parameters);
        for (pointer, name) in groups.into_iter().rev() {
            if reached.contains(&pointer) {
                all_of_conflicts::resolve_conflicts(
                    parameters,
                    &pointer,
                    &name,
                    &tool.name,
                    &ref_members,
                    report_exact_folds,
                    &mut dropped,
                );
            }
        }
    }
    // A fold leaves a candidate the converter never reads — one inside a
    // subtree the fold replaced, or behind a `$ref` only a folded member
    // spelled — and a position nothing reaches is never rewritten or
    // reported. The sibling folds run next, deepest first, and can replace
    // a subtree too, so the rename reads the positions left after them.
    if !finites.is_empty() {
        let reached = reached_positions(parameters);
        for fold in finites.into_iter().rev() {
            if reached.contains(&fold.pointer) {
                fold_finite_siblings(
                    parameters,
                    fold,
                    &tool.name,
                    report_exact_folds,
                    &mut dropped,
                );
            }
        }
    }
    let reached = if one_ofs.is_empty() {
        BTreeSet::new()
    } else {
        reached_positions(parameters)
    };
    for (pointer, name) in one_ofs.into_iter().rev() {
        if !reached.contains(&pointer) {
            continue;
        }
        rename_unprovable_one_of(
            parameters,
            &pointer,
            &name,
            &tool.name,
            &mut dropped,
            &ref_members,
            work,
        );
    }
    // Last, a union whose base the converter refuses to fold is folded
    // here, deepest first, and a `oneOf` the rename passed over for that
    // refusal is renamed once its base is gone.
    if !unions.is_empty() {
        let reached = reached_positions(parameters);
        let mut rename = union_base::RenameContext {
            ref_members: &ref_members,
            work,
        };
        for (pointer, name) in unions.into_iter().rev() {
            if reached.contains(&pointer) {
                union_base::fold_union_base(
                    parameters,
                    &pointer,
                    &name,
                    &tool.name,
                    report_exact_folds,
                    &mut rename,
                    &mut dropped,
                );
            }
        }
    }
    dropped.into_iter().map(|(_, record)| record).collect()
}

/// A report with the walk pointer of the position it describes, so a fold
/// forgets exactly the reports below the subtree it replaced: report names
/// join property keys with dots, which a key may itself contain.
type Located = (Vec<String>, DroppedConstraint);

/// Forgets the reports of the positions a fold at `pointer` deleted: every
/// one below it but under a key the fold keeps, which holds no constraint.
fn forget_reports_below(dropped: &mut Vec<Located>, pointer: &[String]) {
    dropped.retain(|(position, _)| {
        position.len() <= pointer.len()
            || !position.starts_with(pointer)
            || is_no_constraint_keyword(&position[pointer.len()])
    });
}

/// The local `$ref` targets the walk reaches, in the order they were found,
/// each with whether it is reached as the tool: the parameters object a
/// `$ref` at a tool position stands in for, whose properties the converter
/// builds as the tool's. A target nothing references is never built, so it
/// is never rewritten or reported.
fn reach(root: &Value) -> Vec<(Vec<String>, bool)> {
    reach_pass(root, MAX_SCHEMA_NODES).targets
}

/// The positions a fresh pass over `root` still reaches, named the way the
/// walk names them: the root, the schema fields it reads, and every local
/// `$ref` target something still references. A fold that replaced a subtree
/// takes its positions out of the set, and a `$ref` only a folded member
/// spelled takes its target's out with it.
fn reached_positions(root: &Value) -> BTreeSet<Vec<String>> {
    reach_pass(root, MAX_SCHEMA_NODES).visited
}

/// Every reachable schema for admission checks that must precede relaxation.
/// Unlike best-effort rewrites, a refusal must not miss a literal past the
/// rewrite budget. References still visit each position only once.
pub(super) fn literal_schemas(root: &Value) -> Vec<&Value> {
    reach_pass(root, usize::MAX)
        .visited
        .iter()
        .filter_map(|pointer| resolve_walked(root, pointer))
        .collect()
}

/// One pass from the parameters root, in discovery order.
fn reach_pass(root: &Value, max_nodes: usize) -> Reach<'_> {
    let mut reach = Reach {
        root,
        seen: BTreeMap::new(),
        visited: BTreeSet::new(),
        targets: Vec::new(),
        reached: BTreeMap::new(),
        pending: vec![(Vec::new(), true)],
        nodes: 0,
        max_nodes,
    };
    while let Some((pointer, tool)) = reach.pending.pop() {
        let Some(schema) = resolve(reach.root, &pointer) else {
            continue;
        };
        reach.schema(schema, &pointer, tool);
    }
    reach
}

/// Finds what [`reach`] holds, before anything is dropped. `tool` is
/// `unenforceable`'s tool position: the parameters object itself, the members
/// of its `allOf` and unions, and every `$ref` one of those stands in for;
/// only the root starts there, and only `allOf`, `anyOf` and `oneOf` carry it
/// below.
struct Reach<'a> {
    root: &'a Value,
    /// The pointers visited, with whether each was visited at the tool
    /// position; a `$ref` cycle costs one visit, and a pointer seen away
    /// from the tool is visited again only once the tool reaches it.
    seen: BTreeMap<Vec<String>, bool>,
    /// Every position the pass walked, whatever it found there.
    visited: BTreeSet<Vec<String>>,
    targets: Vec<(Vec<String>, bool)>,
    reached: BTreeMap<Vec<String>, bool>,
    pending: Vec<(Vec<String>, bool)>,
    nodes: usize,
    max_nodes: usize,
}

impl Reach<'_> {
    fn schema(&mut self, schema: &Value, pointer: &[String], tool: bool) {
        self.visited.insert(pointer.to_vec());
        // A pointer seen at the tool position has had all of its references
        // recorded; one seen away from it is visited again only once the
        // tool reaches it, so its own references upgrade with it.
        if self.seen.get(pointer).is_some_and(|&seen| seen || !tool) {
            return;
        }
        self.seen.insert(pointer.to_vec(), tool);
        self.nodes += 1;
        if self.nodes > self.max_nodes {
            return;
        }
        let Value::Object(object) = schema else {
            return;
        };
        if let Some(target) = object
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(local_pointer)
        {
            match self.reached.get_mut(&target) {
                Some(reached) => *reached |= tool,
                None => {
                    self.reached.insert(target.clone(), tool);
                    self.targets.push((target.clone(), tool));
                }
            }
            self.pending.push((target, tool));
        }
        let mut pointer = pointer.to_vec();
        for (field, value) in object {
            if !read(object, field) {
                continue;
            }
            let tool = tool && matches!(field.as_str(), "allOf" | "anyOf" | "oneOf");
            pointer.push(field.clone());
            match value {
                Value::Object(map)
                    if matches!(field.as_str(), "properties" | "patternProperties") =>
                {
                    for (key, child) in map {
                        pointer.push(key.clone());
                        self.schema(child, &pointer, tool);
                        pointer.pop();
                    }
                }
                Value::Array(members)
                    if matches!(
                        field.as_str(),
                        "allOf" | "anyOf" | "oneOf" | "items" | "prefixItems" | "unevaluatedItems"
                    ) =>
                {
                    for (index, child) in members.iter().enumerate() {
                        pointer.push(index.to_string());
                        self.schema(child, &pointer, tool);
                        pointer.pop();
                    }
                }
                child if is_schema_position(field.as_str()) => {
                    self.schema(child, &pointer, tool);
                }
                _ => {}
            }
            pointer.pop();
        }
    }
}

/// The client-controlled values a node's `enum`/`const` pins it to —
/// `const` one value, an `enum` array one per member, the finite set
/// [`try_get_finite_values`] reads. The walk's budget spends on them too,
/// the way the planner's preflight counts every node: the rewrites the
/// budget gates pay per value, not per schema object.
fn enum_value_count(object: &Map<String, Value>) -> usize {
    if object.contains_key("const") {
        return 1;
    }
    object
        .get("enum")
        .and_then(Value::as_array)
        .map_or(0, Vec::len)
}

/// What a walk drops at each node.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Pass {
    /// Every refusal, recording the fold and rename candidates.
    Refusals,
    /// Only a `format` beside a `pattern`; see [`drop_formats_beside_patterns`].
    FormatsBesidePatterns,
}

/// Drops what each visited node itself refuses, parents first. `addressable`
/// marks a position a local `$ref` could name, so a target is walked once;
/// `root` marks the parameters object itself — or a `$ref` target reached as
/// it, which the converter builds the tool from — whose root `allOf` and
/// union members are it; `property_names` marks a `propertyNames`
/// subschema, which the converter parses with a default type of `string`.
struct Walk<'a> {
    tool: &'a str,
    pass: Pass,
    dropped: &'a mut Vec<Located>,
    /// The pointers walked so far, of the subschemas a `$ref` could name:
    /// those not below an array.
    walked: BTreeSet<Vec<String>>,
    nodes: usize,
    /// Whether the root and a root union's members are rename candidates
    /// too; see [`drop_refused_keywords`].
    rename_root_unions: bool,
    /// The non-root nodes carrying a `oneOf` array, as (pointer, report
    /// name): the rename's candidates, in walk order, evaluated once the
    /// walk has finished.
    one_ofs: Vec<(Vec<String>, String)>,
    /// The non-root nodes carrying an `allOf` array, as (pointer, report
    /// name, declared members): the fold's candidates, in walk order,
    /// evaluated once the walk has finished. The members are the array as
    /// declared, taken when the candidate is recorded — the fold replaces
    /// them wholesale, so its judgment reads what they declared, not what
    /// the keyword drops inside them left.
    all_ofs: Vec<(Vec<String>, String, Value)>,
    /// The non-root nodes whose `enum` or `const` the converter's dispatch
    /// refuses beside their siblings, with the fold decided as the walk
    /// reached them: the sibling fold's candidates, in walk order, applied
    /// once the `allOf` folds have run.
    finites: Vec<SiblingFold>,
    /// Every `allOf` member carrying a local `$ref`, as (target pointer,
    /// member pointer): the members a flatten may inline, found before any
    /// drop reshapes the tree, so the rename can walk from a node to every
    /// group that inlines it.
    ref_members: Vec<(Vec<String>, Vec<String>)>,
    /// The non-root nodes carrying an `anyOf` or `oneOf` array, as
    /// (pointer, report name): the union base fold's candidates.
    unions: Vec<(Vec<String>, String)>,
}

impl<'a> Walk<'a> {
    fn new(
        tool: &'a str,
        pass: Pass,
        dropped: &'a mut Vec<Located>,
        rename_root_unions: bool,
    ) -> Self {
        Walk {
            tool,
            pass,
            dropped,
            walked: BTreeSet::new(),
            nodes: 0,
            rename_root_unions,
            one_ofs: Vec::new(),
            all_ofs: Vec::new(),
            finites: Vec::new(),
            ref_members: Vec::new(),
            unions: Vec::new(),
        }
    }

    /// Walks the tool's parameters, then every local `$ref` target the walk
    /// did not reach under them.
    fn tool_schema(&mut self, parameters: &mut Value) {
        // The targets are found before anything is dropped: a keyword the drop
        // deletes takes its subschemas with it, so the compiler never reads
        // inside them, and nothing that only they reference is built.
        let mut targets = reach(parameters);
        // A target below another is walked with it, so the outer one goes first.
        targets.sort_by_key(|(pointer, _)| pointer.len());
        self.schema(parameters, &mut Vec::new(), true, "", true, false);
        for (pointer, tool) in targets {
            if self.walked.contains(&pointer) {
                continue;
            }
            // A target reached as the tool is named and walked the way
            // `unenforceable` names and walks the tool: the parameters the
            // converter builds from it, not a pointer path.
            let name = if tool {
                String::new()
            } else {
                pointer.join(".")
            };
            if let Some(target) = resolve_mut(parameters, &pointer) {
                self.schema(target, &mut pointer.clone(), true, &name, tool, false);
            }
        }
    }

    /// Records the node's fold and rename candidates.
    fn record_candidates(
        &mut self,
        object: &Map<String, Value>,
        pointer: &[String],
        name: &str,
        root: bool,
    ) {
        // The folds hold back from the tool root and from the members of a
        // root union, which are the parameters object itself, and so does
        // the rename unless the syntax compiles the root's unions;
        // everywhere else a `oneOf` or `allOf` array, or a finite set, is a
        // candidate for its rule.
        if (!root || self.rename_root_unions) && object.get("oneOf").is_some_and(Value::is_array) {
            self.one_ofs.push((pointer.to_vec(), name.to_string()));
        }
        // The base fold holds back from the root, whose properties the
        // planner reads as the tool's arguments.
        if !root
            && (object.get("anyOf").is_some_and(Value::is_array)
                || object.get("oneOf").is_some_and(Value::is_array))
        {
            self.unions.push((pointer.to_vec(), name.to_string()));
        }
        // Decided before the walk descends, so no drop below the node has
        // happened yet.
        if !root && let Some((fold, exact)) = finite_sibling_fold(object) {
            self.finites.push(SiblingFold {
                pointer: pointer.to_vec(),
                name: name.to_string(),
                keyword: if object.contains_key("const") {
                    "const"
                } else {
                    "enum"
                },
                fold,
                exact,
            });
        }
        if !root
            && let Some(declared) = object.get("allOf")
            && declared.is_array()
        {
            // Recorded ahead of the walk into the members, so no keyword
            // drop inside them has happened yet.
            self.all_ofs
                .push((pointer.to_vec(), name.to_string(), declared.clone()));
        }
    }

    fn schema(
        &mut self,
        schema: &mut Value,
        pointer: &mut Vec<String>,
        addressable: bool,
        name: &str,
        root: bool,
        property_names: bool,
    ) {
        // Past the planner's node budget nothing more is rewritten.
        self.nodes += 1;
        if self.nodes > MAX_SCHEMA_NODES {
            return;
        }
        if addressable && !self.walked.insert(pointer.clone()) {
            return;
        }
        let Value::Object(object) = schema else {
            return;
        };
        // The values charge before the node is read: an `enum` the size of
        // the budget is client input the fold and the filter pay for, so
        // past it even this node is left for the open-tools re-plan.
        self.nodes = self.nodes.saturating_add(enum_value_count(object));
        if self.nodes > MAX_SCHEMA_NODES {
            return;
        }
        let drops = match self.pass {
            Pass::Refusals => drop_refused(object, property_names),
            Pass::FormatsBesidePatterns => drop_format_beside_pattern(object, property_names)
                .into_iter()
                .collect(),
        };
        self.dropped
            .extend(drops.into_iter().map(|(keyword, reason)| {
                let record = DroppedConstraint::new(
                    DroppedConstraintSource::ToolParameters,
                    self.tool.to_string(),
                    name.to_string(),
                    keyword,
                    reason,
                );
                (pointer.clone(), record)
            }));
        if self.pass == Pass::Refusals {
            self.record_candidates(object, pointer, name, root);
        }
        let fields: Vec<String> = object
            .keys()
            .filter(|field| read(object, field))
            .cloned()
            .collect();
        for field in fields {
            let prefix = prefix(root, &field, name);
            pointer.push(field.clone());
            match object.get_mut(field.as_str()) {
                Some(Value::Object(map))
                    if matches!(field.as_str(), "properties" | "patternProperties") =>
                {
                    for (key, child) in map {
                        pointer.push(key.clone());
                        self.schema(
                            child,
                            pointer,
                            addressable,
                            &join(&prefix, key),
                            false,
                            false,
                        );
                        pointer.pop();
                    }
                }
                Some(Value::Array(members))
                    if matches!(
                        field.as_str(),
                        "allOf" | "anyOf" | "oneOf" | "items" | "prefixItems" | "unevaluatedItems"
                    ) =>
                {
                    // The members of a root `allOf` or union are the one
                    // parameters object, so none adds to the name.
                    let root_member = root && matches!(field.as_str(), "allOf" | "anyOf" | "oneOf");
                    for (index, child) in members.iter_mut().enumerate() {
                        let member = if root_member {
                            prefix.clone()
                        } else {
                            join(&prefix, &index.to_string())
                        };
                        pointer.push(index.to_string());
                        // A member's local `$ref` is how a target joins
                        // this group without sitting in the tree under it.
                        if field == "allOf"
                            && let Some(reference) = child.get("$ref").and_then(Value::as_str)
                            && let Some(target) = local_pointer(reference)
                        {
                            self.ref_members.push((target, pointer.clone()));
                        }
                        self.schema(child, pointer, false, &member, root_member, false);
                        pointer.pop();
                    }
                }
                Some(child) if is_schema_position(field.as_str()) => {
                    let property_names = field == "propertyNames";
                    self.schema(child, pointer, addressable, &prefix, false, property_names);
                }
                _ => {}
            }
            pointer.pop();
        }
    }
}

/// The keyword and `discriminator` drops at one node, mirroring the
/// converter's own predicates: the keywords `Parse` refuses before dispatch,
/// deleted wherever
/// the walk reaches the node; the `if`/`then`/`else` conditional it refuses
/// when `if` is paired, deleted as the one construct it is and reported
/// once; and the keywords a kind's own parser refuses, only where the node's
/// explicit `type` names that kind — a single name, or a member of a type
/// array, which the converter re-parses per named kind with every keyword —
/// or where the node sits where the converter parses with a default type of
/// `string`: a `propertyNames` subschema. `multipleOf` the converter refuses
/// on every node, so it is dropped wherever the node's `type` is explicit,
/// whatever it names. An untyped node, whose kind the converter would infer
/// from the keywords themselves, is left alone: deleting there could change
/// what it builds, which narrows. The `discriminator` drops
/// on every node: it constrains nothing, so only a refusal can read it, and
/// the converter does not count it among its no-constraint keywords.
fn drop_refused(
    object: &mut Map<String, Value>,
    property_names: bool,
) -> Vec<(&'static str, &'static str)> {
    let mut dropped = Vec::new();
    for keyword in ANY_NODE_KEYWORDS {
        if object.remove(keyword).is_some() {
            dropped.push((keyword, REFUSAL_REASON));
        }
    }
    if object.remove("discriminator").is_some() {
        dropped.push(("discriminator", DISCRIMINATOR_REASON));
    }
    if object.contains_key("if") && (object.contains_key("then") || object.contains_key("else")) {
        object.remove("if");
        object.remove("then");
        object.remove("else");
        dropped.push(("if", REFUSAL_REASON));
    }
    if let Some(format) = object.get("format").and_then(Value::as_str)
        && !SUPPORTED_FORMATS.contains(&format)
        && (property_names || explicit_type_is(object, "string"))
    {
        object.remove("format");
        dropped.push(("format", REFUSAL_REASON));
    }
    if explicit_type_is(object, "integer") {
        for keyword in INTEGER_BOUNDS {
            if object
                .get(keyword)
                .is_some_and(|bound| !integer_bound_is_held(bound))
            {
                object.remove(keyword);
                dropped.push((keyword, INTEGER_BOUND_REASON));
            }
        }
    }
    if explicit_type_is(object, "array") {
        for keyword in ARRAY_KEYWORDS {
            if object.remove(keyword).is_some() {
                dropped.push((keyword, REFUSAL_REASON));
            }
        }
        // `uniqueItems: false` is the default and a no-op the converter keeps;
        // only literal `true` demands cross-element distinctness.
        if matches!(object.get("uniqueItems"), Some(Value::Bool(true))) {
            object.remove("uniqueItems");
            dropped.push(("uniqueItems", REFUSAL_REASON));
        }
    }
    if object.contains_key("type") {
        // `Parse` refuses `multipleOf` on every node; the drop stays on
        // nodes whose `type` is explicit — whatever it names, nothing is
        // inferred there to change.
        if object.remove("multipleOf").is_some() {
            dropped.push(("multipleOf", REFUSAL_REASON));
        }
    }
    dropped
}

/// Whether `ParseInteger` converts `bound` to a 64-bit integer: a literal that
/// fits one, or a whole double strictly inside the range, since a double at
/// either end of it is refused for its precision loss. Anything else, numbers
/// only, is refused; a non-number is the planner's to reject.
fn integer_bound_is_held(bound: &Value) -> bool {
    let Value::Number(number) = bound else {
        return true;
    };
    if number.as_i64().is_some() {
        return true;
    }
    if number.as_u64().is_some() {
        return false;
    }
    const TWO_POW_63: f64 = 9_223_372_036_854_775_808.0;
    number
        .as_f64()
        .is_some_and(|value| value.fract() == 0.0 && value.abs() < TWO_POW_63)
}

/// Whether the node's explicit `type` names `kind`: a single name, or a
/// member of a type array, which the converter re-parses per named kind with
/// every keyword, so each member's kind parser refuses what it refuses. An
/// explicit `type` means nothing is inferred, so dropping there cannot
/// change what the converter builds.
fn explicit_type_is(object: &Map<String, Value>, kind: &str) -> bool {
    match object.get("type") {
        Some(Value::String(name)) => name == kind,
        Some(Value::Array(names)) => names.iter().any(|name| name == kind),
        _ => false,
    }
}

/// A node with no `type` stays a string on its `pattern`, so the drop cannot
/// change the kind the converter infers.
fn drop_format_beside_pattern(
    object: &mut Map<String, Value>,
    property_names: bool,
) -> Option<(&'static str, &'static str)> {
    let string =
        property_names || explicit_type_is(object, "string") || !object.contains_key("type");
    (string && object.contains_key("pattern") && object.remove("format").is_some())
        .then_some(("format", FORMAT_BESIDE_PATTERN_REASON))
}

/// The single-schema fields the walk visits: the positions the converter
/// parses into a grammar. `not` and a paired `if`/`then`/`else` are the
/// keyword drop's own deletions; `additionalItems` and an unpaired
/// `if`/`then`/`else` the
/// converter never reads — `ParseArray` skips the one and the no-constraint
/// set holds the others — so a keyword inside one never reaches the compiler
/// and none of them is descended into.
fn is_schema_position(field: &str) -> bool {
    matches!(
        field,
        "additionalProperties"
            | "unevaluatedProperties"
            | "propertyNames"
            | "items"
            | "unevaluatedItems"
            | "contains"
    )
}

/// Whether the converter reads `field` of `object` at all: it takes
/// `unevaluatedProperties` only without `additionalProperties`, and
/// `unevaluatedItems` only without `items`.
fn read(object: &Map<String, Value>, field: &str) -> bool {
    match field {
        "unevaluatedProperties" => !object.contains_key("additionalProperties"),
        "unevaluatedItems" => !object.contains_key("items"),
        _ => true,
    }
}

/// The name a report gives `field`'s subschemas under one named `name`, the
/// `unenforceable` convention: a field of the parameters object names its
/// position, and below it only a property key, a pattern key or a member
/// index adds to the name.
fn prefix(root: bool, field: &str, name: &str) -> String {
    match field {
        "properties" | "allOf" | "anyOf" | "oneOf" if root => name.to_string(),
        "propertyNames" => join(name, field),
        _ if root => join(name, field),
        _ => name.to_string(),
    }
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

/// Resolves one of the walk's own pointers, which name array members by
/// index; a `$ref`'s pointers stay object-only, the way the converter
/// resolves them, so they keep using [`resolve`].
fn resolve_walked<'a>(root: &'a Value, pointer: &[String]) -> Option<&'a Value> {
    pointer.iter().try_fold(root, |node, key| match node {
        Value::Object(object) => object.get(key),
        Value::Array(members) => members.get(key.parse::<usize>().ok()?),
        _ => None,
    })
}

fn resolve_walked_mut<'a>(root: &'a mut Value, pointer: &[String]) -> Option<&'a mut Value> {
    pointer.iter().try_fold(root, |node, key| match node {
        Value::Object(object) => object.get_mut(key),
        Value::Array(members) => members.get_mut(key.parse::<usize>().ok()?),
        _ => None,
    })
}

fn join(prefix: &str, segment: &str) -> String {
    if prefix.is_empty() {
        segment.to_string()
    } else {
        format!("{prefix}.{segment}")
    }
}

/// The converter's proof-work budget for one document. Its
/// `work_remaining_` starts at `1 << 20` and every proof, value comparison
/// and regex in the parse competes for it — a `oneOf` deep in a large
/// schema runs on whatever earlier work left behind, and a spent budget
/// refuses. The pass matches that ledger: the caller threads one budget
/// through every tool the request plans, so each union's proof runs on what
/// the unions before it left behind, as the converter's do. The
/// `testing::one_of_provably_disjoint` wrapper proves a single union in
/// isolation, with no document around it, so it starts a fresh budget.
pub(crate) const PROOF_WORK_BUDGET: i64 = 1 << 20;

/// Whether the converter's own proof calls the `oneOf` branches pairwise
/// disjoint: the port of `TryProvePairwiseDisjointOneOf` with the helpers it
/// calls, which `ParseOneOf` runs before folding base keywords. A proof
/// makes at-least-one the same language as exactly-one, so the converter
/// lowers the `oneOf` as an `anyOf`; a failed proof is exactly the
/// non-provably-disjoint refusal the unprovable-`oneOf` rename answers.
/// `branches` is the `oneOf` array value, as declared: the proof runs
/// before the converter folds anything into the branches, and folding only
/// narrows.
///
/// The two provers run in the converter's order — what each branch itself
/// pins down first, a strict `required` discriminator second. An empty branch
/// list is vacuously disjoint, as the converter's proof answers it;
/// `ParseOneOf` refuses an empty `oneOf` before the proof runs, with a
/// refusal the row does not read as non-disjoint, so the agreement it pins is
/// unaffected. A non-array answers false: the converter refuses that as
/// malformed before proving anything.
///
/// The proof spends the caller's `work` ledger, the request's shared budget
/// threaded through [`drop_refused_keywords`]; a union proved on its own, as
/// the `testing` module's wrapper proves one, starts a fresh budget.
pub(crate) fn one_of_provably_disjoint(branches: &Value, work: &mut i64) -> bool {
    let Some(options) = branches.as_array() else {
        return false;
    };
    try_prove_pairwise_disjoint_one_of(options, work)
}

/// The proof `ParseOneOf` runs (`xgrammar.patch`).
fn try_prove_pairwise_disjoint_one_of(options: &[Value], work: &mut i64) -> bool {
    try_prove_type_or_finite_one_of(options, work)
        || try_prove_strict_discriminator_one_of(options, work)
}

/// Rewrites each `oneOf` the converter parses but cannot prove disjoint, and
/// whose branches [`closed_object_one_of_can_be_normalized`] accepts, to the
/// `anyOf` of the same language, which the converter lowers. Closed objects
/// with disjoint property names can share only `{}`, so when more than one
/// branch admits it and the node does not exclude it, each such branch stops
/// admitting it: `minProperties: 1`, or `false` where `{}` is all it admits.
/// The node's `type: "object"` goes too: every branch states it, and the
/// converter refuses a keyword set on both sides of the union it folds.
pub(crate) fn normalize_closed_object_one_ofs(schema: &mut Value) {
    let mut work = PROOF_WORK_BUDGET;
    for pointer in reached_positions(schema) {
        let Some(Value::Object(node)) = resolve_walked_mut(schema, &pointer) else {
            continue;
        };
        // The converter dispatches each of these ahead of `oneOf`.
        if ["$ref", "const", "enum", "anyOf"]
            .iter()
            .any(|key| node.contains_key(*key))
        {
            continue;
        }
        let Some(branches) = node.get("oneOf") else {
            continue;
        };
        if one_of_provably_disjoint(branches, &mut work)
            || !closed_object_one_of_can_be_normalized(node, &mut work)
        {
            continue;
        }
        let Some(Value::Array(mut branches)) = node.remove("oneOf") else {
            continue;
        };
        let excludes_empty = node
            .get("minProperties")
            .and_then(Value::as_i64)
            .is_some_and(|min| min > 0);
        let admit_empty: Vec<bool> = branches.iter().map(admits_empty_object).collect();
        if !excludes_empty && admit_empty.iter().filter(|admits| **admits).count() > 1 {
            for (branch, admits) in branches.iter_mut().zip(admit_empty) {
                if !admits {
                    continue;
                }
                let only_empty = branch["properties"].as_object().is_some_and(Map::is_empty)
                    || branch["maxProperties"].as_i64() == Some(0);
                if only_empty {
                    *branch = Value::Bool(false);
                } else if let Some(arm) = branch.as_object_mut() {
                    arm.insert("minProperties".to_string(), Value::from(1));
                }
            }
        }
        if node.get("type").and_then(Value::as_str) == Some("object") {
            node.remove("type");
        }
        node.insert("anyOf".to_string(), Value::Array(branches));
    }
}

fn admits_empty_object(branch: &Value) -> bool {
    branch["required"].as_array().is_none_or(Vec::is_empty)
        && branch["minProperties"].as_i64().is_none_or(|min| min == 0)
}

/// Whether [`normalize_closed_object_one_ofs`] may rewrite the `oneOf` of
/// `node`: every branch a closed object whose property names no other branch
/// declares, with no conditional that could exclude `{}`, and every
/// `minProperties`/`maxProperties` on the node or a branch a bound the
/// converter reads.
fn closed_object_one_of_can_be_normalized(node: &Map<String, Value>, work: &mut i64) -> bool {
    let property_bound = |value: &Value| {
        value
            .as_i64()
            .is_some_and(|value| (0..=i64::from(i32::MAX)).contains(&value))
    };
    let bounds_read = |object: &Map<String, Value>| {
        ["minProperties", "maxProperties"]
            .iter()
            .all(|bound| object.get(*bound).is_none_or(property_bound))
    };
    if !bounds_read(node) {
        return false;
    }
    let Some(options) = node.get("oneOf").and_then(Value::as_array) else {
        return false;
    };
    let mut names = BTreeSet::new();
    for option in options {
        *work -= 1;
        let Some(arm) = option.as_object() else {
            return false;
        };
        if *work < 0
            || (arm.contains_key("if") && (arm.contains_key("then") || arm.contains_key("else")))
        {
            return false;
        }
        for key in arm.keys() {
            *work -= 1;
            if *work < 0
                || (!matches!(
                    key.as_str(),
                    "type"
                        | "properties"
                        | "additionalProperties"
                        | "required"
                        | "minProperties"
                        | "maxProperties"
                ) && !is_no_constraint_keyword(key))
            {
                return false;
            }
        }
        if arm.get("type").and_then(Value::as_str) != Some("object")
            || arm.get("additionalProperties").and_then(Value::as_bool) != Some(false)
        {
            return false;
        }
        let Some(properties) = arm.get("properties").and_then(Value::as_object) else {
            return false;
        };
        for key in properties.keys() {
            *work -= 1;
            if *work < 0 || !names.insert(key) {
                return false;
            }
        }
        if let Some(required) = arm.get("required") {
            let Some(required) = required.as_array() else {
                return false;
            };
            for key in required {
                *work -= 1;
                if *work < 0
                    || !key
                        .as_str()
                        .is_some_and(|name| properties.contains_key(name))
                {
                    return false;
                }
            }
        }
        if !bounds_read(arm) {
            return false;
        }
    }
    true
}

/// Proves disjointness from what each branch itself pins down: the types its
/// `type` declares, or the value set a `const`/`enum` holds it to
/// (`TryProveTypeOrFiniteOneOf`, `xgrammar.patch`). One
/// unclassifiable branch fails the whole prover — it admits values beyond
/// what it declares, so no bound on it exists.
fn try_prove_type_or_finite_one_of(options: &[Value], work: &mut i64) -> bool {
    let mut proofs = Vec::with_capacity(options.len());
    for option in options {
        let Some(proof) = classify_type_or_finite_one_of_arm(option) else {
            return false;
        };
        proofs.push(proof);
    }
    for (index, proof) in proofs.iter().enumerate() {
        if proofs[index + 1..]
            .iter()
            .any(|other| proof.overlaps(other, work))
        {
            return false;
        }
    }
    true
}

/// Proves disjointness from a strict discriminator: a property every branch
/// requires, whose `const`/`enum` on each branch pins it to a value set
/// disjoint from every other branch's (`TryProveStrictDiscriminatorOneOf`,
/// `xgrammar.patch`). Candidates come from the first branch alone,
/// as a key that discriminates nothing there cannot discriminate the union.
fn try_prove_strict_discriminator_one_of(options: &[Value], work: &mut i64) -> bool {
    let Some(first) = options.first() else {
        return false;
    };
    for discriminator_key in get_discriminator_candidates(first, work) {
        let mut branch_values = Vec::with_capacity(options.len());
        let mut all_branches_have_key = true;
        for option in options {
            let Some(values) = get_discriminator_values(option, &discriminator_key, work) else {
                all_branches_have_key = false;
                break;
            };
            branch_values.push(values);
        }
        if !all_branches_have_key {
            continue;
        }
        let overlapping = branch_values.iter().enumerate().any(|(index, values)| {
            branch_values[index + 1..]
                .iter()
                .any(|other| finite_values_overlap(values, other, work))
        });
        if !overlapping {
            return true;
        }
    }
    false
}

/// One arm's domain: either the set of types it declares, or the finite
/// value set a `const`/`enum` pins it to (`OneOfArmProof`,
/// `xgrammar.patch`).
struct OneOfArmProof {
    type_set: BTreeSet<String>,
    finite_values: Vec<Value>,
}

impl OneOfArmProof {
    fn is_finite(&self) -> bool {
        !self.finite_values.is_empty()
    }

    /// Whether the two arms can hold one value in common: two finite sets
    /// compare value to value, a finite set against a type set checks each
    /// value against each type, and two type sets overlap on a shared type.
    fn overlaps(&self, other: &Self, work: &mut i64) -> bool {
        if self.is_finite() && other.is_finite() {
            finite_values_overlap(&self.finite_values, &other.finite_values, work)
        } else if self.is_finite() {
            finite_values_overlap_type_set(&self.finite_values, &other.type_set)
        } else if other.is_finite() {
            finite_values_overlap_type_set(&other.finite_values, &self.type_set)
        } else {
            type_sets_overlap(&self.type_set, &other.type_set)
        }
    }
}

/// Classifies one branch for the type-or-finite prover
/// (`ClassifyTypeOrFiniteOneOfArm`, `xgrammar.patch`). A
/// `const`/`enum` counts only when its values all satisfy the branch's other
/// keywords, since only then does the grammar enforce exactly the value set;
/// otherwise a declared `type` is a ceiling on the branch however much else
/// it constrains, and no declared type stays unprovable — `properties`
/// admits every non-object, so it is not a type. The ceiling holds only
/// while `type` wins the converter's dispatch, hence the applicator refusal
/// first.
fn classify_type_or_finite_one_of_arm(option: &Value) -> Option<OneOfArmProof> {
    let schema = option.as_object()?;
    if has_applicator_keyword(schema) {
        return None;
    }
    if let Some(finite_values) = try_get_finite_values(schema) {
        if !finite_values_are_exact(schema, &finite_values) {
            return None;
        }
        return Some(OneOfArmProof {
            type_set: BTreeSet::new(),
            finite_values,
        });
    }
    if !schema.contains_key("type") {
        return None;
    }
    let mut type_set = BTreeSet::new();
    if !normalize_type_set(schema.get("type")?, &mut type_set) {
        return None;
    }
    Some(OneOfArmProof {
        type_set,
        finite_values: Vec::new(),
    })
}

/// The value set a branch pins its `discriminator_key` to: it declares
/// `type: object`, requires the key, and the `properties` schema for the key
/// holds a `const`/`enum` whose values all satisfy that subschema's own
/// siblings (`GetDiscriminatorValues`, `xgrammar.patch`). An
/// applicator opts out for the same reason as in classification.
fn get_discriminator_values(
    option: &Value,
    discriminator_key: &str,
    work: &mut i64,
) -> Option<Vec<Value>> {
    let schema = option.as_object()?;
    if has_applicator_keyword(schema) {
        return None;
    }
    if schema.get("type").and_then(Value::as_str) != Some("object") {
        return None;
    }
    let required = schema.get("required")?.as_array()?;
    let mut requires_discriminator = false;
    for required_key in required {
        *work -= 1;
        if *work < 0 {
            return None;
        }
        let name = required_key.as_str()?;
        requires_discriminator |= name == discriminator_key;
    }
    if !requires_discriminator {
        return None;
    }
    let properties = schema.get("properties")?.as_object()?;
    let value_schema = properties.get(discriminator_key)?.as_object()?;
    let values = try_get_finite_values(value_schema)?;
    if !finite_values_are_exact(value_schema, &values) {
        return None;
    }
    Some(values)
}

/// The first branch's required keys that could discriminate the union
/// (`GetDiscriminatorCandidates`, `xgrammar.patch`); the caller
/// re-checks each candidate on every branch. A spent budget answers none,
/// the side the converter's own exhausted budget lands on.
fn get_discriminator_candidates(option: &Value, work: &mut i64) -> Vec<String> {
    let mut candidates = Vec::new();
    let Some(schema) = option.as_object() else {
        return candidates;
    };
    let Some(required) = schema.get("required").and_then(Value::as_array) else {
        return candidates;
    };
    for required_key in required {
        let Some(key) = required_key.as_str() else {
            continue;
        };
        let values = get_discriminator_values(option, key, work);
        if *work < 0 {
            return Vec::new();
        }
        if values.is_some() {
            candidates.push(key.to_string());
        }
    }
    candidates
}

/// Whether any value of one finite set can equal any value of the other
/// (`FiniteValuesOverlap`, `xgrammar.patch`).
fn finite_values_overlap(lhs: &[Value], rhs: &[Value], work: &mut i64) -> bool {
    lhs.iter().any(|lhs_value| {
        rhs.iter()
            .any(|rhs_value| json_values_may_overlap(lhs_value, rhs_value, work))
    })
}

/// Whether any value of a finite set matches any type of a type set
/// (`FiniteValuesOverlapTypeSet`, `xgrammar.patch`).
fn finite_values_overlap_type_set(values: &[Value], type_set: &BTreeSet<String>) -> bool {
    values
        .iter()
        .any(|value| type_set.iter().any(|kind| value_matches_type(value, kind)))
}

/// Whether two type sets can hold a value of one JSON type in common
/// (`TypeSetsOverlap`, `xgrammar.patch`): `integer` is inside
/// `number`, so those two cross.
fn type_sets_overlap(lhs: &BTreeSet<String>, rhs: &BTreeSet<String>) -> bool {
    lhs.iter().any(|lhs_type| {
        rhs.iter().any(|rhs_type| {
            lhs_type == rhs_type
                || matches!(
                    (lhs_type.as_str(), rhs_type.as_str()),
                    ("integer" | "number", "integer" | "number")
                )
        })
    })
}

/// Whether two JSON values can be the same value (`JSONValuesMayOverlap`,
/// `xgrammar.patch`): numbers compare by value whatever their
/// written form, arrays and objects recurse shape for shape, and the
/// remaining scalars overlap only with their own kind. A spent budget
/// answers overlap, the side the converter's exhausted budget takes.
fn json_values_may_overlap(lhs: &Value, rhs: &Value, work: &mut i64) -> bool {
    *work -= 1;
    if *work < 0 {
        return true;
    }
    if lhs.is_number() || rhs.is_number() {
        let (Some(lhs), Some(rhs)) = (lhs.as_number(), rhs.as_number()) else {
            return false;
        };
        return numbers_may_overlap(lhs, rhs);
    }
    if lhs.is_array() || rhs.is_array() {
        let (Some(lhs), Some(rhs)) = (lhs.as_array(), rhs.as_array()) else {
            return false;
        };
        if lhs.len() != rhs.len() {
            return false;
        }
        return lhs
            .iter()
            .zip(rhs.iter())
            .all(|(lhs, rhs)| json_values_may_overlap(lhs, rhs, work));
    }
    if lhs.is_object() || rhs.is_object() {
        let (Some(lhs), Some(rhs)) = (lhs.as_object(), rhs.as_object()) else {
            return false;
        };
        if lhs.len() != rhs.len() {
            return false;
        }
        return lhs.iter().all(|(key, lhs_value)| {
            rhs.get(key)
                .is_some_and(|rhs_value| json_values_may_overlap(lhs_value, rhs_value, work))
        });
    }
    match (lhs, rhs) {
        (Value::Null, Value::Null) => true,
        (Value::Bool(lhs), Value::Bool(rhs)) => lhs == rhs,
        (Value::String(lhs), Value::String(rhs)) => lhs == rhs,
        _ => false,
    }
}

/// How the converter compares two numbers (`JSONValuesMayOverlap`,
/// `xgrammar.patch`): two numbers its picojson stores as int64
/// compare exactly, and every other pair compares as doubles — `get<double>`
/// rewrites an int64 node in place, so a storage-tag test there would depend
/// on traversal order. `Number::as_i64` answers exactly the numbers picojson
/// stores as int64 and `as_f64` the double view of every other, so the two
/// sides see the same numbers.
fn numbers_may_overlap(lhs: &Number, rhs: &Number) -> bool {
    match (lhs.as_i64(), rhs.as_i64()) {
        (Some(lhs), Some(rhs)) => lhs == rhs,
        _ => lhs.as_f64() == rhs.as_f64(),
    }
}

/// Whether the converter's merge reads one keyword's value on two sides as
/// the same value (`SameJson`, which compares picojson's serialization):
/// numbers compare by value however they were written, and an object's keys
/// sort before they serialize, so their order does not reach the comparison
/// — both of which the values as the port holds them differ on. Two
/// concrete values that may be the same value are the same value, so the
/// port's own comparison answers it; the converter's has no work budget, and
/// a spent one answers "the same", the side that leaves the group to the
/// open-tools re-plan rather than fold on a guess.
fn same_keyword_value(seen: &Value, value: &Value) -> bool {
    let mut work = PROOF_WORK_BUDGET;
    json_values_may_overlap(seen, value, &mut work)
}

/// The int64 the converter's picojson reads `number` as, or `None` for the
/// doubles it keeps. The schema reaches the converter re-serialized through
/// picojson, whose serializer spells a finite integral double below 2^53 with
/// `%.f` — an integer token, which its parser then stores as int64 — so the
/// `1.0` and `1e2` the port holds as floats arrive as the int64 1 and 100,
/// and the port classifies a number by what it becomes there, not by how it
/// was written.
pub(super) fn number_as_picojson_i64(number: &Number) -> Option<i64> {
    if let Some(number) = number.as_i64() {
        return Some(number);
    }
    let number = number.as_f64()?;
    if number.is_finite() && number.fract() == 0.0 && number.abs() < (1u64 << 53) as f64 {
        return Some(number as i64);
    }
    None
}

/// Whether a JSON value counts as an integer (`IsIntegerValue`,
/// `xgrammar.patch`): a number the converter's picojson stores as
/// int64, or a double that is finite and whole.
fn is_integer_value(value: &Value) -> bool {
    let Some(number) = value.as_number() else {
        return false;
    };
    if number_as_picojson_i64(number).is_some() {
        return true;
    }
    number
        .as_f64()
        .is_some_and(|number| number.floor() == number)
}

/// Whether a JSON value matches one of the seven JSON types the converter
/// supports (`ValueMatchesType`, `xgrammar.patch`; the list is
/// `IsSupportedJSONType`).
fn value_matches_type(value: &Value, kind: &str) -> bool {
    match kind {
        "null" => value.is_null(),
        "boolean" => value.is_boolean(),
        "string" => value.is_string(),
        "integer" => is_integer_value(value),
        "number" => value.is_number(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        _ => false,
    }
}

/// The value set a `const` or `enum` pins a schema to (`TryGetFiniteValues`,
/// `xgrammar.patch`): `const` wins when both are written, an `enum`
/// must be a non-empty array, and anything else is not a finite set. The
/// schema's values are read owned or borrowed, so the group's reference
/// halves answer it as live schemas do.
fn try_get_finite_values<S: KeywordValues + ?Sized>(schema: &S) -> Option<Vec<Value>> {
    if let Some(value) = schema.keyword("const") {
        return Some(vec![value.clone()]);
    }
    let enum_values = schema.keyword("enum")?.as_array()?;
    if enum_values.is_empty() {
        return None;
    }
    Some(enum_values.to_vec())
}

/// A string's length the way `GenerateStringLengthBody` and JSON Schema count
/// it, in characters (`JSONStringLength`, `xgrammar.patch`).
fn json_string_length(text: &str) -> i64 {
    text.chars().count() as i64
}

/// Whether one value satisfies a keyword beside the `const`/`enum` that pins
/// it (`ValueSatisfiesKeyword`, `xgrammar.patch`): only `type`, the
/// string length bounds and `required` are checked, and any other keyword
/// reads as unmet — so a finite set beside a keyword the checker does not
/// know is never exact. A length bound a non-string cannot violate is met.
fn value_satisfies_keyword(key: &str, constraint: &Value, value: &Value, work: &mut i64) -> bool {
    match key {
        "type" => {
            let mut type_set = BTreeSet::new();
            if !normalize_type_set(constraint, &mut type_set) {
                return false;
            }
            type_set.iter().any(|kind| value_matches_type(value, kind))
        }
        "minLength" | "maxLength" => {
            let Some(bound) = constraint.as_number().and_then(number_as_picojson_i64) else {
                return false;
            };
            if bound < 0 {
                return false;
            }
            let Some(text) = value.as_str() else {
                return true;
            };
            let length = json_string_length(text);
            if key == "minLength" {
                length >= bound
            } else {
                length <= bound
            }
        }
        "required" => {
            let Some(required) = constraint.as_array() else {
                return false;
            };
            let members = value.as_object();
            let mut required_keys = BTreeSet::new();
            for required_key in required {
                *work -= 1;
                if *work < 0 {
                    return false;
                }
                let Some(name) = required_key.as_str() else {
                    return false;
                };
                if !required_keys.insert(name.to_string()) {
                    return false;
                }
                if let Some(members) = members
                    && !members.contains_key(name)
                {
                    return false;
                }
            }
            true
        }
        _ => false,
    }
}

/// Whether every value a `const`/`enum` pins satisfies the schema's other
/// keywords (`FiniteValuesAreExact`, `xgrammar.patch`): only then
/// does the grammar enforce exactly the value set, so only then may a proof
/// lean on it. The converter bounds this request-controlled quadratic check
/// to `1 << 16` steps of its own, apart from the document budget.
fn finite_values_are_exact(schema: &Map<String, Value>, values: &[Value]) -> bool {
    let finite_key = if schema.contains_key("const") {
        "const"
    } else {
        "enum"
    };
    let mut work: i64 = 1 << 16;
    for (key, constraint) in schema {
        if key == finite_key || is_no_constraint_keyword(key) {
            continue;
        }
        for value in values {
            work -= 1;
            if work < 0 {
                return false;
            }
            if !value_satisfies_keyword(key, constraint, value, &mut work) {
                return false;
            }
        }
    }
    true
}

/// Whether a schema carries an applicator keyword (`HasApplicatorKeyword`,
/// `xgrammar.patch`): `$ref`, `anyOf`, `allOf` and `oneOf` each
/// take the converter's dispatch ahead of `type`, so a branch carrying one
/// is not bounded by the type it declares.
fn has_applicator_keyword(schema: &Map<String, Value>) -> bool {
    schema.contains_key("$ref")
        || schema.contains_key("anyOf")
        || schema.contains_key("allOf")
        || schema.contains_key("oneOf")
}

/// Reads a `type` declaration into the set of JSON types it names
/// (`NormalizeTypeSet`, `xgrammar.patch`): every named type must be
/// one the converter supports, and a name written twice is malformed, so the
/// whole declaration is refused.
fn normalize_type_set(type_value: &Value, type_set: &mut BTreeSet<String>) -> bool {
    if let Some(kind) = type_value.as_str() {
        return is_supported_json_type(kind) && type_set.insert(kind.to_string());
    }
    let Some(types) = type_value.as_array() else {
        return false;
    };
    if types.is_empty() {
        return false;
    }
    for item in types {
        let Some(kind) = item.as_str() else {
            return false;
        };
        if !is_supported_json_type(kind) || !type_set.insert(kind.to_string()) {
            return false;
        }
    }
    true
}

/// The JSON types the converter supports (`IsSupportedJSONType`,
/// `xgrammar.patch`).
fn is_supported_json_type(kind: &str) -> bool {
    matches!(
        kind,
        "null" | "boolean" | "object" | "array" | "number" | "string" | "integer"
    )
}

/// The keywords that impose no constraint a value could violate
/// (`NoConstraintKeywords`, `xgrammar.patch`): annotations, plus
/// bookkeeping and keywords that only matter once referenced or paired. A
/// `const`/`enum` never disagrees with one of these, so exactness skips
/// them.
const NO_CONSTRAINT_KEYWORDS: [&str; 24] = [
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "readOnly",
    "writeOnly",
    "deprecated",
    "$id",
    "$schema",
    "$anchor",
    "$vocabulary",
    "$dynamicAnchor",
    "$recursiveAnchor",
    "enumDescriptions",
    "id",
    "$defs",
    "definitions",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "if",
    "then",
    "else",
];

fn is_no_constraint_keyword(key: &str) -> bool {
    NO_CONSTRAINT_KEYWORDS.contains(&key)
}

/// The unprovable-`oneOf` rename at one recorded node. The walk has already
/// made every keyword and `discriminator` drop, and every deeper candidate
/// has already been decided, so this reads exactly
/// the shape the fold would receive. The rename fires only when the compiler
/// would take it: the node must carry no sibling `anyOf` — the converter
/// dispatches `anyOf` ahead of `oneOf`, and one object cannot spell both
/// under a single key, so the rename would overwrite the sibling and
/// silently drop the constraint it spelled while reporting only `oneOf` —
/// the port's proof must refuse the declared branches as
/// non-provably-disjoint (a provable `oneOf` the converter lowers as an
/// `anyOf` already, so the schema compiles as declared and must not be
/// touched), the branches must not be closed objects that
/// [`normalize_closed_object_one_ofs`] lowers exactly, and the renamed form
/// must pass the simulation: the union
/// base-fold where no merge intervenes, and the merge and fold of every
/// `allOf` group the node flattens into. Anything else is left alone and
/// unreported, for the open-tools re-plan.
fn rename_unprovable_one_of(
    parameters: &mut Value,
    pointer: &[String],
    name: &str,
    tool: &str,
    dropped: &mut Vec<Located>,
    ref_members: &[(Vec<String>, Vec<String>)],
    work: &mut i64,
) {
    let Some(node) = resolve_walked(parameters, pointer) else {
        return;
    };
    let Some(object) = node.as_object() else {
        return;
    };
    if object.contains_key("anyOf") {
        return;
    }
    let Some(one_of) = object.get("oneOf") else {
        return;
    };
    if !one_of.is_array()
        || one_of_provably_disjoint(one_of, work)
        || closed_object_one_of_can_be_normalized(object, work)
    {
        return;
    }
    let deduplicated = if renamed_form_admits(object, parameters, pointer, ref_members) {
        None
    } else {
        // A group the node flattens into folds against keys the node itself
        // does not spell, so the repeat is dropped only where the node is
        // folded as spelled.
        if object.contains_key("allOf")
            || !enclosing_group_roots(parameters, pointer, ref_members).is_empty()
        {
            return;
        }
        let Some(candidate) = without_repeated_base_keys(object) else {
            return;
        };
        if !renamed_union_admits(&candidate) {
            return;
        }
        candidate.get("oneOf").cloned()
    };
    let Some(node) = resolve_walked_mut(parameters, pointer) else {
        return;
    };
    let Some(object) = node.as_object_mut() else {
        return;
    };
    let Some(declared) = object.remove("oneOf") else {
        return;
    };
    object.insert("anyOf".to_string(), deduplicated.unwrap_or(declared));
    let record = DroppedConstraint::new(
        DroppedConstraintSource::ToolParameters,
        tool.to_string(),
        name.to_string(),
        "oneOf",
        ONE_OF_RENAME_REASON,
    );
    dropped.push((pointer.to_vec(), record));
}

/// The rename's simulation of the converter's union base-fold (`ParseAnyOf`,
/// `xgrammar.patch`) where no merge intervenes — a node no `allOf`
/// group absorbs, the only shape the compiler folds as spelled. The base is
/// the node minus the `oneOf` being renamed minus the converter's
/// no-constraint keys — the rename never fires beside a sibling `anyOf`, so
/// what remains is exactly the half the fold would fold — folded into each
/// object branch. What it does not restate is the recursive parse of each
/// folded branch, the compiler's own step after the three checks below; a
/// shape that fails only there is left for the open-tools re-plan, unrenamed.
fn renamed_union_admits(node: &Map<String, Value>) -> bool {
    let Some(branches) = node.get("oneOf").and_then(Value::as_array) else {
        return false;
    };
    let base: BTreeMap<String, &Value> = node
        .iter()
        .filter(|(key, _)| key.as_str() != "oneOf" && !is_no_constraint_keyword(key))
        .map(|(key, value)| (key.clone(), value))
        .collect();
    union_admits(&base, branches)
}

/// The node with every object branch's copy of a base keyword removed
/// where the branch spells the identical value, or `None` when no branch
/// repeats one. The base fold writes the base's value into the branch, so
/// the folded branch is the same either way; only the converter's
/// both-sides refusal tells the two spellings apart. A value that differs
/// in spelling alone (`1` against `1.0`) is not identical here and stays.
/// A branch whose declared form fails the flatten's boundary check keeps
/// its repeat: `additionalProperties` and its kin read the keys beside them,
/// so a branch closing over names the base does not list would otherwise
/// widen past the rename's own exactly-one to at-least-one.
fn without_repeated_base_keys(node: &Map<String, Value>) -> Option<Map<String, Value>> {
    let branches = node.get("oneOf")?.as_array()?;
    let base: BTreeMap<String, &Value> = node
        .iter()
        .filter(|(key, _)| key.as_str() != "oneOf" && !is_no_constraint_keyword(key))
        .map(|(key, value)| (key.clone(), value))
        .collect();
    let repeats = |key: &str, value: &Value| {
        key != "oneOf" && !is_no_constraint_keyword(key) && node.get(key) == Some(value)
    };
    let mut changed = false;
    let mut deduplicated = Vec::with_capacity(branches.len());
    for branch in branches {
        let Value::Object(object) = branch else {
            deduplicated.push(branch.clone());
            continue;
        };
        if !object.iter().any(|(key, value)| repeats(key, value)) {
            deduplicated.push(branch.clone());
            continue;
        }
        let declared: BTreeMap<String, &Value> = object
            .iter()
            .map(|(key, value)| (key.clone(), value))
            .collect();
        if !flatten_preserves_boundaries([&base, &declared]) {
            return None;
        }
        changed = true;
        let kept: Map<String, Value> = object
            .iter()
            .filter(|(key, value)| !repeats(key, value))
            .map(|(key, value)| (key.clone(), value.clone()))
            .collect();
        deduplicated.push(Value::Object(kept));
    }
    if !changed {
        return None;
    }
    let mut node = node.clone();
    node.insert("oneOf".to_string(), Value::Array(deduplicated));
    Some(node)
}

/// The fold's own decisions, on one base and the renamed union's branches:
/// a false branch drops out, a boolean branch cannot carry a base, a
/// non-schema branch is refused, and a union whose every branch dropped has
/// nothing left to satisfy.
fn union_admits(base: &BTreeMap<String, &Value>, branches: &[Value]) -> bool {
    let mut satisfiable = false;
    for branch in branches {
        match branch {
            Value::Bool(false) => continue,
            Value::Bool(true) => {
                if !base.is_empty() {
                    return false;
                }
                satisfiable = true;
            }
            Value::Object(branch_object) => {
                if !base.is_empty() && !folded_branch_admits(base, branch_object) {
                    return false;
                }
                satisfiable = true;
            }
            _ => return false,
        }
    }
    satisfiable
}

/// The three checks `ParseAnyOf` runs on one folded branch
/// (`xgrammar.patch`): flattening the base into the branch must
/// keep each side's closedness honest, no key may be set on both sides, and
/// an exclusive keyword — `$ref`, `const`, `enum`, which the converter's
/// dispatch takes ahead of every sibling — must meet no other side's
/// constraint. The base is already the post-drop node, and the branch is the
/// post-drop branch, so both are what the compiler would read.
fn folded_branch_admits(base: &BTreeMap<String, &Value>, branch: &Map<String, Value>) -> bool {
    let branch: BTreeMap<String, &Value> = branch
        .iter()
        .map(|(key, value)| (key.clone(), value))
        .collect();
    if !flatten_preserves_boundaries([base, &branch]) {
        return false;
    }
    if base.keys().any(|key| branch.contains_key(key)) {
        return false;
    }
    for exclusive in ["$ref", "const", "enum"] {
        let owner_is_branch = branch.contains_key(exclusive);
        if !owner_is_branch && !base.contains_key(exclusive) {
            continue;
        }
        let other = if owner_is_branch { base } else { &branch };
        if other.keys().any(|key| !is_no_constraint_keyword(key)) {
            return false;
        }
    }
    true
}

/// `CheckFlattenPreservesBoundaries` (`xgrammar.patch`) over the
/// two sides a union folds together: a side that closes its object must
/// still list every name the other side declares, a side that closes its
/// array must still list every `prefixItems` the other side sets, and a
/// restricting `unevaluatedProperties` cannot be flattened under at all.
fn flatten_preserves_boundaries(contributors: [&BTreeMap<String, &Value>; 2]) -> bool {
    let mut object_closed = [false, false];
    let mut array_closed = [false, false];
    let mut any_object_closed = false;
    let mut pattern_properties = 0;
    let mut prefix_items = 0;
    for (index, contributor) in contributors.iter().enumerate() {
        if contributor
            .get("additionalProperties")
            .is_some_and(|value| !subschema_is_no_op(value))
        {
            object_closed[index] = true;
            any_object_closed = true;
        }
        for keyword in ["items", "additionalItems", "unevaluatedItems"] {
            if contributor
                .get(keyword)
                .is_some_and(|value| !subschema_is_no_op(value))
            {
                array_closed[index] = true;
            }
        }
        pattern_properties += usize::from(contributor.contains_key("patternProperties"));
        prefix_items += usize::from(contributor.contains_key("prefixItems"));
    }
    let mut declared = [BTreeSet::new(), BTreeSet::new()];
    let mut all_names = Vec::new();
    if any_object_closed {
        let mut seen = BTreeSet::new();
        for (index, contributor) in contributors.iter().enumerate() {
            for name in declared_property_names(*contributor) {
                declared[index].insert(name.clone());
                if seen.insert(name.clone()) {
                    all_names.push(name);
                }
            }
        }
    }
    for (index, contributor) in contributors.iter().enumerate() {
        if contributor
            .get("unevaluatedProperties")
            .is_some_and(|value| !subschema_is_no_op(value))
        {
            return false;
        }
        if object_closed[index] {
            if pattern_properties > usize::from(contributor.contains_key("patternProperties")) {
                return false;
            }
            if all_names.iter().any(|name| !declared[index].contains(name)) {
                return false;
            }
        }
        if array_closed[index]
            && prefix_items > usize::from(contributor.contains_key("prefixItems"))
        {
            return false;
        }
    }
    true
}

/// A schema's keyword values, wherever the schema sits: a live branch
/// object the converter would parse, or one of the flatten group's borrowed
/// halves. The group's halves hold references, so the checks below read
/// what the collect gathered without copying it.
trait KeywordValues {
    fn keyword(&self, name: &str) -> Option<&Value>;
}

impl KeywordValues for Map<String, Value> {
    fn keyword(&self, name: &str) -> Option<&Value> {
        self.get(name)
    }
}

impl KeywordValues for BTreeMap<String, &Value> {
    fn keyword(&self, name: &str) -> Option<&Value> {
        self.get(name).copied()
    }
}

/// Every property name the schema can put in scope
/// (`DeclaredPropertyNames`, `xgrammar.patch`): its own
/// `properties`, and anything its applicators declare, since a flattened
/// applicator names a property just as a sibling `properties` does. A `$ref`
/// is not seen through, matching the converter. The schema's values are
/// read wherever they sit, owned or borrowed, so the group's reference
/// halves answer it as the live branch objects do.
fn declared_property_names<S: KeywordValues + ?Sized>(schema: &S) -> Vec<String> {
    let mut names = Vec::new();
    if let Some(properties) = schema.keyword("properties").and_then(Value::as_object) {
        names.extend(properties.keys().cloned());
    }
    for applicator in ["anyOf", "oneOf", "allOf"] {
        let Some(branches) = schema.keyword(applicator).and_then(Value::as_array) else {
            continue;
        };
        for branch in branches {
            let Some(branch) = branch.as_object() else {
                continue;
            };
            names.extend(declared_property_names(branch));
        }
    }
    names
}

/// `SubschemaIsNoOp` (`xgrammar.patch`): a boolean is its own
/// truth, and an object imposes nothing when no paired conditional sits on
/// it and every key it holds is no-constraint.
fn subschema_is_no_op(value: &Value) -> bool {
    match value {
        Value::Bool(truth) => *truth,
        Value::Object(object) => {
            if object.contains_key("if")
                && (object.contains_key("then") || object.contains_key("else"))
            {
                return false;
            }
            object.keys().all(|key| is_no_constraint_keyword(key))
        }
        _ => false,
    }
}

/// The most bare-local-`$ref` members one `allOf` flatten inlines
/// (`kMaxAllOfRefInlines`, `xgrammar.patch`): a set that doubled per
/// level would grow with depth without it.
const MAX_ALLOF_REF_INLINES: usize = 64;

/// The keywords that are pure annotation (`AnnotationKeywords`,
/// `xgrammar.patch`): the share of the no-constraint set that two
/// `allOf` members may disagree about without disagreeing about anything an
/// instance can violate.
const ANNOTATION_KEYWORDS: [&str; 16] = [
    "title",
    "description",
    "default",
    "examples",
    "$comment",
    "readOnly",
    "writeOnly",
    "deprecated",
    "$id",
    "$schema",
    "$anchor",
    "$vocabulary",
    "$dynamicAnchor",
    "$recursiveAnchor",
    "enumDescriptions",
    "id",
];

fn is_annotation_keyword(key: &str) -> bool {
    ANNOTATION_KEYWORDS.contains(&key)
}

/// `IsLocalPointerUri` (`xgrammar.patch`): `#`, or a JSON-pointer
/// fragment after it. A malformed percent escape is still a local reference —
/// the converter refuses it as the bad escape it is rather than reading it as
/// a foreign URI.
fn is_local_pointer_uri(reference: &str) -> bool {
    let Some(fragment) = reference.strip_prefix('#') else {
        return false;
    };
    match percent_decoded(fragment) {
        None => true,
        Some(decoded) => decoded.is_empty() || decoded.starts_with('/'),
    }
}

/// `IsBareLocalRef` (`xgrammar.patch`): a member carrying nothing
/// but a local `$ref` — annotations and a definitions container beside it at
/// most — means exactly its target on every draft, so the flatten inlines
/// the target; a `$ref` beside a real constraint does not, and the flatten
/// refuses rather than pick a draft's reading.
fn bare_local_ref(schema: &Map<String, Value>) -> Option<&str> {
    let reference = schema.get("$ref").and_then(Value::as_str)?;
    if !is_local_pointer_uri(reference) {
        return None;
    }
    for key in schema.keys() {
        if key == "$ref" || key == "$defs" || key == "definitions" {
            continue;
        }
        if !is_annotation_keyword(key) {
            return None;
        }
    }
    Some(reference)
}

/// The rename's simulation of the renamed form, everywhere the compiler
/// would read it. A node no `allOf` group absorbs is folded as spelled,
/// so the union base-fold must admit there. A node a group absorbs is
/// never parsed as
/// spelled — `Parse` merges its `allOf` first and re-parses the merged
/// result, whose `anyOf` dispatch folds each branch against every other key
/// the group holds — so every group the node flattens into must admit with
/// the rename in place: its own when it carries an `allOf`, every enclosing
/// chain's root, and every group a bare local `$ref` member inlines it into.
/// A group the converter's own collect refuses refuses both spellings the
/// same way, so the rename has nothing to offer it either and the check
/// refuses too.
fn renamed_form_admits(
    node: &Map<String, Value>,
    root: &Value,
    pointer: &[String],
    ref_members: &[(Vec<String>, Vec<String>)],
) -> bool {
    if !node.contains_key("allOf") && !renamed_union_admits(node) {
        return false;
    }
    let mut groups = enclosing_group_roots(root, pointer, ref_members);
    if node.contains_key("allOf") {
        groups.insert(pointer.to_vec());
    }
    groups
        .iter()
        .all(|group| merged_group_admits(node, root, group, pointer))
}

/// The root pointers of every `allOf` group the node at `pointer` flattens
/// into without being the group's own root: an enclosing chain — a member,
/// a member's member, and so on, is a contributor of each root the chain
/// runs through — and every group a member inlines the node into as its
/// bare local `$ref` target, at any depth of chain and inline. The walk
/// recorded each such member before any drop reshaped the tree, so both it
/// and its `$ref` are re-read here: a fold or a drop may have taken either
/// away since.
fn enclosing_group_roots(
    root: &Value,
    pointer: &[String],
    ref_members: &[(Vec<String>, Vec<String>)],
) -> BTreeSet<Vec<String>> {
    let mut roots = BTreeSet::new();
    let mut seen = BTreeSet::new();
    let mut frontier = vec![pointer.to_vec()];
    while let Some(position) = frontier.pop() {
        if !seen.insert(position.clone()) {
            continue;
        }
        // An enclosing `allOf` chain: every prefix the chain runs through
        // is a group root, and the prefix may itself be a `$ref` target a
        // further group inlines.
        let mut end = position.len();
        while end >= 2 && position[end - 2] == "allOf" && position[end - 1].parse::<usize>().is_ok()
        {
            end -= 2;
            let prefix = position[..end].to_vec();
            frontier.push(prefix.clone());
            roots.insert(prefix);
        }
        for (target, member) in ref_members {
            if target != &position {
                continue;
            }
            let Some(Value::Object(object)) = resolve_walked(root, member) else {
                continue;
            };
            if bare_local_ref(object).is_some() {
                frontier.push(member.clone());
            }
        }
    }
    roots
}

/// One `allOf` group the renamed node flattens into, simulated with the
/// rename in place. The collect must succeed, no two contributors may
/// carry `anyOf`s the merge cannot intersect — `IntersectKeyword`
/// (`xgrammar.patch`) has no case for a union, so two different
/// `anyOf`s refuse the renamed form with `allOf members set conflicting
/// "anyOf"` — and the union base-fold must admit on the merged keys, where
/// a branch key the merged base also spells refuses with `anyOf branch and
/// base schema both set "..."`. The merged base takes the first value a key
/// reaches, where the converter's merge intersects: the both-set keys this
/// guards do not depend on the value, and a group whose merge refuses over
/// a value refuses both spellings the same way, so it is the open-tools
/// re-plan's to serve either way.
fn merged_group_admits(
    node: &Map<String, Value>,
    root: &Value,
    group_pointer: &[String],
    pointer: &[String],
) -> bool {
    let Some(schema) = resolve_walked(root, group_pointer).and_then(Value::as_object) else {
        return true;
    };
    let mut group = AllOfGroup {
        root,
        ref_path: Vec::new(),
        inlines_left: MAX_ALLOF_REF_INLINES,
        rename: Some(pointer),
        any_ofs: Vec::new(),
        contributors: Vec::new(),
    };
    if !group.collect(schema, group_pointer) {
        return false;
    }
    // The renamed node's half is among the contributors, so its union is
    // among these; a group that does not reach the node has nothing the
    // rename could change.
    let [first, rest @ ..] = &group.any_ofs[..] else {
        return true;
    };
    if rest.iter().any(|any_of| any_of != first) {
        return false;
    }
    let mut merged: BTreeMap<String, &Value> = BTreeMap::new();
    for contributor in &group.contributors {
        for (key, value) in contributor {
            if !merged.contains_key(key) {
                merged.insert(key.clone(), *value);
            }
        }
    }
    merged.remove("anyOf");
    let base: BTreeMap<String, &Value> = merged
        .into_iter()
        .filter(|(key, _)| !is_no_constraint_keyword(key))
        .collect();
    let Some(branches) = node.get("oneOf").and_then(Value::as_array) else {
        return false;
    };
    union_admits(&base, branches)
}

/// One node's `allOf` flatten group, collected the way `MergeAllOf` collects
/// it (`AllOfFlattener::Collect`, `xgrammar.patch`): each level's
/// own keywords, then each member's own, with a bare local `$ref` member
/// replaced by its target. `any_ofs` holds every contributor's `anyOf` — the
/// one key an unprovable-`oneOf` rename can add to a group — `contributors`
/// each side's own half by reference, the half a merged key came from, which
/// is what the fold reads; both sides only read the halves, so the collect
/// copies no schema it collected. `collect` answers false everywhere the
/// converter's own collect refuses.
struct AllOfGroup<'a> {
    root: &'a Value,
    /// The `$ref`s on the current inline path, so a cycle is a refusal, not
    /// a runaway walk.
    ref_path: Vec<String>,
    inlines_left: usize,
    /// The position the rename would rewrite, when the collect simulates a
    /// rename: the half that sits there spells its union under the `anyOf`
    /// the rename gives it. `None` when no rename is in play, the `allOf`
    /// fold's collect.
    rename: Option<&'a [String]>,
    any_ofs: Vec<&'a Value>,
    contributors: Vec<BTreeMap<String, &'a Value>>,
}

impl<'a> AllOfGroup<'a> {
    /// One collect level, at `pointer` — the position the schema sits at,
    /// named the way the walk names positions, so the rewrite is found by
    /// position wherever the flatten reaches it.
    fn collect(&mut self, schema: &'a Map<String, Value>, pointer: &[String]) -> bool {
        // The own half is the schema without its `allOf`; a no-op half is not
        // a contributor. A half holding a union never is a no-op, so the
        // rename always reaches the merge.
        let constrains = schema
            .keys()
            .any(|key| key != "allOf" && !is_no_constraint_keyword(key))
            || (schema.contains_key("if")
                && (schema.contains_key("then") || schema.contains_key("else")));
        if constrains {
            let mut own: BTreeMap<String, &'a Value> = schema
                .iter()
                .filter(|(key, _)| key.as_str() != "allOf")
                .map(|(key, value)| (key.clone(), value))
                .collect();
            // The rewritten half spells its union the way the rename leaves
            // it, so the merged keys and the collision check read the
            // renamed spelling.
            if self.rename == Some(pointer)
                && let Some(branches) = own.remove("oneOf")
            {
                own.insert("anyOf".to_string(), branches);
            }
            if let Some(any_of) = own.get("anyOf") {
                self.any_ofs.push(*any_of);
            }
            self.contributors.push(own);
        }
        let Some(members) = schema.get("allOf") else {
            return true;
        };
        let Some(members) = members.as_array() else {
            return false; // "allOf must be an array"
        };
        let mut member_pointer = pointer.to_vec();
        member_pointer.push("allOf".to_string());
        for (index, member) in members.iter().enumerate() {
            let Value::Object(object) = member else {
                // A `true` member conjoins nothing, and the converter's
                // flatten continues past it; everything else is refused, a
                // false schema first of all.
                if !matches!(member, Value::Bool(true)) {
                    return false;
                }
                continue;
            };
            if object.get("$id").is_some_and(|id| !id.is_string()) {
                return false; // "\"$id\" must be a string"
            }
            if subschema_is_no_op(member) {
                continue;
            }
            if let Some(reference) = bare_local_ref(object) {
                if self.ref_path.iter().any(|seen| seen == reference) {
                    return false; // "reaches itself, so the flatten does not terminate"
                }
                if self.inlines_left == 0 {
                    return false; // "reaches too many $ref members to flatten"
                }
                let Some(target_pointer) = local_pointer(reference) else {
                    return false; // a malformed escape or token the converter refuses
                };
                match resolve(self.root, &target_pointer) {
                    Some(Value::Bool(true)) => continue,
                    Some(Value::Bool(false)) => return false, // "accepts no value"
                    Some(Value::Object(target)) => {
                        self.inlines_left -= 1;
                        self.ref_path.push(reference.to_string());
                        let collected = self.collect(target, &target_pointer);
                        self.ref_path.pop();
                        if !collected {
                            return false;
                        }
                        continue;
                    }
                    // An unresolvable pointer leaves the member itself in
                    // place, for the dispatch-exclusive check to judge.
                    _ => {}
                }
            }
            member_pointer.push(index.to_string());
            let collected = self.collect(object, &member_pointer);
            member_pointer.pop();
            if !collected {
                return false;
            }
        }
        true
    }
}

/// The `allOf` fold at one recorded node. The walk has already made every
/// keyword and `discriminator` drop, so the node's own half reads exactly
/// the shape the compiler would; the
/// members come from the candidate's snapshot, as declared, because the
/// fold replaces them wholesale and must judge what they declared — the
/// keyword drops inside them describe subtrees the fold is about to delete.
/// The trigger mirrors `CheckExclusiveKeywordsUnmixed` over the `MergeAllOf`
/// flatten (`xgrammar.patch`): the sides put
/// `enum`/`const` on one side and a constraint keyword on another, which
/// the merge refuses as declared. The fold replaces the `allOf` and every
/// constraint sibling — the filter has already absorbed each — with the
/// `enum` of the values that survive, plus the `type` the survivors share;
/// annotations and `$defs`/`definitions`, which the converter counts as no
/// constraint, stay. A filter that keeps no value describes a schema
/// nothing satisfies, so the node is left exactly as it was, unreported,
/// for the passes below.
fn fold_all_of_enum(
    parameters: &mut Value,
    pointer: &[String],
    name: &str,
    tool: &str,
    declared_members: &Value,
    dropped: &mut Vec<Located>,
) {
    let Some(node) = resolve_walked(parameters, pointer) else {
        return;
    };
    let Some(object) = node.as_object() else {
        return;
    };
    let Some(fold) = folded_enum(object, pointer, parameters, declared_members) else {
        return;
    };
    let Some(node) = resolve_walked_mut(parameters, pointer) else {
        return;
    };
    let Some(object) = node.as_object_mut() else {
        return;
    };
    object.remove("allOf");
    object.retain(|key, _| is_no_constraint_keyword(key));
    object.insert("enum".into(), Value::Array(fold.values));
    if let Some(kind) = fold.kind {
        object.insert("type".into(), Value::String(kind.into()));
    }
    // The reports inside the folded node described keywords in members the
    // fold just replaced, judged as declared at that — so nothing the
    // payload still carries is left for them to explain.
    forget_reports_below(dropped, pointer);
    let record = DroppedConstraint::new(
        DroppedConstraintSource::ToolParameters,
        tool.to_string(),
        name.to_string(),
        "allOf",
        ALL_OF_FOLD_REASON,
    );
    dropped.push((pointer.to_vec(), record));
}

/// The fold to make at one node: which values survive the other
/// sides, and the JSON type they share.
struct AllOfFold {
    values: Vec<Value>,
    kind: Option<&'static str>,
}

/// Whether and how `node`'s `allOf` folds. The trigger restates the
/// converter's own refusal — `CheckExclusiveKeywordsUnmixed` over the
/// `MergeAllOf` flatten — over the group's sides: one carrying `enum` or
/// `const` beside a constraint key another side owns, where ownership is
/// the merge's, so a key whose value is identical on two sides keeps its
/// first owner and only a key another side spells first or differently
/// mixes, and the key the values come from never does. A repeat the merge
/// would dominate — a looser bound beside the tighter value the merged key
/// already holds — mixes here where the merge keeps the owner, so the fold
/// may fire on a group the merge takes as declared; the filter still judges
/// every side, so the cost is a report, not a reading. A side the flatten
/// left holding its `$ref` declines the whole fold: its siblings are what
/// the drafts read differently — draft 7 ignores them, 2019-09 conjoins
/// them — and the converter refuses the member rather than pick a reading,
/// so the group is left to the open-tools re-plan. The values are the
/// first `enum`/`const` side's — the root's or a member's half, whichever
/// the merge reaches first — and every other side is judged whole against
/// them, which is the exact intersection; at least one value must survive
/// it. Two sides spelling the same `enum`/`const` key with nothing else
/// mixing are the converter's own to judge: the same values and it takes
/// the schema as declared, different ones it refuses as conflicting, and
/// neither is this rule's fold to make.
///
/// The members are `declared_members`, the candidate's snapshot: the fold
/// deletes them wholesale, so a keyword dropped inside one is judged
/// where it sat. The node's own half is the live node's — its drops
/// reported at the node itself stay in the report, explaining what they
/// widened — and a bare local `$ref` member still inlines its target from
/// `root` as the converter merges it.
fn folded_enum(
    node: &Map<String, Value>,
    pointer: &[String],
    root: &Value,
    declared_members: &Value,
) -> Option<AllOfFold> {
    let mut judged = node.clone();
    judged.insert("allOf".into(), declared_members.clone());
    let mut group = AllOfGroup {
        root,
        ref_path: Vec::new(),
        inlines_left: MAX_ALLOF_REF_INLINES,
        rename: None,
        any_ofs: Vec::new(),
        contributors: Vec::new(),
    };
    if !group.collect(&judged, pointer) {
        return None;
    }
    let sides = &group.contributors;
    if sides.iter().any(|side| side.contains_key("$ref")) {
        return None;
    }
    let enum_side = sides
        .iter()
        .position(|side| side.contains_key("enum") || side.contains_key("const"))?;
    // The exclusive the values answer to: `const` wins when a side spells
    // both, the way [`try_get_finite_values`] reads it, and the check never
    // compares it against itself.
    let exclusive = if sides[enum_side].contains_key("const") {
        "const"
    } else {
        "enum"
    };
    let mixes = sides.iter().enumerate().any(|(index, side)| {
        index != enum_side
            && side.iter().any(|(key, value)| {
                key != exclusive
                    && !is_no_constraint_keyword(key)
                    && !sides[..index].iter().any(|earlier| {
                        earlier
                            .get(key)
                            .is_some_and(|seen| same_keyword_value(seen, value))
                    })
            })
    });
    if !mixes {
        return None;
    }
    let values = try_get_finite_values(&sides[enum_side])?;
    // Every side judges the values whole — the other members, and the node's
    // own constraint siblings with them — except the side that gives the
    // values, which contributes its own siblings instead: the fold deletes
    // those with the `allOf`, so a value they rule out must not survive them.
    // The validator reads owned schemas, so these halves are copied out;
    // only the sides that reach the filter are.
    let mut against: Vec<Value> = Vec::with_capacity(sides.len());
    for (index, side) in sides.iter().enumerate() {
        let half: Map<String, Value> = if index == enum_side {
            side.iter()
                .filter(|(key, _)| key.as_str() != "enum" && key.as_str() != "const")
                .map(|(key, value)| (key.clone(), (**value).clone()))
                .collect()
        } else {
            side.iter()
                .map(|(key, value)| (key.clone(), (**value).clone()))
                .collect()
        };
        against.push(Value::Object(half));
    }
    let values: Vec<Value> = values
        .into_iter()
        .filter(|value| {
            against
                .iter()
                .all(|side| validate::validate(side, value) != validate::Verdict::Invalid)
        })
        .collect();
    if values.is_empty() {
        return None;
    }
    Some(AllOfFold {
        kind: shared_type(&values),
        values,
    })
}

/// The one JSON type every value shares, matching a value the way the
/// converter matches one (`ValueMatchesType`, `xgrammar.patch`):
/// `integer` ahead of `number`, so a whole-number `enum` carries the narrower
/// name — the one name every value satisfies, which is the one beside them
/// the compiler accepts.
fn shared_type(values: &[Value]) -> Option<&'static str> {
    [
        "boolean", "null", "string", "object", "array", "integer", "number",
    ]
    .into_iter()
    .find(|kind| values.iter().all(|value| value_matches_type(value, kind)))
}

/// One sibling fold the walk decided: where, under which report name, the
/// finite keyword it replaces, and the fold with whether it is exact.
struct SiblingFold {
    pointer: Vec<String>,
    name: String,
    keyword: &'static str,
    fold: AllOfFold,
    exact: bool,
}

/// The sibling fold at one recorded node, where the converter's dispatch
/// refuses an `enum`/`const` beside its siblings.
///
/// When the validator rules out every value, only the `enum`/`const` goes:
/// the siblings, the subtree and the reports below it stay, and the drop is
/// always reported.
///
/// Otherwise the node becomes the `enum` of the values the validator does
/// not rule out, plus the `type` those share, keeping only the keys the
/// converter counts as no constraint. The walk judged the node before
/// anything below it was dropped or folded, so the reports below it describe
/// subtrees the verdict already read as declared, and they go; the fold
/// itself is reported only when a kept value was undecidable, since a decided
/// sibling narrows the values exactly, unless `report_exact`: a report-only
/// pass leaves the declared pair in place.
fn fold_finite_siblings(
    parameters: &mut Value,
    sibling_fold: SiblingFold,
    tool: &str,
    report_exact: bool,
    dropped: &mut Vec<Located>,
) {
    let SiblingFold {
        pointer,
        name,
        keyword,
        fold,
        exact,
    } = sibling_fold;
    let Some(object) = resolve_walked_mut(parameters, &pointer).and_then(Value::as_object_mut)
    else {
        return;
    };
    let reason = if fold.values.is_empty() {
        // The siblings and the subtree below them stay, so do their reports.
        object.remove("enum");
        object.remove("const");
        UNSATISFIABLE_FINITE_REASON
    } else {
        object.retain(|key, _| is_no_constraint_keyword(key));
        object.insert("enum".into(), Value::Array(fold.values));
        if let Some(kind) = fold.kind {
            object.insert("type".into(), Value::String(kind.into()));
        }
        forget_reports_below(dropped, &pointer);
        FINITE_SIBLING_FOLD_REASON
    };
    if !exact || report_exact {
        let record = DroppedConstraint::new(
            DroppedConstraintSource::ToolParameters,
            tool.to_string(),
            name,
            keyword,
            reason,
        );
        dropped.push((pointer, record));
    }
}

/// Whether and how a node's finite set folds, and whether the fold is exact.
/// The trigger restates the converter's dispatch check (`Parse`,
/// `xgrammar.patch`): `const`/`enum` refuses every sibling but a `type`
/// the values already meet, which `finite_values_are_exact` answers, and a
/// node spelling `$ref` is the converter's to refuse whatever the drafts
/// read. The values are judged against every constraint sibling at once,
/// the other finite keyword among them when a node spells both. A fold with
/// no values means none meets the siblings: the caller drops the finite
/// keyword and keeps the rest of the node.
fn finite_sibling_fold(node: &Map<String, Value>) -> Option<(AllOfFold, bool)> {
    if node.contains_key("$ref") || node.contains_key("allOf") {
        return None;
    }
    let values = try_get_finite_values(node)?;
    if finite_values_are_exact(node, &values) {
        return None;
    }
    let exclusive = if node.contains_key("const") {
        "const"
    } else {
        "enum"
    };
    let siblings: Map<String, Value> = node
        .iter()
        .filter(|(key, _)| key.as_str() != exclusive && !is_no_constraint_keyword(key))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    let siblings = Value::Object(siblings);
    let mut exact = true;
    let values: Vec<Value> = values
        .into_iter()
        .filter(|value| match validate::validate(&siblings, value) {
            validate::Verdict::Valid => true,
            validate::Verdict::Invalid => false,
            validate::Verdict::Undecidable => {
                exact = false;
                true
            }
        })
        .collect();
    // No value meets the siblings, so the fold drops the finite set and the
    // drop always widens.
    if values.is_empty() {
        return Some((AllOfFold { values, kind: None }, false));
    }
    Some((
        AllOfFold {
            kind: shared_type(&values),
            values,
        },
        exact,
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn one_of(branches: &[Value]) -> Map<String, Value> {
        json!({"oneOf": branches}).as_object().unwrap().clone()
    }

    #[test]
    fn closed_object_oneof_capability_refuses_paired_conditionals() {
        let peer = json!({"type":"object", "properties":{"a":{"type":"integer"}}, "additionalProperties":false});
        for conditional in [
            json!({"if":true, "then":false}),
            json!({"if":false, "else":false}),
            json!({"if":true, "then":false, "else":false}),
        ] {
            let mut arm = json!({"type":"object", "properties":{}, "additionalProperties":false});
            arm.as_object_mut()
                .unwrap()
                .extend(conditional.as_object().unwrap().clone());
            assert!(!closed_object_one_of_can_be_normalized(
                &one_of(&[arm, peer.clone()]),
                &mut 1000
            ));
        }
        for (key, value) in [("if", true), ("then", false), ("else", false)] {
            let mut arm = json!({"type":"object", "properties":{}, "additionalProperties":false});
            arm[key] = json!(value);
            assert!(closed_object_one_of_can_be_normalized(
                &one_of(&[arm, peer.clone()]),
                &mut 1000
            ));
        }
        assert!(!closed_object_one_of_can_be_normalized(
            &one_of(&[peer]),
            &mut 0
        ));
    }

    /// The node's own bounds are read as the branches' are: one the converter
    /// cannot read leaves the `oneOf` to its refusal.
    #[test]
    fn closed_object_oneof_capability_reads_the_node_bounds() {
        let arms = [
            json!({"type":"object", "properties":{"a":{"type":"integer"}}, "additionalProperties":false}),
            json!({"type":"object", "properties":{"b":{"type":"integer"}}, "additionalProperties":false}),
        ];
        for (bound, value, normalizes) in [
            ("minProperties", json!(1), true),
            ("maxProperties", json!(0), true),
            ("minProperties", json!(-1), false),
            ("minProperties", json!(1.5), false),
            ("maxProperties", json!(4_294_967_296u64), false),
            ("maxProperties", json!("2"), false),
        ] {
            let mut node = one_of(&arms);
            node.insert(bound.to_string(), value.clone());
            assert_eq!(
                closed_object_one_of_can_be_normalized(&node, &mut 1000),
                normalizes,
                "{bound}: {value}"
            );
        }
    }

    fn sibling_fold(node: &Value) -> Option<(Vec<Value>, Option<&'static str>, bool)> {
        finite_sibling_fold(node.as_object().unwrap())
            .map(|(fold, exact)| (fold.values, fold.kind, exact))
    }

    /// The trigger is the converter's: a `type` every value meets, or only
    /// annotations, leave the node alone, and so do a `$ref` and an `allOf`,
    /// which are other rules' to judge.
    #[test]
    fn the_sibling_fold_fires_only_where_the_dispatch_refuses() {
        for kept in [
            json!({"type":"string", "enum":["a"], "description":"d", "$defs":{}}),
            json!({"enum":["a", 1]}),
            json!({"const":"a", "type":["string", "null"]}),
            json!({"enum":["a"], "pattern":"a", "$ref":"#/$defs/x"}),
            json!({"enum":["a"], "pattern":"a", "allOf":[{}]}),
            json!({"enum":[], "pattern":"a"}),
        ] {
            assert_eq!(sibling_fold(&kept), None, "{kept}");
        }
    }

    /// Decided siblings filter the values exactly; an undecidable one keeps
    /// every value it cannot judge and marks the fold inexact; a filter that
    /// keeps nothing is an inexact fold with no values.
    #[test]
    fn the_sibling_fold_filters_through_the_validator() {
        assert_eq!(
            sibling_fold(&json!({"type":"string", "enum":["ab", "abcd"], "maxLength":3})),
            Some((vec![json!("ab")], Some("string"), true))
        );
        assert_eq!(
            sibling_fold(&json!({"enum":["ab", 2], "pattern":"^a", "title":"t"})),
            Some((vec![json!("ab"), json!(2)], None, false))
        );
        assert_eq!(
            sibling_fold(&json!({"enum":["x"], "extend:descriptions":{"x":"y"}})),
            Some((vec![json!("x")], Some("string"), false))
        );
        assert_eq!(
            sibling_fold(&json!({"const":"a", "enum":["a", "b"]})),
            Some((vec![json!("a")], Some("string"), true))
        );
        assert_eq!(
            sibling_fold(&json!({"type":"string", "enum":["ab"], "minLength":3})),
            Some((vec![], None, false))
        );
    }

    fn after_drop(node: Value, property_names: bool) -> (Value, Vec<&'static str>) {
        let mut object = node.as_object().unwrap().clone();
        let dropped = drop_refused(&mut object, property_names);
        (
            Value::Object(object),
            dropped.into_iter().map(|(keyword, _)| keyword).collect(),
        )
    }

    /// An integer bound goes when `ParseInteger` cannot hold it as a whole
    /// 64-bit value: a fraction, a value past the range, or a double at its
    /// end. One it holds, and any bound on a non-integer node, stays.
    #[test]
    fn an_integer_bound_the_converter_cannot_hold_drops() {
        assert_eq!(
            after_drop(
                json!({"type":"integer", "minimum":0.5, "maximum":1e19,
                       "exclusiveMinimum":-9223372036854775808.0,
                       "exclusiveMaximum":18446744073709551615u64}),
                false
            ),
            (
                json!({"type":"integer"}),
                vec!["minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"]
            )
        );
        let held = json!({"type":"integer", "minimum":-9223372036854775808i64,
                          "maximum":1e18, "exclusiveMaximum":2.0});
        assert_eq!(after_drop(held.clone(), false), (held, vec![]));
        let number = json!({"type":"number", "minimum":0.5, "maximum":1e19});
        assert_eq!(after_drop(number.clone(), false), (number, vec![]));
    }

    /// Only a branch key whose value is identical to the base's goes, and
    /// only when some branch repeats one.
    #[test]
    fn a_repeated_base_key_leaves_only_identical_values() {
        let node = json!({"type":"object", "description":"d", "minProperties":1,
            "oneOf":[{"type":"object", "required":["a"]},
                     {"type":["object"], "minProperties":1.0, "description":"d"},
                     true]});
        let deduplicated = without_repeated_base_keys(node.as_object().unwrap()).unwrap();
        assert_eq!(
            deduplicated["oneOf"],
            json!([{"required":["a"]},
                   {"type":["object"], "minProperties":1.0, "description":"d"},
                   true])
        );
        let untouched = json!({"type":"object", "oneOf":[{"required":["a"]}]});
        assert_eq!(
            without_repeated_base_keys(untouched.as_object().unwrap()),
            None
        );
    }

    /// A branch whose declared form the flatten's boundary check refuses
    /// keeps its repeat, so the closure it spells is not traded for the
    /// base's; an identical closure over identical names, or a value spelled
    /// in another key order, still goes.
    #[test]
    fn a_repeat_the_boundary_check_reads_stays() {
        let widening = json!({"type":"object", "properties":{"a":{}, "b":{}},
            "additionalProperties":false,
            "oneOf":[{"additionalProperties":false, "required":["a"]}, {"required":["b"]}]});
        assert_eq!(
            without_repeated_base_keys(widening.as_object().unwrap()),
            None
        );
        let identical = json!({"type":"object",
            "properties":{"a":{"type":"string", "minLength":1}}, "additionalProperties":false,
            "oneOf":[{"properties":{"a":{"minLength":1, "type":"string"}},
                      "additionalProperties":false, "required":["a"]},
                     {"required":["b"]}]});
        let deduplicated = without_repeated_base_keys(identical.as_object().unwrap()).unwrap();
        assert_eq!(
            deduplicated["oneOf"],
            json!([{"required":["a"]}, {"required":["b"]}])
        );
    }

    /// The pass over one tool's parameters, as (result, report positions).
    fn reported(parameters: Value) -> (Value, Vec<(String, &'static str)>) {
        let mut tool = ToolSchema {
            name: "t".to_string(),
            parameters: Some(parameters),
        };
        let mut work = PROOF_WORK_BUDGET;
        let reports = drop_refused_keywords(&mut tool, &mut work, true)
            .into_iter()
            .map(|record| (record.parameter, record.keyword))
            .collect();
        (tool.parameters.unwrap(), reports)
    }

    /// A finite set none of whose values meets its siblings admits nothing,
    /// and the converter refuses the pair. The relaxed pass drops the finite
    /// keyword, keeps the siblings and the subtree below them, and reports
    /// the drop.
    #[test]
    fn a_finite_set_no_value_meets_is_dropped_beside_its_siblings() {
        for (declared, kept, keyword) in [
            (
                json!({"type":"integer", "enum":["1", "any"], "description":"d"}),
                json!({"type":"integer", "description":"d"}),
                "enum",
            ),
            (
                json!({"type":"array", "items":{"type":"string"}, "enum":["a"]}),
                json!({"type":"array", "items":{"type":"string"}}),
                "enum",
            ),
            (
                json!({"type":"string", "const":"ab", "minLength":3}),
                json!({"type":"string", "minLength":3}),
                "const",
            ),
        ] {
            let (folded, reports) = reported(json!({"type":"object", "properties":{"p":declared}}));
            assert_eq!(folded["properties"]["p"], kept, "{declared}");
            assert_eq!(reports, [("p".to_string(), keyword)], "{declared}");
        }
    }

    /// A report below a dropped finite set stays: the subtree is still
    /// compiled, so a refusal inside it is still dropped there.
    #[test]
    fn a_dropped_finite_set_keeps_the_reports_below_it() {
        let (folded, reports) = reported(json!({"type":"object", "properties":{"p":{
            "type":"array", "enum":[1], "items":{"type":"string", "format":"not-a-format"}}}}));
        assert_eq!(
            folded["properties"]["p"],
            json!({"type":"array", "items":{"type":"string"}})
        );
        assert_eq!(
            reports,
            [("p".to_string(), "format"), ("p".to_string(), "enum")]
        );
    }

    /// The verdict reads the node as declared: a sibling a deeper fold or
    /// keyword drop already loosened is still undecided there, so the outer
    /// fold reports rather than reading as exact.
    #[test]
    fn an_outer_fold_judges_what_its_subtree_declared() {
        for inner in [
            json!({"type":"string", "enum":["zz"], "pattern":"^a"}),
            json!({"type":"string", "format":"not-a-format"}),
        ] {
            let (folded, reports) = reported(json!({"type":"object", "properties":{"cfg":{
                "type":"object", "enum":[{"x":"zz"}], "properties":{"x":inner}}}}));
            assert_eq!(
                folded["properties"]["cfg"],
                json!({"enum":[{"x":"zz"}], "type":"object"})
            );
            assert_eq!(reports, [("cfg".to_string(), "enum")], "{inner}");
        }
    }

    /// A `format` beside a `pattern` goes wherever the converter reads both
    /// as a string's, and the `pattern` stays. The refusal pass leaves the
    /// pair to the later sweep, and a lone `format` or a non-string node
    /// keeps it.
    #[test]
    fn a_format_beside_a_pattern_is_dropped_on_a_string_node() {
        let pair = json!({"format":"date-time", "pattern":"^2"});
        let typed = json!({"type":"string", "format":"date-time", "pattern":"^2"});
        let lone = json!({"type":"string", "format":"date-time"});
        let integer = json!({"type":"integer", "format":"date-time", "pattern":"^2"});
        let parameters = json!({"type":"object", "properties":{
            "a":typed, "b":{"anyOf":[typed, {"type":"null"}]}, "c":pair,
            "d":{"type":"object", "propertyNames":pair}, "e":lone, "f":integer}});
        let (kept, reports) = reported(parameters.clone());
        assert_eq!(kept, parameters);
        assert!(reports.is_empty());

        let mut tool = ToolSchema {
            name: "t".to_string(),
            parameters: Some(parameters),
        };
        let reports: Vec<_> = drop_formats_beside_patterns(&mut tool)
            .into_iter()
            .map(|record| record.parameter)
            .collect();
        let kept = &tool.parameters.unwrap()["properties"];
        let pattern = json!({"pattern":"^2"});
        let typed_pattern = json!({"type":"string", "pattern":"^2"});
        assert_eq!(kept["a"], typed_pattern);
        assert_eq!(kept["b"]["anyOf"][0], typed_pattern);
        assert_eq!(kept["c"], pattern);
        assert_eq!(kept["d"]["propertyNames"], pattern);
        assert_eq!((&kept["e"], &kept["f"]), (&lone, &integer));
        assert_eq!(reports, ["a", "b.0", "c", "d.propertyNames"]);
    }

    /// A `response_format` has no bare values, so its own pass drops the
    /// pair, and the strict path refuses it at planning.
    #[test]
    fn a_response_format_drops_a_format_beside_a_pattern() {
        let mut schema = json!({"type":"object", "properties":{
            "a":{"type":"string", "format":"date-time", "pattern":"^2"}}});
        let refused: Vec<_> = response_refusals(&schema)
            .into_iter()
            .map(|d| (d.keyword, d.reason))
            .collect();
        assert_eq!(refused, [("format", FORMAT_BESIDE_PATTERN_REASON)]);
        let dropped: Vec<_> = drop_response_refusals(&mut schema)
            .into_iter()
            .map(|d| d.keyword)
            .collect();
        assert_eq!(dropped, ["format"]);
        assert_eq!(
            schema["properties"]["a"],
            json!({"type":"string", "pattern":"^2"})
        );
    }

    /// A fold forgets the reports below its own position, not those of a
    /// sibling whose name only extends its own with a dot.
    #[test]
    fn a_fold_forgets_only_the_reports_below_it() {
        let dotted = json!({"type":"string", "format":"not-a-format"});
        let (_, reports) = reported(json!({"type":"object", "properties":{
            "a":{"type":"string", "enum":["x", "yy"], "maxLength":1}, "a.b":dotted}}));
        assert_eq!(reports, [("a.b".to_string(), "format")]);
        let (_, reports) = reported(json!({"type":"object", "properties":{
            "a":{"allOf":[{"enum":["x", "yy"]}, {"maxLength":1}]}, "a.b":dotted}}));
        assert_eq!(
            reports,
            [("a.b".to_string(), "format"), ("a".to_string(), "allOf")]
        );
    }

    fn normalized(mut schema: Value) -> Value {
        normalize_closed_object_one_ofs(&mut schema);
        schema
    }

    #[test]
    fn a_closed_object_oneof_becomes_the_exclusive_anyof() {
        let a = json!({"type":"object", "properties":{"a":{"type":"integer"}}, "additionalProperties":false});
        let b = json!({"type":"object", "properties":{"b":{"type":"string"}}, "additionalProperties":false});
        let at_least_one = |arm: &Value| {
            let mut arm = arm.clone();
            arm["minProperties"] = json!(1);
            arm
        };
        assert_eq!(
            normalized(json!({"type":"object", "description":"d", "oneOf":[a, b]})),
            json!({"description":"d", "anyOf":[at_least_one(&a), at_least_one(&b)]})
        );

        // `{}` is already excluded, or admitted by one branch alone.
        assert_eq!(
            normalized(json!({"minProperties":1, "oneOf":[a, b]})),
            json!({"minProperties":1, "anyOf":[a, b]})
        );
        let mut required = b.clone();
        required["required"] = json!(["b"]);
        assert_eq!(
            normalized(json!({"oneOf":[a, required]})),
            json!({"anyOf":[a, required]})
        );

        // A branch that admits only `{}` admits nothing once it is excluded.
        let empty = json!({"type":"object", "properties":{}, "additionalProperties":false});
        let mut capped = json!({"type":"object", "properties":{"c":{"type":"integer"}},
            "additionalProperties":false, "maxProperties":0});
        assert_eq!(
            normalized(json!({"oneOf":[empty, capped.clone(), a]})),
            json!({"anyOf":[false, false, at_least_one(&a)]})
        );
        capped["minProperties"] = json!(0);
        assert_eq!(
            normalized(json!({"oneOf":[capped, a]})),
            json!({"anyOf":[false, at_least_one(&a)]})
        );
    }

    /// Only a `oneOf` the converter would refuse is rewritten, wherever the
    /// converter parses one, and nothing that is data rather than a schema.
    #[test]
    fn only_a_refused_closed_object_oneof_is_rewritten() {
        let a = json!({"type":"object", "properties":{"a":{"type":"integer"}}, "additionalProperties":false});
        let b = json!({"type":"object", "properties":{"b":{"type":"integer"}}, "additionalProperties":false});
        let union = json!({"oneOf":[a, b]});
        for kept in [
            json!({"oneOf":[{"type":"string"}, {"type":"integer"}]}),
            json!({"oneOf":[a, a]}),
            json!({"oneOf":[a, {"type":"object", "properties":{"b":{}}}]}),
            json!({"oneOf":[a, b], "anyOf":[a, b]}),
            json!({"oneOf":[a, b], "minProperties":-1}),
            json!({"const":{"oneOf":[a, b]}}),
            json!({"type":"object", "default":{"oneOf":[a, b]}}),
        ] {
            assert_eq!(normalized(kept.clone()), kept);
        }
        let expected = normalized(union.clone());
        assert!(expected.get("anyOf").is_some(), "{expected}");
        let nested = normalized(json!({"type":"object", "properties":{"v":union.clone()},
            "items":{"anyOf":[union.clone()]}}));
        assert_eq!(nested["properties"]["v"], expected);
        assert_eq!(nested["items"]["anyOf"][0], expected);
        let referenced = normalized(
            json!({"type":"object", "properties":{"v":{"$ref":"#/$defs/u"}},
            "$defs":{"u":union.clone(), "unused":union.clone()}}),
        );
        assert_eq!(referenced["$defs"]["u"], expected);
        assert_eq!(referenced["$defs"]["unused"], union);
    }
}

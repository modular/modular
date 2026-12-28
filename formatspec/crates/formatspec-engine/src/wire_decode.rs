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

//! Reading a wire payload: version check, atomic token edges, stop-set routing.
//!
//! The engine reads one thing out of the opaque tag: which ids the grammar places as
//! structural edges. A backend fixes stop classification at compile time, so an id
//! classified as a stop is one the grammar can never emit, and a tool call that opens
//! with it dead-ends.

use std::collections::{BTreeSet, HashMap};

use formatspec_wire::{Gate, GrammarPayload, SCHEMA_KEY, StructuralTag, TokenId, VocabSize};
use serde_json::Value;

use crate::error::GrammarError;

/// The StructuralTag schema version this engine accepts.
pub const XGRAMMAR_SCHEMA_VERSION: u16 = 1;

/// How deep an embedded `json_schema` may nest, counting every `$ref` as its
/// target written out where it is used.
///
/// xgrammar's schema converter recurses once per level and follows `$ref`
/// with no bound of its own. The reparse in [`decode_payload`] caps how deep a
/// tag is written (128 levels), not how deep it expands: chained definitions
/// overflowed a 2 MiB thread, killing the process, at about 2,600 levels as
/// this walk counts them, and compiled at 2,100. The bound leaves eight times
/// the written cap for references and half a 2 MiB stack spare.
pub const MAX_SCHEMA_DEPTH: usize = 1024;

pub(crate) fn validate_gate(gate: &Gate, vocab_size: VocabSize) -> Result<(), GrammarError> {
    if let Some(id) = gate
        .suspend_until
        .iter()
        .chain(gate.trigger.iter())
        .find(|id| id.index() >= vocab_size.as_usize())
    {
        return Err(GrammarError::Compile(format!(
            "gate id {id} is out of range for vocab_size {}",
            vocab_size.get()
        )));
    }
    if let Some(id) = gate
        .suspend_until
        .iter()
        .find(|id| gate.trigger.contains(id))
    {
        return Err(GrammarError::Compile(format!(
            "gate id {id} is both a suspend_until and a trigger id; the roles \
             are disjoint"
        )));
    }
    Ok(())
}

/// Record `value` as an edge.
///
/// An invalid value errors rather than skips: `48.0` is a valid JSON spelling of
/// token 48, and dropping it would leave a live structural id classified as a
/// stop.
fn harvest(value: &Value, edges: &mut BTreeSet<TokenId>) -> Result<(), GrammarError> {
    let id = value
        .as_u64()
        .and_then(|id| u32::try_from(id).ok())
        .ok_or_else(|| {
            GrammarError::Compile(format!("token id {value} is not a vocabulary index"))
        })?;
    edges.insert(TokenId(id));
    Ok(())
}

/// Collect the atomic token edges under `node`.
///
/// An unknown node type is descended rather than skipped: a backend tolerates one,
/// and a missed edge dead-ends the grammar. An embedded `json_schema` is never
/// entered: a `token` property in request data would otherwise become grammar
/// structure.
fn collect_edges(node: &Value, edges: &mut BTreeSet<TokenId>) -> Result<(), GrammarError> {
    match node {
        Value::Array(items) => {
            for item in items {
                collect_edges(item, edges)?;
            }
        }
        Value::Object(map) => {
            match map.get("type").and_then(Value::as_str) {
                Some("token") => {
                    let token = map.get("token").ok_or_else(|| {
                        GrammarError::Compile("a token node carries no token id".to_string())
                    })?;
                    harvest(token, edges)?;
                }
                Some("token_triggered_tags") => {
                    if let Some(triggers) = map.get("trigger_tokens") {
                        let items = triggers.as_array().ok_or_else(|| {
                            GrammarError::Compile(format!(
                                "trigger_tokens is {triggers}, expected an array"
                            ))
                        })?;
                        for item in items {
                            harvest(item, edges)?;
                        }
                    }
                }
                Some(SCHEMA_KEY) => {
                    // The delimiter stands in for the JSON string quote, so the
                    // grammar places it structurally and it is an edge rather
                    // than content. `string_value_exclude_tokens` is the
                    // opposite, ids a value must not contain, so it is not
                    // harvested.
                    if let Some(delimiter) = map.get("string_value_delimiter_token") {
                        harvest(delimiter, edges)?;
                    }
                }
                _ => {}
            }
            for (key, value) in map {
                if key != SCHEMA_KEY {
                    collect_edges(value, edges)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// Refuse `payload` if any `json_schema` it embeds nests past
/// [`MAX_SCHEMA_DEPTH`] once its `$ref`s are expanded.
///
/// [`decode_payload`] runs the same check, so an engine refuses what this
/// refuses; a host calls it to refuse such a payload before routing it.
///
/// # Errors
///
/// [`GrammarError::Compile`] for a schema past the bound, or a tag too deeply
/// nested to scan.
pub fn check_schema_depths(payload: &GrammarPayload) -> Result<(), GrammarError> {
    let GrammarPayload::Xgrammar { tag, .. } = payload;
    check_document_depths(&scan(tag)?)
}

/// Parse `tag` for reading.
///
/// A `RawValue` only checks syntax, so the wire admits tags deeper than
/// serde_json's `Value` recursion limit. The reparse must stay a checked parse: a
/// streaming walk would recurse on a hostile payload until the stack gives out.
fn scan(tag: &StructuralTag) -> Result<Value, GrammarError> {
    serde_json::from_str(tag.as_json())
        .map_err(|error| GrammarError::Compile(format!("StructuralTag cannot be scanned: {error}")))
}

/// Check every `json_schema` under `node`, without entering one: a key named
/// `json_schema` in request data is not a schema.
fn check_document_depths(node: &Value) -> Result<(), GrammarError> {
    match node {
        Value::Array(items) => items.iter().try_for_each(check_document_depths),
        Value::Object(map) => map.iter().try_for_each(|(key, value)| {
            if key == SCHEMA_KEY {
                check_schema_depth(value, Converter::of(map))
            } else {
                check_document_depths(value)
            }
        }),
        _ => Ok(()),
    }
}

/// Which of xgrammar's schema converters a `json_schema` node goes through,
/// which decides how often one `$ref` URI can be expanded on one stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Converter {
    /// Keys an expansion by the URI as written (`RefRuleKey` returns it).
    Json,
    /// An XML style keys a URI once at the root object and once below it
    /// (`XMLToolCallingConverter::RefRuleKey`), and an object it hands to a
    /// JSON leaf converter (`GenerateJSONMap`) starts that converter's own
    /// keys, so a URI can nest three times on one path.
    Xml,
}

impl Converter {
    fn of(node: &serde_json::Map<String, Value>) -> Self {
        let xml_type = node.get("type").and_then(Value::as_str) == Some("qwen_xml_parameter");
        let xml_style = node
            .get("style")
            .and_then(Value::as_str)
            .is_some_and(|style| style != "json");
        if xml_type || xml_style {
            Self::Xml
        } else {
            Self::Json
        }
    }

    /// How many times one URI can be expanded on one converter stack.
    fn expansions_per_uri(self) -> usize {
        match self {
            Self::Json => 1,
            Self::Xml => 3,
        }
    }
}

/// Refuse `schema` if it nests past [`MAX_SCHEMA_DEPTH`] once its `$ref`s are
/// expanded, an upper bound on the depth xgrammar's converter recurses to.
fn check_schema_depth(schema: &Value, converter: Converter) -> Result<(), GrammarError> {
    if SchemaGraph::new(schema).depth_bound(converter)? > MAX_SCHEMA_DEPTH {
        return Err(too_deep());
    }
    Ok(())
}

/// One schema's object and array nodes, and the edges a converter can recurse
/// along. Every member is an edge, instance data included: the converter's
/// cache key serializes a `const` or `enum` value recursively on top of its own
/// frames. Instance data is never parsed as schema, though, so it adds no
/// edge below but its members. Nor is `$defs`: the converter reaches a
/// definition only through a `$ref`, so its keyword edge is charged only where
/// it closes no cycle. Which keyword holds what, and so which value is schema,
/// comes from one table, [`keyword_holds`]. The other edges follow xgrammar's
/// `json_schema_converter.cc`:
///
/// - From an object with a `$ref` to the node it names, carrying the URI as
///   written. The converter expands it lazily, in `GenerateRef`, which records
///   the URI in `ref_rules` before recursing and never removes it. A `$ref`
///   string inside instance data is followed too, though xgrammar reads it as a
///   literal; that only overstates the depth.
/// - From an object with `allOf` to the target of each member that is a bare
///   local `$ref` (`IsBareLocalRef`: nothing beside it but annotations).
///   `MergeAllOf` copies that target in by value and parses the copy, and
///   records nothing that outlives the merge, so the edge carries no URI. The
///   member's own `$ref` edge carries none either: the copy is its only
///   expansion, unless the merge fails without `reject_unsupported` and the
///   member is parsed instead, which that by-value edge also charges.
/// - From each `anyOf` or `oneOf` branch, through one hub per fold, to the
///   other keywords and the `allOf` targets of the object around it:
///   `ParseAnyOf` folds those base keywords into every branch and parses them
///   there. The hub keeps the edges one per branch plus one per keyword rather
///   than their product, at the cost of one level of overstatement per fold.
///   It follows `Parse`'s dispatch: no union is folded beside `$ref`, `const`
///   or `enum`; `anyOf` goes first and folds a sibling `oneOf`, whose branches
///   then get the `anyOf` branch's keywords but never the `anyOf` itself; and
///   a union inside a branch folds whatever that branch was folded with.
///
/// The converter's stack at any moment is a path along these edges, one node
/// per level, on which no URI is expanded more often than the converter keys it.
/// A cycle of members and `allOf` copies alone has no such limit: the
/// converter recurses along it until the stack runs out, so it is refused.
/// Folds stay out of that check, since each one consumes its union; a cycle
/// the shared hubs close is charged the most nodes one stack can take through
/// it instead: each node once, and one branch of each union.
///
/// The graph has at most two nodes and eight edges per JSON value in the
/// schema, so the bound is linear to compute. It is the longest such path,
/// over-approximated so it holds whatever order the converter visits members
/// in:
///
/// - Outside a cycle of references it is exact but for the hubs: one level
///   plus the deepest successor, each node computed once.
/// - Inside a strongly connected set of nodes, a path descends by value, takes
///   a `$ref` back up, descends again, and so on. Each URI in the set can be
///   taken at most its expansions, so the path is bounded by the longest
///   descent by value and by fold in the set, plus, for every URI, its
///   expansions times the level it adds and the longest descent from its
///   target. A cycle entered through any spelling, at any node, is charged
///   that whole bound.
///
/// It bounds every expansion order, so it neither relies on the converter
/// skipping `$defs` nor on visiting members in this walk's order. It can
/// overstate a large set of mutually recursive definitions, where each URI's
/// descent is charged even if no path takes them all.
struct SchemaGraph<'a> {
    /// The schema's objects and arrays, the root first, then one hub per
    /// `anyOf` or `oneOf` fold.
    nodes: usize,
    /// Edges out of node `i`: `edges[offsets[i]..offsets[i + 1]]`.
    offsets: Vec<usize>,
    edges: Vec<(usize, Step<'a>)>,
    /// For each branch of an `anyOf` or `oneOf`, the union's array: one
    /// stack parses one branch of a union, so its branches are alternatives.
    alternative_of: HashMap<usize, usize>,
}

/// How the converter moves along one edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Step<'a> {
    /// It descends into the target by value: a member or an `allOf` copy. Only
    /// these can recurse without end, an `allOf` copying in its own definition.
    Value,
    /// An `anyOf`/`oneOf` fold, into or out of its hub. A fold erases the
    /// union it consumes before parsing a branch, so folds alone never recur:
    /// a cycle the hubs close is an artifact of sharing one hub per union, and
    /// is charged its length rather than refused.
    Fold,
    /// The `$defs` or `definitions` keyword of a schema. The converter never
    /// parses it, reaching a definition only through a `$ref`, so the edge is
    /// charged only where it closes no cycle: an acyclic schema is charged as
    /// if every definition were also written in place.
    Definitions,
    /// A `$ref` the converter expands lazily, with the URI as written.
    Ref(&'a str),
}

/// What one JSON value is to the converter, which decides the edges it adds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    /// A schema object: its keywords are read as [`keyword_holds`] says.
    Schema,
    /// An array of schemas, such as `anyOf`'s.
    Schemas,
    /// A map from user-chosen names to schemas, such as `properties`. Its keys
    /// are never keywords, whatever they spell.
    Names,
    /// Instance data or an annotation, never parsed as schema. Its members
    /// still count toward depth: the converter's cache key serializes a
    /// `const` or `enum` value recursively on top of its own frames.
    Data,
}

/// What a schema keyword's value holds, as xgrammar's `ClassifyKeyword`
/// classifies it (`json_schema_converter.cc:1139-1158`), with `$defs` and
/// `definitions` kept apart from the other maps. Every other keyword, `const`,
/// `enum`, `default` and `examples` among them, holds data.
fn keyword_holds(keyword: &str) -> (Role, Step<'static>) {
    match keyword {
        "additionalProperties"
        | "additionalItems"
        | "unevaluatedProperties"
        | "unevaluatedItems"
        | "contains"
        | "propertyNames"
        | "not"
        | "if"
        | "then"
        | "else"
        | "contentSchema" => (Role::Schema, Step::Value),
        // `items` is one schema in 2020-12 and a list of them in draft 7.
        "allOf" | "anyOf" | "oneOf" | "prefixItems" | "items" => (Role::Schemas, Step::Value),
        "$defs" | "definitions" => (Role::Names, Step::Definitions),
        "properties" | "patternProperties" | "dependentSchemas" | "dependencies" => {
            (Role::Names, Step::Value)
        }
        _ => (Role::Data, Step::Value),
    }
}

/// The role and edge of `member`, found under `key` in a value of `role`.
fn member_role(role: Role, key: Option<&str>, member: &Value) -> (Role, Step<'static>) {
    match (role, key) {
        (Role::Schema, Some(keyword)) => match keyword_holds(keyword) {
            (Role::Schemas, step) if member.is_object() => (Role::Schema, step),
            held => held,
        },
        (Role::Schemas, None) | (Role::Names, Some(_)) => (Role::Schema, Step::Value),
        _ => (Role::Data, Step::Value),
    }
}

/// Keywords `ParseAnyOf` leaves out of the base it folds into each branch
/// (`NoConstraintKeywords`, `json_schema_converter.cc:868-880`), other than
/// annotations, which hold no schema.
const NOT_FOLDED: [&str; 8] = [
    "$defs",
    "definitions",
    "contentEncoding",
    "contentMediaType",
    "contentSchema",
    "if",
    "then",
    "else",
];

impl<'a> SchemaGraph<'a> {
    fn new(root: &'a Value) -> Self {
        // Each container with its role, and the edge from its parent.
        let mut values: Vec<(&'a Value, Role)> = Vec::new();
        let mut steps: HashMap<*const Value, Step<'static>> = HashMap::new();
        let mut ids: HashMap<*const Value, usize> = HashMap::new();
        let mut pending = vec![(root, Role::Schema)];
        while let Some((node, role)) = pending.pop() {
            ids.insert(std::ptr::from_ref(node), values.len());
            values.push((node, role));
            for (key, member) in keyed_members(node).filter(|(_, member)| is_container(member)) {
                let (held, step) = member_role(role, key, member);
                steps.insert(std::ptr::from_ref(member), step);
                pending.push((member, held));
            }
        }
        let id = |value: &Value| ids[&std::ptr::from_ref(value)];
        // The targets each schema object's `allOf` copies in.
        let inlined = |node: &'a Value| {
            node.get("allOf")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
                .filter_map(move |member| {
                    let uri = bare_local_ref(member)?;
                    resolve_local_ref(root, uri).filter(|target| target.is_object())
                })
        };
        let mut adjacency: Vec<Vec<(usize, Step<'a>)>> = vec![Vec::new(); values.len()];
        // The hub each union branch is folded with, which its own folds pass on.
        let mut enclosing: HashMap<usize, usize> = HashMap::new();
        let mut alternative_of: HashMap<usize, usize> = HashMap::new();
        // The `allOf` members `MergeAllOf` copies in, filled from each holder
        // before its members come up: parents precede children.
        let mut copied: std::collections::HashSet<usize> = std::collections::HashSet::new();
        for (index, &(node, role)) in values.iter().enumerate() {
            for (_, member) in keyed_members(node).filter(|(_, member)| is_container(member)) {
                adjacency[index].push((id(member), steps[&std::ptr::from_ref(member)]));
            }
            // A `$ref` string inside instance data is followed too, though
            // xgrammar reads it as a literal; that only overstates the depth.
            if matches!(role, Role::Schema | Role::Data)
                && let Some(Value::String(uri)) = node.get("$ref")
                && let Some(target) = resolve_local_ref(root, uri)
                && is_container(target)
            {
                // A copied member's target is parsed by value, through the
                // holder's copy edge, never through `GenerateRef`, so it is not
                // charged per URI too. Where `MergeAllOf` cannot merge and
                // xgrammar falls back to parsing the member, it expands the
                // `$ref` from the member; the by-value edge charges that path,
                // two levels below the copy.
                let step = if copied.contains(&index) {
                    Step::Value
                } else {
                    Step::Ref(uri.as_str())
                };
                adjacency[index].push((id(target), step));
            }
            if role != Role::Schema {
                continue;
            }
            adjacency[index].extend(inlined(node).map(|target| (id(target), Step::Value)));
            for member in node
                .get("allOf")
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let copies = bare_local_ref(member)
                    .and_then(|uri| resolve_local_ref(root, uri))
                    .is_some_and(Value::is_object);
                if copies {
                    copied.insert(id(member));
                }
            }
            for keyword in ["anyOf", "oneOf"] {
                if let Some(union) = node.get(keyword).filter(|union| union.is_array()) {
                    for branch in keyed_members(union).filter(|(_, branch)| is_container(branch)) {
                        alternative_of.insert(id(branch.1), id(union));
                    }
                }
            }
            // `Parse` dispatches `$ref`, `const` and `enum` ahead of the unions,
            // which are then never parsed.
            if ["$ref", "const", "enum"]
                .iter()
                .any(|key| node.get(key).is_some())
            {
                continue;
            }
            let any_of = node.get("anyOf").and_then(Value::as_array);
            let one_of = node.get("oneOf").and_then(Value::as_array);
            // What `ParseAnyOf` folds into one branch: the object's other
            // keywords, its `allOf` targets, and whatever the object itself was
            // folded with as a branch of an enclosing union. Leaving out every
            // keyword in `consumed` keeps a union from folding the one it is
            // parsed inside.
            let base = |consumed: &[&str]| -> Vec<(usize, Step<'a>)> {
                node.as_object()
                    .into_iter()
                    .flatten()
                    .filter(|(key, value)| {
                        !consumed.contains(&key.as_str())
                            && !NOT_FOLDED.contains(&key.as_str())
                            && is_container(value)
                    })
                    .map(|(_, value)| value)
                    .chain(inlined(node))
                    .map(|value| (id(value), Step::Fold))
                    .chain(enclosing.get(&index).map(|&hub| (hub, Step::Fold)))
                    .collect()
            };
            let mut folds = Vec::new();
            // `anyOf` dispatches first, and its base keeps a sibling `oneOf`.
            if let Some(branches) = any_of {
                folds.push((branches, base(&["anyOf"])));
            }
            // A `oneOf` beside an `anyOf` is parsed only inside each folded
            // `anyOf` branch, so its own branches get that branch's keywords
            // and never the `anyOf` it was folded from.
            if let Some(branches) = one_of {
                let mut folded = base(&["anyOf", "oneOf"]);
                for branch in any_of.into_iter().flatten() {
                    folded.extend(
                        keyed_members(branch)
                            .map(|(_, member)| member)
                            .filter(|member| is_container(member))
                            .chain(inlined(branch))
                            .map(|value| (id(value), Step::Fold)),
                    );
                }
                folds.push((branches, folded));
            }
            // One hub per fold keeps the edges linear: every branch reaches
            // every folded keyword through it, one level deeper than the fold
            // itself.
            for (branches, folded) in folds {
                if folded.is_empty() {
                    continue;
                }
                let hub = adjacency.len();
                adjacency.push(folded);
                for branch in branches.iter().filter(|branch| is_container(branch)) {
                    adjacency[id(branch)].push((hub, Step::Fold));
                    enclosing.insert(id(branch), hub);
                }
            }
        }
        let mut offsets = Vec::with_capacity(adjacency.len() + 1);
        let mut edges = Vec::new();
        for out in &adjacency {
            offsets.push(edges.len());
            edges.extend(out);
        }
        offsets.push(edges.len());
        Self {
            nodes: adjacency.len(),
            offsets,
            edges,
            alternative_of,
        }
    }

    fn edges(&self, node: usize) -> &[(usize, Step<'a>)] {
        &self.edges[self.offsets[node]..self.offsets[node + 1]]
    }

    /// The bound on the converter's depth from the root, in levels.
    ///
    /// # Errors
    ///
    /// [`GrammarError::Compile`] for a cycle of by-value edges, which the
    /// converter recurses along without end.
    fn depth_bound(&self, converter: Converter) -> Result<usize, GrammarError> {
        self.refuse_endless_copies()?;
        let (component, components) = self.components(|_| true);
        // The longest descent by value and by fold that stays in a node's
        // component, over the components of those edges alone, which close in
        // reverse topological order so every successor is final first. A
        // descent never repeats a node without a `$ref`, and parses one branch
        // of each union it meets, so one through a cycle the hubs close is
        // bounded by the nodes on it with each union's branches counted once.
        let descends = |step: Step<'_>| matches!(step, Step::Value | Step::Fold);
        let (within, descents) = self.components(descends);
        let mut descent = vec![0usize; self.nodes];
        for (index, members) in descents.iter().enumerate() {
            let mut beyond = 0;
            for &node in members {
                for &(target, step) in self.edges(node) {
                    if descends(step)
                        && within[target] != index
                        && component[target] == component[node]
                    {
                        beyond = beyond.max(descent[target] + 1);
                    }
                }
            }
            // One stack takes each node of the component at most once, and of
            // a union only one branch: its branches count as one node, and the
            // deepest of them is charged through `beyond`, which takes the
            // deepest exit from any node.
            let mut unions = std::collections::HashSet::new();
            let alone = members
                .iter()
                .filter(|node| match self.alternative_of.get(node) {
                    Some(&union) => {
                        unions.insert(union);
                        false
                    }
                    None => true,
                })
                .count();
            for &node in members {
                descent[node] = alone + unions.len() - 1 + beyond;
            }
        }
        let mut bound = vec![0usize; components.len()];
        for (index, members) in components.iter().enumerate() {
            // Fresh per component: clearing a map costs its capacity, which one
            // large cycle would leave behind for every component after it.
            let mut uris: HashMap<&'a str, usize> = HashMap::new();
            let mut longest = 0;
            let mut beyond = 0;
            for &node in members {
                longest = longest.max(descent[node]);
                for &(target, step) in self.edges(node) {
                    if component[target] != index {
                        beyond = beyond.max(bound[component[target]]);
                    } else if let Step::Ref(uri) = step {
                        uris.insert(uri, descent[target]);
                    }
                }
            }
            let cycles = uris.values().fold(0usize, |sum, &descent| {
                sum.saturating_add((descent + 1).saturating_mul(converter.expansions_per_uri()))
            });
            bound[index] = (longest + 1).saturating_add(cycles).saturating_add(beyond);
        }
        Ok(bound[component[0]])
    }

    /// Refuses a cycle of by-value edges (Kahn's algorithm), which the
    /// converter copies in without end.
    fn refuse_endless_copies(&self) -> Result<(), GrammarError> {
        let by_value = |node: usize| {
            self.edges(node)
                .iter()
                .filter(|(_, step)| *step == Step::Value)
                .map(|&(target, _)| target)
        };
        let mut incoming = vec![0usize; self.nodes];
        for node in 0..self.nodes {
            for target in by_value(node) {
                incoming[target] += 1;
            }
        }
        let mut order: Vec<usize> = (0..self.nodes).filter(|&n| incoming[n] == 0).collect();
        let mut next = 0;
        while let Some(&node) = order.get(next) {
            next += 1;
            for target in by_value(node) {
                incoming[target] -= 1;
                if incoming[target] == 0 {
                    order.push(target);
                }
            }
        }
        if order.len() < self.nodes {
            return Err(GrammarError::Compile(
                "json_schema has an allOf that copies in a definition containing that same \
                 allOf, which the compiler expands without end; refer to the definition with \
                 a plain $ref instead"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Strongly connected components over the edges `follows` admits, numbered
    /// in the order Tarjan's algorithm closes them: every component reachable
    /// from one closes before it.
    fn components(&self, follows: impl Fn(Step<'a>) -> bool) -> (Vec<usize>, Vec<Vec<usize>>) {
        const UNSEEN: usize = usize::MAX;
        let count = self.nodes;
        let mut order = vec![UNSEEN; count];
        let mut low = vec![0; count];
        let mut on_stack = vec![false; count];
        let mut stack = Vec::new();
        let mut component = vec![UNSEEN; count];
        let mut components: Vec<Vec<usize>> = Vec::new();
        let mut next = 0;
        let mut calls: Vec<(usize, usize)> = Vec::new();
        for start in 0..count {
            if order[start] != UNSEEN {
                continue;
            }
            order[start] = next;
            low[start] = next;
            next += 1;
            stack.push(start);
            on_stack[start] = true;
            calls.push((start, 0));
            while let Some(&(node, edge)) = calls.last() {
                if let Some(&(target, step)) = self.edges(node).get(edge) {
                    if let Some(call) = calls.last_mut() {
                        call.1 += 1;
                    }
                    if !follows(step) {
                        continue;
                    }
                    if order[target] == UNSEEN {
                        order[target] = next;
                        low[target] = next;
                        next += 1;
                        stack.push(target);
                        on_stack[target] = true;
                        calls.push((target, 0));
                    } else if on_stack[target] {
                        low[node] = low[node].min(order[target]);
                    }
                    continue;
                }
                calls.pop();
                if let Some(&(caller, _)) = calls.last() {
                    low[caller] = low[caller].min(low[node]);
                }
                if low[node] == order[node] {
                    let index = components.len();
                    let mut members = Vec::new();
                    while let Some(member) = stack.pop() {
                        on_stack[member] = false;
                        component[member] = index;
                        members.push(member);
                        if member == node {
                            break;
                        }
                    }
                    components.push(members);
                }
            }
        }
        (component, components)
    }
}

/// The URI of an `allOf` member xgrammar inlines by value: a local `$ref` with
/// nothing beside it but annotations (`IsBareLocalRef` and its
/// `AnnotationKeywords`).
fn bare_local_ref(member: &Value) -> Option<&str> {
    const BESIDE: [&str; 19] = [
        "$ref",
        "$defs",
        "definitions",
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
    let member = member.as_object()?;
    let uri = member.get("$ref")?.as_str()?;
    let annotated = member
        .keys()
        .all(|key| BESIDE.contains(&key.as_str()) || key == "x-modular-json-leaf");
    (uri.starts_with('#') && annotated).then_some(uri)
}

fn is_container(value: &Value) -> bool {
    matches!(value, Value::Array(_) | Value::Object(_))
}

/// `node`'s members, each with its key when `node` is an object.
fn keyed_members(node: &Value) -> Box<dyn Iterator<Item = (Option<&str>, &Value)> + '_> {
    match node {
        Value::Array(items) => Box::new(items.iter().map(|item| (None, item))),
        Value::Object(map) => Box::new(map.iter().map(|(key, value)| (Some(key.as_str()), value))),
        _ => Box::new(std::iter::empty()),
    }
}

fn too_deep() -> GrammarError {
    GrammarError::Compile(format!(
        "json_schema nests deeper than {MAX_SCHEMA_DEPTH} levels once its $refs are expanded"
    ))
}

/// The value a local `$ref` names: `#` or a percent-encoded JSON pointer after
/// `#`, the only references xgrammar resolves.
fn resolve_local_ref<'a>(root: &'a Value, uri: &str) -> Option<&'a Value> {
    let fragment = uri.strip_prefix('#')?;
    if fragment.is_empty() {
        return Some(root);
    }
    // xgrammar reads a fragment whose escape is malformed as written, unless it
    // refuses unsupported schemas, which only makes this edge an overstatement.
    root.pointer(&percent_decode(fragment).unwrap_or_else(|| fragment.to_owned()))
}

fn percent_decode(text: &str) -> Option<String> {
    let mut bytes = Vec::with_capacity(text.len());
    let mut rest = text.as_bytes();
    while let Some((&byte, tail)) = rest.split_first() {
        if byte == b'%' {
            let hex = tail.get(..2)?;
            bytes.push(u8::from_str_radix(std::str::from_utf8(hex).ok()?, 16).ok()?);
            rest = &tail[2..];
        } else {
            bytes.push(byte);
            rest = tail;
        }
    }
    String::from_utf8(bytes).ok()
}

/// A payload read for compilation: the opaque tag plus its structural token edges.
#[derive(Debug)]
pub struct DecodedPayload<'a> {
    /// Forwarded to the grammar compiler byte for byte.
    pub tag: &'a StructuralTag,
    /// The ids this grammar can emit structurally.
    pub atomic_edges: BTreeSet<TokenId>,
}

impl DecodedPayload<'_> {
    /// The backend's compile-time stop classification: the model's stop ids minus
    /// the atomic edges, sorted and deduplicated.
    ///
    /// Not the request's stop criteria. A spec emits its terminators structurally,
    /// so this routinely drops the model's end-of-turn id and can come back empty;
    /// feeding it to sampling would remove the model's ability to stop.
    #[must_use]
    pub fn effective_stop_ids(&self, model_stop_ids: &[TokenId]) -> Vec<TokenId> {
        let mut ids: Vec<TokenId> = model_stop_ids
            .iter()
            .copied()
            .filter(|id| !self.atomic_edges.contains(id))
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

/// Read `payload` for compilation by this engine.
///
/// A payload naming an unknown backend fails `GrammarPayload` deserialization on
/// the wire, leaving the schema version as the only check here.
///
/// # Errors
///
/// [`GrammarError::Unsupported`] for an unimplemented schema version;
/// [`GrammarError::Compile`] for an edge id outside `vocab_size`, which would index
/// a mask out of bounds, or a tag too deeply nested to scan.
pub fn decode_payload<'a>(
    payload: &'a GrammarPayload,
    vocab_size: VocabSize,
) -> Result<DecodedPayload<'a>, GrammarError> {
    let GrammarPayload::Xgrammar {
        schema_version,
        tag,
        gate,
    } = payload;

    if *schema_version != XGRAMMAR_SCHEMA_VERSION {
        return Err(GrammarError::Unsupported {
            backend: "xgrammar",
            reason: format!(
                "StructuralTag schema version {schema_version}, expected \
                 {XGRAMMAR_SCHEMA_VERSION}"
            ),
        });
    }

    validate_gate(gate, vocab_size)?;

    let document = scan(tag)?;
    let mut atomic_edges = BTreeSet::new();
    collect_edges(&document, &mut atomic_edges)?;
    check_document_depths(&document)?;

    if let Some(id) = atomic_edges
        .iter()
        .find(|id| id.index() >= vocab_size.as_usize())
    {
        return Err(GrammarError::Compile(format!(
            "atomic edge id {id} is out of range for vocab_size {}",
            vocab_size.get()
        )));
    }

    Ok(DecodedPayload { tag, atomic_edges })
}

#[cfg(test)]
mod tests {
    use formatspec_wire::Gate;
    use serde_json::json;

    use super::*;

    const VOCAB: VocabSize = VocabSize(256);

    fn payload(document: &Value) -> GrammarPayload {
        GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION,
            tag: StructuralTag::from_value(document),
            gate: Gate::default(),
        }
    }

    fn edges(document: &Value) -> Vec<u32> {
        let sent = payload(document);
        decode_payload(&sent, VOCAB)
            .expect("decodes")
            .atomic_edges
            .iter()
            .map(|id| id.get())
            .collect()
    }

    /// The gemma4 tool envelope as the fold emits it, not a synthesized shape.
    fn gemma_document() -> Value {
        json!({
            "type": "structural_tag",
            "format": {
                "type": "token_triggered_tags",
                "trigger_tokens": [48],
                "at_least_one": false,
                "stop_after_first": false,
                "tags": [{
                    "type": "tag",
                    "begin": {"type": "token", "token": 48},
                    "content": {
                        "type": "sequence",
                        "elements": [
                            {"type": "const_string", "value": "call:get_weather"},
                            {
                                "type": "json_schema",
                                "style": "json",
                                "json_schema": {"type": "object"},
                                "string_value_delimiter_token": 52,
                                "additional_bare_key_terminal": "[^:{}[\\],\\u0000-\\u0020\\u007f-\\u00a0\\u1680\\u2000-\\u200a\\u2028\\u2029\\u202f\\u205f\\u3000][^:{}[\\]\\u0000-\\u001f\\u007f-\\u009f]*",
                                "separators": [",", ":"],
                                "any_whitespace": false
                            }
                        ]
                    },
                    "end": {"type": "token", "token": 49}
                }]
            }
        })
    }

    #[test]
    fn gemma_tag_yields_its_three_atomic_edges() {
        assert_eq!(edges(&gemma_document()), vec![48, 49, 52]);
    }

    #[test]
    fn the_tag_is_forwarded_verbatim() {
        let sent = payload(&gemma_document());
        let GrammarPayload::Xgrammar { tag: original, .. } = &sent;
        let decoded = decode_payload(&sent, VOCAB).expect("decodes");
        assert_eq!(decoded.tag.as_json(), original.as_json());
    }

    #[test]
    fn an_unsupported_schema_version_is_rejected() {
        let wrong = GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION + 1,
            tag: StructuralTag::from_value(&gemma_document()),
            gate: Gate::default(),
        };
        let err = decode_payload(&wrong, VOCAB).unwrap_err();
        assert!(matches!(
            err,
            GrammarError::Unsupported { backend: "xgrammar", ref reason }
                if reason.contains("schema version")
        ));
    }

    #[test]
    fn an_embedded_user_schema_injects_no_edges() {
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "json_schema",
                "style": "json",
                "json_schema": {
                    "type": "object",
                    "properties": {
                        "token": {"type": "integer"},
                        "nested": {"type": "token", "token": 200}
                    },
                    "trigger_tokens": [201]
                }
            }
        });
        assert!(edges(&document).is_empty());
    }

    #[test]
    fn excluded_tokens_are_not_atomic_edges() {
        // The reasoning prefix forbids its close token inside the free region, then
        // consumes it as the tag end.
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "",
                "content": {"type": "any_tokens", "exclude_tokens": [106]},
                "end": {"type": "token", "token": 106}
            }
        });
        assert_eq!(edges(&document), vec![106]);
    }

    #[test]
    fn a_non_object_tag_begin_is_tolerated() {
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "tag",
                "begin": "",
                "content": {"type": "const_string", "value": "x"},
                "end": {"type": "token", "token": 7}
            }
        });
        assert_eq!(edges(&document), vec![7]);
    }

    #[test]
    fn tags_nested_in_an_alternation_are_scanned() {
        // The tools-or-schema alternation nests `token_triggered_tags` under an `or`.
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "or",
                "elements": [
                    {
                        "type": "token_triggered_tags",
                        "trigger_tokens": [48],
                        "tags": [{
                            "type": "tag",
                            "begin": {"type": "token", "token": 48},
                            "content": {"type": "const_string", "value": "c"},
                            "end": {"type": "token", "token": 49}
                        }]
                    },
                    {
                        "type": "json_schema",
                        "style": "json",
                        "json_schema": {"type": "object"}
                    }
                ]
            }
        });
        assert_eq!(edges(&document), vec![48, 49]);
    }

    #[test]
    fn an_unrecognized_node_is_descended() {
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "repeat_until",
                "body": {"type": "token", "token": 11},
                "limit": {"type": "token", "token": 12}
            }
        });
        assert_eq!(edges(&document), vec![11, 12]);
    }

    #[test]
    fn deeper_containers_are_traversed() {
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "plus",
                "content": {
                    "type": "optional",
                    "content": {
                        "type": "sequence",
                        "elements": [{"type": "token", "token": 9}]
                    }
                }
            }
        });
        assert_eq!(edges(&document), vec![9]);
    }

    #[test]
    fn an_over_nested_tag_is_rejected_rather_than_panicking() {
        let depth = 200;
        let tag = format!("{}1{}", "{\"a\":".repeat(depth), "}".repeat(depth));
        let wire = format!(r#"{{"xgrammar":{{"schema_version":1,"tag":{tag}}}}}"#);
        let sent = GrammarPayload::from_slice(wire.as_bytes()).expect("the wire admits it");
        let err = decode_payload(&sent, VOCAB).unwrap_err();
        assert!(matches!(err, GrammarError::Compile(m) if m.contains("cannot be scanned")));
    }

    #[test]
    fn an_out_of_range_edge_id_is_rejected() {
        let document = json!({
            "type": "structural_tag",
            "format": {"type": "token", "token": 300}
        });
        let err = decode_payload(&payload(&document), VOCAB).unwrap_err();
        assert!(matches!(err, GrammarError::Compile(m) if m.contains("out of range")));
    }

    /// An id no token can carry would hold the gate closed forever.
    #[test]
    fn an_out_of_range_gate_id_is_rejected() {
        let sent = GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION,
            tag: StructuralTag::from_value(&gemma_document()),
            gate: Gate {
                trigger: vec![TokenId(300)],
                ..Gate::default()
            },
        };
        let err = decode_payload(&sent, VOCAB).unwrap_err();
        assert!(matches!(err, GrammarError::Compile(m) if m.contains("gate id")));
    }

    /// An id in both roles would swallow the structure's opening token, so
    /// enforcement starts one token late.
    #[test]
    fn a_gate_id_in_both_roles_is_rejected() {
        let sent = GrammarPayload::Xgrammar {
            schema_version: XGRAMMAR_SCHEMA_VERSION,
            tag: StructuralTag::from_value(&gemma_document()),
            gate: Gate {
                suspend_until: vec![TokenId(7), TokenId(9)],
                trigger: vec![TokenId(9)],
            },
        };
        let err = decode_payload(&sent, VOCAB).unwrap_err();
        assert!(matches!(err, GrammarError::Compile(m) if m.contains("both")));
    }

    #[test]
    fn effective_stop_ids_drop_the_atomic_edges() {
        let sent = payload(&gemma_document());
        let decoded = decode_payload(&sent, VOCAB).expect("decodes");
        // 49 is both a model stop and this grammar's close marker; 1 is only a stop.
        let stops = [TokenId(49), TokenId(1)];
        assert_eq!(decoded.effective_stop_ids(&stops), vec![TokenId(1)]);
    }

    #[test]
    fn effective_stop_ids_keep_every_stop_when_there_are_no_edges() {
        let document = json!({
            "type": "structural_tag",
            "format": {"type": "const_string", "value": "x"}
        });
        let sent = payload(&document);
        let decoded = decode_payload(&sent, VOCAB).expect("decodes");
        assert!(decoded.atomic_edges.is_empty());
        let stops = [TokenId(2), TokenId(1)];
        assert_eq!(
            decoded.effective_stop_ids(&stops),
            vec![TokenId(1), TokenId(2)]
        );
    }

    #[test]
    fn effective_stop_ids_can_be_empty_when_every_stop_is_structural() {
        let sent = payload(&gemma_document());
        let decoded = decode_payload(&sent, VOCAB).expect("decodes");
        assert!(
            decoded
                .effective_stop_ids(&[TokenId(48), TokenId(49)])
                .is_empty()
        );
    }

    #[test]
    fn a_token_field_that_is_not_an_id_is_rejected() {
        for bad in [json!(48.0), json!(-1), json!("48"), json!(4_294_967_296u64)] {
            let document = json!({
                "type": "structural_tag",
                "format": {"type": "token", "token": bad}
            });
            let sent = payload(&document);
            let err = decode_payload(&sent, VOCAB).unwrap_err();
            assert!(
                matches!(err, GrammarError::Compile(ref m) if m.contains("not a vocabulary index")),
                "{bad} must reject, got {err:?}"
            );
        }
    }

    /// A dropped edge leaves a live structural id classified as a stop, so the
    /// missing field errors rather than skipping.
    #[test]
    fn a_token_node_without_a_token_field_is_rejected() {
        let document = json!({
            "type": "structural_tag",
            "format": {"type": "token"}
        });
        let sent = payload(&document);
        let err = decode_payload(&sent, VOCAB).unwrap_err();
        assert!(
            matches!(err, GrammarError::Compile(ref m) if m.contains("carries no token id")),
            "got {err:?}"
        );
    }

    #[test]
    fn a_scalar_trigger_tokens_is_rejected() {
        let document = json!({
            "type": "structural_tag",
            "format": {"type": "token_triggered_tags", "trigger_tokens": 48, "tags": []}
        });
        let sent = payload(&document);
        let err = decode_payload(&sent, VOCAB).unwrap_err();
        assert!(matches!(err, GrammarError::Compile(m) if m.contains("expected an array")));
    }

    #[test]
    fn a_string_delimiter_token_is_an_edge() {
        // A key-value surface swaps the JSON quote for a token, which the model
        // must be able to emit.
        let document = json!({
            "type": "structural_tag",
            "format": {
                "type": "json_schema",
                "style": "json",
                "json_schema": {"type": "object"},
                "string_value_delimiter_token": 77,
                "string_value_exclude_tokens": [78]
            }
        });
        assert_eq!(edges(&document), vec![77], "an exclusion is not an edge");
    }

    #[test]
    fn effective_stop_ids_are_sorted_and_deduplicated() {
        let sent = payload(&gemma_document());
        let decoded = decode_payload(&sent, VOCAB).expect("decodes");
        let stops = [TokenId(5), TokenId(1), TokenId(5)];
        assert_eq!(
            decoded.effective_stop_ids(&stops),
            vec![TokenId(1), TokenId(5)]
        );
    }

    /// A tag whose one format is `schema` under a node of type `node_type`.
    fn schema_document(node_type: &str, schema: Value) -> Value {
        json!({
            "type": "structural_tag",
            "format": {"type": node_type, "json_schema": schema}
        })
    }

    /// `links` definitions, each an object whose one property refers to the
    /// next, named by `name`. The walk counts three levels per link (the
    /// definition, its `properties`, the referring property), enters the first
    /// through `$defs`, and ends on a property object: `3 * links + 2` levels.
    fn chain(links: usize, name: impl Fn(usize) -> (String, String)) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..links {
            let (key, _) = name(i);
            let next = if i + 1 < links {
                json!({"$ref": name(i + 1).1})
            } else {
                json!({"type": "string"})
            };
            defs.insert(key, json!({"type": "object", "properties": {"next": next}}));
        }
        json!({"$ref": name(0).1, "$defs": defs})
    }

    fn plain(i: usize) -> (String, String) {
        (format!("d{i}"), format!("#/$defs/d{i}"))
    }

    fn decodes(document: &Value) -> Result<(), GrammarError> {
        decode_payload(&payload(document), VOCAB).map(drop)
    }

    #[test]
    fn a_reference_chain_past_the_depth_bound_is_refused() {
        // 341 links reach 1,025 levels; written out inline the same schema
        // would fail the reparse long before.
        let err = decodes(&schema_document("json_schema", chain(341, plain)))
            .expect_err("too deep once expanded");
        assert!(
            matches!(&err, GrammarError::Compile(m) if m.contains("$refs are expanded")),
            "{err:?}"
        );
        decodes(&schema_document("json_schema", chain(340, plain)))
            .expect("1,022 levels fit the bound");
    }

    #[test]
    fn instance_data_counts_toward_the_bound() {
        // 340 links reach 1,022 levels; the const value adds three more.
        let mut schema = chain(340, plain);
        schema["$defs"]["d339"]["properties"]["next"] = json!({"const": {"a": {"b": {}}}});
        assert!(decodes(&schema_document("json_schema", schema)).is_err());
    }

    #[test]
    fn a_host_refuses_exactly_what_decode_refuses() {
        for (links, refused) in [(341, true), (340, false)] {
            let sent = payload(&schema_document("json_schema", chain(links, plain)));
            assert_eq!(
                check_schema_depths(&sent).is_err(),
                refused,
                "{links} links"
            );
            assert_eq!(
                decodes(&schema_document("json_schema", chain(links, plain))).is_err(),
                refused
            );
        }
    }

    #[test]
    fn a_qwen_xml_parameter_schema_is_bounded_too() {
        assert!(decodes(&schema_document("qwen_xml_parameter", chain(341, plain))).is_err());
    }

    #[test]
    fn an_escaped_pointer_is_followed() {
        // `~1` is `/`, `~0` is `~`, and the fragment is percent-decoded first.
        let escaped = |i: usize| (format!("a/b~{i}"), format!("#/$defs/a~1b%7E0{i}"));
        assert!(decodes(&schema_document("json_schema", chain(341, escaped))).is_err());
        decodes(&schema_document("json_schema", chain(340, escaped))).expect("fits");
    }

    #[test]
    fn a_recursive_schema_is_admitted() {
        // xgrammar turns a reference back into its own expansion into a rule
        // reference, so recursion adds no depth.
        let tree = json!({
            "$ref": "#/$defs/node",
            "$defs": {"node": {
                "type": "object",
                "properties": {
                    "children": {"type": "array", "items": {"$ref": "#/$defs/node"}},
                    "root": {"$ref": "#"}
                }
            }}
        });
        decodes(&schema_document("json_schema", tree)).expect("recursion is not depth");
    }

    #[test]
    fn a_shared_definition_is_expanded_once() {
        // Each level refers to the next twice: 2^40 paths if every reference
        // were walked, 40 expansions with each URI expanded once.
        let mut defs = serde_json::Map::new();
        for i in 0..40 {
            let next = if i + 1 < 40 {
                json!({"$ref": format!("#/$defs/d{}", i + 1)})
            } else {
                json!({"type": "integer"})
            };
            defs.insert(
                format!("d{i}"),
                json!({"type": "object", "properties": {"left": next, "right": next}}),
            );
        }
        let schema = json!({"$ref": "#/$defs/d0", "$defs": defs});
        decodes(&schema_document("json_schema", schema)).expect("shallow, and linear");
    }

    /// The object and array nodes under `node`, each of which the walk
    /// reads at most once.
    fn containers(node: &Value) -> usize {
        match node {
            Value::Array(items) => 1 + items.iter().map(containers).sum::<usize>(),
            Value::Object(map) => 1 + map.values().map(containers).sum::<usize>(),
            _ => 0,
        }
    }

    /// The bound and how many nodes the walk read to reach it.
    fn walked(schema: &Value) -> (Result<usize, GrammarError>, usize) {
        let graph = SchemaGraph::new(schema);
        let height = graph.depth_bound(Converter::Json).and_then(|bound| {
            if bound > MAX_SCHEMA_DEPTH {
                Err(too_deep())
            } else {
                Ok(bound)
            }
        });
        // Each container is one node, walked once.
        (height, containers(schema))
    }

    #[test]
    fn spellings_of_one_definition_are_walked_once() {
        // 400 properties, each naming one 400-property definition through a
        // different percent-encoding of its pointer. Expanding the definition
        // once per spelling walks it 400 times.
        const NAME: &str = "abcdefghi";
        let spelling = |i: usize| {
            let key: String = NAME
                .bytes()
                .enumerate()
                .map(|(bit, byte)| {
                    if i >> bit & 1 == 1 {
                        format!("%{byte:02X}")
                    } else {
                        char::from(byte).to_string()
                    }
                })
                .collect();
            format!("#/$defs/{key}")
        };
        let wide: serde_json::Map<String, Value> = (0..400)
            .map(|i| (format!("p{i}"), json!({"type": "string"})))
            .collect();
        let uses: serde_json::Map<String, Value> = (0..400)
            .map(|i| (format!("u{i}"), json!({"$ref": spelling(i)})))
            .collect();
        let schema = json!({
            "type": "object",
            "properties": uses,
            "$defs": {NAME: {"type": "object", "properties": wide}},
        });

        let (height, walked) = walked(&schema);

        height.expect("shallow");
        assert!(
            walked <= containers(&schema),
            "walked {walked} nodes of {}",
            containers(&schema)
        );
    }

    #[test]
    fn nested_definitions_are_walked_once() {
        // Every prefix of a 60-deep path is a target, and the innermost holds
        // a wide object: walking each target's subtree whole reads that object
        // 60 times.
        let wide: serde_json::Map<String, Value> = (0..400)
            .map(|i| (format!("p{i}"), json!({"type": "string"})))
            .collect();
        let mut nested = json!({"type": "object", "properties": wide});
        for _ in 0..60 {
            nested = json!({"n": nested});
        }
        let uses: serde_json::Map<String, Value> = (1..=60)
            .map(|depth| {
                let pointer = "/n".repeat(depth);
                (
                    format!("u{depth}"),
                    json!({"$ref": format!("#/$defs/x{pointer}")}),
                )
            })
            .collect();
        let schema = json!({"properties": uses, "$defs": {"x": nested}});

        let (height, walked) = walked(&schema);

        height.expect("within the bound");
        assert!(
            walked <= containers(&schema),
            "walked {walked} nodes of {}",
            containers(&schema)
        );
    }

    /// A tree whose nodes refer back to their definition through a second
    /// spelling, written with `$defs` after its use or before it.
    fn aliased_tree(defs_first: bool) -> Value {
        let defs = json!({"Node": {"type": "object", "properties": {
            "children": {"type": "array", "items": {"$ref": "#/%24defs/Node"}},
            "name": {"type": "string"}
        }}});
        let uses = json!({"root": {"$ref": "#/$defs/Node"}});
        let mut schema = serde_json::Map::new();
        schema.insert("type".into(), json!("object"));
        if defs_first {
            schema.insert("$defs".into(), defs);
            schema.insert("properties".into(), uses);
        } else {
            schema.insert("properties".into(), uses);
            schema.insert("$defs".into(), defs);
        }
        Value::Object(schema)
    }

    #[test]
    fn a_definition_reentered_through_a_second_spelling_is_admitted_in_either_order() {
        // xgrammar compiles this: `Node` nests once more under its second
        // spelling, then refers back as a rule.
        let heights: Vec<usize> = [false, true]
            .into_iter()
            .map(|defs_first| {
                let schema = aliased_tree(defs_first);
                decodes(&schema_document("json_schema", schema.clone())).expect("compiles");
                walked(&schema).0.expect("shallow")
            })
            .collect();
        assert_eq!(heights[0], heights[1], "key order changes nothing");
    }

    /// A definition that refers back to itself through `spellings` different
    /// spellings, each three levels below it, beside `wide` plain properties.
    fn unrolled(spellings: usize, wide: usize, defs_first: bool) -> Value {
        const NAME: &str = "abcdefghij";
        let spelling = |i: usize| {
            let key: String = NAME
                .bytes()
                .enumerate()
                .map(|(bit, byte)| {
                    if i >> bit & 1 == 1 {
                        format!("%{byte:02X}")
                    } else {
                        char::from(byte).to_string()
                    }
                })
                .collect();
            format!("#/$defs/{key}")
        };
        let mut properties: serde_json::Map<String, Value> = (0..spellings)
            .map(|i| (format!("r{i}"), json!({"$ref": spelling(i)})))
            .collect();
        properties.extend((0..wide).map(|i| (format!("p{i}"), json!({"type": "string"}))));
        let defs = json!({NAME: {"type": "object", "properties": properties}});
        let mut schema = serde_json::Map::new();
        if defs_first {
            schema.insert("$defs".into(), defs);
            schema.insert("$ref".into(), json!(spelling(0)));
        } else {
            schema.insert("$ref".into(), json!(spelling(0)));
            schema.insert("$defs".into(), defs);
        }
        Value::Object(schema)
    }

    #[test]
    fn an_unrolling_past_the_bound_is_refused_in_one_pass() {
        // Each extra spelling nests the definition two levels deeper: 100
        // spellings fit the bound, 600 do not. Walking every unrolled pass
        // would read the 2,000 wide properties once per spelling.
        for defs_first in [false, true] {
            let fits = unrolled(100, 2_000, defs_first);
            let (height, visited) = walked(&fits);
            height.expect("200 levels of unrolling fit");
            assert!(visited <= containers(&fits), "walked {visited}");

            let past = unrolled(600, 2_000, defs_first);
            let (height, visited) = walked(&past);
            assert!(height.is_err(), "defs_first={defs_first}");
            assert!(visited <= containers(&past), "walked {visited}");
        }
    }

    /// A walk that expands each URI once and reuses its first height wherever
    /// it recurs, walking every pass a new spelling unrolls, so it costs the
    /// schema's size once per spelling. The bound must never charge less.
    struct Unrolling<'a> {
        root: &'a Value,
        expanded: HashMap<&'a str, usize>,
        expanding: std::collections::HashSet<&'a str>,
    }

    impl<'a> Unrolling<'a> {
        fn height(&mut self, node: &'a Value) -> usize {
            let children: Vec<(Option<&'a str>, &'a Value)> = match node {
                Value::Array(items) => items.iter().map(|item| (None, item)).collect(),
                Value::Object(map) => map.iter().map(|(k, v)| (Some(k.as_str()), v)).collect(),
                _ => return 0,
            };
            let mut below = 0;
            for (key, child) in children {
                let height = match (key, child) {
                    (Some("$ref"), Value::String(uri)) => self.reference(uri),
                    _ => self.height(child),
                };
                below = below.max(height);
            }
            below + 1
        }

        fn reference(&mut self, uri: &'a str) -> usize {
            if self.expanding.contains(uri) {
                return 0;
            }
            if let Some(&height) = self.expanded.get(uri) {
                return height;
            }
            let Some(target) = resolve_local_ref(self.root, uri) else {
                return 0;
            };
            self.expanding.insert(uri);
            let height = self.height(target);
            self.expanding.remove(uri);
            self.expanded.insert(uri, height);
            height
        }
    }

    /// Every expansion order at once: no height is reused, so each `$ref`
    /// expands again wherever its URI is not already being expanded. The
    /// deepest nesting any order of xgrammar's converter can reach, at a cost
    /// exponential in the references.
    fn deepest(root: &Value, node: &Value, expanding: &mut Vec<String>) -> usize {
        let children: Vec<(Option<&str>, &Value)> = match node {
            Value::Array(items) => items.iter().map(|item| (None, item)).collect(),
            Value::Object(map) => map.iter().map(|(k, v)| (Some(k.as_str()), v)).collect(),
            _ => return 0,
        };
        let mut below = 0;
        for (key, child) in children {
            let height = match (key, child) {
                (Some("$ref"), Value::String(uri)) if !expanding.contains(uri) => {
                    match resolve_local_ref(root, uri) {
                        Some(target) => {
                            expanding.push(uri.clone());
                            let height = deepest(root, target, expanding);
                            expanding.pop();
                            height
                        }
                        None => 0,
                    }
                }
                (Some("$ref"), Value::String(_)) => 0,
                _ => deepest(root, child, expanding),
            };
            below = below.max(height);
        }
        below + 1
    }

    #[test]
    fn a_self_referring_definition_is_charged_at_least_its_deepest_expansion_order() {
        // Small random schemas of one definition that refers to itself through
        // several spellings, used through several more, in both key orders.
        // The bound is never less than the deepest nesting any expansion order
        // reaches, nor than `Unrolling` charges, whatever the key order.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % bound as u64).expect("small")
        };
        let spellings = ["#/$defs/d", "#/%24defs/d", "#/$d%65fs/d", "#/$defs/%64"];
        for _ in 0..2_000 {
            let node = |next: &mut dyn FnMut(usize) -> usize| -> Value {
                let mut properties = serde_json::Map::new();
                for p in 0..1 + next(3) {
                    let mut value = match next(3) {
                        0 => json!({"type": "string"}),
                        _ => json!({"$ref": spellings[next(4)]}),
                    };
                    for _ in 0..next(3) {
                        value = if next(2) == 0 {
                            json!({"type": "array", "items": value})
                        } else {
                            json!({"type": "object", "properties": {"x": value}})
                        };
                    }
                    properties.insert(format!("p{p}"), value);
                }
                json!({"type": "object", "properties": properties})
            };
            let defs = json!({"d": node(&mut next)});
            let uses = node(&mut next);
            for defs_first in [false, true] {
                let mut schema = serde_json::Map::new();
                if defs_first {
                    schema.insert("$defs".into(), defs.clone());
                    schema.insert("properties".into(), uses["properties"].clone());
                } else {
                    schema.insert("properties".into(), uses["properties"].clone());
                    schema.insert("$defs".into(), defs.clone());
                }
                let schema = Value::Object(schema);
                let before = Unrolling {
                    root: &schema,
                    expanded: HashMap::new(),
                    expanding: std::collections::HashSet::new(),
                }
                .height(&schema);
                let now = walked(&schema).0.expect("small");
                let most = deepest(&schema, &schema, &mut Vec::new());
                assert!(most <= now, "{most} > {now}: {schema}");
                assert!(before <= now, "{before} > {now}: {schema}");
            }
        }
    }

    /// `definitions` definitions, each `nesting` objects deep. The innermost
    /// refers back to its own definition and on to the innermost object of
    /// the next one, by a pointer into its middle; the root starts at the
    /// innermost object of the first. A pointer into a definition that the
    /// walk last saw with its own `$ref` cut must still expand it whole, as
    /// xgrammar does.
    fn chained_through_interiors(definitions: usize, nesting: usize, defs_first: bool) -> Value {
        let interior = |i: usize| format!("#/$defs/A{i}{}", "/properties/a".repeat(nesting - 1));
        let mut defs = serde_json::Map::new();
        for i in (1..=definitions).rev() {
            let mut node = json!({"type": "object", "properties": {
                "back": {"$ref": format!("#/$defs/A{i}")},
                "next": {"$ref": interior(i + 1)}
            }});
            for _ in 1..nesting {
                node = json!({"type": "object", "properties": {"a": node}});
            }
            defs.insert(format!("A{i}"), node);
        }
        let uses = json!({"start": {"$ref": interior(1)}});
        let mut schema = serde_json::Map::new();
        if defs_first {
            schema.insert("$defs".into(), Value::Object(defs));
            schema.insert("type".into(), json!("object"));
            schema.insert("properties".into(), uses);
        } else {
            schema.insert("type".into(), json!("object"));
            schema.insert("properties".into(), uses);
            schema.insert("$defs".into(), Value::Object(defs));
        }
        Value::Object(schema)
    }

    #[test]
    fn definitions_chained_through_their_interiors_are_refused_in_either_order() {
        // Each definition expands whole from a pointer into its middle, so the
        // converter nests about 110 levels per definition: past 16 MiB of stack
        // at 160 definitions.
        for defs_first in [false, true] {
            let schema = chained_through_interiors(160, 55, defs_first);
            let err = decodes(&schema_document("json_schema", schema)).expect_err("too deep");
            assert!(
                matches!(&err, GrammarError::Compile(m) if m.contains("$refs are expanded")),
                "{err:?}"
            );
        }
    }

    #[test]
    fn a_cycle_of_definitions_is_charged_at_least_its_deepest_expansion_order() {
        // As above, with up to three definitions that refer to each other.
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = |bound: usize| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            usize::try_from(state % bound as u64).expect("small")
        };
        let spellings = [
            "#/$defs/d{}",
            "#/%24defs/d{}",
            "#/$d%65fs/d{}",
            "#/$defs/%64{}",
        ];
        for _ in 0..1_000 {
            let definitions = 2 + next(2);
            let node = |next: &mut dyn FnMut(usize) -> usize| -> Value {
                let mut properties = serde_json::Map::new();
                for p in 0..1 + next(3) {
                    let mut value = match next(3) {
                        0 => json!({"type": "string"}),
                        _ => {
                            let uri =
                                spellings[next(4)].replace("{}", &next(definitions).to_string());
                            json!({"$ref": uri})
                        }
                    };
                    for _ in 0..next(3) {
                        value = json!({"type": "object", "properties": {"x": value}});
                    }
                    properties.insert(format!("p{p}"), value);
                }
                json!({"type": "object", "properties": properties})
            };
            let defs: serde_json::Map<String, Value> = (0..definitions)
                .map(|i| (format!("d{i}"), node(&mut next)))
                .collect();
            let uses = node(&mut next);
            let schema = json!({"properties": uses["properties"], "$defs": defs});
            let now = walked(&schema).0.expect("small");
            let most = deepest(&schema, &schema, &mut Vec::new());
            let before = Unrolling {
                root: &schema,
                expanded: HashMap::new(),
                expanding: std::collections::HashSet::new(),
            }
            .height(&schema);
            assert!(most <= now, "{most} > {now}: {schema}");
            assert!(before <= now, "{before} > {now}: {schema}");
        }
    }

    #[test]
    fn an_xml_style_charges_each_uri_three_times() {
        // The XML converter keys a URI apart at the root object, below it, and
        // in a JSON leaf, so a recursive definition can nest two more times.
        let tree = json!({
            "$ref": "#/$defs/node",
            "$defs": {"node": {"type": "object", "properties": {
                "children": {"type": "array", "items": {"$ref": "#/$defs/node"}}
            }}}
        });
        let graph = SchemaGraph::new(&tree);
        let (json, xml) = (
            graph.depth_bound(Converter::Json).expect("bounded"),
            graph.depth_bound(Converter::Xml).expect("bounded"),
        );
        // The cycle is node, properties, children, items: three levels of
        // descent and one for the reference.
        assert_eq!(xml, json + 2 * 4);
        for (node, converter) in [
            (json!({"type": "json_schema"}), Converter::Json),
            (
                json!({"type": "json_schema", "style": "json"}),
                Converter::Json,
            ),
            (
                json!({"type": "json_schema", "style": "qwen_xml"}),
                Converter::Xml,
            ),
            (json!({"type": "qwen_xml_parameter"}), Converter::Xml),
        ] {
            assert_eq!(Converter::of(node.as_object().expect("object")), converter);
        }
    }

    /// pydantic v1's recursive model: a self-referring field with a
    /// description is a one-member `allOf`, which xgrammar copies in by value.
    fn pydantic_v1_node(defs_first: bool, optional: bool) -> Value {
        let parent =
            json!({"description": "the parent", "allOf": [{"$ref": "#/definitions/Node"}]});
        let parent = if optional {
            json!({"anyOf": [parent, {"type": "null"}]})
        } else {
            parent
        };
        let node = json!({"title": "Node", "type": "object", "properties": {
            "name": {"type": "string"}, "parent": parent
        }});
        let mut schema = serde_json::Map::new();
        if defs_first {
            schema.insert("definitions".into(), json!({"Node": node}));
        }
        schema.extend(node.as_object().expect("object").clone());
        if !defs_first {
            schema.insert("definitions".into(), json!({"Node": node}));
        }
        Value::Object(schema)
    }

    #[test]
    fn an_allof_that_copies_in_its_own_definition_is_refused_in_either_order() {
        let mut schemas = Vec::new();
        for defs_first in [false, true] {
            for optional in [false, true] {
                schemas.push(pydantic_v1_node(defs_first, optional));
            }
            let x = json!({"x": {"allOf": [{"$ref": "#"}]}});
            schemas.push(if defs_first {
                json!({"properties": x, "type": "object"})
            } else {
                json!({"type": "object", "properties": x})
            });
        }
        for schema in schemas {
            let err = decodes(&schema_document("json_schema", schema.clone())).expect_err("loops");
            assert!(
                matches!(&err, GrammarError::Compile(m) if m.contains("expands without end")),
                "{err:?}: {schema}"
            );
        }
    }

    #[test]
    fn an_allof_cycle_closed_by_a_plain_reference_is_bounded() {
        // `A` copies `B` in by value, but `B` reaches `A` through a `$ref`,
        // which the converter expands once and then reuses.
        let schema = json!({"$ref": "#/$defs/A", "$defs": {
            "A": {"type": "object", "properties": {"b": {"allOf": [{"$ref": "#/$defs/B"}]}}},
            "B": {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}}
        }});
        decodes(&schema_document("json_schema", schema)).expect("bounded");
        // An annotated member is still copied in; one with a constraint
        // beside the `$ref` is not, so it closes no by-value cycle.
        let constrained = json!({"$ref": "#/$defs/A", "$defs": {"A": {"type": "object",
            "properties": {"x": {"allOf": [{"$ref": "#/$defs/A", "minProperties": 1}]}}}}});
        decodes(&schema_document("json_schema", constrained)).expect("not inlined");
    }

    #[test]
    fn an_allof_chain_nests_by_value() {
        // Each link copies the next in: about five levels a link, like a
        // `$ref` chain, though no URI is recorded.
        let chain = |links: usize| {
            let mut defs = serde_json::Map::new();
            for i in 0..links {
                let next = if i + 1 < links {
                    json!({"description": "next", "allOf": [{"$ref": format!("#/$defs/d{}", i + 1)}]})
                } else {
                    json!({"type": "string"})
                };
                defs.insert(
                    format!("d{i}"),
                    json!({"type": "object", "properties": {"next": next}}),
                );
            }
            json!({"$ref": "#/$defs/d0", "$defs": defs})
        };
        decodes(&schema_document("json_schema", chain(150))).expect("fits");
        assert!(decodes(&schema_document("json_schema", chain(250))).is_err());
    }

    #[test]
    fn an_anyof_branch_is_charged_the_keywords_folded_into_it() {
        // `ParseAnyOf` parses the object's other keywords inside each branch,
        // two levels below where they are written; the hub that keeps the
        // fold linear charges one more.
        let deep = json!({"a": {"properties": {"b": {"type": "string"}}}});
        let plain = json!({"type": "object", "properties": deep});
        let folded = json!({"type": "object", "properties": deep, "anyOf": [{"required": ["a"]}]});
        let bound = |schema: &Value| {
            SchemaGraph::new(schema)
                .depth_bound(Converter::Json)
                .expect("bounded")
        };
        assert_eq!(bound(&folded), bound(&plain) + 3);
    }

    #[test]
    fn a_malformed_escape_is_followed_as_written() {
        // Without `reject_unsupported`, xgrammar resolves `#/$defs/d1%zz`
        // literally, so the chain is as deep as it reads.
        let mut defs = serde_json::Map::new();
        for i in 0..400 {
            defs.insert(
                format!("d{i}%zz"),
                json!({"type": "object", "properties": {"next": {"$ref": format!("#/$defs/d{}%zz", i + 1)}}}),
            );
        }
        let schema = json!({"$ref": "#/$defs/d0%zz", "$defs": defs});
        assert!(decodes(&schema_document("json_schema", schema)).is_err());
    }

    /// Every JSON value in `node`, scalars included.
    fn json_values(node: &Value) -> usize {
        1 + keyed_members(node)
            .map(|(_, member)| json_values(member))
            .sum::<usize>()
    }

    /// An object folding `siblings` containers into each of `branches`
    /// `anyOf` branches, and the same through `oneOf` with an `allOf` beside.
    fn folding(branches: usize, siblings: usize) -> Value {
        let mut schema: serde_json::Map<String, Value> = (0..siblings)
            .map(|i| (format!("x{i}"), json!({})))
            .collect();
        schema.insert("anyOf".into(), Value::Array(vec![json!({}); branches]));
        schema.insert("oneOf".into(), Value::Array(vec![json!({}); branches]));
        schema.insert(
            "allOf".into(),
            Value::Array(vec![json!({"$ref": "#/x0"}); siblings]),
        );
        Value::Object(schema)
    }

    #[test]
    fn the_graph_is_linear_in_the_schema_whatever_its_shape() {
        // Every edge kind is at most a constant per JSON value: members and
        // `$ref`s one each, `allOf` copies one per member, and each fold one per
        // branch plus one per folded keyword through its hub. A fold that gave
        // every branch an edge to every folded keyword was quadratic: this
        // schema's 300,000 values made 2.5 billion edges.
        let mut schemas = vec![
            folding(50_000, 50_000),
            unrolled(600, 2_000, true),
            chained_through_interiors(160, 55, true),
            aliased_tree(false),
            pydantic_v1_node(true, true),
            json!({"$ref": "#/$defs/d0", "$defs": {"d0": {"allOf": [{"$ref": "#/$defs/d0"}]}}}),
        ];
        schemas.push(chain(340, plain));
        for schema in &schemas {
            let values = json_values(schema);
            let graph = SchemaGraph::new(schema);
            assert!(
                graph.nodes <= 2 * values,
                "{} nodes for {values}",
                graph.nodes
            );
            assert!(
                graph.edges.len() <= 8 * values,
                "{} edges for {values}",
                graph.edges.len()
            );
            // The bound itself is linear in the graph; it only has to finish.
            drop(graph.depth_bound(Converter::Json));
        }
    }

    #[test]
    fn an_allof_copying_in_an_ancestor_through_its_defs_is_admitted() {
        // xgrammar never parses `$defs` as schema, so `Child` copying in the
        // root ends: the root reaches `Child` only through a `$ref`.
        let root = json!({"type": "object", "properties": {
            "name": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#/$defs/Child"}}
        }, "$defs": {"Child": {"allOf": [{"$ref": "#"}], "description": "a child"}}});
        let nested = json!({"$ref": "#/$defs/T", "$defs": {"T": {
            "type": "object",
            "properties": {"inner": {"$ref": "#/$defs/T/$defs/Inner"}},
            "$defs": {"Inner": {"allOf": [{"$ref": "#/$defs/T"}]}}
        }}});
        for schema in [root, nested] {
            decodes(&schema_document("json_schema", schema)).expect("ends");
        }
    }

    #[test]
    fn an_allof_inside_instance_data_is_not_a_copy() {
        // A `const` value is never parsed as schema, whatever keys it holds.
        let schema = json!({"type": "object", "properties": {"x": {
            "const": {"allOf": [{"$ref": "#"}]}
        }}});
        decodes(&schema_document("json_schema", schema)).expect("data, not schema");
    }

    /// The keywords xgrammar reads in a schema, and a neutral name, to name
    /// properties after: a property's name must never change the bound.
    const PROPERTY_NAMES: [&str; 28] = [
        "x",
        "const",
        "enum",
        "default",
        "examples",
        "$defs",
        "definitions",
        "allOf",
        "anyOf",
        "oneOf",
        "$ref",
        "items",
        "prefixItems",
        "properties",
        "patternProperties",
        "additionalProperties",
        "propertyNames",
        "dependentSchemas",
        "dependencies",
        "contains",
        "not",
        "if",
        "then",
        "else",
        "required",
        "type",
        "title",
        "$id",
    ];

    /// `schema` with the property `from` renamed `to` in every `properties`
    /// map, and in every `$ref` pointer through one; `None` where a map
    /// already has a property `to`.
    fn renamed(schema: &Value, from: &str, to: &str) -> Option<Value> {
        fn rename(node: &Value, from: &str, to: &str, names: bool) -> Option<Value> {
            Some(match node {
                Value::Array(items) => Value::Array(
                    items
                        .iter()
                        .map(|item| rename(item, from, to, false))
                        .collect::<Option<_>>()?,
                ),
                Value::Object(map) => {
                    if names && map.contains_key(from) && map.contains_key(to) {
                        return None;
                    }
                    let mut out = serde_json::Map::new();
                    for (key, value) in map {
                        let value = if key == "$ref"
                            && let Value::String(uri) = value
                        {
                            let segment = format!("/properties/{from}");
                            let parts: Vec<&str> = uri.split(&segment).collect();
                            let mut joined = parts[0].to_owned();
                            for part in &parts[1..] {
                                let whole = part.is_empty() || part.starts_with('/');
                                joined.push_str(&if whole {
                                    format!("/properties/{to}")
                                } else {
                                    segment.clone()
                                });
                                joined.push_str(part);
                            }
                            Value::String(joined)
                        } else {
                            rename(value, from, to, key == "properties")?
                        };
                        let key = if names && key == from {
                            to
                        } else {
                            key.as_str()
                        };
                        out.insert(key.to_owned(), value);
                    }
                    Value::Object(out)
                }
                other => other.clone(),
            })
        }
        rename(schema, from, to, false)
    }

    /// Up to `limit` property names `schema` uses.
    fn property_names(schema: &Value, limit: usize) -> Vec<String> {
        fn collect(node: &Value, names: &mut Vec<String>, limit: usize) {
            let Some(map) = node.as_object() else {
                if let Value::Array(items) = node {
                    items.iter().for_each(|item| collect(item, names, limit));
                }
                return;
            };
            for (key, value) in map {
                if key == "properties"
                    && let Some(properties) = value.as_object()
                {
                    for name in properties.keys() {
                        if names.len() < limit && !names.contains(name) {
                            names.push(name.clone());
                        }
                    }
                }
                collect(value, names, limit);
            }
        }
        let mut names = Vec::new();
        collect(schema, &mut names, limit);
        names
    }

    /// `definitions` definitions in one cycle, each reaching the next under
    /// `nesting` objects inside its property `x`.
    fn cycle_through_property(definitions: usize, nesting: usize) -> Value {
        let mut defs = serde_json::Map::new();
        for i in 0..definitions {
            let mut node = json!({"$ref": format!("#/$defs/D{}", (i + 1) % definitions)});
            for _ in 0..nesting {
                node = json!({"type": "object", "properties": {"y": node}});
            }
            defs.insert(
                format!("D{i}"),
                json!({"type": "object", "properties": {"x": node}}),
            );
        }
        json!({"$ref": "#/$defs/D0", "$defs": defs})
    }

    /// The adversarial families of every review round, at sizes that keep the
    /// fuzz below quick.
    fn adversarial_families() -> Vec<Value> {
        let mut schemas = vec![
            chain(60, plain),
            chain(341, plain),
            aliased_tree(false),
            aliased_tree(true),
            unrolled(50, 20, false),
            unrolled(600, 20, true),
            chained_through_interiors(4, 30, false),
            chained_through_interiors(20, 30, true),
            json!({"$ref": "#/$defs/A", "$defs": {"A": {"type": "object",
                "properties": {"x": {"description": "d", "allOf": [{"$ref": "#/$defs/A"}]}}}}}),
            json!({"type": "object", "properties": {"x": {"allOf": [{"$ref": "#"}]}}}),
            cycle_through_property(20, 2),
            cycle_through_property(60, 25),
            json!({"type": "object", "properties": {"const": {"allOf": [{"$ref": "#"}]}},
                "anyOf": [{"required": ["const"]}]}),
        ];
        for defs_first in [false, true] {
            for optional in [false, true] {
                schemas.push(pydantic_v1_node(defs_first, optional));
            }
        }
        schemas
    }

    #[test]
    fn a_property_is_charged_the_same_whatever_its_name() {
        // A property's name is user-chosen: one spelled like a keyword is
        // still a schema, so the bound and every refusal stay what they are
        // for a neutral name.
        for schema in adversarial_families() {
            let expected = walked(&schema).0.map_err(|error| error.to_string());
            for from in property_names(&schema, 3) {
                for to in PROPERTY_NAMES {
                    let Some(variant) = renamed(&schema, &from, to) else {
                        continue;
                    };
                    let actual = walked(&variant).0.map_err(|error| error.to_string());
                    assert_eq!(actual, expected, "{from} renamed {to}: {variant}");
                }
            }
        }
    }

    #[test]
    fn properties_named_like_keywords_are_schemas() {
        // A self-copy through a property named for instance data or for
        // definitions loops in the compiler like any other, and a cycle whose
        // depth sits under a property named `definitions` is as deep.
        for name in [
            "const",
            "enum",
            "default",
            "examples",
            "$defs",
            "definitions",
        ] {
            let copy = json!({"$ref": "#/$defs/A", "$defs": {"A": {"type": "object",
                "properties": {name: {"description": "d", "allOf": [{"$ref": "#/$defs/A"}]}}}}});
            let err = decodes(&schema_document("json_schema", copy)).expect_err(name);
            assert!(
                err.to_string().contains("expands without end"),
                "{name}: {err}"
            );
            let deep = renamed(&cycle_through_property(60, 25), "x", name).expect("renames");
            let err = decodes(&schema_document("json_schema", deep)).expect_err(name);
            assert!(
                err.to_string().contains("$refs are expanded"),
                "{name}: {err}"
            );
        }
    }

    /// An `anyOf` whose branch holds `depth` levels of its own `anyOf`, beside
    /// a sibling `oneOf`: the `oneOf` folds into the innermost branch, which
    /// the hubs connect back to the outer `anyOf` though the compiler never
    /// folds a union it has consumed.
    fn union_beside_nested_anyof(depth: usize) -> Value {
        let mut branch = json!({"required": ["a"]});
        for _ in 0..depth {
            branch = json!({"anyOf": [branch, {"type": "object"}]});
        }
        json!({"type": "object",
            "properties": {"a": {"type": "string"}, "x": {"type": "string"}},
            "anyOf": [branch, {"type": "object"}],
            "oneOf": [{"required": ["x"]},
                      {"type": "object", "properties": {"y": {"type": "integer"}}}]})
    }

    /// An `anyOf` branch holding an inner `anyOf` of `width` branches beside a
    /// sibling `oneOf`, so the hubs close a cycle through every inner branch;
    /// `deep` nests one branch under that many more objects.
    fn wide_union_beside_oneof(width: usize, deep: Option<(usize, usize)>) -> Value {
        let mut branches: Vec<Value> = (0..width)
            .map(|i| json!({"properties": {"k": {"const": i}}}))
            .collect();
        if let Some((at, levels)) = deep {
            let mut node = json!({"type": "string"});
            for _ in 0..levels {
                node = json!({"type": "object", "properties": {"d": node}});
            }
            branches[at] = json!({"properties": {"d": node}});
        }
        json!({"type": "object",
            "properties": {"k": {"type": "integer"}, "x": {"type": "string"}},
            "anyOf": [{"anyOf": branches}, {"type": "object"}],
            "oneOf": [{"required": ["x"]}, {"properties": {"y": {"type": "integer"}}}]})
    }

    #[test]
    fn a_wide_union_on_a_fold_cycle_is_charged_one_branch() {
        // One stack enters one branch of a union, so 1,100 alternatives cost
        // what one does, and the deepest of them is still charged.
        let bound = |schema: &Value| {
            SchemaGraph::new(schema)
                .depth_bound(Converter::Json)
                .expect("bounded")
        };
        let narrow = bound(&wide_union_beside_oneof(2, None));
        assert_eq!(bound(&wide_union_beside_oneof(1_100, None)), narrow);
        let deep = bound(&wide_union_beside_oneof(1_100, Some((700, 40))));
        // 40 nested objects are 80 levels below the branch's `properties`.
        assert!(deep >= narrow + 80, "{deep} against {narrow}");
        assert_eq!(deep, bound(&wide_union_beside_oneof(2, Some((1, 40)))));
    }

    /// pydantic v1's recursive models, each describing its link to the next,
    /// which it writes as a one-member `allOf`, or with a plain `$ref` when
    /// `wrapped` is off; every model also lists children of the first.
    fn described_chain(models: usize, wrapped: bool, defs_first: bool) -> Value {
        let mut definitions = serde_json::Map::new();
        for i in 0..models {
            let mut properties = serde_json::Map::new();
            properties.insert("name".into(), json!({"type": "string"}));
            properties.insert(
                "children".into(),
                json!({"type": "array", "items": {"$ref": "#/definitions/M0"}}),
            );
            if i + 1 < models {
                let next = format!("#/definitions/M{}", i + 1);
                properties.insert(
                    "next".into(),
                    if wrapped {
                        json!({"description": "the next one", "allOf": [{"$ref": next}]})
                    } else {
                        json!({"description": "the next one", "$ref": next})
                    },
                );
            }
            definitions.insert(
                format!("M{i}"),
                json!({"type": "object", "properties": properties}),
            );
        }
        let root = json!({"root": {"$ref": "#/definitions/M0"}});
        if defs_first {
            json!({"definitions": definitions, "type": "object", "properties": root})
        } else {
            json!({"type": "object", "properties": root, "definitions": definitions})
        }
    }

    #[test]
    fn a_chain_of_described_models_is_charged_like_plain_references() {
        // `MergeAllOf` copies a one-member `allOf` in by value, once: it is not
        // a `$ref` expansion to charge on top of the copy. A few dozen models
        // fit in either key order, whatever `reject_unsupported` says.
        let bound = |schema: &Value| {
            SchemaGraph::new(schema)
                .depth_bound(Converter::Json)
                .expect("bounded")
        };
        for models in [30, 60] {
            for defs_first in [false, true] {
                let wrapped = described_chain(models, true, defs_first);
                for strict in [false, true] {
                    let tag = json!({"type": "structural_tag", "format": {
                        "type": "json_schema", "json_schema": wrapped,
                        "reject_unsupported": strict
                    }});
                    decodes(&tag).expect("a few dozen models fit");
                }
                // The copy is charged by value, two levels per link deeper
                // than a `$ref` for the fallback that parses the member, and a
                // re-entry through `children` is charged the copied chain; a
                // `$ref` per link was charged the chain once per link.
                let plain = bound(&described_chain(models, false, defs_first));
                let copied = bound(&wrapped);
                assert!(copied <= 3 * plain, "{copied} against {plain}");
            }
        }
    }

    #[test]
    fn unions_side_by_side_fold_without_a_cycle() {
        // `anyOf` dispatches first and folds the sibling `oneOf` into each
        // branch; that `oneOf` then folds the branch, never the `anyOf`, so the
        // compiler stops. Nested and `allOf` neighbours stop too.
        let schemas = [
            json!({"type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"},
                               "x": {"type": "string"}, "y": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"required": ["b"]}],
                "oneOf": [{"required": ["x"]}, {"required": ["y"]}]}),
            json!({"type": "object", "properties": {"a": {"type": "string"}},
                "anyOf": [{"anyOf": [{"required": ["a"]}, {"type": "object"}]}, {"type": "object"}]}),
            json!({"type": "object", "properties": {"a": {"type": "string"}},
                "anyOf": [{"required": ["a"]}, {"type": "object"}],
                "allOf": [{"$ref": "#/$defs/B"}],
                "$defs": {"B": {"type": "object", "properties": {"b": {"type": "string"}}}}}),
            union_beside_nested_anyof(1),
            union_beside_nested_anyof(3),
            wide_union_beside_oneof(1_100, None),
        ];
        for schema in schemas {
            if let Err(error) = decodes(&schema_document("json_schema", schema.clone())) {
                panic!("{schema}: {error}");
            }
        }
    }

    #[test]
    fn a_branch_is_charged_every_base_it_is_folded_with() {
        let bound = |schema: &Value| {
            SchemaGraph::new(schema)
                .depth_bound(Converter::Json)
                .expect("bounded")
        };
        let deep = json!({"a": {"properties": {"b": {"properties": {"c": {"type": "string"}}}}}});
        // A nested union's branches see the outer base too: two levels for the
        // inner fold and one for the inner hub.
        let single = json!({"properties": deep, "anyOf": [{"required": ["a"]}]});
        let nested = json!({"properties": deep, "anyOf": [{"anyOf": [{"required": ["a"]}]}]});
        assert_eq!(bound(&nested), bound(&single) + 3);
        // A `oneOf` beside an `anyOf` sees each `anyOf` branch's keywords.
        let beside = json!({"anyOf": [{"properties": deep}], "oneOf": [{"required": ["a"]}]});
        let alone = json!({"anyOf": [{"properties": deep}]});
        assert!(bound(&beside) > bound(&alone));
    }

    #[test]
    fn an_unresolvable_reference_is_left_to_the_converter() {
        let schema = json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}});
        decodes(&schema_document("json_schema", schema)).expect("not this walk's error");
    }
}

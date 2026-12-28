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

//! The union base fold: an `anyOf` or `oneOf` whose base keywords the
//! converter's `ParseAnyOf` refuses to fold into the branches, folded here
//! instead, as the converter's permissive mode folds it.
//!
//! `ParseAnyOf` conjoins the node's other constraint keywords (the base)
//! with each branch by copying them into the branch. In strict mode it
//! refuses three cases: a key both sides set, a flatten that would let one
//! side's closing `additionalProperties` (or `items`) admit names the other
//! side declares, and an exclusive keyword (`$ref`, `const`, `enum`) beside
//! the other side's constraints. Its permissive mode folds anyway, the
//! branch winning a key both set. This pass writes that fold into the
//! schema, so the node reaches the converter as a union with no base and
//! each branch is parsed on its own.
//!
//! The fold only widens. A key the base alone sets is copied, which is the
//! conjunction. A key both sides set keeps the branch's value, except
//! `required`, whose union is the conjunction, and `properties`, whose names
//! are joined with the branch's schema kept for a name both declare. Where
//! one side owns an exclusive keyword beside the other's constraints, the
//! branch wins either way: a branch's exclusive keyword drops the base, and a
//! base's exclusive keyword goes beside a constraining branch. Where any of
//! these widens past the conjunction, the fold is reported.

use std::collections::BTreeMap;

use serde_json::{Map, Value};

use super::{
    Located, enclosing_group_roots, finite_values_are_exact, flatten_preserves_boundaries,
    has_applicator_keyword, is_no_constraint_keyword, join, read, rename_unprovable_one_of,
    resolve_walked, resolve_walked_mut, try_get_finite_values, union_admits,
};
use crate::plan::unenforceable::{DroppedConstraint, DroppedConstraintSource};

/// Why a union's base is folded into its branches.
const UNION_BASE_FOLD_REASON: &str = "the grammar compiler refuses this union's base keywords \
     beside its branches; the base is folded into each branch, the branch's own value \
     winning where both set a keyword";

/// The keywords the converter's dispatch takes ahead of every sibling.
const EXCLUSIVE_KEYWORDS: [&str; 3] = ["$ref", "const", "enum"];

/// How deep a fold recurses into the branches it wrote, each of which may
/// carry a union whose base just grew.
const MAX_FOLD_DEPTH: usize = 16;

/// The rename's inputs, carried into the renames a fold makes possible.
pub(super) struct RenameContext<'a> {
    pub(super) ref_members: &'a [(Vec<String>, Vec<String>)],
    pub(super) work: &'a mut i64,
}

/// Folds the base of the union at `pointer` into its branches where the
/// converter refuses the fold, then renames any unprovable `oneOf` in the
/// subtree the fold rewrote. A node an `allOf` group absorbs is left alone:
/// the converter merges the group before it reads the union, so the base it
/// folds is the group's, not the node's.
pub(super) fn fold_union_base(
    parameters: &mut Value,
    pointer: &[String],
    name: &str,
    tool: &str,
    report_exact: bool,
    rename: &mut RenameContext<'_>,
    dropped: &mut Vec<Located>,
) {
    if !enclosing_group_roots(parameters, pointer, rename.ref_members).is_empty() {
        return;
    }
    if !fold_at(parameters, pointer, name, tool, report_exact, dropped, 0) {
        return;
    }
    let mut one_ofs = Vec::new();
    if let Some(node) = resolve_walked(parameters, pointer) {
        one_of_positions(node, &mut pointer.to_vec(), name, &mut one_ofs);
    }
    for (position, position_name) in one_ofs.into_iter().rev() {
        rename_unprovable_one_of(
            parameters,
            &position,
            &position_name,
            tool,
            dropped,
            rename.ref_members,
            rename.work,
        );
    }
}

/// One fold, then the folds its rewritten branches need. Returns whether the
/// node was rewritten.
fn fold_at(
    parameters: &mut Value,
    pointer: &[String],
    name: &str,
    tool: &str,
    report_exact: bool,
    dropped: &mut Vec<Located>,
    depth: usize,
) -> bool {
    if depth > MAX_FOLD_DEPTH {
        return false;
    }
    let Some(object) = resolve_walked(parameters, pointer).and_then(Value::as_object) else {
        return false;
    };
    let Some(fold) = folded_union(object) else {
        return false;
    };
    let Some(object) = resolve_walked_mut(parameters, pointer).and_then(Value::as_object_mut)
    else {
        return false;
    };
    object.retain(|key, _| is_no_constraint_keyword(key));
    let count = fold.branches.len();
    object.insert(fold.keyword.to_string(), Value::Array(fold.branches));
    if !fold.exact || report_exact {
        let record = DroppedConstraint::new(
            DroppedConstraintSource::ToolParameters,
            tool.to_string(),
            name.to_string(),
            fold.keyword,
            UNION_BASE_FOLD_REASON,
        );
        dropped.push((pointer.to_vec(), record));
    }
    let mut branch = pointer.to_vec();
    branch.push(fold.keyword.to_string());
    for index in 0..count {
        branch.push(index.to_string());
        fold_at(
            parameters,
            &branch,
            &join(name, &index.to_string()),
            tool,
            report_exact,
            dropped,
            depth + 1,
        );
        branch.pop();
    }
    true
}

/// The fold one node takes.
#[derive(Debug, PartialEq)]
struct UnionFold {
    keyword: &'static str,
    branches: Vec<Value>,
    exact: bool,
}

/// The fold for `node`, or `None` where the converter folds it as declared
/// or where the node is not a plain union: a `$ref` or `allOf` beside it is
/// read first by the converter, and a node spelling both unions keeps one as
/// a base key. A `false` branch stays in place, as the converter drops it
/// itself, so the walk's pointers into later branches still name them; a
/// `true` branch becomes the base.
fn folded_union(node: &Map<String, Value>) -> Option<UnionFold> {
    if node.contains_key("$ref") || node.contains_key("allOf") {
        return None;
    }
    let keyword = match (
        node.get("anyOf").is_some_and(Value::is_array),
        node.get("oneOf").is_some_and(Value::is_array),
    ) {
        (true, false) if !node.contains_key("oneOf") => "anyOf",
        (false, true) if !node.contains_key("anyOf") => "oneOf",
        _ => return None,
    };
    let base: BTreeMap<String, &Value> = node
        .iter()
        .filter(|(key, _)| key.as_str() != keyword && !is_no_constraint_keyword(key))
        .map(|(key, value)| (key.clone(), value))
        .collect();
    if base.is_empty() {
        return None;
    }
    let declared = node.get(keyword)?.as_array()?;
    if union_admits(&base, declared) {
        return None;
    }
    let mut exact = true;
    let mut branches = Vec::with_capacity(declared.len());
    for branch in declared {
        branches.push(match branch {
            Value::Bool(false) => branch.clone(),
            Value::Bool(true) => Value::Object(
                base.iter()
                    .map(|(key, value)| (key.clone(), (*value).clone()))
                    .collect(),
            ),
            Value::Object(object) => {
                let (folded, branch_exact) = fold_branch(&base, object);
                exact &= branch_exact;
                Value::Object(folded)
            }
            // The converter refuses a branch that is no schema, folded or not.
            _ => return None,
        });
    }
    if branches
        .iter()
        .all(|branch| matches!(branch, Value::Bool(false)))
    {
        return None;
    }
    Some(UnionFold {
        keyword,
        branches,
        exact,
    })
}

/// `base` conjoined into `branch`, and whether the result is exactly the
/// conjunction.
fn fold_branch(
    base: &BTreeMap<String, &Value>,
    branch: &Map<String, Value>,
) -> (Map<String, Value>, bool) {
    if let Some(finite) = exact_finite_fold(base, branch) {
        return (finite, true);
    }
    if EXCLUSIVE_KEYWORDS
        .iter()
        .any(|key| branch.contains_key(*key))
    {
        // The dispatch reads the branch's own exclusive keyword and nothing
        // the base adds, and the base is not empty.
        return (branch.clone(), false);
    }
    let branch_constrains = branch.keys().any(|key| !is_no_constraint_keyword(key));
    let declared: BTreeMap<String, &Value> = branch
        .iter()
        .map(|(key, value)| (key.clone(), value))
        .collect();
    let mut exact = flatten_preserves_boundaries([base, &declared]);
    let mut folded = branch.clone();
    for (key, value) in base {
        if branch_constrains && EXCLUSIVE_KEYWORDS.contains(&key.as_str()) {
            exact = false;
            continue;
        }
        let Some(existing) = folded.get_mut(key) else {
            folded.insert(key.clone(), (*value).clone());
            continue;
        };
        if existing == *value {
            continue;
        }
        match (key.as_str(), existing, *value) {
            ("required", Value::Array(names), Value::Array(more)) => {
                for name in more {
                    if !names.contains(name) {
                        names.push(name.clone());
                    }
                }
            }
            ("properties", Value::Object(names), Value::Object(more)) => {
                for (name, schema) in more {
                    match names.get(name) {
                        None => {
                            names.insert(name.clone(), schema.clone());
                        }
                        Some(own) if own == schema => {}
                        Some(_) => exact = false,
                    }
                }
            }
            _ => exact = false,
        }
    }
    (folded, exact)
}

/// The fold of a side holding `const` or `enum` where every value meets
/// every other key of both sides, which the converter's dispatch takes as
/// written: the plain union of the two sides' keys, with no key set on both.
fn exact_finite_fold(
    base: &BTreeMap<String, &Value>,
    branch: &Map<String, Value>,
) -> Option<Map<String, Value>> {
    if branch.contains_key("$ref") || base.keys().any(|key| branch.contains_key(key)) {
        return None;
    }
    let mut folded = branch.clone();
    for (key, value) in base {
        folded.insert(key.clone(), (*value).clone());
    }
    if has_applicator_keyword(&folded) {
        return None;
    }
    let values = try_get_finite_values(&folded)?;
    finite_values_are_exact(&folded, &values).then_some(folded)
}

/// Every position in `node`'s subtree that carries a `oneOf` array, parents
/// first, with the pointer and report name the walk gives it. A folded node is
/// never the parameters object, so only a property or pattern key, a member
/// index and `propertyNames` add to `name`.
fn one_of_positions(
    node: &Value,
    pointer: &mut Vec<String>,
    name: &str,
    out: &mut Vec<(Vec<String>, String)>,
) {
    let Value::Object(object) = node else {
        return;
    };
    if object.get("oneOf").is_some_and(Value::is_array) {
        out.push((pointer.clone(), name.to_string()));
    }
    for (field, value) in object {
        if !read(object, field) {
            continue;
        }
        let prefix = if field == "propertyNames" {
            join(name, field)
        } else {
            name.to_string()
        };
        pointer.push(field.clone());
        match value {
            Value::Object(map) if matches!(field.as_str(), "properties" | "patternProperties") => {
                for (key, child) in map {
                    pointer.push(key.clone());
                    one_of_positions(child, pointer, &join(&prefix, key), out);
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
                    one_of_positions(child, pointer, &join(&prefix, &index.to_string()), out);
                    pointer.pop();
                }
            }
            child if super::is_schema_position(field.as_str()) => {
                one_of_positions(child, pointer, &prefix, out);
            }
            _ => {}
        }
        pointer.pop();
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn fold(node: &Value) -> Option<(Value, bool)> {
        folded_union(node.as_object().unwrap())
            .map(|fold| (Value::Array(fold.branches), fold.exact))
    }

    /// A nested `oneOf` carries the name the walk gives its position, so a
    /// rename after a fold reports the schema it widens.
    #[test]
    fn a_nested_one_of_is_named_by_its_position() {
        let node = json!({
            "anyOf":[{"properties":{"mode":{"oneOf":[{"type":"string"}]}}},
                     {"items":[{"oneOf":[{"type":"integer"}]}]}],
            "propertyNames":{"oneOf":[{"pattern":"a"}]}});
        let mut out = Vec::new();
        one_of_positions(
            &node,
            &mut vec!["properties".into(), "x".into()],
            "x",
            &mut out,
        );
        let names: Vec<&str> = out.iter().map(|(_, name)| name.as_str()).collect();
        assert_eq!(names, ["x.0.mode", "x.1.0", "x.propertyNames"]);
        assert_eq!(
            out[0].0,
            ["properties", "x", "anyOf", "0", "properties", "mode"].map(String::from)
        );
    }

    /// A base the converter folds as declared is left to it.
    #[test]
    fn a_base_the_converter_folds_is_left_alone() {
        assert_eq!(
            fold(&json!({"anyOf":[{"type":"string"}, {"type":"null"}], "title":"t"})),
            None
        );
        assert_eq!(
            fold(&json!({"type":"object", "anyOf":[{"required":["a"]}, {"required":["b"]}]})),
            None
        );
        assert_eq!(
            fold(&json!({"type":"object", "anyOf":[{"type":"object"}], "allOf":[{}]})),
            None
        );
    }

    /// A key both sides set with the same value, and `required` on both, fold
    /// exactly.
    #[test]
    fn a_repeat_and_two_required_lists_fold_exactly() {
        assert_eq!(
            fold(&json!({"type":"object", "required":["role"],
                         "anyOf":[{"type":"object", "required":["content"]},
                                  {"required":["tool_calls"]}]})),
            Some((
                json!([{"type":"object", "required":["content", "role"]},
                       {"type":"object", "required":["tool_calls", "role"]}]),
                true
            ))
        );
    }

    /// A closing side that misses a name the other side declares, and a key
    /// both set differently, fold with the branch's value and are inexact.
    #[test]
    fn a_closure_and_a_differing_key_fold_inexactly() {
        let (branches, exact) = fold(&json!({
            "type":"object", "properties":{"question":{"type":"string"}},
            "anyOf":[{"properties":{"answer":{"type":"string"}}, "additionalProperties":false},
                     {"required":["question"]}]}))
        .unwrap();
        assert!(!exact);
        assert_eq!(
            branches,
            json!([{"type":"object", "additionalProperties":false,
                    "properties":{"answer":{"type":"string"}, "question":{"type":"string"}}},
                   {"type":"object", "required":["question"],
                    "properties":{"question":{"type":"string"}}}])
        );
        assert_eq!(
            fold(&json!({"minimum":0, "anyOf":[{"minimum":1}, {"type":"null"}]})),
            Some((json!([{"minimum":1}, {"type":"null", "minimum":0}]), false))
        );
    }

    /// A `const` branch whose value meets the base's `type` takes the type
    /// exactly, as the converter's dispatch keeps a sibling every value meets.
    #[test]
    fn a_finite_branch_the_base_admits_folds_exactly() {
        assert_eq!(
            fold(&json!({"type":"string", "oneOf":[{"const":"a"}, {"const":"b"}]})),
            Some((
                json!([{"const":"a", "type":"string"}, {"const":"b", "type":"string"}]),
                true
            ))
        );
    }

    /// An exclusive keyword keeps its side and drops the other side's
    /// constraints; a `true` branch becomes the base and a `false` one stays.
    #[test]
    fn an_exclusive_side_wins_and_boolean_branches_keep_their_place() {
        assert_eq!(
            fold(&json!({"nullable":true, "oneOf":[{"enum":["a", "b"]}, {"type":"integer"}]})),
            Some((
                json!([{"enum":["a", "b"]}, {"type":"integer", "nullable":true}]),
                false
            ))
        );
        assert_eq!(
            fold(&json!({"enum":["a"], "anyOf":[{"type":"integer"}, {"description":"d"}]})),
            Some((
                json!([{"type":"integer"}, {"description":"d", "enum":["a"]}]),
                false
            ))
        );
        assert_eq!(
            fold(
                &json!({"type":"string", "anyOf":[true, false, {"type":"string", "minLength":1}]})
            ),
            Some((
                json!([{"type":"string"}, false, {"type":"string", "minLength":1}]),
                true
            ))
        );
        assert_eq!(
            fold(&json!({"type":"string", "anyOf":[true, false, {"type":"integer"}]})),
            Some((json!([{"type":"string"}, false, {"type":"integer"}]), false))
        );
    }
}

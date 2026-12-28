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

//! `allOf` members that set one keyword to values the converter cannot
//! intersect, resolved to one value.
//!
//! `MergeAllOf` flattens an `allOf` group into one object, and where two
//! contributors set a keyword differently it asks `IntersectKeyword` for the
//! conjunction. That has no case for `type`, the numeric bounds, `pattern`,
//! `format` or `multipleOf`, so the strict converter refuses the group with
//! `allOf members set conflicting "..."`. This pass leaves the keyword on
//! the first contributor that sets it and removes it from the others. For
//! `type` and the bounds it first writes the exact conjunction to that
//! contributor: the shared types, or the tightest bound. For the rest the
//! first value is kept, which widens, and the drop is reported.
//!
//! A contributor reached through a member's `$ref` is a definition other
//! schemas may share, so the pass never edits one: a key it would have to
//! edit there is left for the converter to refuse.

use serde_json::{Map, Value};

use super::{
    Located, MAX_ALLOF_REF_INLINES, bare_local_ref, enclosing_group_roots,
    is_no_constraint_keyword, local_pointer, resolve, resolve_walked, resolve_walked_mut,
    subschema_is_no_op,
};
use crate::plan::unenforceable::{DroppedConstraint, DroppedConstraintSource};

/// Why a conflicting keyword keeps only one member's value.
const ALL_OF_CONFLICT_REASON: &str = "the grammar compiler cannot merge allOf members that set \
     this keyword differently; the first member's value is kept and the others dropped";

/// Why a conflicting keyword is replaced by its conjunction.
const ALL_OF_INTERSECT_REASON: &str = "the grammar compiler cannot merge allOf members that set \
     this keyword differently; the conjunction is written to one member";

/// The keywords this pass resolves: each constrains its own value alone, so
/// dropping one from a member only widens.
const RESOLVED_KEYWORDS: [&str; 8] = [
    "type",
    "minimum",
    "exclusiveMinimum",
    "maximum",
    "exclusiveMaximum",
    "pattern",
    "format",
    "multipleOf",
];

/// One contributor to the group: where its own half sits, and whether it
/// sits in a `$ref` target the pass must not edit.
struct Contributor {
    pointer: Vec<String>,
    shared: bool,
}

/// Resolves the conflicting keywords of the `allOf` group rooted at
/// `pointer`. A node another group absorbs is that group's to resolve.
pub(super) fn resolve_conflicts(
    parameters: &mut Value,
    pointer: &[String],
    name: &str,
    tool: &str,
    ref_members: &[(Vec<String>, Vec<String>)],
    report_exact: bool,
    dropped: &mut Vec<Located>,
) {
    if !enclosing_group_roots(parameters, pointer, ref_members).is_empty() {
        return;
    }
    let Some(schema) = resolve_walked(parameters, pointer).and_then(Value::as_object) else {
        return;
    };
    let mut contributors = Vec::new();
    let mut collect = Collect {
        root: parameters,
        ref_path: Vec::new(),
        inlines_left: MAX_ALLOF_REF_INLINES,
        out: &mut contributors,
    };
    if !collect.collect(schema, pointer, false) {
        return;
    }
    for keyword in RESOLVED_KEYWORDS {
        let holders: Vec<(&Contributor, Value)> = contributors
            .iter()
            .filter_map(|contributor| {
                let value = resolve_walked(parameters, &contributor.pointer)?
                    .as_object()?
                    .get(keyword)?;
                Some((contributor, value.clone()))
            })
            .collect();
        let Some(((keeper, kept), others)) = holders.split_first() else {
            continue;
        };
        if others.iter().all(|(_, value)| value == kept) {
            continue;
        }
        if others.iter().any(|(contributor, _)| contributor.shared) {
            continue;
        }
        let values: Vec<&Value> = holders.iter().map(|(_, value)| value).collect();
        let conjunction =
            conjunction(keyword, &values).filter(|value| value == kept || !keeper.shared);
        if let Some(value) = &conjunction
            && value != kept
            && let Some(object) =
                resolve_walked_mut(parameters, &keeper.pointer).and_then(Value::as_object_mut)
        {
            object.insert(keyword.to_string(), value.clone());
        }
        for (contributor, _) in others {
            if let Some(object) =
                resolve_walked_mut(parameters, &contributor.pointer).and_then(Value::as_object_mut)
            {
                object.remove(keyword);
            }
        }
        let exact = conjunction.is_some();
        if !exact || report_exact {
            let reason = if exact {
                ALL_OF_INTERSECT_REASON
            } else {
                ALL_OF_CONFLICT_REASON
            };
            let record = DroppedConstraint::new(
                DroppedConstraintSource::ToolParameters,
                tool.to_string(),
                name.to_string(),
                keyword,
                reason,
            );
            dropped.push((pointer.to_vec(), record));
        }
    }
}

/// The exact conjunction of one keyword's values, where one value expresses
/// it: the types every value admits, or the tightest bound.
fn conjunction(keyword: &str, values: &[&Value]) -> Option<Value> {
    match keyword {
        "type" => {
            let mut sets = values.iter().map(|value| type_names(value));
            let mut shared = sets.next()??;
            for set in sets {
                let set = set?;
                shared = shared
                    .into_iter()
                    .filter_map(|name| shared_type(&name, &set))
                    .collect();
            }
            shared.dedup();
            match shared.len() {
                0 => None,
                1 => Some(Value::String(shared.remove(0))),
                _ => Some(Value::Array(
                    shared.into_iter().map(Value::String).collect(),
                )),
            }
        }
        "minimum" | "exclusiveMinimum" => tightest(values, |candidate, best| candidate > best),
        "maximum" | "exclusiveMaximum" => tightest(values, |candidate, best| candidate < best),
        _ => None,
    }
}

/// What `name` and the types in `set` both admit: the name itself, or
/// `integer` where one side says `number` and the other `integer`.
fn shared_type(name: &str, set: &[String]) -> Option<String> {
    if set.iter().any(|other| other == name) {
        return Some(name.to_string());
    }
    let integer = (name == "number" && set.iter().any(|other| other == "integer"))
        || (name == "integer" && set.iter().any(|other| other == "number"));
    integer.then(|| "integer".to_string())
}

/// The names a `type` value lists.
fn type_names(value: &Value) -> Option<Vec<String>> {
    let names: Vec<String> = match value {
        Value::String(name) => vec![name.clone()],
        Value::Array(names) => names
            .iter()
            .map(|name| name.as_str().map(str::to_string))
            .collect::<Option<_>>()?,
        _ => return None,
    };
    Some(names)
}

/// The bound `tighter` prefers over every other, as written, or `None` when a
/// bound is an integer a double cannot hold exactly, since two such bounds
/// could compare equal and the looser one win.
fn tightest(values: &[&Value], tighter: impl Fn(f64, f64) -> bool) -> Option<Value> {
    let mut best: Option<(&Value, f64)> = None;
    for value in values {
        let number = exact_f64(value)?;
        if best.is_none_or(|(_, bound)| tighter(number, bound)) {
            best = Some((value, number));
        }
    }
    best.map(|(value, _)| (*value).clone())
}

/// `value` as a double, if it is a number and, when an integer, one a double
/// holds exactly.
fn exact_f64(value: &Value) -> Option<f64> {
    const EXACT: u64 = 1 << f64::MANTISSA_DIGITS;
    let Value::Number(number) = value else {
        return None;
    };
    let exact = match (number.as_i64(), number.as_u64()) {
        (Some(integer), _) => integer.unsigned_abs() <= EXACT,
        (None, Some(integer)) => integer <= EXACT,
        (None, None) => true,
    };
    if exact { number.as_f64() } else { None }
}

/// `AllOfFlattener::Collect` over positions: each level's own half, then
/// each member's, a bare local `$ref` member replaced by its target.
/// Answers false wherever the converter's own collect refuses, since the
/// merge never runs there.
struct Collect<'a, 'b> {
    root: &'a Value,
    ref_path: Vec<String>,
    inlines_left: usize,
    out: &'b mut Vec<Contributor>,
}

impl Collect<'_, '_> {
    fn collect(&mut self, schema: &Map<String, Value>, pointer: &[String], shared: bool) -> bool {
        let constrains = schema
            .keys()
            .any(|key| key != "allOf" && !is_no_constraint_keyword(key));
        if constrains {
            self.out.push(Contributor {
                pointer: pointer.to_vec(),
                shared,
            });
        }
        let Some(members) = schema.get("allOf") else {
            return true;
        };
        let Some(members) = members.as_array() else {
            return false;
        };
        for (index, member) in members.iter().enumerate() {
            let Value::Object(object) = member else {
                if !matches!(member, Value::Bool(true)) {
                    return false;
                }
                continue;
            };
            if subschema_is_no_op(member) {
                continue;
            }
            if let Some(reference) = bare_local_ref(object) {
                if self.ref_path.iter().any(|seen| seen == reference) || self.inlines_left == 0 {
                    return false;
                }
                let Some(target_pointer) = local_pointer(reference) else {
                    return false;
                };
                match resolve(self.root, &target_pointer) {
                    Some(Value::Bool(true)) => continue,
                    Some(Value::Bool(false)) => return false,
                    Some(Value::Object(target)) => {
                        self.inlines_left -= 1;
                        self.ref_path.push(reference.to_string());
                        let collected = self.collect(target, &target_pointer, true);
                        self.ref_path.pop();
                        if !collected {
                            return false;
                        }
                        continue;
                    }
                    _ => {}
                }
            }
            let mut member_pointer = pointer.to_vec();
            member_pointer.push("allOf".to_string());
            member_pointer.push(index.to_string());
            if !self.collect(object, &member_pointer, shared) {
                return false;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn resolved(mut schema: Value) -> (Value, Vec<(&'static str, &'static str)>) {
        let mut dropped = Vec::new();
        resolve_conflicts(&mut schema, &[], "p", "t", &[], false, &mut dropped);
        let reports = dropped
            .into_iter()
            .map(|(_, record)| (record.keyword, record.reason))
            .collect();
        (schema, reports)
    }

    /// Two patterns keep the first; types and bounds take the conjunction,
    /// which is exact and so unreported.
    #[test]
    fn conflicting_members_keep_one_value() {
        assert_eq!(
            resolved(
                json!({"type":"string", "allOf":[{"pattern":"^[a-z]+$"}, {"pattern":"^.{1,8}$"}]})
            ),
            (
                json!({"type":"string", "allOf":[{"pattern":"^[a-z]+$"}, {}]}),
                vec![("pattern", ALL_OF_CONFLICT_REASON)]
            )
        );
        assert_eq!(
            resolved(
                json!({"allOf":[{"type":["string", "null"]}, {"type":"string", "minLength":1}]})
            ),
            (
                json!({"allOf":[{"type":"string"}, {"minLength":1}]}),
                vec![]
            )
        );
        assert_eq!(
            resolved(json!({"minimum":0, "allOf":[{"minimum":2.5}, {"maximum":9}, {"maximum":7}]})),
            (
                json!({"minimum":2.5, "allOf":[{}, {"maximum":7}, {}]}),
                vec![]
            )
        );
    }

    /// Integer bounds past 2^53 are not compared through a double, which could
    /// tie two distinct bounds: the first is kept and the drop reported.
    #[test]
    fn bounds_a_double_cannot_hold_keep_the_first() {
        assert_eq!(
            resolved(json!({"allOf":[{"maximum":9007199254740993u64},
                                     {"maximum":9007199254740992u64}]})),
            (
                json!({"allOf":[{"maximum":9007199254740993u64}, {}]}),
                vec![("maximum", ALL_OF_CONFLICT_REASON)]
            )
        );
        assert_eq!(
            resolved(json!({"allOf":[{"minimum":-9007199254740992i64}, {"minimum":3}]})),
            (json!({"allOf":[{"minimum":3}, {}]}), vec![])
        );
    }

    /// Types no value shares keep the first; a definition behind a `$ref`
    /// is never edited, so a key it would lose is left for the converter.
    #[test]
    fn disjoint_types_and_shared_definitions() {
        assert_eq!(
            resolved(json!({"allOf":[{"type":"number"}, {"type":["integer", "null"]}]})),
            (json!({"allOf":[{"type":"integer"}, {}]}), vec![])
        );
        assert_eq!(
            resolved(json!({"allOf":[{"type":"string"}, {"type":"integer"}]})),
            (
                json!({"allOf":[{"type":"string"}, {}]}),
                vec![("type", ALL_OF_CONFLICT_REASON)]
            )
        );
        let shared = json!({"$defs":{"d":{"pattern":"b"}},
                            "allOf":[{"pattern":"a"}, {"$ref":"#/$defs/d"}]});
        assert_eq!(resolved(shared.clone()), (shared, vec![]));
        assert_eq!(
            resolved(json!({"$defs":{"d":{"pattern":"b"}},
                            "allOf":[{"$ref":"#/$defs/d"}, {"pattern":"a"}]})),
            (
                json!({"$defs":{"d":{"pattern":"b"}},
                       "allOf":[{"$ref":"#/$defs/d"}, {}]}),
                vec![("pattern", ALL_OF_CONFLICT_REASON)]
            )
        );
    }
}

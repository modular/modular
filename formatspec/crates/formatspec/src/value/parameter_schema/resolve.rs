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

use std::collections::{BTreeMap, BTreeSet, btree_map::Entry};

use serde_json::{Map, Value};

use super::{
    Alternative, Narrowing, ParameterPlan, SchemaPlanCause, SchemaPlanError, ValueKind, ValuePlan,
    declared_parameter_name_is_valid, guard, intersect_exact, kind_from_name, kind_of, merge_exact,
    state::ResolverState,
    validate::{is_annotation, undecided},
};
use crate::value::parameter_tags::PARAMETER_CLOSE;

const UNION_KEYWORDS: [&str; 2] = ["anyOf", "oneOf"];

/// Bounds root `allOf` expansion, including indirect `$ref` cycles.
const MAX_CONJUNCTS: usize = 64;

/// What the grammar compiler dispatches a node on before it falls back to
/// typing the node by its other keywords.
const TYPING_KEYWORDS: [&str; 7] = ["$ref", "const", "enum", "anyOf", "oneOf", "allOf", "type"];

/// The keywords that narrow one kind each, which are also the ones the
/// compiler types an untyped node by.
const ARRAY_KEYWORDS: [&str; 10] = [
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
];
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
const NUMBER_KEYWORDS: [&str; 5] = [
    "minimum",
    "maximum",
    "exclusiveMinimum",
    "exclusiveMaximum",
    "multipleOf",
];
const STRING_KEYWORDS: [&str; 4] = ["pattern", "minLength", "maxLength", "format"];

pub(super) fn parameter_plan<'a>(
    schema: &'a Value,
    state: &mut ResolverState<'a>,
) -> Result<ParameterPlan, SchemaPlanError> {
    parameter_plan_inner(schema, state, false).map(|(plan, _)| plan)
}

/// The plan with fallback readings for a value with more than one JSON
/// reading (DISTINF-657): the strict plan cannot order the two readings,
/// so the value keeps its guards and reads behind them instead of refusing
/// the tool. Also returns the parameters that read
/// that way; `None` names the rule on undeclared ones.
pub(super) fn parameter_plan_with_fallback<'a>(
    schema: &'a Value,
    state: &mut ResolverState<'a>,
) -> Result<(ParameterPlan, Vec<Option<String>>), SchemaPlanError> {
    parameter_plan_inner(schema, state, true)
}

fn parameter_plan_inner<'a>(
    schema: &'a Value,
    state: &mut ResolverState<'a>,
    fallback: bool,
) -> Result<(ParameterPlan, Vec<Option<String>>), SchemaPlanError> {
    let mut conjuncts = Vec::new();
    let mut pending = vec![schema];
    let mut folded = 0;
    while let Some(node) = pending.pop() {
        folded += 1;
        if folded > MAX_CONJUNCTS {
            return Err(SchemaPlanError::schema(SchemaPlanCause::TooDeep));
        }
        let node = dereference(node, schema, state).map_err(SchemaPlanError::schema)?;
        let Value::Object(object) = node else {
            if node.as_bool() == Some(true) {
                continue;
            }
            return Err(SchemaPlanError::schema(
                SchemaPlanCause::UnsupportedKeyword("type"),
            ));
        };
        if let Some(branches) = object.get("allOf") {
            pending.extend(branch_array(branches, "allOf").map_err(SchemaPlanError::schema)?);
        }
        conjuncts.push(object);
    }
    let merged = Merged::of(&conjuncts);
    let mut plan = ObjectPlan::default();
    for object in conjuncts {
        plan = plan.and(conjunct(object, schema, state, &merged)?, state)?;
    }

    if matches!(plan.additional, Additional::Closed)
        && let Some(name) = plan
            .required
            .iter()
            .find(|name| !plan.properties.contains_key(*name))
    {
        return Err(SchemaPlanError::parameter(
            name,
            SchemaPlanCause::UnsupportedKeyword("required"),
        ));
    }

    let mut budget = guard::Budget::default();
    let mut properties = plan.properties;
    let mut fallbacks = Vec::new();
    for (name, value_plan) in &mut properties {
        let fell_back = guard_unchecked_readings(value_plan, schema, state, &mut budget, fallback)
            .map_err(|cause| SchemaPlanError::parameter(name, cause))?;
        if fell_back {
            fallbacks.push(Some(name.clone()));
        }
    }
    let additional = match plan.additional {
        Additional::Closed => None,
        Additional::Open => Some(ValuePlan::untyped()),
        Additional::Typed(mut typed) => {
            let fell_back =
                guard_unchecked_readings(&mut typed, schema, state, &mut budget, fallback)
                    .map_err(SchemaPlanError::schema)?;
            if fell_back {
                fallbacks.push(None);
            }
            Some(typed)
        }
    };
    Ok((
        ParameterPlan {
            properties,
            required: plan.required,
            additional,
        },
        fallbacks,
    ))
}

#[derive(Default)]
struct ObjectPlan {
    properties: BTreeMap<String, ValuePlan>,
    required: BTreeSet<String>,
    additional: Additional,
}

#[derive(Clone, Default)]
enum Additional {
    #[default]
    Open,
    Closed,
    Typed(ValuePlan),
}

impl ObjectPlan {
    fn and(self, other: Self, state: &mut ResolverState<'_>) -> Result<Self, SchemaPlanError> {
        let mut properties = BTreeMap::new();
        let mut other_properties = other.properties;
        for (name, mine) in self.properties {
            let merged = match other_properties.remove(&name) {
                Some(theirs) => Some(
                    intersect_plans(mine, theirs, "allOf", state)
                        .map_err(|cause| SchemaPlanError::parameter(&name, cause))?,
                ),
                None => other
                    .additional
                    .constrain_property(mine, state)
                    .map_err(|cause| SchemaPlanError::parameter(&name, cause))?,
            };
            if let Some(merged) = merged {
                properties.insert(name, merged);
            }
        }
        for (name, theirs) in other_properties {
            if let Some(merged) = self
                .additional
                .constrain_property(theirs, state)
                .map_err(|cause| SchemaPlanError::parameter(&name, cause))?
            {
                properties.insert(name, merged);
            }
        }
        let mut required = self.required;
        required.extend(other.required);
        let additional = self
            .additional
            .and(other.additional, state)
            .map_err(SchemaPlanError::schema)?;
        Ok(Self {
            properties,
            required,
            additional,
        })
    }
}

impl Additional {
    fn constrain_property(
        &self,
        plan: ValuePlan,
        state: &mut ResolverState<'_>,
    ) -> Result<Option<ValuePlan>, SchemaPlanCause> {
        match self {
            Self::Closed => Ok(None),
            Self::Open => Ok(Some(plan)),
            Self::Typed(additional) => {
                intersect_plans(plan, additional.clone(), "allOf", state).map(Some)
            }
        }
    }

    fn and(self, other: Self, state: &mut ResolverState<'_>) -> Result<Self, SchemaPlanCause> {
        Ok(match (self, other) {
            (Self::Closed, _) | (_, Self::Closed) => Self::Closed,
            (Self::Open, other) | (other, Self::Open) => other,
            (Self::Typed(left), Self::Typed(right)) => {
                Self::Typed(intersect_plans(left, right, "additionalProperties", state)?)
            }
        })
    }
}

fn intersect_plans(
    left: ValuePlan,
    right: ValuePlan,
    keyword: &'static str,
    state: &mut ResolverState<'_>,
) -> Result<ValuePlan, SchemaPlanCause> {
    let mut merged =
        intersection(left, right).ok_or(SchemaPlanCause::UnsupportedKeyword(keyword))?;
    normalize(&mut merged, state)?;
    Ok(merged)
}

/// What two conjuncts declare differently, which the compiler merges into one
/// `allOf` of both before it types either.
struct Merged<'a> {
    properties: BTreeSet<&'a str>,
    additional: bool,
}

impl<'a> Merged<'a> {
    fn of(conjuncts: &[&'a Map<String, Value>]) -> Self {
        let mut declared: BTreeMap<&str, &Value> = BTreeMap::new();
        let mut properties = BTreeSet::new();
        let mut additional: Option<&Value> = None;
        let mut merged_additional = false;
        for object in conjuncts {
            if let Some(Value::Object(members)) = object.get("properties") {
                for (name, schema) in members {
                    if declared
                        .insert(name, schema)
                        .is_some_and(|previous| previous != schema)
                    {
                        properties.insert(name.as_str());
                    }
                }
            }
            if let Some(schema) = object.get("additionalProperties")
                && constrains(schema)
            {
                merged_additional |= additional
                    .replace(schema)
                    .is_some_and(|previous| previous != schema);
            }
        }
        Self {
            properties,
            additional: merged_additional,
        }
    }

    fn typing(merged: bool) -> Typing {
        if merged {
            Typing::Merged
        } else {
            Typing::Alone(Kinds::default())
        }
    }
}

/// Whether an `additionalProperties` schema constrains anything. One of only
/// annotations admits every value, as `true` does.
fn constrains(schema: &Value) -> bool {
    match schema {
        Value::Object(members) => members.keys().any(|keyword| !is_annotation(keyword)),
        _ => false,
    }
}

fn conjunct<'a>(
    object: &'a Map<String, Value>,
    root: &'a Value,
    state: &mut ResolverState<'a>,
    merged: &Merged<'_>,
) -> Result<ObjectPlan, SchemaPlanError> {
    // Absent type is an object, matching xgrammar's `default_type`.
    if let Some(schema_type) = object.get("type")
        && !declares_object(schema_type)
    {
        return Err(SchemaPlanError::schema(
            SchemaPlanCause::UnsupportedKeyword("type"),
        ));
    }
    if let Some(keyword) = ["const", "enum"]
        .into_iter()
        .find(|keyword| object.contains_key(*keyword))
    {
        return Err(SchemaPlanError::schema(
            SchemaPlanCause::UnsupportedKeyword(keyword),
        ));
    }
    // A parameter frame does not identify which root union branch produced a key.
    if let Some(keyword) = UNION_KEYWORDS
        .into_iter()
        .find(|keyword| object.contains_key(*keyword))
    {
        return Err(SchemaPlanError::schema(
            SchemaPlanCause::UnsupportedKeyword(keyword),
        ));
    }
    if object.contains_key("patternProperties") {
        return Err(SchemaPlanError::schema(
            SchemaPlanCause::UnsupportedKeyword("patternProperties"),
        ));
    }

    let properties = match object.get("properties") {
        None => BTreeMap::new(),
        Some(Value::Object(properties)) => properties
            .iter()
            .map(|(name, property_schema)| {
                if !declared_parameter_name_is_valid(name) {
                    return Err(SchemaPlanError::parameter(
                        name,
                        SchemaPlanCause::UnspellableKey,
                    ));
                }
                let typing = Merged::typing(merged.properties.contains(name.as_str()));
                let plan = typed_value_plan(property_schema, root, state, typing)
                    .map_err(|cause| SchemaPlanError::parameter(name, cause))?;
                Ok((name.clone(), plan))
            })
            .collect::<Result<_, SchemaPlanError>>()?,
        Some(_) => {
            return Err(SchemaPlanError::schema(
                SchemaPlanCause::UnsupportedKeyword("properties"),
            ));
        }
    };

    let required: BTreeSet<String> = match object.get("required") {
        None => BTreeSet::new(),
        Some(Value::Array(required)) => required
            .iter()
            .map(|entry| {
                let name = entry
                    .as_str()
                    .ok_or_else(|| SchemaPlanError::schema(SchemaPlanCause::UnspellableKey))?;
                if !declared_parameter_name_is_valid(name) {
                    return Err(SchemaPlanError::parameter(
                        name,
                        SchemaPlanCause::UnspellableKey,
                    ));
                }
                Ok(name.to_string())
            })
            .collect::<Result<_, SchemaPlanError>>()?,
        Some(_) => {
            return Err(SchemaPlanError::schema(
                SchemaPlanCause::UnsupportedKeyword("required"),
            ));
        }
    };

    let additional = match object.get("additionalProperties") {
        Some(Value::Bool(false)) => Additional::Closed,
        Some(additional_schema) if constrains(additional_schema) => Additional::Typed(
            typed_value_plan(
                additional_schema,
                root,
                state,
                Merged::typing(merged.additional),
            )
            .map_err(SchemaPlanError::schema)?,
        ),
        Some(Value::Bool(true) | Value::Object(_)) | None => Additional::Open,
        Some(_) => {
            return Err(SchemaPlanError::schema(
                SchemaPlanCause::UnsupportedKeyword("additionalProperties"),
            ));
        }
    };

    Ok(ObjectPlan {
        properties,
        required,
        additional,
    })
}

/// A set of the kinds an untyped node's keywords imply.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) struct Kinds(u8);

impl Kinds {
    const BY_KEYWORDS: [(ValueKind, &'static [&'static str]); 4] = [
        (ValueKind::Object, &OBJECT_KEYWORDS),
        (ValueKind::Array, &ARRAY_KEYWORDS),
        (ValueKind::String, &STRING_KEYWORDS),
        (ValueKind::Number, &NUMBER_KEYWORDS),
    ];

    pub(super) fn implied_by(object: &Map<String, Value>) -> Self {
        Self(
            Self::BY_KEYWORDS
                .iter()
                .enumerate()
                .filter(|(_, (_, keywords))| {
                    keywords.iter().any(|keyword| object.contains_key(*keyword))
                })
                .fold(0, |bits, (bit, _)| bits | 1 << bit),
        )
    }

    fn with(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    pub(super) fn single(self) -> Option<ValueKind> {
        Self::BY_KEYWORDS
            .iter()
            .enumerate()
            .find(|(bit, _)| u32::from(self.0) == 1 << bit)
            .map(|(_, (kind, _))| *kind)
    }
}

/// How the grammar compiler types a node no typing keyword names.
///
/// Parsed on its own, the node is typed by the one kind its keywords imply,
/// together with what a union's base folds into it; implying none or several,
/// it stays open. Merged into an `allOf`, it is typed by what it is merged
/// with, which this plan never puts together, so there it stays open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Typing {
    Alone(Kinds),
    Merged,
}

impl Typing {
    /// The compiler parses a reference's target on its own.
    fn of_target(self) -> Self {
        match self {
            Self::Alone(_) => Self::Alone(Kinds::default()),
            Self::Merged => Self::Merged,
        }
    }

    /// A union folds its node's other keywords into every branch, so a branch
    /// stays alone only while none of them is a typing keyword.
    fn of_branches(self, object: &Map<String, Value>, union: &str) -> Self {
        match self {
            Self::Alone(inherited)
                if !TYPING_KEYWORDS
                    .iter()
                    .any(|keyword| *keyword != union && object.contains_key(*keyword)) =>
            {
                Self::Alone(inherited.with(Kinds::implied_by(object)))
            }
            _ => Self::Merged,
        }
    }

    fn untyped(self, object: &Map<String, Value>) -> ValuePlan {
        match self {
            Self::Alone(inherited) => inherited
                .with(Kinds::implied_by(object))
                .single()
                .map_or_else(ValuePlan::untyped, ValuePlan::of),
            Self::Merged => ValuePlan::untyped(),
        }
    }
}

/// Level-1 values only; nested schemas decode as a whole container.
fn typed_value_plan<'a>(
    schema: &'a Value,
    root: &'a Value,
    state: &mut ResolverState<'a>,
    typing: Typing,
) -> Result<ValuePlan, SchemaPlanCause> {
    state.with_nesting(|state| value_plan_inner(schema, root, state, typing))
}

fn value_plan_inner<'a>(
    schema: &'a Value,
    root: &'a Value,
    state: &mut ResolverState<'a>,
    typing: Typing,
) -> Result<ValuePlan, SchemaPlanCause> {
    let Value::Object(object) = schema else {
        return Err(SchemaPlanCause::UnsupportedKeyword("type"));
    };
    let mut constraints = Vec::new();

    if let Some(reference) = object.get("$ref").and_then(Value::as_str) {
        constraints.push(state.with_reference(reference, |state| {
            let target = resolve_reference(root, reference)?;
            let typing = typing.of_target();
            state.target_plan(target, typing, |state| {
                typed_value_plan(target, root, state, typing)
            })
        })?);
    }
    if let Some(schema_type) = object.get("type") {
        constraints.push(from_type(schema_type, state)?);
    }
    if let Some(constant) = object.get("const") {
        constraints.push(from_exact(std::slice::from_ref(constant), "const", state)?);
    }
    if let Some(values) = object.get("enum") {
        let values = values
            .as_array()
            .ok_or(SchemaPlanCause::UnsupportedKeyword("enum"))?;
        constraints.push(from_exact(values, "enum", state)?);
    }
    // Disjoint oneOf is the same language as anyOf after the compiler proves it.
    for keyword in UNION_KEYWORDS {
        let Some(branches) = object.get(keyword) else {
            continue;
        };
        let typing = typing.of_branches(object, keyword);
        let mut union = ValuePlan {
            alternatives: Vec::new(),
        };
        for branch in branch_array(branches, keyword)? {
            union
                .alternatives
                .extend(typed_value_plan(branch, root, state, typing)?.alternatives);
        }
        constraints.push(union);
    }
    if let Some(branches) = object.get("allOf") {
        let mut all: Option<ValuePlan> = None;
        for branch in branch_array(branches, "allOf")? {
            let branch = typed_value_plan(branch, root, state, Typing::Merged)?;
            all = Some(match all {
                None => branch,
                Some(all) => intersect_plans(all, branch, "allOf", state)?,
            });
        }
        constraints.extend(all);
    }

    let mut constraints = constraints.into_iter();
    let mut resolved = match constraints.next() {
        Some(first) => first,
        None => typing.untyped(object),
    };
    for constraint in constraints {
        resolved = intersect_plans(resolved, constraint, "type", state)?;
    }
    let mut fragment = None;
    for alternative in &mut resolved.alternatives {
        if narrows(object, alternative.kind) {
            let id = *fragment.get_or_insert_with(|| state.node(object));
            alternative.narrowing = alternative.narrowing.and(&Narrowing::of(id));
        }
    }
    normalize(&mut resolved, state)?;
    Ok(resolved)
}

fn branch_array<'a>(
    branches: &'a Value,
    keyword: &'static str,
) -> Result<&'a [Value], SchemaPlanCause> {
    branches
        .as_array()
        .filter(|branches| !branches.is_empty())
        .map(Vec::as_slice)
        .ok_or(SchemaPlanCause::UnsupportedKeyword(keyword))
}

fn from_type(
    schema_type: &Value,
    state: &mut ResolverState<'_>,
) -> Result<ValuePlan, SchemaPlanCause> {
    let names: Vec<&str> = match schema_type {
        Value::String(name) => vec![name],
        Value::Array(names) => names
            .iter()
            .map(|name| {
                name.as_str()
                    .ok_or(SchemaPlanCause::UnsupportedKeyword("type"))
            })
            .collect::<Result<_, _>>()?,
        _ => return Err(SchemaPlanCause::UnsupportedKeyword("type")),
    };
    let alternatives = names
        .into_iter()
        .map(kind_from_name)
        .collect::<Result<Vec<_>, _>>()?
        .into_iter()
        .map(|kind| Alternative::of_kind(kind, None))
        .collect();
    let mut plan = ValuePlan { alternatives };
    normalize(&mut plan, state)?;
    Ok(plan)
}

fn from_exact(
    values: &[Value],
    keyword: &'static str,
    state: &mut ResolverState<'_>,
) -> Result<ValuePlan, SchemaPlanCause> {
    if values.is_empty() {
        return Err(SchemaPlanCause::UnsupportedKeyword(keyword));
    }
    if values
        .iter()
        .filter_map(Value::as_str)
        .any(|value| value.contains(PARAMETER_CLOSE))
    {
        return Err(SchemaPlanCause::UnsupportedKeyword(keyword));
    }
    let alternatives = values
        .iter()
        .map(|value| Alternative::of_kind(kind_of(value), Some(vec![value.clone()])))
        .collect();
    let mut plan = ValuePlan { alternatives };
    normalize(&mut plan, state)?;
    Ok(plan)
}

fn intersection(left: ValuePlan, right: ValuePlan) -> Option<ValuePlan> {
    let mut alternatives = Vec::new();
    for left in &left.alternatives {
        for right in &right.alternatives {
            if let Some(kind) = intersection_kind(left.kind, right.kind)
                && let Some(exact) = intersect_exact(left.exact.as_deref(), right.exact.as_deref())
            {
                alternatives.push(Alternative {
                    kind,
                    exact,
                    guard: None,
                    narrowing: left.narrowing.and(&right.narrowing),
                });
            }
        }
    }
    (!alternatives.is_empty()).then_some(ValuePlan { alternatives })
}

fn intersection_kind(left: ValueKind, right: ValueKind) -> Option<ValueKind> {
    if left == right {
        Some(left)
    } else if matches!(
        (left, right),
        (ValueKind::Integer, ValueKind::Number) | (ValueKind::Number, ValueKind::Integer)
    ) {
        Some(ValueKind::Integer)
    } else {
        None
    }
}

/// Collapses duplicate kinds and orders the alternatives for decoding.
///
/// A value two arms could claim still has one reading: [`ValueKind`] orders
/// the self-identifying kinds ahead of a raw string and `decode` takes the
/// first arm that accepts, so `null` is the null, `42` the number and anything
/// else the string. The cost is that the *string* `"null"` cannot pass through
/// a nullable parameter, nor `"42"` through a string-or-number one.
fn normalize(plan: &mut ValuePlan, state: &mut ResolverState<'_>) -> Result<(), SchemaPlanCause> {
    let mut by_kind: BTreeMap<ValueKind, Alternative> = BTreeMap::new();
    for alternative in plan.alternatives.drain(..) {
        match by_kind.entry(alternative.kind) {
            Entry::Vacant(slot) => {
                slot.insert(alternative);
            }
            Entry::Occupied(mut slot) => {
                let merged = slot.get_mut();
                // Each side's narrowing holds only within its own `exact`,
                // which the merged `exact` no longer says. Two sides narrowed
                // by nothing are the merged `exact` exactly.
                if merged.narrowing != Narrowing::None || alternative.narrowing != Narrowing::None {
                    merged.narrowing =
                        within_exact(merged, state).or(within_exact(&alternative, state));
                }
                merge_exact(&mut merged.exact, alternative.exact.as_deref());
            }
        }
    }
    plan.alternatives = by_kind.into_values().collect();
    if plan.alternatives.is_empty() {
        return Err(SchemaPlanCause::UnsupportedKeyword("type"));
    }
    Ok(())
}

fn within_exact(alternative: &Alternative, state: &mut ResolverState<'_>) -> Narrowing {
    match &alternative.exact {
        None => alternative.narrowing.clone(),
        Some(members) => alternative
            .narrowing
            .and(&Narrowing::of(state.members(members.clone()))),
    }
}

/// Precedence holds only while the arm it picks accepts every value of its
/// kind: `decode` checks the kind and `exact`, never `maxItems`, `required`,
/// `maximum` and the like. Where the string arm admits a text a narrowed arm
/// would claim, that arm takes the text only once its reading validates, and
/// otherwise leaves it to the string. A string arm that is narrowed or exact
/// itself may not admit that text either, and a narrowing past what a guard
/// may carry cannot be checked, so such a value is still refused — unless
/// `fallback` readings are on (DISTINF-657), in which case it
/// returns whether the value kept its guards and read behind them instead.
/// A value the strict plan guards keeps exactly that plan either way.
fn guard_unchecked_readings(
    plan: &mut ValuePlan,
    root: &Value,
    state: &ResolverState<'_>,
    budget: &mut guard::Budget,
    fallback: bool,
) -> Result<bool, SchemaPlanCause> {
    let Some(string) = plan
        .alternatives
        .iter()
        .find(|alternative| alternative.kind == ValueKind::String)
    else {
        return Ok(false);
    };
    let claimed = |other: &Alternative| match &string.exact {
        None => true,
        Some(strings) => strings
            .iter()
            .filter_map(Value::as_str)
            .any(|raw| other.accepts(raw).is_some()),
    };
    let claimed: Vec<bool> = plan
        .alternatives
        .iter()
        .map(|other| {
            other.kind != ValueKind::String && other.narrowing != Narrowing::None && claimed(other)
        })
        .collect();
    if !claimed.contains(&true) {
        return Ok(false);
    }
    if !fallback {
        if string.narrowing != Narrowing::None || string.exact.is_some() {
            return Err(SchemaPlanCause::AmbiguousValue);
        }
        for (alternative, claimed) in plan.alternatives.iter_mut().zip(claimed) {
            if claimed {
                let Narrowing::Rows(rows) = &alternative.narrowing else {
                    return Err(SchemaPlanCause::AmbiguousValue);
                };
                alternative.guard = Some(
                    guard::materialize(rows, root, state, budget)
                        .map_err(|_| SchemaPlanCause::AmbiguousValue)?,
                );
            }
        }
        return Ok(false);
    }
    // The fallback: the strict refusal becomes the guards it could build,
    // with unguarded readings behind them. `string.narrowing != None`
    // covers the refusal's first trigger up front; the second (a narrowing
    // past what a guard may carry) and the third (a guard that does not
    // materialize) surface in the loop below, per arm.
    let mut fell_back = string.narrowing != Narrowing::None || string.exact.is_some();
    for (alternative, &is_claimed) in plan.alternatives.iter_mut().zip(&claimed) {
        if !is_claimed {
            continue;
        }
        match &alternative.narrowing {
            Narrowing::Rows(rows) => match guard::materialize(rows, root, state, budget) {
                Ok(guard) => alternative.guard = Some(guard),
                Err(_) => fell_back = true,
            },
            Narrowing::Unbounded => fell_back = true,
            // Unreached: a claimed arm is narrowed.
            Narrowing::None => {}
        }
    }
    if !fell_back {
        return Ok(false);
    }
    // The string arm reads only once its own narrowing validates; an exact
    // arm's `exact` check already acts as its guard, and one narrowed past
    // what a guard may carry reads by precedence. A narrowing whose guard
    // does not materialize does the same, so it keeps no copy either.
    let mut string_copy = None;
    for alternative in &mut plan.alternatives {
        if alternative.kind == ValueKind::String
            && alternative.exact.is_none()
            && let Narrowing::Rows(rows) = &alternative.narrowing
            && let Ok(guard) = guard::materialize(rows, root, state, budget)
        {
            string_copy = Some(Alternative {
                guard: None,
                ..alternative.clone()
            });
            alternative.guard = Some(guard);
        }
    }
    // Unguarded copies of the guarded arms the check can never confirm,
    // behind the string arm. A guard that decides agrees with the grammar's
    // own branch, so its `Invalid` means the grammar admitted the text
    // through another arm: the reading falls through to the string. A guard
    // holding a keyword the check never decides — a `pattern` — refuses
    // texts that branch did admit, so only the copy can read those, and
    // without one a text the string arm refuses as well would read back as
    // nothing, and the call with it as empty.
    let copies: Vec<Alternative> = plan
        .alternatives
        .iter()
        .filter(|alternative| {
            alternative.kind != ValueKind::String
                && alternative.guard.as_ref().is_some_and(|rows| {
                    rows.iter()
                        .flatten()
                        .any(|fragment| undecided(fragment, alternative.kind).is_some())
                })
        })
        .map(|alternative| Alternative {
            guard: None,
            ..alternative.clone()
        })
        .collect();
    plan.alternatives.extend(copies);
    plan.alternatives.extend(string_copy);
    Ok(true)
}

/// Whether `object` narrows values of `kind` with a keyword the plan does not
/// model.
fn narrows(object: &Map<String, Value>, kind: ValueKind) -> bool {
    let keywords: &[&str] = match kind {
        ValueKind::Array => &ARRAY_KEYWORDS,
        ValueKind::Object => &OBJECT_KEYWORDS,
        ValueKind::Integer | ValueKind::Number => &NUMBER_KEYWORDS,
        ValueKind::String => &STRING_KEYWORDS,
        ValueKind::Boolean | ValueKind::Null => &[],
    };
    ["not", "if", "then", "else"]
        .iter()
        .chain(keywords)
        .any(|keyword| object.contains_key(*keyword))
}

fn dereference<'a>(
    schema: &'a Value,
    root: &'a Value,
    state: &mut ResolverState<'a>,
) -> Result<&'a Value, SchemaPlanCause> {
    state.with_nesting(|state| {
        let Some(reference) = schema.get("$ref").and_then(Value::as_str) else {
            return Ok(schema);
        };
        if schema.as_object().is_none_or(|object| {
            object
                .keys()
                .any(|key| !matches!(key.as_str(), "$ref" | "$defs" | "definitions"))
        }) {
            return Err(SchemaPlanCause::UnsupportedKeyword("$ref"));
        }
        state.with_reference(reference, |state| {
            dereference(resolve_reference(root, reference)?, root, state)
        })
    })
}

pub(super) fn resolve_reference<'a>(
    root: &'a Value,
    reference: &str,
) -> Result<&'a Value, SchemaPlanCause> {
    let pointer = reference
        .strip_prefix('#')
        .and_then(percent_decoded)
        .ok_or(SchemaPlanCause::UnsupportedKeyword("$ref"))?;
    root.pointer(&pointer)
        .ok_or(SchemaPlanCause::UnsupportedKeyword("$ref"))
}

// RFC 6901 evaluates a URI fragment after percent-decoding, before applying
// JSON Pointer's ~0/~1 escapes. Decoding each token separately loses encoded
// separators, and decoding twice changes keys containing a literal percent.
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

fn declares_object(schema_type: &Value) -> bool {
    match schema_type {
        Value::String(name) => name == "object",
        Value::Array(names) => names.iter().any(|name| name == "object"),
        _ => false,
    }
}

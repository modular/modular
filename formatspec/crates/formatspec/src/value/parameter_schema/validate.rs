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

//! A conservative JSON Schema check for one decoded parameter value.
//!
//! It decides only the keywords it implements exactly, and [`decides`] is the
//! one list of them. Anything else, and any keyword whose argument it does not
//! recognize, is [`Verdict::Undecidable`], which the reader treats as invalid:
//! the cost of a wrong `Valid` is a value the schema rejects, the cost of a
//! wrong `Invalid` is only the string reading. `not` and `oneOf` turn a wrong
//! `Invalid` into a wrong `Valid`, so `Invalid` has to be exact too.

use std::{cell::Cell, cmp::Ordering};

use serde_json::{Map, Number, Value};

use super::{
    ValueKind,
    resolve::resolve_reference,
    state::{MAX_REFERENCE_DEPTH, MAX_SCHEMA_NODES},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Valid,
    Invalid,
    Undecidable,
}

impl Verdict {
    fn holds(holds: bool) -> Self {
        if holds { Self::Valid } else { Self::Invalid }
    }

    fn and(self, other: Self) -> Self {
        match (self, other) {
            (Self::Invalid, _) | (_, Self::Invalid) => Self::Invalid,
            (Self::Undecidable, _) | (_, Self::Undecidable) => Self::Undecidable,
            (Self::Valid, Self::Valid) => Self::Valid,
        }
    }

    fn not(self) -> Self {
        match self {
            Self::Valid => Self::Invalid,
            Self::Invalid => Self::Valid,
            Self::Undecidable => Self::Undecidable,
        }
    }
}

pub(crate) fn validate(schema: &Value, value: &Value) -> Verdict {
    check(Check::Full, schema, value)
}

/// Checks a reading of a value whose text carried no type: `$ref`s are
/// followed within `root`, and only the keywords that type a value or shape a
/// container are decided. Bounds, patterns and the like are undecidable, so
/// a reading is never refused for one.
pub(crate) fn validate_shape(schema: &Value, root: &Value, value: &Value) -> Verdict {
    let visits = Cell::new(MAX_SCHEMA_NODES);
    let shape = Shape {
        root,
        visits: &visits,
        references: MAX_REFERENCE_DEPTH,
    };
    check(Check::Shape(shape), schema, value)
}

/// Checks a value with every keyword decided as [`validate`] decides it,
/// `$ref`s followed within `root` as [`validate_shape`] follows them. Each
/// schema it visits counts against [`MAX_SCHEMA_NODES`], so a large schema
/// against a large value turns undecidable rather than slow.
pub(crate) fn validate_resolved(schema: &Value, root: &Value, value: &Value) -> Verdict {
    let visits = Cell::new(MAX_SCHEMA_NODES);
    let shape = Shape {
        root,
        visits: &visits,
        references: MAX_REFERENCE_DEPTH,
    };
    check(Check::Resolved(shape), schema, value)
}

#[derive(Clone, Copy)]
enum Check<'a> {
    Full,
    Shape(Shape<'a>),
    Resolved(Shape<'a>),
}

/// References can reach one node along exponentially many paths, so the
/// whole check follows at most [`MAX_SCHEMA_NODES`] of them, and a chain at
/// most [`MAX_REFERENCE_DEPTH`]; past either the node is undecidable.
#[derive(Clone, Copy)]
struct Shape<'a> {
    root: &'a Value,
    visits: &'a Cell<usize>,
    references: usize,
}

fn check(how: Check<'_>, schema: &Value, value: &Value) -> Verdict {
    if let Check::Resolved(shape) = how {
        if shape.visits.get() == 0 {
            return Verdict::Undecidable;
        }
        shape.visits.set(shape.visits.get() - 1);
    }
    if let Check::Shape(shape) | Check::Resolved(shape) = how
        && let Some(reference) = schema.get("$ref").and_then(Value::as_str)
    {
        if shape.references == 0 || shape.visits.get() == 0 {
            return Verdict::Undecidable;
        }
        shape.visits.set(shape.visits.get() - 1);
        // The reference stands for its target, siblings and all, as the
        // reader takes it; one that names nothing constrains nothing.
        return match resolve_reference(shape.root, reference) {
            Ok(target) => {
                let shape = Shape {
                    references: shape.references - 1,
                    ..shape
                };
                let how = match how {
                    Check::Resolved(_) => Check::Resolved(shape),
                    _ => Check::Shape(shape),
                };
                check(how, target, value)
            }
            Err(_) => Verdict::Valid,
        };
    }
    match schema {
        Value::Bool(admits) => Verdict::holds(*admits),
        Value::Object(object) => all(object
            .iter()
            .map(|(keyword, argument)| keyword_verdict(how, object, keyword, argument, value))),
        _ => Verdict::Undecidable,
    }
}

/// The keywords a shape check decides.
fn shapes(keyword: &str) -> bool {
    matches!(
        keyword,
        "type"
            | "nullable"
            | "const"
            | "enum"
            | "allOf"
            | "anyOf"
            | "oneOf"
            | "required"
            | "properties"
            | "additionalProperties"
            | "items"
            | "prefixItems"
    )
}

fn all(verdicts: impl IntoIterator<Item = Verdict>) -> Verdict {
    let mut overall = Verdict::Valid;
    for verdict in verdicts {
        overall = overall.and(verdict);
        if overall == Verdict::Invalid {
            break;
        }
    }
    overall
}

fn any(verdicts: impl IntoIterator<Item = Verdict>) -> Verdict {
    let mut overall = Verdict::Invalid;
    for verdict in verdicts {
        match verdict {
            Verdict::Valid => return Verdict::Valid,
            Verdict::Undecidable => overall = Verdict::Undecidable,
            Verdict::Invalid => {}
        }
    }
    overall
}

/// Two holding is decided whatever the rest say; one holding is decided only
/// once every other is decided not to.
fn exactly_one(verdicts: impl IntoIterator<Item = Verdict>) -> Verdict {
    let mut holding = 0;
    let mut undecided = false;
    for verdict in verdicts {
        match verdict {
            Verdict::Valid => {
                holding += 1;
                if holding > 1 {
                    return Verdict::Invalid;
                }
            }
            Verdict::Undecidable => undecided = true,
            Verdict::Invalid => {}
        }
    }
    if undecided {
        Verdict::Undecidable
    } else {
        Verdict::holds(holding == 1)
    }
}

fn every_item<'a>(
    how: Check<'_>,
    schema: &Value,
    items: impl IntoIterator<Item = &'a Value>,
) -> Verdict {
    all(items.into_iter().map(|item| check(how, schema, item)))
}

/// Keywords an instance cannot fail and nothing else reads: annotations, and
/// the grammar compiler's other no-constraint keywords except `if`, `then`
/// and `else`, which constrain once paired.
pub(super) fn is_annotation(keyword: &str) -> bool {
    matches!(
        keyword,
        "title"
            | "description"
            | "default"
            | "examples"
            | "example"
            | "$comment"
            | "deprecated"
            | "readOnly"
            | "writeOnly"
            | "$schema"
            | "$id"
            | "id"
            | "$anchor"
            | "$vocabulary"
            | "$dynamicAnchor"
            | "$recursiveAnchor"
            | "$defs"
            | "definitions"
            | "enumDescriptions"
            | "contentEncoding"
            | "contentMediaType"
            | "contentSchema"
    ) || keyword.starts_with("x-")
}

/// The one kind of instance a keyword constrains; any other passes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Applies {
    Array,
    Object,
    Number,
    String,
}

impl Applies {
    const ALL: [Self; 4] = [Self::Array, Self::Object, Self::Number, Self::String];

    fn of(keyword: &str) -> Option<Self> {
        match keyword {
            "items" | "prefixItems" | "additionalItems" | "unevaluatedItems" | "minItems"
            | "maxItems" | "uniqueItems" | "contains" | "minContains" | "maxContains" => {
                Some(Self::Array)
            }
            "properties"
            | "additionalProperties"
            | "unevaluatedProperties"
            | "patternProperties"
            | "propertyNames"
            | "minProperties"
            | "maxProperties"
            | "required"
            | "dependentRequired"
            | "dependentSchemas"
            | "dependencies" => Some(Self::Object),
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
                Some(Self::Number)
            }
            // `format` constrains only strings; on a number it is OpenAPI's
            // width annotation, which no draft asserts.
            "minLength" | "maxLength" | "pattern" | "format" => Some(Self::String),
            _ => None,
        }
    }

    fn to(self, value: &Value) -> bool {
        match self {
            Self::Array => value.is_array(),
            Self::Object => value.is_object(),
            Self::Number => value.is_number(),
            Self::String => value.is_string(),
        }
    }

    fn of_type(name: &str) -> Option<Option<Self>> {
        Some(match name {
            "array" => Some(Self::Array),
            "object" => Some(Self::Object),
            "integer" | "number" => Some(Self::Number),
            "string" => Some(Self::String),
            "boolean" | "null" => None,
            _ => return None,
        })
    }
}

/// Whether the check decides `keyword` with this argument, for every value of
/// the kind it constrains, up to numbers too large to compare.
fn decides(keyword: &str, argument: &Value, object: &Map<String, Value>) -> bool {
    let non_empty = || {
        argument
            .as_array()
            .is_some_and(|members| !members.is_empty())
    };
    match keyword {
        // An unknown name is decided where a known one matches, so only the
        // list's own shape counts here.
        "type" => {
            let names = type_names(argument);
            !names.is_empty() && names.iter().all(Value::is_string)
        }
        "const" | "not" | "if" | "then" | "else" | "nullable" => true,
        "enum" | "allOf" | "anyOf" | "oneOf" => non_empty(),
        "minItems" | "maxItems" | "minProperties" | "maxProperties" | "minLength" | "maxLength" => {
            argument
                .as_u64()
                .is_some_and(|bound| usize::try_from(bound).is_ok())
        }
        "prefixItems" => argument.is_array(),
        // Draft-07's tuple form pairs with `additionalItems`, which this check
        // does not implement.
        "items" => !argument.is_array(),
        "uniqueItems" => argument == &Value::Bool(false),
        "required" => argument
            .as_array()
            .is_some_and(|names| names.iter().all(Value::is_string)),
        "properties" => argument.is_object(),
        // A member a pattern names is not additional, and patterns are beyond
        // this check.
        "additionalProperties" => {
            !object.contains_key("patternProperties")
                && object.get("properties").is_none_or(Value::is_object)
        }
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" | "multipleOf" => {
            argument.is_number()
        }
        _ => false,
    }
}

fn type_names(argument: &Value) -> &[Value] {
    match argument {
        Value::Array(names) => names.as_slice(),
        name => std::slice::from_ref(name),
    }
}

fn keyword_verdict(
    how: Check<'_>,
    object: &Map<String, Value>,
    keyword: &str,
    argument: &Value,
    value: &Value,
) -> Verdict {
    if is_annotation(keyword) || Applies::of(keyword).is_some_and(|kind| !kind.to(value)) {
        return Verdict::Valid;
    }
    if !decides(keyword, argument, object) || (matches!(how, Check::Shape(_)) && !shapes(keyword)) {
        return Verdict::Undecidable;
    }
    let members = || argument.as_array().map_or(&[][..], Vec::as_slice);
    match (keyword, value) {
        ("type", _) => type_verdict(argument, value, nullable(object)),
        // OpenAPI's `nullable` only widens `type`, which reads it there.
        ("nullable", _) => Verdict::Valid,
        ("const", _) => equal(argument, value).map_or(Verdict::Undecidable, Verdict::holds),
        ("enum", _) => {
            let mut verdict = Verdict::Invalid;
            for member in members() {
                match equal(member, value) {
                    Some(true) => return Verdict::Valid,
                    Some(false) => {}
                    None => verdict = Verdict::Undecidable,
                }
            }
            verdict
        }
        ("allOf", _) => all(members().iter().map(|member| check(how, member, value))),
        ("anyOf", _) => any(members().iter().map(|member| check(how, member, value))),
        ("oneOf", _) => exactly_one(members().iter().map(|member| check(how, member, value))),
        ("not", _) => check(how, argument, value).not(),
        ("if", _) => conditional(how, object, argument, value),
        // Without an `if` they have no effect, and with one `if` applies them.
        ("then" | "else", _) => Verdict::Valid,

        ("minItems", Value::Array(items)) => count_bound(argument, items.len(), Ordering::Less),
        ("maxItems", Value::Array(items)) => count_bound(argument, items.len(), Ordering::Greater),
        ("prefixItems", Value::Array(items)) => all(members()
            .iter()
            .zip(items)
            .map(|(schema, item)| check(how, schema, item))),
        ("items", Value::Array(items)) => {
            let prefix = object
                .get("prefixItems")
                .and_then(Value::as_array)
                .map_or(0, Vec::len);
            every_item(how, argument, items.iter().skip(prefix))
        }
        ("uniqueItems", _) => Verdict::Valid,

        ("minProperties", Value::Object(members)) => {
            count_bound(argument, members.len(), Ordering::Less)
        }
        ("maxProperties", Value::Object(members)) => {
            count_bound(argument, members.len(), Ordering::Greater)
        }
        ("required", Value::Object(present)) => all(members()
            .iter()
            .filter_map(Value::as_str)
            .map(|name| Verdict::holds(present.contains_key(name)))),
        ("properties", Value::Object(present)) => match argument {
            Value::Object(schemas) => all(present
                .iter()
                .filter_map(|(name, member)| Some(check(how, schemas.get(name)?, member)))),
            _ => Verdict::Undecidable,
        },
        ("additionalProperties", Value::Object(present)) => match object.get("properties") {
            Some(Value::Object(declared)) => every_item(
                how,
                argument,
                present
                    .iter()
                    .filter(|(name, _)| !declared.contains_key(*name))
                    .map(|(_, member)| member),
            ),
            _ => every_item(how, argument, present.values()),
        },

        ("minimum", Value::Number(number)) => bound(argument, number, |order| order.is_ge()),
        ("maximum", Value::Number(number)) => bound(argument, number, |order| order.is_le()),
        ("exclusiveMinimum", Value::Number(number)) => {
            bound(argument, number, |order| order.is_gt())
        }
        ("exclusiveMaximum", Value::Number(number)) => {
            bound(argument, number, |order| order.is_lt())
        }
        ("multipleOf", Value::Number(number)) => match argument {
            Value::Number(divisor) => {
                multiple_of(number, divisor).map_or(Verdict::Undecidable, Verdict::holds)
            }
            _ => Verdict::Undecidable,
        },

        ("minLength", Value::String(text)) => {
            count_bound(argument, text.chars().count(), Ordering::Less)
        }
        ("maxLength", Value::String(text)) => {
            count_bound(argument, text.chars().count(), Ordering::Greater)
        }

        _ => Verdict::Undecidable,
    }
}

/// `then` where `if` holds and `else` where it fails, each holding when
/// absent; an undecided `if` is decided only when both say the same.
fn conditional(
    how: Check<'_>,
    object: &Map<String, Value>,
    condition: &Value,
    value: &Value,
) -> Verdict {
    let branch = |keyword| {
        object
            .get(keyword)
            .map_or(Verdict::Valid, |schema| check(how, schema, value))
    };
    match check(how, condition, value) {
        Verdict::Valid => branch("then"),
        Verdict::Invalid => branch("else"),
        Verdict::Undecidable => {
            let (then, otherwise) = (branch("then"), branch("else"));
            if then == otherwise {
                then
            } else {
                Verdict::Undecidable
            }
        }
    }
}

fn nullable(object: &Map<String, Value>) -> bool {
    object.get("nullable") == Some(&Value::Bool(true))
}

/// OpenAPI's `nullable: true` adds `null` to the types named beside it.
fn type_verdict(argument: &Value, value: &Value, nullable: bool) -> Verdict {
    if nullable && value.is_null() {
        return Verdict::Valid;
    }
    let matches = |name: &Value| match name.as_str()? {
        "string" => Some(value.is_string()),
        "integer" => value.as_number().map_or(Some(false), integer),
        "number" => Some(value.is_number()),
        "boolean" => Some(value.is_boolean()),
        "null" => Some(value.is_null()),
        "array" => Some(value.is_array()),
        "object" => Some(value.is_object()),
        _ => None,
    };
    let mut verdict = Verdict::Invalid;
    for name in type_names(argument) {
        match matches(name) {
            Some(true) => return Verdict::Valid,
            Some(false) => {}
            None => verdict = Verdict::Undecidable,
        }
    }
    verdict
}

/// Whether a number is an integer. A whole number spelled with a fraction or
/// an exponent, such as `1.0`, is one from draft 6 on and not before, and the
/// guard does not carry which draft the schema meant.
fn integer(number: &Number) -> Option<bool> {
    if !number.to_string().contains(['.', 'e', 'E']) {
        return Some(true);
    }
    let decimal = Decimal::of(number)?;
    (decimal.exponent < 0 && !decimal.digits.is_empty()).then_some(false)
}

/// The first keyword in a guard fragment for an arm of `kind` that the check
/// never decides where a value of that arm could meet it. A reading that
/// reaches one falls back to the string, however valid it is.
pub(super) fn undecided(fragment: &Value, kind: ValueKind) -> Option<&str> {
    let reach = match kind {
        ValueKind::Array => vec![Applies::Array],
        ValueKind::Object => vec![Applies::Object],
        ValueKind::Integer | ValueKind::Number => vec![Applies::Number],
        ValueKind::String => vec![Applies::String],
        ValueKind::Boolean | ValueKind::Null => Vec::new(),
    };
    undecided_within(fragment, &reach)
}

fn undecided_within<'s>(schema: &'s Value, reach: &[Applies]) -> Option<&'s str> {
    let Value::Object(object) = schema else {
        return None;
    };
    let typed: Vec<Applies>;
    let reach = match object.get("type").map(type_names) {
        Some(names) => match names
            .iter()
            .map(|name| name.as_str().and_then(Applies::of_type))
            .collect::<Option<Vec<_>>>()
        {
            Some(kinds) => {
                typed = reach
                    .iter()
                    .copied()
                    .filter(|kind| kinds.contains(&Some(*kind)))
                    .collect();
                typed.as_slice()
            }
            None => reach,
        },
        None => reach,
    };
    for (keyword, argument) in object {
        if is_annotation(keyword) || Applies::of(keyword).is_some_and(|kind| !reach.contains(&kind))
        {
            continue;
        }
        if !decides(keyword, argument, object) {
            return Some(keyword);
        }
        let subschemas: Vec<&Value> = match (keyword.as_str(), argument) {
            ("allOf" | "anyOf" | "oneOf" | "prefixItems", Value::Array(members)) => {
                members.iter().collect()
            }
            ("properties", Value::Object(members)) => members.values().collect(),
            ("then" | "else", _) if !object.contains_key("if") => Vec::new(),
            ("not" | "if" | "then" | "else" | "items" | "additionalProperties", subschema) => {
                vec![subschema]
            }
            _ => Vec::new(),
        };
        for subschema in subschemas {
            match subschema {
                Value::Bool(_) => {}
                Value::Object(_) => {
                    if let Some(found) = undecided_within(subschema, &Applies::ALL) {
                        return Some(found);
                    }
                }
                _ => return Some(keyword),
            }
        }
    }
    None
}

/// `count` against a non-negative integer bound, failing when it falls on the
/// `failing` side of it.
fn count_bound(argument: &Value, count: usize, failing: Ordering) -> Verdict {
    match argument
        .as_u64()
        .and_then(|bound| usize::try_from(bound).ok())
    {
        Some(bound) => Verdict::holds(count.cmp(&bound) != failing),
        None => Verdict::Undecidable,
    }
}

fn bound(argument: &Value, number: &Number, holds: impl Fn(Ordering) -> bool) -> Verdict {
    match argument {
        Value::Number(limit) => compare(number, limit)
            .map_or(Verdict::Undecidable, |order| Verdict::holds(holds(order))),
        // Draft-04's boolean `exclusiveMaximum` modifies `maximum` instead.
        _ => Verdict::Undecidable,
    }
}

/// JSON equality, with numbers compared by value; `None` where a number is
/// beyond what [`Decimal`] represents.
pub(crate) fn equal(left: &Value, right: &Value) -> Option<bool> {
    match (left, right) {
        (Value::Number(left), Value::Number(right)) => Some(compare(left, right)?.is_eq()),
        (Value::Array(left), Value::Array(right)) => {
            if left.len() != right.len() {
                return Some(false);
            }
            pairwise(left.iter().zip(right))
        }
        (Value::Object(left), Value::Object(right)) => {
            if left.len() != right.len() || left.keys().any(|key| !right.contains_key(key)) {
                return Some(false);
            }
            pairwise(left.iter().map(|(key, member)| (member, &right[key])))
        }
        (left, right) => Some(left == right),
    }
}

fn pairwise<'a>(pairs: impl Iterator<Item = (&'a Value, &'a Value)>) -> Option<bool> {
    let mut decided = true;
    for (left, right) in pairs {
        match equal(left, right) {
            Some(false) => return Some(false),
            Some(true) => {}
            None => decided = false,
        }
    }
    decided.then_some(true)
}

/// A JSON number exactly: `±digits × 10^exponent`, with `digits` free of
/// leading and trailing zeros, and empty for zero.
struct Decimal {
    negative: bool,
    digits: String,
    exponent: i64,
}

impl Decimal {
    fn of(number: &Number) -> Option<Self> {
        let token = number.to_string();
        let (negative, unsigned) = match token.strip_prefix('-') {
            Some(unsigned) => (true, unsigned),
            None => (false, token.as_str()),
        };
        let (coefficient, exponent) = match unsigned.find(['e', 'E']) {
            Some(at) => (&unsigned[..at], unsigned[at + 1..].parse::<i64>().ok()?),
            None => (unsigned, 0),
        };
        let (integer, fraction) = coefficient.split_once('.').unwrap_or((coefficient, ""));
        let digits = format!("{integer}{fraction}");
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let digits = digits.trim_start_matches('0');
        let significant = digits.trim_end_matches('0');
        let trailing = i64::try_from(digits.len() - significant.len()).ok()?;
        let exponent = exponent
            .checked_sub(i64::try_from(fraction.len()).ok()?)?
            .checked_add(trailing)?;
        Some(if significant.is_empty() {
            Self {
                negative: false,
                digits: String::new(),
                exponent: 0,
            }
        } else {
            Self {
                negative,
                digits: significant.to_string(),
                exponent,
            }
        })
    }

    fn sign(&self) -> i8 {
        match (self.digits.is_empty(), self.negative) {
            (true, _) => 0,
            (false, true) => -1,
            (false, false) => 1,
        }
    }

    /// The power of ten just above the leading digit, which orders two
    /// non-zero magnitudes before their digits do.
    fn magnitude(&self) -> Option<i64> {
        self.exponent
            .checked_add(i64::try_from(self.digits.len()).ok()?)
    }

    fn as_u128(&self) -> Option<u128> {
        self.digits.parse().ok()
    }
}

fn compare(left: &Number, right: &Number) -> Option<Ordering> {
    let (left, right) = (Decimal::of(left)?, Decimal::of(right)?);
    let by_sign = left.sign().cmp(&right.sign());
    if by_sign.is_ne() || left.sign() == 0 {
        return Some(by_sign);
    }
    // Equal magnitudes and no trailing zeros make the digit strings compare
    // as the fractions they are.
    let by_size = left
        .magnitude()?
        .cmp(&right.magnitude()?)
        .then_with(|| left.digits.cmp(&right.digits));
    Some(if left.negative {
        by_size.reverse()
    } else {
        by_size
    })
}

/// Whether `number / divisor` is an integer; `None` beyond `u128`.
fn multiple_of(number: &Number, divisor: &Number) -> Option<bool> {
    let (number, divisor) = (Decimal::of(number)?, Decimal::of(divisor)?);
    if divisor.sign() <= 0 {
        return None;
    }
    if number.sign() == 0 {
        return Some(true);
    }
    let shift = number.exponent.checked_sub(divisor.exponent)?;
    let scale = 10u128.checked_pow(u32::try_from(shift.unsigned_abs()).ok()?)?;
    let (numerator, denominator) = if shift >= 0 {
        (number.as_u128()?.checked_mul(scale)?, divisor.as_u128()?)
    } else {
        (number.as_u128()?, divisor.as_u128()?.checked_mul(scale)?)
    };
    Some(numerator % denominator == 0)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{Verdict::*, *};

    fn literal(json: &str) -> Value {
        serde_json::from_str(json).expect("the literal is JSON")
    }

    #[track_caller]
    fn verdicts(schema: Value, cases: &[(Value, Verdict)]) {
        for (value, want) in cases {
            assert_eq!(validate(&schema, value), *want, "{schema} on {value}");
        }
    }

    /// A shape check follows references, a cycle only as far as its bounds,
    /// and decides only the keywords that type a value or shape a container.
    #[test]
    fn a_shape_check_follows_references_and_leaves_bounds_undecided() {
        let root = json!({
            "$defs": {"n": {"type": "integer", "minimum": 5}},
            "properties": {"n": {"$ref": "#/$defs/n"}, "loop": {"$ref": "#/properties/loop"}},
            "required": ["n"]
        });
        for (value, want) in [
            (json!({"n": 1}), Undecidable),
            (json!({"n": "1"}), Invalid),
            (json!({}), Invalid),
            (json!({"n": 1, "loop": 1}), Undecidable),
        ] {
            assert_eq!(validate_shape(&root, &root, &value), want, "{value}");
        }
        assert_eq!(validate(&root["$defs"]["n"], &json!(1)), Invalid);
    }

    #[test]
    fn boolean_schemas_and_annotations() {
        verdicts(json!(true), &[(json!([1]), Valid)]);
        verdicts(json!(false), &[(json!([1]), Invalid)]);
        verdicts(
            json!({
                "title": "t", "description": "d", "default": 1, "examples": [1],
                "example": 1, "$comment": "c", "deprecated": true, "readOnly": true,
                "writeOnly": false, "x-vendor": {"pattern": "x"}, "$defs": {}
            }),
            &[(json!({"a": 1}), Valid)],
        );
        verdicts(json!(5), &[(json!(5), Undecidable)]);
    }

    #[test]
    fn type_names_and_lists() {
        verdicts(
            json!({"type": "integer"}),
            &[
                (json!(3), Valid),
                (literal("3.0"), Undecidable),
                (literal("1e2"), Undecidable),
                (literal("1.50e1"), Undecidable),
                (literal("3.5"), Invalid),
                (literal("35e-1"), Invalid),
                (literal("1e99999999999999999999"), Undecidable),
                (json!("3"), Invalid),
            ],
        );
        verdicts(
            json!({"type": ["array", "null"]}),
            &[
                (json!([]), Valid),
                (json!(null), Valid),
                (json!({}), Invalid),
            ],
        );
        verdicts(json!({"type": "tuple"}), &[(json!([]), Undecidable)]);
        verdicts(
            json!({"type": ["tuple", "array"]}),
            &[(json!([]), Valid), (json!({}), Undecidable)],
        );
    }

    #[test]
    fn nullable_adds_null_to_the_type_beside_it_and_nothing_else() {
        verdicts(
            json!({"type": "array", "nullable": true, "maxItems": 1}),
            &[
                (json!(null), Valid),
                (json!([1]), Valid),
                (json!([1, 2]), Invalid),
                (json!({}), Invalid),
            ],
        );
        verdicts(
            json!({"type": "array", "nullable": false}),
            &[(json!([]), Valid), (json!(null), Invalid)],
        );
        verdicts(
            json!({"enum": [1], "nullable": true}),
            &[(json!(null), Invalid), (json!(1), Valid)],
        );
    }

    /// The grammar compiler's no-constraint keywords and the vendor
    /// annotations hold for every value.
    #[test]
    fn keywords_that_constrain_nothing_hold() {
        verdicts(
            json!({
                "$id": "x", "id": "y", "$anchor": "a", "$vocabulary": {}, "$dynamicAnchor": "d",
                "$recursiveAnchor": true, "definitions": {}, "enumDescriptions": ["e"],
                "contentEncoding": "base64", "contentMediaType": "text/plain",
                "contentSchema": false, "x-order": 1
            }),
            &[
                (json!("YQ=="), Valid),
                (json!([1]), Valid),
                (json!(null), Valid),
            ],
        );
    }

    #[test]
    fn a_format_holds_for_every_value_but_a_string() {
        verdicts(
            json!({"type": "integer", "format": "int32", "minimum": 0}),
            &[(json!(3), Valid), (json!(-1), Invalid)],
        );
        verdicts(
            json!({"format": "date"}),
            &[(json!([1]), Valid), (json!("2026-10-01"), Undecidable)],
        );
    }

    #[test]
    fn const_and_enum_compare_numbers_by_value() {
        verdicts(
            json!({"const": [1, {"a": 2.5}]}),
            &[
                (literal("[1.0, {\"a\": 2.50}]"), Valid),
                (json!([1, {"a": 2}]), Invalid),
                (json!([1]), Invalid),
            ],
        );
        verdicts(
            json!({"enum": [1, "x", null]}),
            &[
                (literal("1e0"), Valid),
                (json!("x"), Valid),
                (json!(null), Valid),
                (json!(2), Invalid),
            ],
        );
        verdicts(
            json!({"enum": [literal("1e99999999999999999999")]}),
            &[(json!(1), Undecidable)],
        );
        verdicts(json!({"enum": "x"}), &[(json!("x"), Undecidable)]);
    }

    #[test]
    fn item_counts() {
        verdicts(
            json!({"minItems": 1, "maxItems": 2}),
            &[
                (json!([]), Invalid),
                (json!([1]), Valid),
                (json!([1, 2]), Valid),
                (json!([1, 2, 3]), Invalid),
                (json!("not an array"), Valid),
            ],
        );
        verdicts(json!({"maxItems": "2"}), &[(json!([1]), Undecidable)]);
        verdicts(json!({"maxItems": -1}), &[(json!([1]), Undecidable)]);
    }

    #[test]
    fn items_and_prefix_items() {
        verdicts(
            json!({"items": {"type": "string"}}),
            &[
                (json!([]), Valid),
                (json!(["a", "b"]), Valid),
                (json!(["a", 1]), Invalid),
            ],
        );
        verdicts(
            json!({"items": false}),
            &[(json!([]), Valid), (json!([1]), Invalid)],
        );
        verdicts(
            json!({"prefixItems": [{"type": "integer"}, {"type": "string"}], "items": false}),
            &[
                (json!([1]), Valid),
                (json!([1, "a"]), Valid),
                (json!(["a"]), Invalid),
                (json!([1, "a", 2]), Invalid),
            ],
        );
        verdicts(
            json!({"items": [{"type": "integer"}]}),
            &[(json!([1]), Undecidable)],
        );
    }

    #[test]
    fn object_keywords() {
        verdicts(
            json!({
                "required": ["a"],
                "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
                "additionalProperties": false,
                "minProperties": 1,
                "maxProperties": 2
            }),
            &[
                (json!({"a": "x"}), Valid),
                (json!({"a": "x", "b": 1}), Valid),
                (json!({"b": 1}), Invalid),
                (json!({"a": 1}), Invalid),
                (json!({"a": "x", "c": 1}), Invalid),
                (json!([1]), Valid),
            ],
        );
        verdicts(
            json!({"additionalProperties": {"type": "boolean"}, "maxProperties": 1}),
            &[
                (json!({}), Valid),
                (json!({"k": true}), Valid),
                (json!({"k": 1}), Invalid),
                (json!({"j": true, "k": false}), Invalid),
            ],
        );
        verdicts(json!({"required": [1]}), &[(json!({}), Undecidable)]);
        verdicts(
            json!({"properties": [], "additionalProperties": false}),
            &[(json!({}), Undecidable)],
        );
    }

    #[test]
    fn numeric_bounds_are_exact() {
        verdicts(
            json!({"minimum": 1, "maximum": 5}),
            &[
                (json!(1), Valid),
                (json!(5), Valid),
                (literal("5.0"), Valid),
                (literal("5.0000000000000000000001"), Invalid),
                (literal("0.99999999999999999999"), Invalid),
                (json!(-3), Invalid),
                (json!("9"), Valid),
            ],
        );
        verdicts(
            json!({"exclusiveMinimum": -2.5, "exclusiveMaximum": literal("1e3")}),
            &[
                (literal("-2.5"), Invalid),
                (literal("-2.49"), Valid),
                (json!(999), Valid),
                (json!(1000), Invalid),
                (literal("-1e400"), Invalid),
            ],
        );
        verdicts(
            json!({"maximum": literal("18446744073709551616")}),
            &[
                (literal("18446744073709551616"), Valid),
                (literal("18446744073709551617"), Invalid),
            ],
        );
        verdicts(
            json!({"exclusiveMaximum": true, "maximum": 5}),
            &[(json!(3), Undecidable), (json!(6), Invalid)],
        );
        verdicts(json!({"maximum": "5"}), &[(json!(3), Undecidable)]);
    }

    #[test]
    fn multiple_of_is_exact_within_its_range() {
        verdicts(
            json!({"multipleOf": 0.1}),
            &[
                (literal("0.3"), Valid),
                (json!(7), Valid),
                (literal("0.35"), Invalid),
                (json!(0), Valid),
            ],
        );
        verdicts(
            json!({"multipleOf": 3}),
            &[(json!(9), Valid), (json!(-9), Valid), (json!(10), Invalid)],
        );
        verdicts(json!({"multipleOf": 3}), &[(literal("1e400"), Undecidable)]);
        verdicts(json!({"multipleOf": 0}), &[(json!(1), Undecidable)]);
        verdicts(json!({"multipleOf": -2}), &[(json!(4), Undecidable)]);
    }

    /// Lengths count Unicode scalar values, not bytes or UTF-16 units.
    #[test]
    fn nested_string_lengths_count_scalar_values() {
        verdicts(
            json!({"items": {"minLength": 2, "maxLength": 3}}),
            &[
                (json!(["ab", "abc"]), Valid),
                (json!(["é😀"]), Valid),
                (json!(["😀😀😀"]), Valid),
                (json!(["😀😀😀😀"]), Invalid),
                (json!(["a"]), Invalid),
                (json!([1]), Valid),
            ],
        );
    }

    #[test]
    fn nesting_recurses() {
        verdicts(
            json!({"items": {
                "type": "object",
                "required": ["xs"],
                "properties": {"xs": {"type": "array", "items": {"maximum": 2}}}
            }}),
            &[
                (json!([{"xs": [1, 2]}]), Valid),
                (json!([{"xs": [1, 3]}]), Invalid),
                (json!([{"xs": [1]}, {}]), Invalid),
            ],
        );
        verdicts(
            json!({"items": {"properties": {"s": {"pattern": "^a$"}}}}),
            &[
                (json!([{"s": "a"}]), Undecidable),
                (json!([{"s": 1}]), Valid),
            ],
        );
    }

    #[test]
    fn unions_and_conjunctions_are_decided_three_ways() {
        let any_of = json!({"anyOf": [{"type": "integer"}, {"type": "string", "pattern": "^a"}]});
        verdicts(
            any_of,
            &[
                (json!(1), Valid),
                (json!("a"), Undecidable),
                (json!(null), Invalid),
            ],
        );
        let all_of = json!({"allOf": [{"type": "array"}, {"maxItems": 1}]});
        verdicts(
            all_of,
            &[
                (json!([1]), Valid),
                (json!([1, 2]), Invalid),
                (json!({}), Invalid),
            ],
        );
        verdicts(
            json!({"allOf": [{"maxItems": 1}, {"uniqueItems": true}]}),
            &[(json!([1]), Undecidable), (json!([1, 1]), Invalid)],
        );
    }

    /// Two branches holding fail `oneOf` whatever an undecided third says,
    /// and one holding is enough only once every other is decided not to.
    #[test]
    fn one_of_needs_every_other_branch_decided() {
        let one_of = json!({"oneOf": [
            {"type": "integer"},
            {"minimum": 0},
            {"type": "string", "pattern": "^a"}
        ]});
        verdicts(
            one_of,
            &[
                (json!(3), Invalid),
                (json!(-3), Valid),
                (literal("0.5"), Valid),
                (json!("a"), Undecidable),
                // `minimum` holds for a non-number, and nothing else does.
                (json!(null), Valid),
            ],
        );
        verdicts(
            json!({"oneOf": [{"type": "string"}, {"maxLength": 5}, {"pattern": "^a"}]}),
            &[(json!("ab"), Invalid), (json!("abcdefg"), Undecidable)],
        );
        verdicts(
            json!({"oneOf": [{"type": "integer"}, {"type": "boolean"}]}),
            &[
                (json!(1), Valid),
                (json!(true), Valid),
                (json!(null), Invalid),
            ],
        );
    }

    #[test]
    fn not_and_conditionals_are_exact() {
        verdicts(
            json!({"not": {"maxItems": 1}}),
            &[
                (json!([1, 2]), Valid),
                (json!([1]), Invalid),
                (json!("x"), Invalid),
            ],
        );
        verdicts(
            json!({"not": {"pattern": "^a"}}),
            &[(json!("a"), Undecidable), (json!(1), Invalid)],
        );
        let conditional = json!({
            "if": {"type": "array"},
            "then": {"maxItems": 1},
            "else": {"type": "integer"}
        });
        verdicts(
            conditional,
            &[
                (json!([1]), Valid),
                (json!([1, 2]), Invalid),
                (json!(3), Valid),
                (json!("x"), Invalid),
            ],
        );
        // An undecided condition is decided when both branches agree.
        verdicts(
            json!({"if": {"pattern": "^a"}, "then": {"type": "string"}, "else": {"type": "string"}}),
            &[(json!("b"), Valid), (json!(1), Invalid)],
        );
        verdicts(
            json!({"if": {"pattern": "^a"}, "then": {"maxLength": 1}}),
            &[(json!("ab"), Undecidable), (json!("a"), Valid)],
        );
        verdicts(json!({"if": false, "then": false}), &[(json!(1), Valid)]);
        verdicts(json!({"then": false, "else": false}), &[(json!(1), Valid)]);
    }

    /// A malformed combinator is not taken for the vacuous truth it would be.
    #[test]
    fn empty_lists_are_undecidable() {
        for schema in [
            json!({"allOf": []}),
            json!({"anyOf": []}),
            json!({"oneOf": []}),
            json!({"enum": []}),
            json!({"type": []}),
        ] {
            verdicts(schema, &[(json!(1), Undecidable)]);
        }
    }

    /// A pattern can name a member that is then not additional, so a sibling
    /// `patternProperties` leaves `additionalProperties` undecided rather than
    /// wrong.
    #[test]
    fn additional_properties_beside_pattern_properties_are_undecidable() {
        verdicts(
            json!({"patternProperties": {"^x": true}, "additionalProperties": false}),
            &[(json!({"x1": 1}), Undecidable), (json!([1]), Valid)],
        );
        verdicts(
            json!({"not": {"patternProperties": {"^x": true}, "additionalProperties": false}}),
            &[(json!({"x1": 1}), Undecidable)],
        );
    }

    #[test]
    fn unimplemented_keywords_are_undecidable_where_they_apply() {
        for (schema, value) in [
            (json!({"pattern": "^a$"}), json!("a")),
            (json!({"format": "date"}), json!("2020-01-01")),
            (json!({"$ref": "#/$defs/x"}), json!(1)),
            (json!({"uniqueItems": true}), json!([1])),
            (json!({"contains": true}), json!([1])),
            (json!({"additionalItems": false}), json!([1])),
            (json!({"unevaluatedItems": false}), json!([1])),
            (json!({"patternProperties": {"a": true}}), json!({"a": 1})),
            (json!({"propertyNames": {"maxLength": 1}}), json!({"a": 1})),
            (json!({"dependentRequired": {"a": ["b"]}}), json!({"a": 1})),
            (json!({"dependentSchemas": {"a": true}}), json!({"a": 1})),
            (json!({"unevaluatedProperties": false}), json!({"a": 1})),
            (
                json!({"discriminator": {"propertyName": "kind"}}),
                json!({"a": 1}),
            ),
        ] {
            assert_eq!(
                validate(&schema, &value),
                Undecidable,
                "{schema} on {value}"
            );
        }
        // An undecidable keyword cannot rescue a value another one rules out.
        verdicts(
            json!({"uniqueItems": true, "maxItems": 1}),
            &[(json!([1, 1]), Invalid)],
        );
        verdicts(json!({"uniqueItems": false}), &[(json!([1, 1]), Valid)]);
    }

    /// Every keyword the static report names is one the check returns
    /// undecided for, and every one it passes over is decided.
    #[test]
    fn the_report_names_the_keyword_the_check_never_decides() {
        for (fragment, kind, value, named) in [
            (json!({"maxItems": 2}), ValueKind::Array, json!([1]), None),
            (
                json!({"items": {"type": "string", "format": "date"}}),
                ValueKind::Array,
                json!(["2026-10-01"]),
                Some("format"),
            ),
            (
                json!({"type": ["string", "integer"], "maximum": 5, "pattern": "^a"}),
                ValueKind::Integer,
                json!(3),
                None,
            ),
            (
                json!({"items": {"type": "integer", "format": "int32"}}),
                ValueKind::Array,
                json!([1]),
                None,
            ),
            (
                json!({"properties": {"a": {"$ref": "#/x"}}}),
                ValueKind::Object,
                json!({"a": 1}),
                Some("$ref"),
            ),
            (
                json!({"anyOf": [{"type": "integer"}, {"uniqueItems": true}]}),
                ValueKind::Array,
                json!([1]),
                Some("uniqueItems"),
            ),
            (
                json!({"then": {"pattern": "^a"}, "maxItems": 3}),
                ValueKind::Array,
                json!(["a"]),
                None,
            ),
        ] {
            assert_eq!(undecided(&fragment, kind), named, "{fragment}");
            let verdict = validate(&fragment, &value);
            assert_eq!(
                verdict == Undecidable,
                named.is_some(),
                "{fragment} on {value}: {verdict:?}"
            );
        }
    }
}

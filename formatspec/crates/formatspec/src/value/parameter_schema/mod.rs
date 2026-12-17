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

//! Plan-time JSON-Schema rules for `parameter_tags`. A declared string is raw;
//! every other type is `tojson`. A root that is not an object is refused.

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt,
};

use serde::{Deserialize, Serialize};
use serde_json::Value;

mod guard;
mod nested;
pub(crate) mod opened;
mod resolve;
mod state;
pub(crate) mod validate;

pub(crate) use nested::NestedPlan;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ParameterPlan {
    pub(crate) properties: BTreeMap<String, ValuePlan>,
    pub(crate) required: BTreeSet<String>,
    /// The rule for an undeclared parameter, or `None` when the schema closed
    /// the object.
    pub(crate) additional: Option<ValuePlan>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct ValuePlan {
    alternatives: Vec<Alternative>,
}

/// Decode order: self-identifying forms first, raw string last.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub(crate) enum ValueKind {
    Integer,
    Number,
    Boolean,
    Null,
    Array,
    Object,
    String,
}

/// Schema fragments a reading must satisfy: every fragment of any one row.
/// One empty row admits every reading; no rows admits none.
type Rows = Vec<Vec<Value>>;

#[derive(Debug, Clone, Eq, Serialize, Deserialize)]
struct Alternative {
    kind: ValueKind,
    exact: Option<Vec<Value>>,
    /// Set only on a narrowed arm a string arm could also claim: the reading
    /// is taken only once it validates against these rows, and otherwise
    /// `decode` falls through to the next arm. A seed without it reads as
    /// before the field existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    guard: Option<Rows>,
    /// What narrows this arm past what [`Alternative::accepts`] checks.
    /// Plan-time only, so it stays out of the seed and of equality.
    #[serde(skip)]
    narrowing: Narrowing,
}

impl PartialEq for Alternative {
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind && self.exact == other.exact && self.guard == other.guard
    }
}

/// Rows of the schema nodes a reading must satisfy, by id, recorded while
/// planning and copied into a guard only for an arm that needs one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
enum Narrowing {
    /// The arm admits every value of its kind and `exact`.
    #[default]
    None,
    /// Every fragment of some row must hold. No row is empty, each is sorted
    /// and free of repeats, and there are at most [`MAX_NARROWING_ROWS`],
    /// each of at most [`MAX_ROW_FRAGMENTS`].
    Rows(Vec<Vec<state::FragmentId>>),
    /// Narrowed past what a guard may say, so no reading can be proven.
    Unbounded,
}

/// Bounds a narrowing; past either bound the arm keeps the plan's refusal.
const MAX_NARROWING_ROWS: usize = 16;
/// The characters JSON skips between tokens.
const JSON_WHITESPACE: &[char] = &[' ', '\t', '\n', '\r'];
const MAX_ROW_FRAGMENTS: usize = 32;

impl Narrowing {
    fn of(fragment: state::FragmentId) -> Self {
        Self::Rows(vec![vec![fragment]])
    }

    fn and(&self, other: &Self) -> Self {
        match (self, other) {
            (Self::None, other) | (other, Self::None) => other.clone(),
            (Self::Unbounded, _) | (_, Self::Unbounded) => Self::Unbounded,
            (Self::Rows(mine), Self::Rows(theirs)) => Self::bounded(
                mine.iter()
                    .flat_map(|mine| {
                        theirs
                            .iter()
                            .map(move |theirs| [mine.as_slice(), theirs].concat())
                    })
                    .collect(),
            ),
        }
    }

    fn or(self, other: Self) -> Self {
        match (self, other) {
            (Self::None, _) | (_, Self::None) => Self::None,
            (Self::Unbounded, _) | (_, Self::Unbounded) => Self::Unbounded,
            (Self::Rows(mut mine), Self::Rows(theirs)) => {
                mine.extend(theirs);
                Self::bounded(mine)
            }
        }
    }

    fn bounded(mut rows: Vec<Vec<state::FragmentId>>) -> Self {
        for row in &mut rows {
            row.sort_unstable();
            row.dedup();
        }
        rows.sort();
        rows.dedup();
        if rows.len() > MAX_NARROWING_ROWS || rows.iter().any(|row| row.len() > MAX_ROW_FRAGMENTS) {
            Self::Unbounded
        } else {
            Self::Rows(rows)
        }
    }
}

/// A tool's parameter schema the `parameter_tags` surface cannot plan, and which
/// parameter it was; `parameter` is `None` for the schema as a whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchemaPlanError {
    pub parameter: Option<String>,
    pub cause: SchemaPlanCause,
}

/// Why a parameter schema was refused. Distinct causes, so the host's report
/// says which: the strict entry point answers a 400 naming one, and the
/// relaxed plan serves the tool anyway — a fallback reading, or an opened
/// tool — reporting the cause beside the relaxation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SchemaPlanCause {
    #[error("the name cannot be spelled in a parameter tag")]
    UnspellableKey,
    /// The raw text a string arm admits could read as a narrowed arm, and the
    /// string arm is narrowed or exact itself, so a reading that fails the
    /// arm's check has no reading left that is sure to hold.
    #[error("more than one JSON reading of the same emitted value")]
    AmbiguousValue,
    /// A keyword the surface can neither enforce nor read back.
    #[error("unsupported schema keyword {0:?}")]
    UnsupportedKeyword(&'static str),
    #[error("schema is too large")]
    TooLarge,
    #[error("schema is nested or chained too deeply")]
    TooDeep,
}

impl SchemaPlanCause {
    /// A short, stable label for metrics. Logs carry the full `Display`,
    /// including the unsupported keyword's name.
    #[must_use]
    pub fn label(&self) -> &'static str {
        match self {
            Self::UnspellableKey => "unspellable_key",
            Self::AmbiguousValue => "ambiguous_value",
            Self::UnsupportedKeyword(_) => "unsupported_keyword",
            Self::TooLarge => "too_large",
            Self::TooDeep => "too_deep",
        }
    }
}

impl SchemaPlanError {
    fn schema(cause: SchemaPlanCause) -> Self {
        Self {
            parameter: None,
            cause,
        }
    }

    fn parameter(name: &str, cause: SchemaPlanCause) -> Self {
        Self {
            parameter: Some(name.to_string()),
            cause,
        }
    }
}

impl fmt::Display for SchemaPlanError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.parameter {
            Some(parameter) => write!(f, "parameter {parameter:?}: {}", self.cause),
            None => write!(f, "{}", self.cause),
        }
    }
}

impl std::error::Error for SchemaPlanError {}

impl ParameterPlan {
    /// The plan for a call no schema types, such as one to a tool the
    /// request never declared. Its scalars stay strings, as vLLM's
    /// `qwen3_coder` parser keeps them (the MiMo-V2 parse oracle's
    /// `undeclared_function`).
    pub(crate) fn open() -> Self {
        Self {
            properties: BTreeMap::new(),
            required: BTreeSet::new(),
            additional: Some(ValuePlan::any()),
        }
    }

    /// This plan for a call no grammar held to its schema: a value still
    /// reads as declared where a declared reading takes it, and one the
    /// schema refuses (mistyped, undeclared or missing) reads as the open
    /// plan reads it rather than failing the call.
    pub(crate) fn lenient(self) -> Self {
        Self {
            properties: self
                .properties
                .into_iter()
                .map(|(name, value)| (name, value.or_any()))
                .collect(),
            required: BTreeSet::new(),
            additional: Some(
                self.additional
                    .map_or_else(ValuePlan::any, ValuePlan::or_any),
            ),
        }
    }

    #[cfg(test)]
    pub(crate) fn from_schema(schema: &Value) -> Result<Self, SchemaPlanError> {
        resolve_parameter_schema(Some(schema))
    }
}

/// A tool that declares no schema takes any object, as the empty schema does.
pub(crate) fn resolve_parameter_schema(
    schema: Option<&Value>,
) -> Result<ParameterPlan, SchemaPlanError> {
    let schema = schema.unwrap_or(&Value::Bool(true));
    let mut state = state::ResolverState::new(schema).map_err(SchemaPlanError::schema)?;
    resolve::parameter_plan(schema, &mut state)
}

/// The plan with fallback readings for a value with more than one JSON
/// reading (DISTINF-657): the strict plan cannot order the two readings,
/// so the value keeps its guards and reads behind them, rather than
/// refusing the tool. Returns the parameters that read
/// that way — `None` names the rule on undeclared ones — so the caller can
/// report each one.
pub(crate) fn resolve_parameter_schema_with_fallback(
    schema: Option<&Value>,
) -> Result<(ParameterPlan, Vec<Option<String>>), SchemaPlanError> {
    let schema = schema.unwrap_or(&Value::Bool(true));
    let mut state = state::ResolverState::new(schema).map_err(SchemaPlanError::schema)?;
    resolve::parameter_plan_with_fallback(schema, &mut state)
}

impl ValuePlan {
    /// Scalars stay strings; only `[]`/`{}` self-identify.
    fn any() -> Self {
        Self {
            alternatives: [ValueKind::Array, ValueKind::Object, ValueKind::String]
                .map(|kind| Alternative::of_kind(kind, None))
                .to_vec(),
        }
    }

    /// A value whose schema names no type, declared or admitted by an open
    /// object: any JSON value, so a scalar reads as the JSON it spells before
    /// it falls back to the text.
    /// A template that renders history with `| string` writes `37` and
    /// `False` for these the same way it writes the strings, and the model
    /// copies them back expecting the typed value (AGENT-920).
    fn untyped() -> Self {
        Self {
            alternatives: [
                ValueKind::Null,
                ValueKind::Boolean,
                ValueKind::Integer,
                ValueKind::Number,
                ValueKind::Array,
                ValueKind::Object,
                ValueKind::String,
            ]
            .map(|kind| Alternative::of_kind(kind, None))
            .to_vec(),
        }
    }

    /// These readings, then the undeclared ones for whatever none accepts.
    fn or_any(mut self) -> Self {
        self.alternatives.extend(Self::any().alternatives);
        self
    }

    pub(crate) fn decode(&self, raw: &str) -> Option<Value> {
        self.alternatives
            .iter()
            .find_map(|alternative| alternative.accepts(raw))
    }

    pub(crate) fn admits_container(&self) -> bool {
        self.alternatives
            .iter()
            .any(|alternative| matches!(alternative.kind, ValueKind::Array | ValueKind::Object))
    }

    fn of(kind: ValueKind) -> Self {
        Self {
            alternatives: vec![Alternative::of_kind(kind, None)],
        }
    }

    /// `None` when no arm is guarded; otherwise the first keyword a guard
    /// holds that its check never decides, if any.
    fn guard_report(&self) -> Option<Option<&str>> {
        let mut guarded = self
            .alternatives
            .iter()
            .filter_map(|alternative| Some((alternative.kind, alternative.guard.as_ref()?)))
            .peekable();
        guarded.peek()?;
        Some(guarded.find_map(|(kind, rows)| {
            rows.iter()
                .flatten()
                .find_map(|fragment| validate::undecided(fragment, kind))
        }))
    }
}

impl ParameterPlan {
    /// The parameters read by a guard, by name (`None` for an undeclared
    /// one), each with the first keyword its guard never decides.
    pub(crate) fn guarded(&self) -> impl Iterator<Item = (Option<&str>, Option<&str>)> {
        self.properties
            .iter()
            .map(|(name, plan)| (Some(name.as_str()), plan))
            .chain(self.additional.iter().map(|plan| (None, plan)))
            .filter_map(|(name, plan)| Some((name, plan.guard_report()?)))
    }
}

impl Alternative {
    fn of_kind(kind: ValueKind, exact: Option<Vec<Value>>) -> Self {
        Self {
            kind,
            exact,
            guard: None,
            narrowing: Narrowing::None,
        }
    }

    fn accepts(&self, raw: &str) -> Option<Value> {
        let value = decode_kind(self.kind, raw)?;
        let exact = self
            .exact
            .as_ref()
            .is_none_or(|allowed| allowed.iter().any(|allowed| values_equal(&value, allowed)));
        let guarded = self.guard.as_ref().is_none_or(|rows| {
            rows.iter().any(|row| {
                row.iter()
                    .all(|schema| validate::validate(schema, &value) == validate::Verdict::Valid)
            })
        });
        if !(exact && guarded) {
            return None;
        }
        // An integer written with an exponent reaches the client as the
        // integer, not a float it would parse `7e17` as. An `enum` or `const`
        // keeps the literal it matched.
        Some(match value {
            Value::Number(number) if self.kind == ValueKind::Integer && self.exact.is_none() => {
                Value::Number(integral(number, raw.trim()))
            }
            value => value,
        })
    }
}

pub(super) fn declared_parameter_name_is_valid(name: &str) -> bool {
    !name
        .chars()
        .any(|ch| matches!(ch, '>' | '"' | '\\') || (ch.is_control() && ch != '\t'))
}

/// Whether `name` is a key the grammar lets the model spell for a parameter the
/// schema does not declare: the `qwen_xml` key alphabet of the patched
/// xgrammar. The template writes any key verbatim, `備考` or `Offset (°C)`, so
/// the key is any non-empty name without an angle bracket or a control
/// character (C0, DEL, C1) that does not start with whitespace. A trailing
/// space is kept: the grammar refuses one only where a stripping reader would
/// read the key as a declared name.
pub(crate) fn dynamic_parameter_name_is_valid(name: &str) -> bool {
    let Some(first) = name.chars().next() else {
        return false;
    };
    !first.is_whitespace()
        && !name
            .chars()
            .any(|character| matches!(character, '<' | '>') || character.is_control())
}

fn kind_of(value: &Value) -> ValueKind {
    match value {
        Value::String(_) => ValueKind::String,
        Value::Number(number) if number_is_integer(number) => ValueKind::Integer,
        Value::Number(_) => ValueKind::Number,
        Value::Bool(_) => ValueKind::Boolean,
        Value::Null => ValueKind::Null,
        Value::Array(_) => ValueKind::Array,
        Value::Object(_) => ValueKind::Object,
    }
}

fn kind_from_name(name: &str) -> Result<ValueKind, SchemaPlanCause> {
    match name {
        "string" => Ok(ValueKind::String),
        "integer" => Ok(ValueKind::Integer),
        "number" => Ok(ValueKind::Number),
        "boolean" => Ok(ValueKind::Boolean),
        "null" => Ok(ValueKind::Null),
        "array" => Ok(ValueKind::Array),
        "object" => Ok(ValueKind::Object),
        _ => Err(SchemaPlanCause::UnsupportedKeyword("type")),
    }
}

/// Reads `raw` as a value of `kind` the way a renderer that leaves values
/// untyped could have written it: whitespace around it, `True` and `FALSE`,
/// an integer with a leading `+` or zero or an integral exponent, and an
/// empty element as `null` or an empty container. A string is the text
/// exactly as written; the caller keeps any other reading only where it
/// passes the schema.
fn decode_plain_text(kind: ValueKind, raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    match kind {
        ValueKind::String => Some(Value::String(raw.to_string())),
        ValueKind::Boolean if trimmed.eq_ignore_ascii_case("true") => Some(Value::Bool(true)),
        ValueKind::Boolean if trimmed.eq_ignore_ascii_case("false") => Some(Value::Bool(false)),
        ValueKind::Null if trimmed.is_empty() => Some(Value::Null),
        ValueKind::Object if trimmed.is_empty() => Some(Value::Object(serde_json::Map::new())),
        ValueKind::Array if trimmed.is_empty() => Some(Value::Array(Vec::new())),
        ValueKind::Integer => match decode_kind(kind, trimmed) {
            Some(Value::Number(number)) => Some(Value::Number(integral(number, trimmed))),
            _ => trimmed
                .parse::<i64>()
                .ok()
                .map(|n| Value::Number(serde_json::Number::from(n))),
        },
        _ => decode_kind(kind, trimmed),
    }
}

/// Reads `raw` as a value of `kind` only where its trimmed text is that
/// value's JSON: `-4200`, `0.5`, `false`, `null`, `[1]`. Unlike
/// [`decode_plain_text`] it takes none of the renderer's other spellings,
/// so it may run before a string arm without rewriting `007` or `None`.
fn decode_json_text(kind: ValueKind, raw: &str) -> Option<Value> {
    let trimmed = raw.trim();
    let value: Value = serde_json::from_str(trimmed).ok()?;
    match (kind, &value) {
        (ValueKind::Integer, Value::Number(number)) if number_is_integer(number) => {
            Some(Value::Number(integral(number.clone(), trimmed)))
        }
        (ValueKind::Number, Value::Number(_)) => Some(value),
        (kind, value) if kind_of(value) == kind => Some(value.clone()),
        _ => None,
    }
}

/// `1e3` read as an integer is `1000`, not the float. The integer comes from
/// the decimal text `raw`, not the float, so `7e17` is `700000000000000000`
/// exactly; one outside `i64` and `u64` stays the number as written.
fn integral(number: serde_json::Number, raw: &str) -> serde_json::Number {
    if number.is_i64() || number.is_u64() {
        return number;
    }
    let Some((negative, digits, zeros)) = integer_key(raw) else {
        return number;
    };
    let Ok(zeros) = usize::try_from(zeros) else {
        return number;
    };
    if digits.len().saturating_add(zeros) > 20 {
        return number;
    }
    let text = format!(
        "{}{digits}{}",
        if negative { "-" } else { "" },
        "0".repeat(zeros)
    );
    text.parse::<i64>()
        .map(serde_json::Number::from)
        .or_else(|_| text.parse::<u64>().map(serde_json::Number::from))
        .unwrap_or(number)
}

fn decode_kind(kind: ValueKind, raw: &str) -> Option<Value> {
    match kind {
        ValueKind::String => Some(Value::String(raw.to_string())),
        // Templates that render a call's history with `| string` (Nemotron
        // 3.5, Qwen 3.5) write `False` and `None` where the call held
        // `false` and `null`, and the model copies them back (AGENT-920).
        // JSON whitespace around a literal is skipped, as `serde_json` skips
        // it around a number: the model sometimes writes ` None`.
        ValueKind::Boolean => match raw.trim_matches(JSON_WHITESPACE) {
            "true" | "True" => Some(Value::Bool(true)),
            "false" | "False" => Some(Value::Bool(false)),
            _ => None,
        },
        ValueKind::Null => {
            matches!(raw.trim_matches(JSON_WHITESPACE), "null" | "None").then_some(Value::Null)
        }
        ValueKind::Integer => serde_json::from_str::<Value>(raw)
            .ok()
            .filter(|value| value.as_number().is_some_and(number_is_integer)),
        ValueKind::Number => serde_json::from_str(raw)
            .ok()
            .filter(|value: &Value| value.is_number()),
        expected => serde_json::from_str(raw)
            .ok()
            .filter(|value| kind_of(value) == expected),
    }
}

fn values_equal(left: &Value, right: &Value) -> bool {
    left == right
        || matches!(
            (left, right),
            (Value::Number(left), Value::Number(right)) if numbers_equal(left, right)
        )
}

fn numbers_equal(left: &serde_json::Number, right: &serde_json::Number) -> bool {
    match (
        integer_key(&left.to_string()),
        integer_key(&right.to_string()),
    ) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

/// JSON Schema `integer` is a numeric value: `1.0` and `1e3` count.
fn number_is_integer(number: &serde_json::Number) -> bool {
    integer_key(&number.to_string()).is_some()
}

/// Canonical integer, or `None` when the token has a fractional part.
fn integer_key(token: &str) -> Option<(bool, String, i64)> {
    let negative = token.starts_with('-');
    let token = token.strip_prefix('-').unwrap_or(token);
    let (coeff, exponent) = match token.find(['e', 'E']) {
        Some(index) => (token.get(..index)?, token[index + 1..].parse::<i64>().ok()?),
        None => (token, 0),
    };
    let (integer, fraction) = match coeff.find('.') {
        Some(index) => (coeff.get(..index)?, coeff.get(index + 1..)?),
        None => (coeff, ""),
    };
    if integer.is_empty()
        || !integer.bytes().all(|byte| byte.is_ascii_digit())
        || !fraction.bytes().all(|byte| byte.is_ascii_digit())
    {
        return None;
    }
    let shift = exponent.checked_sub(i64::try_from(fraction.len()).ok()?)?;
    let mut digits = String::with_capacity(integer.len() + fraction.len());
    digits.push_str(integer);
    digits.push_str(fraction);
    if shift < 0 {
        let drop = usize::try_from(shift.unsigned_abs()).ok()?;
        if drop > digits.len() {
            return digits
                .bytes()
                .all(|byte| byte == b'0')
                .then_some((false, "0".into(), 0));
        }
        if !digits[digits.len() - drop..]
            .bytes()
            .all(|byte| byte == b'0')
        {
            return None;
        }
        digits.truncate(digits.len() - drop);
    }
    let extra = shift.max(0);
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        return Some((false, "0".into(), 0));
    }
    let trailing = stripped
        .bytes()
        .rev()
        .take_while(|&byte| byte == b'0')
        .count();
    Some((
        negative,
        stripped[..stripped.len() - trailing].to_string(),
        extra.checked_add(i64::try_from(trailing).ok()?)?,
    ))
}

fn merge_exact(existing: &mut Option<Vec<Value>>, incoming: Option<&[Value]>) {
    match (existing.as_mut(), incoming) {
        (Some(existing), Some(incoming)) => {
            for value in incoming {
                if !existing.iter().any(|kept| values_equal(kept, value)) {
                    existing.push(value.clone());
                }
            }
        }
        (_, None) => *existing = None,
        (None, Some(_)) => {}
    }
}

fn intersect_exact(left: Option<&[Value]>, right: Option<&[Value]>) -> Option<Option<Vec<Value>>> {
    match (left, right) {
        (None, None) => Some(None),
        (Some(values), None) | (None, Some(values)) => Some(Some(values.to_vec())),
        (Some(left), Some(right)) => {
            let values: Vec<Value> = left
                .iter()
                .filter(|value| right.iter().any(|other| values_equal(value, other)))
                .cloned()
                .collect();
            (!values.is_empty()).then_some(Some(values))
        }
    }
}

#[cfg(test)]
mod tests;

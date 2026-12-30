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
//! CPython semantics the prompt bytes depend on. The reference interpolates,
//! serializes and tests values through CPython, so number formatting and truthiness
//! follow CPython's rules rather than Rust's.

use std::borrow::Cow;

use icu_properties::{CodePointMapData, props::GeneralCategory};
use serde_json::{Number, Value};

/// Decimal exponents CPython prints positionally, using exponential form outside.
const POSITIONAL_EXPONENTS: std::ops::Range<i32> = -4..16;

/// As CPython's `repr` spells a float: shortest round-tripping digits, exponent always
/// signed and at least two digits. Rust spells the same number differently three ways, each
/// changing the prompt bytes and so the ids:
///
/// | value | reference | Rust `{}` | Rust `{:e}` |
/// |---|---|---|---|
/// | `1e-6`  | `1e-06`  | `0.000001`                 | `1e-6`  |
/// | `1e21`  | `1e+21`  | `1000000000000000000000`    | `1e21`  |
/// | `1.0`   | `1.0`    | `1`                        | `1e0`   |
///
/// Integers and in-window fractional floats agree, so a `1.5` case misses all of this.
pub(crate) fn python_float_repr(v: f64) -> String {
    if !v.is_finite() {
        // Unreachable from a request, since JSON carries no non-finite number.
        return match (v.is_nan(), v.is_sign_negative()) {
            (true, _) => "nan".to_string(),
            (_, true) => "-inf".to_string(),
            (_, false) => "inf".to_string(),
        };
    }
    // `LowerExp` gives exactly the pair CPython decides between.
    let sci = format!("{v:e}");
    let (mantissa, exponent) = sci.split_once('e').expect("LowerExp emits an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp emits a decimal exponent");
    if !POSITIONAL_EXPONENTS.contains(&exponent) {
        let sign = if exponent < 0 { '-' } else { '+' };
        return format!("{mantissa}e{sign}{:02}", exponent.abs());
    }
    // Rust's `Display` never goes exponential, so it agrees in-window apart from the
    // fractional part CPython keeps on an integral value.
    let mut out = format!("{v}");
    if !out.contains('.') {
        out.push_str(".0");
    }
    out
}

/// Everything but a fractional float falls through to minijinja, so escaping is unchanged.
pub(crate) fn set_python_float_formatter(env: &mut minijinja::Environment<'static>) {
    env.set_formatter(|out, state, value| {
        if value.is_number()
            && !value.is_integer()
            && let Ok(f) = f64::try_from(value.clone())
        {
            return Ok(out.write_str(&python_float_repr(f))?);
        }
        minijinja::escape_formatter(out, state, value)
    });
}

/// minijinja's `string` filter spelled as CPython's `str()`: `True`/`False`/`None`, a float
/// by `repr`, and a container by the `repr` of its elements.
pub(crate) fn python_string_filter(value: minijinja::Value) -> Result<String, minijinja::Error> {
    let json: Value = serde_json::to_value(&value).map_err(|e| {
        minijinja::Error::new(
            minijinja::ErrorKind::InvalidOperation,
            format!("string: {e}"),
        )
    })?;
    Ok(crate::python::python_str(&json).into_owned())
}

/// minijinja's `trim` filter on a value CPython would first turn into text. jinja2's `trim` is
/// `soft_str(value).strip()`, so a number or list is trimmed as its `str()`; a string is
/// trimmed as is.
pub(crate) fn python_trim_filter(value: minijinja::Value) -> Result<String, minijinja::Error> {
    match value.as_str() {
        Some(s) => Ok(s.trim().to_string()),
        None => Ok(python_string_filter(value)?.trim().to_string()),
    }
}

/// CPython's `bool(value)`. The references gate on bare `if` statements, so a flag goes
/// through this rather than a bool parse.
pub(crate) fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// `f"{value}"`, i.e. CPython's `str`: a string comes out bare, a container spells its
/// elements with `repr`.
pub(crate) fn python_str(value: &Value) -> Cow<'_, str> {
    match value {
        Value::String(s) => Cow::Borrowed(s),
        _ => Cow::Owned(python_repr(value)),
    }
}

/// CPython's `repr`, which walks a container in insertion order.
pub fn python_repr(value: &Value) -> String {
    match value {
        Value::Null => "None".to_string(),
        Value::Bool(true) => "True".to_string(),
        Value::Bool(false) => "False".to_string(),
        Value::Number(n) => python_number(n),
        Value::String(s) => python_string_repr(s),
        Value::Array(items) => format!(
            "[{}]",
            items.iter().map(python_repr).collect::<Vec<_>>().join(", ")
        ),
        Value::Object(map) => format!(
            "{{{}}}",
            map.iter()
                .map(|(k, v)| format!("{}: {}", python_string_repr(k), python_repr(v)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `str.isprintable()`: false for general categories Cc, Cf, Cs, Co, Cn, Zl, Zp and Zs,
/// with U+0020 SPACE carved back out. A `char` is never a surrogate, so Cs cannot arise.
fn python_printable(c: char) -> bool {
    c == ' '
        || !matches!(
            CodePointMapData::<GeneralCategory>::new().get(c),
            GeneralCategory::Control
                | GeneralCategory::Format
                | GeneralCategory::Surrogate
                | GeneralCategory::PrivateUse
                | GeneralCategory::Unassigned
                | GeneralCategory::LineSeparator
                | GeneralCategory::ParagraphSeparator
                | GeneralCategory::SpaceSeparator
        )
}

/// CPython prefers single quotes, switching to double only to avoid escaping, and escapes
/// every unprintable character. Passing an unprintable through literally would put a raw
/// NUL or a zero-width space in the prompt, changing the bytes and so the ids.
fn python_string_repr(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if python_printable(c) => out.push(c),
            // Widths are CPython's: the shortest escape that holds the codepoint.
            c => {
                let n = c as u32;
                out.push_str(&match n {
                    0x0..=0xFF => format!("\\x{n:02x}"),
                    0x100..=0xFFFF => format!("\\u{n:04x}"),
                    _ => format!("\\U{n:08x}"),
                });
            }
        }
    }
    out.push(quote);
    out
}

/// An integer literal keeps its spelling; a float goes through [`python_float_repr`].
fn python_number(n: &Number) -> String {
    match n.as_f64() {
        Some(f) if n.is_f64() => python_float_repr(f),
        _ => n.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_cpython_repr() {
        // Expected values are CPython `repr(v)`; the groups straddle each rule's edge.
        let cases: &[(f64, &str)] = &[
            (0.0, "0.0"),
            (-0.0, "-0.0"),
            (1.0, "1.0"),
            (-1.0, "-1.0"),
            (1.5, "1.5"),
            (0.1, "0.1"),
            (123.456, "123.456"),
            (0.3333333333333333, "0.3333333333333333"),
            (1e15, "1000000000000000.0"),
            (1e16, "1e+16"),
            (1e17, "1e+17"),
            (1234567890123456.0, "1234567890123456.0"),
            (12345678901234567.0, "1.2345678901234568e+16"),
            (9007199254740992.0, "9007199254740992.0"),
            (1e-4, "0.0001"),
            (1e-5, "1e-05"),
            (1e-6, "1e-06"),
            (1e-7, "1e-07"),
            (2.5e-8, "2.5e-08"),
            (-2.5e-8, "-2.5e-08"),
            (1e100, "1e+100"),
            (1e-100, "1e-100"),
            (1e21, "1e+21"),
            (1.2345678901234568e20, "1.2345678901234568e+20"),
            (5e-324, "5e-324"),
            (f64::MAX, "1.7976931348623157e+308"),
            (f64::MIN, "-1.7976931348623157e+308"),
        ];
        for (value, want) in cases {
            assert_eq!(
                python_float_repr(*value),
                *want,
                "python_float_repr({value:?})"
            );
        }
    }

    #[test]
    fn every_spelling_round_trips() {
        let mut rng = tokenizer_testdata::adversarial::Rng::new(0x2545_F491_4F6C_DD1D);
        for _ in 0..200_000 {
            let v = f64::from_bits(rng.next_u64());
            if !v.is_finite() {
                continue;
            }
            let text = python_float_repr(v);
            let back: f64 = text.parse().unwrap_or_else(|e| panic!("{text:?}: {e}"));
            assert_eq!(back.to_bits(), v.to_bits(), "{text:?} did not round-trip");
        }
    }

    /// The class edges, held offline. `tests/python_repr.rs` drives the whole codepoint
    /// space through a real interpreter; this keeps the rule pinned where that sweep does
    /// not run.
    #[test]
    fn matches_cpython_string_repr() {
        // Expected values are CPython `repr(v)`.
        let cases: &[(&str, &str)] = &[
            ("", "''"),
            ("plain", "'plain'"),
            ("café", "'café'"),
            ("木", "'木'"),
            ("\u{1f600}", "'\u{1f600}'"),
            (" ", "' '"),
            ("it's", "\"it's\""),
            ("say \"hi\"", "'say \"hi\"'"),
            ("both ' and \"", "'both \\' and \"'"),
            ("a\\b", "'a\\\\b'"),
            ("a\tb\nc\rd", "'a\\tb\\nc\\rd'"),
            ("\0", "'\\x00'"),
            ("a\u{1}b", "'a\\x01b'"),
            ("\u{7f}", "'\\x7f'"),
            ("\u{9f}", "'\\x9f'"),
            ("\u{a0}", "'\\xa0'"),
            ("\u{ad}", "'\\xad'"),
            ("\u{200b}", "'\\u200b'"),
            ("\u{2028}", "'\\u2028'"),
            ("\u{2029}", "'\\u2029'"),
            ("\u{3000}", "'\\u3000'"),
            ("\u{e000}", "'\\ue000'"),
            ("\u{fffe}", "'\\ufffe'"),
            ("\u{e0001}", "'\\U000e0001'"),
            ("\u{10ffff}", "'\\U0010ffff'"),
            // The unprintable decides the quote too, since escaping it costs nothing.
            ("it's \u{1}", "\"it's \\x01\""),
        ];
        for (value, want) in cases {
            assert_eq!(
                python_string_repr(value),
                *want,
                "python_string_repr({value:?})"
            );
        }
    }

    /// The path a tool declaration reaches `repr` through: a non-string enum member goes
    /// through `str()`, which for a container spells its elements with `repr`.
    #[test]
    fn a_container_spells_its_elements_with_repr() {
        assert_eq!(python_str(&serde_json::json!([["\u{1}"]])), "[['\\x01']]");
        assert_eq!(
            python_str(&serde_json::json!({"\u{0}": "\u{200b}"})),
            "{'\\x00': '\\u200b'}"
        );
    }
}

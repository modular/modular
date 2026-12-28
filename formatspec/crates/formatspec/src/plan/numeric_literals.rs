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

use serde_json::{Number, Value};

use super::converter_refusals::literal_schemas;
use crate::value::parameter_schema::{SchemaPlanCause, SchemaPlanError};

pub(super) fn check(schema: &Value) -> Result<(), SchemaPlanError> {
    for node in literal_schemas(schema) {
        let Some(node) = node.as_object() else {
            continue;
        };
        for keyword in ["const", "enum"] {
            if let Some(value) = node.get(keyword) {
                let mut pending = vec![value];
                while let Some(value) = pending.pop() {
                    match value {
                        Value::Number(number) if !representable(number) => {
                            return Err(error(SchemaPlanCause::UnsupportedKeyword(keyword)));
                        }
                        Value::Array(values) => pending.extend(values),
                        Value::Object(values) => pending.extend(values.values()),
                        _ => {}
                    }
                }
            }
        }
    }
    Ok(())
}

fn error(cause: SchemaPlanCause) -> SchemaPlanError {
    SchemaPlanError {
        parameter: None,
        cause,
    }
}

// Compare decimal values, rather than binary floats: parsing both spellings as
// f64 would hide the precision loss this admission check must refuse.
fn decimal(text: &str) -> Option<(bool, String, i64)> {
    let negative = text.starts_with('-');
    let text = text.strip_prefix('-').unwrap_or(text);
    let (mantissa, exponent) = match text.split_once(['e', 'E']) {
        Some((mantissa, exponent)) => (mantissa, Some(exponent)),
        None => (text, None),
    };
    let mut digits: String = mantissa.chars().filter(|&c| c != '.').collect();
    digits = digits.trim_start_matches('0').to_string();
    // Zero is zero whatever its exponent, and strtod renders an out-of-range
    // exponent on a zero mantissa as 0, so settle it before parsing the exponent.
    if digits.is_empty() {
        return Some((false, "0".to_string(), 0));
    }
    let exponent = match exponent {
        Some(exponent) => exponent.parse::<i64>().ok()?,
        None => 0,
    };
    let fractional = mantissa
        .split_once('.')
        .map_or(0, |(_, fraction)| fraction.len());
    let mut exponent = exponent.checked_sub(i64::try_from(fractional).ok()?)?;
    while digits.ends_with('0') {
        digits.pop();
        exponent = exponent.checked_add(1)?;
    }
    Some((negative, digits, exponent))
}

fn representable(number: &Number) -> bool {
    let Some(original) = decimal(&number.to_string()) else {
        return false;
    };
    let (negative, digits, exponent) = &original;
    if *exponent >= 0 {
        // picojson retains signed int64 values exactly, including above 2^53.
        if digits.len() > 19 || *exponent > 19 - digits.len() as i64 {
            return false;
        }
        let integer = format!(
            "{}{}{}",
            if *negative { "-" } else { "" },
            digits,
            "0".repeat(*exponent as usize)
        );
        if integer.parse::<i64>().is_err() {
            return false;
        }
        if number.as_i64().is_some() {
            return true;
        }
    }
    number.as_f64().filter(|f| f.is_finite()).is_some_and(|f| {
        let spelling = if f.trunc() == f {
            // Integral doubles retain picojson's serialization, which uses
            // 17 significant digits above its exact-integer fast path.
            format!("{f:.16e}")
        } else {
            f.to_string()
        };
        decimal(&spelling).is_some_and(|rendered| rendered == original)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shortest_decimals_and_int64_are_exact() {
        for text in [
            "0.1",
            "0.2",
            "0.3",
            "1e-5",
            "1.00",
            "9007199254740993",
            "9223372036854775807",
            "-9223372036854775808",
            "1000000000000000100.0",
            "0e9223372036854775808",
            "-0e99999999999999999999",
            "0.000e-99999999999999999999",
            "0E+99999999999999999999",
        ] {
            assert!(
                representable(&serde_json::from_str::<Number>(text).unwrap()),
                "{text}"
            );
        }
        for text in [
            "18446744073709551615",
            "9223372036854775808",
            "0.123456789123456789",
            "1e-999",
            "0.999999999999999999",
            "1000000000000000128.0",
            "1e9223372036854775808",
            "-1e99999999999999999999",
            "0.001e-99999999999999999999",
            "1e-99999999999999999999",
        ] {
            assert!(
                !representable(&serde_json::from_str::<Number>(text).unwrap()),
                "{text}"
            );
        }
    }

    #[test]
    fn numeric_instances_are_checked_through_refs_but_annotations_are_not() {
        let schema = serde_json::json!({
            "$ref":"#/$defs/value",
            "$defs":{"value":{"const":18446744073709551615u64}}
        });
        assert_eq!(
            check(&schema),
            Err(error(SchemaPlanCause::UnsupportedKeyword("const")))
        );
        assert!(
            check(&serde_json::json!({"type":"string", "default":18446744073709551615u64})).is_ok()
        );
    }
}

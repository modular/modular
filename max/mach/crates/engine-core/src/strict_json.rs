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
//! Strict JSON parsing: a whole document rebuilt through a visitor that can
//! observe every object key, refusing duplicates at every nesting level and
//! floats anywhere. A plain `serde_json::from_str` into a `HashMap` or a
//! `serde_json::Map` silently collapses a repeated key, so a sidecar that
//! lists one entry twice would pass as a smaller, different document;
//! everything Mach trusts byte-exactly (the weight-registry sidecar, the
//! input-spec manifest) parses through here first.

use std::{collections::HashSet, fmt};

use serde::de::{self, Deserialize, Deserializer, Error, MapAccess, SeqAccess, Visitor};
use serde_json::Value;

/// Parses `raw`, rejecting duplicate object keys at every nesting level and
/// floating-point numbers anywhere in the document.
///
/// # Errors
/// A human-readable refusal naming the duplicate key or the float, or the
/// underlying syntax error.
pub fn parse_strict_json(raw: &str) -> Result<Value, String> {
    let parsed: DuplicateChecked =
        serde_json::from_str(raw).map_err(|e| format!("the JSON does not parse strictly: {e}"))?;
    Ok(parsed.0)
}

/// The strict-parse carrier: a whole JSON document rebuilt through a
/// visitor that can observe every object key.
struct DuplicateChecked(Value);

impl<'de> Deserialize<'de> for DuplicateChecked {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        deserializer.deserialize_any(DuplicateCheckedVisitor)
    }
}

struct DuplicateCheckedVisitor;

const ARBITRARY_PRECISION_NUMBER_TOKEN: &str = "$serde_json::private::Number";

impl<'de> Visitor<'de> for DuplicateCheckedVisitor {
    type Value = DuplicateChecked;

    fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("a JSON document with no duplicate object keys and no floats")
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(DuplicateChecked(Value::Null))
    }

    fn visit_bool<E>(self, v: bool) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(DuplicateChecked(Value::Bool(v)))
    }

    fn visit_i64<E>(self, v: i64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(DuplicateChecked(Value::Number(v.into())))
    }

    fn visit_u64<E>(self, v: u64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(DuplicateChecked(Value::Number(v.into())))
    }

    fn visit_f64<E>(self, v: f64) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Err(E::custom(format!(
            "floating-point value {v} is not allowed in this document"
        )))
    }

    fn visit_str<E>(self, v: &str) -> Result<Self::Value, E>
    where
        E: de::Error,
    {
        Ok(DuplicateChecked(Value::String(v.to_owned())))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: SeqAccess<'de>,
    {
        let mut items = Vec::new();
        while let Some(DuplicateChecked(item)) = seq.next_element::<DuplicateChecked>()? {
            items.push(item);
        }
        Ok(DuplicateChecked(Value::Array(items)))
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut seen: HashSet<String> = HashSet::new();
        let mut out = serde_json::Map::new();
        while let Some((key, DuplicateChecked(value))) =
            map.next_entry::<String, DuplicateChecked>()?
        {
            // Under serde_json's `arbitrary_precision` (unified into Mach by
            // formatspec and the tokenizer), floats and out-of-range
            // integers arrive as a one-key map under this private token
            // instead of through `visit_f64`.
            if key == ARBITRARY_PRECISION_NUMBER_TOKEN {
                return Err(A::Error::custom(format!(
                    "floating-point value {value} is not allowed in this document"
                )));
            }
            if !seen.insert(key.clone()) {
                return Err(A::Error::custom(format!(
                    "duplicate object key {key:?} in this document"
                )));
            }
            out.insert(key, value);
        }
        Ok(DuplicateChecked(Value::Object(out)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_duplicate_key_at_any_depth_is_refused() {
        let err = parse_strict_json(
            "{\"a\": {\"b\": 1, \"b\": 2}, \"a\": {\"c\": {\"d\": 1, \"d\": 2}}}",
        )
        .expect_err("duplicate keys must refuse, not collapse");
        assert!(err.contains("duplicate object key"), "{err}");
    }

    #[test]
    fn a_float_anywhere_is_refused() {
        let err = parse_strict_json("{\"a\": [1, 2.5]}")
            .expect_err("floats must refuse even inside arrays");
        assert!(err.contains("floating-point value"), "{err}");
    }

    #[test]
    fn an_exact_document_parses_to_the_same_value() {
        let parsed = parse_strict_json("{\"a\": [1, 2], \"b\": {\"c\": null}}")
            .expect("a clean document parses");
        assert_eq!(parsed, serde_json::json!({"a": [1, 2], "b": {"c": null}}));
    }
}

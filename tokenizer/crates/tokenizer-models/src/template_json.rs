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
//! The way a `serde_json::Value` enters a chat template's context.
//!
//! Under serde_json's `arbitrary_precision` feature a `Number` holds its source
//! literal and serializes as a private one-entry struct that only serde_json's own
//! serializers unwrap. minijinja's `Value::from_serialize` is not one of them, so a
//! raw `Value` in a render context reaches the template as the mapping
//! `{"$serde_json::private::Number": "3"}`: `tojson` prints it and `is number` is
//! false. Cargo unifies the feature across a build, so a crate that links
//! `formatspec`, which enables it, renders every tool schema and tool-call argument
//! that way (CLIN-1954). [`TemplateJson`] hands each number over as Python's
//! `json.loads` types it, so a render is the same whether the feature is on or not.

use serde::{Serialize, Serializer};
use serde_json::{Map, Number, Value};

pub(crate) struct TemplateJson<'a>(pub(crate) &'a Value);

pub(crate) struct TemplateMap<'a>(pub(crate) &'a Map<String, Value>);

impl Serialize for TemplateJson<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        match self.0 {
            Value::Null => s.serialize_unit(),
            Value::Bool(b) => s.serialize_bool(*b),
            Value::Number(n) => number(n, s),
            Value::String(text) => s.serialize_str(text),
            Value::Array(items) => s.collect_seq(items.iter().map(TemplateJson)),
            Value::Object(entries) => TemplateMap(entries).serialize(s),
        }
    }
}

impl Serialize for TemplateMap<'_> {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        s.collect_map(self.0.iter().map(|(k, v)| (k, TemplateJson(v))))
    }
}

/// An int unless the literal has a fraction or an exponent, as in Python. Without
/// `arbitrary_precision` serde_json has already typed the number this way, so this
/// is a passthrough there.
fn number<S: Serializer>(n: &Number, s: S) -> Result<S::Ok, S::Error> {
    if let Some(u) = n.as_u64() {
        return s.serialize_u64(u);
    }
    if let Some(i) = n.as_i64() {
        return s.serialize_i64(i);
    }
    if !n.is_f64() {
        // Only `arbitrary_precision` keeps an integer literal wider than 64 bits.
        // Python keeps it an int and minijinja holds 128; wider still falls back
        // to f64, as every integer past u64 does without the feature.
        let literal = n.to_string();
        if let Ok(u) = literal.parse::<u128>() {
            return s.serialize_u128(u);
        }
        if let Ok(i) = literal.parse::<i128>() {
            return s.serialize_i128(i);
        }
    }
    s.serialize_f64(n.as_f64().unwrap_or(f64::NAN))
}

pub(crate) fn value<S: Serializer>(v: &Value, s: S) -> Result<S::Ok, S::Error> {
    TemplateJson(v).serialize(s)
}

pub(crate) fn map<S: Serializer>(entries: &&Map<String, Value>, s: S) -> Result<S::Ok, S::Error> {
    TemplateMap(entries).serialize(s)
}

pub(crate) fn slice<S: Serializer>(items: &&[Value], s: S) -> Result<S::Ok, S::Error> {
    s.collect_seq(items.iter().map(TemplateJson))
}

pub(crate) fn opt_slice<S: Serializer>(items: &Option<&[Value]>, s: S) -> Result<S::Ok, S::Error> {
    match items {
        Some(items) => slice(items, s),
        None => s.serialize_none(),
    }
}

/// Whether this build's serde_json keeps an integer wider than u64 exact, which only
/// `arbitrary_precision` does. Tests that pin the f64 fallback read it.
pub(crate) fn wide_ints_are_exact() -> bool {
    serde_json::from_str::<Value>("18446744073709551616").is_ok_and(|v| !v.is_f64())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(source: &str, json: &str) -> String {
        let v: Value = serde_json::from_str(json).unwrap();
        crate::universal::universal_environment()
            .template_from_str(source)
            .unwrap()
            .render(minijinja::context! { v => minijinja::Value::from_serialize(TemplateJson(&v)) })
            .unwrap()
    }

    // These hold with `--features serde_json/arbitrary_precision` too, which is
    // how the orchestrator builds this crate.
    #[test]
    fn numbers_reach_the_template_as_numbers() {
        let source = "{{ v }}|{{ v | tojson }}|{{ v is number }}";
        assert_eq!(render(source, "3"), "3|3|True");
        assert_eq!(render(source, "-7"), "-7|-7|True");
        assert_eq!(render(source, "0.5"), "0.5|0.5|True");
        assert_eq!(render(source, "1e3"), "1000.0|1000.0|True");
        assert_eq!(render(source, "3.10"), "3.1|3.1|True");
    }

    #[test]
    fn containers_keep_their_order_and_their_numbers() {
        assert_eq!(
            render(
                "{{ v | tojson }}",
                r#"{"b": [1, {"min": 0.5, "max": 1e3}], "a": null}"#
            ),
            r#"{"b": [1, {"min": 0.5, "max": 1000.0}], "a": null}"#
        );
    }

    #[test]
    fn tojson_spells_floats_as_json_dumps_does() {
        assert_eq!(
            render("{{ v | tojson }}", "[1e16, 1e-7, 0.00001, 123.456]"),
            "[1e+16, 1e-07, 1e-05, 123.456]"
        );
    }

    /// Without the feature this needs the workspace's `float_roundtrip`.
    #[test]
    fn a_full_precision_float_keeps_its_digits() {
        assert_eq!(
            render("{{ v }}|{{ v | tojson }}", "12.088995980580641"),
            "12.088995980580641|12.088995980580641"
        );
    }

    #[test]
    fn an_int_wider_than_u64_is_exact_only_when_serde_json_kept_it() {
        let expected = if wide_ints_are_exact() {
            "18446744073709551616"
        } else {
            "1.8446744073709552e+19"
        };
        assert_eq!(render("{{ v }}", "18446744073709551616"), expected);
    }
}

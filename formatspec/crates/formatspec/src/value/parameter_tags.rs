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

//! Decode `<parameter=KEY>VALUE</parameter>` by the declared schema, not the lexeme.

use std::sync::LazyLock;

use serde_json::{Map, Value};

use super::{
    DecodedArgs, EMPTY_OBJECT, decoded,
    parameter_schema::{ParameterPlan, ValuePlan, dynamic_parameter_name_is_valid},
};
use crate::spec::ValueSeam;

/// Shared with `parse::text_walker` so a value containing `</function>` is not the close.
pub(crate) const PARAMETER_OPEN_PREFIX: &str = "<parameter=";
pub(crate) const PARAMETER_CLOSE: &str = "</parameter>";

/// Matches the fold's `[ \t\n\r]{0,1}` seam.
const SEAM: [char; 4] = [' ', '\n', '\t', '\r'];

/// A parser built without the request's tool schemas leaves every value at the
/// level-1 `any` rule, which is what the grammar rendered for it.
static OPEN_PLAN: LazyLock<ParameterPlan> = LazyLock::new(ParameterPlan::open);

/// Decodes a `<parameter=K>V</parameter>`-tagged argument body into a JSON
/// object, typing each value by `plan`. An absent plan leaves every value at the
/// grammar's own level-1 fallback rather than dropping the call.
pub(crate) fn decode_parameter_tags(
    body: &str,
    plan: Option<&ParameterPlan>,
    seam: ValueSeam,
) -> DecodedArgs {
    let plan = plan.unwrap_or(&OPEN_PLAN);
    let mut values = Map::new();
    let mut remaining = body;

    loop {
        let Some(open_offset) = remaining.find(PARAMETER_OPEN_PREFIX) else {
            if !remaining.trim().is_empty() {
                return unreadable();
            }
            break;
        };
        if !remaining[..open_offset].trim().is_empty() {
            return unreadable();
        }
        remaining = &remaining[open_offset + PARAMETER_OPEN_PREFIX.len()..];

        let Some(key_end) = remaining.find('>') else {
            return decoded(values, true);
        };
        let key = &remaining[..key_end];
        remaining = &remaining[key_end + 1..];
        let named_by_schema = plan.properties.contains_key(key) || plan.required.contains(key);
        if key.is_empty() && !named_by_schema {
            let Some(close) = remaining.find(PARAMETER_CLOSE) else {
                return decoded(values, true);
            };
            remaining = &remaining[close + PARAMETER_CLOSE.len()..];
            continue;
        }
        if (!named_by_schema && !dynamic_parameter_name_is_valid(key)) || values.contains_key(key) {
            return unreadable();
        }
        let Some(value_plan) = plan.properties.get(key).or(plan.additional.as_ref()) else {
            return unreadable();
        };

        let (raw, rest, closed) = split_value(remaining, value_plan);
        let Some(value) = decode_value(value_plan, raw, seam) else {
            return unreadable();
        };
        values.insert(key.to_string(), value);
        if !closed {
            return decoded(values, true);
        }
        remaining = rest;
    }

    let missing = plan
        .required
        .iter()
        .any(|required| !values.contains_key(required));
    decoded(values, missing)
}

/// A body the plan cannot read yields no arguments at all. A partial call
/// carrying half of one — or, for a second `<function=` nested in the body,
/// another function's — is worse than one carrying none.
fn unreadable() -> DecodedArgs {
    DecodedArgs {
        json: EMPTY_OBJECT.to_string(),
        partial: true,
    }
}

/// The value's own bytes: exactly one seam character comes off each end, never a
/// trim, so a declared `" "` stays `" "` and `"x\n"` keeps its newline.
fn strip_seams(raw: &str) -> &str {
    let raw = raw.strip_prefix(SEAM).unwrap_or(raw);
    raw.strip_suffix(SEAM).unwrap_or(raw)
}

/// The value `raw` spells under `seam`. An empty seam makes every byte the
/// value's, but the grammar still admits one seam character at each end of a
/// value it does not bound, so a value no form reads raw (a padded `true` or
/// `null`) reads as the one-whitespace seam would. An unbounded string always
/// reads raw.
fn decode_value(plan: &ValuePlan, raw: &str, seam: ValueSeam) -> Option<Value> {
    match seam {
        ValueSeam::OneWhitespace => plan.decode(strip_seams(raw)),
        ValueSeam::Empty => plan.decode(raw).or_else(|| plan.decode(strip_seams(raw))),
    }
}

/// The end of one whole `<parameter=KEY>VALUE</parameter>` tag at the head of
/// `text`, or `None` while more text could still finish it.
///
/// The walker splits a parameter off a buffer that is still filling, which is
/// why this cannot be the decoder's own split: a container that has not
/// balanced yet may still be one, so a close literal inside it must not be
/// mistaken for the terminator. The decoder's body is already final, so it
/// reads the same unbalanced text as the string it turned out to be.
pub(crate) fn parameter_tag_end(text: &str, plan: Option<&ParameterPlan>) -> Option<usize> {
    let plan = plan.unwrap_or(&OPEN_PLAN);
    let after_prefix = text.strip_prefix(PARAMETER_OPEN_PREFIX)?;
    let key_end = after_prefix.find('>')?;
    let value_at = PARAMETER_OPEN_PREFIX.len() + key_end + 1;
    let value = &text[value_at..];

    // A key the plan cannot value has no form to split by, so its own close
    // literal is the only terminator left. The decoder refuses the body anyway.
    if let Some(value_plan) = plan
        .properties
        .get(&after_prefix[..key_end])
        .or(plan.additional.as_ref())
        && value_plan.admits_container()
    {
        match container_end(value) {
            Container::Ends(end) => {
                let at = end + seam_len(&value[end..]);
                let after = &value[at..];
                if after.starts_with(PARAMETER_CLOSE) {
                    return Some(value_at + at + PARAMETER_CLOSE.len());
                }
                if PARAMETER_CLOSE.starts_with(after) {
                    return None;
                }
                // Text after the container means the string arm wrote it, and
                // a raw string ends at its first close literal, as `split_value`
                // reads it.
            }
            Container::Unfinished => return None,
            Container::None => {}
        }
    }
    let at = value.find(PARAMETER_CLOSE)?;
    Some(value_at + at + PARAMETER_CLOSE.len())
}

/// Splits one parameter's value off the rest of the body: its raw bytes, what
/// follows the close literal, and whether the close was seen.
///
/// A raw string cannot hold `</parameter>` — the backend refuses one, measured —
/// so the first close terminates a string. A container can: its inner strings
/// admit `<`, `/` and `>`, so `{"tags":["</parameter>"]}` is grammar-legal and
/// ends where its own JSON value ends.
fn split_value<'a>(text: &'a str, plan: &ValuePlan) -> (&'a str, &'a str, bool) {
    let close = match container_end(text) {
        Container::Ends(end) if plan.admits_container() => Some(end + seam_len(&text[end..])),
        _ => None,
    }
    .filter(|&at| text[at..].starts_with(PARAMETER_CLOSE))
    .or_else(|| text.find(PARAMETER_CLOSE));
    match close {
        Some(at) => (&text[..at], &text[at + PARAMETER_CLOSE.len()..], true),
        None => (text, "", false),
    }
}

/// What a self-delimiting JSON container at the head of a span amounts to.
enum Container {
    /// It balances, and its last byte is at this offset.
    Ends(usize),
    /// It opens one and ran out of bytes, so more text could still close it.
    Unfinished,
    /// It does not open one at all.
    None,
}

fn container_end(text: &str) -> Container {
    let offset = seam_len(text);
    if !matches!(text.as_bytes().get(offset), Some(b'[' | b'{')) {
        return Container::None;
    }
    let mut values = serde_json::Deserializer::from_str(&text[offset..]).into_iter::<Value>();
    match values.next() {
        Some(Ok(_)) => Container::Ends(offset + values.byte_offset()),
        Some(Err(error)) if error.is_eof() => Container::Unfinished,
        _ => Container::None,
    }
}

fn seam_len(text: &str) -> usize {
    text.len() - text.trim_start_matches(SEAM).len()
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn plan(schema: Value) -> ParameterPlan {
        ParameterPlan::from_schema(&schema).expect("unambiguous schema")
    }

    fn args(decoded: &DecodedArgs) -> Value {
        serde_json::from_str(&decoded.json).expect("decoded args are JSON")
    }

    /// Under the version-1 seam, which every test here reads under unless it
    /// names another.
    fn decode_parameter_tags(body: &str, plan: Option<&ParameterPlan>) -> DecodedArgs {
        super::decode_parameter_tags(body, plan, ValueSeam::OneWhitespace)
    }

    /// The declared form types the value; the emitted lexeme never does. The
    /// grammar writes a boolean as `true`, so a string reading `True` is that
    /// string, and a boolean reading `True` is unreachable and unreadable.
    #[test]
    fn the_schema_and_not_the_lexeme_types_a_value() {
        let plan = plan(json!({
            "type": "object",
            "properties": {
                "label": {"type": "string"},
                "enabled": {"type": "boolean"}
            },
            "additionalProperties": false
        }));
        let decoded = decode_parameter_tags(
            "<parameter=label>\nTrue\n</parameter>\n<parameter=enabled>\ntrue\n</parameter>",
            Some(&plan),
        );
        assert!(!decoded.partial);
        assert_eq!(args(&decoded), json!({"label": "True", "enabled": true}));

        // `True` is the Python spelling a `| string` history renders, which
        // the model copies back (AGENT-920); `TRUE` spells no value.
        let python = decode_parameter_tags("<parameter=enabled>\nTrue\n</parameter>", Some(&plan));
        assert!(!python.partial);
        assert_eq!(args(&python), json!({"enabled": true}));
        let masked = decode_parameter_tags("<parameter=enabled>\nTRUE\n</parameter>", Some(&plan));
        assert!(masked.partial);
        assert_eq!(masked.json, "{}");
    }

    /// Exactly one leading and one trailing seam character, never a trim. A
    /// `" "` value that came back `""` would violate its own schema.
    #[test]
    fn parameter_values_lose_exactly_one_seam_character() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"v": {"type": "string"}},
            "additionalProperties": false
        }));
        for (emitted, expected) in [
            ("\n \n", " "),
            ("\n  x  \n", "  x  "),
            ("\nx\n\n", "x\n"),
            ("\n\nx\n", "\nx"),
            ("\rtext\r", "text"),
            ("Paris", "Paris"),
            ("\n", ""),
            ("\r", ""),
        ] {
            let decoded =
                decode_parameter_tags(&format!("<parameter=v>{emitted}</parameter>"), Some(&plan));
            assert!(!decoded.partial, "{emitted:?}: {decoded:?}");
            assert_eq!(args(&decoded), json!({"v": expected}), "{emitted:?}");
        }
    }

    /// A template that writes values raw leaves nothing to strip: leading and
    /// trailing spaces, tabs and newlines, a value of only whitespace, and an
    /// empty value all come back as written.
    #[test]
    fn an_empty_seam_keeps_every_byte_between_the_tags() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"v": {"type": "string"}, "n": {"type": "integer"}},
            "additionalProperties": false
        }));
        for value in [
            " ",
            "\n",
            "\r\n",
            "",
            " \t\n ",
            "  x  ",
            "\tx\t",
            "\nx\n",
            "    fn f() {\n        1\n    }\n",
            "Paris",
        ] {
            let decoded = super::decode_parameter_tags(
                &format!("<parameter=v>{value}</parameter><parameter=n>5</parameter>"),
                Some(&plan),
                ValueSeam::Empty,
            );
            assert!(!decoded.partial, "{value:?}: {decoded:?}");
            assert_eq!(args(&decoded), json!({"v": value, "n": 5}), "{value:?}");
        }
    }

    /// The grammar still admits one seam character at each end of a value, so
    /// under an empty seam a padded boolean, null, enum member or container
    /// reads as its form, while a string keeps every byte.
    #[test]
    fn an_empty_seam_still_reads_a_typed_value_the_grammar_padded() {
        let plan = plan(json!({
            "type": "object",
            "properties": {
                "b": {"type": "boolean"},
                "z": {"type": "null"},
                "u": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                "o": {"type": "object"},
                "n": {"type": "integer"},
                "s": {"type": "string"}
            },
            "additionalProperties": false
        }));
        let decoded = super::decode_parameter_tags(
            "<parameter=b>\ntrue\n</parameter><parameter=z> null</parameter>\
             <parameter=u>\ncelsius</parameter><parameter=o>\n{\"a\": 1}\n</parameter>\
             <parameter=n> 5\t</parameter><parameter=s>\nx\n</parameter>",
            Some(&plan),
            ValueSeam::Empty,
        );
        assert!(!decoded.partial, "{decoded:?}");
        assert_eq!(
            args(&decoded),
            json!({"b": true, "z": null, "u": "celsius", "o": {"a": 1}, "n": 5, "s": "\nx\n"})
        );
    }

    /// A container's inner strings admit `<`, `/` and `>`, so the close literal
    /// is legal inside one and must not terminate it.
    #[test]
    fn container_values_survive_the_parameter_close_literal() {
        let plan = plan(json!({
            "type": "object",
            "properties": {
                "tags": {"type": "array", "items": {"type": "string"}},
                "o": {"type": "object"}
            },
            "additionalProperties": false
        }));
        let decoded = decode_parameter_tags(
            "<parameter=tags>\r[\"</parameter>\"]\r</parameter>\
             <parameter=o>\n{\"k\":\"</parameter>\"}\n</parameter>",
            Some(&plan),
        );
        assert!(!decoded.partial, "{decoded:?}");
        assert_eq!(
            args(&decoded),
            json!({"tags": ["</parameter>"], "o": {"k": "</parameter>"}})
        );
    }

    /// A second `<function=` nested in the body, and a span the plan cannot
    /// type. Both close the call with no arguments rather than with another
    /// function's, and `partial` is what says so.
    #[test]
    fn body_text_that_is_not_a_parameter_block_emits_an_empty_argument_object() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"x": {"type": "integer"}, "count": {"type": "number"}},
            "additionalProperties": false
        }));
        let nested = decode_parameter_tags(
            "<parameter=x>\n1\n</parameter>\n<function=b>\n<parameter=y>\n2\n</parameter>",
            Some(&plan),
        );
        assert!(nested.partial);
        assert_eq!(nested.json, "{}");

        let unrepresentable =
            decode_parameter_tags("<parameter=count>\nnot-a-number\n</parameter>", Some(&plan));
        assert!(unrepresentable.partial);
        assert_eq!(unrepresentable.json, "{}");
    }

    #[test]
    fn truncated_parameter_keeps_the_value_and_marks_partial() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"count": {"type": "integer"}},
            "additionalProperties": false
        }));
        let decoded = decode_parameter_tags("<parameter=count>\n5", Some(&plan));
        assert!(decoded.partial);
        assert_eq!(args(&decoded), json!({"count": 5}));
    }

    #[test]
    fn a_duplicate_or_undeclared_parameter_emits_an_empty_argument_object() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"known": {"type": "string"}},
            "additionalProperties": false
        }));
        for body in [
            "<parameter=known>x</parameter><parameter=known>y</parameter>",
            "<parameter=unknown>z</parameter><parameter=known>x</parameter>",
            "<parameter=bad<key>z</parameter><parameter=known>x</parameter>",
        ] {
            let decoded = decode_parameter_tags(body, Some(&plan));
            assert!(decoded.partial, "{body}");
            assert_eq!(decoded.json, "{}", "{body}");
        }
    }

    /// The template writes an undeclared key verbatim, and the grammar lets
    /// the model spell any key without an angle bracket or a control
    /// character that does not start with whitespace, so such a key reads
    /// back unchanged, a trailing space included, instead of making the body
    /// unreadable (AGENT-920).
    #[test]
    fn an_undeclared_non_ascii_key_reads_back_unchanged() {
        let plan = plan(json!({"type": "object", "additionalProperties": {"type": "string"}}));
        let decoded = decode_parameter_tags(
            "<parameter=備考>\n締切は金曜\n</parameter>\n<parameter=Offset (°C)>\n-2\n</parameter>\n\
             <parameter=a/b:c>\nx\n</parameter>",
            Some(&plan),
        );
        assert!(!decoded.partial, "{decoded:?}");
        assert_eq!(
            args(&decoded),
            json!({"備考": "締切は金曜", "Offset (°C)": "-2", "a/b:c": "x"})
        );
        let decoded = decode_parameter_tags("<parameter=trail >\nx\n</parameter>", Some(&plan));
        assert_eq!(args(&decoded), json!({"trail ": "x"}));
        for key in [" lead", "a\tb", "a<b", "\u{3000}", "a\u{85}b"] {
            let decoded =
                decode_parameter_tags(&format!("<parameter={key}>\nx\n</parameter>"), Some(&plan));
            assert!(decoded.partial, "{key:?}");
            assert_eq!(decoded.json, "{}", "{key:?}");
        }
    }

    /// An empty name is the one malformed tag skipped rather than treated as an
    /// unreadable body: it binds nothing, so the parameters around it are still
    /// exactly what the model meant.
    #[test]
    fn an_empty_parameter_name_is_skipped_without_dropping_its_neighbours() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "additionalProperties": false
        }));
        let decoded = decode_parameter_tags(
            "<parameter=></parameter><parameter=city>\nParis\n</parameter>",
            Some(&plan),
        );
        assert!(!decoded.partial, "{decoded:?}");
        assert_eq!(args(&decoded), json!({"city": "Paris"}));
    }

    #[test]
    fn an_empty_body_decodes_to_an_empty_object() {
        let decoded = decode_parameter_tags("", None);
        assert!(!decoded.partial);
        assert_eq!(decoded.json, "{}");
    }

    /// A required parameter the body never carried marks the call partial: the
    /// mask would have emitted it, so its absence is truncation.
    #[test]
    fn a_missing_required_parameter_marks_the_call_partial() {
        let plan = plan(json!({
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"type": "string"}},
            "required": ["city", "unit"],
            "additionalProperties": false
        }));
        let decoded = decode_parameter_tags("<parameter=city>\nParis\n</parameter>", Some(&plan));
        assert!(decoded.partial, "{decoded:?}");
        assert_eq!(args(&decoded), json!({"city": "Paris"}));
    }

    #[test]
    fn typed_additional_properties_decode_without_guessing() {
        let plan = plan(json!({
            "type": "object",
            "additionalProperties": {"type": "integer"}
        }));
        let decoded = decode_parameter_tags("<parameter=extra>5</parameter>", Some(&plan));
        assert!(!decoded.partial);
        assert_eq!(args(&decoded), json!({"extra": 5}));
    }

    /// With no plan at all, every value falls to the level-1 `any` rule: a
    /// container by its opening byte, and the literal string otherwise. `c` and
    /// `d` are the whole point — the grammar admits a bare `5` and a bare `true`
    /// here, so nothing declares what they mean, and the string is the reading
    /// that keeps the caller's own bytes. See [`ValuePlan::any`].
    #[test]
    fn an_unplanned_body_decodes_by_the_level_one_any_rule() {
        let decoded = decode_parameter_tags(
            "<parameter=a>\n[1,2]\n</parameter>\
             <parameter=b>\n{\"k\":1}\n</parameter>\
             <parameter=c>\n5\n</parameter>\
             <parameter=d>\ntrue\n</parameter>\
             <parameter=e>\n[1,2\n</parameter>",
            None,
        );
        assert!(!decoded.partial, "{decoded:?}");
        assert_eq!(
            args(&decoded),
            json!({"a": [1, 2], "b": {"k": 1}, "c": "5", "d": "true", "e": "[1,2"})
        );
    }
}

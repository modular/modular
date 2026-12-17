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

//! Decode DSML `parameter` elements whose `string` attribute types the value,
//! mirroring `deepseek_v4_1`'s `tool_parser`.
//!
//! One parameter is
//! `param_prefix K param_type ("true"|"false") param_suffix V param_close`.
//! A `string="true"` value is raw, unescaped, untrimmed text — every byte
//! between `param_suffix` and the first `param_close` is the value's,
//! leading/trailing spaces and newlines included. A
//! `string="false"` value is JSON as the template's `json.dumps` wrote it,
//! so it parses with the plain JSON reader; a value that fails to parse is
//! kept as a JSON string of its raw bytes and the call marked partial, a
//! reader-tolerance choice (the reference raises).
//!
//! No schema plan is read: the attribute carries the type, so the decoder
//! is the same for a plan-less parser as a planned one. Keys keep the
//! document's own order. A duplicate key makes the whole body unreadable —
//! the `parameter_tags` decoder's rule (`unreadable`: empty object and
//! partial) — because JSON cannot state which of the two won. A missing
//! `string` attribute is a malformed parameter (the walker required the
//! exact `param_type` sequence, so the decoder only sees well-formed heads);
//! the reference raises and the reader here tolerates by marking partial.

use serde_json::{Map, Value};

use super::{DecodedArgs, EMPTY_OBJECT};
use crate::scan::max_partial_suffix;

/// Decodes one invoke's parameter body — the run of whole
/// `param_prefix … param_close` elements between the invoke's name and its
/// `invoke_close` — into a JSON object string.
pub(crate) fn decode_attr_parameters(body: &str, literals: &AttrLiterals) -> DecodedArgs {
    let mut values = Map::new();
    let mut remaining = body.trim();
    let mut partial = false;

    loop {
        if remaining.is_empty() {
            break;
        }
        let Some(open_at) = remaining.find(literals.param_prefix.as_str()) else {
            // A tail that could still grow into the prefix is a stream cut
            // inside a parameter's head, not junk: what decoded so far
            // survives, partial. Anything else is text the frame never
            // shaped — unreadable whole.
            if max_partial_suffix(remaining, &[literals.param_prefix.as_str()]) > 0 {
                return decoded(values, true);
            }
            // Text that is not whitespace and not a parameter head.
            return unreadable();
        };
        // Only whitespace is legal between parameters; anything else is a
        // malformed head, not a value (values are bounded by their own
        // param_close and never reach this loop).
        if !remaining[..open_at].trim().is_empty() {
            return unreadable();
        }
        let after_prefix = &remaining[open_at + literals.param_prefix.len()..];
        // The head belongs to this element alone: its `param_type` and
        // `param_suffix` must occur before the element's own close. A
        // search allowed past the close reads the *next* parameter's
        // attributes as this one's head — the bug that let one missing
        // `string` attribute swallow the parameter after it.
        let Some(close_at) = after_prefix.find(literals.param_close.as_str()) else {
            // The element never closed: a cut stream inside this head or
            // value. What decoded so far is what the partial call carries.
            return decoded(values, true);
        };
        let head = &after_prefix[..close_at];
        let close_end = close_at + literals.param_close.len();
        let Some((key, after_key)) = split_through(head, literals.param_type.as_str()) else {
            // The element closed with no `string` attribute in its head:
            // malformed, but only itself — skip its whole extent and keep
            // decoding the elements after it.
            remaining = &after_prefix[close_end..];
            partial = true;
            continue;
        };
        let Some((attr, after_attr)) = split_through(after_key, literals.param_suffix.as_str())
        else {
            // The close sits inside the head: malformed the same way. The
            // value this element carries is unreadable, the rest is not.
            remaining = &after_prefix[close_end..];
            partial = true;
            continue;
        };
        // `after_attr` runs from the head's suffix to the element's close —
        // the whole value, bounded by construction: both `after_key` and the
        // suffix search stayed inside `head`, which ends at the close.
        let raw = after_attr;
        remaining = &after_prefix[close_end..];
        if key.is_empty() || values.contains_key(key) {
            return unreadable();
        }
        let value = match attr.trim() {
            "true" => Value::String(raw.to_string()),
            "false" => match serde_json::from_str::<Value>(raw) {
                Ok(value) => value,
                // The attribute said JSON but the bytes are not JSON. Keep
                // them as a string rather than dropping the parameter: a
                // partial call keeps its real value, and the partial flag
                // says what happened.
                Err(_) => {
                    // A bad value is only itself: keep the parameter and keep
                    // decoding the elements after it, as the malformed-head
                    // arms above do.
                    values.insert(key.to_string(), Value::String(raw.to_string()));
                    partial = true;
                    continue;
                }
            },
            _ => return unreadable(),
        };
        values.insert(key.to_string(), value);
    }

    decoded(values, partial)
}

/// The literals of one `attr_invoke` layout, so the decoder reads the
/// document's own spellings rather than constants.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AttrLiterals {
    pub(crate) invoke_prefix: String,
    pub(crate) invoke_suffix: String,
    pub(crate) invoke_close: String,
    pub(crate) param_prefix: String,
    pub(crate) param_type: String,
    pub(crate) param_suffix: String,
    pub(crate) param_close: String,
    pub(crate) seam_ws: u8,
}

/// Splits `text` at the first occurrence of `sep`: the part before, and the
/// part after `sep`. `None` while `sep` has not arrived.
fn split_through<'a>(text: &'a str, sep: &str) -> Option<(&'a str, &'a str)> {
    text.find(sep).map(|at| {
        let before = &text[..at];
        let after = &text[at + sep.len()..];
        (before, after)
    })
}

/// `object` as the decoders' JSON object string.
fn decoded(object: Map<String, Value>, partial: bool) -> DecodedArgs {
    DecodedArgs {
        json: serde_json::to_string(&Value::Object(object))
            .unwrap_or_else(|_| EMPTY_OBJECT.to_string()),
        partial,
    }
}

/// A body the decoder cannot read yields no arguments at all, as the
/// `parameter_tags` decoder's rule: a partial call carrying half of one
/// parameter is worse than one carrying none.
fn unreadable() -> DecodedArgs {
    DecodedArgs {
        json: EMPTY_OBJECT.to_string(),
        partial: true,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn literals() -> AttrLiterals {
        AttrLiterals {
            invoke_prefix: "<｜DSML｜ invoke name=\"".to_string(),
            invoke_suffix: "\">".to_string(),
            invoke_close: "</｜DSML｜ invoke>".to_string(),
            param_prefix: "<｜DSML｜ parameter name=\"".to_string(),
            param_type: "\" string=\"".to_string(),
            param_suffix: "\">".to_string(),
            param_close: "</｜DSML｜ parameter>".to_string(),
            seam_ws: 1,
        }
    }

    #[test]
    fn a_raw_string_value_keeps_its_whitespace() {
        let body =
            "<｜DSML｜ parameter name=\"q\" string=\"true\">  padded \n</｜DSML｜ parameter>";
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"q":"  padded \n"}"#);
        assert!(!out.partial);
    }

    #[test]
    fn a_json_value_parses_with_its_own_separators() {
        let body = "<｜DSML｜ parameter name=\"n\" string=\"false\">{\"a\": 1, \"b\": [true]}</｜DSML｜ parameter>";
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"n":{"a":1,"b":[true]}}"#);
        assert!(!out.partial);
    }

    #[test]
    fn parameters_keep_their_order_and_newline_seams() {
        let body = concat!(
            "<｜DSML｜ parameter name=\"b\" string=\"true\">two</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n",
        );
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"b":"two","a":1}"#);
        assert!(!out.partial);
    }

    #[test]
    fn an_empty_body_decodes_to_an_empty_object() {
        let out = decode_attr_parameters("\n", &literals());
        assert_eq!(out.json, "{}");
        assert!(!out.partial);
    }

    #[test]
    fn a_bad_json_value_keeps_its_raw_bytes_and_marks_partial() {
        let body = "<｜DSML｜ parameter name=\"n\" string=\"false\">{oops</｜DSML｜ parameter>";
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"n":"{oops"}"#);
        assert!(out.partial);
    }

    #[test]
    fn a_bad_json_value_costs_only_itself() {
        let body = concat!(
            "<｜DSML｜ parameter name=\"a\" string=\"false\">{oops</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"b\" string=\"false\">2</｜DSML｜ parameter>\n",
        );
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"a":"{oops","b":2}"#);
        assert!(out.partial);
    }

    #[test]
    fn an_unclosed_parameter_marks_partial_and_keeps_earlier_params() {
        let body = concat!(
            "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"b\" string=\"true\">cut",
        );
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"a":1}"#);
        assert!(out.partial);
    }

    #[test]
    fn a_duplicate_key_is_unreadable() {
        let body = concat!(
            "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter>\n",
            "<｜DSML｜ parameter name=\"a\" string=\"false\">2</｜DSML｜ parameter>\n",
        );
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, "{}");
        assert!(out.partial);
    }

    #[test]
    fn garbage_between_parameters_is_unreadable() {
        let body = "<｜DSML｜ parameter name=\"a\" string=\"false\">1</｜DSML｜ parameter> noise <｜DSML｜ parameter name=\"b\" string=\"false\">2</｜DSML｜ parameter>";
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, "{}");
        assert!(out.partial);
    }

    #[test]
    fn a_raw_value_may_quote_the_closing_tags() {
        // A `string="true"` value may spell the invoke close (or the block
        // end) inside itself: the value runs to the first param_close
        // regardless, so the quoted literal is data, not structure.
        let body = "<｜DSML｜ parameter name=\"code\" string=\"true\">see </｜DSML｜ invoke> tag</｜DSML｜ parameter>";
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"code":"see </｜DSML｜ invoke> tag"}"#);
        assert!(!out.partial);
    }

    #[test]
    fn cjk_survives_a_raw_value() {
        let body = "<｜DSML｜ parameter name=\"q\" string=\"true\">深度搜索</｜DSML｜ parameter>";
        let out = decode_attr_parameters(body, &literals());
        assert_eq!(out.json, r#"{"q":"深度搜索"}"#);
        assert!(!out.partial);
    }
}

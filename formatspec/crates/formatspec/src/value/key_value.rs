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

//! The `key_value` argument decoder.
//!
//! The surface is `key:value` pairs inside the model's call-body braces. String
//! values are bracketed by a tokenizer-only delimiter; the walker replaces that
//! token with [`STRING_DELIM_SENTINEL`] before this decoder sees the text. The
//! delimiter is the type tag: a value the grammar typed as a string arrives
//! sentinel-wrapped, so a bare (non-wrapped) token is a number, bool, or null,
//! typed lexically.

use serde_json::{Map, Value};

use super::{DecodedArgs, decoded};

/// Placeholder inserted where the tokenizer emitted the string-delimiter token.
pub(crate) const STRING_DELIM_SENTINEL: char = '\u{1}';
const SENT: u8 = STRING_DELIM_SENTINEL as u8;

/// Decode a `key:value` argument body into a JSON object: sentinel-delimited
/// strings, balanced containers, and lexically-typed bare scalars.
pub(crate) fn decode_key_value(body: &str) -> DecodedArgs {
    let mut truncated = false;
    let map = parse_args(body, false, &mut truncated);
    decoded(map, truncated)
}

/// Infer the JSON type of a bare (non-delimited) value: a number, bool, or null
/// when it parses as one, else a plain string. String values never reach here;
/// the grammar delimits them and the caller decodes the sentinel span.
fn infer_bare_value(raw: &str) -> Value {
    let t = raw.trim();
    if t.is_empty() {
        return Value::String(String::new());
    }
    match t {
        "null" => return Value::Null,
        "true" => return Value::Bool(true),
        "false" => return Value::Bool(false),
        _ => {}
    }
    // JSON's own number grammar decides, rather than a hand-rolled one: a value
    // wider than `i64` is still a number, and calling it a string would change
    // its type out from under the schema that admitted it.
    if let Ok(Value::Number(n)) = serde_json::from_str::<Value>(t) {
        return Value::Number(n);
    }
    Value::String(t.to_string())
}

fn skip_arg_separators(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b',' | b'\n' | b'\t') {
        i += 1;
    }
    i
}

fn skip_value_ws(b: &[u8], mut i: usize) -> usize {
    while i < b.len() && matches!(b[i], b' ' | b'\n' | b'\t') {
        i += 1;
    }
    i
}

// Delimiters are ASCII or SENT, so byte scanning preserves UTF-8 boundaries: a
// delimiter byte cannot occur inside a multi-byte code point.

/// Content and end offset for a sentinel-delimited string.
fn scan_sentinel_string(s: &str, open_idx: usize) -> (&str, bool, usize) {
    let b = s.as_bytes();
    let n = b.len();
    let start = open_idx + 1;
    let mut i = start;
    while i < n && b[i] != SENT {
        i += 1;
    }
    if i >= n {
        (&s[start..], false, n)
    } else {
        (&s[start..i], true, i + 1)
    }
}

/// Scan a balanced span, ignoring structural bytes inside sentinel strings.
fn scan_balanced(s: &str, open_idx: usize, open: u8, close: u8) -> (&str, bool, usize) {
    let b = s.as_bytes();
    let n = b.len();
    let start = open_idx + 1;
    let mut i = start;
    let mut depth = 1usize;
    while i < n && depth > 0 {
        if b[i] == SENT {
            let (_, _, next) = scan_sentinel_string(s, i);
            i = next;
            continue;
        }
        if b[i] == open {
            depth += 1;
        } else if b[i] == close {
            depth -= 1;
        }
        i += 1;
    }
    if depth > 0 {
        (&s[start..i], false, i)
    } else {
        (&s[start..i - 1], true, i)
    }
}

#[derive(Clone, Copy)]
enum BareTerminators {
    Args,
    Array,
}

impl BareTerminators {
    fn contains(self, b: u8) -> bool {
        match self {
            Self::Args => matches!(b, b',' | b'}' | b']'),
            Self::Array => matches!(b, b',' | b']'),
        }
    }
}

fn scan_bare_value_end(s: &str, start: usize, terminators: BareTerminators) -> usize {
    let b = s.as_bytes();
    let n = b.len();
    let mut i = start;
    while i < n && !terminators.contains(b[i]) && b[i] != SENT {
        i += 1;
    }
    i
}

fn parse_value(
    s: &str,
    start: usize,
    partial: bool,
    truncated: &mut bool,
    bare_terminators: BareTerminators,
) -> Option<(Value, usize)> {
    let b = s.as_bytes();
    match b[start] {
        SENT => {
            let (text, complete, next) = scan_sentinel_string(s, start);
            if !complete {
                *truncated = true;
            }
            Some((Value::String(text.to_string()), next))
        }
        b'{' => {
            let (inner, complete, next) = scan_balanced(s, start, b'{', b'}');
            if !complete {
                *truncated = true;
            }
            Some((Value::Object(parse_args(inner, !complete, truncated)), next))
        }
        b'[' => {
            let (inner, complete, next) = scan_balanced(s, start, b'[', b']');
            if !complete {
                *truncated = true;
            }
            Some((Value::Array(parse_array(inner, !complete, truncated)), next))
        }
        _ => {
            let end = scan_bare_value_end(s, start, bare_terminators);
            if partial && end >= s.len() {
                *truncated = true;
                None
            } else {
                Some((infer_bare_value(&s[start..end]), end))
            }
        }
    }
}

fn parse_args(s: &str, partial: bool, truncated: &mut bool) -> Map<String, Value> {
    let mut result = Map::new();
    let b = s.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        i = skip_arg_separators(b, i);
        if i >= n {
            break;
        }
        let key_start = i;
        while i < n && b[i] != b':' && b[i] != SENT {
            i += 1;
        }
        if i >= n || b[i] != b':' {
            if !s[key_start..i].trim().is_empty() {
                *truncated = true;
            }
            break;
        }
        let key = s[key_start..i].trim().to_string();
        i += 1; // ':'
        i = skip_value_ws(b, i);
        if i >= n {
            result.insert(key, Value::String(String::new()));
            *truncated = true;
            break;
        }
        let Some((value, next)) = parse_value(s, i, partial, truncated, BareTerminators::Args)
        else {
            break;
        };
        result.insert(key, value);
        i = next;
        if i >= n {
            break;
        }
    }
    result
}

fn parse_array(s: &str, partial: bool, truncated: &mut bool) -> Vec<Value> {
    let mut out = Vec::new();
    let b = s.as_bytes();
    let n = b.len();
    let mut i = 0;
    while i < n {
        i = skip_arg_separators(b, i);
        if i >= n {
            break;
        }
        let Some((value, next)) = parse_value(s, i, partial, truncated, BareTerminators::Array)
        else {
            break;
        };
        out.push(value);
        i = next;
        if i >= n {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // The delimiter is the type tag: a numeric-looking value that arrives
    // sentinel-delimited stays a string, with no schema consulted. The grammar
    // that shaped the output is what typed it.
    #[test]
    fn sentinel_delimited_numeric_stays_string() {
        let sent = STRING_DELIM_SENTINEL;
        let d = decode_key_value(&format!("zip:{sent}94103{sent}"));
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v["zip"], serde_json::json!("94103"));
    }

    #[test]
    fn bare_scalars_infer_by_lexeme() {
        let d = decode_key_value("count:3,ratio:0.5,ok:true,empty:null,word:hello");
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v["count"], serde_json::json!(3));
        assert_eq!(v["ratio"], serde_json::json!(0.5));
        assert_eq!(v["ok"], serde_json::json!(true));
        assert_eq!(v["empty"], serde_json::json!(null));
        assert_eq!(v["word"], serde_json::json!("hello"));
    }

    /// A number the schema called an integer stays a number however wide it is.
    /// Falling back to a string here produces a value the schema forbids, out of
    /// a document the grammar accepted.
    #[test]
    fn numbers_wider_than_i64_stay_numbers() {
        let big = "1".to_string() + &"0".repeat(79);
        let d = decode_key_value(&format!("a:{big},b:1e80,c:18446744073709551616"));
        let v: Value = serde_json::from_str(&d.json).unwrap();
        for key in ["a", "b", "c"] {
            assert!(v[key].is_number(), "{key} is {:?}", v[key]);
        }
    }

    #[test]
    fn sentinel_strings_can_contain_structural_bytes() {
        let sent = STRING_DELIM_SENTINEL;
        let body = format!(
            "text:{sent}a,b{{c}}[d]{sent},items:[{sent}x,y{sent},2],obj:{{city:{sent}SF{sent}}}"
        );
        let d = decode_key_value(&body);
        assert!(!d.partial, "{d:?}");
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v["text"], serde_json::json!("a,b{c}[d]"));
        assert_eq!(v["items"], serde_json::json!(["x,y", 2]));
        assert_eq!(v["obj"]["city"], serde_json::json!("SF"));
    }

    #[test]
    fn unterminated_sentinel_string_marks_partial() {
        let sent = STRING_DELIM_SENTINEL;
        let d = decode_key_value(&format!("text:{sent}unfinished"));
        assert!(d.partial, "{d:?}");
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v["text"], serde_json::json!("unfinished"));
    }

    // A nested object mixes delimited strings and bare scalars; both are typed
    // by form, including deep numeric-looking strings that stay strings via the
    // delimiter.
    #[test]
    fn nested_object_mixes_delimited_strings_and_bare_scalars() {
        let sent = STRING_DELIM_SENTINEL;
        let body = format!("root:{{val:{sent}12{sent},threads:4,next:{{val:{sent}7{sent}}}}}");
        let d = decode_key_value(&body);
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v["root"]["val"], serde_json::json!("12"));
        assert_eq!(v["root"]["threads"], serde_json::json!(4));
        assert_eq!(v["root"]["next"]["val"], serde_json::json!("7"));
    }

    /// The template writes a key verbatim before its colon, and the grammar
    /// lets the model write any key without a colon, brace, bracket or control
    /// character that does not start with a comma or whitespace (AGENT-920).
    /// Such a key reads back unchanged at every depth, inside an array's
    /// objects too, and whole or cut short. A trailing space is trimmed; the
    /// grammar refuses one only where the trimmed key is a declared name.
    #[test]
    fn a_non_ascii_or_punctuated_key_reads_back_unchanged() {
        let sent = STRING_DELIM_SENTINEL;
        let body = format!(
            "備考:{sent}締切は金曜{sent},Offset (°C):-2.5,Lead time, days:3,km/h:80,\
             a\"b\\c:1,fields:{{値:{sent}高{sent},設定:{{単位:{sent}°C{sent}}}}},\
             rows:[{{メール通知:true}},{{Unit price (€):{sent}12.50{sent}}}],trail :1"
        );
        let d = decode_key_value(&body);
        assert!(!d.partial, "{d:?}");
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(
            v,
            serde_json::json!({
                "備考": "締切は金曜", "Offset (°C)": -2.5, "Lead time, days": 3,
                "km/h": 80, "a\"b\\c": 1,
                "fields": {"値": "高", "設定": {"単位": "°C"}},
                "rows": [{"メール通知": true}, {"Unit price (€)": "12.50"}],
                "trail": 1
            })
        );
        // Cut inside the last key, the body keeps what it has read and says so.
        let cut = format!("備考:{sent}x{sent},Lead time, da");
        let d = decode_key_value(&cut);
        assert!(d.partial, "{d:?}");
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v, serde_json::json!({"備考": "x"}));
    }
}

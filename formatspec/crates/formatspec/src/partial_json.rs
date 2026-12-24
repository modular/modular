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

//! Best-effort parser for truncated JSON prefixes (streaming tool args).
//!
//! Closes incomplete objects, arrays, and strings when allowed and returns the
//! number of input bytes consumed. Used to complete a truncated tool-call
//! args body in [`crate::value`].

use serde_json::{Map, Number, Value};

/// Parser for incomplete JSON: closes open containers and (when permitted)
/// strings at the prefix end.
#[derive(Debug, Clone)]
pub(crate) struct PartialJson {
    max_depth: usize,
}

impl Default for PartialJson {
    /// A depth-32 parser: deep enough for any tool-call argument body a schema
    /// realistically describes, and bounded so a hostile nesting run cannot
    /// recurse this parser off the stack.
    ///
    /// Past the bound `parse_object` records `Null` and returns, so arguments
    /// nested deeper are dropped from a document the grammar accepted rather
    /// than reported. TODO(serving-sdk): surface that as a partial rather than
    /// silently, if a spec ever nests this deep.
    fn default() -> Self {
        Self { max_depth: 32 }
    }
}

impl PartialJson {
    /// Parse a (possibly truncated) JSON prefix.
    ///
    /// Returns `(value, consumed_bytes)`. When `allow_partial_strings` is false,
    /// an incomplete string stops parsing rather than yielding its partial bytes.
    ///
    /// Returns `None` when the input does not begin a parseable JSON value, and
    /// when any position in it holds something that is not JSON at all. A
    /// truncated document is completed; a malformed one is refused, because the
    /// completion of a byte the model never wrote is a value invented here.
    #[must_use]
    pub(crate) fn parse_value(
        &self,
        input: &str,
        allow_partial_strings: bool,
    ) -> Option<(Value, usize)> {
        let mut p = Parser {
            chars: input.chars().peekable(),
            position: 0,
            max_depth: self.max_depth,
            allow_partial_strings,
            malformed: false,
        };
        let v = p.parse_value(0)?;
        if p.malformed {
            return None;
        }
        Some((v, p.position))
    }
}

struct Parser<'a> {
    chars: std::iter::Peekable<std::str::Chars<'a>>,
    position: usize,
    max_depth: usize,
    allow_partial_strings: bool,
    /// Set when a position holds something no JSON value begins with. The
    /// containers still unwind normally, so the flag is what separates "the rest
    /// has not arrived" from "the rest is not JSON".
    malformed: bool,
}

impl Parser<'_> {
    fn peek(&mut self) -> Option<char> {
        self.chars.peek().copied()
    }

    fn advance(&mut self) {
        if let Some(c) = self.chars.next() {
            self.position += c.len_utf8();
        }
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.advance();
            } else {
                break;
            }
        }
    }

    fn parse_value(&mut self, depth: usize) -> Option<Value> {
        if depth > self.max_depth {
            return None;
        }
        self.skip_whitespace();
        match self.peek() {
            Some('{') => self.parse_object(depth + 1),
            Some('[') => self.parse_array(depth + 1),
            Some('"') => self.parse_string(),
            Some('t') | Some('f') => self.parse_bool(),
            Some('n') => self.parse_null(),
            Some(c) if c == '-' || c.is_ascii_digit() => self.parse_number(),
            // Nothing here yet: the value has not arrived, which a container
            // above records as pending.
            None => None,
            // A character that begins no JSON value is not a truncation, and
            // reading it as `null` would hand a tool an argument the model never
            // wrote.
            Some(_) => {
                self.malformed = true;
                None
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Option<Value> {
        if depth > self.max_depth {
            return None;
        }
        let mut object = Map::new();
        self.advance(); // '{'
        self.skip_whitespace();
        if self.peek() == Some('}') {
            self.advance();
            return Some(Value::Object(object));
        }
        loop {
            let key = match self.parse_string() {
                Some(Value::String(s)) => s,
                _ => return Some(Value::Object(object)),
            };
            self.skip_whitespace();
            if self.peek() != Some(':') {
                object.insert(key, Value::Null);
                return Some(Value::Object(object));
            }
            self.advance(); // ':'
            self.skip_whitespace();
            let value = match self.parse_value(depth) {
                Some(v) => v,
                None => {
                    // Only record the incomplete value when partial strings are
                    // allowed (mirrors the caller's `allow_partial_strings`).
                    if self.allow_partial_strings {
                        object.insert(key, Value::Null);
                    }
                    return Some(Value::Object(object));
                }
            };
            object.insert(key, value);
            self.skip_whitespace();
            match self.peek() {
                Some(',') => {
                    self.advance();
                    self.skip_whitespace();
                    if self.peek() == Some('}') {
                        self.advance();
                        return Some(Value::Object(object));
                    }
                }
                Some('}') => {
                    self.advance();
                    return Some(Value::Object(object));
                }
                _ => return Some(Value::Object(object)),
            }
        }
    }

    fn parse_array(&mut self, depth: usize) -> Option<Value> {
        if depth > self.max_depth {
            return None;
        }
        let mut array = Vec::new();
        self.advance(); // '['
        self.skip_whitespace();
        if self.peek() == Some(']') {
            self.advance();
            return Some(Value::Array(array));
        }
        loop {
            let value = match self.parse_value(depth) {
                Some(v) => v,
                None => return Some(Value::Array(array)),
            };
            array.push(value);
            self.skip_whitespace();
            match self.peek() {
                Some(',') => {
                    self.advance();
                    self.skip_whitespace();
                    if self.peek() == Some(']') {
                        self.advance();
                        return Some(Value::Array(array));
                    }
                }
                Some(']') => {
                    self.advance();
                    return Some(Value::Array(array));
                }
                _ => return Some(Value::Array(array)),
            }
        }
    }

    fn parse_string(&mut self) -> Option<Value> {
        if self.peek() != Some('"') {
            return None;
        }
        self.advance(); // opening quote
        let mut string = String::new();
        let mut escaped = false;
        while let Some(ch) = self.peek() {
            if escaped {
                let escaped_char = match ch {
                    '"' | '\\' | '/' => ch,
                    'b' => '\u{0008}',
                    'f' => '\u{000C}',
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'u' => {
                        self.advance();
                        string.push(self.parse_escaped_char());
                        escaped = false;
                        continue;
                    }
                    _ => ch, // lenient on invalid escapes
                };
                string.push(escaped_char);
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                self.advance();
                return Some(Value::String(string));
            } else {
                string.push(ch);
            }
            self.advance();
        }
        if self.allow_partial_strings {
            Some(Value::String(string))
        } else {
            None
        }
    }

    /// Decode the char of a `\uXXXX` escape (the `\u` is already consumed),
    /// combining a high surrogate with a following `\uXXXX` low surrogate. A
    /// truncated escape or a lone/unpaired surrogate yields U+FFFD, so a lone
    /// surrogate never reaches emitted text and crashes response serialization
    /// (CENG-821).
    fn parse_escaped_char(&mut self) -> char {
        let Some(cp) = self.read_hex4() else {
            return '\u{FFFD}';
        };
        if (0xD800..=0xDBFF).contains(&cp) {
            return self.combine_low_surrogate(cp);
        }
        char::from_u32(cp).unwrap_or('\u{FFFD}')
    }

    /// Read four hex digits as a code point, or `None` if fewer than four remain.
    fn read_hex4(&mut self) -> Option<u32> {
        let mut hex = String::new();
        for _ in 0..4 {
            match self.peek() {
                Some(ch) if ch.is_ascii_hexdigit() => {
                    hex.push(ch);
                    self.advance();
                }
                _ => break,
            }
        }
        (hex.len() == 4).then(|| u32::from_str_radix(&hex, 16).unwrap_or(0))
    }

    /// Combine a high surrogate `hi` with a following `\uXXXX` low surrogate.
    /// Probes without consuming so a lone high surrogate (no valid low half)
    /// yields U+FFFD and leaves the following escape to be parsed normally.
    fn combine_low_surrogate(&mut self, hi: u32) -> char {
        let mut probe = self.chars.clone();
        if probe.next() == Some('\\') && probe.next() == Some('u') {
            let mut hex = String::new();
            for _ in 0..4 {
                match probe.next() {
                    Some(c) if c.is_ascii_hexdigit() => hex.push(c),
                    _ => break,
                }
            }
            if hex.len() == 4
                && let Ok(lo) = u32::from_str_radix(&hex, 16)
                && (0xDC00..=0xDFFF).contains(&lo)
            {
                // Commit the probed `\uXXXX` (six single-byte ASCII chars).
                self.chars = probe;
                self.position += 6;
                return char::decode_utf16([hi as u16, lo as u16])
                    .next()
                    .and_then(Result::ok)
                    .unwrap_or('\u{FFFD}');
            }
        }
        '\u{FFFD}'
    }

    fn parse_number(&mut self) -> Option<Value> {
        let mut number = String::new();
        if self.peek() == Some('-') {
            number.push('-');
            self.advance();
        }
        if self.peek() == Some('0') {
            number.push('0');
            self.advance();
        } else {
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    number.push(ch);
                    self.advance();
                } else {
                    break;
                }
            }
        }
        if self.peek() == Some('.') {
            number.push('.');
            self.advance();
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    number.push(ch);
                    self.advance();
                } else {
                    break;
                }
            }
        }
        if let Some(ch) = self.peek()
            && (ch == 'e' || ch == 'E')
        {
            number.push(ch);
            self.advance();
            if let Some(sign) = self.peek()
                && (sign == '+' || sign == '-')
            {
                number.push(sign);
                self.advance();
            }
            while let Some(ch) = self.peek() {
                if ch.is_ascii_digit() {
                    number.push(ch);
                    self.advance();
                } else {
                    break;
                }
            }
        }
        if let Ok(n) = number.parse::<i64>() {
            return Some(Value::Number(Number::from(n)));
        }
        if let Ok(n) = number.parse::<f64>() {
            // `1e999` is `inf` as an `f64`, which the JSON data model has no
            // number for. That is a value the model did write, not one the stream
            // cut short, so it fails rather than standing in as a finite one.
            let Some(number) = Number::from_f64(n) else {
                self.malformed = true;
                return None;
            };
            return Some(Value::Number(number));
        }
        // `-`, `1e` and `1.` are a number the stream has not finished. The same
        // text with input still behind it is not a number at all.
        if self.peek().is_some() {
            self.malformed = true;
        }
        None
    }

    fn parse_bool(&mut self) -> Option<Value> {
        match self.parse_literal(&["true", "false"])? {
            "true" => Some(Value::Bool(true)),
            _ => Some(Value::Bool(false)),
        }
    }

    fn parse_null(&mut self) -> Option<Value> {
        self.parse_literal(&["null"]).map(|_| Value::Null)
    }

    /// The first of `words` this input spells, in full or as a prefix, consuming
    /// the alphabetic run only once one matches.
    ///
    /// The probe runs on a clone so a non-match leaves `position` honest: a
    /// caller that fell through to another parser would otherwise resume past
    /// bytes this one had eaten.
    fn parse_literal(&mut self, words: &[&'static str]) -> Option<&'static str> {
        let longest = words.iter().map(|w| w.len()).max().unwrap_or(0);
        let mut probe = String::new();
        let mut temp = self.chars.clone();
        while let Some(&ch) = temp.peek() {
            if ch.is_alphabetic() && probe.len() < longest {
                probe.push(ch);
                temp.next();
            } else {
                break;
            }
        }
        let matched = *words.iter().find(|w| w.starts_with(&probe))?;
        while let Some(ch) = self.peek() {
            if ch.is_alphabetic() {
                self.advance();
            } else {
                break;
            }
        }
        Some(matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complete_object_consumes_all() {
        let pj = PartialJson::default();
        let (v, consumed) = pj.parse_value(r#"{"a":1}"#, true).unwrap();
        assert_eq!(v, serde_json::json!({"a":1}));
        assert_eq!(consumed, r#"{"a":1}"#.len());
    }

    #[test]
    fn truncated_string_yields_partial_and_short_consume() {
        let pj = PartialJson::default();
        let input = r#"{"city":"San Franc"#;
        let (v, consumed) = pj.parse_value(input, true).unwrap();
        assert_eq!(v, serde_json::json!({"city":"San Franc"}));
        // The partial string reaches EOF, so the consume stops short of the input.
        assert!(consumed <= input.len());
    }

    #[test]
    fn partial_strings_disabled_drops_incomplete_value() {
        let pj = PartialJson::default();
        // With partial strings off, the incomplete "San Franc value is dropped.
        let (v, _) = pj.parse_value(r#"{"city":"San Franc"#, false).unwrap();
        assert_eq!(v, serde_json::json!({}));
    }

    // Every prefix of a valid document must parse (incomplete-tolerant) without
    // panicking, and the complete document round-trips exactly. This pins the
    // truncation behavior the parser relies on.
    #[test]
    fn every_prefix_parses_and_full_round_trips() {
        let pj = PartialJson::default();
        for sample in [
            r#"{"city":"San Francisco","n":42,"ok":true,"arr":[1,2,3],"z":{"x":null}}"#,
            r#"[1,-2.5,true,false,null,"s",{"k":"v"}]"#,
        ] {
            for end in 0..=sample.len() {
                if !sample.is_char_boundary(end) {
                    continue;
                }
                let prefix = &sample[..end];
                // Every non-empty prefix parses; the empty one is not yet a value.
                assert_eq!(
                    pj.parse_value(prefix, true).is_some(),
                    !prefix.is_empty(),
                    "prefix {prefix:?}"
                );
            }
            let (v, consumed) = pj.parse_value(sample, true).unwrap();
            assert_eq!(v, serde_json::from_str::<Value>(sample).unwrap());
            assert_eq!(consumed, sample.len());
        }
    }

    #[test]
    fn truncated_object_completes_missing_value_as_null() {
        let pj = PartialJson::default();
        let (v, _) = pj.parse_value(r#"{"a":1,"b":"#, true).unwrap();
        assert_eq!(v, serde_json::json!({"a": 1, "b": null}));
    }

    /// A truncated document is completed, a malformed one is refused. Reading
    /// either as a value would put an argument the model never wrote in front of
    /// a tool, under a `partial` flag that only claims the stream ended early.
    #[test]
    fn a_body_that_is_not_json_is_refused_rather_than_completed() {
        let pj = PartialJson::default();
        for body in [
            r#"{"city":@@@}"#,
            r#"{"a":1,"b":%}"#,
            "@",
            // Syntactically a number, but `inf` as an f64, so the JSON data model
            // has nothing to hold it.
            r#"{"n":1e999}"#,
            // A number with input behind it is complete, not cut short.
            r#"{"n":-x}"#,
        ] {
            assert_eq!(pj.parse_value(body, true), None, "{body}");
        }
    }

    /// The refusal is narrow: a body cut mid-value is still completed, because
    /// the bytes that did arrive are the model's own.
    #[test]
    fn a_truncated_number_drops_its_key_rather_than_reading_as_zero() {
        let pj = PartialJson::default();
        for body in [r#"{"a":1,"b":-"#, r#"{"a":1,"b":1e"#] {
            let (value, _) = pj.parse_value(body, true).expect("a truncated body");
            assert_eq!(value["a"], serde_json::json!(1), "{body}");
            assert!(!value["b"].is_number(), "{body}: {value}");
        }
    }

    #[test]
    fn truncated_literals_complete_to_their_keyword() {
        let pj = PartialJson::default();
        assert_eq!(
            pj.parse_value("tr", true).unwrap().0,
            serde_json::json!(true)
        );
        assert_eq!(
            pj.parse_value("fal", true).unwrap().0,
            serde_json::json!(false)
        );
        assert_eq!(
            pj.parse_value("nul", true).unwrap().0,
            serde_json::json!(null)
        );
    }

    #[test]
    fn surrogate_pair_escape_decodes_to_scalar() {
        let pj = PartialJson::default();
        // A surrogate escape pair must recombine into one scalar.
        let (v, _) = pj.parse_value(r#"{"e":"\uD83D\uDE00"}"#, true).unwrap();
        assert_eq!(v, serde_json::json!({"e": "😀"}));
    }

    // A lone or truncated surrogate must become U+FFFD, never reach emitted text
    // as an unpaired surrogate (CENG-821).
    #[test]
    fn unpaired_surrogate_escape_becomes_replacement_char() {
        let pj = PartialJson::default();
        // Lone high surrogate mid-string; the following `b` still parses.
        let (v, _) = pj.parse_value(r#"{"x":"a\uD83Db"}"#, true).unwrap();
        assert_eq!(v, serde_json::json!({"x": "a\u{FFFD}b"}));
        // Truncated mid-pair at end of the streamed input.
        let (v, _) = pj.parse_value(r#"{"x":"a\uD83D"#, true).unwrap();
        assert_eq!(v, serde_json::json!({"x": "a\u{FFFD}"}));
    }
}

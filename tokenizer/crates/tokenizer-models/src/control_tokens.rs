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
//! Transformers' `sanitize_control_tokens` for the Universal path.
//!
//! A checkpoint whose `tokenizer_config.json` sets the flag asks that a control
//! token a client writes (in a message, a tool or a template kwarg) encode as
//! text, so that only the markers the chat template writes encode as control
//! tokens. This follows transformers' `mark_control_tokens` and
//! `encode_marked_chat` (`utils/chat_template_utils.py`): the control tokens in
//! the client's strings are wrapped in two private-use marks before the template
//! renders, and the rendered chat is encoded piece by piece, each marked token
//! as plain text.

use std::collections::{HashMap, HashSet};

use serde_json::{Map as JsonMap, Value as JsonValue};
use tokenizers::{
    Model as _, NormalizedString, Normalizer as _, OffsetReferential, OffsetType,
    PreTokenizedString, PreTokenizer as _, Tokenizer,
};

/// The marks transformers writes around a control token a client wrote.
const MARK_START: char = '\u{F0000}';
const MARK_END: char = '\u{F0001}';

/// Tokens to find in text, the longest first at each position, as the
/// alternation of a regex sorted longest first matches them.
#[derive(Debug, Default)]
struct Tokens(HashMap<u8, Vec<String>>);

impl Tokens {
    fn new<'a>(tokens: impl IntoIterator<Item = &'a str>) -> Self {
        let mut by_first: HashMap<u8, Vec<String>> = HashMap::new();
        for token in tokens {
            if let Some(&first) = token.as_bytes().first() {
                by_first.entry(first).or_default().push(token.to_owned());
            }
        }
        for tokens in by_first.values_mut() {
            tokens.sort_by(|a, b| b.len().cmp(&a.len()).then_with(|| a.cmp(b)));
            tokens.dedup();
        }
        Self(by_first)
    }

    fn longest_prefix(&self, text: &str) -> Option<&str> {
        self.0
            .get(text.as_bytes().first()?)?
            .iter()
            .find(|token| text.starts_with(token.as_str()))
            .map(String::as_str)
    }

    /// `text` with each token wrapped in the marks. Marks already in `text` are
    /// dropped first, so a client cannot forge a marked token.
    fn mark(&self, text: &str) -> String {
        let text: String = text
            .chars()
            .filter(|&c| c != MARK_START && c != MARK_END)
            .collect();
        let mut out = String::with_capacity(text.len());
        let mut rest = text.as_str();
        while let Some(c) = rest.chars().next() {
            match self.longest_prefix(rest) {
                Some(token) => {
                    out.push(MARK_START);
                    out.push_str(token);
                    out.push(MARK_END);
                    rest = &rest[token.len()..];
                }
                None => {
                    out.push(c);
                    rest = &rest[c.len_utf8()..];
                }
            }
        }
        out
    }
}

/// What a checkpoint with `sanitize_control_tokens` needs at render and encode
/// time.
#[derive(Debug)]
pub(crate) struct ControlTokens {
    /// Per registered chat template, the tokens its inputs are marked for.
    by_template: Vec<(&'static str, Tokens)>,
    /// Every added token, special or not: what a marked piece can hold.
    added: HashSet<String>,
    /// The ids of `"\n"`, which a piece is encoded after and then cut from.
    newline: Vec<u32>,
}

impl ControlTokens {
    /// `None` unless `config` turns `sanitize_control_tokens` on.
    ///
    /// A template's control tokens are the special added tokens, and the other
    /// added tokens either listed in `chat_control_tokens` or, without that
    /// list, found in the template's literal text, except whitespace tokens,
    /// which templates write as ordinary text (`_get_control_tokens`).
    pub(crate) fn new(
        tokenizer: &Tokenizer,
        config: &JsonValue,
        templates: &[(&'static str, &str)],
    ) -> Result<Option<Self>, tokenizers::Error> {
        if config
            .get("sanitize_control_tokens")
            .and_then(JsonValue::as_bool)
            != Some(true)
        {
            return Ok(None);
        }
        let mut added: Vec<(u32, tokenizers::AddedToken)> =
            tokenizer.get_added_tokens_decoder().into_iter().collect();
        added.sort_by_key(|(id, _)| *id);
        let listed: Option<HashSet<&str>> = config
            .get("chat_control_tokens")
            .and_then(JsonValue::as_array)
            .map(|tokens| tokens.iter().filter_map(JsonValue::as_str).collect());
        let by_template = templates
            .iter()
            .map(|&(name, source)| {
                let literals = template_literal_text(source);
                let control = added.iter().filter_map(|(_, token)| {
                    let content = token.content.as_str();
                    let control = token.special
                        || match &listed {
                            Some(listed) => listed.contains(content),
                            None => literals.contains(content) && !is_python_space(content),
                        };
                    control.then_some(content)
                });
                (name, Tokens::new(control))
            })
            .collect();
        let newline = tokenizer.encode_fast("\n", false)?.get_ids().to_vec();
        Ok(Some(Self {
            by_template,
            added: added.into_iter().map(|(_, token)| token.content).collect(),
            newline,
        }))
    }

    /// The marker for a request rendering through `template`.
    pub(crate) fn marker(&self, template: &str) -> Marker<'_> {
        Marker(
            self.by_template
                .iter()
                .find(|(name, _)| *name == template)
                .map(|(_, tokens)| tokens),
        )
    }

    /// Encodes a chat rendered from marked inputs: a marked token as plain
    /// text, everything else, the template's own control tokens included, as
    /// the tokenizer encodes it. A lone mark is dropped but still splits the
    /// text around it, so that the text on its two sides cannot join into a
    /// control token.
    ///
    /// # Errors
    ///
    /// When encoding fails, or when a marked token's plain text encodes back
    /// to that token, which would undo the sanitizing.
    pub(crate) fn encode(
        &self,
        tokenizer: &Tokenizer,
        chat: &str,
        out: &mut Vec<u32>,
    ) -> Result<(), tokenizers::Error> {
        let mut first = true;
        for piece in self.pieces(chat) {
            match piece {
                Piece::Text(text) if first => {
                    out.extend_from_slice(tokenizer.encode_fast(text, false)?.get_ids());
                }
                Piece::Text("") | Piece::LoneMark => {}
                Piece::Text(text) => out.extend(self.encode_piece(tokenizer, text, false)?),
                Piece::Marked(token) => {
                    let ids = self.encode_piece(tokenizer, token, true)?;
                    if tokenizer
                        .token_to_id(token)
                        .is_some_and(|id| ids.contains(&id))
                    {
                        return Err(format!(
                            "can't sanitize {token:?}: the tokenizer produces it from plain text"
                        )
                        .into());
                    }
                    out.extend(ids);
                }
            }
            first = false;
        }
        Ok(())
    }

    /// `chat` cut at the marks, as `re.split` cuts it with transformers'
    /// marker pattern: text, then a marked added token or a lone mark, then
    /// text, and so on.
    fn pieces<'c>(&self, chat: &'c str) -> Vec<Piece<'c>> {
        let mut pieces = Vec::new();
        let mut text_start = 0;
        let mut at = 0;
        while let Some(c) = chat[at..].chars().next() {
            if c != MARK_START && c != MARK_END {
                at += c.len_utf8();
                continue;
            }
            pieces.push(Piece::Text(&chat[text_start..at]));
            let after = at + c.len_utf8();
            let marked = (c == MARK_START)
                .then(|| {
                    let inner = &chat[after..];
                    let end = inner.find([MARK_START, MARK_END])?;
                    (inner[end..].starts_with(MARK_END) && self.added.contains(&inner[..end]))
                        .then_some(&inner[..end])
                })
                .flatten();
            match marked {
                Some(token) => {
                    pieces.push(Piece::Marked(token));
                    at = after + token.len() + MARK_END.len_utf8();
                }
                None => {
                    pieces.push(Piece::LoneMark);
                    at = after;
                }
            }
            text_start = at;
        }
        pieces.push(Piece::Text(&chat[text_start..]));
        pieces
    }

    /// Encodes a piece from the middle of a chat after a newline that is then
    /// cut, so that a tokenizer that prefixes a space at the start of a string
    /// does not prefix one here (`_encode_chat_piece`).
    fn encode_piece(
        &self,
        tokenizer: &Tokenizer,
        piece: &str,
        as_text: bool,
    ) -> Result<Vec<u32>, tokenizers::Error> {
        let encode = |text: &str| {
            if as_text {
                encode_without_added_tokens(tokenizer, text)
            } else {
                Ok(tokenizer.encode_fast(text, false)?.get_ids().to_vec())
            }
        };
        let ids = encode(&format!("\n{piece}"))?;
        match ids.strip_prefix(self.newline.as_slice()) {
            Some(rest) => Ok(rest.to_vec()),
            None => encode(piece),
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Piece<'c> {
    Text(&'c str),
    Marked(&'c str),
    LoneMark,
}

/// Marks the control tokens in a request's strings for one template; marks
/// nothing for a template with no control tokens registered.
#[derive(Clone, Copy)]
pub(crate) struct Marker<'a>(Option<&'a Tokens>);

impl Marker<'_> {
    pub(crate) fn text(&self, text: &str) -> String {
        match self.0 {
            Some(tokens) => tokens.mark(text),
            None => text.to_owned(),
        }
    }

    /// Every string in `value` marked; keys are not, as in transformers.
    /// A template that prints a client's keys, such as a tool's parameter
    /// names, can therefore still carry a control token into the prompt.
    pub(crate) fn json(&self, value: &JsonValue) -> JsonValue {
        match value {
            JsonValue::String(text) => JsonValue::String(self.text(text)),
            JsonValue::Array(items) => {
                JsonValue::Array(items.iter().map(|v| self.json(v)).collect())
            }
            JsonValue::Object(entries) => JsonValue::Object(self.map(entries)),
            other => other.clone(),
        }
    }

    pub(crate) fn map(&self, entries: &JsonMap<String, JsonValue>) -> JsonMap<String, JsonValue> {
        entries
            .iter()
            .map(|(key, value)| (key.clone(), self.json(value)))
            .collect()
    }
}

/// The backend's pipeline without its added tokens, special or not
/// (transformers' `_encode_without_added_tokens`).
fn encode_without_added_tokens(
    tokenizer: &Tokenizer,
    text: &str,
) -> Result<Vec<u32>, tokenizers::Error> {
    let mut normalized = NormalizedString::from(text);
    if let Some(normalizer) = tokenizer.get_normalizer() {
        normalizer.normalize(&mut normalized)?;
    }
    let mut pretokenized = PreTokenizedString::from(normalized);
    if let Some(pre_tokenizer) = tokenizer.get_pre_tokenizer() {
        pre_tokenizer.pre_tokenize(&mut pretokenized)?;
    }
    let model = tokenizer.get_model();
    let mut ids = Vec::new();
    for (split, _, _) in pretokenized.get_splits(OffsetReferential::Original, OffsetType::Byte) {
        ids.extend(model.tokenize(split)?.into_iter().map(|token| token.id));
    }
    Ok(ids)
}

/// Python's `str.isspace`, which also counts the separators U+001C to U+001F.
fn is_python_space(text: &str) -> bool {
    !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
}

/// A chat template's raw text and string constants, joined by NULs so that no
/// token matches across two of them (`_get_template_literal_text`). It lexes
/// as jinja2 does under transformers' options: `trim_blocks`, `lstrip_blocks`,
/// and the template's one trailing newline dropped.
pub(crate) fn template_literal_text(source: &str) -> String {
    let source = source.replace("\r\n", "\n").replace('\r', "\n");
    let source = source.strip_suffix('\n').unwrap_or(&source);
    let mut literals: Vec<String> = Vec::new();
    let mut rest = source;
    // What the previous tag's end does to the data after it.
    let mut lead = Lead::Keep;
    loop {
        let start = ["{{", "{%", "{#"]
            .iter()
            .filter_map(|open| rest.find(open))
            .min();
        let (raw_data, tag) = match start {
            Some(at) => (&rest[..at], &rest[at..]),
            None => (rest, ""),
        };
        let data = lead.apply(raw_data);
        if tag.is_empty() {
            literals.push(data.to_owned());
            break;
        }
        let data_offset = source.len() - rest.len() + (raw_data.len() - data.len());
        let kind = &tag[..2];
        let sign = tag[2..].chars().next();
        let data = match sign {
            Some('-') => data.trim_end(),
            Some('+') => data,
            // lstrip_blocks: the whitespace between a line's start and a block
            // or comment tag.
            _ if kind != "{{" => {
                let line_start = data.rfind('\n').map_or(0, |n| n + 1);
                let line_starting =
                    line_start > 0 || data_offset == 0 || source[..data_offset].ends_with('\n');
                if line_starting && is_python_space(&data[line_start..]) {
                    &data[..line_start]
                } else {
                    data
                }
            }
            _ => data,
        };
        literals.push(data.to_owned());
        let body_start = 2 + usize::from(matches!(sign, Some('-' | '+')));
        let body = &tag[body_start..];
        if kind == "{#" {
            let Some(end) = body.find("#}") else { break };
            lead = tag_end_lead(&body[..end], true);
            rest = &body[end + 2..];
            continue;
        }
        let close = if kind == "{{" { "}}" } else { "%}" };
        let Some((inner, after)) = scan_tag(body, close, &mut literals) else {
            break;
        };
        lead = tag_end_lead(inner, kind == "{%");
        rest = after;
        if kind == "{%" && inner.trim().trim_end_matches('-').trim() == "raw" {
            // The end of a `raw` tag does not take trim_blocks' newline.
            if let Lead::StripNewline = lead {
                lead = Lead::Keep;
            }
            let Some((raw, end_lead, after)) = raw_block(rest) else {
                break;
            };
            literals.push(lead.apply(raw).to_owned());
            lead = end_lead;
            rest = after;
        }
    }
    literals.join("\0")
}

#[derive(Clone, Copy)]
enum Lead {
    Keep,
    StripAll,
    StripNewline,
}

impl Lead {
    fn apply(self, data: &str) -> &str {
        match self {
            Self::Keep => data,
            Self::StripAll => data.trim_start(),
            Self::StripNewline => data.strip_prefix('\n').unwrap_or(data),
        }
    }
}

/// What a tag ending after `inner` does to the following data: `-` strips all
/// whitespace, `+` nothing, and a block or comment end without either drops
/// one newline (trim_blocks).
fn tag_end_lead(inner: &str, trims: bool) -> Lead {
    if inner.ends_with('-') {
        Lead::StripAll
    } else if inner.ends_with('+') || !trims {
        Lead::Keep
    } else {
        Lead::StripNewline
    }
}

/// The inside of a `{{ }}` or `{% %}` tag up to `close` outside a string and
/// outside brackets, with its string constants pushed to `literals`, and the
/// text after the tag. Adjacent string literals are one constant, as jinja2
/// parses them.
fn scan_tag<'s>(
    body: &'s str,
    close: &str,
    literals: &mut Vec<String>,
) -> Option<(&'s str, &'s str)> {
    let mut chars = body.char_indices().peekable();
    let mut depth = 0usize;
    // Where the last string literal ended, while nothing but whitespace follows.
    let mut after_string: Option<usize> = None;
    while let Some((at, c)) = chars.next() {
        if after_string.is_some_and(|end| !body[end..at].trim().is_empty()) {
            after_string = None;
        }
        if depth == 0 && body[at..].starts_with(close) {
            return Some((&body[..at], &body[at + close.len()..]));
        }
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.saturating_sub(1),
            _ => {}
        }
        if c == '\'' || c == '"' {
            let mut raw_end = None;
            let mut escaped = false;
            for (j, d) in chars.by_ref() {
                if escaped {
                    escaped = false;
                } else if d == '\\' {
                    escaped = true;
                } else if d == c {
                    raw_end = Some(j);
                    break;
                }
            }
            let value = unescape(&body[at + 1..raw_end?]);
            match (after_string, literals.last_mut()) {
                (Some(_), Some(last)) => last.push_str(&value),
                _ => literals.push(value),
            }
            after_string = raw_end.map(|end| end + c.len_utf8());
        }
    }
    None
}

/// The data of a `{% raw %}` block, what its `endraw` tag does to the data
/// after it, and the text after that tag.
fn raw_block(rest: &str) -> Option<(&str, Lead, &str)> {
    let mut from = 0;
    loop {
        let open = from + rest[from..].find("{%")?;
        let tag = &rest[open + 2..];
        let sign = tag.chars().next().filter(|c| *c == '-' || *c == '+');
        let inner_start = sign.map_or(0, char::len_utf8);
        let close = tag.find("%}")?;
        let inner = &tag[inner_start..close];
        if inner.trim().trim_end_matches(['-', '+']).trim() == "endraw" {
            let data = &rest[..open];
            let line_start = data.rfind('\n').map_or(0, |n| n + 1);
            let data = match sign {
                Some('-') => data.trim_end(),
                None if line_start > 0 && is_python_space(&data[line_start..]) => {
                    &data[..line_start]
                }
                _ => data,
            };
            return Some((
                data,
                tag_end_lead(inner.trim_end(), true),
                &tag[close + 2..],
            ));
        }
        from = open + 2;
    }
}

/// A jinja2 string constant's value: Python's `unicode-escape` decoding of its
/// source text. An escape Python does not know keeps its backslash.
fn unescape(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some(e) = chars.next() else {
            out.push('\\');
            break;
        };
        let hex = |chars: &mut std::iter::Peekable<std::str::Chars<'_>>, n: usize| {
            let digits: String = (0..n).filter_map(|_| chars.next()).collect();
            u32::from_str_radix(&digits, 16)
                .ok()
                .and_then(char::from_u32)
        };
        match e {
            '\n' => {}
            '\\' | '\'' | '"' => out.push(e),
            'n' => out.push('\n'),
            't' => out.push('\t'),
            'r' => out.push('\r'),
            'a' => out.push('\u{7}'),
            'b' => out.push('\u{8}'),
            'f' => out.push('\u{c}'),
            'v' => out.push('\u{b}'),
            'x' => out.extend(hex(&mut chars, 2)),
            'u' => out.extend(hex(&mut chars, 4)),
            'U' => out.extend(hex(&mut chars, 8)),
            '0'..='7' => {
                let mut value = e.to_digit(8).unwrap_or(0);
                for _ in 0..2 {
                    match chars.peek().and_then(|d| d.to_digit(8)) {
                        Some(d) => {
                            value = value * 8 + d;
                            chars.next();
                        }
                        None => break,
                    }
                }
                out.extend(char::from_u32(value));
            }
            other => {
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use tokenizers::{
        AddedToken, Tokenizer,
        models::bpe::{BPE, Vocab},
        pre_tokenizers::byte_level::ByteLevel,
    };

    use super::*;

    const S: char = MARK_START;
    const E: char = MARK_END;

    /// A byte-level BPE without merges, with the special `<ctrl3>` (256), the
    /// non-special `<turn>` (257), `<note>` (258) and `\n\n` (259), and `Z`,
    /// which the vocabulary already holds.
    fn tokenizer() -> Tokenizer {
        let vocab: Vocab = ByteLevel::alphabet()
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_string(), u32::try_from(id).expect("256 ids")))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .expect("a byte vocabulary builds");
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(ByteLevel::default().add_prefix_space(false)));
        tokenizer.with_decoder(Some(ByteLevel::default()));
        tokenizer.add_special_tokens(&[AddedToken::from("<ctrl3>", true)]);
        tokenizer.add_tokens(&[
            AddedToken::from("<turn>", false),
            AddedToken::from("<note>", false),
            AddedToken::from("\n\n", false),
            AddedToken::from("Z", false),
        ]);
        tokenizer
    }

    fn sanitizing(tokenizer: &Tokenizer, config: JsonValue, template: &str) -> ControlTokens {
        ControlTokens::new(tokenizer, &config, &[("default", template)])
            .unwrap()
            .expect("the flag is on")
    }

    fn encode(control: &ControlTokens, tokenizer: &Tokenizer, chat: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        control.encode(tokenizer, chat, &mut ids).unwrap();
        ids
    }

    fn literals(source: &str) -> Vec<String> {
        template_literal_text(source)
            .split('\0')
            .filter(|literal| !literal.is_empty())
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn only_the_flag_turns_sanitizing_on() {
        let tokenizer = tokenizer();
        for config in [
            json!({}),
            json!({"sanitize_control_tokens": false}),
            json!({"sanitize_control_tokens": "true"}),
        ] {
            assert!(
                ControlTokens::new(&tokenizer, &config, &[("default", "<turn>")])
                    .unwrap()
                    .is_none()
            );
        }
    }

    /// Special tokens always; other added tokens when the template's literal
    /// text holds them and they are not whitespace, or when the config lists
    /// them.
    #[test]
    fn a_templates_control_tokens_follow_transformers() {
        let tokenizer = tokenizer();
        let control = sanitizing(
            &tokenizer,
            json!({"sanitize_control_tokens": true}),
            "<turn>{{ messages[0]['content'] }}\n\n{# <note> #}",
        );
        let marker = control.marker("default");
        assert_eq!(
            marker.text("<ctrl3><turn><note>\n\nZ"),
            format!("{S}<ctrl3>{E}{S}<turn>{E}<note>\n\nZ")
        );
        assert_eq!(control.marker("tool_use").text("<ctrl3>"), "<ctrl3>");

        let listed = sanitizing(
            &tokenizer,
            json!({"sanitize_control_tokens": true, "chat_control_tokens": ["<note>"]}),
            "<turn>",
        );
        assert_eq!(
            listed.marker("default").text("<ctrl3><turn><note>"),
            format!("{S}<ctrl3>{E}<turn>{S}<note>{E}")
        );
    }

    /// A longer token wins over one it starts with, marks a client wrote are
    /// dropped, and JSON keys stay as written.
    #[test]
    fn marking_takes_the_longest_token_and_drops_forged_marks() {
        let tokens = Tokens::new(["<c1>", "<c10>", "<c1>x"]);
        assert_eq!(
            tokens.mark("<c10><c1>x<c1>"),
            format!("{S}<c10>{E}{S}<c1>x{E}{S}<c1>{E}")
        );
        assert_eq!(
            tokens.mark(&format!("a{S}<c1>{E}b")),
            format!("a{S}<c1>{E}b")
        );
        assert_eq!(tokens.mark(&format!("<c{E}1>")), format!("{S}<c1>{E}"));

        let marker = Marker(Some(&tokens));
        assert_eq!(
            marker.json(&json!({"<c1>": ["<c1>", 1, {"k": "<c10>"}]})),
            json!({"<c1>": [format!("{S}<c1>{E}"), 1, {"k": format!("{S}<c10>{E}")}]})
        );
    }

    #[test]
    fn a_chat_splits_at_its_marks() {
        let tokenizer = tokenizer();
        let control = sanitizing(&tokenizer, json!({"sanitize_control_tokens": true}), "");
        assert_eq!(
            control.pieces(&format!("a{S}<turn>{E}b{E}c{S}<nope>{E}d{S}")),
            [
                Piece::Text("a"),
                Piece::Marked("<turn>"),
                Piece::Text("b"),
                Piece::LoneMark,
                Piece::Text("c"),
                Piece::LoneMark,
                Piece::Text("<nope>"),
                Piece::LoneMark,
                Piece::Text("d"),
                Piece::LoneMark,
                Piece::Text(""),
            ]
        );
    }

    /// The template's own control tokens encode as tokens, a marked one as its
    /// text, and a lone mark keeps the text on its two sides apart.
    #[test]
    fn a_marked_token_encodes_as_text() {
        let tokenizer = tokenizer();
        let control = sanitizing(
            &tokenizer,
            json!({"sanitize_control_tokens": true}),
            "<turn>",
        );
        let ctrl3 = tokenizer.token_to_id("<ctrl3>").unwrap();
        let turn = tokenizer.token_to_id("<turn>").unwrap();
        let plain = |text: &str| encode_without_added_tokens(&tokenizer, text).unwrap();

        let ids = encode(
            &control,
            &tokenizer,
            &format!("<ctrl3><turn>hi {S}<ctrl3>{E}{S}<turn>{E}"),
        );
        let mut expected = vec![ctrl3, turn];
        expected.extend(plain("hi "));
        expected.extend(plain("<ctrl3>"));
        expected.extend(plain("<turn>"));
        assert_eq!(ids, expected);
        assert_eq!(
            tokenizer.decode(&ids, false).unwrap(),
            "<ctrl3><turn>hi <ctrl3><turn>"
        );

        let ids = encode(&control, &tokenizer, &format!("<ctr{E}l3>"));
        assert!(!ids.contains(&ctrl3), "{ids:?}");
        assert_eq!(tokenizer.decode(&ids, false).unwrap(), "<ctrl3>");
    }

    /// A tokenizer that prefixes `▁` to the start of a string prefixes it to
    /// the chat's first piece only: a later piece is encoded after a newline
    /// that is then cut.
    #[test]
    fn only_the_first_piece_takes_a_start_of_string_prefix() {
        use tokenizers::pre_tokenizers::metaspace::{Metaspace, PrependScheme};
        let vocab: Vocab = ["<unk>", "\u{2581}", "\n", "<", ">", "a", "b", "c", "d"]
            .into_iter()
            .enumerate()
            .map(|(id, c)| (c.to_owned(), u32::try_from(id).unwrap()))
            .collect();
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .unk_token("<unk>".to_owned())
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.with_pre_tokenizer(Some(Metaspace::new('\u{2581}', PrependScheme::First, true)));
        tokenizer.add_special_tokens(&[AddedToken::from("<c>", true)]);
        let control = sanitizing(&tokenizer, json!({"sanitize_control_tokens": true}), "");
        let id = |token: &str| tokenizer.token_to_id(token).unwrap();

        assert_eq!(
            encode(&control, &tokenizer, &format!("ab{S}<c>{E}cd")),
            ["\u{2581}", "a", "b", "<", "c", ">", "c", "d"].map(id)
        );
    }

    #[test]
    fn a_token_its_own_text_encodes_to_is_refused() {
        let tokenizer = tokenizer();
        let control = sanitizing(
            &tokenizer,
            json!({"sanitize_control_tokens": true, "chat_control_tokens": ["Z"]}),
            "",
        );
        let mut ids = Vec::new();
        let error = control
            .encode(&tokenizer, &format!("a{S}Z{E}"), &mut ids)
            .unwrap_err();
        assert!(
            error.to_string().contains("can't sanitize \"Z\""),
            "{error}"
        );
    }

    /// A BPE with no pre-tokenizer, as Ergo's, whose merges join `\n` with a
    /// following `<` and `a` with `b`; `<turn>` and `ab` are special.
    fn merging_tokenizer() -> Tokenizer {
        let vocab: Vocab = ["\n", "<", ">", "a", "b", "n", "r", "t", "u", "\n<", "ab"]
            .into_iter()
            .enumerate()
            .map(|(id, token)| (token.to_owned(), u32::try_from(id).unwrap()))
            .collect();
        let merges = vec![
            ("\n".to_owned(), "<".to_owned()),
            ("a".to_owned(), "b".to_owned()),
        ];
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, merges)
            .build()
            .unwrap();
        let mut tokenizer = Tokenizer::new(bpe);
        tokenizer.add_special_tokens(&[
            AddedToken::from("<turn>", true),
            AddedToken::from("ab", true),
        ]);
        tokenizer
    }

    /// A control token whose text BPE merges back into the token is refused,
    /// as transformers raises.
    #[test]
    fn a_token_plain_text_merges_into_is_refused() {
        let tokenizer = merging_tokenizer();
        let control = sanitizing(&tokenizer, json!({"sanitize_control_tokens": true}), "");
        let error = control
            .encode(&tokenizer, &format!("{S}ab{E}"), &mut Vec::new())
            .unwrap_err();
        assert!(
            error.to_string().contains("can't sanitize \"ab\""),
            "{error}"
        );
    }

    /// When the newline put before a piece merges with the piece's start, the
    /// newline cannot be cut off again, so the piece is encoded alone.
    #[test]
    fn a_piece_that_merges_with_the_newline_is_encoded_alone() {
        let tokenizer = merging_tokenizer();
        let control = sanitizing(&tokenizer, json!({"sanitize_control_tokens": true}), "");
        let id = |token: &str| tokenizer.get_vocab(false)[token];
        assert_eq!(
            encode(&control, &tokenizer, &format!("a{S}<turn>{E}<b")),
            ["a", "<", "t", "u", "r", "n", ">", "<", "b"].map(id)
        );
    }

    /// Raw text, without comments, and string constants with their escapes
    /// decoded, under trim_blocks, lstrip_blocks and the `-` sign.
    #[test]
    fn a_templates_literal_text_is_what_jinja_lexes() {
        assert_eq!(
            literals(
                "A{# <c1> #}B{{ 'x\\n' ~ \"<c2>\" }}{% if y == '\\u2581\\x41\\101' %}C{% endif %}\n"
            ),
            ["A", "B", "x\n", "<c2>", "\u{2581}AA", "C"]
        );
        assert_eq!(literals("{% if a %}\nX\n{% endif %}\nY"), ["X\n", "Y"]);
        assert_eq!(literals("A\n    {% if a %}B{% endif %}"), ["A\n", "B"]);
        assert_eq!(literals("A\n  {{ x }}"), ["A\n  "]);
        assert_eq!(literals("A  {%- if a -%}  B{% endif %}"), ["A", "B"]);
        assert_eq!(literals("A\n  {%+ if a %}B{% endif %}"), ["A\n  ", "B"]);
        assert_eq!(literals("{{ {'k': {'v': 1}} }}<x>"), ["k", "v", "<x>"]);
        assert_eq!(
            literals("{{ raise('<a' \"b>\"\n  'c') ~ 'd' }}"),
            ["<ab>c", "d"]
        );
        assert_eq!(
            literals("{% raw %}{{ '<c>' }}{% endraw %}\nD"),
            ["{{ '<c>' }}", "D"]
        );
        assert_eq!(literals("{% raw %}\nR\n  {% endraw %}"), ["\nR\n"]);
    }
}

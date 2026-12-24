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

//! Streams a namespace-XML invoke's arguments while its body is still
//! arriving, for the [section walker](super::section_walker).
//!
//! The walker recovers a call where its body ends, decoding the whole body
//! against the tool's schema ([`decode_namespace_xml`]). This sends the part
//! of that JSON no later text can revise before then, as MAX Serve's
//! MiniMax-M3 parser does: a top-level string member streams as its text
//! arrives, and any other member goes out whole once it closes. The OpenAI
//! delta protocol cannot retract a fragment, so every rule here keeps what
//! was sent a prefix of the JSON the body finally decodes to:
//!
//! - Only a call whose schema reads its object one way streams: a root
//!   `anyOf` picks its branch from the whole body, and a call with no schema
//!   reads every value as the JSON its text spells.
//! - A member streams as text only when its schema admits nothing but a
//!   string, which the decoder reads verbatim. Any other member waits for its
//!   close, and one whose schema admits an array, or names no kind, waits for
//!   the invoke's: a judged call turns a repeat of its key into an array.
//! - A repeated key, text between members, or a tag the decoder would read
//!   differently ends the stream; the rest goes out when the body ends.
//!
//! When the body ends, the walker sends the final JSON's remainder after
//! what streamed. Only a malformed body decodes to something the stream did
//! not predict: a child tag inside a string member, or, in a lenient call, a
//! repeated key, which the decoder reads as an array of every repeat. The
//! call then keeps what was sent, closes it, adds the members that did not
//! stream, and is marked partial.

use serde_json::Value;

use crate::{
    scan::max_partial_suffix,
    value::{
        Lexed, MAX_DEPTH, Tag, decode_namespace_xml, lex_tag,
        parameter_schema::{NestedPlan, ValueKind},
    },
};

/// A tag longer than this without its `>` is not one; the walker's own bound.
const MAX_TAG_LEN: usize = 512;

/// How a member's value can stream.
enum Member {
    /// As text inside an open JSON string.
    Text,
    /// Whole, once the member closes.
    Whole,
    /// Not before the invoke closes.
    Held,
}

/// Where the member that opened at `start` ends.
enum Element {
    /// Its close tag runs through this offset.
    Closed(usize),
    /// Not yet in the buffer.
    Pending,
    /// The decoder would stop reading the body inside it.
    Malformed,
}

/// The streamed state of one invoke's arguments.
#[derive(Debug, Default)]
pub(super) struct ArgStream {
    /// Every fragment sent so far, joined.
    sent: String,
    /// Where the last member that went out whole or closed its string ends.
    committed: usize,
    /// How many members went out.
    members: usize,
    /// Their names, so a repeat ends the stream.
    seen: Vec<String>,
    /// The string member whose text is streaming, and how far into the body
    /// it has been sent.
    open: Option<(String, usize)>,
    /// How far the scan for the end of the member that goes out whole got,
    /// so each piece scans only what it added.
    whole: Option<Scan>,
    /// The stream ended; the rest waits for the body's end.
    stopped: bool,
}

/// A resumable scan for where a member ends.
#[derive(Debug)]
struct Scan {
    /// Where the member's open tag starts.
    start: usize,
    /// Where the scan resumes.
    from: usize,
    /// The child tags open at `from`, innermost last.
    open: Vec<String>,
}

impl ArgStream {
    /// A stream for a call to a tool with `schema`, or `None` when its
    /// arguments cannot stream.
    pub(super) fn new(schema: Option<&Value>) -> Option<Self> {
        let schema = schema?;
        let plan = NestedPlan::new(Some(schema));
        let root = plan.root();
        (plan.branches(&root).len() == 1 && plan.admits(&root, ValueKind::Object))
            .then(Self::default)
    }

    /// The fragment `body` (the invoke's body so far) adds to what streamed.
    pub(super) fn advance(
        &mut self,
        body: &str,
        ns: &str,
        schema: Option<&Value>,
        judged: bool,
    ) -> String {
        let mut fragment = String::new();
        while !self.stopped {
            let progressed = if self.open.is_some() {
                self.advance_text(body, ns, &mut fragment)
            } else {
                self.advance_member(body, ns, schema, judged, &mut fragment)
            };
            if !progressed {
                break;
            }
        }
        self.sent.push_str(&fragment);
        fragment
    }

    /// What to send once the body ends and decodes to `json`, and whether the
    /// call must be marked partial because the stream predicted otherwise.
    pub(super) fn finish(self, json: &str) -> (String, bool) {
        if let Some(rest) = json.strip_prefix(self.sent.as_str()) {
            return (rest.to_string(), false);
        }
        let mut close = String::new();
        if self.open.is_some() {
            close.push('"');
        }
        let open = self.open.as_ref().map(|(name, _)| name.as_str());
        if let Ok(Value::Object(members)) = serde_json::from_str::<Value>(json) {
            for (name, value) in members {
                if open == Some(name.as_str()) || self.seen.contains(&name) {
                    continue;
                }
                close.push(',');
                push_key(&mut close, &name);
                close.push_str(&value.to_string());
            }
        }
        close.push('}');
        (close, true)
    }

    /// Whether anything streamed, so the body's end sends only the rest.
    pub(super) fn started(&self) -> bool {
        !self.sent.is_empty()
    }

    /// Sends the open string member's newly arrived text, and its closing
    /// quote once its close tag lands. `false` when nothing more can go.
    fn advance_text(&mut self, body: &str, ns: &str, fragment: &mut String) -> bool {
        let Some((name, from)) = self.open.as_mut() else {
            return false;
        };
        let Some(found) = body[*from..].find(ns) else {
            // A namespace cut off mid-spelling may yet open a tag.
            let end = body.len() - max_partial_suffix(&body[*from..], &[ns]);
            push_escaped(fragment, &body[*from..end]);
            *from = end;
            return false;
        };
        let at = *from + found;
        push_escaped(fragment, &body[*from..at]);
        *from = at;
        match lex(&body[at + ns.len()..], ns) {
            Lexed::Pending => false,
            Lexed::Tag {
                tag: Tag::Close(close),
                len,
            } if close == name.as_str() => {
                fragment.push('"');
                self.committed = at + ns.len() + len;
                self.members += 1;
                if let Some((name, _)) = self.open.take() {
                    self.seen.push(name);
                }
                true
            }
            // A child tag makes the member a container, and a bare namespace
            // ends the body: either way the decoder reads it differently.
            Lexed::Tag { .. } | Lexed::Text => {
                self.stopped = true;
                false
            }
        }
    }

    /// Opens the next member: a string's key and opening quote, or a whole
    /// member once it closes. `false` when nothing more can go.
    fn advance_member(
        &mut self,
        body: &str,
        ns: &str,
        schema: Option<&Value>,
        judged: bool,
        fragment: &mut String,
    ) -> bool {
        let rest = body[self.committed..].trim_start();
        if rest.is_empty() {
            return false;
        }
        let start = body.len() - rest.len();
        let Some(after) = rest.strip_prefix(ns) else {
            // Only the template's whitespace separates members; other text
            // ends the body.
            self.stopped = !ns.starts_with(rest);
            return false;
        };
        let (name, len) = match lex(after, ns) {
            Lexed::Pending => return false,
            Lexed::Tag {
                tag: Tag::Open(name),
                len,
            } if !name.trim().is_empty() && !self.seen.iter().any(|seen| seen == name) => {
                (name, len)
            }
            Lexed::Tag { .. } | Lexed::Text => {
                self.stopped = true;
                return false;
            }
        };
        let value_at = start + ns.len() + len;
        match member(schema, name) {
            Member::Text => {
                self.separate(fragment);
                push_key(fragment, name);
                fragment.push('"');
                self.open = Some((name.to_string(), value_at));
                true
            }
            Member::Whole => match self.member_end(body, start, value_at, name, ns) {
                Element::Pending => false,
                Element::Malformed => {
                    self.stopped = true;
                    false
                }
                Element::Closed(end) => {
                    self.whole = None;
                    // The member read alone, against the same schema: the
                    // decoder reads each member on its own.
                    let decoded = decode_namespace_xml(&body[start..end], ns, schema, judged);
                    let Some(member) = decoded
                        .json
                        .strip_prefix('{')
                        .and_then(|json| json.strip_suffix('}'))
                        .filter(|member| !member.is_empty())
                    else {
                        self.stopped = true;
                        return false;
                    };
                    self.separate(fragment);
                    fragment.push_str(member);
                    self.committed = end;
                    self.members += 1;
                    self.seen.push(name.to_string());
                    true
                }
            },
            Member::Held => {
                self.stopped = true;
                false
            }
        }
    }

    /// Where member `name`, whose open tag starts at `start` and whose value
    /// starts at `value_at`, ends, resuming the scan the last piece left.
    fn member_end(
        &mut self,
        body: &str,
        start: usize,
        value_at: usize,
        name: &str,
        ns: &str,
    ) -> Element {
        let scan = match self.whole.as_mut() {
            Some(scan) if scan.start == start => scan,
            Some(_) | None => self.whole.insert(Scan {
                start,
                from: value_at,
                open: Vec::new(),
            }),
        };
        element_end(body, scan, name, ns)
    }

    /// Opens the object before the first member, or separates the next.
    fn separate(&self, fragment: &mut String) {
        fragment.push(if self.members == 0 { '{' } else { ',' });
    }
}

/// How member `name` of a call with `schema` can stream.
fn member(schema: Option<&Value>, name: &str) -> Member {
    let plan = NestedPlan::new(schema);
    let root = plan.root();
    let Some(branch) = plan.branches(&root).into_iter().next() else {
        return Member::Held;
    };
    let member = plan.member(&branch, name);
    // A schema that names no kind admits every kind, an array included.
    if plan.admits(&member, ValueKind::Array) {
        return Member::Held;
    }
    let only_string = plan.admits(&member, ValueKind::String)
        && [
            ValueKind::Integer,
            ValueKind::Number,
            ValueKind::Boolean,
            ValueKind::Null,
            ValueKind::Object,
        ]
        .into_iter()
        .all(|kind| !plan.admits(&member, kind));
    if only_string {
        Member::Text
    } else {
        Member::Whole
    }
}

/// Where member `name` ends, matching its open and close tags as the decoder
/// does, from where `scan` left off.
fn element_end(body: &str, scan: &mut Scan, name: &str, ns: &str) -> Element {
    while let Some(found) = body[scan.from..].find(ns) {
        let at = scan.from + found;
        let (tag, len) = match lex(&body[at + ns.len()..], ns) {
            Lexed::Tag { tag, len } => (tag, len),
            Lexed::Pending => return Element::Pending,
            Lexed::Text => return Element::Malformed,
        };
        scan.from = at + ns.len() + len;
        match tag {
            Tag::Open(child) if scan.open.len() + 1 < MAX_DEPTH && !child.trim().is_empty() => {
                scan.open.push(child.to_string());
            }
            Tag::Open(_) => return Element::Malformed,
            Tag::Close(close) => match scan.open.last() {
                Some(last) if last == close => {
                    scan.open.pop();
                }
                None if close == name => return Element::Closed(scan.from),
                Some(_) | None => return Element::Malformed,
            },
        }
    }
    // A namespace cut off mid-spelling is rescanned once it completes.
    scan.from = body.len() - max_partial_suffix(&body[scan.from..], &[ns]);
    Element::Pending
}

/// The tag that starts `after`, the text following a namespace. Nothing yet
/// after the namespace may still become a tag.
fn lex<'a>(after: &'a str, ns: &str) -> Lexed<'a> {
    if after.is_empty() {
        return Lexed::Pending;
    }
    lex_tag(after, ns, MAX_TAG_LEN)
}

/// Appends `key` and its colon as JSON.
fn push_key(fragment: &mut String, key: &str) {
    push_quoted(fragment, key);
    fragment.push(':');
}

fn push_quoted(fragment: &mut String, text: &str) {
    fragment.push_str(&serde_json::to_string(text).unwrap_or_else(|_| "\"\"".to_string()));
}

/// Appends `text` escaped as it reads inside a JSON string. Escaping is per
/// character, so pieces escaped apart join into the whole escaped at once.
fn push_escaped(fragment: &mut String, text: &str) {
    if text.is_empty() {
        return;
    }
    let quoted = serde_json::to_string(text).unwrap_or_default();
    if let Some(inner) = quoted
        .strip_prefix('"')
        .and_then(|quoted| quoted.strip_suffix('"'))
    {
        fragment.push_str(inner);
    }
}

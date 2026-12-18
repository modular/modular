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

//! The tool-call and reasoning surface definition.

pub use formatspec_wire::JsonWhitespace;
use formatspec_wire::TokenId;

use crate::envelope::{Envelope, EnvelopeError, derive_envelope};

mod json;
mod registry;
pub use json::{SpecJsonError, spec_from_json};
pub use registry::{RegisterError, SpecId, SpecStore};

/// A structural marker and how it is delivered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Marker {
    /// A decoded-text marker, e.g. `"<tool_call>"`.
    Text {
        text: String,
        /// The one token a tokenized prompt spells it with, when the document
        /// says. Only the prompt-tail scan reads it: the parser and the
        /// grammar still match the text.
        prompt_id: Option<TokenId>,
    },
    /// A token-id marker with its canonical text spelling.
    Id {
        id: TokenId,
        text: String,
        /// Whether the vocabulary marks the token `special`. A detokenizer
        /// drops a special token's text, so where the marker plays no
        /// structural role it is nothing; a non-special one decodes to its
        /// spelling there, so the parser re-spells it as that text.
        special: bool,
    },
}

impl Marker {
    /// Constructs a text marker.
    #[must_use]
    pub fn text(s: impl Into<String>) -> Self {
        Marker::Text {
            text: s.into(),
            prompt_id: None,
        }
    }

    /// Constructs a text marker a tokenized prompt spells as token `prompt_id`.
    #[must_use]
    pub fn text_with_prompt_id(s: impl Into<String>, prompt_id: u32) -> Self {
        Marker::Text {
            text: s.into(),
            prompt_id: Some(TokenId(prompt_id)),
        }
    }

    /// Constructs a token-id marker carrying its spelling, for a token the
    /// vocabulary marks `special`.
    #[must_use]
    pub fn id(id: u32, text: impl Into<String>) -> Self {
        Marker::Id {
            id: TokenId(id),
            text: text.into(),
            special: true,
        }
    }

    /// Constructs a token-id marker for a token the vocabulary does not mark
    /// `special`, whose text stands where the marker is not structural.
    #[must_use]
    pub fn plain_id(id: u32, text: impl Into<String>) -> Self {
        Marker::Id {
            id: TokenId(id),
            text: text.into(),
            special: false,
        }
    }

    /// Returns the text spelling for either variant.
    #[must_use]
    pub fn spelling(&self) -> &str {
        match self {
            Marker::Text { text, .. } | Marker::Id { text, .. } => text,
        }
    }

    /// Returns the token id, if this is an id-delivered marker.
    #[must_use]
    pub const fn token_id(&self) -> Option<TokenId> {
        match self {
            Marker::Text { .. } => None,
            Marker::Id { id, .. } => Some(*id),
        }
    }

    /// Returns the token id a tokenized prompt spells this marker with: an id
    /// marker's own, or a text marker's declared `prompt_id`.
    #[must_use]
    pub const fn prompt_id(&self) -> Option<TokenId> {
        match self {
            Marker::Text { prompt_id, .. } => *prompt_id,
            Marker::Id { id, .. } => Some(*id),
        }
    }

    /// Returns true when this marker matches the given special token id.
    #[must_use]
    pub fn matches_id(&self, id: TokenId) -> bool {
        self.token_id() == Some(id)
    }

    /// The `(id, spelling)` of an id marker whose token is not `special`,
    /// which is text wherever it is not structural.
    #[must_use]
    pub fn literal(&self) -> Option<(TokenId, &str)> {
        match self {
            Marker::Id {
                id,
                text,
                special: false,
            } => Some((*id, text)),
            Marker::Text { .. } | Marker::Id { .. } => None,
        }
    }
}

/// An outer section wrapping all of a turn's tool calls.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Section {
    pub begin: Marker,
    pub end: Marker,
}

/// The per-call structural shape, independent of marker delivery.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct CallShape {
    /// Per-call open marker (the trigger).
    pub begin: Marker,
    /// Per-call close marker.
    pub end: Marker,
    /// Outer section wrapping all calls, or `None` for a section-less model.
    pub section: Option<Section>,
    /// Name/args separator, or `None` when the layout needs none.
    pub sep: Option<Marker>,
    /// How the function name and args are framed.
    pub name_layout: NameLayout,
}

/// Delivery mode of the structural call-frame markers, selecting the parser core.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum Delivery {
    /// Decoded-text markers (text-incremental topology).
    Text {
        /// Markers stripped from emitted content, e.g. an EOS terminator.
        drop_markers: Vec<String>,
    },
    /// Token-id markers (id-span / section-batch topologies).
    Id {
        /// String-delimiter id wrapping bespoke string values.
        string_delim: Option<Marker>,
    },
}

/// Call-body framing: where the function name sits and how args are bracketed.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum NameLayout {
    /// Bare text name, then separator, then args to the call close.
    BareThenSep,
    /// A single JSON object is the whole call body: the `name_key` member
    /// holds the function name and the `args_key` member its arguments,
    /// `begin {"NAME_KEY":"fn","ARGS_KEY":{...}} end`. Requires
    /// [`ArgumentSyntax::Json`] arguments and text-delivered markers.
    JsonObject { name_key: String, args_key: String },
    /// Name and args wrapped by authored `prefix` / `open` / `close` literals.
    Prefixed {
        prefix: String,
        open: String,
        close: String,
    },
    /// Composed id between the call open and separator, then args to the close.
    IdThenSep {
        /// Literal stripped from the id's front to recover the name; empty for none.
        strip_prefix: String,
        /// Whether to strip a trailing `:<index>` suffix from the id.
        strip_index: bool,
    },
    /// A bare name after the call open, running to the first argument marker
    /// or the call close; requires [`ArgumentSyntax::GlmXml`] args.
    BareThenArgs,
    /// A namespace-XML section body whose `<invoke>` calls the walker extracts.
    XmlInvoke {
        ns: Marker,
        invoke_prefix: String,
        invoke_suffix: String,
        invoke_close: String,
        /// The whitespace the grammar admits after the section open and after
        /// each invoke. The chat template writes a fixed run there, and the
        /// parser reads any, so a spec states how many the model may write.
        seam_ws: u8,
    },
    /// `<function=NAME>…</function>` inside the call markers, framed by
    /// authored `open_prefix` / `open_suffix` / `close` literals and the
    /// version-1 implicit whitespace at each intra-call seam.
    FunctionTag {
        open_prefix: String,
        open_suffix: String,
        close: String,
    },
    /// A channelled turn: text naming a recipient after `header_prefix`,
    /// resolved by the call begin marker that follows it. The call begin is
    /// an id-delivered marker whose text never arrives (a `special` token),
    /// so the recipient names the call and the body runs to the call close:
    /// `HEADER_PREFIX NAME <begin> BODY <end>`, one channel per call.
    /// Requires [`ArgumentSyntax::NamespaceXml`] args and a `ns`-led body
    /// whose namespace is plain text.
    Channel {
        header_prefix: String,
        /// The id that re-opens an assistant message mid-generation, e.g.
        /// `<|start|>`: a forced grammar's message branch begins with it, and
        /// a generation that re-emits it resets to the header state rather
        /// than leaking the role word as content.
        message_start: Marker,
        /// The role word that follows `message_start`, e.g. `assistant`.
        message_role: String,
        ns: Marker,
        section_begin: String,
        section_end: String,
        invoke_prefix: String,
        invoke_suffix: String,
        invoke_close: String,
    },
    /// A JSON object between the call markers. The `name_key` member holds the
    /// function name, and the `args_key` member holds the arguments:
    /// `begin {"NAME_KEY":"fn","ARGS_KEY":{...}} end`. Requires
    /// [`ArgumentSyntax::Json`] arguments and id-delivered markers. The parser
    /// reads the whole object at the call's `end`. [`NameLayout::JsonObject`]
    /// is the same body delivered as decoded text.
    JsonFrame {
        name_key: String,
        args_key: String,
        /// Whether the model also writes the bare function name immediately
        /// before `begin`. The parser holds the name back from content and
        /// drops it at the call. A forced grammar requires the tool's name.
        echoes_name: bool,
        /// The id that starts each message after the turn's first. The
        /// generation prompt already ends with the first one. A forced grammar
        /// accepts it before the echoed name. The parser reads it as the end of
        /// the message before it.
        message_start: Option<Marker>,
        /// The id that opens the body of a text message. `begin` opens the
        /// body of a call. A forced grammar frames a `response_format` answer
        /// as `text_start JSON end`. The parser routes this id to nothing.
        text_start: Option<Marker>,
    },
    /// A DSML calls block: `call.begin`/`call.end` wrap several
    /// attribute-typed `invoke`s, each a name between the
    /// `invoke_prefix`/`invoke_suffix` literals, closed by `invoke_close`,
    /// with `param_prefix`…`param_close` framing each parameter (the
    /// `param_type` attribute saying whether its value is raw text or
    /// JSON); requires [`ArgumentSyntax::AttrParameters`] args. The
    /// whitespace the template writes at each seam is `seam_ws`, as
    /// [`NameLayout::XmlInvoke`] states its own.
    AttrInvoke {
        invoke_prefix: String,
        invoke_suffix: String,
        invoke_close: String,
        param_prefix: String,
        param_type: String,
        param_suffix: String,
        param_close: String,
        /// See [`NameLayout::XmlInvoke`]'s `seam_ws`.
        seam_ws: u8,
    },
    /// A Harmony turn as a checkpoint's `response_template` declares it: a
    /// run of messages, each opened by a header and closed by one of its
    /// region's closes, with the text between messages dropped. The
    /// reasoning channel's open is the reasoning message's header and
    /// `answer_open` the answer's; a call is a message of its own,
    /// `header_prefix NAME call.begin BODY`, whose body is
    /// `param_prefix KEY param_suffix VALUE param_close` parameters.
    /// Requires [`ArgumentSyntax::NamedParameters`] args and text delivery.
    Harmony {
        /// What every assistant message starts after, e.g.
        /// `<|start|>assistant`. A close that ends in it still closes when
        /// the output stops inside it, the way the reference reads a turn.
        message_start: String,
        header_prefix: String,
        reasoning_closes: Vec<String>,
        answer_open: String,
        answer_closes: Vec<String>,
        call_closes: Vec<String>,
        param_prefix: String,
        param_suffix: String,
        param_close: String,
    },
}

impl NameLayout {
    /// Whether the layout frames its name and args around a separator marker.
    #[must_use]
    pub fn uses_separator(&self) -> bool {
        matches!(self, NameLayout::BareThenSep | NameLayout::IdThenSep { .. })
    }

    /// The plain-string literals this layout locates with `.find()` to bound
    /// a value — as opposed to a `Marker` (already validated by
    /// [`RawSpec::markers`]) or a prefix a caller strips and so is
    /// legitimately optional-empty (`Prefixed.prefix`, `IdThenSep.
    /// strip_prefix`, documented "empty for none"). An empty one of these
    /// would make `.find("")` match instantly at position 0 and silently
    /// truncate real data instead of bounding it.
    fn boundary_literals(&self) -> Vec<&str> {
        match self {
            NameLayout::BareThenSep | NameLayout::IdThenSep { .. } | NameLayout::BareThenArgs => {
                Vec::new()
            }
            NameLayout::Prefixed { open, close, .. } => vec![open.as_str(), close.as_str()],
            NameLayout::JsonObject {
                name_key, args_key, ..
            }
            | NameLayout::JsonFrame {
                name_key, args_key, ..
            } => vec![name_key.as_str(), args_key.as_str()],
            NameLayout::XmlInvoke {
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                ..
            } => vec![
                invoke_prefix.as_str(),
                invoke_suffix.as_str(),
                invoke_close.as_str(),
            ],
            NameLayout::FunctionTag {
                open_prefix,
                open_suffix,
                close,
            } => vec![open_prefix.as_str(), open_suffix.as_str(), close.as_str()],
            NameLayout::Channel {
                header_prefix,
                message_role,
                section_begin,
                section_end,
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                ..
            } => vec![
                header_prefix.as_str(),
                message_role.as_str(),
                section_begin.as_str(),
                section_end.as_str(),
                invoke_prefix.as_str(),
                invoke_suffix.as_str(),
                invoke_close.as_str(),
            ],
            NameLayout::AttrInvoke {
                invoke_prefix,
                invoke_suffix,
                invoke_close,
                param_prefix,
                param_type,
                param_suffix,
                param_close,
                ..
            } => vec![
                invoke_prefix.as_str(),
                invoke_suffix.as_str(),
                invoke_close.as_str(),
                param_prefix.as_str(),
                param_type.as_str(),
                param_suffix.as_str(),
                param_close.as_str(),
            ],
            NameLayout::Harmony {
                message_start,
                header_prefix,
                reasoning_closes,
                answer_open,
                answer_closes,
                call_closes,
                param_prefix,
                param_suffix,
                param_close,
            } => [
                message_start,
                header_prefix,
                answer_open,
                param_prefix,
                param_suffix,
                param_close,
            ]
            .into_iter()
            .chain(reasoning_closes)
            .chain(answer_closes)
            .chain(call_closes)
            .map(String::as_str)
            .collect(),
        }
    }
}

/// The argument value-surface selector, parameter-free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArgumentSyntax {
    /// Standard JSON args.
    Json,
    /// `<parameter=k>v</parameter>` tag args.
    ParameterTags,
    /// Bare-key, token-delimited-string args; needs an id-delivered `string_delim`.
    KeyValue,
    /// Namespace-XML recursive element args; needs a [`NameLayout::XmlInvoke`].
    NamespaceXml,
    /// `begin(name) key-open K key-close value-open V value-close` pairs, the
    /// GLM XML surface; needs a [`NameLayout::BareThenArgs`] call frame. String
    /// values are bare between the value markers, every other type is JSON, so
    /// a value decodes JSON-first and is coerced back toward its schema.
    GlmXml,
    /// `<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>`
    /// attribute-typed args, the V4.1 DSML surface; needs a
    /// [`NameLayout::AttrInvoke`] calls block. A `string="true"` value is
    /// raw text and a `string="false"` one is JSON with the template's
    /// own separators, so a value decodes by its own attribute rather
    /// than against a schema plan.
    AttrParameters,
    /// `<tag name="K">`-framed raw text values, as Beam writes them; needs a
    /// [`NameLayout::Harmony`] message, which spells the tags. A value reads
    /// as the first type its parameter's schema declares that its text
    /// parses as, and as text otherwise.
    NamedParameters,
}

/// How the checkpoint's vocabulary spells the `glm_xml` argument markers
/// (`<arg_key>`, `</arg_key>`, `<arg_value>`, `</arg_value>`), which the
/// grammar backend resolves by their spelling rather than from this document.
///
/// This is the one place the token-versus-byte reasoning is written down;
/// [`crate::plan_constraints`] and the tests refer here. It is a fact about the
/// checkpoint and not about the surface, and it decides what a bare string
/// value's length bounds mean.
///
/// # One token each ([`Tokens`](Self::Tokens))
///
/// The backend builds the value as a counted run of content characters. The
/// maximum holds: it masks content past the bound and leaves the close open.
/// The minimum does not bite at all: a one-character value closes, the empty
/// one included. The keyword is inert rather than dangerous, and dropping an
/// inert keyword is not free: the front door reports every drop, and the
/// orchestrator refuses any request whose strict or named tool lost one. A
/// vocabulary of this kind (GLM-5.3) would start being refused requests it
/// serves today, over a bound no engine on that surface ever held, so planning
/// keeps the minimum. That the backend ignores it is its own gap to close, on
/// its own evidence.
///
/// # Ordinary bytes ([`Text`](Self::Text))
///
/// The backend builds the value as a run that must exclude the close's own
/// bytes while it counts, and a maximum above 87 exceeds the counted path's
/// automaton budget, so the backend refuses the whole request. Planning drops
/// such a maximum and reports it. A smaller maximum is kept and, as above,
/// masks content past the bound and leaves the close open.
///
/// The minimum is enforced, and enforcing it is a trap. The close is text the
/// value may legally begin, so a model that writes a short value and starts
/// the close has the byte completing it masked away, while the call's own end
/// marker stays open. Its only moves are to run on forever or to end the call
/// mid-value. It takes the second, and the turn comes back with empty
/// arguments while the engine records the grammar as satisfied. Planning drops
/// a positive minimum and reports it, which leaves the close always reachable.
///
/// # Either spelling
///
/// Beside a `pattern` or `format` the backend refuses the pair, whose lengths
/// each forbid the other's, so planning drops the bounds, reports them, and
/// the regex still holds. Bounds are read as the backend reads them, so `2.0`
/// is 2.
///
/// Both halves are measured against the real backend, in
/// `tests/glm5_3_grammar.rs` and `tests/laguna_grammar.rs`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ArgumentMarkers {
    /// One token each, as the `glm5` vocabulary spells them.
    #[default]
    Tokens,
    /// Ordinary bytes, as a vocabulary that never added them spells them.
    Text,
}

/// Which family's `glm_xml` the template writes. The pair framing is the same;
/// the marker spellings, how a value is typed, and the grammar backend's style
/// name differ, and the backend knows only these two.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum GlmXmlDialect {
    /// `<arg_key>`/`<arg_value>`; a value decodes JSON-first, as
    /// `glm5_1_modulev3/tool_parser.py` reads it.
    #[default]
    Glm,
    /// `<arg_key:opensource>`/`<arg_value:opensource>`; a value is typed by
    /// its parameter's schema and stays text without one, as MAX Serve's
    /// `hy_v4` parser reads it. It also sets Hy4's framing: the
    /// id-span walker drops text outside a call once a section or call opens.
    HyV4,
}

impl GlmXmlDialect {
    /// The key-open, key-close, value-open and value-close spellings.
    #[must_use]
    pub fn tags(self) -> [&'static str; 4] {
        match self {
            GlmXmlDialect::Glm => ["<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"],
            GlmXmlDialect::HyV4 => [
                "<arg_key:opensource>",
                "</arg_key:opensource>",
                "<arg_value:opensource>",
                "</arg_value:opensource>",
            ],
        }
    }
}

/// What a chat template writes between a `parameter_tags` value and the tags
/// around it, which the parser takes back off.
///
/// Under [`ValueSeam::OneWhitespace`] the grammar admits one whitespace
/// character at each end of a value. Under [`ValueSeam::Empty`] it admits none
/// around a bounded string (a pattern, format, length or literal), which would
/// otherwise read the whitespace in, but still one around any other value: an
/// unbounded string keeps one the model wrote there, and a typed value no form
/// reads raw reads as the one-whitespace seam would.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ValueSeam {
    /// One whitespace character at each end (Qwen 3.5's `\n`).
    #[default]
    OneWhitespace,
    /// Nothing: every byte between the tags is the value's.
    Empty,
}

/// The order a chat template writes a call's JSON argument keys in, which the
/// grammar has to state: it emits an object's properties in schema order.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum JsonKeyOrder {
    /// The order the tool's schema declares its properties in.
    #[default]
    Declared,
    /// Sorted at every depth, as `json.dumps(sort_keys=True)` writes them.
    ///
    /// Only declared keys sort: the backend still places a key an open object
    /// admits through `additionalProperties` after every declared one, so a
    /// call that interleaves one among them is refused until the backend sorts
    /// the whole key set.
    Sorted,
}

/// What a chat template does with reasoning when the request leaves it unspecified.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningDefault {
    /// Reasons by default.
    On,
    /// Does not reason by default.
    Off,
    /// Decides per turn (adaptive).
    Adaptive,
}

/// What the template does with the reasoning-open marker when reasoning is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptStart {
    /// Pre-supplies the open marker, so generation begins inside the block.
    PrefilledWhenOn,
    /// The model emits its own open marker, so generation begins outside it.
    ModelEmitsOpen,
    /// The model decides per turn whether to open a reasoning block.
    ModelDecides,
}

/// The reasoning channel delimiters and the template's reasoning behavior.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct ReasoningDef {
    pub open: Marker,
    pub close: Marker,
    /// Header stripped after the reasoning-open marker.
    pub strip_prefix: String,
    /// Trailer the template writes before the close marker; empty for none.
    /// The template writes it again around reasoning a client replays, so the
    /// parser strips it, but only where the close marker follows: a region
    /// that ends any other way keeps the model's text whole. The grammar's
    /// region text already admits it.
    pub strip_suffix: String,
    /// Literal the template writes after the close marker; empty for none. A
    /// grammar that has to state the reasoning exit itself must state these
    /// bytes too, or it forbids what the model was trained to emit.
    pub close_suffix: String,
    /// The template writes [`Self::close_suffix`] on some turns and not
    /// others (Nemotron writes `</think>\n` before a call, `</think>` before
    /// an answer), so the grammar admits it without requiring it. The parser
    /// already takes the suffix only where it is written.
    pub close_suffix_optional: bool,
    pub default: ReasoningDefault,
    pub prompt_start: PromptStart,
    /// Whether a tool-call boundary marker inside the reasoning channel ends
    /// the channel (vLLM's tolerant read) or stays reasoning text (the
    /// reference's, and DeepSeek-V4.1's: a quoted `\n\n<｜DSML｜ calls>` in a
    /// thought is still a thought). Only `false` changes behavior; the
    /// default keeps existing documents' exit set.
    pub exit_on_call_markers: bool,
}

/// The raw, unvalidated definition. Only the builder constructs one, and only
/// [`FormatSpecBuilder::build`] turns it into a validated [`FormatSpec`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RawSpec {
    pub(crate) call: CallShape,
    pub(crate) delivery: Delivery,
    /// The reasoning channel, or `None` for a non-reasoning model.
    pub(crate) reasoning: Option<ReasoningDef>,
    pub(crate) argument_syntax: ArgumentSyntax,
    pub(crate) argument_markers: ArgumentMarkers,
    pub(crate) glm_xml_dialect: GlmXmlDialect,
    /// The token ids of the dialect's key-open, key-close, value-open and
    /// value-close tags, for a vocabulary that adds them.
    pub(crate) glm_xml_marker_ids: Option<[TokenId; 4]>,
    pub(crate) value_seam: ValueSeam,
    /// Whether the template renders a `parameter_tags` value with Python's
    /// `str()` (`| string`), so a call's history shows `None`, `True` and
    /// `False` for `null`, `true` and `false`. Unstated, a `parameter_tags`
    /// spec takes them, as every one did before the field existed, so a
    /// document written then keeps its id and its grammar.
    pub(crate) python_literal_values: Option<bool>,
    /// Stop markers after a section-less id-marker call run.
    pub(crate) terminators: Vec<Marker>,
    pub(crate) json_whitespace: JsonWhitespace,
    /// Whether a request that declares no tools still reads calls.
    pub(crate) parses_calls_without_tools: bool,
    /// Whether a section begin written without its namespace still opens the
    /// section when a namespaced invoke head follows it.
    pub(crate) parses_section_opener_without_namespace: bool,
    /// The order the template writes JSON argument keys in.
    pub(crate) json_key_order: JsonKeyOrder,
    /// Strings the model must not write in content beside its calls when the
    /// request declares tools.
    pub(crate) content_in_tool_turn_excludes: Vec<String>,
}

impl RawSpec {
    /// The structural call-frame markers: the per-call open/close, the optional
    /// section pair, and the optional separator. A layout-embedded marker such as
    /// an [`NameLayout::XmlInvoke`] namespace is not one: [`markers`](Self::markers)
    /// adds it.
    pub(crate) fn frame_markers(&self) -> impl Iterator<Item = &Marker> {
        let (message_start, text_start) = match &self.call.name_layout {
            NameLayout::Channel { message_start, .. } => (Some(message_start), None),
            NameLayout::JsonFrame {
                message_start,
                text_start,
                ..
            } => (message_start.as_ref(), text_start.as_ref()),
            _ => (None, None),
        };
        [&self.call.begin, &self.call.end]
            .into_iter()
            .chain(self.call.section.iter().flat_map(|s| [&s.begin, &s.end]))
            .chain(self.call.sep.as_ref())
            .chain(message_start)
            .chain(text_start)
    }

    /// Every marker needing a nonempty spelling: the frame markers plus the
    /// reasoning delimiters, the string delimiter, the layout's namespace, and
    /// any terminators.
    pub(crate) fn markers(&self) -> impl Iterator<Item = &Marker> {
        let string_delim = match &self.delivery {
            Delivery::Id { string_delim } => string_delim.as_ref(),
            Delivery::Text { .. } => None,
        };
        self.frame_markers()
            .chain(self.reasoning.iter().flat_map(|r| [&r.open, &r.close]))
            .chain(string_delim)
            .chain(self.namespace())
            .chain(self.terminators.iter())
    }

    /// The namespace marker an [`NameLayout::XmlInvoke`] or
    /// [`NameLayout::Channel`] layout leads its tags with.
    pub(crate) fn namespace(&self) -> Option<&Marker> {
        match &self.call.name_layout {
            NameLayout::XmlInvoke { ns, .. } | NameLayout::Channel { ns, .. } => Some(ns),
            _ => None,
        }
    }
}

/// A required spec field the builder was not given.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum MissingField {
    #[error("call")]
    Call,
    #[error("delivery")]
    Delivery,
    #[error("argument_syntax")]
    ArgumentSyntax,
}

/// A failure building a validated [`FormatSpec`]: an intrinsic self-consistency
/// violation, or (via [`Topology`](SpecError::Topology)) a topology
/// inconsistency from envelope derivation. Every variant carries structural
/// field context only, never a model identity.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum SpecError {
    #[error("missing required field: {0}")]
    Incomplete(MissingField),
    #[error("a BareThenSep or IdThenSep name layout requires a separator marker")]
    MissingSep,
    #[error("a structural marker or name-layout boundary literal has an empty text spelling")]
    EmptyMarkerSpelling,
    #[error(
        "the KeyValue arg syntax requires id-delivered markers with a string \
         delimiter, but the spec's delivery does not provide one"
    )]
    KeyValueRequiresStringDelim,
    #[error("an id-delivered reasoning close cannot carry a text suffix")]
    IdReasoningCloseSuffix,
    #[error("close_suffix_optional needs a non-empty close_suffix to make optional")]
    OptionalEmptyCloseSuffix,
    #[error(
        "content_in_tool_turn_excludes entry {0:?} occurs inside one of the \
         spec's own markers"
    )]
    ExcludesOwnMarker(String),
    #[error(
        "content_in_tool_turn_excludes needs calls that open on text outside a \
         channel envelope"
    )]
    ContentExcludesWithoutTextOpener,
    #[error("a value seam other than the default needs parameter_tags arguments")]
    ValueSeamWithoutParameterTags,
    #[error("python_literal_values applies only to parameter_tags arguments")]
    PythonLiteralValuesWithoutParameterTags,
    #[error("argument markers other than the default needs glm_xml arguments")]
    ArgumentMarkersWithoutGlmXml,
    #[error("a glm_xml dialect other than the default needs glm_xml arguments")]
    GlmXmlDialectWithoutGlmXml,
    #[error("glm_xml marker ids need glm_xml arguments whose tags are tokens")]
    GlmXmlMarkerIdsWithoutTokenTags,
    #[error(
        "a reasoning marker declares a prompt_id its partner lacks; the prompt-tail \
         scan reads the pair's ids together, so declare both or neither"
    )]
    OneSidedReasoningPromptId,
    #[error(
        "the argument syntax and name layout make conflicting claims about the \
         call body (namespace_xml and an XmlInvoke layout each require the other; \
         a json_object or json_frame body requires json args; an XmlInvoke namespace spelling \
         must be non-empty; glm_xml args and a BareThenArgs layout each require \
         the other)"
    )]
    ArgumentSyntaxLayoutMismatch,
    #[error(transparent)]
    Topology(#[from] EnvelopeError),
}

/// A validated spec consumed by parser and grammar generation. Only
/// [`FormatSpecBuilder::build`] constructs one.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormatSpec {
    spec: RawSpec,
    /// The tool-call framing derived once at build time.
    envelope: Envelope,
}

impl FormatSpec {
    /// Starts a builder.
    #[must_use]
    pub fn builder() -> FormatSpecBuilder {
        FormatSpecBuilder::new()
    }

    /// Returns the derived tool-call framing consumed by the fold and the parser.
    #[must_use]
    pub fn envelope(&self) -> &Envelope {
        &self.envelope
    }

    /// Every marker of the spec: the frame markers, the reasoning delimiters,
    /// the string delimiter, the namespace, and the terminators. The parser
    /// derives its marker-id set from this single enumeration.
    pub(crate) fn markers(&self) -> impl Iterator<Item = &Marker> {
        self.spec.markers()
    }

    /// The namespace marker every tag of a `namespace_xml` value is led by,
    /// and `None` for any other argument syntax: the builder pairs the syntax
    /// with the layout that carries the namespace.
    pub(crate) fn namespace(&self) -> Option<&Marker> {
        self.spec.namespace()
    }

    /// Returns the per-call open marker.
    #[must_use]
    pub fn call_begin(&self) -> &Marker {
        &self.spec.call.begin
    }

    /// Returns the per-call close marker.
    #[must_use]
    pub fn call_end(&self) -> &Marker {
        &self.spec.call.end
    }

    /// Returns the marker delivery mode.
    #[must_use]
    pub fn delivery(&self) -> &Delivery {
        &self.spec.delivery
    }

    /// Returns the reasoning channel, or `None` for a non-reasoning model.
    #[must_use]
    pub fn reasoning(&self) -> Option<&ReasoningDef> {
        self.spec.reasoning.as_ref()
    }

    /// Returns the authored argument syntax.
    #[must_use]
    pub fn argument_syntax(&self) -> ArgumentSyntax {
        self.spec.argument_syntax
    }

    /// Returns how the vocabulary spells the `glm_xml` argument markers.
    #[must_use]
    pub fn argument_markers(&self) -> ArgumentMarkers {
        self.spec.argument_markers
    }

    /// Returns which family's `glm_xml` the template writes.
    #[must_use]
    pub fn glm_xml_dialect(&self) -> GlmXmlDialect {
        self.spec.glm_xml_dialect
    }

    /// Returns the token ids of the `glm_xml` tags, in
    /// [`GlmXmlDialect::tags`] order, when the spec declares them.
    #[must_use]
    pub fn glm_xml_marker_ids(&self) -> Option<[TokenId; 4]> {
        self.spec.glm_xml_marker_ids
    }

    /// Returns what the template writes around a `parameter_tags` value.
    #[must_use]
    pub fn value_seam(&self) -> ValueSeam {
        self.spec.value_seam
    }

    /// Returns whether the template renders a `parameter_tags` value with
    /// Python's `str()`, so the model may write `None`, `True` or `False`:
    /// what the document states, else true for `parameter_tags` arguments.
    #[must_use]
    pub fn python_literal_values(&self) -> bool {
        self.spec
            .python_literal_values
            .unwrap_or(self.spec.argument_syntax == ArgumentSyntax::ParameterTags)
    }

    /// Returns the per-turn stop markers, empty when the model has none.
    #[must_use]
    pub fn terminators(&self) -> &[Marker] {
        &self.spec.terminators
    }

    /// Returns the inter-token JSON whitespace policy.
    #[must_use]
    pub fn json_whitespace(&self) -> JsonWhitespace {
        self.spec.json_whitespace
    }

    /// Whether a request that declares no tools still reads the calls the
    /// model writes, for a model whose conversation history alone can name
    /// the tools a turn calls. Their arguments read as an undeclared tool's
    /// do. `tool_choice: "none"` or a `response_format` still reads none, and
    /// no grammar holds such a call.
    #[must_use]
    pub fn parses_calls_without_tools(&self) -> bool {
        self.spec.parses_calls_without_tools
    }

    /// Whether a section-batch parser reads a section begin written without
    /// its namespace as the section's opener, when a namespaced invoke head
    /// follows it, for a checkpoint that drops the opener's namespace alone.
    /// Only the parser reads this: no grammar admits the bare opener, and
    /// without it the bare opener is the text it spells.
    #[must_use]
    pub fn parses_section_opener_without_namespace(&self) -> bool {
        self.spec.parses_section_opener_without_namespace
    }

    /// Returns the order the template writes JSON argument keys in.
    #[must_use]
    pub fn json_key_order(&self) -> JsonKeyOrder {
        self.spec.json_key_order
    }

    /// Returns the strings the model may not write in the content of a turn
    /// whose request declares tools: the text before its calls block and,
    /// where the format reads on, after it. Reasoning, the calls block itself
    /// and a response schema's JSON are not that content, so they may hold
    /// any of these. A model lists here, for example, another model's
    /// tool-call markers it carries in its training distribution: no marker
    /// of this document opens such an envelope, so it would reach the parser
    /// as content. Empty for a model with none, and for any model whose calls
    /// open on a token or in a channel, since its grammar cannot hold them.
    #[must_use]
    pub fn content_in_tool_turn_excludes(&self) -> &[String] {
        &self.spec.content_in_tool_turn_excludes
    }

    /// Whether the parser drops the calls a model replays after it closes its
    /// reasoning a second time (AGENT-923). A model asked to repeat calls
    /// from its history can quote the turn it is about to write inside its
    /// reasoning, the close included; that close ends the reasoning, the
    /// quote is served as the calls, and the model then closes again and
    /// makes the same calls a second time. Once the reasoning close shows up
    /// again after a call, a later call identical to one the response already
    /// made (the same name, the same arguments as JSON values) is dropped.
    ///
    /// Derived from the surface, not stated by the document: it holds for any
    /// spec whose reasoning close can stray into the answer after a call. It
    /// does not on a channel or Harmony turn, whose reasoning close ends
    /// every message, calls included, or where the close is also a call frame
    /// marker (Inkling's `<|end_message|>` ends each call), since every call's
    /// own marker would read as a second close there.
    #[must_use]
    pub fn drops_replayed_calls(&self) -> bool {
        let Some(reasoning) = &self.spec.reasoning else {
            return false;
        };
        !matches!(self.envelope, Envelope::Channel(_) | Envelope::Harmony(_))
            && !self
                .spec
                .frame_markers()
                .any(|marker| marker.spelling() == reasoning.close.spelling())
    }

    /// Returns the call-body framing.
    #[must_use]
    pub fn name_layout(&self) -> &NameLayout {
        &self.spec.call.name_layout
    }

    /// Returns true iff markers are delivered as token ids.
    #[must_use]
    pub fn uses_id_markers(&self) -> bool {
        matches!(self.spec.delivery, Delivery::Id { .. })
    }

    /// Returns the outer-section open marker, or `None`.
    #[must_use]
    pub fn section_begin(&self) -> Option<&Marker> {
        self.spec.call.section.as_ref().map(|s| &s.begin)
    }

    /// Returns the outer-section close marker, or `None`.
    #[must_use]
    pub fn section_end(&self) -> Option<&Marker> {
        self.spec.call.section.as_ref().map(|s| &s.end)
    }

    /// Returns the name/args separator marker, or `None`.
    #[must_use]
    pub fn sep(&self) -> Option<&Marker> {
        self.spec.call.sep.as_ref()
    }

    /// Returns the string-delimiter marker, or `None` for a text-marker model.
    #[must_use]
    pub fn string_delim(&self) -> Option<&Marker> {
        match &self.spec.delivery {
            Delivery::Id { string_delim } => string_delim.as_ref(),
            Delivery::Text { .. } => None,
        }
    }
}

/// Builder for [`FormatSpec`]. Required fields are `Option` until
/// [`build`](FormatSpecBuilder::build) validates them.
#[derive(Debug, Clone, Default)]
pub struct FormatSpecBuilder {
    call: Option<CallShape>,
    delivery: Option<Delivery>,
    reasoning: Option<ReasoningDef>,
    argument_syntax: Option<ArgumentSyntax>,
    argument_markers: ArgumentMarkers,
    glm_xml_dialect: GlmXmlDialect,
    glm_xml_marker_ids: Option<[TokenId; 4]>,
    value_seam: ValueSeam,
    python_literal_values: Option<bool>,
    terminators: Vec<Marker>,
    json_whitespace: JsonWhitespace,
    parses_calls_without_tools: bool,
    parses_section_opener_without_namespace: bool,
    json_key_order: JsonKeyOrder,
    content_in_tool_turn_excludes: Vec<String>,
}

impl FormatSpecBuilder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn call(mut self, call: CallShape) -> Self {
        self.call = Some(call);
        self
    }

    #[must_use]
    pub fn delivery(mut self, delivery: Delivery) -> Self {
        self.delivery = Some(delivery);
        self
    }

    /// Sets the reasoning channel. Omit it for a model that does not reason.
    #[must_use]
    pub fn reasoning(mut self, reasoning: ReasoningDef) -> Self {
        self.reasoning = Some(reasoning);
        self
    }

    #[must_use]
    pub fn argument_syntax(mut self, argument_syntax: ArgumentSyntax) -> Self {
        self.argument_syntax = Some(argument_syntax);
        self
    }

    /// Sets how the vocabulary spells the `glm_xml` argument markers (default
    /// [`ArgumentMarkers::Tokens`]).
    #[must_use]
    pub fn argument_markers(mut self, argument_markers: ArgumentMarkers) -> Self {
        self.argument_markers = argument_markers;
        self
    }

    /// Sets which family's `glm_xml` the template writes (default
    /// [`GlmXmlDialect::Glm`]).
    #[must_use]
    pub fn glm_xml_dialect(mut self, glm_xml_dialect: GlmXmlDialect) -> Self {
        self.glm_xml_dialect = glm_xml_dialect;
        self
    }

    /// Sets the token ids of the `glm_xml` tags, in [`GlmXmlDialect::tags`]
    /// order (default none).
    #[must_use]
    pub fn glm_xml_marker_ids(mut self, ids: Option<[TokenId; 4]>) -> Self {
        self.glm_xml_marker_ids = ids;
        self
    }

    /// Sets what the template writes around a `parameter_tags` value (default
    /// [`ValueSeam::OneWhitespace`]).
    #[must_use]
    pub fn value_seam(mut self, value_seam: ValueSeam) -> Self {
        self.value_seam = value_seam;
        self
    }

    /// States whether the template renders a `parameter_tags` value with
    /// Python's `str()`; unstated, a `parameter_tags` spec takes the literals.
    #[must_use]
    pub fn python_literal_values(mut self, python_literal_values: Option<bool>) -> Self {
        self.python_literal_values = python_literal_values;
        self
    }

    /// Sets the per-turn stop markers permitted after a run of tool calls.
    #[must_use]
    pub fn terminators(mut self, terminators: Vec<Marker>) -> Self {
        self.terminators = terminators;
        self
    }

    /// Sets the JSON whitespace convention (default [`JsonWhitespace::Compact`]).
    #[must_use]
    pub fn json_whitespace(mut self, json_whitespace: JsonWhitespace) -> Self {
        self.json_whitespace = json_whitespace;
        self
    }

    /// Sets whether a request that declares no tools still reads calls
    /// (default `false`); see [`FormatSpec::parses_calls_without_tools`].
    #[must_use]
    pub fn parses_calls_without_tools(mut self, parses: bool) -> Self {
        self.parses_calls_without_tools = parses;
        self
    }

    /// Sets whether a section begin without its namespace can open the
    /// section (default `false`); see
    /// [`FormatSpec::parses_section_opener_without_namespace`].
    #[must_use]
    pub fn parses_section_opener_without_namespace(mut self, parses: bool) -> Self {
        self.parses_section_opener_without_namespace = parses;
        self
    }

    /// Sets the JSON argument key order (default [`JsonKeyOrder::Declared`]).
    #[must_use]
    pub fn json_key_order(mut self, json_key_order: JsonKeyOrder) -> Self {
        self.json_key_order = json_key_order;
        self
    }

    /// Sets the strings forbidden in a tool turn's content; see
    /// [`FormatSpec::content_in_tool_turn_excludes`].
    #[must_use]
    pub fn content_in_tool_turn_excludes(mut self, excludes: Vec<String>) -> Self {
        self.content_in_tool_turn_excludes = excludes;
        self
    }

    /// Validates a spec and produces a [`FormatSpec`] carrying its derived
    /// envelope. Intrinsic self-consistency is checked here; the delivery and
    /// topology consistency is checked by envelope derivation.
    ///
    /// # Errors
    ///
    /// Returns a [`SpecError`] for a missing field, an absent layout separator, an
    /// empty marker spelling, a content exclude inside one of the spec's own
    /// markers or on calls that do not open on text, an argument syntax the
    /// name layout cannot express,
    /// or (via [`SpecError::Topology`]) a delivery/topology inconsistency.
    pub fn build(self) -> Result<FormatSpec, SpecError> {
        fn req<T>(value: Option<T>, field: MissingField) -> Result<T, SpecError> {
            value.ok_or(SpecError::Incomplete(field))
        }
        let spec = RawSpec {
            call: req(self.call, MissingField::Call)?,
            delivery: req(self.delivery, MissingField::Delivery)?,
            argument_syntax: req(self.argument_syntax, MissingField::ArgumentSyntax)?,
            argument_markers: self.argument_markers,
            glm_xml_dialect: self.glm_xml_dialect,
            glm_xml_marker_ids: self.glm_xml_marker_ids,
            value_seam: self.value_seam,
            python_literal_values: self.python_literal_values,
            reasoning: self.reasoning,
            terminators: self.terminators,
            json_whitespace: self.json_whitespace,
            parses_calls_without_tools: self.parses_calls_without_tools,
            parses_section_opener_without_namespace: self.parses_section_opener_without_namespace,
            json_key_order: self.json_key_order,
            content_in_tool_turn_excludes: self.content_in_tool_turn_excludes,
        };
        let layout = &spec.call.name_layout;

        // Envelope derivation checks the other direction: a separator on a
        // layout that frames without one is unused.
        if layout.uses_separator() && spec.call.sep.is_none() {
            return Err(SpecError::MissingSep);
        }

        if spec.markers().any(|marker| marker.spelling().is_empty())
            || spec
                .content_in_tool_turn_excludes
                .iter()
                .any(String::is_empty)
        {
            return Err(SpecError::EmptyMarkerSpelling);
        }
        // Content runs up to the calls opener, so an exclude inside one of the
        // document's own markers would keep the model from ever writing it.
        for exclude in &spec.content_in_tool_turn_excludes {
            let in_own_marker = |marker: &Marker| marker.spelling().contains(exclude.as_str());
            if spec.markers().any(in_own_marker) {
                return Err(SpecError::ExcludesOwnMarker(exclude.clone()));
            }
        }
        if layout.boundary_literals().iter().any(|s| s.is_empty()) {
            return Err(SpecError::EmptyMarkerSpelling);
        }
        if matches!(
            &spec.reasoning,
            Some(reasoning)
                if reasoning.close.token_id().is_some() && !reasoning.close_suffix.is_empty()
        ) {
            return Err(SpecError::IdReasoningCloseSuffix);
        }
        // The flag only relaxes a suffix; with none it is inert, which more
        // likely means the document forgot the suffix than meant nothing.
        if matches!(
            &spec.reasoning,
            Some(reasoning) if reasoning.close_suffix_optional && reasoning.close_suffix.is_empty()
        ) {
            return Err(SpecError::OptionalEmptyCloseSuffix);
        }
        // An id marker's id also delivers it, so an id/text pair stays legal
        // (and inert to the scan); a text marker's prompt_id serves only the scan.
        if let Some(ReasoningDef { open, close, .. }) = &spec.reasoning {
            let declared = |m: &Marker| m.token_id().is_none() && m.prompt_id().is_some();
            if (declared(open) || declared(close))
                && (open.prompt_id().is_none() || close.prompt_id().is_none())
            {
                return Err(SpecError::OneSidedReasoningPromptId);
            }
        }
        if spec.value_seam != ValueSeam::default()
            && spec.argument_syntax != ArgumentSyntax::ParameterTags
        {
            return Err(SpecError::ValueSeamWithoutParameterTags);
        }
        if spec.python_literal_values.is_some()
            && spec.argument_syntax != ArgumentSyntax::ParameterTags
        {
            return Err(SpecError::PythonLiteralValuesWithoutParameterTags);
        }
        // Only `glm_xml` has argument markers of its own: every other syntax
        // spells its boundaries in the name layout, where a marker already
        // says whether a token delivers it.
        if spec.argument_markers != ArgumentMarkers::default()
            && spec.argument_syntax != ArgumentSyntax::GlmXml
        {
            return Err(SpecError::ArgumentMarkersWithoutGlmXml);
        }
        if spec.glm_xml_dialect != GlmXmlDialect::default()
            && spec.argument_syntax != ArgumentSyntax::GlmXml
        {
            return Err(SpecError::GlmXmlDialectWithoutGlmXml);
        }
        // Ids name tags a token delivers, so text-spelled tags take none.
        if spec.glm_xml_marker_ids.is_some()
            && (spec.argument_syntax != ArgumentSyntax::GlmXml
                || spec.argument_markers != ArgumentMarkers::Tokens)
        {
            return Err(SpecError::GlmXmlMarkerIdsWithoutTokenTags);
        }

        // Reject only argument-syntax / name-layout pairs that make conflicting
        // claims about the call body; anything else is permitted, so a new model
        // reusing the axes stays data-only.
        let is_ns_xml = matches!(spec.argument_syntax, ArgumentSyntax::NamespaceXml);
        let is_xml_invoke = matches!(layout, NameLayout::XmlInvoke { .. });
        let is_channel = matches!(layout, NameLayout::Channel { .. });

        // namespace_xml requires an XmlInvoke or Channel layout, and each of
        // those layouts requires it: both frame a namespace-led XML body.
        if is_ns_xml != (is_xml_invoke || is_channel) {
            return Err(SpecError::ArgumentSyntaxLayoutMismatch);
        }
        // A channel's message_start is spelled only by its token: the id
        // delivery contract would leave a text-only one undetectable.
        if let NameLayout::Channel { message_start, .. } = layout
            && message_start.token_id().is_none()
        {
            return Err(SpecError::Topology(
                EnvelopeError::FrameMarkerDeliveryMismatch,
            ));
        }
        // glm_xml args and a BareThenArgs layout each require the other: the
        // layout ends the name at the argument syntax's own first marker, and
        // that syntax's pair framing has no other layout that frames a name
        // without one.
        let is_glm_xml = matches!(spec.argument_syntax, ArgumentSyntax::GlmXml);
        let is_bare_then_args = matches!(layout, NameLayout::BareThenArgs);
        if is_glm_xml != is_bare_then_args {
            return Err(SpecError::ArgumentSyntaxLayoutMismatch);
        }
        // attr_parameters args and an AttrInvoke layout each require the
        // other: the layout frames each parameter with the literals the
        // decoder reads its `string=` attribute between, and that syntax
        // has no other layout that wraps calls in a calls block.
        let is_attr_parameters = matches!(spec.argument_syntax, ArgumentSyntax::AttrParameters);
        let is_attr_invoke = matches!(layout, NameLayout::AttrInvoke { .. });
        if is_attr_parameters != is_attr_invoke {
            return Err(SpecError::ArgumentSyntaxLayoutMismatch);
        }
        if matches!(
            layout,
            NameLayout::JsonObject { .. } | NameLayout::JsonFrame { .. }
        ) && !matches!(spec.argument_syntax, ArgumentSyntax::Json)
        {
            return Err(SpecError::ArgumentSyntaxLayoutMismatch);
        }
        // named_parameters args and a Harmony layout each require the other:
        // the layout spells the parameter tags, and a region close list must
        // name at least one close or the region could never end.
        let is_named_parameters = matches!(spec.argument_syntax, ArgumentSyntax::NamedParameters);
        if is_named_parameters != matches!(layout, NameLayout::Harmony { .. }) {
            return Err(SpecError::ArgumentSyntaxLayoutMismatch);
        }
        if let NameLayout::Harmony {
            reasoning_closes,
            answer_closes,
            call_closes,
            ..
        } = layout
            && [reasoning_closes, answer_closes, call_closes]
                .iter()
                .any(|closes| closes.is_empty())
        {
            return Err(SpecError::EmptyMarkerSpelling);
        }

        // KeyValue brackets string values with an id-delivered delimiter.
        if matches!(spec.argument_syntax, ArgumentSyntax::KeyValue) {
            let has_id_delim = matches!(
                &spec.delivery,
                Delivery::Id {
                    string_delim: Some(marker),
                } if marker.token_id().is_some()
            );
            if !has_id_delim {
                return Err(SpecError::KeyValueRequiresStringDelim);
            }
        }

        // Envelope derivation is the topology authority; it also yields the
        // framing cached on the spec.
        let envelope = derive_envelope(&spec)?;
        if !spec.content_in_tool_turn_excludes.is_empty() && !opens_calls_on_text(&envelope) {
            return Err(SpecError::ContentExcludesWithoutTextOpener);
        }
        Ok(FormatSpec { spec, envelope })
    }
}

/// Whether content runs as matched text up to a text calls opener, so the
/// grammar can exclude strings from it. A token opener gates the grammar on
/// its token and a token trigger holds no string excludes, a channel turn's
/// free text runs on into its reasoning messages, and a Harmony turn's
/// grammar spells every message whole, its answer text holding none of the
/// answer's closes.
fn opens_calls_on_text(envelope: &Envelope) -> bool {
    match envelope {
        Envelope::TextIncremental(_) => true,
        Envelope::SectionBatch(batch) => !batch.ns_special,
        Envelope::IdSpan(_) | Envelope::Channel(_) | Envelope::Harmony(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use formatspec_wire::TokenId;

    use super::*;

    fn reasoning() -> ReasoningDef {
        ReasoningDef {
            open: Marker::text("<think>"),
            close: Marker::text("</think>"),
            strip_prefix: String::new(),
            strip_suffix: String::new(),
            close_suffix: String::new(),
            close_suffix_optional: false,
            default: ReasoningDefault::Off,
            prompt_start: PromptStart::PrefilledWhenOn,
            exit_on_call_markers: true,
        }
    }

    fn text_call(name_layout: NameLayout, sep: Option<Marker>) -> CallShape {
        CallShape {
            begin: Marker::text("<tool_call>"),
            end: Marker::text("</tool_call>"),
            section: None,
            sep,
            name_layout,
        }
    }

    /// A text-delivered JSON object call, the Qwen3-VL shape: the name and
    /// arguments as the object's own members.
    fn json_object_layout() -> NameLayout {
        NameLayout::JsonObject {
            name_key: "name".to_string(),
            args_key: "arguments".to_string(),
        }
    }

    fn text_delivery() -> Delivery {
        Delivery::Text {
            drop_markers: Vec::new(),
        }
    }

    fn id_delivery() -> Delivery {
        Delivery::Id { string_delim: None }
    }

    fn prefixed_id_call() -> CallShape {
        CallShape {
            begin: Marker::id(48, "<call>"),
            end: Marker::id(49, "<call_end>"),
            section: None,
            sep: None,
            name_layout: NameLayout::Prefixed {
                prefix: "call:".to_string(),
                open: "{".to_string(),
                close: "}".to_string(),
            },
        }
    }

    fn xml_invoke_call(ns_text: &str) -> CallShape {
        CallShape {
            begin: Marker::id(100, "<tool_call>"),
            end: Marker::id(101, "</tool_call>"),
            section: None,
            sep: None,
            name_layout: NameLayout::XmlInvoke {
                ns: Marker::id(200_058, ns_text),
                invoke_prefix: "<invoke name=\"".to_string(),
                invoke_suffix: "\">".to_string(),
                invoke_close: "</invoke>".to_string(),
                seam_ws: 1,
            },
        }
    }

    #[test]
    fn json_object_over_text_is_coherent() {
        let spec = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("json / json_object / text is coherent");
        assert!(!spec.uses_id_markers());
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::Json);
    }

    #[test]
    fn parameter_tags_over_function_tag_is_coherent() {
        FormatSpec::builder()
            .call(text_call(
                NameLayout::FunctionTag {
                    open_prefix: "<function=".to_string(),
                    open_suffix: ">".to_string(),
                    close: "</function>".to_string(),
                },
                None,
            ))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .expect("parameter_tags / function_tag / text is coherent");
    }

    #[test]
    fn key_value_with_id_string_delimiter_is_coherent() {
        let spec = FormatSpec::builder()
            .call(prefixed_id_call())
            .delivery(Delivery::Id {
                string_delim: Some(Marker::id(52, "\"")),
            })
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::KeyValue)
            .build()
            .expect("key_value with an id string delimiter is coherent");
        assert!(spec.uses_id_markers());
        assert_eq!(spec.string_delim().unwrap().token_id(), Some(TokenId(52)));
    }

    /// GLM's frame: a bare name after the call open, the argument syntax's own
    /// first marker for a boundary, id-delivered markers.
    fn glm_call() -> CallShape {
        CallShape {
            begin: Marker::id(154_843, "TC"),
            end: Marker::id(154_844, "/TC"),
            section: None,
            sep: None,
            name_layout: NameLayout::BareThenArgs,
        }
    }

    /// V4.1's frame: attribute-typed invokes and parameters inside a calls
    /// block, text-delivered.
    fn attr_invoke_call() -> CallShape {
        CallShape {
            begin: Marker::text("<calls>"),
            end: Marker::text("</calls>"),
            section: None,
            sep: None,
            name_layout: NameLayout::AttrInvoke {
                invoke_prefix: "<invoke name=\"".to_string(),
                invoke_suffix: "\">".to_string(),
                invoke_close: "</invoke>".to_string(),
                param_prefix: "<param name=\"".to_string(),
                param_type: "\" string=\"".to_string(),
                param_suffix: "\">".to_string(),
                param_close: "</param>".to_string(),
                seam_ws: 1,
            },
        }
    }

    #[test]
    fn attr_invoke_over_text_is_coherent() {
        let spec = FormatSpec::builder()
            .call(attr_invoke_call())
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::AttrParameters)
            .build()
            .expect("attr_parameters / attr_invoke / text is coherent");
        assert!(!spec.uses_id_markers());
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::AttrParameters);
    }

    #[test]
    fn glm_xml_with_bare_then_args_is_coherent() {
        let spec = FormatSpec::builder()
            .call(glm_call())
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::GlmXml)
            .build()
            .expect("glm_xml / bare_then_args / id is coherent");
        assert!(spec.uses_id_markers());
        assert_eq!(spec.argument_syntax(), ArgumentSyntax::GlmXml);
    }

    /// Only `glm_xml` has argument markers of its own, so only it can say how
    /// the vocabulary spells them. Every other syntax spells its boundaries in
    /// the name layout, where each marker already says whether a token
    /// delivers it.
    #[test]
    fn a_text_argument_marker_spelling_needs_glm_xml_arguments() {
        let spec = FormatSpec::builder()
            .call(glm_call())
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::GlmXml)
            .argument_markers(ArgumentMarkers::Text)
            .build()
            .expect("glm_xml argument markers may be bytes");
        assert_eq!(spec.argument_markers(), ArgumentMarkers::Text);

        let err = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .argument_markers(ArgumentMarkers::Text)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::ArgumentMarkersWithoutGlmXml);
    }

    /// glm_xml args and a `BareThenArgs` layout each require the other: the
    /// layout ends the name at the syntax's own first marker, and the
    /// syntax's pair framing has no other layout that frames a name without
    /// one.
    #[test]
    fn glm_xml_and_bare_then_args_require_each_other() {
        let mismatched_layout = FormatSpec::builder()
            .call(prefixed_id_call())
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::GlmXml)
            .build()
            .unwrap_err();
        assert_eq!(mismatched_layout, SpecError::ArgumentSyntaxLayoutMismatch);

        let mismatched_syntax = FormatSpec::builder()
            .call(glm_call())
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(mismatched_syntax, SpecError::ArgumentSyntaxLayoutMismatch);
    }

    /// attr_parameters args and an `AttrInvoke` layout each require the
    /// other: the layout frames each parameter with the literals the decoder
    /// reads its `string=` attribute between, and that syntax has no other
    /// layout that wraps calls in a calls block.
    #[test]
    fn attr_parameters_and_attr_invoke_require_each_other() {
        let mismatched_syntax = FormatSpec::builder()
            .call(attr_invoke_call())
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(mismatched_syntax, SpecError::ArgumentSyntaxLayoutMismatch);

        let mismatched_layout = FormatSpec::builder()
            .call(prefixed_id_call())
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::AttrParameters)
            .build()
            .unwrap_err();
        assert_eq!(mismatched_layout, SpecError::ArgumentSyntaxLayoutMismatch);
    }

    #[test]
    fn namespace_xml_with_xml_invoke_is_coherent() {
        FormatSpec::builder()
            .call(xml_invoke_call("<ns>"))
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::NamespaceXml)
            .build()
            .expect("namespace_xml with an xml_invoke layout is coherent");
    }

    #[test]
    fn non_reasoning_model_builds_without_a_reasoning_channel() {
        let spec = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("a non-reasoning model builds without a reasoning channel");
        assert!(spec.reasoning().is_none());
    }

    #[test]
    fn id_delivered_reasoning_rejects_a_text_close_suffix() {
        let err = FormatSpec::builder()
            .call(prefixed_id_call())
            .delivery(id_delivery())
            .reasoning(ReasoningDef {
                open: Marker::id(50, "<think>"),
                close: Marker::id(51, "</think>"),
                strip_prefix: String::new(),
                strip_suffix: String::new(),
                close_suffix: "\n\n".to_string(),
                close_suffix_optional: false,
                exit_on_call_markers: true,
                default: ReasoningDefault::Off,
                prompt_start: PromptStart::ModelEmitsOpen,
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();

        assert_eq!(err, SpecError::IdReasoningCloseSuffix);
    }

    /// `close_suffix_optional` relaxes a suffix, so a document that sets it
    /// with no suffix has most likely dropped the suffix it meant to relax.
    #[test]
    fn an_optional_close_suffix_must_be_non_empty() {
        let build = |close_suffix: &str| {
            FormatSpec::builder()
                .call(text_call(json_object_layout(), None))
                .delivery(text_delivery())
                .reasoning(ReasoningDef {
                    open: Marker::text("<think>"),
                    close: Marker::text("</think>"),
                    strip_prefix: String::new(),
                    strip_suffix: String::new(),
                    close_suffix: close_suffix.to_string(),
                    close_suffix_optional: true,
                    exit_on_call_markers: true,
                    default: ReasoningDefault::On,
                    prompt_start: PromptStart::PrefilledWhenOn,
                })
                .argument_syntax(ArgumentSyntax::Json)
                .build()
        };
        assert_eq!(build("").unwrap_err(), SpecError::OptionalEmptyCloseSuffix);
        build("\n").expect("a non-empty optional suffix builds");
    }

    /// The scan reads a reasoning pair's ids together, so a `prompt_id` on one
    /// text marker alone would never testify; comparing them independently
    /// instead would read a thinking-off `<think></think>` tail as open.
    #[test]
    fn a_reasoning_prompt_id_needs_its_partner_to_have_one() {
        let build = |open: Marker, close: Marker| {
            FormatSpec::builder()
                .call(text_call(json_object_layout(), None))
                .delivery(text_delivery())
                .reasoning(ReasoningDef {
                    open,
                    close,
                    ..reasoning()
                })
                .argument_syntax(ArgumentSyntax::Json)
                .build()
        };
        let open = || Marker::text_with_prompt_id("<think>", 7);
        let close = || Marker::text_with_prompt_id("</think>", 8);

        for (open, close) in [
            (open(), Marker::text("</think>")),
            (Marker::text("<think>"), close()),
        ] {
            assert_eq!(
                build(open.clone(), close.clone()),
                Err(SpecError::OneSidedReasoningPromptId),
                "{open:?} / {close:?}"
            );
        }

        for (open, close) in [
            (open(), close()),
            (Marker::text("<think>"), Marker::text("</think>")),
            (open(), Marker::id(8, "</think>")),
            // An id marker's id delivers it, so this pair is not half-declared
            // even though the scan cannot use it.
            (Marker::id(7, "<think>"), Marker::text("</think>")),
        ] {
            build(open.clone(), close.clone())
                .unwrap_or_else(|e| panic!("{open:?} / {close:?}: {e}"));
        }
    }

    /// Only `parameter_tags` has a seam between a value and its tags; the
    /// other syntaxes bracket their values themselves.
    #[test]
    fn an_empty_value_seam_needs_parameter_tags_arguments() {
        let function_tag = || {
            text_call(
                NameLayout::FunctionTag {
                    open_prefix: "<function=".to_string(),
                    open_suffix: ">".to_string(),
                    close: "</function>".to_string(),
                },
                None,
            )
        };
        let spec = FormatSpec::builder()
            .call(function_tag())
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .value_seam(ValueSeam::Empty)
            .build()
            .expect("parameter_tags values have a seam to leave empty");
        assert_eq!(spec.value_seam(), ValueSeam::Empty);

        let err = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .value_seam(ValueSeam::Empty)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::ValueSeamWithoutParameterTags);
    }

    #[test]
    fn missing_required_field_is_incomplete_with_the_field_name() {
        let err = FormatSpec::builder()
            .delivery(text_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::Incomplete(MissingField::Call));
    }

    #[test]
    fn bare_then_sep_without_separator_is_missing_sep() {
        let err = FormatSpec::builder()
            .call(text_call(NameLayout::BareThenSep, None))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::MissingSep);
    }

    #[test]
    fn empty_marker_spelling_is_rejected_for_text_and_id_markers() {
        let empty_id = FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(5, ""),
                end: Marker::id(6, "</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(empty_id, SpecError::EmptyMarkerSpelling);

        let empty_text = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .reasoning(ReasoningDef {
                open: Marker::text(""),
                close: Marker::text("</think>"),
                strip_prefix: String::new(),
                strip_suffix: String::new(),
                close_suffix: String::new(),
                close_suffix_optional: false,
                exit_on_call_markers: true,
                default: ReasoningDefault::Off,
                prompt_start: PromptStart::PrefilledWhenOn,
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(empty_text, SpecError::EmptyMarkerSpelling);
    }

    /// A `.find()`-based boundary literal, not just a `Marker`, must be
    /// non-empty: an empty one matches instantly at position 0 and would
    /// silently truncate real data instead of bounding it. Covers all three
    /// name layouts that carry such literals (`Prefixed`'s pair predates this
    /// PR; `FunctionTag`'s is the one this PR's walker actually depends on).
    #[test]
    fn empty_boundary_literals_are_rejected_across_name_layouts() {
        let prefixed = FormatSpec::builder()
            .call(CallShape {
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: String::new(),
                    close: "}".to_string(),
                },
                ..prefixed_id_call()
            })
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(prefixed, SpecError::EmptyMarkerSpelling);

        let xml_invoke = FormatSpec::builder()
            .call(CallShape {
                name_layout: NameLayout::XmlInvoke {
                    ns: Marker::id(200_058, "<ns>"),
                    invoke_prefix: "<invoke name=\"".to_string(),
                    invoke_suffix: String::new(),
                    invoke_close: "</invoke>".to_string(),
                    seam_ws: 1,
                },
                ..xml_invoke_call("<ns>")
            })
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::NamespaceXml)
            .build()
            .unwrap_err();
        assert_eq!(xml_invoke, SpecError::EmptyMarkerSpelling);

        let function_tag = FormatSpec::builder()
            .call(text_call(
                NameLayout::FunctionTag {
                    open_prefix: "<function=".to_string(),
                    open_suffix: ">".to_string(),
                    close: String::new(),
                },
                None,
            ))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .unwrap_err();
        assert_eq!(function_tag, SpecError::EmptyMarkerSpelling);
    }

    /// The literals a caller strips rather than locates stay legitimately
    /// optional-empty: an empty `Prefixed.prefix` or `IdThenSep.strip_prefix`
    /// is a no-op strip, not a truncation hazard the way a `.find()` target
    /// empty would be.
    #[test]
    fn optional_empty_strip_literals_are_not_rejected() {
        FormatSpec::builder()
            .call(CallShape {
                name_layout: NameLayout::Prefixed {
                    prefix: String::new(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
                ..prefixed_id_call()
            })
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("an empty Prefixed.prefix is a no-op strip, not an error");

        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(48, "<call>"),
                end: Marker::id(49, "<call_end>"),
                section: None,
                sep: Some(Marker::id(50, ":")),
                name_layout: NameLayout::IdThenSep {
                    strip_prefix: String::new(),
                    strip_index: false,
                },
            })
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("an empty IdThenSep.strip_prefix is documented as \"empty for none\"");
    }

    #[test]
    fn key_value_without_string_delimiter_is_rejected() {
        let err = FormatSpec::builder()
            .call(prefixed_id_call())
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::KeyValue)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::KeyValueRequiresStringDelim);
    }

    #[test]
    fn namespace_xml_without_xml_invoke_is_layout_mismatch() {
        let err = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::NamespaceXml)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::ArgumentSyntaxLayoutMismatch);

        let empty_ns = FormatSpec::builder()
            .call(xml_invoke_call(""))
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::NamespaceXml)
            .build()
            .unwrap_err();
        assert_eq!(empty_ns, SpecError::EmptyMarkerSpelling);
    }

    #[test]
    fn xml_invoke_layout_requires_namespace_xml_args() {
        let err = FormatSpec::builder()
            .call(xml_invoke_call("<ns>"))
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::ArgumentSyntaxLayoutMismatch);
    }

    #[test]
    fn json_object_body_requires_json_args() {
        let err = FormatSpec::builder()
            .call(text_call(json_object_layout(), None))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::ArgumentSyntaxLayoutMismatch);
    }

    fn json_frame_call(message_start: Option<Marker>, text_start: Option<Marker>) -> CallShape {
        CallShape {
            begin: Marker::id(48, "<call>"),
            end: Marker::id(49, "<call_end>"),
            section: None,
            sep: None,
            name_layout: NameLayout::JsonFrame {
                name_key: "name".to_string(),
                args_key: "args".to_string(),
                echoes_name: true,
                message_start,
                text_start,
            },
        }
    }

    #[test]
    fn a_json_frame_over_ids_with_json_args_builds() {
        FormatSpec::builder()
            .call(json_frame_call(
                Some(Marker::id(50, "<message>")),
                Some(Marker::id(51, "<text>")),
            ))
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("a json frame is an id-span call");
    }

    #[test]
    fn a_json_frame_body_requires_json_args() {
        let err = FormatSpec::builder()
            .call(json_frame_call(None, None))
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::KeyValue)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::ArgumentSyntaxLayoutMismatch);
    }

    #[test]
    fn a_json_frame_message_opener_is_spelled_by_its_token() {
        for call in [
            json_frame_call(Some(Marker::text("<message>")), None),
            json_frame_call(None, Some(Marker::text("<text>"))),
        ] {
            let err = FormatSpec::builder()
                .call(call)
                .delivery(id_delivery())
                .argument_syntax(ArgumentSyntax::Json)
                .build()
                .unwrap_err();
            assert!(matches!(err, SpecError::Topology(_)), "{err:?}");
        }
    }

    #[test]
    fn a_json_frame_key_cannot_be_empty() {
        let mut call = json_frame_call(None, None);
        call.name_layout = NameLayout::JsonFrame {
            name_key: String::new(),
            args_key: "args".to_string(),
            echoes_name: false,
            message_start: None,
            text_start: None,
        };
        let err = FormatSpec::builder()
            .call(call)
            .delivery(id_delivery())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(err, SpecError::EmptyMarkerSpelling);
    }

    #[test]
    fn noncontradictory_unused_combos_are_allowed() {
        // Unused but noncontradictory pairs build, so a new model reusing the axes
        // needs no code change.
        FormatSpec::builder()
            .call(prefixed_id_call())
            .delivery(id_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("json args in a prefixed body are not contradictory");
        FormatSpec::builder()
            .call(text_call(NameLayout::BareThenSep, Some(Marker::text(":"))))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .build()
            .expect("parameter-tag args after a separator are not contradictory");
    }

    #[test]
    fn build_surfaces_envelope_topology_errors() {
        // A text-marker spec with a Prefixed (id-span) body is intrinsically
        // coherent, but forms no walkable topology. Envelope derivation, run by
        // build(), is the authority that rejects it, surfaced as a topology
        // error.
        let err = FormatSpec::builder()
            .call(text_call(
                NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
                None,
            ))
            .delivery(text_delivery())
            .reasoning(reasoning())
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .unwrap_err();
        assert_eq!(
            err,
            SpecError::Topology(EnvelopeError::LayoutDeliveryMismatch)
        );
    }
}

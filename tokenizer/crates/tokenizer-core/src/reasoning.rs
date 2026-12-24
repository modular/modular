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
//! Whether a turn thinks, and how hard.
//!
//! Two vocabularies meet here. A client speaks OpenAI's ladder (`minimal`,
//! `low`, `medium`, `high`, plus the vendor `xhigh`/`max` above it); a chat
//! template speaks its own, and most have no effort setting at all. Callers
//! describe the request ([`ReasoningRequest`]), each template declares what it
//! understands ([`ReasoningSpec`]), and [`ReasoningSpec::resolve`] translates.
//!
//! Every word this translation emits comes from the template's own declaration,
//! so a template that raises on unknown input is never handed one. A value the
//! client wrote that this module cannot read is passed through untouched rather
//! than dropped, which leaves each renderer free to do what it does today:
//! Qwen 3.8 refuses an unknown `reasoning_effort`, and a renderer with no such
//! key of its own ignores it. Both are pinned by goldens.

use std::borrow::Cow;

use serde_json::{Map, Value};

/// Python's truthiness, which the reference chat-template stack applies to a
/// thinking flag.
fn python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// The kwarg names the HuggingFace chat-template ecosystem settled on.
pub mod keys {
    /// The boolean most templates gate reasoning on.
    pub const ENABLE_THINKING: &str = "enable_thinking";
    /// The shorter spelling some callers send instead.
    pub const THINKING: &str = "thinking";
    /// A named mode, which takes a word rather than a boolean.
    pub const THINKING_MODE: &str = "thinking_mode";
    /// OpenAI's effort field: always what a *client* sends, whatever the
    /// template reads it under ([`super::EffortScale::key`] is the output side).
    pub const REASONING_EFFORT: &str = "reasoning_effort";
    /// Whether earlier assistant turns keep their reasoning in the prompt.
    pub const PRESERVE_THINKING: &str = "preserve_thinking";
}

/// OpenAI's "do not reason" effort, which is an off switch and not a level.
pub const NO_REASONING: &str = "none";

/// How much thinking the client asked for, on the client's ladder.
///
/// Ordered least first, so a projection onto a template's own values can
/// compare positions. Deliberately no `None` variant: OpenAI's
/// `reasoning_effort: "none"` is [`ReasoningRequest::enabled`] set to `false`,
/// not a quantity of thinking, and keeping "off" to one representation is what
/// stops it being read as "no opinion".
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Effort {
    /// OpenAI `minimal`.
    Minimal,
    /// OpenAI `low`.
    Low,
    /// OpenAI `medium`.
    Medium,
    /// OpenAI `high`, the top of the standard ladder.
    High,
    /// The rung above `high`. OpenRouter advertises it as `xhigh`; a caller
    /// using GLM's own word, `max`, means the same level.
    XHigh,
}

impl Effort {
    /// Every level, least first.
    pub const ALL: [Self; 5] = [
        Self::Minimal,
        Self::Low,
        Self::Medium,
        Self::High,
        Self::XHigh,
    ];

    /// Parses one `reasoning_effort` spelling, ignoring case and surrounding
    /// space.
    ///
    /// Two different things return `None`, and callers must tell them apart.
    /// `none` is an off switch rather than a level: the caller consumes it and
    /// turns thinking off. A spelling this module does not know is not a level
    /// either, but the caller leaves it in the kwargs for the template to
    /// render or reject, because the reference rejects it too.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "minimal" => Some(Self::Minimal),
            "low" => Some(Self::Low),
            "medium" => Some(Self::Medium),
            "high" => Some(Self::High),
            "xhigh" | "max" => Some(Self::XHigh),
            _ => None,
        }
    }
}

/// What a request asked for, in terms no particular model owns.
///
/// A client may state either field, both, or neither; `None` means it did not
/// say, which leaves the template's own default in place.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReasoningRequest {
    /// An explicit "think" or "do not think".
    pub enabled: Option<bool>,
    /// How hard to think.
    pub effort: Option<Effort>,
}

/// How a renderer is told whether to think at all.
///
/// Deliberately not `#[non_exhaustive]`: every consumer is in this workspace,
/// and the attribute would force a `_` arm downstream, which is the mechanism
/// by which a new variant gets silently ignored rather than caught.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Toggle {
    /// No switch: asking cannot change whether the model reasons.
    None,
    /// A boolean kwarg, e.g. Qwen's `enable_thinking`.
    Flag {
        /// The kwarg the template reads.
        key: &'static str,
        /// The value the template behaves as when the kwarg is absent.
        default: bool,
    },
    /// A boolean kwarg the renderer reads with Python's truthiness rather than
    /// as a JSON bool, e.g. Kimi K3's `thinking`.
    ///
    /// Written the same as [`Toggle::Flag`]; the difference is on the way in.
    /// A bare `if thinking:`, like a Jinja `{% if thinking %}`, takes `0` or
    /// `""` as off and any non-empty string as on, so reading strictly here
    /// would call those unrecognized and hand them back unresolved.
    Truthy {
        /// The kwarg the renderer reads.
        key: &'static str,
        /// The value the renderer behaves as when the kwarg is absent.
        default: bool,
    },
    /// A boolean read from several spellings, any one truthy turning it on.
    ///
    /// DeepSeek V4.1 is the case: MAX Serve's
    /// `max/python/max/pipelines/architectures/deepseekV41/reasoning_effort.py`
    /// thinks when either `thinking` or `enable_thinking` is truthy, takes a
    /// present null as false, and lets `reasoning_effort: "none"` override both.
    /// [`ReasoningSpec::accepts`] lists the spellings besides `key`, and none of
    /// them outranks another. `ignored` are keys the renderer never reads:
    /// consumed, so a client's value for one does not key the prompt cache.
    Either {
        /// The spelling written back, and read first.
        key: &'static str,
        /// The value the renderer behaves as when no spelling is given.
        default: bool,
        /// Kwargs some other family's switch is spelled as, which this one
        /// takes no notice of.
        ignored: &'static [&'static str],
    },
    /// A string kwarg naming the mode, such as
    /// `thinking_mode: enabled | disabled`.
    Mode {
        /// The kwarg the template reads.
        key: &'static str,
        /// The value meaning "think".
        on: &'static str,
        /// The value meaning "do not think".
        off: &'static str,
        /// The word the template falls back to, which need not be `on` or
        /// `off`: `adaptive`, for one, is a third state this switch does not
        /// otherwise name.
        default: &'static str,
    },
    /// A string kwarg naming the mode that the *renderer* appends to the
    /// generation prompt as a delimiter, rather than the template printing it.
    ///
    /// A template with no switch prints the same generation prompt whatever
    /// the request says. To honour the client's mode the renderer appends the
    /// delimiter itself -- the `on` word to force
    /// thinking, the `off` word to close it, nothing for `adaptive` (see
    /// [`Resolved::suffix`]). The kwarg is still written, so the mode keys the
    /// prompt cache, and still read, so a client's own spelling is understood.
    Suffix {
        /// The kwarg naming the mode, written so the prompt cache keys on it.
        key: &'static str,
        /// The word in that kwarg meaning "think".
        on: &'static str,
        /// The word in that kwarg meaning "do not think".
        off: &'static str,
        /// The word the template falls back to, which need not be `on` or
        /// `off`.
        default: &'static str,
        /// The text appended to the generation prompt when the client asks to
        /// think.
        suffix_on: &'static str,
        /// The text appended to the generation prompt when the client asks to
        /// stop.
        suffix_off: &'static str,
    },
}

/// A value a toggle kwarg takes: a boolean for a flag, a word for a mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToggleValue {
    /// `true` or `false`.
    Flag(bool),
    /// One of the template's own words, e.g. `enabled`.
    Word(&'static str),
}

impl ToggleValue {
    /// This value as JSON.
    #[must_use]
    pub fn to_json(self) -> Value {
        match self {
            Self::Flag(flag) => Value::Bool(flag),
            Self::Word(word) => Value::String(word.to_owned()),
        }
    }
}

/// The kwarg a toggle is expressed as, and the two values it takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ToggleKwarg {
    pub key: &'static str,
    pub on: ToggleValue,
    pub off: ToggleValue,
    /// What the renderer falls back to when this kwarg is absent. Writing this
    /// value is always redundant.
    pub default: ToggleValue,
}

impl Toggle {
    /// Whether the renderer can be told at all.
    #[must_use]
    pub fn can_switch(self) -> bool {
        match self {
            Self::None => false,
            Self::Flag { .. }
            | Self::Truthy { .. }
            | Self::Either { .. }
            | Self::Mode { .. }
            | Self::Suffix { .. } => true,
        }
    }

    /// The kwargs this switch consumes without reading.
    #[must_use]
    pub fn ignored_keys(self) -> &'static [&'static str] {
        match self {
            Self::Either { ignored, .. } => ignored,
            Self::None
            | Self::Flag { .. }
            | Self::Truthy { .. }
            | Self::Mode { .. }
            | Self::Suffix { .. } => &[],
        }
    }

    /// Whether the renderer's own default is a state this switch cannot name.
    ///
    /// A template that renders `adaptive` absent a `thinking_mode` is the case:
    /// neither `enabled` nor `disabled` describes deciding per turn. Every other toggle defaults to one of the two words it takes.
    #[must_use]
    fn defaults_to_a_state_it_cannot_name(self) -> bool {
        match self {
            Self::None | Self::Flag { .. } | Self::Truthy { .. } | Self::Either { .. } => false,
            Self::Mode {
                on, off, default, ..
            }
            | Self::Suffix {
                on, off, default, ..
            } => default != on && default != off,
        }
    }

    /// What this toggle makes of a value the caller supplied, or `None` for one
    /// it does not recognize, which is left in place for the renderer.
    #[must_use]
    pub fn reads(self, value: &Value) -> Option<bool> {
        match self {
            Self::None => None,
            Self::Flag { .. } => value.as_bool(),
            // A null is handed back rather than read, because it carries
            // meaning of its own: K3's `is_none_or(python_truthy)` thinks when
            // the key is absent and does not when it is an explicit null.
            // Resolving it here would erase that distinction.
            Self::Truthy { .. } => (!value.is_null()).then(|| python_truthy(value)),
            // A present null is an answer here: the reference tests for the key,
            // not for a value, so a null reads as false.
            Self::Either { .. } => Some(python_truthy(value)),
            Self::Mode { on, off, .. } | Self::Suffix { on, off, .. } => match value.as_str() {
                Some(word) if word == on => Some(true),
                Some(word) if word == off => Some(false),
                _ => None,
            },
        }
    }

    /// How this toggle is written, or `None` for one that is not a kwarg.
    #[must_use]
    pub fn as_kwarg(self) -> Option<ToggleKwarg> {
        match self {
            Self::None => None,
            Self::Flag { key, default }
            | Self::Truthy { key, default }
            | Self::Either { key, default, .. } => Some(ToggleKwarg {
                key,
                on: ToggleValue::Flag(true),
                off: ToggleValue::Flag(false),
                default: ToggleValue::Flag(default),
            }),
            Self::Mode {
                key,
                on,
                off,
                default,
            }
            | Self::Suffix {
                key,
                on,
                off,
                default,
                ..
            } => Some(ToggleKwarg {
                key,
                on: ToggleValue::Word(on),
                off: ToggleValue::Word(off),
                default: ToggleValue::Word(default),
            }),
        }
    }
}

/// Where each level of the client's ladder lands on one template's own words.
///
/// Spelled out per level rather than derived: whether OpenAI's `high` means
/// Qwen's `xhigh` or its `medium` is a judgment about one model, not a formula.
/// Naming every level also means adding one to [`Effort`] fails to compile
/// until each template says what it does with it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffortMap {
    pub minimal: &'static str,
    pub low: &'static str,
    pub medium: &'static str,
    pub high: &'static str,
    pub xhigh: &'static str,
}

impl EffortMap {
    /// This template's word for `effort`.
    #[must_use]
    pub fn get(&self, effort: Effort) -> &'static str {
        match effort {
            Effort::Minimal => self.minimal,
            Effort::Low => self.low,
            Effort::Medium => self.medium,
            Effort::High => self.high,
            Effort::XHigh => self.xhigh,
        }
    }

    /// Every level's word, least first, for checking that the mapping never
    /// gives less thinking for more asked.
    #[must_use]
    pub fn in_ladder_order(&self) -> [&'static str; Effort::ALL.len()] {
        Effort::ALL.map(|effort| self.get(effort))
    }
}

/// The effort setting a template offers, for the templates that have one.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EffortScale {
    /// The kwarg the template reads, e.g. `reasoning_effort`.
    pub key: &'static str,
    /// Every value the template accepts, least first.
    ///
    /// The order is the model's own ranking, asserted by a human because no
    /// render reveals it, and it is what `no_map_gives_less_for_more` checks
    /// [`EffortScale::map`] against.
    pub ladder: &'static [&'static str],
    /// What the template uses when the kwarg is absent. Must be one of
    /// `ladder`, and is the one value [`ReasoningSpec::resolve`] never bothers
    /// to send.
    pub default: &'static str,
    /// Whether the template raises on a value outside `ladder`, as Qwen 3.8
    /// does.
    ///
    /// Checked by `rejects_unknown_matches_the_template` and deliberately not
    /// consulted at run time: a client's unreadable value is passed through
    /// either way, so a rejecting template refuses it as the reference does.
    pub rejects_unknown: bool,
    /// Whether `reasoning_effort: "none"` is refused rather than mapped onto
    /// the lowest level, as the reference stacks refuse it for gpt-oss.
    pub refuses_none: bool,
    /// Where the client's ladder lands.
    pub map: EffortMap,
}

/// How a renderer takes "how hard to think", when it takes one at all.
///
/// Deliberately not `#[non_exhaustive]`, as [`Toggle`] is not: a new variant
/// must break every consumer rather than land in a `_` arm and be silently
/// ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EffortContract {
    /// No effort setting at all. A level asked for is dropped, and the client's
    /// key is consumed, so a renderer that never reads it does not key the
    /// prompt cache on a value it ignores.
    None,
    /// The renderer's own words, with the client's ladder projected onto them.
    Scale(EffortScale),
    /// The renderer interpolates whatever word it is handed, so the client's
    /// own spelling is what the model reads, as in a template rendering
    /// `<effort>{{ reasoning_effort }}</effort>`: no ladder to project onto, no
    /// word meaning "unsaid", and nothing refused, so the value is left in the
    /// kwargs for the renderer to interpolate.
    Verbatim,
    /// [`EffortContract::Verbatim`], but only these words are served, and a
    /// renderer with no switch cannot be told not to think: anything else is
    /// refused (see [`ReasoningSpec::refusal`]).
    Words(&'static [&'static str]),
}

impl EffortContract {
    /// The ladder this contract projects onto, for the callers that have
    /// something to say only about a scale.
    #[must_use]
    pub fn scale(self) -> Option<EffortScale> {
        match self {
            Self::Scale(scale) => Some(scale),
            Self::None | Self::Verbatim | Self::Words(_) => None,
        }
    }

    /// Whether the renderer reads the client's own `reasoning_effort` and
    /// renders the word as written.
    #[must_use]
    pub fn is_verbatim(self) -> bool {
        match self {
            Self::Verbatim | Self::Words(_) => true,
            Self::None | Self::Scale(_) => false,
        }
    }
}

/// One renderer's complete reasoning contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ReasoningSpec {
    /// How to say "think" or "do not think".
    pub toggle: Toggle,
    /// Boolean kwargs a caller may send instead of [`ReasoningSpec::toggle`]'s
    /// own spelling.
    ///
    /// Read, never written, and listed in precedence order: a template may read
    /// `thinking_mode` while its reference tokenizer also folds in a generic
    /// `thinking` flag.
    ///
    /// Interpreted with Python's truthiness because the reference does, so an
    /// empty string is false while a null is unstated and lets the next
    /// spelling decide. The toggle's own key is matched strictly instead, so a
    /// template that distinguishes `false` from `""` keeps doing so.
    pub accepts: &'static [&'static str],
    /// What the renderer does with "this hard": nothing, its own ladder, or the
    /// client's word as written. See [`EffortContract`].
    pub effort: EffortContract,
}

impl ReasoningSpec {
    /// A renderer with no reasoning controls at all.
    pub const NONE: Self = Self {
        toggle: Toggle::None,
        accepts: &[],
        effort: EffortContract::None,
    };

    /// A renderer whose only control is one boolean kwarg, with what it does
    /// when that kwarg is absent.
    #[must_use]
    pub const fn flag(key: &'static str, default: bool) -> Self {
        Self {
            toggle: Toggle::Flag { key, default },
            accepts: &[],
            effort: EffortContract::None,
        }
    }

    /// Every kwarg this contract reads, so a caller can ask whether a request
    /// mentions reasoning without knowing the shape of the controls.
    pub fn keys(&self) -> impl Iterator<Item = &'static str> + '_ {
        self.toggle
            .as_kwarg()
            .map(|kwarg| kwarg.key)
            .into_iter()
            .chain(self.accepts.iter().copied())
            .chain(self.toggle.ignored_keys().iter().copied())
            .chain(std::iter::once(keys::REASONING_EFFORT))
    }

    /// The same contract plus an effort setting.
    #[must_use]
    pub const fn with_scale(self, scale: EffortScale) -> Self {
        Self {
            effort: EffortContract::Scale(scale),
            ..self
        }
    }
}

/// What the renderer should actually do.
///
/// A `None` field means "say nothing and let the template decide", which is
/// what keeps an unstated request rendering byte-for-byte as it did before.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Resolved {
    /// The contract these words belong to. Carried rather than passed back in,
    /// because `Some("xhigh")` means nothing without knowing whose word it is.
    spec: ReasoningSpec,
    /// Whether to think, when the renderer has a way to be told.
    pub enabled: Option<bool>,
    /// The template's own word for how hard, when it differs from the
    /// template's default.
    pub effort: Option<&'static str>,
    /// The delimiter the renderer must append after the generation prompt,
    /// when the mode is expressed as prompt text rather than a kwarg. See
    /// [`Toggle::Suffix`].
    pub suffix: Option<&'static str>,
}

impl Resolved {
    /// Writes this decision into the kwargs a Jinja template renders with.
    ///
    /// Only what the template reads: [`ReasoningSpec::accepts`] spellings are
    /// inputs and never appear here.
    pub fn write_kwargs(&self, kwargs: &mut Map<String, Value>) {
        if let (Some(enabled), Some(kwarg)) = (self.enabled, self.spec.toggle.as_kwarg()) {
            let value = if enabled { kwarg.on } else { kwarg.off };
            // A key still here is one `take_request` could not read and left for
            // the renderer, such as `thinking_mode: "adaptive"`. The client
            // answered this question already, and a level asked for alongside it
            // does not un-answer it. Restating the renderer's own default is
            // skipped too, or unset and `high` on Qwen would render one prompt
            // under two cache keys.
            if !kwargs.contains_key(kwarg.key) && value != kwarg.default {
                kwargs.insert(kwarg.key.to_owned(), value.to_json());
            }
        }
        if let (Some(effort), Some(scale)) = (self.effort, self.spec.effort.scale()) {
            // Non-clobbering, like the toggle above: a renderer whose own effort
            // key differs from the client's (K3 reads `thinking_effort`) can be
            // handed both at once, and only the client's was consumed.
            kwargs
                .entry(scale.key.to_owned())
                .or_insert_with(|| Value::String(effort.to_owned()));
        }
    }
}

impl ReasoningSpec {
    /// Whether these kwargs mention any control this contract declares.
    ///
    /// Cheap enough to ask before cloning, which keeps a request that says
    /// nothing about reasoning on exactly the map it arrived with.
    #[must_use]
    pub fn mentioned_in(&self, kwargs: &Map<String, Value>) -> bool {
        self.keys().any(|key| kwargs.contains_key(key))
    }

    /// Splits this template's reasoning controls out of chat-template kwargs.
    ///
    /// Only the spellings this template reads are touched, because a kwarg the
    /// reference `apply_chat_template` ignores has to keep being ignored for
    /// the rendered prompt to match: Qwen reads `enable_thinking` and not
    /// `thinking`, so a client sending `thinking` is a no-op there and stays
    /// one. A value this module cannot read is likewise left in place, since
    /// the template may know values it does not.
    #[must_use]
    pub fn take_request(&self, kwargs: &mut Map<String, Value>) -> ReasoningRequest {
        let mut request = ReasoningRequest::default();

        // Present at all means spoken for, understood or not:
        // `thinking_mode: "adaptive"` is a third state this module cannot name,
        // and translating another spelling over the top of it would answer a
        // question the client already answered.
        let either = matches!(self.toggle, Toggle::Either { .. });
        let toggle_spoken_for = !either
            && self
                .toggle
                .as_kwarg()
                .is_some_and(|kwarg| kwargs.contains_key(kwarg.key));
        if let Toggle::Either { key, ignored, .. } = self.toggle {
            // Every spelling is consumed and any truthy one turns thinking on.
            for spelling in std::iter::once(key).chain(self.accepts.iter().copied()) {
                if let Some(value) = kwargs.remove(spelling) {
                    *request.enabled.get_or_insert(false) |= python_truthy(&value);
                }
            }
            for key in ignored {
                kwargs.remove(*key);
            }
        } else {
            if let Some(kwarg) = self.toggle.as_kwarg()
                && let Some(value) = kwargs.get(kwarg.key)
            {
                // A word only the renderer knows comes back `None`, left for it.
                if let Some(enabled) = self.toggle.reads(value) {
                    request.enabled = Some(enabled);
                    kwargs.remove(kwarg.key);
                }
            }

            let effort_spoken_for = self.effort_outranks_flags()
                && kwargs
                    .get(keys::REASONING_EFFORT)
                    .is_some_and(|effort| !effort.is_null());

            // Foreign spellings, translated. Declaration order is precedence, and a
            // null counts as unstated rather than false so a later spelling still
            // decides; both as the reference does it. A stated effort silences
            // only a flag asking to think: asking not to think still closes it.
            for key in self.accepts {
                if let Some(value) = kwargs.remove(*key)
                    && !value.is_null()
                    && !toggle_spoken_for
                    && !(effort_spoken_for && python_truthy(&value))
                {
                    request.enabled.get_or_insert(python_truthy(&value));
                }
            }
        }

        // Read on every template, not only one with an effort setting: a
        // template without one can still be told not to think.
        if let Some(raw) = kwargs.get(keys::REASONING_EFFORT).and_then(Value::as_str) {
            if raw.trim().eq_ignore_ascii_case(NO_REASONING) {
                // A renderer that maps `none` onto a level of its own, and has
                // no switch to close instead, gets the word as written.
                if !self.reads_none_itself() {
                    if either {
                        // V4.1's resolver returns chat before it looks at a flag.
                        request.enabled = Some(false);
                    } else if !toggle_spoken_for {
                        request.enabled.get_or_insert(false);
                    }
                    kwargs.remove(keys::REASONING_EFFORT);
                }
            } else if let Some(effort) = Effort::parse(raw)
                && !self.effort.is_verbatim()
            {
                request.effort = Some(effort);
                kwargs.remove(keys::REASONING_EFFORT);
            }
            // A verbatim renderer reads this key itself and renders the word as
            // written, so translating it would put our spelling in front of the
            // model instead of the client's. Left in place, and not recorded as
            // a level: there is no ladder for `resolve` to project it onto.
            //
            // A word this module cannot read is left in place on purpose, even
            // for a template that raises on it: the reference raises too, and
            // the golden suite pins the refusal. Refusing is the template's
            // job, not this module's.
        }

        // A renderer that closes thinking itself has no use for a level once
        // it is closed, so the effort is dropped unrendered (and unchecked,
        // see `refusal`).
        if matches!(self.toggle, Toggle::Suffix { .. }) && request.enabled == Some(false) {
            kwargs.remove(keys::REASONING_EFFORT);
        }

        request
    }

    /// Whether the renderer reads `reasoning_effort: "none"` as one of its own
    /// levels: a verbatim renderer with no switch, such as Inkling 2's
    /// template, which renders it as effort 0. Everywhere else `none` closes
    /// thinking.
    fn reads_none_itself(&self) -> bool {
        matches!(self.effort, EffortContract::Verbatim) && !self.toggle.can_switch()
    }

    /// Whether a `Suffix` switch is asked to close thinking by the switch or a
    /// flag, rather than by `reasoning_effort: "none"`.
    ///
    /// MAX serve derives `false` flags from a bare `none`, so beside one only
    /// the native mode counts: `none` alone is still refused.
    fn switched_off(&self, kwargs: &Map<String, Value>) -> bool {
        if !matches!(self.toggle, Toggle::Suffix { .. }) {
            return false;
        }
        let mut probe = kwargs.clone();
        if probe
            .get(keys::REASONING_EFFORT)
            .and_then(Value::as_str)
            .is_some_and(|word| word.trim().eq_ignore_ascii_case(NO_REASONING))
        {
            probe.remove(keys::REASONING_EFFORT);
            for key in self.accepts {
                probe.remove(*key);
            }
        }
        self.take_request(&mut probe).enabled == Some(false)
    }

    /// Whether a stated `reasoning_effort` silences the generic thinking flags
    /// that ask to think.
    ///
    /// For a family whose serving stack derives those flags from the effort: its
    /// tokenizer drops a truthy one beside an effort, and the effort alone
    /// decides between adaptive and on. A flag asking not to think still wins,
    /// so a disabled request never reasons.
    #[must_use]
    pub fn effort_outranks_flags(&self) -> bool {
        self.toggle.defaults_to_a_state_it_cannot_name()
    }

    /// Whether a level, asked for on its own, turns thinking on.
    ///
    /// Everywhere but a renderer with no switch, and a template whose default
    /// is a state its switch cannot name: `adaptive` already decides
    /// per turn, and asking for a level is not asking it to stop.
    /// [`resolve`](Self::resolve) renders by this.
    #[must_use]
    pub fn effort_implies_thinking(&self) -> bool {
        self.toggle.can_switch() && !self.toggle.defaults_to_a_state_it_cannot_name()
    }

    /// Why these kwargs are refused, as the field to blame and a message, under
    /// an [`EffortContract::Words`] contract, a scale that refuses `none`, or
    /// a numeric effort sent to a renderer that reads a ladder of words.
    #[must_use]
    pub fn refusal(&self, kwargs: &Map<String, Value>) -> Option<(&'static str, String)> {
        let effort = kwargs.get(keys::REASONING_EFFORT).filter(|v| !v.is_null());
        // A ladder template maps a number it cannot read onto one of its own
        // levels without telling the client, as GLM-5.3's falls back to `max`.
        // A verbatim template may read one (DeepSeek V4.1 reads a budget), and
        // a family with no effort setting drops it unread. Closed thinking is
        // exempt only where the renderer drops the effort itself (a `Suffix`
        // switch): elsewhere the closed state can be served as the floor level,
        // which `write_kwargs` does not write over a number already present.
        if let Some(number) = effort.filter(|value| value.is_number())
            && let EffortContract::Scale(EffortScale { ladder: served, .. })
            | EffortContract::Words(served) = self.effort
            && !self.switched_off(kwargs)
        {
            let served = served.join(", ");
            return Some((
                keys::REASONING_EFFORT,
                format!(
                    "invalid reasoning_effort {number}; this model does not take a \
                     number, supported values are {served}"
                ),
            ));
        }
        let words = match self.effort {
            EffortContract::Words(words) => words,
            EffortContract::Scale(scale) if scale.refuses_none => {
                let none = effort
                    .and_then(Value::as_str)
                    .is_some_and(|word| word.trim().eq_ignore_ascii_case(NO_REASONING));
                return none.then(|| {
                    (
                        keys::REASONING_EFFORT,
                        format!(
                            "reasoning_effort \"none\" is not supported; supported values are {}",
                            scale.ladder.join(", ")
                        ),
                    )
                });
            }
            _ => return None,
        };
        // A disabled request renders no effort, so any word is let through.
        if self.switched_off(kwargs) {
            return None;
        }
        // `none` is not a rung on the ladder this contract declares: refuse the
        // word itself and name the words it does serve.
        if effort
            .and_then(Value::as_str)
            .is_some_and(|word| word.trim().eq_ignore_ascii_case(NO_REASONING))
        {
            return Some((
                keys::REASONING_EFFORT,
                format!(
                    "reasoning_effort \"none\" is not supported; supported values are {}",
                    words.join(", ")
                ),
            ));
        }
        // Asking not to think is refused only where the renderer cannot be
        // told. A `Suffix` renderer appends the closer itself, so it serves
        // this request like any other.
        if !self.toggle.can_switch()
            && self.accepts.iter().any(|key| {
                matches!(kwargs.get(*key), Some(Value::Bool(false)))
                    || kwargs.get(*key).and_then(Value::as_str) == Some("disabled")
            })
        {
            return Some((
                "thinking",
                "this model requires adaptive thinking; disabling thinking (including \
                 reasoning_effort=\"none\") is not allowed"
                    .to_owned(),
            ));
        }
        let effort = effort?;
        if effort.as_str().is_some_and(|word| words.contains(&word)) {
            return None;
        }
        Some((
            keys::REASONING_EFFORT,
            format!(
                "invalid reasoning_effort {effort}; supported values are {}",
                words.join(", ")
            ),
        ))
    }

    /// Translates what the client asked for into what this renderer understands.
    ///
    /// An explicit on/off from the client wins where there is a switch, and the
    /// word for a level is emitted only when it differs from the template's own
    /// default, so an ordinary request renders exactly as it does with no
    /// kwargs at all. A renderer with no [`EffortScale`] never receives an
    /// effort, however much was asked for; that is an ordinary outcome.
    #[must_use]
    pub fn resolve(&self, request: &ReasoningRequest) -> Resolved {
        // Where a level means reason, it turns the switch on when the client
        // did not say. Without this, a template with a switch and no scale
        // whose default is off (Gemma) answers "think a little" with "do not
        // think". `none` already means off by the time it is here.
        let implied_by_effort =
            (request.effort.is_some() && self.effort_implies_thinking()).then_some(true);
        let asked_for_thinking = request.enabled.or(implied_by_effort);
        let enabled = self
            .toggle
            .can_switch()
            .then_some(asked_for_thinking)
            .flatten();
        let effort = self.effort.scale().and_then(|scale| {
            request
                .effort
                .or_else(|| {
                    // "Do not reason" against a template with no off switch: the
                    // least thinking on offer beats the most, which is what
                    // leaving the default in place would give.
                    (enabled.is_none() && request.enabled == Some(false)).then_some(Effort::Minimal)
                })
                .map(|want| scale.map.get(want))
                .filter(|chosen| *chosen != scale.default)
                // Qwen only reads its effort when thinking is on, so emitting
                // one beside an off switch renders the same prompt under a
                // second cache key and says something the template will not
                // read.
                .filter(|_| enabled != Some(false))
        });
        let suffix = match self.toggle {
            Toggle::Suffix {
                suffix_on,
                suffix_off,
                ..
            } => match enabled {
                Some(true) => Some(suffix_on),
                Some(false) => Some(suffix_off),
                None => None,
            },
            _ => None,
        };
        Resolved {
            spec: *self,
            enabled,
            effort,
            suffix,
        }
    }
}

/// The kwargs a renderer works with, once the request's reasoning controls have
/// been translated into its own.
///
/// Kwargs that say nothing about reasoning come back borrowed, so a request
/// that never mentions it renders, and keys the cache, exactly as before. A
/// `None` spec means the contract is unknown, which is also a pass-through:
/// translating for something we cannot read would be guessing.
///
/// Both shells call this, and it is the only place either of them translates.
#[must_use]
pub fn resolved_kwargs<'a>(
    spec: Option<ReasoningSpec>,
    kwargs: Option<&'a Map<String, Value>>,
) -> Option<Cow<'a, Map<String, Value>>> {
    let kwargs = kwargs?;
    let Some(spec) = spec else {
        return Some(Cow::Borrowed(kwargs));
    };
    if !spec.mentioned_in(kwargs) {
        return Some(Cow::Borrowed(kwargs));
    }
    let mut out = kwargs.clone();
    let request = spec.take_request(&mut out);
    spec.resolve(&request).write_kwargs(&mut out);
    Some(Cow::Owned(out))
}

/// The delimiter a renderer must append after the generation prompt for this
/// request's mode, or `None` when the mode is unstated, `adaptive`, or the
/// switch is a kwarg the template already applies itself.
///
/// Mirrors [`resolved_kwargs`]: a renderer with no switch and no suffix
/// declares nothing, and the prompt stands as the template renders it.
#[must_use]
pub fn resolved_suffix(
    spec: Option<ReasoningSpec>,
    kwargs: Option<&Map<String, Value>>,
) -> Option<&'static str> {
    let spec = spec?;
    let mut out = kwargs.cloned().unwrap_or_default();
    let request = spec.take_request(&mut out);
    spec.resolve(&request).suffix
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen 3.8, as `families::qwen35` declares it.
    const QWEN38: ReasoningSpec =
        ReasoningSpec::flag("enable_thinking", true).with_scale(EffortScale {
            key: "reasoning_effort",
            ladder: &["low", "medium", "xhigh"],
            default: "xhigh",
            rejects_unknown: true,
            refuses_none: false,
            map: EffortMap {
                minimal: "low",
                low: "low",
                medium: "medium",
                high: "xhigh",
                xhigh: "xhigh",
            },
        });

    /// Qwen 3.5: a switch and nothing else.
    const QWEN35: ReasoningSpec = ReasoningSpec::flag("enable_thinking", true);

    /// A mode switch that defaults to `adaptive`: a third state the two
    /// words cannot name, where the template decides per turn.
    const NAMED_MODE: ReasoningSpec = ReasoningSpec {
        toggle: Toggle::Mode {
            key: keys::THINKING_MODE,
            on: "enabled",
            off: "disabled",
            default: "adaptive",
        },
        accepts: &[keys::THINKING, keys::ENABLE_THINKING],
        effort: EffortContract::None,
    };

    /// No switch, and a template that interpolates the effort
    /// word it is handed, from the few its API serves.
    const VERBATIM_EFFORT: ReasoningSpec = ReasoningSpec {
        toggle: Toggle::None,
        accepts: &[keys::THINKING, keys::ENABLE_THINKING, keys::THINKING_MODE],
        effort: EffortContract::Words(&["low", "medium", "high", "xhigh", "max"]),
    };

    fn asking(effort: Effort) -> ReasoningRequest {
        ReasoningRequest {
            enabled: None,
            effort: Some(effort),
        }
    }

    #[test]
    fn the_client_ladder_lands_where_the_template_says() {
        let got: Vec<_> = Effort::ALL
            .iter()
            .map(|effort| QWEN38.resolve(&asking(*effort)).effort)
            .collect();
        assert_eq!(
            got,
            vec![
                Some("low"),    // minimal
                Some("low"),    // low
                Some("medium"), // medium
                None,           // high -> xhigh, the default, so nothing is sent
                None,           // max  -> xhigh, likewise
            ]
        );
    }

    /// The default is never spelled out, so the common request renders exactly
    /// as it does with no kwargs at all.
    #[test]
    fn the_default_value_is_never_emitted() {
        let scale = QWEN38.effort.scale().expect("qwen 3.8 has a scale");
        assert_eq!(scale.map.get(Effort::High), scale.default);
        assert_eq!(QWEN38.resolve(&asking(Effort::High)).effort, None);
        assert_eq!(QWEN38.resolve(&ReasoningRequest::default()).effort, None);
    }

    /// The property that makes a rejecting template safe, stated at unit level;
    /// `tokenizer-models` checks it against the real templates.
    #[test]
    fn every_mapped_word_is_one_the_template_accepts() {
        let scale = QWEN38.effort.scale().expect("qwen 3.8 has a scale");
        for effort in Effort::ALL {
            assert!(
                scale.ladder.contains(&scale.map.get(effort)),
                "{effort:?} maps outside the accepted values"
            );
        }
    }

    #[test]
    fn asking_harder_never_asks_for_less() {
        let scale = QWEN38.effort.scale().expect("qwen 3.8 has a scale");
        let position = |word| {
            scale
                .ladder
                .iter()
                .position(|value| *value == word)
                .expect("an accepted value")
        };
        for pair in scale.map.in_ladder_order().windows(2) {
            assert!(
                position(pair[0]) <= position(pair[1]),
                "{:?} outranks {:?}",
                pair[0],
                pair[1]
            );
        }
    }

    #[test]
    fn a_template_without_a_scale_is_never_sent_an_effort() {
        assert_eq!(QWEN35.resolve(&asking(Effort::Low)).effort, None);
        assert_eq!(
            ReasoningSpec::NONE.resolve(&asking(Effort::Low)).effort,
            None
        );
    }

    #[test]
    fn a_template_without_a_switch_cannot_be_turned_off() {
        let off = ReasoningRequest {
            enabled: Some(false),
            effort: None,
        };
        assert_eq!(ReasoningSpec::NONE.resolve(&off).enabled, None);
        assert_eq!(QWEN35.resolve(&off).enabled, Some(false));
    }

    /// `ALL` is written by hand and every ladder sweep trusts it, so a variant
    /// listed twice or out of order would quietly narrow all of them.
    #[test]
    fn the_ladder_lists_every_level_once_in_order() {
        let mut sorted = Effort::ALL;
        sorted.sort_unstable();
        assert_eq!(Effort::ALL, sorted, "ALL must run least to most");
        for pair in Effort::ALL.windows(2) {
            assert_ne!(pair[0], pair[1], "ALL must not repeat a level");
        }
    }

    /// The client's field is read on every template, so "do not reason" works
    /// on one that has only a switch, which is four families of five.
    #[test]
    fn none_turns_thinking_off_without_a_scale() {
        for spec in [QWEN35, QWEN38] {
            let mut kwargs = Map::new();
            kwargs.insert(
                keys::REASONING_EFFORT.to_owned(),
                Value::String(NO_REASONING.to_owned()),
            );
            let request = spec.take_request(&mut kwargs);
            assert_eq!(request.enabled, Some(false));
            assert!(kwargs.is_empty(), "the client's field is consumed");

            let mut out = Map::new();
            spec.resolve(&request).write_kwargs(&mut out);
            assert_eq!(out[keys::ENABLE_THINKING], Value::Bool(false));
        }
    }

    /// An effort beside an off switch is a word the template will not read and
    /// a second cache key for one prompt.
    #[test]
    fn no_effort_is_emitted_once_thinking_is_off() {
        let resolved = QWEN38.resolve(&ReasoningRequest {
            enabled: Some(false),
            effort: Some(Effort::Low),
        });
        assert_eq!(resolved.enabled, Some(false));
        assert_eq!(resolved.effort, None);
    }

    /// A word this module cannot read reaches the template, so the template
    /// refuses it exactly as the reference does.
    #[test]
    fn an_unreadable_effort_is_left_for_the_template_to_refuse() {
        for spec in [QWEN38, QWEN35] {
            let mut kwargs = Map::new();
            kwargs.insert(
                keys::REASONING_EFFORT.to_owned(),
                Value::String("turbo".to_owned()),
            );
            let request = spec.take_request(&mut kwargs);
            assert_eq!(request.effort, None);
            assert!(
                kwargs.contains_key(keys::REASONING_EFFORT),
                "left in place for the template"
            );
        }
    }

    /// A word only the template knows, such as a third mode, is the client
    /// having already answered, so no other spelling may answer over it.
    #[test]
    fn a_word_only_the_template_knows_is_not_overwritten() {
        const NAMED_MODE: ReasoningSpec = ReasoningSpec {
            toggle: Toggle::Mode {
                key: "thinking_mode",
                on: "enabled",
                off: "disabled",
                default: "adaptive",
            },
            accepts: &["thinking", "enable_thinking"],
            effort: EffortContract::None,
        };
        for other in [
            ("thinking", Value::Bool(false)),
            ("thinking", Value::Bool(true)),
            (
                keys::REASONING_EFFORT,
                Value::String(NO_REASONING.to_owned()),
            ),
            // A level asks to think, which turns the switch on. That must not
            // become a licence to rewrite a mode the client set by hand.
            (keys::REASONING_EFFORT, Value::String("low".to_owned())),
        ] {
            let mut kwargs = Map::new();
            kwargs.insert(
                "thinking_mode".to_owned(),
                Value::String("adaptive".to_owned()),
            );
            kwargs.insert(other.0.to_owned(), other.1);
            let request = NAMED_MODE.take_request(&mut kwargs);
            NAMED_MODE.resolve(&request).write_kwargs(&mut kwargs);
            assert_eq!(
                kwargs["thinking_mode"],
                Value::String("adaptive".to_owned()),
                "{} must not decide over an explicit mode",
                other.0
            );
        }
    }

    /// Asking for a little thinking must not mean asking for none. On a
    /// template with a switch, no scale and a default of off, the level is all
    /// the client can say.
    #[test]
    fn a_stated_effort_turns_thinking_on() {
        for effort in [Effort::Minimal, Effort::Low, Effort::Medium, Effort::High] {
            let resolved = QWEN35.resolve(&ReasoningRequest {
                enabled: None,
                effort: Some(effort),
            });
            assert_eq!(resolved.enabled, Some(true), "{effort:?}");
        }
        // An explicit switch still wins over the implication.
        let resolved = QWEN35.resolve(&ReasoningRequest {
            enabled: Some(false),
            effort: Some(Effort::High),
        });
        assert_eq!(resolved.enabled, Some(false));
    }

    #[test]
    fn none_is_an_off_switch_rather_than_a_level() {
        assert_eq!(Effort::parse("none"), None);
        assert_eq!(Effort::parse("HIGH"), Some(Effort::High));
        assert_eq!(Effort::parse(" xhigh "), Some(Effort::XHigh));
        assert_eq!(Effort::parse("max"), Some(Effort::XHigh));
        assert_eq!(Effort::parse("turbo"), None);
    }

    /// Both vendor spellings of the top rung reach the same place, so a client
    /// that says `xhigh` and one that says `max` get one prompt.
    #[test]
    fn xhigh_and_max_are_one_level() {
        assert_eq!(Effort::parse("xhigh"), Effort::parse("max"));
        let scale = QWEN38.effort.scale().expect("qwen 3.8 has a scale");
        assert_eq!(scale.map.get(Effort::XHigh), "xhigh");
    }

    #[test]
    fn a_flag_toggle_writes_only_the_key_the_template_reads() {
        let mut kwargs = Map::new();
        QWEN38
            .resolve(&ReasoningRequest {
                enabled: Some(false),
                effort: None,
            })
            .write_kwargs(&mut kwargs);
        assert_eq!(kwargs["enable_thinking"], Value::Bool(false));
        // Qwen reads no other spelling, so none is written.
        assert!(!kwargs.contains_key("thinking"));
    }

    /// The level is written, and the switch it implies is not: Qwen is already
    /// on, so restating that would only split one prompt across two cache keys.
    #[test]
    fn a_stated_level_is_written_without_a_redundant_switch() {
        let mut kwargs = Map::new();
        QWEN38
            .resolve(&ReasoningRequest {
                enabled: None,
                effort: Some(Effort::Medium),
            })
            .write_kwargs(&mut kwargs);
        assert_eq!(kwargs["reasoning_effort"], Value::String("medium".into()));
        assert!(!kwargs.contains_key("enable_thinking"));
    }

    /// Qwen thinks with no kwargs at all, so saying so again would only cost a
    /// second cache entry for the same prompt.
    #[test]
    fn a_flag_equal_to_the_templates_default_is_not_written() {
        let mut kwargs = Map::new();
        QWEN38
            .resolve(&ReasoningRequest {
                enabled: Some(true),
                effort: None,
            })
            .write_kwargs(&mut kwargs);
        assert!(
            kwargs.is_empty(),
            "expected nothing written, got {kwargs:?}"
        );
    }

    /// DeepSeek V4.1, as `families::deepseek_v41` declares it.
    const EITHER: ReasoningSpec = ReasoningSpec {
        toggle: Toggle::Either {
            key: "thinking",
            default: true,
            ignored: &["thinking_mode"],
        },
        accepts: &["enable_thinking"],
        effort: EffortContract::Verbatim,
    };

    fn resolved_either(request: Value) -> Map<String, Value> {
        let request = request.as_object().expect("an object").clone();
        resolved_kwargs(Some(EITHER), Some(&request))
            .expect("kwargs in, kwargs out")
            .into_owned()
    }

    /// Any truthy spelling thinks, a present null is false, and what another family's
    /// switch is spelled as never reaches the renderer or its cache key.
    #[test]
    fn an_either_toggle_ors_its_spellings_and_drops_what_it_ignores() {
        use serde_json::json;
        let off = json!({"thinking": false}).as_object().unwrap().clone();
        let on = Map::new();
        for (request, expected) in [
            (json!({"thinking": false, "enable_thinking": true}), &on),
            (json!({"thinking": true, "enable_thinking": false}), &on),
            (json!({"thinking": false}), &off),
            (json!({"enable_thinking": false}), &off),
            (json!({"thinking": null}), &off),
            (json!({"thinking": 0, "enable_thinking": null}), &off),
            (json!({"thinking": "x"}), &on),
            (json!({"thinking_mode": "chat"}), &on),
            (json!({"thinking_mode": "enabled", "thinking": false}), &off),
            // `none` is chat whatever the flags say, and is consumed as it is for every family.
            (json!({"thinking": true, "reasoning_effort": "none"}), &off),
        ] {
            assert_eq!(&resolved_either(request.clone()), expected, "{request}");
        }
        // A level rides along verbatim beside the decision.
        assert_eq!(
            resolved_either(json!({"enable_thinking": false, "reasoning_effort": "max"})),
            json!({"thinking": false, "reasoning_effort": "max"})
                .as_object()
                .unwrap()
                .clone()
        );
    }

    #[test]
    fn a_mode_toggle_writes_the_templates_own_words() {
        const NAMED_MODE: ReasoningSpec = ReasoningSpec {
            toggle: Toggle::Mode {
                key: "thinking_mode",
                on: "enabled",
                off: "disabled",
                default: "adaptive",
            },
            accepts: &["thinking"],
            effort: EffortContract::None,
        };
        let mut kwargs = Map::new();
        NAMED_MODE
            .resolve(&ReasoningRequest {
                enabled: Some(false),
                effort: None,
            })
            .write_kwargs(&mut kwargs);
        assert_eq!(kwargs["thinking_mode"], Value::String("disabled".into()));
    }

    /// An accepted spelling reaches the same decision as the template's own
    /// key, is consumed rather than passed along, and follows Python truthiness
    /// the way the reference does.
    #[test]
    fn an_accepted_spelling_stands_in_for_the_toggle() {
        const NAMED_MODE: ReasoningSpec = ReasoningSpec {
            toggle: Toggle::Mode {
                key: "thinking_mode",
                on: "enabled",
                off: "disabled",
                default: "adaptive",
            },
            accepts: &["thinking", "enable_thinking"],
            effort: EffortContract::None,
        };
        for (value, want) in [
            (Value::Bool(true), true),
            (Value::Bool(false), false),
            // Python-falsy, which the reference reads as "do not think".
            (Value::String(String::new()), false),
            (Value::String("yes".into()), true),
        ] {
            for spelling in ["thinking", "enable_thinking"] {
                let mut kwargs = Map::new();
                kwargs.insert(spelling.to_owned(), value.clone());
                let request = NAMED_MODE.take_request(&mut kwargs);
                assert_eq!(request.enabled, Some(want), "{spelling} = {value:?}");
                assert!(kwargs.is_empty(), "{spelling} must be consumed");

                let mut out = Map::new();
                NAMED_MODE.resolve(&request).write_kwargs(&mut out);
                let mode = if want { "enabled" } else { "disabled" };
                assert_eq!(out["thinking_mode"], Value::String(mode.to_owned()));
            }
        }
    }

    /// The toggle's own key is matched strictly, so a template that tells
    /// `false` from `""` keeps doing so and the value rides through untouched.
    #[test]
    fn the_toggles_own_key_is_not_read_loosely() {
        let mut kwargs = Map::new();
        kwargs.insert("enable_thinking".to_owned(), Value::String(String::new()));
        let request = QWEN35.take_request(&mut kwargs);
        assert_eq!(request.enabled, None);
        assert!(
            kwargs.contains_key("enable_thinking"),
            "left for the template"
        );
    }

    /// Asking for a level is not a request to stop deciding. Where the
    /// renderer's default is a state the switch cannot name -- `adaptive` -- an effort alone must leave it in place, or every graded
    /// request renders as the `enabled` prompt.
    #[test]
    fn an_effort_leaves_a_default_the_switch_cannot_name() {
        for effort in Effort::ALL {
            let resolved = NAMED_MODE.resolve(&asking(effort));
            assert_eq!(
                resolved.enabled, None,
                "{effort:?} must leave `adaptive` in place"
            );
        }
    }

    /// A planner reads `effort_implies_thinking` rather than rendering, so it
    /// has to be the rule `resolve` renders by on every switch that can turn.
    #[test]
    fn effort_implies_thinking_is_the_rule_resolve_renders_by() {
        const GEMMA: ReasoningSpec = ReasoningSpec::flag("enable_thinking", false);
        const MODE_DEFAULTS_OFF: ReasoningSpec = ReasoningSpec {
            toggle: Toggle::Mode {
                key: keys::THINKING_MODE,
                on: "enabled",
                off: "disabled",
                default: "disabled",
            },
            ..NAMED_MODE
        };
        for (spec, implies) in [
            (QWEN38, true),
            (QWEN35, true),
            (GEMMA, true),
            (MODE_DEFAULTS_OFF, true),
            (NAMED_MODE, false),
            (VERBATIM_EFFORT, false),
        ] {
            assert_eq!(spec.effort_implies_thinking(), implies, "{spec:?}");
            assert_eq!(
                spec.resolve(&asking(Effort::High)).enabled == Some(true),
                implies,
                "{spec:?}"
            );
        }
    }

    /// Under a template rendering `<effort>{{ reasoning_effort }}</effort>`, the
    /// client's own spelling is what the model reads. There is no ladder to
    /// project onto and no word to reject, so the value is left where the
    /// renderer will find it -- including one this module cannot parse.
    #[test]
    fn a_verbatim_contract_hands_the_clients_own_word_to_the_renderer() {
        for word in ["minimal", "low", "medium", "high", "xhigh", "max", "brutal"] {
            let mut kwargs = Map::new();
            kwargs.insert(
                keys::REASONING_EFFORT.to_owned(),
                Value::String(word.to_owned()),
            );
            let request = VERBATIM_EFFORT.take_request(&mut kwargs);
            VERBATIM_EFFORT.resolve(&request).write_kwargs(&mut kwargs);
            assert_eq!(
                kwargs.get(keys::REASONING_EFFORT),
                Some(&Value::String(word.to_owned())),
                "{word} must reach the renderer as written"
            );
            assert!(
                !kwargs.contains_key(keys::THINKING_MODE),
                "{word} must leave the template's own default in place"
            );
        }
    }

    /// A verbatim renderer with no switch gets `none` as written, since it
    /// reads it as a level of its own; with a switch, `none` still closes
    /// thinking.
    #[test]
    fn a_verbatim_renderer_without_a_switch_reads_none_itself() {
        const NO_SWITCH: ReasoningSpec = ReasoningSpec {
            toggle: Toggle::None,
            accepts: &[],
            effort: EffortContract::Verbatim,
        };
        for word in ["none", " none ", "None"] {
            let mut kwargs = Map::new();
            kwargs.insert(
                keys::REASONING_EFFORT.to_owned(),
                Value::String(word.to_owned()),
            );
            let request = NO_SWITCH.take_request(&mut kwargs);
            assert_eq!(request.enabled, None, "{word:?}");
            NO_SWITCH.resolve(&request).write_kwargs(&mut kwargs);
            assert_eq!(
                kwargs.get(keys::REASONING_EFFORT),
                Some(&Value::String(word.to_owned())),
                "{word:?} must reach the renderer as written"
            );
        }
        let mut kwargs = Map::new();
        kwargs.insert(
            keys::REASONING_EFFORT.to_owned(),
            Value::String(NO_REASONING.to_owned()),
        );
        let request = EITHER.take_request(&mut kwargs);
        assert_eq!(request.enabled, Some(false));
        assert!(!kwargs.contains_key(keys::REASONING_EFFORT));
    }

    /// Only the listed words are served; `none` is refused as an unknown level.
    ///
    /// Turning thinking off is *not* refused under a switch toggle: the flags
    /// are consumed and the renderer closes the region itself.
    #[test]
    fn a_words_contract_refuses_other_words() {
        use serde_json::json;
        for (kwargs, refused) in [
            (json!({}), None),
            (json!({"reasoning_effort": "max", "thinking": true}), None),
            (
                json!({"thinking_mode": "adaptive", "reasoning_effort": null}),
                None,
            ),
            (
                json!({"reasoning_effort": "none"}),
                Some("reasoning_effort"),
            ),
            (json!({"thinking": false}), Some("thinking")),
            (json!({"enable_thinking": false}), Some("thinking")),
            (json!({"thinking_mode": "disabled"}), Some("thinking")),
            (
                json!({"reasoning_effort": "minimal"}),
                Some("reasoning_effort"),
            ),
            (
                json!({"reasoning_effort": "High"}),
                Some("reasoning_effort"),
            ),
            (json!({"reasoning_effort": 3}), Some("reasoning_effort")),
        ] {
            let got = VERBATIM_EFFORT.refusal(kwargs.as_object().unwrap());
            assert_eq!(got.map(|(param, _)| param), refused, "{kwargs}");
        }
        assert_eq!(
            NAMED_MODE.refusal(json!({"thinking": false}).as_object().unwrap()),
            None
        );
    }

    /// A `Suffix` switch is a kwarg the renderer applies: the word it writes is
    /// the delimiter appended after the generation prompt, so the decision is
    /// carried beside the kwargs rather than written as one.
    #[test]
    fn a_suffix_toggle_appends_its_word() {
        const NAMED_MODE: ReasoningSpec = ReasoningSpec {
            toggle: Toggle::Suffix {
                key: keys::THINKING_MODE,
                on: "enabled",
                off: "disabled",
                default: "adaptive",
                suffix_on: "<mm:think>",
                suffix_off: "</mm:think>",
            },
            accepts: &[keys::THINKING, keys::ENABLE_THINKING],
            effort: EffortContract::None,
        };
        for (enabled, want) in [
            (Some(true), Some("<mm:think>")),
            (Some(false), Some("</mm:think>")),
            (None, None),
        ] {
            let resolved = NAMED_MODE.resolve(&ReasoningRequest {
                enabled,
                effort: None,
            });
            assert_eq!(resolved.suffix, want, "{enabled:?}");
        }
        // A level picks the effort, not the mode.
        assert_eq!(
            NAMED_MODE
                .resolve(&ReasoningRequest {
                    enabled: None,
                    effort: Some(Effort::High),
                })
                .suffix,
            None
        );
    }

    /// gpt-oss has no word for "do not reason", so `none` is refused as the
    /// reference refuses it, while every level still maps onto its ladder.
    #[test]
    fn gpt_oss_refuses_none() {
        use serde_json::json;
        let gpt_oss = crate::families::checkpoints::GPT_OSS.candidates[0].reasoning;
        for (kwargs, refused) in [
            (
                json!({"reasoning_effort": "none"}),
                Some("reasoning_effort"),
            ),
            (
                json!({"reasoning_effort": " None "}),
                Some("reasoning_effort"),
            ),
            (json!({"reasoning_effort": "minimal"}), None),
            (json!({"reasoning_effort": "max"}), None),
            (json!({"thinking": false}), None),
            (json!({}), None),
        ] {
            let got = gpt_oss.refusal(kwargs.as_object().unwrap());
            assert_eq!(got.map(|(param, _)| param), refused, "{kwargs}");
        }
    }

    /// A number is refused where the renderer reads a ladder of words, as
    /// GLM-5.3's would serve one at `max`, and left for a verbatim renderer.
    #[test]
    fn a_numeric_effort_is_refused_where_the_renderer_reads_words() {
        use serde_json::json;
        let glm = crate::families::checkpoints::GLM_5_3.reasoning;
        let verbatim = crate::families::deepseek_v41::REASONING;
        let number = json!({"reasoning_effort": 0.2});
        for (spec, refused) in [
            (glm, Some("reasoning_effort")),
            (verbatim, None),
            (VERBATIM_EFFORT, Some("reasoning_effort")),
            (NAMED_MODE, None),
        ] {
            let got = spec.refusal(number.as_object().unwrap());
            assert_eq!(got.map(|(param, _)| param), refused, "{spec:?}");
        }
        // GLM-5.3 serves closed thinking as its floor level, which the number
        // would displace, so a closed request is refused too.
        assert!(
            glm.refusal(
                json!({"reasoning_effort": 0.2, "enable_thinking": false})
                    .as_object()
                    .unwrap()
            )
            .is_some()
        );
        let (_, message) = glm.refusal(number.as_object().unwrap()).unwrap();
        assert!(message.contains("low, high, max"), "{message}");
        assert_eq!(
            glm.refusal(json!({"reasoning_effort": "high"}).as_object().unwrap()),
            None
        );
    }
}

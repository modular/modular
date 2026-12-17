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
//! Whether a renderer implements a declared [`ReasoningSpec`].
//!
//! The sweeps run these over every contract in the tree, and the Universal path
//! runs them over a checkpoint's own template when it loads, before trusting a
//! declared shape with that template's kwargs. One implementation serves both,
//! so a property the tests hold is exactly the one a load enforces.

use std::fmt;

use serde_json::{Map, Value, json};
use tokenizer_core::reasoning::{
    Effort, EffortContract, ReasoningRequest, ReasoningSpec, Toggle, keys,
};

/// What a renderer emits for one set of kwargs, or the refusal it raised.
///
/// Only ever compared, never parsed: a Jinja template answers with rendered
/// text and a hand-framed encoder with token ids.
pub(crate) type Emitted = Result<String, String>;

/// A renderer, reduced to what these checks need from one.
pub(crate) type Emit<'a> = dyn Fn(&Map<String, Value>) -> Emitted + 'a;

/// A way the renderer and the declaration disagree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Violation(String);

impl fmt::Display for Violation {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

/// A value no renderer can plausibly special-case, used to tell one that
/// ignores what it does not recognize from one that rejects it.
const UNRECOGNIZED: &str = "__tokenizer_spec_probe__";

/// A key no renderer reads, standing in for "no kwarg" where a probe needs the
/// thinking switch set and nothing else.
const ABSENT: &str = "_absent";

/// Every word a client might send for a level, the synonym included.
const CLIENT_WORDS: [&str; 6] = ["minimal", "low", "medium", "high", "xhigh", "max"];

/// Runs every property below, stopping at the first the renderer breaks.
pub(crate) fn check(spec: &ReasoningSpec, emit: &Emit<'_>) -> Result<(), Violation> {
    map_stays_on_the_ladder(spec)?;
    every_rung_is_reachable(spec)?;
    no_map_gives_less_for_more(spec)?;
    a_toggle_changes_the_prompt(spec, emit)?;
    the_toggle_default_is_silent(spec, emit)?;
    a_renderer_with_no_switch_ignores_what_it_consumes(spec, emit)?;
    a_renderer_with_no_effort_setting_ignores_it(spec, emit)?;
    a_verbatim_renderer_reads_the_word(spec, emit)?;
    every_rung_renders_distinctly(spec, emit)?;
    the_scale_default_is_silent(spec, emit)?;
    rejects_unknown_matches(spec, emit)?;
    accepted_spellings_are_translated(spec, emit)?;
    no_request_is_rejected(spec, emit)
}

/// `kwargs` carrying one key.
pub(crate) fn one(key: &str, value: Value) -> Map<String, Value> {
    let mut kwargs = Map::new();
    kwargs.insert(key.to_owned(), value);
    kwargs
}

/// `kwargs` carrying one key, with thinking switched on where there is a switch.
///
/// An effort block is normally guarded on thinking being on, and templates
/// disagree about whether that is the default (Qwen's is on, Gemma's is off),
/// so a probe that left the switch alone would exercise the block on one
/// template and silently skip it on the other.
fn with_thinking_on(spec: &ReasoningSpec, key: &str, value: Value) -> Map<String, Value> {
    let mut kwargs = one(key, value);
    if let Some(kwarg) = spec.toggle.as_kwarg() {
        kwargs.insert(kwarg.key.to_owned(), kwarg.on.to_json());
    }
    kwargs
}

fn rendered(emit: &Emit<'_>, kwargs: &Map<String, Value>, what: &str) -> Result<String, Violation> {
    emit(kwargs).map_err(|err| Violation(format!("{what} was rejected: {err}")))
}

/// Every word a renderer could be sent has to be a word it accepts. This is
/// the property that makes `rejects_unknown` safe rather than merely recorded.
pub(crate) fn map_stays_on_the_ladder(spec: &ReasoningSpec) -> Result<(), Violation> {
    let Some(scale) = spec.effort.scale() else {
        return Ok(());
    };
    if !scale.ladder.contains(&scale.default) {
        return Err(Violation(format!(
            "default {:?} is not one of the declared values",
            scale.default
        )));
    }
    for effort in Effort::ALL {
        let word = scale.map.get(effort);
        if !scale.ladder.contains(&word) {
            return Err(Violation(format!(
                "{effort:?} maps to {word:?}, which is not one of the accepted values {:?}",
                scale.ladder
            )));
        }
    }
    Ok(())
}

/// Every value a renderer accepts must be reachable by some client request.
///
/// A value nothing maps to is a setting no caller can ask for. It also catches
/// what the client ladder cannot express: a renderer accepting `xhigh` and
/// `max` as *different* settings would strand one of them here, because both
/// client spellings mean one level.
pub(crate) fn every_rung_is_reachable(spec: &ReasoningSpec) -> Result<(), Violation> {
    let Some(scale) = spec.effort.scale() else {
        return Ok(());
    };
    let reachable = scale.map.in_ladder_order();
    match scale.ladder.iter().find(|value| !reachable.contains(value)) {
        Some(value) => Err(Violation(format!(
            "the renderer accepts {value:?} but no client request produces it"
        ))),
        None => Ok(()),
    }
}

/// Asking for more thinking must never render as less. A map is written by
/// hand, so this is the one mistake worth making impossible to land.
pub(crate) fn no_map_gives_less_for_more(spec: &ReasoningSpec) -> Result<(), Violation> {
    let Some(scale) = spec.effort.scale() else {
        return Ok(());
    };
    let rank = |word: &str| scale.ladder.iter().position(|value| *value == word);
    for pair in scale.map.in_ladder_order().windows(2) {
        if rank(pair[0]) > rank(pair[1]) {
            return Err(Violation(format!("{:?} maps above {:?}", pair[0], pair[1])));
        }
    }
    Ok(())
}

/// A declared switch has to actually switch something, or a client asking not
/// to think is being quietly ignored.
pub(crate) fn a_toggle_changes_the_prompt(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    let Some(kwarg) = spec.toggle.as_kwarg() else {
        return Ok(());
    };
    // A `Suffix` renderer writes the delimiter into the prompt itself, so the
    // template's own text is deliberately identical for every mode.
    if matches!(spec.toggle, Toggle::Suffix { .. }) {
        return Ok(());
    }
    let thinking = rendered(emit, &one(kwarg.key, kwarg.on.to_json()), "toggle on")?;
    let not_thinking = rendered(emit, &one(kwarg.key, kwarg.off.to_json()), "toggle off")?;
    if thinking == not_thinking {
        return Err(Violation(format!(
            "{:?} is declared a switch but changes nothing",
            kwarg.key
        )));
    }
    Ok(())
}

/// The switch's declared default has to render the same as leaving it out,
/// because [`ReasoningSpec::resolve`] omits a switch that would only restate
/// it. Same rule as an effort equal to its scale's default.
pub(crate) fn the_toggle_default_is_silent(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    let Some(kwarg) = spec.toggle.as_kwarg() else {
        return Ok(());
    };
    let bare = rendered(emit, &Map::new(), "rendering bare")?;
    let explicit = rendered(
        emit,
        &one(kwarg.key, kwarg.default.to_json()),
        "the default",
    )?;
    if bare != explicit {
        return Err(Violation(format!(
            "{:?} is declared the default for {:?} but renders differently from \
             passing nothing",
            kwarg.default, kwarg.key
        )));
    }
    Ok(())
}

/// A renderer with no switch consumes its accepted spellings and writes nothing
/// back, so it must not read them.
///
/// A [`Toggle::Suffix`] renderer is the same from the template's side: the
/// delimiter is appended after the render, so a template that reads the kwarg
/// itself would apply the mode twice, and is not this contract.
pub(crate) fn a_renderer_with_no_switch_ignores_what_it_consumes(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    if spec.toggle.can_switch() && !matches!(spec.toggle, Toggle::Suffix { .. }) {
        return Ok(());
    }
    let bare = rendered(emit, &Map::new(), "rendering bare")?;
    let toggle_key = spec.toggle.as_kwarg().map(|kwarg| kwarg.key);
    for accepted in toggle_key.into_iter().chain(spec.accepts.iter().copied()) {
        for value in [
            json!(true),
            json!(false),
            json!("enabled"),
            json!("disabled"),
        ] {
            if rendered(emit, &one(accepted, value.clone()), accepted)? != bare {
                return Err(Violation(format!(
                    "{accepted}={value} changes the prompt, but no switch is declared"
                )));
            }
        }
    }
    Ok(())
}

/// A renderer that declares no effort setting must not read `reasoning_effort`.
///
/// The client's field is consumed on a renderer with no contract for it, so one
/// that read it anyway would quietly lose it. Every client word is tried,
/// because a template can fold most of them onto its default and single out
/// one: GLM-5.2 renders every word but `high` as `max`.
pub(crate) fn a_renderer_with_no_effort_setting_ignores_it(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    if spec.effort != EffortContract::None {
        return Ok(());
    }
    let bare = rendered(
        emit,
        &with_thinking_on(spec, ABSENT, Value::Null),
        "rendering bare",
    )?;
    for word in CLIENT_WORDS {
        let kwargs = with_thinking_on(spec, keys::REASONING_EFFORT, json!(word));
        if rendered(emit, &kwargs, word)? != bare {
            return Err(Violation(format!(
                "the renderer reads `reasoning_effort` ({word:?} changes the prompt) \
                 but declares no scale, so resolving would drop a value it uses"
            )));
        }
    }
    Ok(())
}

/// A renderer that declares a verbatim contract must actually read the word.
///
/// `Verbatim` is what leaves the client's value in the kwargs. Declared on a
/// template that ignores the key, it would strand a kwarg the renderer never
/// reads, splitting one prompt across as many cache entries as there are
/// spellings.
///
/// A renderer may refuse a word (DeepSeek V4.1's reference asserts on
/// `medium`), render its default word exactly as saying nothing, and give two
/// words one meaning (`xhigh` is `high`), so none of those count against it.
/// What it may not do is render every accepted word alike: at least two
/// different prompts must come out of the words it accepts.
pub(crate) fn a_verbatim_renderer_reads_the_word(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    if !spec.effort.is_verbatim() {
        return Ok(());
    }
    let mut prompts: Vec<String> = Vec::new();
    for word in CLIENT_WORDS {
        let kwargs = with_thinking_on(spec, keys::REASONING_EFFORT, json!(word));
        if let Ok(prompt) = emit(&kwargs)
            && !prompts.contains(&prompt)
        {
            prompts.push(prompt);
        }
    }
    if prompts.len() < 2 {
        return Err(Violation(format!(
            "declares a verbatim effort contract but {:?} give {} distinct prompt(s), \
             so the value would ride along unread",
            CLIENT_WORDS,
            prompts.len()
        )));
    }
    Ok(())
}

/// Every value the scale lists renders, and no two of them render the same
/// prompt. A value that changes nothing is not a setting, it is a typo.
pub(crate) fn every_rung_renders_distinctly(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    let Some(scale) = spec.effort.scale() else {
        return Ok(());
    };
    let mut seen: Vec<(&str, String)> = Vec::new();
    for value in scale.ladder {
        let prompt = rendered(
            emit,
            &with_thinking_on(spec, scale.key, json!(value)),
            value,
        )?;
        if let Some((other, _)) = seen.iter().find(|(_, earlier)| *earlier == prompt) {
            return Err(Violation(format!(
                "{value:?} and {other:?} render the same prompt, so one of them is not \
                 a real setting"
            )));
        }
        seen.push((value, prompt));
    }
    Ok(())
}

/// The declared default is what the renderer falls back to, so naming it
/// explicitly must change nothing. This is what lets `resolve` leave the
/// default unsaid and keep an ordinary request byte-identical.
pub(crate) fn the_scale_default_is_silent(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    let Some(scale) = spec.effort.scale() else {
        return Ok(());
    };
    let bare = rendered(
        emit,
        &with_thinking_on(spec, ABSENT, Value::Null),
        "rendering bare",
    )?;
    let explicit = rendered(
        emit,
        &with_thinking_on(spec, scale.key, json!(scale.default)),
        "the default",
    )?;
    if bare != explicit {
        return Err(Violation(format!(
            "{:?} is declared the default but renders differently from passing nothing",
            scale.default
        )));
    }
    Ok(())
}

/// `rejects_unknown` is recorded rather than consulted at run time, so nothing
/// but this check would notice it going stale.
pub(crate) fn rejects_unknown_matches(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    let Some(scale) = spec.effort.scale() else {
        return Ok(());
    };
    let refused = emit(&with_thinking_on(spec, scale.key, json!(UNRECOGNIZED))).is_err();
    if refused != scale.rejects_unknown {
        return Err(Violation(format!(
            "declared rejects_unknown = {}, but an unrecognized value {}",
            scale.rejects_unknown,
            if refused {
                "was rejected"
            } else {
                "rendered fine"
            }
        )));
    }
    Ok(())
}

/// An accepted spelling is translated away, so it must never survive into the
/// kwargs a renderer is handed.
pub(crate) fn accepted_spellings_are_translated(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    for accepted in spec.accepts {
        let mut kwargs = one(accepted, json!(true));
        let request = spec.take_request(&mut kwargs);
        spec.resolve(&request).write_kwargs(&mut kwargs);
        if kwargs.contains_key(*accepted) {
            return Err(Violation(format!(
                "{accepted:?} is an input spelling but reached the renderer"
            )));
        }
        rendered(emit, &kwargs, accepted)?;
    }
    Ok(())
}

/// The property the rest of the stack leans on: whatever a client asks for, the
/// renderer gets a word it declared, and rendering it cannot fail.
pub(crate) fn no_request_is_rejected(
    spec: &ReasoningSpec,
    emit: &Emit<'_>,
) -> Result<(), Violation> {
    for effort in Effort::ALL {
        for enabled in [None, Some(true), Some(false)] {
            let resolved = spec.resolve(&ReasoningRequest {
                enabled,
                effort: Some(effort),
            });
            let mut kwargs = Map::new();
            resolved.write_kwargs(&mut kwargs);
            emit(&kwargs).map_err(|err| {
                Violation(format!(
                    "{effort:?} with enabled={enabled:?} resolved to {kwargs:?}, which the \
                     renderer rejected: {err}"
                ))
            })?;
        }
    }
    Ok(())
}

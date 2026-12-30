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

//! Reasoning-intent resolution for a request against a validated [`FormatSpec`].
//!
//! This module resolves reasoning only; reasoning-prefix capability checks
//! live in the `plan_constraints` front door, which knows the tool choice and
//! schema.

use formatspec_wire::TokenId;

use crate::spec::{FormatSpec, Marker, PromptStart, ReasoningDef, ReasoningDefault};

/// The request-level reasoning intent.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningIntent {
    On,
    Off,
    Adaptive,
    Unspecified,
}

/// The resolved reasoning decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReasoningMode {
    On,
    Off,
    Adaptive,
}

/// Where a request's prompt came from and it gates how the initial reasoning state
/// is resolved.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptOrigin {
    /// Rendered by the model's certified chat template. The reverse prompt-tail
    /// scan refines the contract; a marker-less tail keeps the trusted contract.
    CertifiedTemplate,
    /// Rendered by a caller-supplied template the host vouched is compatible. The
    /// conservative contract value is used without a certified-marker scan.
    CustomTemplate,
    /// Caller-supplied token ids, with no template to certify. The tail scan or a
    /// caller-provided explicit state resolves the state, else an ambiguous
    /// request fails closed.
    Pretokenized,
}

/// Whether generation begins inside an open reasoning block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InitialReasoningState {
    /// Generation starts inside an open reasoning block.
    Active,
    /// Generation starts outside reasoning.
    Inactive,
    /// The model decides per turn whether to open a reasoning block.
    ModelDecides,
}

/// The rendered-prompt facts the resolver reads.
#[derive(Debug, Clone, Copy)]
pub struct PromptContext<'a> {
    /// The prompt's token ids; the reverse scan inspects only the tail.
    pub token_ids: &'a [u32],
    pub origin: PromptOrigin,
    /// A caller-resolved initial state that overrides derivation: the caller
    /// supplied marker evidence FormatSpec must not re-derive.
    pub explicit_initial_state: Option<InitialReasoningState>,
}

/// The resolved reasoning plan: the one value [`resolve_reasoning`] produces, fed
/// to both the grammar fold and the parser seed so they cannot drift.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedReasoning {
    pub mode: ReasoningMode,
    pub initial_state: InitialReasoningState,
}

/// A fail-closed reasoning-resolution failure: FormatSpec refuses to guess an
/// initial reasoning state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[non_exhaustive]
pub enum ReasoningResolveError {
    /// A pretokenized prompt whose initial reasoning state cannot be resolved from
    /// marker evidence or a caller-provided explicit state.
    #[error(
        "pretokenized prompt has an ambiguous initial reasoning state: no \
         reasoning marker in the prompt tail and no explicit state supplied"
    )]
    AmbiguousPretokenizedState,
    /// An explicit `ModelDecides` initial state under a decided `On`/`Off` mode:
    /// per-turn choice is what `Adaptive` means, so a decided request cannot
    /// start there.
    #[error("explicit ModelDecides initial state contradicts decided reasoning mode {0:?}")]
    IncoherentModelDecides(ReasoningMode),
    /// An explicit `Active` or `ModelDecides` state asserted against a spec with
    /// no reasoning channel: there is no region to be inside and nothing for the
    /// model to decide.
    #[error(
        "explicit initial reasoning state {0:?} asserted against a spec with no reasoning channel"
    )]
    ExplicitStateWithoutReasoningChannel(InitialReasoningState),
}

/// Trailing prompt tokens the reverse scan inspects before giving up. A prefilled
/// reasoning open/close sits at the very tail of the generation prompt, so a few
/// hundred tokens is ample and bounds the scan to O(cap) on a marker-less prompt.
const REASONING_SCAN_CAP: usize = 512;

/// Resolves the request's reasoning intent and prompt context into the single
/// [`ResolvedReasoning`] the grammar fold and the parser seed both read.
///
/// A `spec` with no reasoning channel resolves to `{ Off, Inactive }`.
/// Otherwise the request `intent` resolves against the
/// certified `reasoning.default`; a present [`PromptContext::explicit_initial_state`]
/// overrides the derived initial state.
///
/// # Errors
///
/// Returns [`ReasoningResolveError::AmbiguousPretokenizedState`] when a
/// pretokenized prompt's initial state cannot be resolved without guessing, and
/// [`ReasoningResolveError::IncoherentModelDecides`] /
/// [`ReasoningResolveError::ExplicitStateWithoutReasoningChannel`] when a
/// caller-supplied explicit state contradicts the resolution.
pub fn resolve_reasoning(
    spec: &FormatSpec,
    intent: ReasoningIntent,
    prompt: &PromptContext<'_>,
) -> Result<ResolvedReasoning, ReasoningResolveError> {
    let Some(reasoning) = spec.reasoning() else {
        // No reasoning channel: nothing can be open and nothing to decide, so
        // an explicit state asserting otherwise is a caller contradiction.
        if let Some(state) = prompt.explicit_initial_state
            && !matches!(state, InitialReasoningState::Inactive)
        {
            return Err(ReasoningResolveError::ExplicitStateWithoutReasoningChannel(
                state,
            ));
        }
        return Ok(ResolvedReasoning {
            mode: ReasoningMode::Off,
            initial_state: InitialReasoningState::Inactive,
        });
    };
    let mode = resolve_mode(reasoning.default, intent);
    let initial_state = match prompt.explicit_initial_state {
        Some(InitialReasoningState::ModelDecides) if !matches!(mode, ReasoningMode::Adaptive) => {
            return Err(ReasoningResolveError::IncoherentModelDecides(mode));
        }
        Some(state) => state,
        None => resolve_initial_state(spec, reasoning, mode, prompt.token_ids, prompt.origin)?,
    };
    Ok(ResolvedReasoning {
        mode,
        initial_state,
    })
}

/// The request intent resolved to a mode, falling back to the template default
/// when the request leaves reasoning unspecified.
fn resolve_mode(default: ReasoningDefault, intent: ReasoningIntent) -> ReasoningMode {
    match intent {
        ReasoningIntent::On => ReasoningMode::On,
        ReasoningIntent::Off => ReasoningMode::Off,
        ReasoningIntent::Adaptive => ReasoningMode::Adaptive,
        ReasoningIntent::Unspecified => match default {
            ReasoningDefault::On => ReasoningMode::On,
            ReasoningDefault::Off => ReasoningMode::Off,
            ReasoningDefault::Adaptive => ReasoningMode::Adaptive,
        },
    }
}

/// Resolves whether generation begins inside a reasoning block, per prompt
/// origin. `Adaptive` is `ModelDecides`; otherwise the certified contract (an
/// `On` + prefilled-open template begins in-region, else outside) is refined by
/// the reverse prompt-tail scan for the origins that carry real prompt evidence.
fn resolve_initial_state(
    spec: &FormatSpec,
    reasoning: &ReasoningDef,
    mode: ReasoningMode,
    token_ids: &[u32],
    origin: PromptOrigin,
) -> Result<InitialReasoningState, ReasoningResolveError> {
    if matches!(mode, ReasoningMode::Adaptive) {
        return Ok(InitialReasoningState::ModelDecides);
    }
    // The certified contract, which the actual prompt tail can refine for a
    // resumed turn: `On` + prefilled-open begins in-region; `Off`, or `On` with a
    // model-emitted opener, begins outside. `On` against a `ModelDecides`
    // template also begins outside: such a template never prefills an opener,
    // forced-on or not.
    let contract = if matches!(mode, ReasoningMode::On)
        && matches!(reasoning.prompt_start, PromptStart::PrefilledWhenOn)
    {
        InitialReasoningState::Active
    } else {
        InitialReasoningState::Inactive
    };
    match origin {
        PromptOrigin::CertifiedTemplate => {
            Ok(scan_prompt_tail(spec, reasoning, token_ids).unwrap_or(contract))
        }
        PromptOrigin::CustomTemplate => Ok(contract),
        PromptOrigin::Pretokenized => match scan_prompt_tail(spec, reasoning, token_ids) {
            Some(state) => Ok(state),
            None if matches!(contract, InitialReasoningState::Active) => {
                Err(ReasoningResolveError::AmbiguousPretokenizedState)
            }
            None => Ok(contract),
        },
    }
}

/// Bounded reverse scan of the prompt tail for the nearest state-resolving
/// marker id: a reasoning open testifies `Active`; a reasoning close or any
/// [`exit_markers`] entry testifies `Inactive` (the reasoning grammar excludes
/// frame markers in-region, and on channel models a call begin closes reasoning
/// implicitly). A marker matches by its [`Marker::prompt_id`], so a text marker
/// testifies only when its document declares one. `None` when nothing
/// resolvable appears in the window.
fn scan_prompt_tail(
    spec: &FormatSpec,
    reasoning: &ReasoningDef,
    token_ids: &[u32],
) -> Option<InitialReasoningState> {
    let pair = reasoning.open.prompt_id().zip(reasoning.close.prompt_id());
    let open_is_qualified = !reasoning.strip_prefix.is_empty();
    for &tok in token_ids.iter().rev().take(REASONING_SCAN_CAP) {
        let id = TokenId(tok);
        if let Some((open, close)) = pair {
            if id == open {
                return (!open_is_qualified).then_some(InitialReasoningState::Active);
            }
            if id == close {
                return Some(InitialReasoningState::Inactive);
            }
        }
        if is_exit_marker(spec, id) {
            return Some(InitialReasoningState::Inactive);
        }
    }
    None
}

/// The markers whose arrival means the model left the reasoning channel: the
/// call frame, the section frame, and the turn terminators. A separator or a
/// string delimiter is interior to a call body, so neither is one.
///
/// Deliberately narrower than [`FormatSpec::markers`], which the crate calls the
/// structural markers and which also carries the reasoning delimiters and the
/// string delimiter.
pub(crate) fn exit_markers(
    spec: &FormatSpec,
    include_call_markers: bool,
) -> impl Iterator<Item = &Marker> {
    // A document with `exit_on_call_markers: false` keeps its reasoning
    // channel open across the call frame: only the terminators end it, so
    // a DSML calls block quoted inside a thought stays reasoning (the
    // reference behavior; V4.1 is the one document that sets it).
    let call_markers =
        include_call_markers && spec.reasoning().is_none_or(|r| r.exit_on_call_markers);
    [
        call_markers.then_some(spec.call_begin()),
        call_markers.then_some(spec.call_end()),
        call_markers.then(|| spec.section_begin()).flatten(),
        call_markers.then(|| spec.section_end()).flatten(),
    ]
    .into_iter()
    .flatten()
    .chain(spec.terminators())
}

/// Whether a prompt's token `id` spells one of the spec's [`exit_markers`].
fn is_exit_marker(spec: &FormatSpec, id: TokenId) -> bool {
    exit_markers(spec, true).any(|m| m.prompt_id() == Some(id))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::spec::{ArgumentSyntax, CallShape, Delivery, Marker, NameLayout, Section};

    /// Id-delivered marker ids, so the scan can match them.
    const REASON_OPEN: u32 = 100;
    const REASON_CLOSE: u32 = 101;
    const CALL_BEGIN: u32 = 48;
    const CALL_END: u32 = 49;

    /// An id-span spec with the given reasoning channel.
    fn id_spec_with(reasoning: ReasoningDef) -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(CALL_BEGIN, "<call>"),
                end: Marker::id(CALL_END, "</call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(Delivery::Id { string_delim: None })
            .reasoning(reasoning)
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("id reasoning spec is valid")
    }

    /// An id-span spec with dedicated (unqualified) reasoning markers and a
    /// configurable reasoning contract.
    fn id_spec(default: ReasoningDefault, prompt_start: PromptStart) -> FormatSpec {
        id_spec_with(ReasoningDef {
            open: Marker::id(REASON_OPEN, "<think>"),
            close: Marker::id(REASON_CLOSE, "</think>"),
            strip_prefix: String::new(),
            strip_suffix: String::new(),
            close_suffix: String::new(),
            close_suffix_optional: false,
            exit_on_call_markers: true,
            default,
            prompt_start,
        })
    }

    /// A gemma-style channel spec: the reasoning-open id is qualified by the
    /// `thought\n` header, so the same id opens non-reasoning channels too.
    fn channel_spec(default: ReasoningDefault, prompt_start: PromptStart) -> FormatSpec {
        id_spec_with(ReasoningDef {
            open: Marker::id(REASON_OPEN, "<|channel>"),
            close: Marker::id(REASON_CLOSE, "<channel|>"),
            strip_prefix: "thought\n".to_string(),
            strip_suffix: String::new(),
            close_suffix: String::new(),
            close_suffix_optional: false,
            exit_on_call_markers: true,
            default,
            prompt_start,
        })
    }

    /// A spec with no reasoning channel.
    fn non_reasoning_spec() -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text("<tool_call>"),
                end: Marker::text("</tool_call>"),
                section: None,
                sep: None,
                name_layout: NameLayout::JsonObject {
                    name_key: "name".to_string(),
                    args_key: "arguments".to_string(),
                },
            })
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .argument_syntax(ArgumentSyntax::Json)
            .build()
            .expect("non-reasoning spec is valid")
    }

    fn resolve(
        spec: &FormatSpec,
        intent: ReasoningIntent,
        tail: &[u32],
        origin: PromptOrigin,
    ) -> Result<ResolvedReasoning, ReasoningResolveError> {
        resolve_reasoning(
            spec,
            intent,
            &PromptContext {
                token_ids: tail,
                origin,
                explicit_initial_state: None,
            },
        )
    }

    #[test]
    fn intent_resolves_to_the_matching_mode() {
        let spec = id_spec(ReasoningDefault::Off, PromptStart::ModelEmitsOpen);
        for (intent, mode) in [
            (ReasoningIntent::On, ReasoningMode::On),
            (ReasoningIntent::Off, ReasoningMode::Off),
            (ReasoningIntent::Adaptive, ReasoningMode::Adaptive),
        ] {
            let r = resolve(&spec, intent, &[], PromptOrigin::CertifiedTemplate).unwrap();
            assert_eq!(r.mode, mode, "{intent:?}");
        }
    }

    #[test]
    fn unspecified_falls_back_to_the_template_default() {
        for (default, mode) in [
            (ReasoningDefault::On, ReasoningMode::On),
            (ReasoningDefault::Off, ReasoningMode::Off),
            (ReasoningDefault::Adaptive, ReasoningMode::Adaptive),
        ] {
            let spec = id_spec(default, PromptStart::ModelEmitsOpen);
            let r = resolve(
                &spec,
                ReasoningIntent::Unspecified,
                &[],
                PromptOrigin::CertifiedTemplate,
            )
            .unwrap();
            assert_eq!(r.mode, mode, "{default:?}");
        }
    }

    #[test]
    fn adaptive_is_first_class_not_dropped_to_off() {
        // Adaptive resolves to Adaptive/ModelDecides and ignores the tail scan.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        let r = resolve(
            &spec,
            ReasoningIntent::Adaptive,
            &[REASON_OPEN],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.mode, ReasoningMode::Adaptive);
        assert_eq!(r.initial_state, InitialReasoningState::ModelDecides);
    }

    #[test]
    fn starts_active_only_when_on_and_prefilled_open() {
        // On + prefilled open begins in-region.
        let prefilled = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        assert_eq!(
            resolve(
                &prefilled,
                ReasoningIntent::On,
                &[],
                PromptOrigin::CustomTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Active
        );
        // On but the model emits its own opener -> begins outside.
        let model_emits = id_spec(ReasoningDefault::Off, PromptStart::ModelEmitsOpen);
        assert_eq!(
            resolve(
                &model_emits,
                ReasoningIntent::On,
                &[],
                PromptOrigin::CustomTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Inactive
        );
        // Off begins outside regardless of prompt_start.
        assert_eq!(
            resolve(
                &prefilled,
                ReasoningIntent::Off,
                &[],
                PromptOrigin::CustomTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Inactive
        );
    }

    #[test]
    fn certified_scan_flips_to_active_on_an_unclosed_open() {
        // Off contract is Inactive, but a tail ending in an unclosed reasoning
        // open means generation resumes in-region: the actual prompt state wins.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        assert_eq!(
            resolve(
                &spec,
                ReasoningIntent::Off,
                &[],
                PromptOrigin::CertifiedTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Inactive
        );
        let r = resolve(
            &spec,
            ReasoningIntent::Off,
            &[7, 8, REASON_OPEN],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Active);
    }

    #[test]
    fn certified_scan_flips_to_inactive_on_a_balanced_close() {
        // On + prefilled contract is Active, but a balanced open..close tail means
        // the prior reasoning turn ended: the nearest marker wins.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        assert_eq!(
            resolve(
                &spec,
                ReasoningIntent::On,
                &[],
                PromptOrigin::CertifiedTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Active
        );
        let r = resolve(
            &spec,
            ReasoningIntent::On,
            &[REASON_OPEN, 42, REASON_CLOSE],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn custom_template_is_not_scanned() {
        // An unclosed-open tail does not flip a custom-template origin: no
        // certified-marker scan runs, so the contract value is kept.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        let r = resolve(
            &spec,
            ReasoningIntent::Off,
            &[REASON_OPEN],
            PromptOrigin::CustomTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn text_reasoning_markers_are_not_scanned() {
        // The synthetic testmodel has id delivery but text-delivered reasoning
        // markers, so the id scan short-circuits and no tail flips the contract.
        let spec = crate::testing::synthetic_spec();
        let r = resolve(
            &spec,
            ReasoningIntent::On,
            &[7, 8, 9],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Active);
    }

    /// A text-delivered, MiMo-shaped spec whose markers declare the ids a
    /// tokenized prompt spells them with. Its contract starts outside the
    /// block, so only the scan can say a prompt prefilled the opener.
    fn prompt_id_spec() -> FormatSpec {
        FormatSpec::builder()
            .call(CallShape {
                begin: Marker::text_with_prompt_id("<tool_call>", CALL_BEGIN),
                end: Marker::text_with_prompt_id("</tool_call>", CALL_END),
                section: None,
                sep: None,
                name_layout: NameLayout::FunctionTag {
                    open_prefix: "<function=".to_string(),
                    open_suffix: ">".to_string(),
                    close: "</function>".to_string(),
                },
            })
            .delivery(Delivery::Text {
                drop_markers: Vec::new(),
            })
            .reasoning(ReasoningDef {
                open: Marker::text_with_prompt_id("<think>", REASON_OPEN),
                close: Marker::text_with_prompt_id("</think>", REASON_CLOSE),
                strip_prefix: String::new(),
                strip_suffix: String::new(),
                close_suffix: String::new(),
                close_suffix_optional: false,
                exit_on_call_markers: true,
                default: ReasoningDefault::On,
                prompt_start: PromptStart::ModelEmitsOpen,
            })
            .argument_syntax(ArgumentSyntax::ParameterTags)
            .terminators(vec![Marker::text_with_prompt_id("<|im_end|>", TURN_END)])
            .build()
            .expect("text spec with prompt ids is valid")
    }

    const TURN_END: u32 = 52;

    #[test]
    fn a_text_markers_prompt_id_testifies_like_a_token_id() {
        use InitialReasoningState::{Active, Inactive};
        let spec = prompt_id_spec();
        for origin in [PromptOrigin::CertifiedTemplate, PromptOrigin::Pretokenized] {
            for (tail, state) in [
                (&[7, 8][..], Inactive),
                (&[7, REASON_OPEN][..], Active),
                (&[REASON_OPEN, 7, REASON_CLOSE][..], Inactive),
                (&[REASON_OPEN, 7, CALL_BEGIN][..], Inactive),
                // A `<think>` a user typed sits behind the turn end that closed
                // their message.
                (&[REASON_OPEN, 7, TURN_END, 8, 9][..], Inactive),
            ] {
                let r = resolve(&spec, ReasoningIntent::Unspecified, tail, origin).unwrap();
                assert_eq!(r.initial_state, state, "{tail:?} from {origin:?}");
            }
        }
    }

    #[test]
    fn pretokenized_ambiguous_active_contract_fails_closed() {
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        // Active contract, no marker evidence -> ambiguous, fails closed.
        let err = resolve(
            &spec,
            ReasoningIntent::On,
            &[7, 8, 9],
            PromptOrigin::Pretokenized,
        )
        .unwrap_err();
        assert_eq!(err, ReasoningResolveError::AmbiguousPretokenizedState);
        // Marker evidence resolves it in either direction.
        let ok = resolve(
            &spec,
            ReasoningIntent::On,
            &[REASON_CLOSE],
            PromptOrigin::Pretokenized,
        )
        .unwrap();
        assert_eq!(ok.initial_state, InitialReasoningState::Inactive);
        let ok = resolve(
            &spec,
            ReasoningIntent::On,
            &[REASON_OPEN],
            PromptOrigin::Pretokenized,
        )
        .unwrap();
        assert_eq!(ok.initial_state, InitialReasoningState::Active);
        // An Inactive contract (reasoning off) is unambiguous -> no reject.
        let off = resolve(
            &spec,
            ReasoningIntent::Off,
            &[7, 8, 9],
            PromptOrigin::Pretokenized,
        )
        .unwrap();
        assert_eq!(off.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn on_with_model_decides_template_starts_inactive() {
        // A ModelDecides template never prefills an opener, so a forced-On
        // request begins outside reasoning.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::ModelDecides);
        let r = resolve(
            &spec,
            ReasoningIntent::On,
            &[],
            PromptOrigin::CustomTemplate,
        )
        .unwrap();
        assert_eq!(r.mode, ReasoningMode::On);
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn one_sided_id_reasoning_pair_does_not_testify() {
        let spec = id_spec_with(ReasoningDef {
            open: Marker::id(REASON_OPEN, "<think>"),
            close: Marker::text("</think>"),
            strip_prefix: String::new(),
            strip_suffix: String::new(),
            close_suffix: String::new(),
            close_suffix_optional: false,
            exit_on_call_markers: true,
            default: ReasoningDefault::Off,
            prompt_start: PromptStart::PrefilledWhenOn,
        });
        let r = resolve(
            &spec,
            ReasoningIntent::Off,
            &[REASON_OPEN],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn structural_evidence_works_without_an_id_reasoning_pair() {
        let spec = id_spec_with(ReasoningDef {
            open: Marker::text("<think>"),
            close: Marker::text("</think>"),
            strip_prefix: String::new(),
            strip_suffix: String::new(),
            close_suffix: String::new(),
            close_suffix_optional: false,
            exit_on_call_markers: true,
            default: ReasoningDefault::Off,
            prompt_start: PromptStart::PrefilledWhenOn,
        });
        let r = resolve(
            &spec,
            ReasoningIntent::On,
            &[7, CALL_BEGIN],
            PromptOrigin::Pretokenized,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
        let err = resolve(
            &spec,
            ReasoningIntent::On,
            &[7, 8],
            PromptOrigin::Pretokenized,
        )
        .unwrap_err();
        assert_eq!(err, ReasoningResolveError::AmbiguousPretokenizedState);
    }

    #[test]
    fn qualified_open_cannot_testify_active() {
        // A channel-qualified open id may open a non-reasoning channel: the
        // contract is kept (certified) or the request fails closed.
        let spec = channel_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        let r = resolve(
            &spec,
            ReasoningIntent::Off,
            &[7, REASON_OPEN],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
        let err = resolve(
            &spec,
            ReasoningIntent::On,
            &[7, REASON_OPEN],
            PromptOrigin::Pretokenized,
        )
        .unwrap_err();
        assert_eq!(err, ReasoningResolveError::AmbiguousPretokenizedState);
        // The close is not channel-qualified: after any channel close, generation
        // sits outside every channel, so it still testifies.
        let ok = resolve(
            &spec,
            ReasoningIntent::On,
            &[REASON_CLOSE],
            PromptOrigin::Pretokenized,
        )
        .unwrap();
        assert_eq!(ok.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn exit_marker_testifies_inactive() {
        // Reasoning can end implicitly at a call begin.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        let r = resolve(
            &spec,
            ReasoningIntent::On,
            &[REASON_OPEN, 7, CALL_BEGIN],
            PromptOrigin::Pretokenized,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
        // A reasoning block reopened after a call still wins as the nearest
        // marker.
        let r = resolve(
            &spec,
            ReasoningIntent::On,
            &[CALL_END, 7, REASON_OPEN],
            PromptOrigin::CertifiedTemplate,
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Active);
    }

    #[test]
    fn section_and_terminator_markers_testify_inactive() {
        const SECTION_BEGIN: u32 = 50;
        const SECTION_END: u32 = 51;
        const TERMINATOR: u32 = 52;
        let spec = FormatSpec::builder()
            .call(CallShape {
                begin: Marker::id(CALL_BEGIN, "<call>"),
                end: Marker::id(CALL_END, "</call>"),
                section: Some(Section {
                    begin: Marker::id(SECTION_BEGIN, "<calls>"),
                    end: Marker::id(SECTION_END, "</calls>"),
                }),
                sep: None,
                name_layout: NameLayout::Prefixed {
                    prefix: "call:".to_string(),
                    open: "{".to_string(),
                    close: "}".to_string(),
                },
            })
            .delivery(Delivery::Id { string_delim: None })
            .reasoning(ReasoningDef {
                open: Marker::id(REASON_OPEN, "<think>"),
                close: Marker::id(REASON_CLOSE, "</think>"),
                strip_prefix: String::new(),
                strip_suffix: String::new(),
                close_suffix: String::new(),
                close_suffix_optional: false,
                exit_on_call_markers: true,
                default: ReasoningDefault::Off,
                prompt_start: PromptStart::PrefilledWhenOn,
            })
            .argument_syntax(ArgumentSyntax::Json)
            .terminators(vec![Marker::id(TERMINATOR, "<end_of_turn>")])
            .build()
            .expect("sectioned reasoning spec is valid");
        for marker in [SECTION_BEGIN, SECTION_END, TERMINATOR] {
            let r = resolve(
                &spec,
                ReasoningIntent::On,
                &[REASON_OPEN, 7, marker],
                PromptOrigin::Pretokenized,
            )
            .unwrap();
            assert_eq!(r.initial_state, InitialReasoningState::Inactive, "{marker}");
        }
    }

    #[test]
    fn scan_stops_at_the_cap() {
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        // A marker exactly at the cap boundary is still scanned and flips the
        // Off contract to Active.
        let mut tail = vec![7u32; REASONING_SCAN_CAP];
        tail[0] = REASON_OPEN;
        assert_eq!(
            resolve(
                &spec,
                ReasoningIntent::Off,
                &tail,
                PromptOrigin::CertifiedTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Active
        );
        let mut tail = vec![7u32; REASONING_SCAN_CAP + 1];
        tail[0] = REASON_OPEN;
        assert_eq!(
            resolve(
                &spec,
                ReasoningIntent::Off,
                &tail,
                PromptOrigin::CertifiedTemplate
            )
            .unwrap()
            .initial_state,
            InitialReasoningState::Inactive
        );
    }

    #[test]
    fn explicit_model_decides_requires_adaptive_mode() {
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        let explicit = |state| PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: Some(state),
        };
        let err = resolve_reasoning(
            &spec,
            ReasoningIntent::On,
            &explicit(InitialReasoningState::ModelDecides),
        )
        .unwrap_err();
        assert_eq!(
            err,
            ReasoningResolveError::IncoherentModelDecides(ReasoningMode::On)
        );
        for state in [
            InitialReasoningState::ModelDecides,
            InitialReasoningState::Active,
        ] {
            let r = resolve_reasoning(&spec, ReasoningIntent::Adaptive, &explicit(state)).unwrap();
            assert_eq!(r.mode, ReasoningMode::Adaptive);
            assert_eq!(r.initial_state, state);
        }
    }

    #[test]
    fn explicit_state_against_non_reasoning_spec_fails_closed() {
        let spec = non_reasoning_spec();
        let explicit = |state| PromptContext {
            token_ids: &[],
            origin: PromptOrigin::Pretokenized,
            explicit_initial_state: Some(state),
        };
        for state in [
            InitialReasoningState::Active,
            InitialReasoningState::ModelDecides,
        ] {
            let err = resolve_reasoning(&spec, ReasoningIntent::Unspecified, &explicit(state))
                .unwrap_err();
            assert_eq!(
                err,
                ReasoningResolveError::ExplicitStateWithoutReasoningChannel(state)
            );
        }
        // Inactive matches the only possible state and passes.
        let r = resolve_reasoning(
            &spec,
            ReasoningIntent::Unspecified,
            &explicit(InitialReasoningState::Inactive),
        )
        .unwrap();
        assert_eq!(r.mode, ReasoningMode::Off);
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
    }

    #[test]
    fn explicit_initial_state_overrides_derivation() {
        // The contract would be Active and a pretokenized prompt without evidence
        // would otherwise reject.
        let spec = id_spec(ReasoningDefault::Off, PromptStart::PrefilledWhenOn);
        let r = resolve_reasoning(
            &spec,
            ReasoningIntent::On,
            &PromptContext {
                token_ids: &[7, 8, 9],
                origin: PromptOrigin::Pretokenized,
                explicit_initial_state: Some(InitialReasoningState::Inactive),
            },
        )
        .unwrap();
        assert_eq!(r.initial_state, InitialReasoningState::Inactive);
        // { Off, Active } is legal: a resumed prompt can sit inside an open
        // block while the request turns reasoning off.
        let r = resolve_reasoning(
            &spec,
            ReasoningIntent::Off,
            &PromptContext {
                token_ids: &[],
                origin: PromptOrigin::Pretokenized,
                explicit_initial_state: Some(InitialReasoningState::Active),
            },
        )
        .unwrap();
        assert_eq!(r.mode, ReasoningMode::Off);
        assert_eq!(r.initial_state, InitialReasoningState::Active);
    }

    #[test]
    fn non_reasoning_spec_resolves_off_and_inactive() {
        // No reasoning channel: Off/Inactive for every intent, and a reasoning
        // open in the tail cannot make it ambiguous.
        let spec = non_reasoning_spec();
        for intent in [
            ReasoningIntent::On,
            ReasoningIntent::Adaptive,
            ReasoningIntent::Unspecified,
        ] {
            let r = resolve(&spec, intent, &[REASON_OPEN], PromptOrigin::Pretokenized).unwrap();
            assert_eq!(r.mode, ReasoningMode::Off, "{intent:?}");
            assert_eq!(
                r.initial_state,
                InitialReasoningState::Inactive,
                "{intent:?}"
            );
        }
    }
}

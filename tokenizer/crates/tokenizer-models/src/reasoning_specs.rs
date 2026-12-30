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
//! Checks every declared [`ReasoningSpec`] against the renderer it describes,
//! whether that is a vendored chat template or a family framed in Rust.
//!
//! A declaration can be wrong, or go stale when a checkpoint ships a new
//! template, so every one is exercised rather than trusted. That is what lets
//! the rest of the stack treat [`ReasoningSpec::resolve`] as authoritative, and
//! what tells whoever brings up the next model that they got the contract
//! wrong. The templates are vendored and byte-pinned by the family specs, so
//! one cannot change without either that pin or these assertions failing.

use minijinja::{Environment, context};
use serde_json::{Map, Value, json};
use tokenizer_core::{
    families::{
        FAMILIES,
        checkpoints::{CHECKPOINTS, Candidate, DefaultEffect, KwargDefault},
    },
    reasoning::{
        EffortContract, EffortMap, EffortScale, ReasoningSpec, Toggle, keys, resolved_kwargs,
    },
};

use crate::{
    ChatTokenizer,
    raw::{RawContent, RawMessage},
    reasoning_check::{self as check, Emit, Emitted, Violation},
    universal::{UniversalFraming, contract_for, detect_switch, select_contract},
    whole_prompt::WholePromptFraming,
};

/// One user turn and nothing else: the smallest prompt that still renders, with
/// no system message or tools to trip a template's own validation and be
/// mistaken for a rejected effort value.
fn render(template: &str, kwargs: &Map<String, Value>) -> Result<String, minijinja::Error> {
    let mut env = Environment::new();
    env.set_trim_blocks(true);
    env.set_lstrip_blocks(true);
    env.set_unknown_method_callback(minijinja_contrib::pycompat::unknown_method_callback);
    env.add_function(
        "raise_exception",
        |msg: String| -> Result<minijinja::value::Value, minijinja::Error> {
            Err(minijinja::Error::new(
                minijinja::ErrorKind::InvalidOperation,
                msg,
            ))
        },
    );
    env.add_filter("tojson", crate::universal::tojson_filter);
    env.add_filter("string", |value: minijinja::Value| value.to_string());
    let unwrapped = crate::universal::unwrap_generation_blocks(template);
    let template = env.template_from_str(&unwrapped)?;
    let messages = json!([{ "role": "user", "content": "hi" }]);
    template.render(context! {
        messages => messages,
        add_generation_prompt => true,
        ..minijinja::Value::from_serialize(crate::template_json::TemplateMap(kwargs))
    })
}

/// A checkpoint template, rendered in the environment the Universal path
/// renders a checkpoint's own template in.
fn render_checkpoint(template: &str, kwargs: &Map<String, Value>) -> Emitted {
    let env = crate::universal::universal_environment();
    let unwrapped = crate::universal::unwrap_generation_blocks(template);
    let template = env
        .template_from_str(&unwrapped)
        .map_err(|err| err.to_string())?;
    let messages = json!([{ "role": "user", "content": "hi" }]);
    template
        .render(context! {
            messages => messages,
            add_generation_prompt => true,
            ..minijinja::Value::from_serialize(crate::template_json::TemplateMap(kwargs))
        })
        .map_err(|err| err.to_string())
}

/// The reference template a checkpoint candidate was declared from, vendored
/// so the sweeps verify it without the Hub.
fn checkpoint_template(label: &str) -> Option<&'static str> {
    match label {
        "glm-5.1" => Some(include_str!(
            "../testdata/checkpoint_templates/glm-5.1.jinja"
        )),
        "glm-5.2" => Some(include_str!(
            "../testdata/checkpoint_templates/glm-5.2.jinja"
        )),
        "glm-5.3" => Some(include_str!(
            "../testdata/checkpoint_templates/glm-5.3.jinja"
        )),
        "gpt-oss" => Some(include_str!(
            "../testdata/checkpoint_templates/gpt-oss.jinja"
        )),
        "mistral-large4" => Some(crate::testing::vendored_template(
            &tokenizer_core::families::mistral_large4::MISTRAL_LARGE4,
            "mistral-large4",
        )),
        _ => None,
    }
}

/// A reference template for a checkpoint nothing declares a contract for, kept
/// to show what switch detection finds in one.
fn undeclared_template(name: &str) -> &'static str {
    match name {
        "qwen3" => include_str!("../testdata/checkpoint_templates/qwen3.jinja"),
        "granite-3.2" => include_str!("../testdata/checkpoint_templates/granite-3.2.jinja"),
        "nemotron-3-nano" => {
            include_str!("../testdata/checkpoint_templates/nemotron-3-nano.jinja")
        }
        _ => panic!("no undeclared template {name:?}"),
    }
}

/// One declaration and the renderer it describes.
struct Subject {
    family: &'static str,
    label: &'static str,
    spec: ReasoningSpec,
    emit: Box<Emit<'static>>,
}

/// One user turn, as the caller hands it over.
fn one_turn() -> [RawMessage<'static>; 1] {
    [RawMessage {
        role: "user",
        content: Some(RawContent::Text("hi")),
        name: None,
        reasoning_content: None,
        tool_call_id: None,
        tool_calls: Vec::new(),
    }]
}

/// Drives a hand-framed family through the borrowed request path, which is the only
/// one of its entry points that takes kwargs at all.
fn encoded(mut tok: impl ChatTokenizer, kwargs: &Map<String, Value>) -> Emitted {
    tok.encode_chat(&one_turn(), None, true, Some(kwargs))
        .map(|ids| format!("{ids:?}"))
        .map_err(|code| format!("encode refused with code {code}"))
}

/// Every family framed in Rust, paired with a way to run it.
///
/// Kept beside [`FAMILIES`] by `every_template_less_family_is_exercised`, so a
/// new one cannot be declared without being checked.
fn hand_framed() -> Vec<Subject> {
    use tokenizer_core::families as f;
    let mut subjects = vec![
        Subject {
            family: f::deepseek_v41::DEEPSEEK_V41.name,
            label: "native",
            spec: f::deepseek_v41::DEEPSEEK_V41.reasoning,
            emit: Box::new(|kwargs| encoded(crate::deepseek_v41::DeepSeekV41::new(), kwargs)),
        },
        Subject {
            family: f::deepseek_v4::DEEPSEEK_V4.name,
            label: "native",
            spec: f::deepseek_v4::DEEPSEEK_V4.reasoning,
            emit: Box::new(|kwargs| encoded(crate::deepseek_v4::DeepSeekV4::new(), kwargs)),
        },
        Subject {
            family: f::kimi_k3::KIMI_K3.name,
            label: "native",
            spec: f::kimi_k3::KIMI_K3.reasoning,
            emit: Box::new(|kwargs| encoded(crate::kimi_k3::KimiK3::new(), kwargs)),
        },
        Subject {
            family: f::kimi_k25::KIMI_K25.name,
            label: "native",
            spec: f::kimi_k25::KIMI_K25.reasoning,
            emit: Box::new(|kwargs| encoded(crate::kimi_k25::KimiK25::new(), kwargs)),
        },
        // K2.6 renders K2.5's template plus `preserve_thinking`, under K2.5's
        // contract.
        Subject {
            family: f::kimi_k25::KIMI_K25.name,
            label: "k2.6",
            spec: f::kimi_k25::KIMI_K25.reasoning,
            emit: Box::new(|kwargs| {
                encoded(
                    crate::kimi_k25::KimiK25::new().with_flavor(crate::kimi_k25::Flavor::K26),
                    kwargs,
                )
            }),
        },
        // K2.7 shares K2.5's family spec but not its framing or its contract,
        // so it is registered on its own under its match label.
        Subject {
            family: "kimi-k2.7",
            label: "native",
            spec: ReasoningSpec::NONE,
            emit: Box::new(|kwargs| encoded(crate::kimi_k25::KimiK27::new(), kwargs)),
        },
        Subject {
            family: f::kimi_k2::KIMI_K2.name,
            label: "native",
            spec: f::kimi_k2::KIMI_K2.reasoning,
            emit: Box::new(|kwargs| encoded(crate::kimi_k2::KimiK2::new(), kwargs)),
        },
    ];
    subjects.extend(deepseek_flavors());
    subjects
}

/// Every DeepSeek flavor, each under the contract its framing reports. The
/// two V3-line family specs are only tokenizer tables here: which of them a
/// flavor encodes with says nothing about which kwargs its template reads.
fn deepseek_flavors() -> impl Iterator<Item = Subject> {
    use crate::deepseek_v3::{DeepSeekV3, Flavor};
    [
        ("v3", Flavor::V3),
        ("v3-0324", Flavor::V3_0324),
        ("v3.1", Flavor::V3_1),
        ("v3.1-terminus", Flavor::Terminus),
        ("v3.2-exp", Flavor::V32Exp),
        ("v3.2", Flavor::V32),
        ("r1", Flavor::R1),
        ("r1-0528", Flavor::R1_0528),
        ("r1-0528-v2", Flavor::R1_0528V2),
    ]
    .into_iter()
    .map(|(label, flavor)| Subject {
        family: tokenizer_core::families::deepseek_v3::DEEPSEEK_V3.name,
        label,
        spec: flavor.reasoning(),
        emit: Box::new(move |kwargs| encoded(DeepSeekV3::new().with_flavor(flavor), kwargs)),
    })
}

/// Every declaration in the tree, with a way to exercise it.
///
/// A family framed in Rust ships no template, so it comes from
/// [`hand_framed`] rather than from `family.templates`, and a checkpoint
/// candidate is checked against the vendored template it was read from.
/// Leaving one out is how a hand-written contract goes unchecked: a
/// declaration nobody runs is a comment.
fn declared() -> Vec<Subject> {
    let mut subjects: Vec<Subject> = FAMILIES
        .iter()
        .flat_map(|family| {
            family.templates.iter().map(move |template| Subject {
                family: family.name,
                label: template.label,
                spec: template.reasoning.unwrap_or(family.reasoning),
                emit: Box::new(move |kwargs| {
                    render(
                        crate::testing::vendored_template(family, template.label),
                        kwargs,
                    )
                    .map_err(|err| err.to_string())
                }),
            })
        })
        .collect();
    subjects.extend(hand_framed());
    subjects.extend(CHECKPOINTS.iter().flat_map(|rule| {
        rule.candidates.iter().filter_map(move |candidate| {
            let template = checkpoint_template(candidate.label)?;
            Some(Subject {
                family: rule.name,
                label: candidate.label,
                spec: candidate.reasoning,
                emit: Box::new(move |kwargs| render_checkpoint(template, kwargs)),
            })
        })
    }));
    subjects
}

/// Runs one property over every declaration, naming the one that breaks it.
fn sweep(property: impl Fn(&ReasoningSpec, &Emit<'_>) -> Result<(), Violation>) {
    for Subject {
        family,
        label,
        spec,
        emit,
    } in declared()
    {
        if let Err(violation) = property(&spec, &*emit) {
            panic!("{family}/{label}: {violation}");
        }
    }
}

/// A family with no template is only reached through [`hand_framed`], so one
/// missing from that list is a declaration none of these sweeps ever sees.
#[test]
fn every_template_less_family_is_exercised() {
    let exercised: Vec<&str> = hand_framed().iter().map(|s| s.family).collect();
    for family in FAMILIES.iter().filter(|f| f.templates.is_empty()) {
        assert!(
            exercised.contains(&family.name),
            "{} ships no template and is not in hand_framed(), so its contract \
             is unchecked",
            family.name
        );
    }
}

/// A checkpoint candidate without its vendored template is never swept.
#[test]
fn every_checkpoint_candidate_is_exercised() {
    for rule in CHECKPOINTS {
        for candidate in rule.candidates {
            assert!(
                checkpoint_template(candidate.label).is_some(),
                "{}/{} has no vendored template, so its contract is unchecked",
                rule.name,
                candidate.label
            );
        }
    }
}

/// Loading takes the first candidate a checkpoint's template verifies against,
/// so every candidate must fail against every other template it sits beside,
/// or the order it is listed in would be deciding the contract.
#[test]
fn each_checkpoint_template_verifies_only_its_own_candidate() {
    for rule in CHECKPOINTS {
        for owner in rule.candidates {
            let template = checkpoint_template(owner.label).expect("checked above");
            let emit = |kwargs: &Map<String, Value>| render_checkpoint(template, kwargs);
            for candidate in rule.candidates {
                let verdict = check::check(&candidate.reasoning, &emit);
                assert_eq!(
                    verdict.is_ok(),
                    candidate.label == owner.label,
                    "{}'s template against the {} contract: {verdict:?}",
                    owner.label,
                    candidate.label
                );
            }
        }
    }
}

/// The checkpoint candidate declared under `label`.
fn candidate(label: &str) -> &'static Candidate {
    CHECKPOINTS
        .iter()
        .flat_map(|rule| rule.candidates.iter())
        .find(|candidate| candidate.label == label)
        .expect("declared")
}

/// Selection end to end, per served name: the right contract for each GLM
/// template, and none when a template matches no declaration.
#[test]
fn a_checkpoint_gets_the_contract_its_template_implements() {
    for (model, label) in [
        ("zai-org/GLM-5.1-FP8", "glm-5.1"),
        ("nvidia/GLM-5.2-NVFP4", "glm-5.2"),
        ("zai-org/GLM-5.3", "glm-5.3"),
        ("openai/gpt-oss-120b", "gpt-oss"),
        ("mistralai/Mistral-Large-4-1T-A52B-NVFP4", "mistral-large4"),
    ] {
        let template = checkpoint_template(label).expect("vendored");
        let expected = Some(candidate(label).reasoning);
        assert_eq!(
            UniversalFraming::from_templates(model, template, None).reasoning(),
            expected,
            "{model}"
        );
        // A tool_use variant that renders as the default does changes nothing.
        assert_eq!(
            UniversalFraming::from_templates(model, template, Some(template)).reasoning(),
            expected,
            "{model} with a matching tool_use variant"
        );
    }
    // A GLM name on a template no candidate describes keeps passing through.
    assert_eq!(
        UniversalFraming::from_templates("zai-org/GLM-9", llama_template(), None).reasoning(),
        None
    );
}

fn llama_template() -> &'static str {
    crate::testing::vendored_template(&tokenizer_core::families::llama3::LLAMA3, "standard")
}

/// A tool request renders through the `tool_use` variant, so a contract only
/// the default template implements would translate those requests for a
/// template that reads none of it. Either variant disagreeing keeps the
/// checkpoint on pass-through.
#[test]
fn a_contract_must_hold_for_the_tool_use_variant_too() {
    let glm = checkpoint_template("glm-5.3").expect("vendored");
    for (chat, tool_use) in [(glm, llama_template()), (llama_template(), glm)] {
        assert_eq!(
            UniversalFraming::from_templates("zai-org/GLM-5.3", chat, Some(tool_use)).reasoning(),
            None
        );
    }
}

/// gpt-oss prints today's date, and selection compares separate renders, so a
/// load that straddled midnight UTC used to fail every check and leave the
/// checkpoint untranslated.
#[test]
fn selection_does_not_see_the_date_change() {
    let template = checkpoint_template("gpt-oss").expect("vendored");
    let a_day_per_render = |kwargs: &Map<String, Value>| {
        let emitted = render_checkpoint(template, kwargs);
        crate::strftime::advance_clock(86_400);
        emitted
    };
    let gpt_oss = candidate("gpt-oss").reasoning;
    assert!(
        check::check(&gpt_oss, &a_day_per_render).is_err(),
        "the unpinned checks must see the date move, or this test proves nothing"
    );
    assert_eq!(
        select_contract("openai/gpt-oss-120b", &[&a_day_per_render]).map(|c| c.reasoning),
        Some(gpt_oss)
    );
}

/// A checkpoint's prompt for one client level, through the candidate `label`.
fn checkpoint_prompt(label: &str, effort: &str) -> String {
    let candidate = candidate(label);
    let request = check::one(keys::REASONING_EFFORT, json!(effort));
    let kwargs =
        resolved_kwargs(Some(candidate.reasoning), Some(&request)).expect("kwargs were given");
    let template = checkpoint_template(label).expect("vendored");
    render_checkpoint(template, &kwargs).expect("renders")
}

/// What a client's level becomes on each checkpoint, through the contract its
/// template selects. Before these contracts the words passed through, and
/// GLM-5.2 rendered `low` and `medium` as its maximum effort.
#[test]
fn each_checkpoint_renders_a_clients_level_as_its_template_means_it() {
    let cases: &[(&str, &str, &str)] = &[
        ("glm-5.2", "none", "<think></think>"),
        ("glm-5.2", "minimal", "Reasoning Effort: High"),
        ("glm-5.2", "low", "Reasoning Effort: High"),
        ("glm-5.2", "medium", "Reasoning Effort: High"),
        ("glm-5.2", "high", "Reasoning Effort: High"),
        ("glm-5.2", "xhigh", "Reasoning Effort: Max"),
        ("glm-5.3", "none", "Reasoning Effort: Low"),
        ("glm-5.3", "minimal", "Reasoning Effort: Low"),
        ("glm-5.3", "low", "Reasoning Effort: Low"),
        ("glm-5.3", "medium", "Reasoning Effort: High"),
        ("glm-5.3", "high", "Reasoning Effort: High"),
        ("glm-5.3", "xhigh", "Reasoning Effort: Max"),
        ("glm-5.1", "none", "<|assistant|></think>"),
        ("gpt-oss", "none", "Reasoning: low"),
        ("gpt-oss", "minimal", "Reasoning: low"),
        ("gpt-oss", "medium", "Reasoning: medium"),
        ("gpt-oss", "xhigh", "Reasoning: high"),
    ];
    for (label, effort, expected) in cases {
        let prompt = checkpoint_prompt(label, effort);
        assert!(
            prompt.contains(expected),
            "{label} with {effort:?} rendered {prompt:?}"
        );
    }
    // GLM-5.2 drops its effort line along with thinking.
    let prompt = checkpoint_prompt("glm-5.2", "none");
    assert!(!prompt.contains("Reasoning Effort"), "{prompt:?}");
}

/// Every shipped template's hand-written contract is ground truth for the
/// detector: it must find exactly the declared switch where the contract is a
/// plain one, and nothing where the template reads effort or a mode, or has no
/// switch. A family declared switch-less whose template has one fails here.
#[test]
fn the_detector_agrees_with_every_declared_template() {
    for family in FAMILIES {
        for template in family.templates {
            let spec = template.reasoning.unwrap_or(family.reasoning);
            let plain_switch = matches!(spec.toggle, Toggle::Flag { .. })
                && spec.effort == EffortContract::None
                && spec.accepts.is_empty();
            let source = crate::testing::vendored_template(family, template.label);
            let detected =
                detect_switch(&[&|kwargs| render(source, kwargs).map_err(|err| err.to_string())]);
            assert_eq!(
                detected,
                plain_switch.then_some(spec),
                "{}/{}",
                family.name,
                template.label
            );
        }
    }
}

/// What detection finds in templates nobody declared: the switch, its key and
/// what silence means, or nothing when the template also reads an effort.
#[test]
fn the_detector_finds_the_switch_in_undeclared_templates() {
    for (name, expected) in [
        (
            "qwen3",
            Some(ReasoningSpec::flag(keys::ENABLE_THINKING, true)),
        ),
        (
            "granite-3.2",
            Some(ReasoningSpec::flag(keys::THINKING, false)),
        ),
        (
            "nemotron-3-nano",
            Some(ReasoningSpec::flag(keys::ENABLE_THINKING, true)),
        ),
    ] {
        let template = undeclared_template(name);
        assert_eq!(
            detect_switch(&[&|kwargs| render_checkpoint(template, kwargs)]),
            expected,
            "{name}"
        );
    }
    // GLM-5.2 has a switch but also reads an effort ladder detection cannot
    // name, and gpt-oss has no switch at all.
    for label in ["glm-5.2", "gpt-oss"] {
        let template = checkpoint_template(label).expect("vendored");
        assert_eq!(
            detect_switch(&[&|kwargs| render_checkpoint(template, kwargs)]),
            None,
            "{label}"
        );
    }
}

/// A declared contract outranks detection, which only fills in for templates
/// nothing declares.
#[test]
fn a_declared_contract_outranks_a_detected_switch() {
    let template = checkpoint_template("glm-5.1").expect("vendored");
    let probe = |kwargs: &Map<String, Value>| render_checkpoint(template, kwargs);
    let declared = contract_for("zai-org/GLM-5.1-FP8", &[&probe]).expect("declared");
    assert_eq!(declared.label, "glm-5.1");
    assert_eq!(declared.reasoning, candidate("glm-5.1").reasoning);
    let detected = contract_for("someone/unnamed-model", &[&probe]).expect("detected");
    assert_eq!(
        detected.reasoning,
        ReasoningSpec::flag(keys::ENABLE_THINKING, true)
    );
    assert!(
        detected.defaults.is_empty(),
        "nothing declared the template"
    );
}

/// The client ladder above, through the `glm5` fast path rather than Universal: the
/// two share GLM-5.3's contract, and a word MAX Serve has already mapped onto a rung
/// comes through unchanged, so translating twice is harmless.
#[test]
fn the_glm5_fast_path_renders_a_clients_level_as_the_checkpoint_does() {
    let prompt = |effort: &str| {
        let kwargs = check::one(keys::REASONING_EFFORT, json!(effort));
        let ids = crate::testing::template_encoder(
            &tokenizer_core::families::glm5::GLM5,
            "glm-5.3",
            crate::cache::Config::default(),
        )
        .encode_messages(
            &[crate::glm5::Message::new("user", "hi")],
            None,
            true,
            Some(&kwargs),
        )
        .expect("encodes");
        tokenizer_core::glm5::glm5().decode_with(&ids, false)
    };
    for (effort, expected) in [
        ("none", "Reasoning Effort: Low"),
        ("minimal", "Reasoning Effort: Low"),
        ("low", "Reasoning Effort: Low"),
        ("medium", "Reasoning Effort: High"),
        ("high", "Reasoning Effort: High"),
        ("xhigh", "Reasoning Effort: Max"),
        ("max", "Reasoning Effort: Max"),
        ("bogus", "Reasoning Effort: Max"),
    ] {
        let ours = prompt(effort);
        assert!(ours.contains(expected), "{effort:?} rendered {ours:?}");
        assert_eq!(ours, checkpoint_prompt_for("glm-5.3", effort), "{effort:?}");
    }
}

/// [`checkpoint_prompt`] around the fast path's one user turn, as text.
fn checkpoint_prompt_for(label: &str, effort: &str) -> String {
    let candidate = candidate(label);
    let request = check::one(keys::REASONING_EFFORT, json!(effort));
    let mut kwargs = resolved_kwargs(Some(candidate.reasoning), Some(&request))
        .expect("kwargs were given")
        .into_owned();
    for default in candidate.defaults {
        kwargs.insert(default.key.to_owned(), json!(default.value));
    }
    render_checkpoint(checkpoint_template(label).expect("vendored"), &kwargs).expect("renders")
}

/// Every GLM template drops an earlier turn's reasoning for
/// `clear_thinking=true`, and 5.1's and 5.2's do when it is unset. Through the
/// encoder every one keeps it unless the client clears it.
#[test]
fn glm_keeps_earlier_reasoning_unless_the_client_clears_it() {
    use crate::{cache::Config, universal::Message, whole_prompt::WholePromptEncoder};
    for (label, model) in [
        ("glm-5.1", "zai-org/GLM-5.1"),
        ("glm-5.2", "zai-org/GLM-5.2"),
        ("glm-5.3", "zai-org/GLM-5.3"),
    ] {
        let template = checkpoint_template(label).expect("vendored");
        let mut encoder = WholePromptEncoder::from_framing(
            UniversalFraming::from_templates(model, template, None),
            Config::default(),
        );
        let mut answer = Message::new("assistant", "A1");
        answer.reasoning_content = Some("R1".to_owned());
        let messages = [
            Message::new("user", "Q1"),
            answer,
            Message::new("user", "Q2"),
        ];
        let mut prompt = |client: Value| {
            let ids = encoder
                .encode_messages(&messages, None, true, client.as_object())
                .expect("encodes");
            encoder.decode_result(&ids, false).into_string()
        };
        for client in [json!({}), json!({ "clear_thinking": false })] {
            let kept = prompt(client);
            assert!(kept.contains("<think>R1</think>A1"), "{label} {kept:?}");
        }
        let cleared = prompt(json!({ "clear_thinking": true }));
        assert!(!cleared.contains("R1"), "{label} {cleared:?}");
    }
}

/// A template that still verifies against a GLM reasoning contract but no
/// longer keeps earlier reasoning for `clear_thinking=false` keeps the
/// contract and loses the default, rather than having a kwarg set whose
/// effect nothing checked.
#[test]
fn a_default_the_template_does_not_honor_is_dropped() {
    for (label, model) in [
        ("glm-5.1", "zai-org/GLM-5.1"),
        ("glm-5.2", "zai-org/GLM-5.2"),
        ("glm-5.3", "zai-org/GLM-5.3"),
    ] {
        let glm = checkpoint_template(label).expect("vendored");
        let reasoning = candidate(label).reasoning;
        let honored = UniversalFraming::from_templates(model, glm, None);
        assert_eq!(honored.reasoning(), Some(reasoning), "{label}");
        assert_eq!(
            honored.kwarg_defaults(),
            candidate(label).defaults,
            "{label}"
        );
        let mut drifted = vec![
            // Its meaning inverted, so `false` drops the reasoning.
            glm.replace("not clear_thinking", "clear_thinking"),
        ];
        if label != "glm-5.3" {
            // The kwarg renamed away, so these templates fall back to clearing.
            drifted.push(glm.replace("clear_thinking", "keep_history"));
        }
        for drifted in &drifted {
            assert_ne!(drifted, glm, "{label}");
            let framing = UniversalFraming::from_templates(model, drifted, None);
            assert_eq!(framing.reasoning(), Some(reasoning), "{label}");
            assert!(framing.kwarg_defaults().is_empty(), "{label}");
        }
        // A tool_use variant that does not honor it is enough to drop it.
        let framing = UniversalFraming::from_templates(model, glm, Some(&drifted[0]));
        assert!(framing.kwarg_defaults().is_empty(), "{label}");
    }
}

/// Every GLM checkpoint keeps earlier reasoning by default; no other contract
/// defaults anything.
#[test]
fn only_glm_defaults_a_kwarg() {
    for rule in CHECKPOINTS {
        for candidate in rule.candidates {
            let expected: &[KwargDefault] = if candidate.label.starts_with("glm-") {
                &[KwargDefault {
                    key: "clear_thinking",
                    value: false,
                    effect: DefaultEffect::KeepsEarlierReasoning,
                }]
            } else {
                &[]
            };
            assert_eq!(candidate.defaults, expected, "{}", candidate.label);
        }
    }
}

/// A detected switch is held to the same bar as a declared contract: a
/// `tool_use` variant that does not implement it keeps the checkpoint on
/// pass-through.
#[test]
fn a_detected_switch_must_hold_for_the_tool_use_variant_too() {
    let qwen3 = undeclared_template("qwen3");
    let detected = Some(ReasoningSpec::flag(keys::ENABLE_THINKING, true));
    let with =
        |tool_use| UniversalFraming::from_templates("someone/unnamed-model", qwen3, tool_use);
    assert_eq!(with(None).reasoning(), detected);
    assert_eq!(with(Some(qwen3)).reasoning(), detected);
    assert_eq!(with(Some(llama_template())).reasoning(), None);
}

/// The two things detection is for: `none` reaching a switch that defaults on,
/// and a level turning on a switch that defaults off. The second is what
/// forwarding the level instead of guessing a flag would otherwise have lost.
#[test]
fn a_detected_switch_carries_the_clients_level() {
    let prompt = |name: &str, effort: &str| {
        let template = undeclared_template(name);
        let probe = |kwargs: &Map<String, Value>| render_checkpoint(template, kwargs);
        let spec = detect_switch(&[&probe]).expect("detected");
        let request = check::one(keys::REASONING_EFFORT, json!(effort));
        let kwargs = resolved_kwargs(Some(spec), Some(&request)).expect("kwargs were given");
        (
            probe(&kwargs).expect("renders"),
            probe(&Map::new()).expect("renders"),
        )
    };
    let (off, bare) = prompt("qwen3", "none");
    assert_ne!(
        off, bare,
        "Qwen3 thinks by default, and none turns that off"
    );
    assert!(off.ends_with("<think>\n\n</think>\n\n"), "{off:?}");
    let (on, bare) = prompt("granite-3.2", "high");
    assert_ne!(
        on, bare,
        "Granite does not think by default, and a level turns it on"
    );
    let (low, _) = prompt("granite-3.2", "low");
    assert_eq!(low, on, "a switch with no scale renders every level alike");
}

/// A renderer that declares no effort setting must not read `reasoning_effort`.
#[test]
fn a_renderer_without_an_effort_setting_ignores_the_clients_effort() {
    sweep(check::a_renderer_with_no_effort_setting_ignores_it);
}

/// A renderer that declares a verbatim contract must read the word.
#[test]
fn a_verbatim_renderer_reads_the_words_it_accepts() {
    sweep(check::a_verbatim_renderer_reads_the_word);
}

/// The verbatim check still catches a renderer that ignores the key, and one
/// that refuses every word it is handed.
#[test]
fn a_verbatim_declaration_is_caught_when_the_renderer_does_not_read_it() {
    let spec = tokenizer_core::families::deepseek_v41::REASONING;
    let ignores = |_: &Map<String, Value>| Ok("prompt".to_owned());
    assert!(check::a_verbatim_renderer_reads_the_word(&spec, &ignores).is_err());
    let refuses = |_: &Map<String, Value>| Err("refused".to_owned());
    assert!(check::a_verbatim_renderer_reads_the_word(&spec, &refuses).is_err());
}

/// Every value the scale lists renders, and no two of them render the same.
#[test]
fn every_declared_value_renders_and_is_distinct() {
    sweep(check::every_rung_renders_distinctly);
}

/// Naming the declared default explicitly must change nothing.
#[test]
fn the_declared_default_renders_as_saying_nothing() {
    sweep(check::the_scale_default_is_silent);
}

/// `rejects_unknown` must match what the renderer does with an unknown word.
#[test]
fn rejects_unknown_matches_the_renderer() {
    sweep(check::rejects_unknown_matches);
}

/// A declared switch has to actually switch something.
#[test]
fn a_declared_toggle_changes_the_prompt() {
    sweep(check::a_toggle_changes_the_prompt);
}

/// An accepted spelling is translated away before any renderer sees it.
#[test]
fn accepted_spellings_never_reach_a_renderer() {
    sweep(check::accepted_spellings_are_translated);
}

/// Whatever a client asks for, the renderer gets a word it accepts.
#[test]
fn no_client_request_can_produce_a_rejected_prompt() {
    sweep(check::no_request_is_rejected);
}

/// Every word a renderer could be sent is one the scale declares.
#[test]
fn every_mapped_word_is_one_the_renderer_accepts() {
    sweep(|spec, _| check::map_stays_on_the_ladder(spec));
}

/// Every value a renderer accepts is reachable by some client request.
#[test]
fn every_accepted_value_is_reachable() {
    sweep(|spec, _| check::every_rung_is_reachable(spec));
}

/// Asking for more thinking never renders as less.
#[test]
fn no_map_gives_less_for_more() {
    sweep(|spec, _| check::no_map_gives_less_for_more(spec));
}

/// The switch's declared default renders the same as leaving it out.
#[test]
fn the_declared_toggle_default_renders_as_saying_nothing() {
    sweep(check::the_toggle_default_is_silent);
}

/// Every flavor a dispatcher can select must name a template that exists.
///
/// `FamilySpec::reasoning_for` panics on a label it does not ship, and these
/// `label()` methods are its only callers, so this is what makes that panic
/// unreachable.
#[test]
fn every_flavor_label_resolves_to_a_template() {
    use tokenizer_core::{
        FamilySpec,
        families::{
            FAMILIES, gemma4::GEMMA4, glm5::GLM5, llama3::LLAMA3, mimo_v2::MIMO_V2, qwen35::QWEN35,
        },
    };

    fn ships(family: &FamilySpec, label: &str) -> bool {
        family.templates.iter().any(|spec| spec.label == label)
    }

    let selectable: [(&FamilySpec, &str); 9] = [
        // Not behind a `Flavor`, but looked up by literal on every encode
        // (`mimo_v2::MimoV2Framing::reasoning`) under `panic = "abort"`, so a
        // relabel here takes the process down rather than failing a test.
        (&MIMO_V2, "mimo-v2.6-flash"),
        (&QWEN35, crate::qwen35::Flavor::V3_5.label()),
        (&QWEN35, crate::qwen35::Flavor::V3_6.label()),
        (&QWEN35, crate::qwen35::Flavor::V3_8.label()),
        (&GEMMA4, crate::gemma4::Flavor::Thinking.label()),
        (&GEMMA4, crate::gemma4::Flavor::NonThinking.label()),
        (&LLAMA3, crate::llama3::Flavor::Standard.label()),
        (&LLAMA3, crate::llama3::Flavor::Lite.label()),
        (&GLM5, crate::glm5::Flavor::V5_3.label()),
    ];
    for (family, label) in selectable {
        assert!(
            ships(family, label),
            "{} has a flavor selecting {label:?}, which it does not ship",
            family.name
        );
    }
    for family in FAMILIES {
        for flavor in family.chat.map_or(&[][..], |chat| chat.flavors) {
            assert!(
                ships(family, flavor.label),
                "{}'s chat flavor {:?} names a template it does not ship",
                family.name,
                flavor.label
            );
        }
    }
}

/// Qwen 3.8 is the reason this module exists, so its contract is spelled out
/// rather than left to the sweeps above.
#[test]
fn qwen38_declares_the_contract_its_template_implements() {
    let spec = tokenizer_core::families::qwen35::QWEN35.reasoning_for("qwen3.8");
    assert_eq!(
        spec.effort.scale(),
        Some(EffortScale {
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
        })
    );
    // 3.5 and 3.6 share the family's switch and have no effort setting.
    for label in ["qwen3.5", "qwen3.6"] {
        assert!(
            tokenizer_core::families::qwen35::QWEN35
                .reasoning_for(label)
                .effort
                .scale()
                .is_none(),
            "{label} has no effort setting"
        );
    }
}

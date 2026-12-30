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
//! The Kimi families' differential, for what `hf_differential` structurally cannot reach.
//!
//! That sweep's reference is the checkpoint's own `tokenizer.json`, and no Kimi checkpoint
//! ships one, so all four families sit outside it. These two put them back in range: K3
//! against K2 in process, at a scale no subprocess reaches, and the generated chat shapes
//! against the Python `AutoTokenizer` oracle, which loads the checkpoint's own remote code.
//!
//! Scale and scoping knobs: `tokenizer/docs/benchmarks-and-verification.md`.
use serde_json::{Value, json};
use tokenizer_models::{
    ChatTokenizer,
    cache::Config,
    dispatch::{BuildMode, Family, FamilyTokenizer, for_model},
};
use tokenizer_testdata::{
    adversarial::{
        Rng, codepoint_case_count, codepoint_step, for_each_codepoint_case, for_each_short_string,
        scale, short_string_count,
    },
    chat_shapes::{ChatCase, Msg, chat_case_count, for_each_chat_case},
    differential::Divergences,
    models,
    oracle::Oracle,
};

use crate::common::{for_each_canonical_pair, for_each_combining_mark, special_literals, to_raw};

mod common;

/// K3 re-spells eighteen of K2's 256 reserved special ids and changes nothing else about
/// the content path, so with specials disallowed the two must agree on every input — no
/// exclusion list, no sampling caveat.
#[test]
fn k3_matches_k2_over_the_adversarial_suite() {
    let (k2, k3) = (tokenizer_core::kimi_k2(), tokenizer_core::kimi_k3());
    // A K3 vocab re-pointed at K2's would agree everywhere below and report a clean run
    // having compared a tokenizer against itself. The re-spelled ids are the whole
    // difference and this sweep excludes them, so they are what has to be checked here.
    assert!(
        k2.special_tokens() != k3.special_tokens(),
        "K3 and K2 name the same ids, so this sweep would compare a tokenizer against itself"
    );
    let mut div = Divergences::new("k2", "k3").for_subject("kimi-k3");
    let check = |div: &mut Divergences, text: &str| {
        div.compare(
            "content encode",
            text,
            &k2.encode_text_only::<&str>(text),
            &k3.encode_text_only::<&str>(text),
        );
    };

    for_each_short_string(|s| check(&mut div, s));

    let step = codepoint_step();
    for_each_codepoint_case(step, |s| check(&mut div, s));

    let random = 20_000 * scale();
    let mut rng = Rng::new(0x4B33_0000_C0DE_D1FF);
    let mut buf = String::with_capacity(4096);
    for _ in 0..random {
        rng.adversarial_string(40, &mut buf);
        check(&mut div, &buf);
    }

    let pairs = for_each_canonical_pair(|s| check(&mut div, s));
    let marks = for_each_combining_mark(|s| check(&mut div, s));

    div.assert_none(
        "k3 vs k2 content encoding",
        short_string_count() + codepoint_case_count(step) + random + pairs + marks * 2,
    );
}

/// The generated chat shapes, against the checkpoint's own `apply_chat_template`: the only
/// reference that can render them, since `Universal` has no Kimi `tokenizer.json` to load.
/// Gated like the rest of the live-oracle layer.
#[test]
fn kimi_matches_the_oracle_over_chat_shapes() {
    if std::env::var("TOKENIZER_RUN_LIVE_PARITY").as_deref() != Ok("1") {
        eprintln!("skipping the Kimi chat-shape sweep; set TOKENIZER_RUN_LIVE_PARITY=1");
        return;
    }
    let (swept, opted_out) = kimi_cases();
    if !opted_out.is_empty() {
        eprintln!(
            "not chat-swept, chat_differential unset ({}): {}",
            opted_out.len(),
            opted_out.join(", ")
        );
    }
    for case in &swept {
        let mut native = for_model(&case.name, Config::default(), BuildMode::RequireOptimized)
            .unwrap_or_else(|e| panic!("{} has a fast path but did not build: {e}", case.name));
        // Uncached checkpoint, or no transformers: nothing to compare against, and the
        // enrollment assert in `kimi_cases` is what still catches a dropped family.
        let Some(mut oracle) = Oracle::start("hf_oracle.py", &case.repo) else {
            eprintln!(
                "skipping {}: the oracle could not load {}",
                case.name, case.repo
            );
            continue;
        };
        let specials = special_literals(&native);
        let specials: Vec<&str> = specials.iter().map(String::as_str).collect();
        let mut div = Divergences::new("oracle", "native").for_subject(&case.name);
        let mut rendered = 0usize;
        for_each_chat_case(&specials, |c| {
            rendered += usize::from(check_chat(&mut div, &mut native, &mut oracle, c));
        });
        // Both sides refusing every shape would report a clean sweep over the full case
        // count. `Oracle::fail_if_environmental` catches a missing dependency; this catches
        // a template that answers nothing.
        assert!(
            rendered > 0,
            "{}: the oracle rendered none of the {} shapes, so agreeing on all of them \
             says nothing",
            case.name,
            chat_case_count(&specials)
        );
        div.assert_none("chat shapes", chat_case_count(&specials));
    }
}

/// Kimi fast-path entries, split on `chat_differential`. Asserts rather than returning
/// empty: an empty list means an enrollment was dropped and the sweep would compare nothing.
fn kimi_cases() -> (Vec<models::ModelCase>, Vec<String>) {
    let (swept, out): (Vec<models::ModelCase>, Vec<models::ModelCase>) = models::all()
        .into_iter()
        .filter(|m| {
            matches!(
                Family::detect(&m.name),
                Family::KimiK2 | Family::KimiK25 | Family::KimiK27 | Family::KimiK3
            )
        })
        .partition(|m| m.chat_differential);
    assert!(
        !swept.is_empty(),
        "no Kimi entry sets chat_differential, so the sweep would compare nothing"
    );
    (swept, out.into_iter().map(|m| m.name).collect())
}

/// Whole answers, not just ids: a shape one side renders and the other refuses is the
/// divergence worth catching, and it is what pins the 400-vs-500 boundary. Returns whether
/// the reference rendered this shape at all, for the caller's anti-vacuity floor.
fn check_chat(
    div: &mut Divergences,
    native: &mut FamilyTokenizer,
    oracle: &mut Oracle,
    case: &ChatCase,
) -> bool {
    let raw = to_raw(&case.messages);
    let tools = (!case.tools.is_empty()).then_some(case.tools.as_slice());
    let kwargs = (!case.kwargs.is_empty()).then_some(&case.kwargs);
    let mut req = json!({
        "kind": "chat",
        "messages": case.messages.iter().map(message_json).collect::<Vec<_>>(),
        "add_generation_prompt": case.add_generation_prompt,
        // The encoder is the source of truth for the `arguments` shape; no per-family list.
        "normalize_tool_args": native.decodes_tool_arguments(),
    });
    if let Some(tools) = tools {
        req["tools"] = json!(tools);
    }
    if let Some(kwargs) = kwargs {
        req["kwargs"] = Value::Object(kwargs.clone());
    }
    let expected = oracle.encode_maybe(req);
    // K3 renders a `developer` turn as the system turn it is, where the checkpoint's render
    // loop raises on the role, so only the reference's half is pinned here; the ids are
    // pinned by the family's own `a_developer_turn_renders_as_a_system_turn`. K2, K2.5 and K2.7
    // frame the role themselves, exactly as their templates do, so they compare as usual.
    if native.family() == Family::KimiK3
        && case
            .messages
            .iter()
            .any(|message| message.role == "developer")
    {
        div.compare(
            "reference refuses a developer turn",
            case.label.as_str(),
            &true,
            &expected.is_none(),
        );
        return expected.is_some();
    }
    let actual = native
        .encode_chat(&raw, tools, case.add_generation_prompt, kwargs)
        .ok()
        .map(<[u32]>::to_vec);
    if case.template_is_id_oracle {
        div.compare("chat", case.label.as_str(), &expected, &actual);
    } else {
        div.compare(
            "chat accepted",
            case.label.as_str(),
            &expected.is_some(),
            &actual.is_some(),
        );
    }
    expected.is_some()
}

/// The OpenAI wire shape `apply_chat_template` reads: `content` carries an explicit `null`,
/// every other absent optional is dropped. Load-bearing — a template renders a null
/// `tool_call.id` as the literal `None` and a missing one as nothing, so spelling an unset
/// id as `null` would compare our encoder against a request nobody sends.
fn message_json(m: &Msg) -> Value {
    let mut out = json!({"role": m.role, "content": m.content});
    insert_present(&mut out, "name", m.name.as_deref());
    insert_present(
        &mut out,
        "reasoning_content",
        m.reasoning_content.as_deref(),
    );
    insert_present(&mut out, "tool_call_id", m.tool_call_id.as_deref());
    if !m.tool_calls.is_empty() {
        out["tool_calls"] = m
            .tool_calls
            .iter()
            .map(|c| {
                let mut function = json!({});
                insert_present(&mut function, "name", c.name.as_deref());
                insert_present(&mut function, "arguments", c.args.as_deref());
                let mut call = json!({"type": "function", "function": function});
                insert_present(&mut call, "id", c.id.as_deref());
                call
            })
            .collect();
    }
    out
}

fn insert_present(object: &mut Value, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        object[key] = json!(value);
    }
}

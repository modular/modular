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
//! Every native fast path against HuggingFace's own encoder, in process.
//!
//! The `tokenizer` tests prove our scanner implements our reference regex, not that the
//! regex is what HuggingFace runs. `Universal` embeds the real `tokenizers` crate over the
//! checkpoint's own `tokenizer.json`, at a scale the subprocess oracle cannot reach.
//!
//! Scale and scoping knobs, and what the other verification layers cover:
//! `tokenizer/docs/benchmarks-and-verification.md`.
use std::collections::HashMap;

use tokenizer_core::{
    DecodeResult,
    incremental::{IncrementalDecoder, StreamDecode},
};
use tokenizer_models::{
    ChatTokenizer,
    cache::Config,
    dispatch::{BuildMode, Family, FamilyTokenizer, for_model},
    testing::vendored_template,
    universal::{Universal, cached_file},
};
use tokenizer_testdata::{
    adversarial::{
        Rng, codepoint_case_count, codepoint_step, for_each_codepoint_case, for_each_short_string,
        scale, short_string_count,
    },
    chat_shapes::{
        ChatCase, Msg, chat_case_count, for_each_chat_case, for_each_translated_kwargs_case,
        translated_kwargs_case_count,
    },
    differential::Divergences,
    models,
};

use crate::common::{for_each_canonical_pair, for_each_combining_mark, special_literals, to_raw};

mod common;

struct Subject {
    name: String,
    repo: String,
    native: FamilyTokenizer,
    hf: Universal,
}

/// Fast-path models, split by whether their reference artifacts are cached. One predicate
/// for both the sweeps and the coverage report, so the latter cannot lie.
fn fast_path_models() -> (Vec<models::ModelCase>, Vec<models::ModelCase>) {
    let filter = std::env::var("TOKENIZER_DIFF_MODELS").unwrap_or_default();
    let wanted: Vec<String> = filter
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) != Family::Universal)
        .filter(|m| {
            wanted.is_empty()
                || wanted
                    .iter()
                    .any(|w| m.name.contains(w) || m.repo.contains(w))
        })
        .partition(|m| cached_file(&m.repo, "tokenizer.json").is_some())
}

/// `RequireOptimized` so a family dropping to Universal fails rather than comparing HF to
/// itself.
fn subjects() -> Vec<Subject> {
    fast_path_models()
        .0
        .into_iter()
        .map(|case| Subject {
            native: for_model(&case.name, Config::default(), BuildMode::RequireOptimized)
                .unwrap_or_else(|e| panic!("{} has a fast path but did not build: {e}", case.name)),
            hf: Universal::new(&case.repo, Config::default()).unwrap_or_else(|e| {
                panic!(
                    "{} is cached but its reference did not load: {e}",
                    case.repo
                )
            }),
            name: case.name,
            repo: case.repo,
        })
        .collect()
}

fn for_each_subject(mut body: impl FnMut(&Subject, &mut Divergences)) {
    let subjects = subjects();
    assert!(
        !subjects.is_empty(),
        "no matrix model has a fast path and a cached tokenizer.json, so every sweep \
         below would pass having compared nothing"
    );
    for subject in &subjects {
        body(
            subject,
            &mut Divergences::new("hf", "native").for_subject(&subject.name),
        );
    }
}

/// Narrow matrix cases to the ones whose `artifact` this shard has cached.
///
/// CI fans the matrix across shards, each pre-warming only its own models, so a sweep must
/// assert it ran over what is *here* rather than over what the matrix lists. Returns `None`
/// when the shard holds none, for the caller to return early; the empty-matrix case still
/// fails, since that means an enrollment was dropped.
fn cached_in_shard(
    cases: Vec<models::ModelCase>,
    artifact: &str,
    what: &str,
) -> Option<Vec<models::ModelCase>> {
    assert!(
        !cases.is_empty(),
        "no matrix model selects {what}, so the sweep would pass having compared nothing"
    );
    let cached: Vec<models::ModelCase> = cases
        .into_iter()
        .filter(|c| cached_file(&c.repo, artifact).is_some())
        .collect();
    if cached.is_empty() {
        eprintln!("no {what} has {artifact} cached here, skipping this shard's sweep");
        return None;
    }
    Some(cached)
}

/// `encode_chat` takes `&mut self`. Only models opting in via `chat_differential`.
fn for_each_chat_subject(mut body: impl FnMut(&mut Subject, &mut Divergences)) {
    let opted_in: Vec<String> = models::all()
        .into_iter()
        .filter(|m| m.chat_differential)
        .map(|m| m.name)
        .collect();
    assert!(
        !opted_in.is_empty(),
        "no matrix model sets chat_differential, so the chat sweeps would pass having \
         compared nothing"
    );
    let mut subjects: Vec<Subject> = subjects()
        .into_iter()
        .filter(|s| opted_in.contains(&s.name))
        .collect();
    if subjects.is_empty() {
        // CI fans the matrix across shards, each pre-warming only its own models, so a
        // shard holding none of the opted-in ones has nothing to compare. The assert
        // above is what still catches a flag removed matrix-wide.
        eprintln!(
            "no chat_differential model cached here, skipping the chat sweeps ({} opted in)",
            opted_in.len()
        );
        return;
    }
    for subject in &mut subjects {
        let mut div = Divergences::new("hf", "native").for_subject(&subject.name);
        body(subject, &mut div);
    }
}

/// A system turn past the first, which the Qwen 3.5+ fast path accepts and the checkpoint's
/// template refuses.
fn has_non_leading_system(messages: &[Msg]) -> bool {
    messages.iter().skip(1).any(|m| m.role == "system")
}

/// Whole `Result`s, not just ids: a shape one side renders and the other refuses is the
/// divergence worth catching, and it is what pins the 400-vs-500 boundary.
fn check_chat(div: &mut Divergences, subject: &mut Subject, case: &ChatCase) {
    let raw = to_raw(&case.messages);
    let tools = (!case.tools.is_empty()).then_some(case.tools.as_slice());
    let kwargs = (!case.kwargs.is_empty()).then_some(&case.kwargs);
    let expected = subject
        .hf
        .encode_chat(&raw, tools, case.add_generation_prompt, kwargs)
        .map(<[u32]>::to_vec);
    let actual = subject
        .native
        .encode_chat(&raw, tools, case.add_generation_prompt, kwargs)
        .map(<[u32]>::to_vec);
    // The two intentional divergences: the fast path accepts a non-leading system turn and
    // a developer turn, both of which the checkpoint's template refuses. Only the reference
    // half is pinned here, because a random chat can be invalid for an unrelated reason
    // (unknown role, no user turn) and native would refuse it for that instead; deciding
    // which applies would mean reimplementing the template's other guards here. Native
    // acceptance is pinned on well-formed shapes by `qwen35`'s own tests and each repo's
    // `a_non_leading_system_turn_renders_*` golden. Comparing rather than returning keeps
    // `assert_none`'s input count honest.
    if subject.native.family() == Family::Qwen35 {
        for (refused, what) in [
            (
                has_non_leading_system(&case.messages),
                "reference refuses a non-leading system turn",
            ),
            (
                case.messages.iter().any(|m| m.role == "developer"),
                "reference refuses a developer turn",
            ),
        ] {
            if refused {
                div.compare(what, case.label.as_str(), &true, &expected.is_err());
                return;
            }
        }
    }
    // Universal renders MiMo's and Nemotron-3.5-Lightning's templates with minijinja's
    // builtin `iterable`, which passes `none`, so the `tools is iterable and tools | length > 0`
    // guard aborts every request without tools. Only the fast path registers jinja2's test,
    // since registering it for every template changes other families' prompts. The
    // families' goldens pin the fast path's tool-less ids against transformers instead.
    if tools.is_none()
        && matches!(
            subject.native.family(),
            Family::MimoV2 | Family::Nemotron35Lightning
        )
    {
        div.compare(
            "reference refuses a request without tools",
            case.label.as_str(),
            &true,
            &expected.is_err(),
        );
        return;
    }
    if case.template_is_id_oracle {
        div.compare("chat", case.label.as_str(), &expected, &actual);
    } else {
        div.compare(
            "chat accepted",
            case.label.as_str(),
            &expected.is_ok(),
            &actual.is_ok(),
        );
    }
}

/// The text sweeps above touch none of the render, block decomposition, reasoning-option
/// translation or tool serialization.
#[test]
fn native_matches_hf_over_chat_shapes() {
    for_each_chat_subject(|subject, div| {
        let specials = special_literals(&subject.native);
        let specials: Vec<&str> = specials.iter().map(String::as_str).collect();
        for_each_chat_case(&specials, |case| check_chat(div, subject, case));
        div.assert_none("chat shapes", chat_case_count(&specials));
    });
}

/// The render is not an id oracle for spellings a family normalizes first, but both sides
/// must still agree on whether the request is answerable. Ids come from the goldens.
#[test]
fn native_matches_hf_on_translated_kwargs_acceptance() {
    for_each_chat_subject(|subject, div| {
        for_each_translated_kwargs_case(&[], |case| check_chat(div, subject, case));
        div.assert_none("translated kwargs", translated_kwargs_case_count());
    });
}

/// OpenAI sends `arguments` as a JSON-encoded string while the templates need the decoded
/// mapping, so a family has to bridge. HuggingFace does not bridge at all: passing the
/// string form to `apply_chat_template` raises, which is why no reference render can judge
/// it. What is checkable is that the bridge is faithful, so the string form and the mapping
/// a client could have sent instead produce the same ids on both entry points.
#[test]
fn tool_arguments_are_spelling_independent() {
    let shapes: &[(&str, &str, &str)] = &[
        (
            "flat",
            r#"{"path":"src/lib.rs","limit":3}"#,
            r#"{ "path" : "src/lib.rs" , "limit" : 3 }"#,
        ),
        (
            "nested",
            r#"{"a":{"b":[1,2,{"c":"ünï"}]}}"#,
            r#"{ "a" : { "b" : [ 1 , 2 , { "c" : "ünï" } ] } }"#,
        ),
        ("empty-object", "{}", "{ }"),
        // Key order is observable: the templates iterate `.items()`, so a reordering
        // would change the prompt bytes rather than being absorbed.
        ("key-order", r#"{"b":1,"a":2}"#, r#"{"b":1,"a":2}"#),
        // A float has to be spelled the way CPython spells it, whichever path decodes it.
        (
            "float",
            r#"{"x":1e-6,"y":1.0}"#,
            r#"{ "x" : 1e-6 , "y" : 1.0 }"#,
        ),
    ];
    for_each_chat_subject(|subject, div| {
        for (name, compact, spaced) in shapes {
            let mut turns = vec![Msg {
                role: "user".into(),
                content: Some("call the tool".into()),
                ..Default::default()
            }];
            let call = |args: &str| Msg {
                role: "assistant".into(),
                content: Some(String::new()),
                tool_calls: vec![tokenizer_testdata::chat_shapes::ToolCall {
                    id: Some("call_1".into()),
                    name: Some("tool_0".into()),
                    args: Some(args.to_string()),
                }],
                ..Default::default()
            };

            turns.push(call(compact));
            let compact_ids = subject
                .native
                .encode_chat(&to_raw(&turns), None, true, None)
                .map(<[u32]>::to_vec);
            turns.pop();

            // Whitespace between JSON tokens is not part of the decoded mapping, so the
            // two spellings must land on identical ids.
            turns.push(call(spaced));
            let spaced_ids = subject
                .native
                .encode_chat(&to_raw(&turns), None, true, None)
                .map(<[u32]>::to_vec);

            div.compare("tool args spelling", *name, &compact_ids, &spaced_ids);
        }
        div.assert_none("tool argument spellings", shapes.len());
    });
}

/// Nothing keeps these conversations valid, so most are refusals on both sides.
#[test]
fn native_matches_hf_over_random_chats() {
    for_each_chat_subject(|subject, div| {
        let cases = 2_000 * scale();
        let mut rng = Rng::new(0x0C1A_7C0D_E5EE_D001);
        let mut buf = String::with_capacity(256);
        for _ in 0..cases {
            let case = rng.chat_case(&mut buf);
            check_chat(div, subject, &case);
        }
        div.assert_none("random chats", cases);
    });
}

#[test]
fn coverage_is_reported() {
    let (swept, skipped) = fast_path_models();
    let names = |cases: &[models::ModelCase]| {
        cases
            .iter()
            .map(|c| c.name.as_str())
            .collect::<Vec<_>>()
            .join(", ")
    };
    eprintln!("swept {}: {}", swept.len(), names(&swept));
    if !skipped.is_empty() {
        eprintln!(
            "not cached, so not swept ({}): {}",
            skipped.len(),
            names(&skipped)
        );
    }
    let all = models::all();
    let no_chat: Vec<&str> = all
        .iter()
        .filter(|m| !m.chat_differential)
        .map(|m| m.name.as_str())
        .collect();
    if !no_chat.is_empty() {
        eprintln!(
            "text-swept but not chat-swept ({}): {}",
            no_chat.len(),
            no_chat.join(", ")
        );
    }
    assert!(!swept.is_empty(), "no fast-path model is cached");
}

/// Through the special-token-scanning `encode`, which is what serving calls.
fn check(div: &mut Divergences, subject: &Subject, text: &str) {
    div.compare(
        "encode",
        text,
        &subject.hf.encode_text(text).expect("HF reference encodes"),
        &subject.native.encode_text(text).expect("native encodes"),
    );
}

#[test]
fn native_matches_hf_over_short_strings() {
    for_each_subject(|subject, div| {
        for_each_short_string(|s| check(div, subject, s));
        div.assert_none("short strings", short_string_count());
    });
}

/// A completion prompt: the checkpoint's own post-processor against the BOS the
/// family's spec declares.
#[test]
fn native_prompt_matches_hf_over_short_strings() {
    for_each_subject(|subject, div| {
        for_each_short_string(|s| {
            div.compare(
                "prompt",
                s,
                &subject.hf.encode_prompt(s).expect("HF reference encodes"),
                &subject.native.encode_prompt(s).expect("native encodes"),
            );
        });
        div.assert_none("short prompts", short_string_count());
    });
}

#[test]
fn native_matches_hf_over_random_strings() {
    for_each_subject(|subject, div| {
        let cases = 20_000 * scale();
        let mut rng = Rng::new(0x00C0_FFEE_D3AD_BEEF);
        let mut buf = String::with_capacity(4096);
        for _ in 0..cases {
            rng.adversarial_string(40, &mut buf);
            check(div, subject, &buf);
        }
        // Long inputs, where the segmenter's mid-text rules apply rather than
        // its end-of-input ones. (Not long enough to fan out: that threshold is
        // measured per family now, and the chunked path has its own
        // differentials in `tokenizer`'s `lib.rs`.)
        let mut long = String::with_capacity(1 << 17);
        for _ in 0..8 {
            long.clear();
            while long.len() < 40_000 {
                rng.adversarial_string(40, &mut buf);
                long.push_str(&buf);
            }
            check(div, subject, &long);
        }
        div.assert_none("random strings", cases + 8);
    });
}

#[test]
fn native_matches_hf_for_every_codepoint() {
    for_each_subject(|subject, div| {
        let step = codepoint_step();
        for_each_codepoint_case(step, |s| check(div, subject, s));
        div.assert_none("per-codepoint templates", codepoint_case_count(step));
    });
}

#[test]
fn native_matches_hf_around_special_tokens() {
    for_each_subject(|subject, div| {
        let added = comparable_specials(subject);
        // Near misses derived from each family's own markers rather than one family's
        // spellings, which would leave every other family's near-miss behaviour untested:
        // a marker with its last character dropped, and one with its first doubled, must
        // both tokenize as plain text.
        let near_misses: Vec<String> = added
            .iter()
            .flat_map(|s| {
                let truncated =
                    s[..s.len() - s.chars().next_back().map_or(0, char::len_utf8)].to_string();
                let doubled = match s.chars().next() {
                    Some(c) => format!("{c}{s}"),
                    None => s.to_string(),
                };
                [truncated, doubled]
            })
            .filter(|s| !s.is_empty())
            .collect();
        let specials: Vec<&str> = added
            .iter()
            .chain(near_misses.iter())
            .map(String::as_str)
            .collect();
        const AROUND: &[(&str, &str)] = &[
            ("", ""),
            ("a", "b"),
            (" ", " "),
            ("\n", "\n"),
            ("1", "2"),
            ("!", "!"),
            ("你", "好"),
            // U+0338 composes with a trailing `>`; a leading mark reorders.
            ("", "\u{338}"),
            ("\u{301}", ""),
        ];
        for s in &specials {
            for (pre, post) in AROUND {
                check(div, subject, &format!("{pre}{s}{post}"));
                check(div, subject, &format!("{pre}{s}{s}{post}"));
            }
        }
        div.assert_none("special-token contexts", specials.len() * AROUND.len() * 2);
    });
}

/// HF splits on the added-token trie before normalizing, so a marker survives a mark NFC
/// would compose away (`>` + U+0338 -> U+226F). Partners: the canonical decomposition
/// table, not the combining-mark list, which misses Hangul L+V and LV+T.
#[test]
fn native_matches_hf_with_a_composing_mark_after_a_special() {
    let mut partners: HashMap<char, Vec<char>> = HashMap::new();
    for_each_canonical_pair(|pair| {
        let mut chars = pair.chars();
        let starter = chars.next().expect("a pair has two characters");
        let partner = chars.next().expect("a pair has two characters");
        partners.entry(starter).or_default().push(partner);
    });

    for_each_subject(|subject, div| {
        let added = comparable_specials(subject);
        let mut checks = 0;
        for s in &added {
            let last = s.chars().next_back().expect("a special is never empty");
            for partner in partners.get(&last).into_iter().flatten() {
                check(div, subject, &format!("{s}{partner}"));
                check(div, subject, &format!("a{s}{partner}b"));
                checks += 2;
            }
        }
        assert!(
            checks > 0,
            "{}: no special's last character composes with anything, so this sweep \
             compared nothing",
            subject.name
        );
        div.assert_none("composing mark after a special", checks);
    });
}

#[test]
fn native_matches_hf_on_every_canonical_composition() {
    for_each_subject(|subject, div| {
        let pairs = for_each_canonical_pair(|s| check(div, subject, s));
        div.assert_none("canonical compositions", pairs);
    });
}

#[test]
fn native_matches_hf_on_combining_mark_order() {
    for_each_subject(|subject, div| {
        let marks = for_each_combining_mark(|s| check(div, subject, s));
        div.assert_none("combining mark order", marks * 2);
    });
}

/// A token the checkpoint marks `special: false` survives `skip_special_tokens`, which
/// the reasoning and tool-call parsers depend on.
#[test]
fn native_matches_hf_decode() {
    for_each_subject(|subject, div| {
        // Per subject: one family's vocab size as the bound leaves larger families' high ids
        // uncompared while the floor reads as full. The model's own `vocab_size` reaches the
        // padding ids a sampler can still pick and HF drops.
        let vocab = subject
            .native
            .id_upper_bound()
            .max(model_vocab_size(&subject.repo));
        let mut compare = |ids: &[u32], skip: bool| {
            div.compare(
                if skip { "decode skip" } else { "decode" },
                ids,
                &subject.hf.decode_result(ids, skip).text().to_string(),
                &subject.native.decode_result(ids, skip).text().to_string(),
            );
        };

        let gap = decoder_only_added_ids(subject);
        let mut stepped_over = 0;
        for id in 0..vocab {
            if gap.contains(&id) {
                stepped_over += 2;
                continue;
            }
            for skip in [true, false] {
                compare(&[id], skip);
            }
        }
        let mut rng = Rng::new(0xDEC0_DE00_1234_5678);
        for _ in 0..20_000 {
            let len = 1 + rng.below(24);
            let ids: Vec<u32> = (0..len).map(|_| rng.below(vocab as usize) as u32).collect();
            if ids.iter().any(|id| gap.contains(id)) {
                stepped_over += 2;
                continue;
            }
            for skip in [true, false] {
                compare(&ids, skip);
            }
        }
        div.assert_none("decode", (vocab as usize + 20_000) * 2 - stepped_over);
    });
}

/// `config.json`'s `vocab_size`, which pads past the tokenizer on some checkpoints, or 0.
fn model_vocab_size(repo: &str) -> u32 {
    cached_file(repo, "config.json")
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|c| {
            c.get("vocab_size")
                .or_else(|| c.get("text_config")?.get("vocab_size"))
                .and_then(serde_json::Value::as_u64)
        })
        .map_or(0, |n| u32::try_from(n).expect("a u32 vocab size"))
}

/// Each row's own text, the shape `ignore_merges` answers from the vocabulary rather than
/// the merges. GLM has 893 rows only that lookup reaches, and the per-codepoint sweep
/// reaches about 1% of them.
#[test]
fn native_matches_hf_on_every_vocab_word() {
    for_each_subject(|subject, div| {
        let words = vocab_words(subject);
        for word in &words {
            check(div, subject, word);
        }
        assert!(
            words.len() * 2 > subject.native.id_upper_bound() as usize,
            "[{}] only {} of {} rows decode to text, so this sweep compared too little",
            subject.name,
            words.len(),
            subject.native.id_upper_bound()
        );
        div.assert_none("vocab words", words.len());
    });
}

/// Every row that decodes to text on its own, as that text, bar the added tokens the
/// reference cannot see.
fn vocab_words(subject: &Subject) -> Vec<String> {
    let gap = decoder_only_added_ids(subject);
    (0..subject.native.id_upper_bound())
        .filter(|id| !gap.contains(id))
        .filter_map(|id| match subject.native.decode_result(&[id], false) {
            DecodeResult::Complete(text) if !text.is_empty() => Some(text),
            _ => None,
        })
        .collect()
}

/// Rows side by side, so one row's tail and the next one's head are pieces no row is.
#[test]
fn native_matches_hf_over_random_vocab_words() {
    const SEPARATORS: &[&str] = &["", " ", "\n", "\r", "\t"];
    for_each_subject(|subject, div| {
        // TODO(DISTINF-649): Llama 3's 540 rows its merges never make are emitted inside
        // longer pieces, where HF's `ignore_merges` reaches them only whole: `" việcx"` is
        // `[100769, 87]` here and `[3355, 26298, 26929]` there. GLM's rank-priority engine
        // is the fix; until Llama 3 moves to it, this sweep would fail on it.
        if subject.native.family() == Family::Llama3 {
            return;
        }
        let words = vocab_words(subject);
        let cases = 300 * scale();
        let mut rng = Rng::new(0x5EED_0F70_CEA5_5E11);
        let mut text = String::new();
        for _ in 0..cases {
            text.clear();
            for _ in 0..1 + rng.below(40) {
                for _ in 0..1 + rng.below(3) {
                    text.push_str(&words[rng.below(words.len())]);
                    text.push_str(SEPARATORS[rng.below(SEPARATORS.len())]);
                }
                text.push(' ');
            }
            check(div, subject, &text);
        }
        div.assert_none("random vocab words", cases);
    });
}

/// Multi-character whitespace before an added token changes where `\s+(?!\S)` ends the
/// text segment ahead of it, which single spaces and newlines never show.
#[test]
fn native_matches_hf_with_whitespace_around_added_tokens() {
    const WS: &[&str] = &["", " ", "  ", "\n", "\r\n", "\n\n", "\t", "\t\t"];
    for_each_subject(|subject, div| {
        let added = comparable_specials(subject);
        for s in &added {
            for l in WS {
                for r in WS {
                    check(div, subject, &format!("{l}{s}{r}"));
                    check(div, subject, &format!("a{l}{s}{r}b"));
                }
            }
        }
        div.assert_none(
            "whitespace around added tokens",
            added.len() * WS.len() * WS.len() * 2,
        );
    });
}

/// Added tokens back to back and among the short pieces that border them.
#[test]
fn native_matches_hf_over_added_token_soup() {
    const FILLER: &[&str] = &[" ", "\n", "-", "one", "1"];
    for_each_subject(|subject, div| {
        let added = comparable_specials(subject);
        let cases = 100 * scale();
        let mut rng = Rng::new(0xADDE_D70C_E501_1000);
        let mut text = String::new();
        for _ in 0..cases {
            text.clear();
            for _ in 0..500 {
                let pick = rng.below(added.len() + FILLER.len());
                text.push_str(
                    added
                        .get(pick)
                        .map_or_else(|| FILLER[pick - added.len()], String::as_str),
                );
            }
            check(div, subject, &text);
        }
        div.assert_none("added-token soup", cases);
    });
}

/// Runs past the longest row: GLM spells whitespace up to 512 bytes as one row, and a
/// long piece is where the encoder may cut.
#[test]
fn native_matches_hf_on_long_runs() {
    const UNITS: &[&str] = &["^", "0", "a", "'s", " ", "\n"];
    const LENGTHS: &[usize] = &[511, 512, 513, 1025, 10_000];
    for_each_subject(|subject, div| {
        for unit in UNITS {
            for &len in LENGTHS {
                let run = unit.repeat(len);
                check(div, subject, &run);
                check(div, subject, &format!(" {run}"));
                check(div, subject, &format!("{run}\n"));
            }
        }
        div.assert_none("long runs", UNITS.len() * LENGTHS.len() * 3);
    });
}

/// `Universal` as a [`StreamDecode`], so the streaming decoder can run over the reference.
struct Reference<'a>(&'a Universal);

impl StreamDecode for Reference<'_> {
    fn decode_result(&self, tokens: &[u32], skip_special_tokens: bool) -> DecodeResult {
        self.0.decode_result(tokens, skip_special_tokens)
    }
}

/// What a stream emits after `prompt`, step by step, then the flushed tail.
fn streamed(decoder: &impl StreamDecode, prompt: &[u32], ids: &[u32], skip: bool) -> Vec<String> {
    let mut dec = IncrementalDecoder::new(prompt, skip);
    let mut steps: Vec<String> = ids.iter().map(|&id| dec.step(decoder, id)).collect();
    steps.push(dec.finish(decoder));
    steps
}

/// A sampled stream need not be text: lone lead bytes, ids past the vocabulary, specials
/// between the bytes of one character. Each step must match what the same decoder emits
/// over the reference, and the steps must add up to the whole decode past the prompt.
#[test]
fn native_streaming_decode_matches_the_reference_over_random_ids() {
    for_each_subject(|subject, div| {
        // TODO(DISTINF-500): Gemma 4 spells an invalid byte run with fewer U+FFFD than
        // HF's `ByteFallback` decoder, one per byte, so a window ending inside one differs.
        // Whole decodes of text agree; widen this once the lossy spelling matches.
        if subject
            .native
            .spec()
            .is_some_and(|spec| spec.decoder.resolves_byte_fallback())
        {
            return;
        }
        let bound = subject
            .native
            .id_upper_bound()
            .max(model_vocab_size(&subject.repo));
        let gap = decoder_only_added_ids(subject);
        let mut rng = Rng::new(0x57EA_3DEC_0DE5_7EA3);
        let mut text = String::with_capacity(64);
        let cases = 2_000 * scale();
        for _ in 0..cases {
            rng.adversarial_string(24, &mut text);
            let mut ids = subject.native.encode_text(&text).expect("native encodes");
            for _ in 0..rng.below(4) {
                let at = rng.below(ids.len() + 1);
                ids.insert(at, rng.below(bound as usize) as u32);
            }
            ids.retain(|id| !gap.contains(id));
            let skip = rng.below(2) == 0;
            let whole = subject.native.decode_result(&ids, skip).into_string();
            // A prompt the stream could have been seeded with: one that decodes whole, to
            // a prefix of the full decode. Elsewhere the decoder's documented limit applies.
            let split = (0..=ids.len())
                .rev()
                .skip(rng.below(ids.len() + 1))
                .find(|&p| match subject.native.decode_result(&ids[..p], skip) {
                    DecodeResult::Complete(prefix) => whole.starts_with(prefix.as_str()),
                    DecodeResult::Partial(_) => false,
                })
                .unwrap_or(0);
            let (prompt, rest) = ids.split_at(split);
            let ours = streamed(&subject.native, prompt, rest, skip);
            div.compare(
                "stream steps",
                ids.as_slice(),
                &streamed(&Reference(&subject.hf), prompt, rest, skip),
                &ours,
            );
            let prompt_len = subject
                .native
                .decode_result(prompt, skip)
                .into_string()
                .len();
            div.compare(
                "stream total",
                ids.as_slice(),
                &whole[prompt_len..].to_string(),
                &ours.concat(),
            );
        }
        div.assert_none("streaming decode", cases * 2);
    });
}

/// HF's own streaming decoder, on streams that are text, where it never holds back a
/// replacement character for good. Each step must emit what it emits.
#[test]
fn native_streaming_decode_matches_hf_decode_stream() {
    for_each_subject(|subject, div| {
        let path = cached_file(&subject.repo, "tokenizer.json").expect("subjects are cached");
        let hf = tokenizers::Tokenizer::from_file(path).expect("the reference loads");
        let mut rng = Rng::new(0xDEC0_DE57_EA30_0001);
        let mut text = String::with_capacity(64);
        let cases = 1_000 * scale();
        for _ in 0..cases {
            rng.adversarial_string(24, &mut text);
            let ids = subject.native.encode_text(&text).expect("native encodes");
            let skip = rng.below(2) == 0;
            let mut theirs = hf.decode_stream(skip);
            let want: Vec<String> = ids
                .iter()
                .map(|&id| theirs.step(id).expect("a text stream").unwrap_or_default())
                .collect();
            let mut ours = streamed(&subject.native, &[], &ids, skip);
            div.compare(
                "finish",
                text.as_str(),
                &String::new(),
                &ours.pop().expect("finish"),
            );
            div.compare("decode stream", text.as_str(), &want, &ours);
        }
        div.assert_none("HF decode stream", cases * 2);
    });
}

#[test]
fn native_encode_decode_encode_is_stable() {
    for_each_subject(|subject, div| {
        let mut rng = Rng::new(0x0BAD_C0DE_0BAD_C0DE);
        let mut buf = String::with_capacity(512);
        let cases = 20_000 * scale();
        let mut skipped = 0;
        for _ in 0..cases {
            rng.adversarial_string(40, &mut buf);
            let first = subject
                .native
                .encode_text(buf.as_str())
                .expect("native encodes");
            div.compare(
                "encode",
                buf.as_str(),
                &subject.hf.encode_text(buf.as_str()).expect("hf encodes"),
                &first,
            );
            let DecodeResult::Complete(text) = subject.native.decode_result(&first, false) else {
                // A decode ending mid-UTF-8 has no complete text to re-encode.
                skipped += 1;
                continue;
            };
            let second = subject
                .native
                .encode_text(text.as_str())
                .expect("native encodes");
            div.compare(
                "re-encode",
                text.as_str(),
                &subject.hf.encode_text(text.as_str()).expect("hf encodes"),
                &second,
            );
        }
        div.assert_none("encode-decode-encode", cases * 2 - skipped);
    });
}

/// Both Hy4 templates are vendored verbatim.
#[test]
fn vendored_hy4_chat_templates_match_their_checkpoints() {
    let hy4: Vec<_> = models::all()
        .into_iter()
        .filter(|m| matches!(Family::detect(&m.name), Family::Hy4 | Family::Hy4Vl))
        .collect();
    let Some(hy4) = cached_in_shard(hy4, "chat_template.jinja", "a Hy4 entry") else {
        return;
    };
    for case in hy4 {
        let spec = Family::detect(&case.name).spec().expect("a fast path");
        let template = cached_file(&case.repo, "chat_template.jinja")
            .expect("cached_in_shard kept only the cached ones");
        let theirs =
            std::fs::read_to_string(&template).expect("read the checkpoint's chat template");
        assert_eq!(
            vendored_template(spec, spec.templates[0].label),
            theirs,
            "the vendored {} chat template has drifted from the checkpoint's",
            case.name
        );
    }
}

#[test]
fn vendored_qwen_chat_templates_match_their_checkpoints() {
    let qwen: Vec<_> = models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) == Family::Qwen35)
        .collect();
    let Some(qwen) = cached_in_shard(qwen, "chat_template.jinja", "a Qwen entry") else {
        return;
    };
    // The repos each vendored copy was taken from; the Qwen 3.8 template is one
    // repo's bytes in two repos. Only those are compared, because a repackaging
    // freezes its own copy: `RadixArk/Qwen3.8-*-NVFP4` still ship the template as
    // it was before upstream added its `generation` markers, which renders the
    // same text, so holding our bytes to it would keep this sweep red over a
    // template that is not the one we vendor. The repackagings are not unchecked —
    // `chat_differential` renders their checkpoint's template against ours.
    const SOURCES: &[&str] = &[
        "Qwen/Qwen3.5-9B",
        "Qwen/Qwen3.6-27B",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen3.8-Flash-Next",
    ];
    let expected = qwen
        .iter()
        .filter(|c| SOURCES.contains(&c.repo.as_str()))
        .count();
    let mut checked = 0;
    for case in qwen {
        let ours = vendored_template(
            &tokenizer_core::families::qwen35::QWEN35,
            tokenizer_models::qwen35::Flavor::detect(&case.name).label(),
        );
        if !SOURCES.contains(&case.repo.as_str()) {
            continue;
        }
        let path = cached_file(&case.repo, "chat_template.jinja")
            .expect("cached_in_shard kept only the cached ones");
        let theirs = std::fs::read_to_string(&path).expect("read the checkpoint's chat template");
        assert_eq!(
            ours,
            theirs.as_str(),
            "the vendored {} chat template has drifted from the checkpoint's; \
             re-vendor it and re-run the production parity sweep",
            case.name
        );
        checked += 1;
    }
    assert_eq!(
        checked, expected,
        "compared {checked} vendored templates, not the {expected} source repos this shard holds"
    );
}

#[test]
fn vendored_gemma4_chat_templates_match_their_checkpoints() {
    let gemma: Vec<_> = models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) == Family::Gemma4)
        .collect();
    let Some(gemma) = cached_in_shard(gemma, "chat_template.jinja", "a Gemma 4 entry") else {
        return;
    };
    for case in gemma {
        let ours = vendored_template(
            &tokenizer_core::families::gemma4::GEMMA4,
            tokenizer_models::gemma4::Flavor::detect(&case.name).label(),
        );
        let path = cached_file(&case.repo, "chat_template.jinja")
            .expect("cached_in_shard kept only the cached ones");
        let theirs = std::fs::read_to_string(&path).expect("read the checkpoint's chat template");
        assert_eq!(
            ours,
            theirs.as_str(),
            "the vendored {} chat template has drifted from the checkpoint's; \
             re-vendor it and re-run the production parity sweep",
            case.name
        );
    }
}

#[test]
fn vendored_mimo_chat_template_matches_its_checkpoints() {
    let mimo: Vec<_> = models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) == Family::MimoV2)
        .collect();
    let Some(mimo) = cached_in_shard(mimo, "chat_template.jinja", "a MiMo entry") else {
        return;
    };
    for case in mimo {
        let path = cached_file(&case.repo, "chat_template.jinja")
            .expect("cached_in_shard kept only the cached ones");
        let theirs = std::fs::read_to_string(&path).expect("read the checkpoint's chat template");
        assert_eq!(
            vendored_template(
                &tokenizer_core::families::mimo_v2::MIMO_V2,
                "mimo-v2.6-flash"
            ),
            theirs.as_str(),
            "the vendored {} chat template has drifted from the checkpoint's; \
             re-vendor it and re-run the production parity sweep",
            case.name
        );
    }
}

#[test]
fn vendored_glm_chat_templates_match_their_checkpoints() {
    let glm: Vec<_> = models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) == Family::Glm5)
        .collect();
    let Some(glm) = cached_in_shard(glm, "chat_template.jinja", "a GLM-5 entry") else {
        return;
    };
    for case in glm {
        let path = cached_file(&case.repo, "chat_template.jinja")
            .expect("cached_in_shard kept only the cached ones");
        let theirs = std::fs::read_to_string(&path).expect("read the checkpoint's chat template");
        // These quants still ship the original tool-result ordering block.
        let expected = match case.repo.as_str() {
            "nvidia/GLM-5.3-NVFP4" | "RadixArk/GLM-5.3-NVFP4" => {
                include_str!("../testdata/checkpoint_templates/glm-5.3.jinja")
            }
            _ => vendored_template(&tokenizer_core::families::glm5::GLM5, "glm-5.3"),
        };
        assert_eq!(
            expected,
            theirs.as_str(),
            "the vendored {} chat template has drifted from the checkpoint's; \
             re-vendor it and re-run the production parity sweep",
            case.name
        );
    }
}

/// A published table shadows the engine's own reader of the weights directory
/// (`max/mach/crates/engine-sched/src/formatspec_vocab.rs`), so the two must agree on every
/// row, or a grammar masks over bytes the encoder never emits.
#[test]
fn published_vocabularies_match_the_engine_s_checkpoint_reader() {
    let subjects = subjects();
    let publishing: Vec<_> = subjects
        .iter()
        .filter_map(|subject| subject.native.vocabulary().map(|ours| (ours, subject)))
        .collect();
    if publishing.is_empty() {
        eprintln!("no cached subject publishes a vocabulary, skipping this shard's sweep");
        return;
    }
    for (ours, subject) in publishing {
        let read =
            |file| cached_file(&subject.repo, file).and_then(|p| std::fs::read_to_string(p).ok());
        let json = read("tokenizer.json").expect("subjects are the cached ones");
        let theirs = match tokenizer_models::byte_level::vocabulary_from_checkpoint(
            &json,
            read("tokenizer_config.json").as_deref(),
        ) {
            Ok(theirs) => theirs,
            // Gemma 4 publishes a table because the engine cannot read its file.
            Err(tokenizer_models::byte_level::ByteLevelVocabError::NotByteLevel(_)) => continue,
            Err(e) => panic!("[{}] the checkpoint reader refused it: {e}", subject.name),
        };
        assert_eq!(
            ours.lens(),
            theirs.lens(),
            "[{}] row boundaries",
            subject.name
        );
        assert_eq!(ours.bytes(), theirs.bytes(), "[{}] row bytes", subject.name);
        assert_eq!(
            ours.special_ids(),
            theirs.special_ids(),
            "[{}] special ids",
            subject.name
        );
    }
}

/// Added tokens declared only in `tokenizer_config.json`, which the embedded `tokenizers`
/// reference cannot see. `AutoTokenizer` unions both. See `tokenizer/docs/qwen-parity.md`.
fn decoder_only_added_ids(subject: &Subject) -> Vec<u32> {
    let declared: std::collections::HashSet<u32> = cached_file(&subject.repo, "tokenizer.json")
        .and_then(|p| std::fs::read(p).ok())
        .and_then(|b| serde_json::from_slice::<serde_json::Value>(&b).ok())
        .and_then(|j| j.get("added_tokens")?.as_array().cloned())
        .into_iter()
        .flatten()
        .filter_map(|t| Some(t.get("id")?.as_u64()? as u32))
        .collect();
    let mut ids: Vec<u32> = subject
        .native
        .special_token_ids()
        .into_iter()
        .flat_map(|m| m.values())
        .copied()
        .filter(|id| !declared.contains(id))
        .collect();
    ids.sort_unstable();
    ids
}

fn comparable_specials(subject: &Subject) -> Vec<String> {
    let gap = decoder_only_added_ids(subject);
    let mut added: Vec<String> = subject
        .native
        .special_token_ids()
        .map(|m| {
            m.iter()
                .filter(|(_, id)| !gap.contains(id))
                .map(|(k, _)| k.clone())
                .collect()
        })
        .unwrap_or_default();
    added.sort_unstable();
    added
}

#[test]
fn the_only_gap_against_the_reference_is_a_decoder_only_added_token() {
    for subject in subjects() {
        let gap = decoder_only_added_ids(&subject);
        let expected = match subject.name.as_str() {
            "Qwen/Qwen3.5-9B" | "Qwen/Qwen3.6-27B" => (248_070..=248_076).collect(),
            _ => Vec::new(),
        };
        assert_eq!(
            gap, expected,
            "[{}] declares added tokens its own tokenizer.json does not, which no \
             documented exception covers",
            subject.name
        );
    }
}

/// A mis-flagged token changes nothing an encode sweep can see, only decode.
#[test]
fn added_tokens_match_their_checkpoints() {
    let mut checked = 0;
    for subject in subjects() {
        let Some(theirs) = checkpoint_added_tokens(&subject.repo) else {
            continue;
        };
        let ours = subject
            .native
            .special_token_ids()
            .expect("fast path has specials");
        for (id, (content, special)) in &theirs {
            assert_eq!(
                ours.get(content),
                Some(id),
                "[{}] {content:?} should be id {id}, per the checkpoint",
                subject.name
            );
            let survives_skip = subject.native.preserves_special_id(*id);
            assert_eq!(
                survives_skip, !*special,
                "[{}] {content:?} (id {id}) is special={special} in the checkpoint",
                subject.name
            );
        }
        for content in ours.keys() {
            assert!(
                theirs.values().any(|(c, _)| c == content),
                "[{}] we declare {content:?}, which the checkpoint does not",
                subject.name
            );
        }
        checked += theirs.len();
    }
    assert!(checked > 0, "no checkpoint added-token table was read");
}

/// Union of both declaration sites: Qwen 3.5/3.6 list 26 in `tokenizer.json` and 33 in
/// `tokenizer_config.json`; `RadixArk/Qwen3.8-27B-NVFP4` inverts that. Serving sees both.
fn checkpoint_added_tokens(repo: &str) -> Option<std::collections::BTreeMap<u32, (String, bool)>> {
    fn parse(path: Option<std::path::PathBuf>) -> Option<serde_json::Value> {
        serde_json::from_slice(&std::fs::read(path?).ok()?).ok()
    }

    let entry = |id: u32, t: &serde_json::Value| {
        Some((
            id,
            (
                t.get("content")?.as_str()?.to_string(),
                t.get("special").and_then(serde_json::Value::as_bool)?,
            ),
        ))
    };

    let mut added = std::collections::BTreeMap::new();
    if let Some(json) = parse(cached_file(repo, "tokenizer.json"))
        && let Some(entries) = json.get("added_tokens").and_then(|v| v.as_array())
    {
        for t in entries {
            if let Some((id, v)) = t
                .get("id")
                .and_then(|i| i.as_u64())
                .and_then(|i| entry(i as u32, t))
            {
                added.insert(id, v);
            }
        }
    }
    if let Some(json) = parse(cached_file(repo, "tokenizer_config.json"))
        && let Some(decoder) = json.get("added_tokens_decoder").and_then(|v| v.as_object())
    {
        for (id, t) in decoder {
            if let Some((id, v)) = id.parse().ok().and_then(|id| entry(id, t)) {
                added.insert(id, v);
            }
        }
    }
    (!added.is_empty()).then_some(added)
}

#[test]
fn v41_engram_map_matches_checkpoint_normalization_row_for_row() {
    let cases = models::all()
        .into_iter()
        .filter(|m| Family::detect(&m.name) == Family::DeepSeekV41)
        .collect();
    let Some(cases) = cached_in_shard(cases, "tokenizer.json", "DeepSeek V4.1") else {
        return;
    };
    for case in cases {
        let path = cached_file(&case.repo, "tokenizer.json").unwrap();
        let backend = tokenizers::Tokenizer::from_file(path).unwrap();
        let expected = tokenizer_models::engram::compressed_token_map_from_backend(&backend);
        let native = tokenizer_models::engram::deepseek_v41_token_map();
        assert_eq!(native.size, expected.size, "{} compressed size", case.repo);
        assert_eq!(
            native.map, expected.map,
            "{} every compressed id",
            case.repo
        );
    }
}

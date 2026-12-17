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
//! `FormatSpec`'s production backend driven from inside Mach: a JSON-schema
//! grammar compiled by the vendored xgrammar, enforced through the same mask
//! path a batch row uses.
//!
//! The fixtures come from the backend's own `test_util`, so a grammar here is
//! compiled over the table the backend's tests compile over.

use std::sync::Arc;

use engine_sched::{GrammarCache, Readiness};
use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice, spec_from_json,
    specs::DEEPSEEK_V41, testing::plan_holding_schemas,
};
use formatspec_engine::{
    Gate, GrammarPayload, GrammarRuntime, StructuralTag, TokenId, VocabInfo, VocabSize,
    XGRAMMAR_SCHEMA_VERSION,
};
use formatspec_xgrammar::{
    XgrammarBackend,
    test_util::{STRING_DELIM, byte_vocab, token_of},
};
use serde_json::{Value, json};

/// A tag whose whole format is a `json_schema` node, with the compact whitespace
/// the fold emits.
fn schema_payload(json_schema: &Value) -> GrammarPayload {
    let document = json!({
        "type": "structural_tag",
        "format": {
            "type": "json_schema",
            "json_schema": json_schema,
            "any_whitespace": false,
            "separators": [",", ":"],
        },
    });
    GrammarPayload::Xgrammar {
        schema_version: XGRAMMAR_SCHEMA_VERSION,
        tag: StructuralTag::from_value(&document),
        gate: Gate::default(),
    }
}

/// Mach's cargo build resolves the *shared* `formatspec_xgrammar_shim` bazel
/// builds. Bazel's own xgrammar tests link the static shim, so nothing else
/// proves the shared one loads.
#[test]
fn the_shared_xgrammar_shim_links_from_a_cargo_build() {
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime
        .admit(&schema_payload(&json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        })))
        .expect("admits");

    session.fill();
    assert!(
        session.mask().is_allowed(token_of(b'{')),
        "an object schema opens with a brace"
    );
}

/// A mask indexed by byte value rather than by id would still pass over a
/// byte-per-token vocabulary, so this numbers eight characters in an order of its
/// own. Nothing else here separates the two indexings.
#[test]
fn a_token_id_that_is_not_its_byte_value_still_masks_its_own_character() {
    const ALPHABET: &str = "{}\":,axb";
    let eos = u32::try_from(ALPHABET.chars().count()).expect("small vocab");
    let mut encoded_vocab: Vec<Vec<u8>> = ALPHABET.chars().map(|ch| vec![ch as u8]).collect();
    encoded_vocab.push(b"<eos>".to_vec());
    let info = VocabInfo {
        vocab_size: VocabSize(u32::try_from(encoded_vocab.len()).expect("small vocab")),
        encoded_vocab,
        eos_token_ids: vec![TokenId(eos)],
        specials: vec![(TokenId(eos), b"<eos>".to_vec())],
    };
    let backend = XgrammarBackend::try_new(&info).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime
        .admit(&schema_payload(&json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        })))
        .expect("admits");

    let id_of = |ch: char| TokenId(u32::try_from(ALPHABET.find(ch).expect("in alphabet")).unwrap());
    for ch in r#"{"a":"x"}"#.chars() {
        session.fill();
        assert!(
            session.mask().is_allowed(id_of(ch)),
            "the schema must admit {ch:?}"
        );
        assert_eq!(session.try_consume_tokens(&[id_of(ch)]), 1);
    }

    session.fill();
    assert!(session.mask().is_allowed(TokenId(eos)));
    assert!(session.error().is_none());
}

#[test]
fn a_document_the_schema_forbids_is_rejected_mid_stream() {
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime
        .admit(&schema_payload(&json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "required": ["a"],
        })))
        .expect("admits");

    // `b` is not the required property, so the grammar closes on the key's first
    // byte rather than at the end of the document.
    session.fill();
    assert_eq!(
        session.try_consume_tokens(&[token_of(b'{'), token_of(b'"')]),
        2
    );
    session.fill();
    assert!(!session.mask().is_allowed(token_of(b'b')));
    assert_eq!(session.try_consume_tokens(&[token_of(b'b')]), 0);
    assert!(
        session.error().is_none(),
        "a forbidden token is the grammar's answer, not a failure of the session"
    );
}

/// A tag whose whole format is a sequence of `token` nodes. The scheduler tests
/// lean on this form: it makes a grammar over token ids directly, so a fixture
/// needs no tokenizer whose surfaces spell out a document.
#[test]
fn a_token_sequence_tag_compiles_and_forces_its_tokens() {
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let payload = formatspec_engine::token_seq_spec(&[u32::from(b'a'), u32::from(b'b')]);
    let mut session = runtime.admit(&payload).expect("admits");

    session.fill();
    assert!(session.mask().is_allowed(token_of(b'a')));
    assert!(!session.mask().is_allowed(token_of(b'b')));
    assert_eq!(session.try_consume_tokens(&[token_of(b'a')]), 1);
    session.fill();
    assert!(session.mask().is_allowed(token_of(b'b')));
    assert!(session.error().is_none());
}

/// A string's `minLength` has to be enforced, not merely parsed. A lower bound is
/// observable only as the closing quote being *absent* while the string is still
/// too short; nothing else distinguishes an enforced minimum from a dropped one.
#[test]
fn a_string_min_length_is_enforced() {
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));

    let mut session = runtime
        .admit(&schema_payload(&json!({
            "type": "object",
            "properties": {"bar": {"type": "string", "minLength": 4}},
            "required": ["bar"],
        })))
        .expect("admits");

    // Walk to the second character of the value: `{"bar":"a`.
    for byte in br#"{"bar":"a"# {
        session.fill();
        assert!(
            session.mask().is_allowed(token_of(*byte)),
            "the schema must admit {:?}",
            char::from(*byte)
        );
        assert_eq!(session.try_consume_tokens(&[token_of(*byte)]), 1);
    }

    // One character in, three short of the minimum: closing the string here
    // would produce `"a"`, which the schema forbids.
    session.fill();
    assert!(
        !session.mask().is_allowed(token_of(b'"')),
        "minLength 4 must forbid closing the string after one character"
    );
    assert!(
        session.mask().is_allowed(token_of(b'b')),
        "and must still admit another character"
    );
}

/// The same `minLength` on the delimited-string path a tool call takes, where it
/// binds only because the delimiter is declared special: every byte of Gemma 4's
/// `<|"|>` is also ordinary string content, so an undeclared delimiter counts as
/// five more characters to the matcher while the decoder ends the value there.
#[test]
fn a_string_min_length_is_enforced_on_the_delimited_path() {
    const DELIM: TokenId = TokenId(STRING_DELIM);
    let vocab = |special: bool| {
        let mut v = byte_vocab();
        if special {
            v.specials.push((DELIM, br#"<|"|>"#.to_vec()));
        }
        v
    };
    let payload = GrammarPayload::Xgrammar {
        schema_version: XGRAMMAR_SCHEMA_VERSION,
        tag: StructuralTag::from_value(&json!({
            "type": "structural_tag",
            "format": {
                "type": "json_schema",
                "json_schema": {
                    "type": "object",
                    "properties": {"bar": {"type": "string", "minLength": 12}},
                    "required": ["bar"],
                },
                "any_whitespace": false,
                "separators": [",", ":"],
                "string_value_delimiter_token": DELIM.get(),
                "require_object_root": true,
                "reject_unsupported": true,
            },
        })),
        gate: Gate::default(),
    };
    // The vocabulary that does not declare it is the control: without it the
    // assertion below would pass for the wrong reason, since the mask allows the
    // delimiter as content either way.
    for (special, want_allowed) in [(false, true), (true, false)] {
        let backend = XgrammarBackend::try_new(&vocab(special)).expect("builds a backend");
        let mut runtime = GrammarRuntime::new(Arc::new(backend));
        let mut session = runtime.admit(&payload).expect("admits");
        for byte in br#"{"bar":"# {
            session.fill();
            assert!(
                session.mask().is_allowed(token_of(*byte)),
                "the schema must admit {:?} here",
                char::from(*byte)
            );
            assert_eq!(session.try_consume_tokens(&[token_of(*byte)]), 1);
        }
        session.fill();
        assert!(
            session.mask().is_allowed(DELIM),
            "the value opens with the delimiter token"
        );
        assert_eq!(session.try_consume_tokens(&[DELIM]), 1);
        session.fill();
        assert_eq!(session.try_consume_tokens(&[token_of(b'a')]), 1);

        // One character in, eleven short of the minimum.
        session.fill();
        assert_eq!(
            session.mask().is_allowed(DELIM),
            want_allowed,
            "special={special}: a declared delimiter cannot close the value early"
        );
    }
}

/// A schema's `properties` order is the order the model has to write them in, so
/// it has to survive the tag being built around it. Sorted order would put `next`
/// before `value`, forcing a different first byte here.
#[test]
fn a_schema_keeps_its_property_order_through_the_tag() {
    let payload = schema_payload(&json!({
        "type": "object",
        "properties": {"value": {"type": "string"}, "next": {"type": "null"}},
        "required": ["value", "next"],
    }));
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let mut runtime = GrammarRuntime::new(Arc::new(backend));
    let mut session = runtime.admit(&payload).expect("admits");
    for byte in br#"{"v"# {
        session.fill();
        assert!(
            session.mask().is_allowed(token_of(*byte)),
            "the first required property is the one the schema declared first"
        );
        assert_eq!(session.try_consume_tokens(&[token_of(*byte)]), 1);
    }
}

#[test]
fn oversized_grammar_hands_off_a_session_without_caching_it() {
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let cache = GrammarCache::with_limits(Arc::new(backend), 4, 1);
    let payload = schema_payload(&json!({"type": "object"}));
    let grammar = serde_json::to_string(&payload).expect("serializes");

    assert_eq!(cache.ensure_compiled(&grammar), Readiness::Compiling);
    assert_eq!(cache.compile_blocking(&grammar), Readiness::Ready);
    assert_eq!(cache.positive_len(), 0);
    assert_eq!(cache.positive_bytes(), 0);
    assert_eq!(cache.negative_len(), 0);
    let mut gated_payload = payload.clone();
    let GrammarPayload::Xgrammar { ref mut gate, .. } = gated_payload;
    gate.suspend_until = vec![token_of(b'x')];
    let gated_frame = serde_json::to_string(&gated_payload).expect("serializes");
    let (mut session, gate) = cache
        .session(&gated_frame)
        .expect("the compile serves a request");
    assert_eq!(gate, *gated_payload.gate());
    session.fill();
    assert!(session.mask().is_allowed(token_of(b'{')));
    assert_eq!(
        session.try_consume_tokens(&[token_of(b'{'), token_of(b'}')]),
        2
    );
    assert!(session.error().is_none());
    let (mut shared, _) = cache
        .session(&grammar)
        .expect("a second waiter forks the same compile");
    shared.fill();
    assert!(
        shared.mask().is_allowed(token_of(b'{')),
        "the fork starts where the grammar does, not where the first claim is"
    );
    assert_eq!(cache.release_unwanted_handoffs([]), 1);
    assert_eq!(cache.lookup(&grammar), Readiness::Compiling);
    assert_eq!(cache.compile_blocking(&grammar), Readiness::Ready);
    assert_eq!(cache.stats().1, 2, "a repeat needs a fresh compile");
}

#[test]
fn unclaimed_oversized_compiles_have_a_bounded_handoff_queue() {
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let cache = GrammarCache::with_limits(Arc::new(backend), 128, 1);
    let grammars: Vec<String> = (0..5)
        .map(|value| {
            serde_json::to_string(&schema_payload(&json!({
                "type": "string", "enum": [value.to_string()],
            })))
            .expect("serializes")
        })
        .collect();
    for grammar in &grammars {
        assert_eq!(cache.compile_blocking(grammar), Readiness::Ready);
    }
    assert_eq!(cache.lookup(&grammars[0]), Readiness::Compiling);
    for grammar in &grammars[1..] {
        assert!(cache.session(grammar).is_some());
    }
    assert_eq!(cache.memory().handoffs, 4);
    assert_eq!(cache.positive_bytes(), 0);
    assert_eq!(cache.negative_len(), 0);
}

fn enum_grammars(count: usize) -> Vec<String> {
    (0..count)
        .map(|value| {
            serde_json::to_string(&schema_payload(&json!({
                "type": "string", "enum": [value.to_string()],
            })))
            .expect("serializes")
        })
        .collect()
}

#[test]
fn memory_reports_cached_templates_and_parked_handoffs_apart() {
    let grammars = enum_grammars(3);
    let backend = || Arc::new(XgrammarBackend::try_new(&byte_vocab()).expect("builds"));

    let cached = GrammarCache::with_limits(backend(), 128, 0);
    for grammar in &grammars {
        assert_eq!(cached.compile_blocking(grammar), Readiness::Ready);
    }
    let memory = cached.memory();
    assert_eq!(memory.templates, 3);
    assert_eq!(memory.template_bytes, cached.positive_bytes() as u64);
    assert!(memory.template_bytes > 0);
    assert_eq!((memory.handoffs, memory.handoff_bytes), (0, 0));
    assert_eq!((memory.compiles_in_flight, memory.compiles_pending), (0, 0));

    let parked = GrammarCache::with_limits(backend(), 128, 1);
    for grammar in &grammars {
        assert_eq!(parked.compile_blocking(grammar), Readiness::Ready);
    }
    let memory = parked.memory();
    assert_eq!((memory.templates, memory.template_bytes), (0, 0));
    assert_eq!(memory.handoffs, 3);
    assert!(memory.handoff_bytes > 0);

    assert!(parked.session(&grammars[0]).is_some());
    assert_eq!(parked.memory().handoffs, 3, "a claim forks the handoff");
    assert_eq!(parked.release_unwanted_handoffs([]), 3);
    assert_eq!(parked.memory().handoff_bytes, 0);
}

#[test]
fn releasing_unwanted_handoffs_keeps_only_grammars_still_waited_for() {
    let grammars = enum_grammars(3);
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let cache = GrammarCache::with_limits(Arc::new(backend), 128, 1);
    assert!(!cache.has_handoffs());
    assert_eq!(cache.release_unwanted_handoffs([]), 0);
    for grammar in &grammars {
        assert_eq!(cache.compile_blocking(grammar), Readiness::Ready);
    }

    assert_eq!(
        cache.release_unwanted_handoffs([grammars[1].as_str(), "not a frame"]),
        2
    );
    assert_eq!(cache.memory().handoffs, 1);
    assert_eq!(
        cache.lookup(&grammars[0]),
        Readiness::Compiling,
        "a released grammar compiles again on its next request"
    );
    assert!(cache.session(&grammars[1]).is_some());
    assert!(cache.has_handoffs(), "kept until no request wants it");
    assert_eq!(cache.release_unwanted_handoffs([]), 1);
    assert!(!cache.has_handoffs());
}

/// Definitions chained through `$ref` past `FormatSpec`'s depth bound. On the
/// compile worker's old 2 MiB stack this shape overflowed and killed a decoder.
#[test]
fn a_schema_nested_too_deep_through_refs_fails_on_the_compile_worker() {
    let mut defs = serde_json::Map::new();
    for i in 0..900 {
        defs.insert(
            format!("d{i}"),
            json!({"type": "object", "properties": {"next": {"$ref": format!("#/$defs/d{}", i + 1)}}}),
        );
    }
    defs.insert("d900".into(), json!({"type": "string"}));
    let grammar = serde_json::to_string(&schema_payload(
        &json!({"$ref": "#/$defs/d0", "$defs": defs}),
    ))
    .expect("serializes");
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    let cache = GrammarCache::new(Arc::new(backend), 4);

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    let readiness = loop {
        match cache.ensure_compiled(&grammar) {
            Readiness::Compiling if std::time::Instant::now() < deadline => {
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            readiness => break readiness,
        }
    };
    let Readiness::Failed(error) = readiness else {
        panic!("expected a refusal, got {readiness:?}");
    };
    assert!(error.to_string().contains("$refs are expanded"), "{error}");
}

const V41_TOOLS: &str = r#"[{"type": "function", "function": {"name": "get_weather", "parameters": {
    "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]"#;

const V41_CALL: &str = concat!(
    "\n\n<｜DSML｜ calls>\n",
    "<｜DSML｜ invoke name=\"get_weather\">\n",
    "<｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n",
    "</｜DSML｜ invoke>\n",
    "</｜DSML｜ calls>",
);

/// A JSON call written as content, then DSML closers, so no calls opener ever
/// started the block.
const V41_FOREIGN_TURN: &str = concat!(
    "I'll create the file now.\n\n",
    "<tool_call>{\"name\":\"write\",\"arguments\":{\"filePath\":\"/tmp/notes.md\"}}</tool_call>",
    "</｜DSML｜ parameter>\n</｜DSML｜ invoke>\n</｜DSML｜ calls>",
);

/// The shipped DeepSeek-V4.1 grammar for `tool_choice`, admitted through the
/// runtime Mach drives a batch row with.
fn deepseek_v41_session(tool_choice: ToolChoice) -> formatspec_engine::MatcherSession {
    let spec = spec_from_json(DEEPSEEK_V41).expect("the shipped DeepSeek-V4.1 spec is valid");
    let planned = plan_holding_schemas(
        &spec,
        &ConstraintRequest {
            tools_json: V41_TOOLS,
            tool_choice,
            response_schema: None,
            parallel_tool_calls: true,
            reasoning_intent: ReasoningIntent::Off,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
    )
    .expect("the tool set plans");
    let payload = planned.payload.expect("tools plan a payload");
    let backend = XgrammarBackend::try_new(&byte_vocab()).expect("the vocab builds a backend");
    GrammarRuntime::new(Arc::new(backend))
        .admit(&payload)
        .expect("admits")
}

/// How many leading bytes of `text` the grammar takes, one token per byte.
fn bytes_taken(session: &mut formatspec_engine::MatcherSession, text: &str) -> usize {
    for (taken, byte) in text.bytes().enumerate() {
        session.fill();
        if session.error().is_some() || !session.mask().is_allowed(token_of(byte)) {
            return taken;
        }
        assert_eq!(session.try_consume_tokens(&[token_of(byte)]), 1);
    }
    text.len()
}

#[test]
fn a_deepseek_v41_turn_refuses_a_foreign_envelope_in_free_text() {
    let opener = "<tool_call>";
    let refused_at = V41_FOREIGN_TURN.find(opener).expect("has the opener") + opener.len() - 1;
    let mut session = deepseek_v41_session(ToolChoice::Auto);
    assert_eq!(bytes_taken(&mut session, V41_FOREIGN_TURN), refused_at);
    assert!(
        session.error().is_none(),
        "a forbidden byte is the grammar's answer, not a failure of the session"
    );
}

#[test]
fn a_deepseek_v41_turn_still_takes_text_and_its_own_calls_block() {
    for text in [
        "I'll check the weather.".to_string(),
        format!("Checking.{V41_CALL}"),
        V41_CALL.replace("Paris", "<tool_call>{\"a\":1}</tool_call>"),
    ] {
        let mut session = deepseek_v41_session(ToolChoice::Auto);
        assert_eq!(bytes_taken(&mut session, &text), text.len(), "{text:?}");
    }
}

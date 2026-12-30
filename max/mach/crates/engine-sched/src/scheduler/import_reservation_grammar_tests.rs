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
//! A decoder reservation's grammar on the unified KV pool: one this engine's
//! compiler already refused is refused at the reservation, before a prefill
//! leg runs; a grant starts compiling any other, and keeps an oversized
//! compile parked for the import until the reservation ends.

use std::{sync::Arc, time::Duration};

use engine_core::{
    EngineError,
    disagg::{DisaggConfig, DisaggRole, ImportRefusal, ImportReservation},
    pipeline_artifact::test_support::kv_layout,
    request::RequestId,
};
use engine_kv::{LayoutBounds, UnifiedKvCache};

use crate::{Decoder, Grammar, GrammarCache, Readiness, Scheduler, SchedulerConfig};

const PAGE: usize = 16;

/// An importing decoder with `seats` decode seats.
fn decoder(seats: usize) -> Scheduler {
    let config = SchedulerConfig {
        max_batch_size: seats,
        max_seq_len: 256,
        disagg: DisaggConfig {
            role: Some(DisaggRole::Import),
            ..DisaggConfig::default()
        },
        ..SchedulerConfig::default()
    };
    let kv = Arc::new(UnifiedKvCache::for_scheduler_test(
        &kv_layout(PAGE, &[(4, None)]),
        &LayoutBounds::for_test(config.max_seq_len, config.max_batch_size),
        64,
    ));
    Scheduler::serving(
        config,
        kv,
        // `grammar_vocab`'s `<eos>`.
        Grammar {
            stop_tokens: vec![1],
            ..Grammar::none()
        },
        Decoder {
            position_ids: false,
            lookback: false,
            successor_replay: false,
            sampleable_vocab: 4,
        },
        None,
        Arc::new(crate::SystemClock),
    )
}

fn grammar_vocab() -> formatspec_engine::VocabInfo {
    use formatspec_engine::{TokenId, VocabInfo, VocabSize};
    let encoded_vocab = vec![
        b"<pad>".to_vec(),
        b"<eos>".to_vec(),
        b"a".to_vec(),
        b"b".to_vec(),
    ];
    let vocab_size = VocabSize(u32::try_from(encoded_vocab.len()).expect("a small vocabulary"));
    VocabInfo {
        encoded_vocab,
        vocab_size,
        eos_token_ids: vec![TokenId(1)],
        specials: vec![
            (TokenId(0), b"<pad>".to_vec()),
            (TokenId(1), b"<eos>".to_vec()),
        ],
    }
}

fn prompt() -> Vec<i64> {
    (100..140).collect()
}

fn reserve(
    sched: &mut Scheduler,
    id: u64,
    grammar: Option<String>,
) -> Result<ImportReservation, EngineError> {
    let mut reply = sched.request_manager().reserve_kv_import(
        RequestId(id),
        prompt(),
        4,
        Duration::from_secs(30),
        grammar,
    );
    let _ = sched.construct_batch();
    reply.try_recv().expect("reservation command processed")
}

/// A grammar frame xgrammar is never asked to compile: a `$ref` chain past
/// `FormatSpec`'s depth bound.
fn grammar_too_deep() -> String {
    let mut defs = serde_json::Map::new();
    for i in 0..400 {
        defs.insert(
            format!("d{i}"),
            serde_json::json!({"type": "object", "properties": {
                "next": {"$ref": format!("#/$defs/d{}", i + 1)}
            }}),
        );
    }
    defs.insert("d400".into(), serde_json::json!({"type": "string"}));
    let tag = serde_json::json!({"type": "structural_tag", "format": {
        "type": "json_schema",
        "json_schema": {"$ref": "#/$defs/d0", "$defs": defs},
    }});
    serde_json::to_string(&formatspec_engine::GrammarPayload::Xgrammar {
        schema_version: formatspec_engine::XGRAMMAR_SCHEMA_VERSION,
        tag: formatspec_engine::StructuralTag::from_value(&tag),
        gate: formatspec_engine::Gate::default(),
    })
    .expect("serializes")
}

fn token_grammar() -> String {
    serde_json::to_string(&formatspec_engine::token_seq_spec(&[2, 3])).expect("serializes")
}

/// Waits for the compile a reservation started to resolve.
fn compiled(cache: &GrammarCache, grammar: &str) -> Readiness {
    let deadline = std::time::Instant::now() + Duration::from_secs(30);
    loop {
        match cache.lookup(grammar) {
            Readiness::Compiling if std::time::Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(5));
            }
            readiness => return readiness,
        }
    }
}

fn cache_with_budget(budget: usize) -> GrammarCache {
    crate::grammar_cache_with_budget(&grammar_vocab(), 8, budget).expect("the backend builds")
}

/// A grammar this decoder already failed to compile is refused at the
/// reservation with the error the import itself would end with, before a
/// prefill leg runs; a granted reservation starts compiling any other grammar.
#[test]
fn a_reservation_refuses_a_grammar_known_not_to_compile_and_compiles_the_rest() {
    let mut sched = decoder(4);
    let cache = cache_with_budget(0);
    sched.set_grammar_cache(Some(cache.clone()));
    let bad = grammar_too_deep();
    let good = token_grammar();

    reserve(&mut sched, 1, Some(bad.clone())).expect("a grammar never seen is granted");
    assert!(matches!(compiled(&cache, &bad), Readiness::Failed(_)));
    // Answered on the caller's thread, before the scheduler ticks.
    let mut reply = sched.request_manager().reserve_kv_import(
        RequestId(2),
        prompt(),
        4,
        Duration::from_secs(30),
        Some(bad),
    );
    let refused = reply
        .try_recv()
        .expect("answered without a scheduler tick")
        .expect_err("a grammar known not to compile is refused");
    let EngineError::InvalidGrammar(message) = refused else {
        panic!("expected InvalidGrammar, got {refused:?}");
    };
    assert!(message.starts_with("grammar does not compile"), "{message}");

    reserve(&mut sched, 2, Some(good.clone())).expect("a compilable grammar is granted");
    assert_eq!(compiled(&cache, &good), Readiness::Ready);
}

/// A decoder asked while full spends nothing on the grammar: the router asks
/// every full decoder in a failover, and again each round it waits.
#[test]
fn a_reservation_refused_for_capacity_starts_no_compile() {
    let mut sched = decoder(1);
    let cache = cache_with_budget(0);
    sched.set_grammar_cache(Some(cache.clone()));
    reserve(&mut sched, 1, None).expect("the one seat");

    let full = reserve(&mut sched, 2, Some(token_grammar())).expect_err("no seat");

    assert!(
        matches!(
            full,
            EngineError::ImportCapacityExhausted(ImportRefusal::NoSeat)
        ),
        "{full:?}"
    );
    let memory = cache.memory();
    assert_eq!(
        (
            memory.compiles_in_flight,
            memory.compiles_pending,
            cache.stats().2
        ),
        (0, 0, 0),
        "no compile started, queued, or finished"
    );
}

/// A grammar too large to cache is parked for one taker. The import that
/// will claim the one its grant started has not arrived yet, so the grant
/// keeps it until the reservation ends.
#[test]
fn a_granted_reservation_keeps_its_oversized_compile_until_it_ends() {
    let mut sched = decoder(4);
    let cache = cache_with_budget(1);
    sched.set_grammar_cache(Some(cache.clone()));
    let grammar = token_grammar();
    let grant = reserve(&mut sched, 1, Some(grammar.clone())).expect("granted");
    assert_eq!(compiled(&cache, &grammar), Readiness::Ready);
    assert_eq!(cache.memory().handoffs, 1, "past the byte budget");

    for _ in 0..3 {
        let _ = sched.construct_batch();
    }
    assert_eq!(cache.memory().handoffs, 1, "kept for the import");

    sched.request_manager().release_kv_import(grant.token);
    let _ = sched.construct_batch();
    assert_eq!(cache.memory().handoffs, 0, "released with the reservation");
}

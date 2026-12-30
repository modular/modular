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

include!("pipeline/support.rs");

use std::collections::BTreeMap;

use engine_core::{
    EngineError, GrammarSpec, PrefillRefusal, PrefillRefusalReason, Submission, SubmitKind,
    TextSubmit,
    engine_handle::{ExportRelease, KvExportHandle},
};
use engine_proto::v1::PipelineSampling;

#[tokio::test(flavor = "current_thread")]
async fn queued_cancel_survives_admission_and_keeps_replica_healthy() {
    let harness = Harness::start(2, false, false).await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5], 3, true))
        .unwrap();
    // No await: the coordinator has never seen the submitted request.
    harness.engine.cancel(stream.id());
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(stream.error(), Some(StreamError::Cancelled)));
    assert!(harness.plans[0].lock().unwrap().is_empty());
    assert!(harness.engine.is_serving());
    let next = harness
        .engine
        .submit(Submission::text(&[10], 2, true))
        .unwrap();
    assert_eq!(tokens(&next).await, vec![11, 12]);
    assert!(next.error().is_none());
    harness.shutdown().await;
}
/// The pipeline cannot enforce a grammar, so the request is refused up front as
/// unsupported (a client error) rather than failing later as an execution error.
#[tokio::test(flavor = "current_thread")]
async fn a_grammar_request_is_refused_as_not_supported() {
    let harness = Harness::start(2, false, false).await;
    let grammar = GrammarSpec {
        grammar: "{}".into(),
    };
    let err = harness
        .engine
        .submit(Submission {
            tokens: &[5],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 3,
                ignore_eos: true,
                grammar: Some(grammar),
                ..TextSubmit::default()
            }),
        })
        .expect_err("the pipeline has no constrained sampling");
    assert!(
        matches!(&err, EngineError::RequestNotSupported(feature)
            if feature == "PP constrained sampling"),
        "{err:?}"
    );
    assert!(harness.plans[0].lock().unwrap().is_empty());
    assert!(harness.engine.is_serving());
    let next = harness
        .engine
        .submit(Submission::text(&[10], 2, true))
        .unwrap();
    assert_eq!(tokens(&next).await, vec![11, 12]);
    harness.shutdown().await;
}

/// The pipeline tracks no reasoning span, so a thinking temperature is refused
/// on every model: as unsupported when the model names the span tokens, and as
/// a single engine refuses it when the model names none.
#[tokio::test(flavor = "current_thread")]
async fn a_thinking_temperature_is_refused_on_every_model() {
    let thinking = || Submission {
        tokens: &[10],
        tracker: None,
        kind: SubmitKind::Text(TextSubmit {
            max_new_tokens: 2,
            ignore_eos: true,
            sampling: SamplerOverrides {
                thinking_temperature: Some(0.6),
                ..SamplerOverrides::default()
            },
            ..TextSubmit::default()
        }),
    };
    let harness = Harness::start(2, false, false).await;
    let err = harness
        .engine
        .submit(thinking())
        .expect_err("no reasoning span");
    assert!(
        matches!(&err, EngineError::RequestNotSupported(feature)
            if feature == "thinking_temperature on a model that names no reasoning tokens"),
        "{err:?}"
    );
    harness.shutdown().await;

    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_rows: 1,
            microbatch_rows: 1,
            reasoning: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let err = harness
        .engine
        .submit(thinking())
        .expect_err("the pipeline tracks no reasoning span");
    assert!(
        matches!(&err, EngineError::RequestNotSupported(feature)
            if feature == "PP thinking_temperature"),
        "{err:?}"
    );
    assert!(harness.engine.is_serving());
    harness.shutdown().await;
}

/// The KV export leg pins `thinking_temperature` to 0 on every model, so a
/// pipeline admits it.
#[tokio::test(flavor = "current_thread")]
async fn an_export_leg_with_a_pinned_thinking_temperature_is_admitted() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            prefix_caching: true,
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let prompt: Vec<i64> = (0..40).map(|i| 10 + i).collect();
    let exported = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: SamplerOverrides {
                    temperature: Some(0.0),
                    thinking_temperature: Some(0.0),
                    ..SamplerOverrides::default()
                },
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .expect("the export leg is exempt");
    assert!(tokens(&exported).await.is_empty());
    assert!(exported.error().is_none(), "{:?}", exported.error());
    let handle = export.result().expect("published").clone().unwrap();
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

/// The tail samples each row with the request's parameters, seeded as a
/// single engine seeds that step: the base seed advanced by the request's
/// whole context. Greedy rows carry no parameters.
#[tokio::test(flavor = "current_thread")]
async fn a_sampled_request_carries_step_seeded_parameters_to_the_tail() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry::default(),
    )
    .await;
    let sampled = SamplerOverrides {
        temperature: Some(0.7),
        top_k: Some(20),
        top_p: Some(0.9),
        seed: Some(1000),
        ..SamplerOverrides::default()
    };
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &[5, 6],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 3,
                ignore_eos: true,
                sampling: sampled,
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![7, 8, 9]);
    let sampled_rows = |plans: &[PipelinePlan]| -> Vec<Option<PipelineSampling>> {
        plans
            .iter()
            .flat_map(|plan| &plan.rows)
            .filter(|row| row.sample)
            .map(|row| row.sampling)
            .collect()
    };
    let step = |seed| {
        Some(PipelineSampling {
            seed,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.9,
        })
    };
    // Contexts of 2, 3 and 4 tokens: the prompt, then each committed token.
    assert_eq!(
        sampled_rows(&harness.plans[1].lock().unwrap()),
        [step(1002), step(1003), step(1004)]
    );
    harness.plans[1].lock().unwrap().clear();
    let greedy = harness
        .engine
        .submit(Submission::text(&[10], 2, true))
        .unwrap();
    assert_eq!(tokens(&greedy).await, vec![11, 12]);
    assert_eq!(
        sampled_rows(&harness.plans[1].lock().unwrap()),
        [None, None]
    );
    harness.shutdown().await;
}

/// A request that sets no sampling takes the pipeline's defaults, as a
/// complete engine's does, and each unseeded request gets its own seed.
#[tokio::test(flavor = "current_thread")]
async fn a_request_without_sampling_takes_the_pipelines_defaults() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            sampler: engine_core::SamplerConfig {
                temperature: 0.7,
                top_k: 20,
                top_p: 0.9,
                seed: 1000,
                ..engine_core::SamplerConfig::default()
            },
            ..BatchGeometry::default()
        },
    )
    .await;
    for _ in 0..2 {
        let stream = harness
            .engine
            .submit(Submission::text(&[5, 6], 1, true))
            .unwrap();
        assert_eq!(tokens(&stream).await, vec![7]);
    }
    let rows: Vec<PipelineSampling> = (harness.plans[1].lock().unwrap().iter())
        .flat_map(|plan| &plan.rows)
        .filter_map(|row| row.sample.then_some(row.sampling).flatten())
        .collect();
    assert_eq!(rows.len(), 2, "both requests sample");
    for row in &rows {
        assert_eq!((row.temperature, row.top_k, row.top_p), (0.7, 20, 0.9));
    }
    assert_ne!(
        rows[0].seed, rows[1].seed,
        "each unseeded request has its seed"
    );
    harness.shutdown().await;
}

/// A stochastically speculating tail samples in its fused graph. Each verify
/// row is seeded at the request's committed context, not past its drafts, as a
/// single engine seeds that step.
#[tokio::test(flavor = "current_thread")]
async fn a_verify_row_is_seeded_at_its_committed_context() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            draft_width: 1,
            stochastic_acceptance: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let sampled = SamplerOverrides {
        temperature: Some(0.7),
        top_k: Some(20),
        top_p: Some(0.9),
        seed: Some(1000),
        ..SamplerOverrides::default()
    };
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &[5, 6],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 4,
                ignore_eos: true,
                sampling: sampled,
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![7, 8, 9, 10]);
    let seeds: Vec<_> = harness.plans[1]
        .lock()
        .unwrap()
        .iter()
        .map(|plan| {
            (
                plan.rows[0].draft_tokens,
                plan.rows[0].sampling.map(|s| s.seed),
            )
        })
        .collect();
    // Contexts of 2, 3 and 5 tokens: the prompt, then after each step's
    // commit of one and then two tokens.
    assert_eq!(seeds, [(0, Some(1002)), (1, Some(1003)), (1, Some(1005))]);
    harness.shutdown().await;
}

/// The tail sees one plan rather than a request's history, so it cannot apply
/// presence or frequency penalties; a request that sets one is refused instead
/// of silently sampled without it.
#[tokio::test(flavor = "current_thread")]
async fn a_penalized_request_is_refused_as_not_supported() {
    let harness = Harness::start(2, false, false).await;
    let presence = SamplerOverrides {
        presence_penalty: Some(0.5),
        ..SamplerOverrides::default()
    };
    let frequency = SamplerOverrides {
        frequency_penalty: Some(0.5),
        ..SamplerOverrides::default()
    };
    for penalized in [presence, frequency] {
        let err = harness
            .engine
            .submit(Submission {
                tokens: &[5],
                tracker: None,
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: 3,
                    ignore_eos: true,
                    sampling: penalized,
                    ..TextSubmit::default()
                }),
            })
            .expect_err("the pipeline applies no penalties");
        assert!(
            matches!(&err, EngineError::RequestNotSupported(feature)
                if feature == "PP sampling penalties"),
            "{err:?}"
        );
    }
    assert!(harness.plans[0].lock().unwrap().is_empty());
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_pipeline_cannot_silently_ignore_watermark_parameters() {
    let harness =
        Harness::start_with_geometry(2, false, false, false, 64, vec![], BatchGeometry::default())
            .await;
    let error = harness
        .engine
        .submit(Submission {
            tokens: &[5],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                watermark: Some(engine_core::watermark::WatermarkRequest::Parameters(
                    Box::default(),
                )),
                ..TextSubmit::default()
            }),
        })
        .expect_err("the tail has no watermark profile");
    assert!(matches!(error, EngineError::RequestNotSupported(_)));
    assert!(harness.plans[0].lock().unwrap().is_empty());
    harness.shutdown().await;
}

/// The tail's sampling parameters carry no `min_p`, so a sampled request that
/// sets one is refused. A greedy request is admitted: argmax ignores `min_p`.
#[tokio::test(flavor = "current_thread")]
async fn a_sampled_min_p_request_is_refused_as_not_supported() {
    let harness =
        Harness::start_with_geometry(2, false, false, false, 64, vec![], BatchGeometry::default())
            .await;
    let submit = |temperature: f32| {
        harness.engine.submit(Submission {
            tokens: &[5],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                sampling: SamplerOverrides {
                    temperature: Some(temperature),
                    min_p: Some(0.1),
                    ..SamplerOverrides::default()
                },
                ..TextSubmit::default()
            }),
        })
    };
    let err = submit(0.7).expect_err("the tail applies no min_p");
    assert!(
        matches!(&err, EngineError::RequestNotSupported(feature) if feature == "PP min_p"),
        "{err:?}"
    );
    assert!(harness.plans[0].lock().unwrap().is_empty());
    let greedy = submit(0.0).expect("argmax ignores min_p");
    assert_eq!(tokens(&greedy).await.len(), 1);
    assert!(greedy.error().is_none());
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_speculating_tail_verifies_drafts_and_commits_every_accepted_token() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            draft_width: 1,
            ..BatchGeometry::default()
        },
    )
    .await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5, 6, 7], 4, true))
        .unwrap();
    // Each verify step accepts its draft and emits two tokens; the last
    // step's second token passes the request's four.
    assert_eq!(
        tokens(&stream).await,
        vec![8, 9, 10, 11],
        "stream error: {:?}",
        stream.error()
    );
    let tail = harness.plans[1].lock().unwrap().clone();
    let rows: Vec<_> = tail
        .iter()
        .map(|p| {
            (
                p.token_ids.clone(),
                p.rows[0].cached_length,
                p.rows[0].draft_tokens,
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (vec![5, 6], 0, 0),
            (vec![7], 2, 0),
            (vec![8, 9], 3, 1),
            (vec![10, 11], 5, 1)
        ]
    );
    harness.shutdown().await;
}
/// GLM's fused `NextN` head reads each position's successor token, so a prompt
/// chunk that starts after cached tokens replays the last cached position: the
/// row starts a token earlier and carries one more, at the same end and the
/// same committed length. A tail that does not self-draft cuts the chunk
/// where it did.
#[tokio::test(flavor = "current_thread")]
async fn a_prompt_chunk_after_cached_tokens_replays_the_last_cached_position() {
    let geometry = |glm| BatchGeometry {
        glm,
        draft_width: 1,
        ..BatchGeometry::default()
    };
    let rows = |harness: &Harness| {
        harness.plans[1]
            .lock()
            .unwrap()
            .iter()
            .map(|plan| {
                (
                    plan.token_ids.clone(),
                    plan.rows[0].cached_length,
                    plan.rows[0].chunk_end,
                )
            })
            .collect::<Vec<_>>()
    };
    let replaying =
        Harness::start_with_geometry(2, false, false, false, 64, vec![], geometry(true)).await;
    let stream = replaying
        .engine
        .submit(Submission::text(&[5, 6, 7], 1, true))
        .unwrap();
    assert_eq!(
        tokens(&stream).await,
        vec![8],
        "stream error: {:?}",
        stream.error()
    );
    assert_eq!(
        rows(&replaying),
        vec![(vec![5, 6], 0, 2), (vec![6, 7], 1, 3)],
        "the second chunk replays the last cached position"
    );
    replaying.shutdown().await;

    let plain =
        Harness::start_with_geometry(2, false, false, false, 64, vec![], geometry(false)).await;
    let stream = plain
        .engine
        .submit(Submission::text(&[5, 6, 7], 1, true))
        .unwrap();
    assert_eq!(
        tokens(&stream).await,
        vec![8],
        "stream error: {:?}",
        stream.error()
    );
    assert_eq!(
        rows(&plain),
        vec![(vec![5, 6], 0, 2), (vec![7], 2, 3)],
        "a tail that does not self-draft cuts the chunk where it did"
    );
    plain.shutdown().await;
}
/// A replay row the last token of a ticket's budget would leave ending at the
/// cached position advances nothing, so it waits for the next ticket instead
/// of recomputing only its boundary.
#[tokio::test(flavor = "current_thread")]
async fn a_replay_row_that_would_only_recompute_its_boundary_waits_for_a_ticket() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            glm: true,
            draft_width: 1,
            max_rows: 2,
            microbatch_rows: 2,
            max_tokens: 3,
            prefix_caching: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let warm: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &warm).await;
    let short = harness
        .engine
        .submit(Submission::text(&[5, 6], 1, true))
        .unwrap();
    let mut longer = warm.clone();
    longer.extend([60, 61]);
    let replaying = harness
        .engine
        .submit(Submission::text(&longer, 1, true))
        .unwrap();
    assert_eq!(tokens(&short).await, vec![7]);
    assert_eq!(tokens(&replaying).await, vec![62]);
    let tail = harness.plans[1].lock().unwrap().clone();
    let rows: Vec<_> = tail
        .iter()
        .flat_map(|plan| {
            plan.rows
                .iter()
                .enumerate()
                .filter(|(_, row)| row.request_id == replaying.id().0)
                .map(|(index, row)| {
                    let tokens = &plan.token_ids
                        [plan.row_offsets[index] as usize..plan.row_offsets[index + 1] as usize];
                    (tokens.to_vec(), row.cached_length, row.chunk_end)
                })
                .collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(
        rows,
        vec![(vec![57, 60, 61], 47, 50)],
        "the replaying row waited for a ticket that advances it"
    );
    harness.shutdown().await;
}
/// A rejected draft's KV lies past the committed length: the next verify row
/// starts at the bonus token, at the cached length the accepted drafts reach,
/// and rewrites the rejected positions.
#[tokio::test(flavor = "current_thread")]
async fn a_rejected_draft_is_rewritten_from_the_committed_length() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            draft_width: 2,
            accepted_drafts: Some(1),
            max_tokens: 4,
            ..BatchGeometry::default()
        },
    )
    .await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5, 6, 7], 6, true))
        .unwrap();
    // Each verify accepts its first draft and rejects the second, whose
    // position the bonus token then takes.
    assert_eq!(
        tokens(&stream).await,
        vec![8, 9, 11, 12, 14, 15],
        "stream error: {:?}",
        stream.error()
    );
    let tail = harness.plans[1].lock().unwrap().clone();
    let rows: Vec<_> = tail
        .iter()
        .map(|p| {
            (
                p.token_ids.clone(),
                p.rows[0].cached_length,
                p.rows[0].draft_tokens,
            )
        })
        .collect();
    assert_eq!(
        rows,
        vec![
            (vec![5, 6, 7], 0, 0),
            (vec![8, 9, 10], 3, 2),
            (vec![11, 12, 13], 5, 2),
            (vec![14, 15, 16], 7, 2)
        ]
    );
    harness.shutdown().await;
}
/// A verify step never writes at or past the context limit, so a request that
/// fills the context reserves no pages for drafts past it.
#[tokio::test(flavor = "current_thread")]
async fn a_speculating_request_reserves_no_kv_past_the_context() {
    // 12 huge pages hold a full 128-token context (8 full pages, 4 window
    // pages); its 2 drafts past the end would take a ninth full page.
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 12,
            draft_width: 2,
            max_tokens: 3,
            ..BatchGeometry::default()
        },
    )
    .await;
    let prompt: Vec<i64> = (0..112).map(|i| 10 + i % 40).collect();
    let stream = harness
        .engine
        .submit(Submission::text(&prompt, 16, true))
        .unwrap();
    assert_eq!(
        tokens(&stream).await.len(),
        16,
        "stream error: {:?}",
        stream.error()
    );
    harness.shutdown().await;
}

/// Stage 0 embeds a draft as a token, so a draft past the vocabulary fails
/// the replica as an emitted token past it does.
#[tokio::test(flavor = "current_thread")]
async fn a_draft_outside_the_vocabulary_fails_the_replica() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            draft_width: 2,
            max_tokens: 3,
            ..BatchGeometry::default()
        },
    )
    .await;
    // The tail emits 62, inside the vocabulary of 64, and drafts 63 and 64.
    let stream = harness
        .engine
        .submit(Submission::text(&[61], 8, true))
        .unwrap();
    tokens(&stream).await;
    assert!(
        matches!(stream.error(), Some(StreamError::ExecutionFailed(message)) if message.contains("draft outside the vocabulary")),
        "{:?}",
        stream.error()
    );
    assert!(!harness.engine.is_serving());
    let error = harness.engine.wait_for_shutdown(TIMEOUT).await.unwrap_err();
    assert!(error.contains("draft outside the vocabulary"), "{error}");
    harness.close_servers().await;
}

/// One-token prefill samples no draft, a dKV tier moves a prompt's pages
/// rather than a verify step's, and a ticket smaller than a verify row would
/// strand every decoder holding drafts.
#[tokio::test(flavor = "current_thread")]
async fn speculation_refuses_what_cannot_carry_a_verify_step() {
    let speculating = || BatchGeometry {
        draft_width: 2,
        ..BatchGeometry::default()
    };
    for (geometry, refusal) in [
        (
            BatchGeometry {
                prefill_only: true,
                ..speculating()
            },
            "without one-token prefill",
        ),
        (
            BatchGeometry {
                dkv: true,
                ..speculating()
            },
            "with a stage tier only when it exports",
        ),
        (
            BatchGeometry {
                token_budget: 2,
                ..speculating()
            },
            "cannot verify 2 drafts",
        ),
    ] {
        let err = Harness::try_start_with_geometry(2, false, false, false, 64, vec![], geometry)
            .await
            .err()
            .expect("the coordinator refuses the speculating geometry");
        assert!(err.contains(refusal), "{err}");
    }
    // A ticket of exactly the verify row's tokens serves.
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            max_tokens: 3,
            ..speculating()
        },
    )
    .await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5], 3, true))
        .unwrap();
    assert_eq!(
        tokens(&stream).await,
        vec![6, 7, 8],
        "stream error: {:?}",
        stream.error()
    );
    harness.shutdown().await;
}

/// A speculating pipeline over a dKV tier exports each prompt, whose pages
/// the tier may move, and refuses a request that would decode, whose verify
/// steps it may not.
#[tokio::test(flavor = "current_thread")]
async fn a_speculating_tier_pipeline_exports_and_never_decodes() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            draft_width: 2,
            max_tokens: 8,
            prefix_caching: true,
            dkv: true,
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let prompt: Vec<i64> = (0..40).map(|i| 10 + i).collect();
    let exported = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(tokens(&exported).await.is_empty());
    assert!(exported.error().is_none(), "{:?}", exported.error());
    let handle = export.result().expect("published").clone().unwrap();
    let refused = harness
        .engine
        .submit(Submission::text(&[5, 6], 2, true))
        .err();
    assert!(
        matches!(&refused, Some(EngineError::RequestNotSupported(why)) if why.contains("dKV tier")),
        "{refused:?}"
    );
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

/// A prompt chunk and a decoder's verify row never share a ticket: the ticket
/// would either strip the decoder of its drafts or verify a prompt's.
#[tokio::test(flavor = "current_thread")]
async fn a_ticket_verifies_drafts_on_every_row_or_carries_none() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            max_rows: 2,
            microbatch_rows: 2,
            max_tokens: 4,
            draft_width: 1,
            ..BatchGeometry::default()
        },
    )
    .await;
    let decoder = harness
        .engine
        .submit(Submission::text(&[5, 6, 7], 6, true))
        .unwrap();
    let prompt: Vec<i64> = (20..36).collect();
    let prefill = harness
        .engine
        .submit(Submission::text(&prompt, 2, true))
        .unwrap();
    assert_eq!(
        tokens(&decoder).await,
        vec![8, 9, 10, 11, 12, 13],
        "stream error: {:?}",
        decoder.error()
    );
    assert_eq!(
        tokens(&prefill).await,
        vec![36, 37],
        "stream error: {:?}",
        prefill.error()
    );
    let tail = harness.plans[1].lock().unwrap().clone();
    for plan in &tail {
        let verifying: Vec<bool> = plan.rows.iter().map(|row| row.draft_tokens > 0).collect();
        assert!(
            verifying.iter().all(|&v| v) || verifying.iter().all(|&v| !v),
            "a ticket mixes verify rows with others: {:?}",
            plan.rows
        );
    }
    // The prompt was still being chunked while the decoder held drafts, so the
    // two competed for tickets.
    let first_verify = tail
        .iter()
        .position(|plan| plan.rows.iter().any(|row| row.draft_tokens > 0))
        .expect("the decoder verifies");
    let prompt_id = tail
        .iter()
        .flat_map(|plan| &plan.rows)
        .find(|row| row.request_id != tail[0].rows[0].request_id)
        .expect("the prompt reaches the tail")
        .request_id;
    assert!(
        tail[first_verify..].iter().any(|plan| plan
            .rows
            .iter()
            .any(|row| row.request_id == prompt_id && !row.sample)),
        "the prompt finished chunking before the decoder held drafts"
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn greedy_speculation_refuses_a_stochastic_request() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![],
        BatchGeometry {
            draft_width: 1,
            ..BatchGeometry::default()
        },
    )
    .await;
    let sampled = SamplerOverrides {
        temperature: Some(0.7),
        ..SamplerOverrides::default()
    };
    let err = harness
        .engine
        .submit(Submission {
            tokens: &[5],
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 2,
                ignore_eos: true,
                sampling: sampled,
                ..TextSubmit::default()
            }),
        })
        .expect_err("greedy acceptance would serve a sampled request greedily");
    assert!(
        matches!(&err, EngineError::RequestNotSupported(feature)
            if feature == "PP stochastic sampling under greedy speculation"),
        "{err:?}"
    );
    harness.shutdown().await;
}
#[tokio::test(flavor = "current_thread")]
async fn chunked_prefill_and_decode_feed_committed_tokens_into_next_work() {
    let harness = Harness::start(2, false, false).await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5, 6, 7], 3, true))
        .unwrap();
    let output = tokens(&stream).await;
    assert_eq!(output, vec![8, 9, 10], "stream error: {:?}", stream.error());
    assert!(stream.error().is_none());
    let tail = harness.plans[1].lock().unwrap().clone();
    assert_eq!(
        tail.iter().map(|p| p.token_ids.clone()).collect::<Vec<_>>(),
        vec![vec![5, 6], vec![7], vec![8], vec![9]]
    );
    assert_eq!(
        tail.iter()
            .map(|p| p.rows[0].cached_length)
            .collect::<Vec<_>>(),
        vec![0, 2, 3, 4]
    );
    assert_eq!(
        tail.iter().map(|p| p.rows[0].step_id).collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
    assert_eq!(
        tail.iter().map(|p| p.rows[0].sample).collect::<Vec<_>>(),
        vec![false, true, true, true]
    );
    assert_eq!(*harness.plans[0].lock().unwrap(), tail);
    harness.shutdown().await;
}
#[tokio::test(flavor = "current_thread")]
async fn window_two_runs_independent_requests_before_first_tail_finishes() {
    let harness = Harness::start(2, true, false).await;
    let first = harness
        .engine
        .submit(Submission::text(&[3], 2, true))
        .unwrap();
    let second = harness
        .engine
        .submit(Submission::text(&[20], 2, true))
        .unwrap();
    assert_eq!(tokens(&first).await, vec![4, 5]);
    assert_eq!(tokens(&second).await, vec![21, 22]);
    assert!(first.error().is_none() && second.error().is_none());
    let head = harness.plans[0].lock().unwrap().clone();
    assert_ne!(head[0].rows[0].request_id, head[1].rows[0].request_id);
    assert_eq!((head[0].rows[0].step_id, head[1].rows[0].step_id), (0, 0));
    assert_ne!(head[0].slot_id, head[1].slot_id);
    harness.shutdown().await;
}
#[tokio::test(flavor = "current_thread")]
async fn worker_failure_fails_stream_and_disables_replica() {
    let harness = Harness::start(2, false, true).await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5], 3, true))
        .unwrap();
    assert!(tokens(&stream).await.is_empty());
    assert!(
        matches!(stream.error(),Some(StreamError::ExecutionFailed(message)) if message.contains("injected tail failure"))
    );
    assert!(!harness.engine.is_serving());
    assert!(
        harness
            .engine
            .submit(Submission::text(&[6], 1, true))
            .is_err()
    );
    let error = harness.engine.wait_for_shutdown(TIMEOUT).await.unwrap_err();
    assert!(error.contains("injected tail failure"));
    assert_eq!(harness.drains.load(Ordering::Acquire), 2);
    harness.close_servers().await;
}

#[tokio::test(flavor = "current_thread")]
async fn published_cancel_suppresses_late_samples_and_preserves_replica() {
    let harness = Harness::start(2, false, false).await;
    harness.tail_hold.store(1, Ordering::Release);
    let stream = harness
        .engine
        .submit(Submission::text(&[5], 3, true))
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while harness.tail_hold.load(Ordering::Acquire) != 2 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("tail must start published work");
    harness.engine.cancel(stream.id());
    harness.tail_hold.store(3, Ordering::Release);
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(stream.error(), Some(StreamError::Cancelled)));
    let next = harness
        .engine
        .submit(Submission::text(&[10], 2, true))
        .unwrap();
    assert_eq!(tokens(&next).await, vec![11, 12]);
    assert!(harness.engine.is_serving());
    let head = harness.plans[0].lock().unwrap().clone();
    assert_eq!(
        head.iter()
            .filter(|plan| plan.rows[0].request_id == stream.id().0)
            .count(),
        1
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn eos_stops_generation_unless_request_ignores_it() {
    let harness = Harness::start(2, false, false).await;
    let stream = harness
        .engine
        .submit(Submission::text(&[8], 5, false))
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![9]);
    assert!(stream.error().is_none());
    let ignore = harness
        .engine
        .submit(Submission::text(&[8], 3, true))
        .unwrap();
    assert_eq!(tokens(&ignore).await, vec![9, 10, 11]);
    assert!(ignore.error().is_none());
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn effective_generation_eos_stops_at_end_of_turn() {
    let harness =
        Harness::start_with_generation(2, false, false, false, 256, vec![1, 106, 50]).await;
    let stream = harness
        .engine
        .submit(Submission::text(&[105], 5, false))
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![106]);
    assert!(stream.error().is_none());
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn terminal_streams_have_stable_request_timing_before_retirement() {
    let harness = Harness::start(2, false, false).await;
    for (prompt, count) in [(&[8][..], 5), (&[][..], 1), (&[2][..], 0)] {
        let tracker = Arc::new(RequestTracker::new());
        let stream = harness
            .engine
            .submit(Submission {
                tracker: Some(tracker.clone()),
                ..Submission::text(prompt, count, false)
            })
            .unwrap();
        tokens(&stream).await;
        let finished = tracker
            .total_time_ms()
            .expect("terminal stream must have finish time");
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert_eq!(tracker.total_time_ms(), Some(finished));
    }
    let tracker = Arc::new(RequestTracker::new());
    harness.tail_hold.store(1, Ordering::Release);
    let stream = harness
        .engine
        .submit(Submission {
            tracker: Some(tracker.clone()),
            ..Submission::text(&[2], 1, true)
        })
        .unwrap();
    let deadline = Instant::now() + TIMEOUT;
    while harness.tail_hold.load(Ordering::Acquire) != 2 {
        assert!(Instant::now() < deadline);
        tokio::time::sleep(Duration::from_millis(1)).await;
    }
    harness.engine.cancel(stream.id());
    tokens(&stream).await;
    let finished = tracker
        .total_time_ms()
        .expect("cancel must finalize before retirement");
    harness.tail_hold.store(3, Ordering::Release);
    harness.shutdown().await;
    assert_eq!(tracker.total_time_ms(), Some(finished));
}

#[tokio::test(flavor = "current_thread")]
async fn shutdown_drains_peer_dependent_communicators_concurrently() {
    let harness = Harness::start_with_peer_drain(2, false, false, true).await;
    let stream = harness
        .engine
        .submit(Submission::text(&[5], 2, true))
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![6, 7]);
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn shutdown_waits_for_published_work_before_native_drain() {
    let harness = Harness::start(2, false, false).await;
    harness.tail_hold.store(1, Ordering::Release);
    let first = harness
        .engine
        .submit(Submission::text(&[5], 3, true))
        .unwrap();
    let second = harness
        .engine
        .submit(Submission::text(&[20], 3, true))
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while harness.tail_hold.load(Ordering::Acquire) != 2
            || harness.plans[0].lock().unwrap().len() < 2
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("both work tickets must be published while the tail is held");
    harness.engine.stop();
    assert!(
        harness
            .engine
            .wait_for_shutdown(Duration::from_millis(50))
            .await
            .is_err()
    );
    assert_eq!(
        harness.drains.load(Ordering::Acquire),
        0,
        "native drain overtook published work"
    );
    harness.tail_hold.store(3, Ordering::Release);
    harness.engine.wait_for_shutdown(TIMEOUT).await.unwrap();
    assert!(tokens(&first).await.is_empty());
    assert!(tokens(&second).await.is_empty());
    assert_eq!(
        harness.plans[0].lock().unwrap().len(),
        2,
        "shutdown dispatched new work"
    );
    assert_eq!(
        harness.plans[1].lock().unwrap().len(),
        2,
        "published tail work was discarded"
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn shutdown_reports_native_drain_failure() {
    let harness = Harness::start(2, false, false).await;
    harness.drain_fail.store(1, Ordering::Release);
    harness.engine.stop();
    let error = harness.engine.wait_for_shutdown(TIMEOUT).await.unwrap_err();
    assert!(
        error.contains("injected native drain failure"),
        "unexpected shutdown error: {error}"
    );
    harness.close_servers().await;
}

#[tokio::test(flavor = "current_thread")]
async fn microbatch_row_cap_keeps_independent_requests_in_separate_tickets() {
    let harness = Harness::start_with_geometry(
        2,
        true,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_rows: 2,
            microbatch_rows: 1,
            ..BatchGeometry::default()
        },
    )
    .await;
    let first = harness
        .engine
        .submit(Submission::text(&[3], 2, true))
        .unwrap();
    let second = harness
        .engine
        .submit(Submission::text(&[20], 2, true))
        .unwrap();
    assert_eq!(tokens(&first).await, vec![4, 5]);
    assert_eq!(tokens(&second).await, vec![21, 22]);
    assert!(
        harness.plans[0]
            .lock()
            .unwrap()
            .iter()
            .all(|plan| plan.rows.len() == 1)
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn lone_prefill_uses_the_token_budget_without_exceeding_compiled_capacity() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_rows: 2,
            microbatch_rows: 2,
            ..BatchGeometry::default()
        },
    )
    .await;
    let stream = harness
        .engine
        .submit(Submission::text(&[3, 4, 5, 6, 7], 2, true))
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![8, 9]);
    assert_eq!(
        harness.plans[0]
            .lock()
            .unwrap()
            .iter()
            .map(|plan| plan.token_ids.clone())
            .collect::<Vec<_>>(),
        vec![vec![3, 4], vec![5, 6], vec![7], vec![8]]
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn concurrent_prefills_fill_the_budget_oldest_first_and_keep_both_request_dependencies() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_rows: 2,
            microbatch_rows: 2,
            ..BatchGeometry::default()
        },
    )
    .await;
    let first = harness
        .engine
        .submit(Submission::text(&[3, 4, 5, 6, 7], 2, true))
        .unwrap();
    let second = harness
        .engine
        .submit(Submission::text(&[13, 14, 15, 16, 17], 2, true))
        .unwrap();
    assert_eq!(tokens(&first).await, vec![8, 9]);
    assert_eq!(tokens(&second).await, vec![18, 19]);
    {
        let plans = harness.plans[0].lock().unwrap();
        assert!(plans.iter().all(|plan| plan.logical_tokens <= 2));
        // The oldest request takes the whole budget; the other one starts the
        // second window slot instead of splitting the first ticket.
        assert_eq!(plans[0].row_offsets, vec![0, 2]);
        assert_eq!(plans[0].token_ids, vec![3, 4]);
        assert_eq!(plans[1].token_ids, vec![13, 14]);
    }
    harness.shutdown().await;
}

fn two_row_geometry() -> BatchGeometry {
    BatchGeometry {
        max_rows: 2,
        microbatch_rows: 2,
        ..BatchGeometry::default()
    }
}

/// A long prompt's next chunk takes a ticket while its previous one is in
/// flight, up to its share of the window, and a younger prompt takes the slot
/// after that.
#[tokio::test(flavor = "current_thread")]
async fn a_long_prompt_keeps_its_chunks_in_flight_up_to_its_share() {
    let geometry = two_row_geometry();
    let harness = Harness::start_with_geometry(3, false, false, false, 64, vec![9], geometry).await;
    let long = harness
        .engine
        .submit(Submission::text(&[3, 4, 5, 6, 7, 8, 9], 1, true))
        .unwrap();
    let short = harness
        .engine
        .submit(Submission::text(&[13, 14, 15], 1, true))
        .unwrap();
    assert_eq!(tokens(&long).await, vec![10]);
    assert_eq!(tokens(&short).await, vec![16]);
    let plans = harness.plans[0].lock().unwrap().clone();
    assert_eq!(
        plans[..3]
            .iter()
            .map(|plan| plan.token_ids.clone())
            .collect::<Vec<_>>(),
        vec![vec![3, 4], vec![5, 6], vec![13, 14]],
        "two prompts share a window of three, so the long prompt keeps two tickets"
    );
    let long_rows: Vec<_> = plans
        .iter()
        .flat_map(|plan| &plan.rows)
        .filter(|row| row.request_id == long.id().0)
        .map(|row| (row.step_id, row.cached_length, row.chunk_end, row.sample))
        .collect();
    assert_eq!(
        long_rows,
        vec![
            (0, 0, 2, false),
            (1, 2, 4, false),
            (2, 4, 6, false),
            (3, 6, 7, true)
        ]
    );
    harness.shutdown().await;
}

/// The rows of `request` the head has received so far, which may be none:
/// the tail can hold a ticket before the head records it.
fn head_rows(harness: &Harness, request: u64) -> usize {
    harness.plans[0]
        .lock()
        .unwrap()
        .iter()
        .flat_map(|plan| &plan.rows)
        .filter(|row| row.request_id == request)
        .count()
}

/// Two prompts ready at once split a window of four: each keeps two chunks
/// in flight before its first commits, and neither takes the other's share.
#[tokio::test(flavor = "current_thread")]
async fn two_prompts_split_the_window_between_them() {
    let harness = Harness::start_with_geometry(
        4,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_tokens: 16,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold_step.store(0, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    // Submitted back to back, both arrive before the coordinator dispatches.
    let streams: Vec<_> = [10_i64, 20]
        .into_iter()
        .map(|base| {
            let prompt: Vec<i64> = (0..100).map(|t| (base + t) % 50 + 1).collect();
            harness
                .engine
                .submit(Submission::text(&prompt, 1, true))
                .unwrap()
        })
        .collect();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the tail to hold a first chunk",
    )
    .await;
    until(
        || harness.plans[0].lock().unwrap().len() == 4,
        "the window to fill",
    )
    .await;
    for stream in &streams {
        assert_eq!(
            rows_of(&harness, 0, stream.id().0).len(),
            2,
            "each prompt holds half the window"
        );
    }
    harness.tail_hold.store(3, Ordering::Release);
    for stream in &streams {
        assert_eq!(tokens(stream).await.len(), 1);
        assert!(stream.error().is_none(), "{:?}", stream.error());
    }
    harness.shutdown().await;
}

/// Every row names the seat its request holds until it retires. A seat has one
/// request at a time, so six requests take turns on two.
#[tokio::test(flavor = "current_thread")]
async fn each_running_request_holds_a_seat_of_its_own() {
    let seats = 2;
    let harness = Harness::start_with_geometry(
        4,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_rows: seats,
            microbatch_rows: seats,
            seats,
            admission_queue: 8,
            ..BatchGeometry::default()
        },
    )
    .await;
    let streams: Vec<_> = (1..=6)
        .map(|i| {
            let prompt = [i, i + 1, i + 2];
            let max_new_tokens = 1 + usize::try_from(i % 3 * 4).unwrap();
            harness
                .engine
                .submit(Submission::text(&prompt, max_new_tokens, true))
                .unwrap()
        })
        .collect();
    for stream in &streams {
        assert!(!tokens(stream).await.is_empty());
        assert!(stream.error().is_none(), "{:?}", stream.error());
    }
    // Each request's seat, and the first and last ticket that carried it.
    let mut runs: BTreeMap<u64, (u32, usize, usize)> = BTreeMap::new();
    for (ticket, plan) in harness.plans[0].lock().unwrap().iter().enumerate() {
        for row in &plan.rows {
            let run = runs
                .entry(row.request_id)
                .or_insert((row.seat, ticket, ticket));
            assert_eq!(run.0, row.seat, "a request keeps its seat");
            run.2 = ticket;
        }
    }
    assert_eq!(runs.len(), streams.len());
    let runs: Vec<_> = runs.into_values().collect();
    let mut together = 0;
    for (i, a) in runs.iter().enumerate() {
        assert!((1..=seats).contains(&(a.0 as usize)), "{runs:?}");
        for b in &runs[i + 1..] {
            if a.1 <= b.2 && b.1 <= a.2 {
                together += 1;
                assert_ne!(a.0, b.0, "{runs:?}");
            }
        }
    }
    assert!(together > 0, "two requests ran at once: {runs:?}");
    harness.shutdown().await;
}

/// A lone prompt with the window to itself keeps at most four full chunks
/// past its committed length in flight, the span admission reserved its
/// window leaf for.
#[tokio::test(flavor = "current_thread")]
async fn a_prompt_waits_at_its_span_for_a_commit() {
    let harness = Harness::start_with_geometry(
        8,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_tokens: 16,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold_step.store(0, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    let prompt: Vec<i64> = (0..120).map(|t| t % 50 + 1).collect();
    let stream = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2 || stream.error().is_some(),
        "the tail to hold the first chunk",
    )
    .await;
    assert!(stream.error().is_none(), "{:?}", stream.error());
    until(
        || harness.plans[0].lock().unwrap().len() == 4,
        "four chunks to reach the head",
    )
    .await;
    // Lets the coordinator dispatch again, were it going to.
    tokio::time::sleep(Duration::from_millis(20)).await;
    assert_eq!(
        rows_of(&harness, 0, stream.id().0)
            .iter()
            .map(|r| r.chunk_end)
            .collect::<Vec<_>>(),
        [16, 32, 48, 64],
        "the window and the cap allow eight tickets, but the span stops at 4 x 16 tokens"
    );
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    assert_eq!(
        rows_of(&harness, 0, stream.id().0)
            .last()
            .unwrap()
            .chunk_end,
        120
    );
    harness.shutdown().await;
}

/// Each row the head ran for a lone `prompt`, as its start and end, on a
/// window of `window` tickets.
async fn lone_prompt_rows(window: usize, prompt: &[i64]) -> Vec<(u32, u32)> {
    let geometry = BatchGeometry {
        max_tokens: 16,
        ..BatchGeometry::default()
    };
    let harness =
        Harness::start_with_geometry(window, false, false, false, 64, vec![9], geometry).await;
    let stream = harness
        .engine
        .submit(Submission::text(prompt, 1, true))
        .unwrap();
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    let rows = rows_of(&harness, 0, stream.id().0)
        .iter()
        .map(|row| (row.cached_length, row.chunk_end))
        .collect();
    harness.shutdown().await;
    rows
}

/// Overlap changes when a lone prompt's chunks run, not where they start or
/// end: its chunks match a window of one, where no chunk can overlap.
#[tokio::test(flavor = "current_thread")]
async fn overlap_keeps_a_lone_prompts_chunk_boundaries() {
    let prompt: Vec<i64> = (0..120).map(|t| t % 50 + 1).collect();
    let plain = lone_prompt_rows(1, &prompt).await;
    let overlapped = lone_prompt_rows(8, &prompt).await;
    assert_eq!(overlapped, plain);
    let (last, full) = overlapped.split_last().unwrap();
    assert!(
        full.iter().all(|(start, end)| end - start == 16),
        "every chunk before the last is a full one: {overlapped:?}"
    );
    assert_eq!(*last, (112, 120));
}

/// A self-drafting tail's prompt keeps its chunks in flight while it exports:
/// each later chunk replays the position before it, the last exports without
/// sampling, and the export publishes once every chunk commits.
#[tokio::test(flavor = "current_thread")]
async fn a_replaying_prompt_overlaps_its_chunks_and_exports() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let harness = Harness::start_with_geometry(
        4,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            glm: true,
            draft_width: 1,
            max_rows: 2,
            microbatch_rows: 2,
            max_tokens: 16,
            prefix_caching: true,
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold_step.store(0, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let prompt: Vec<i64> = (0..40).map(|i| 10 + i).collect();
    let exported = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2 || exported.error().is_some(),
        "the tail to hold the first chunk",
    )
    .await;
    assert!(exported.error().is_none(), "{:?}", exported.error());
    until(
        || head_rows(&harness, exported.id().0) == 3,
        "every chunk to reach the head",
    )
    .await;
    assert_eq!(
        rows_of(&harness, 0, exported.id().0)
            .iter()
            .map(|row| (row.cached_length, row.chunk_end, row.sample))
            .collect::<Vec<_>>(),
        [(0, 16, false), (15, 31, false), (30, 40, false)],
        "each later chunk replays the position before it, and the last exports unsampled"
    );
    harness.tail_hold.store(3, Ordering::Release);
    assert!(tokens(&exported).await.is_empty());
    assert!(exported.error().is_none(), "{:?}", exported.error());
    let handle = export.result().expect("published").clone().unwrap();
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

/// A prompt canceled with chunks in flight sends nothing more: its stream
/// ends canceled once they drain, and the replica serves the next request.
#[tokio::test(flavor = "current_thread")]
async fn a_prompt_canceled_with_chunks_in_flight_drains_them() {
    let harness = Harness::start_with_geometry(
        4,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_tokens: 16,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold_step.store(0, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    let prompt: Vec<i64> = (0..100).map(|t| t % 50 + 1).collect();
    let stream = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the tail to hold the first chunk",
    )
    .await;
    until(
        || head_rows(&harness, stream.id().0) == 4,
        "four chunks in flight",
    )
    .await;
    harness.engine.cancel(stream.id());
    harness.tail_hold.store(3, Ordering::Release);
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(stream.error(), Some(StreamError::Cancelled)));
    let next = harness
        .engine
        .submit(Submission::text(&[10], 2, true))
        .unwrap();
    assert_eq!(tokens(&next).await, vec![11, 12]);
    assert!(harness.engine.is_serving());
    assert_eq!(rows_of(&harness, 0, stream.id().0).len(), 4);
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_prefill_reentering_the_queue_runs_before_a_younger_prefill() {
    let harness =
        Harness::start_with_geometry(2, false, false, false, 64, vec![9], two_row_geometry()).await;
    let streams: Vec<_> = [[3, 4, 5, 6, 7], [13, 14, 15, 16, 17], [23, 24, 25, 26, 27]]
        .iter()
        .map(|prompt| {
            harness
                .engine
                .submit(Submission::text(prompt, 1, true))
                .unwrap()
        })
        .collect();
    for (stream, token) in streams.iter().zip([8, 18, 28]) {
        assert_eq!(tokens(stream).await, vec![token]);
    }
    let plans = harness.plans[0].lock().unwrap().clone();
    assert_eq!(
        plans[..3]
            .iter()
            .map(|plan| plan.token_ids.clone())
            .collect::<Vec<_>>(),
        vec![vec![3, 4], vec![13, 14], vec![5, 6]],
        "the first request's second chunk must not wait behind the third request"
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn older_decoding_requests_do_not_starve_a_younger_prefill() {
    let harness =
        Harness::start_with_geometry(1, false, false, false, 64, vec![9], two_row_geometry()).await;
    let first = harness
        .engine
        .submit(Submission::text(&[3], 4, true))
        .unwrap();
    let second = harness
        .engine
        .submit(Submission::text(&[20], 4, true))
        .unwrap();
    let long = harness
        .engine
        .submit(Submission::text(&[30, 31, 32, 33, 34], 1, true))
        .unwrap();
    assert_eq!(tokens(&first).await, vec![4, 5, 6, 7]);
    assert_eq!(tokens(&second).await, vec![21, 22, 23, 24]);
    assert_eq!(tokens(&long).await, vec![35]);
    let plans = harness.plans[0].lock().unwrap().clone();
    // A prefill chunk that does not reach the prompt's end cannot share a
    // ticket with decode rows, so the two kinds of ticket must alternate.
    assert_eq!(
        plans[..4]
            .iter()
            .map(|plan| plan.token_ids.clone())
            .collect::<Vec<_>>(),
        vec![vec![3, 20], vec![30, 31], vec![4, 21], vec![32, 33]]
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn decoding_requests_beyond_the_row_cap_take_turns() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            max_rows: 1,
            microbatch_rows: 1,
            ..BatchGeometry::default()
        },
    )
    .await;
    let streams: Vec<_> = [3, 20, 40]
        .iter()
        .map(|&prompt| {
            harness
                .engine
                .submit(Submission::text(&[prompt], 3, true))
                .unwrap()
        })
        .collect();
    for stream in &streams {
        assert_eq!(tokens(stream).await.len(), 3);
    }
    let plans = harness.plans[0].lock().unwrap().clone();
    assert_eq!(
        plans
            .iter()
            .map(|plan| plan.token_ids.clone())
            .collect::<Vec<_>>(),
        [[3], [20], [40], [4], [21], [41], [5], [22], [42]]
            .iter()
            .map(|ids| ids.to_vec())
            .collect::<Vec<_>>()
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn prefill_only_ends_at_the_first_token_and_charges_no_kv_for_it() {
    // 11 huge pages hold a 112-token prompt (7 full pages, 4 window pages) only
    // if its sampled token takes no KV: with decode capacity the same prompt
    // is one page too big for the pool and is refused.
    let geometry = |prefill_only| BatchGeometry {
        huge_pages: 11,
        prefill_only,
        ..BatchGeometry::default()
    };
    let harness =
        Harness::start_with_geometry(2, false, false, false, 64, vec![9], geometry(true)).await;
    let prompt: Vec<i64> = (0..112).map(|i| 10 + i % 40).collect();
    let stream = harness
        .engine
        .submit(Submission::text(&prompt, 5, true))
        .unwrap();
    assert_eq!(tokens(&stream).await, vec![prompt[111] + 1]);
    assert!(stream.error().is_none());
    harness.shutdown().await;
    let harness =
        Harness::start_with_geometry(2, false, false, false, 64, vec![9], geometry(false)).await;
    let stream = harness
        .engine
        .submit(Submission::text(&prompt, 1, true))
        .unwrap();
    assert!(tokens(&stream).await.is_empty());
    assert!(matches!(
        stream.error(),
        Some(StreamError::KvAdmissionExhausted)
    ));
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn prefill_only_validates_the_prompt_without_decode_capacity() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            prefill_only: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    for (length, output) in [(127, 5), (128, 1), (128, usize::MAX)] {
        let stream = harness
            .engine
            .submit(Submission::text(&vec![10; length], output, true))
            .unwrap();
        assert_eq!(tokens(&stream).await, vec![11]);
        assert!(stream.error().is_none());
    }
    let too_long = harness
        .engine
        .submit(Submission::text(&[10; 129], 1, true))
        .unwrap();
    assert!(tokens(&too_long).await.is_empty());
    assert!(matches!(
        too_long.error(),
        Some(StreamError::KvFootprintUnservable(_))
    ));
    let empty_output = harness
        .engine
        .submit(Submission::text(&[10; 128], 0, true))
        .unwrap();
    assert!(tokens(&empty_output).await.is_empty());
    assert!(empty_output.error().is_none());
    harness.shutdown().await;
}

/// Submission checks every prompt token against the vocabulary once, before
/// the coordinator sees the request, and the converted prompt is the one the
/// stages run: the last id in the vocabulary is served, the first past it is
/// refused with nothing dispatched.
#[tokio::test(flavor = "current_thread")]
async fn submission_checks_the_vocabulary_once_before_the_coordinator() {
    let harness = Harness::start(2, false, false).await;
    for bad in [64, -1] {
        let refused = harness
            .engine
            .submit(Submission::text(&[10, bad, 12], 2, true))
            .unwrap();
        assert!(tokens(&refused).await.is_empty());
        assert!(
            matches!(refused.error(), Some(StreamError::KvFootprintUnservable(_))),
            "{bad}: {:?}",
            refused.error()
        );
    }
    assert!(harness.plans[0].lock().unwrap().is_empty());
    let served = harness
        .engine
        .submit(Submission::text(&[63, 10], 2, true))
        .unwrap();
    assert_eq!(tokens(&served).await, vec![11, 12]);
    let rows = rows_of(&harness, 0, served.id().0);
    let ids: Vec<i64> = harness.plans[0]
        .lock()
        .unwrap()
        .iter()
        .flat_map(|plan| plan.token_ids.clone())
        .collect();
    assert_eq!(rows[0].cached_length, 0);
    assert_eq!(ids[..2], [63, 10], "stage 0 embeds the submitted ids");
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn admission_queue_has_one_limit_across_the_channel_and_waiting_list() {
    // One seat binds the first arm; pages bind the second before all seats fill
    // (11 huge pages, the boot floor once a window leaf counts the page a
    // prefill chunk keeps, hold one 96-token request: 6 full pages and 4
    // window pages).
    for seats in [1, 4] {
        let harness = Harness::start_with_geometry(
            2,
            false,
            false,
            false,
            64,
            vec![9],
            BatchGeometry {
                seats,
                huge_pages: 11,
                admission_queue: 2,
                prefill_only: true,
                ..BatchGeometry::default()
            },
        )
        .await;
        harness.tail_hold.store(1, Ordering::Release);
        let first = harness
            .engine
            .submit(Submission::text(&[10; 96], 1, true))
            .unwrap();
        tokio::time::timeout(TIMEOUT, async {
            while harness.tail_hold.load(Ordering::Acquire) != 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the first request must hold its seat and pages");
        let waiting: Vec<_> = (0..2)
            .map(|i| {
                harness
                    .engine
                    .submit(Submission::text(&[20 + i; 96], 1, true))
                    .unwrap()
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert!(waiting.iter().all(|stream| !stream.is_done()));
        let burst: Vec<_> = (0..6)
            .map(|i| {
                harness
                    .engine
                    .submit(Submission::text(&[30 + i; 96], 1, true))
            })
            .collect();
        // Refused at submission, before a stream exists, while the seats and
        // the queue are taken. Past one seat, pages bind first: three more
        // are accepted and the loop refuses them as the waiting list overflows.
        let early = burst
            .iter()
            .filter(|submitted| {
                matches!(
                    submitted,
                    Err(EngineError::PrefillRefused(PrefillRefusal {
                        reason: PrefillRefusalReason::QueueFull,
                        capacity,
                        ..
                    })) if capacity.queued >= 2
                )
            })
            .count();
        let accepted: Vec<_> = burst.iter().filter_map(|s| s.as_ref().ok()).collect();
        let settled = tokio::time::timeout(TIMEOUT / 2, async {
            while accepted.iter().any(|stream| !stream.is_done()) {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await;
        let overflowed = accepted
            .iter()
            .filter(|stream| matches!(stream.error(), Some(StreamError::KvAdmissionExhausted)))
            .count();
        harness.tail_hold.store(3, Ordering::Release);
        assert!(
            settled.is_ok(),
            "excess requests must be refused while the first request is held"
        );
        assert_eq!(early, if seats == 1 { 6 } else { 3 }, "seats={seats}");
        assert_eq!(
            early + overflowed,
            6,
            "exactly two requests may wait, seats={seats}"
        );
        assert_eq!(tokens(&first).await, vec![11]);
        for (i, stream) in waiting.iter().enumerate() {
            assert_eq!(tokens(stream).await, vec![21 + i64::try_from(i).unwrap()]);
            assert!(stream.error().is_none());
        }
        let next = harness
            .engine
            .submit(Submission::text(&[10], 1, true))
            .unwrap();
        assert_eq!(tokens(&next).await, vec![11]);
        assert!(next.error().is_none());
        harness.shutdown().await;
    }
}

async fn until(mut ready: impl FnMut() -> bool, what: &str) {
    tokio::time::timeout(TIMEOUT, async {
        while !ready() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("timed out waiting for {what}"));
}

/// Waits until no request holds a seat. A request keeps its seat and pages
/// after its stream ends, until all stages retire it.
async fn all_retired(harness: &Harness) {
    until(
        || harness.engine.capacity_snapshot().unwrap().active == 0,
        "the finished requests to leave their seats",
    )
    .await;
}

/// `--pp-active-seats` caps the requests that compute at once below the
/// compiled seats: with the tail holding the first request, a second waits
/// unseated (nothing of it reaches stage 0 although the window has room) and
/// runs once the first finishes. Without the cap it runs beside the first.
/// The cap plus the queue also bound what is accepted: a third request is
/// refused while the seats alone would have let it wait.
#[tokio::test(flavor = "current_thread")]
async fn the_active_seat_cap_keeps_requests_queued_past_it() {
    for active_seats in [1, 0] {
        let harness = Harness::start_with_geometry(
            2,
            false,
            false,
            false,
            64,
            vec![9],
            BatchGeometry {
                seats: 4,
                admission_queue: 1,
                active_seats,
                prefill_only: true,
                ..BatchGeometry::default()
            },
        )
        .await;
        harness.tail_hold.store(1, Ordering::Release);
        let first = harness
            .engine
            .submit(Submission::text(&[10, 11], 1, true))
            .unwrap();
        until(
            || harness.tail_hold.load(Ordering::Acquire) == 2,
            "the first request in the tail",
        )
        .await;
        let second = harness
            .engine
            .submit(Submission::text(&[20, 21], 1, true))
            .unwrap();
        let third = harness.engine.submit(Submission::text(&[30, 31], 1, true));
        let second_ran = || {
            harness.plans[0]
                .lock()
                .unwrap()
                .iter()
                .any(|plan| plan.rows.iter().any(|row| row.request_id == second.id().0))
        };
        if active_seats == 1 {
            tokio::time::sleep(Duration::from_millis(50)).await;
            assert!(!second_ran(), "the second request waits past the cap");
            assert!(!second.is_done());
            assert!(matches!(
                third,
                Err(EngineError::PrefillRefused(PrefillRefusal { capacity, .. }))
                    if capacity.active == 1 && capacity.cap == 1 && capacity.queued == 1
            ));
        } else {
            until(second_ran, "the second request at stage 0").await;
        }
        harness.tail_hold.store(3, Ordering::Release);
        assert_eq!(tokens(&first).await, vec![12]);
        assert_eq!(tokens(&second).await, vec![22]);
        assert!(second.error().is_none());
        if active_seats == 0 {
            assert_eq!(tokens(&third.unwrap()).await, vec![32]);
        }
        harness.shutdown().await;
    }
}

/// A full queue refuses a request synchronously, before any stream exists
/// and before the coordinator sees it, with the capacity it would have joined
/// and a retry hint (a fixed guess while the drain rate has no estimate). The
/// refused prompt reaches no stage, and the next request after the queue
/// drains is accepted.
#[tokio::test(flavor = "current_thread")]
async fn a_full_queue_refuses_before_any_stream_with_its_capacity() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 4,
            admission_queue: 1,
            active_seats: 1,
            prefill_only: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold.store(1, Ordering::Release);
    let first = harness
        .engine
        .submit(Submission::text(&[10, 11], 1, true))
        .unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the first request in the tail",
    )
    .await;
    let waiting = harness
        .engine
        .submit(Submission::text(&[20; 5], 1, true))
        .unwrap();
    let refused = harness
        .engine
        .submit(Submission::text(&[40, 41, 42], 1, true))
        .expect_err("the cap and the queue are full");
    let EngineError::PrefillRefused(PrefillRefusal {
        reason: PrefillRefusalReason::QueueFull,
        retry_after,
        capacity,
    }) = refused
    else {
        panic!("{refused:?}");
    };
    assert_eq!(
        capacity,
        engine_core::CapacitySnapshot {
            active: 1,
            cap: 1,
            queued: 1,
            queued_tokens: 5,
            queued_uncached: 5,
            drain_tps: 0,
        }
    );
    assert_eq!(retry_after, Duration::from_secs(1));
    assert_eq!(
        harness.engine.capacity_snapshot(),
        Some(capacity),
        "the snapshot every export's response carries reads the same counters"
    );
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&first).await, vec![12]);
    assert_eq!(tokens(&waiting).await, vec![21]);
    until(
        || {
            harness
                .engine
                .capacity_snapshot()
                .is_some_and(|c| c.active == 0 && c.queued == 0 && c.queued_tokens == 0)
        },
        "the snapshot to drain",
    )
    .await;
    assert!(
        harness.plans[0]
            .lock()
            .unwrap()
            .iter()
            .all(|plan| !plan.token_ids.contains(&40)),
        "the refused prompt reached no stage"
    );
    let next = harness
        .engine
        .submit(Submission::text(&[40, 41], 1, true))
        .unwrap();
    assert_eq!(tokens(&next).await, vec![42]);
    harness.shutdown().await;
}

/// A published export a decoder has yet to read holds its seat and pages but
/// no active seat: with a cap of one, the next request runs while the first
/// request's export is still held on every stage.
#[tokio::test(flavor = "current_thread")]
async fn a_held_export_does_not_count_against_the_active_seat_cap() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 2,
            admission_queue: 2,
            active_seats: 1,
            prefix_caching: true,
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let prompt: Vec<i64> = (0..40).map(|i| 10 + i).collect();
    let exported = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(tokens(&exported).await.is_empty());
    let handle = export.result().expect("published").clone().unwrap();
    let next = harness
        .engine
        .submit(Submission::text(&[5, 6], 2, true))
        .unwrap();
    assert_eq!(tokens(&next).await, vec![7, 8]);
    assert!(next.error().is_none());
    harness.engine.cancel(exported.id());
    harness.engine.stop();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(
        harness.drains.load(Ordering::Acquire),
        0,
        "a published handle still pins the arenas"
    );
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

/// A million tokens of compute per request is a misfit, not a fixed cost:
/// startup refuses an overhead past it and takes one at it.
#[tokio::test(flavor = "current_thread")]
async fn an_implausible_request_overhead_fails_startup() {
    use engine_driver::pipeline::MAX_REQUEST_OVERHEAD_TOKENS;

    let geometry = |request_overhead_tokens| BatchGeometry {
        request_overhead_tokens,
        ..BatchGeometry::default()
    };
    let refused = Harness::try_start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        geometry(MAX_REQUEST_OVERHEAD_TOKENS + 1),
    )
    .await;
    let Err(error) = refused else {
        panic!("an overhead past the bound must fail startup");
    };
    assert!(
        error.contains(&format!(
            "--pp-request-overhead-tokens {}",
            MAX_REQUEST_OVERHEAD_TOKENS + 1
        )),
        "{error}"
    );
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        geometry(MAX_REQUEST_OVERHEAD_TOKENS),
    )
    .await;
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_active_seat_cap_past_the_compiled_seats_fails_startup() {
    let refused = Harness::try_start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 4,
            active_seats: 5,
            ..BatchGeometry::default()
        },
    )
    .await;
    let Err(error) = refused else {
        panic!("a cap above the compiled seats must fail startup");
    };
    assert!(error.contains("--pp-active-seats 5"), "{error}");
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 4,
            active_seats: 4,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn queued_requests_wait_for_a_seat_instead_of_failing() {
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 1,
            admission_queue: 2,
            ..BatchGeometry::default()
        },
    )
    .await;
    let streams: Vec<_> = (0..3)
        .map(|i| {
            harness
                .engine
                .submit(Submission::text(&[10 + i], 2, true))
                .unwrap()
        })
        .collect();
    for (i, stream) in (0..).zip(&streams) {
        assert_eq!(tokens(stream).await, vec![11 + i, 12 + i]);
        assert!(stream.error().is_none());
    }
    all_retired(&harness).await;
    // Past the seat and the queue, a request is refused at submission. These
    // submissions all land before the coordinator next runs.
    let burst: Vec<_> = (0..5)
        .map(|i| harness.engine.submit(Submission::text(&[20 + i], 1, true)))
        .collect();
    let mut refused = 0;
    for submitted in &burst {
        match submitted {
            Ok(stream) => {
                assert_eq!(tokens(stream).await.len(), 1);
                assert!(stream.error().is_none());
            }
            Err(EngineError::PrefillRefused(_)) => refused += 1,
            Err(error) => panic!("unexpected refusal: {error:?}"),
        }
    }
    assert!(
        refused == 2,
        "a burst of five must fit one seat and exactly two waiting requests"
    );
    harness.shutdown().await;
}

async fn run_prompt(harness: &Harness, prompt: &[i64]) -> u64 {
    let stream = harness
        .engine
        .submit(Submission::text(prompt, 1, true))
        .unwrap();
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    stream.id().0
}

async fn caching_harness(huge_pages: u32, full_attention: bool) -> Harness {
    Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages,
            admission_queue: 4,
            prefill_only: true,
            prefix_caching: true,
            full_attention,
            ..BatchGeometry::default()
        },
    )
    .await
}

#[tokio::test(flavor = "current_thread")]
async fn a_prompt_extending_a_cached_one_reads_its_pages_in_place() {
    // M3.1's two full leaves: the second prompt reads the first's three pages
    // of each leaf, and computes the rest.
    let harness = caching_harness(64, true).await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let mut longer = a.clone();
    longer.extend(20..36);
    let cold = run_prompt(&harness, &a).await;
    let warm = run_prompt(&harness, &longer).await;
    let cold_rows = rows_of(&harness, 0, cold);
    let warm_rows = rows_of(&harness, 0, warm);
    assert_eq!(cold_rows[0].cached_length, 0);
    // 64 tokens: a page is always computed, so three of four pages hit.
    assert_eq!(warm_rows[0].cached_length, 48);
    let last = cold_rows.last().unwrap();
    for leaf in 0..2 {
        let cold_pages = &last.page_tables[leaf].pages;
        let warm_pages = &warm_rows[0].page_tables[leaf].pages;
        assert_eq!(
            warm_pages[..3],
            cold_pages[..3],
            "leaf {leaf} shares its pages"
        );
        assert_eq!(warm_rows[0].page_tables[leaf].start_position, 0);
    }
    harness.shutdown().await;
}

/// A reset drops every cached page no request holds, so the next prompt
/// starts cold.
#[tokio::test(flavor = "current_thread")]
async fn a_reset_drops_the_cached_pages_no_request_holds() {
    let harness = caching_harness(64, true).await;
    let reset = async || {
        all_retired(&harness).await;
        harness
            .engine
            .reset_prefix_cache()
            .expect("a pipeline with a prefix cache resets it")
            .await
    };
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    let warm = run_prompt(&harness, &a).await;
    // 48 tokens: the last page is always computed, so two of three hit.
    assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 32);

    assert!(reset().await.unwrap() > 0, "the cached pages drop");
    let cold = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, cold)[0].cached_length, 0);
    assert!(
        reset().await.unwrap() > 0,
        "the cold run cached its pages again"
    );
    assert_eq!(reset().await.unwrap(), 0, "nothing is left to drop");
    harness.shutdown().await;
}

async fn tiered_harness() -> Harness {
    tiered_harness_with(true).await
}

/// `peer_writeback` is `--dkv-offload-peer-loads`.
async fn tiered_harness_with(peer_writeback: bool) -> Harness {
    Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefill_only: true,
            prefix_caching: true,
            full_attention: true,
            dkv: true,
            peer_writeback,
            ..BatchGeometry::default()
        },
    )
    .await
}

/// Waits until every stage saved `pages` pages and the coordinator had time
/// to poll their completions (a page still saving is pinned, so a reset would
/// keep it).
async fn saved(harness: &Harness, pages: usize) {
    tokio::time::timeout(TIMEOUT, async {
        while harness
            .tiers
            .iter()
            .any(|tier| tier.store().saves.lock().unwrap().len() < pages)
        {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("every stage saves the committed pages");
    // Saves are polled every 25 ms once posted.
    tokio::time::sleep(Duration::from_millis(200)).await;
}

/// The PP dKV path: each stage saves its layers of every committed page, and
/// after a reset the same prompt loads its prefix from every stage's tier
/// into the same landing pages before it is dispatched.
#[tokio::test(flavor = "current_thread")]
async fn a_prefix_every_stage_saved_reloads_after_a_reset() {
    let harness = tiered_harness().await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    // Three full pages of each of the two leaves, each saved only after the
    // stage ran the step that wrote it.
    saved(&harness, 6).await;
    assert!(
        harness
            .early_saves
            .iter()
            .all(|early| early.load(Ordering::Acquire) == 0)
    );
    let reset = harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    assert!(reset > 0, "the cached pages drop");
    let warm = run_prompt(&harness, &a).await;
    let rows = rows_of(&harness, 0, warm);
    // The last page is always computed, so two of three load.
    assert_eq!(rows[0].cached_length, 32);
    let loads: Vec<Vec<engine_kv::test_util::MemLoad>> = harness
        .tiers
        .iter()
        .map(|tier| {
            let loads = tier.store().loads.lock().unwrap();
            assert_eq!(loads.len(), 1, "one load per stage");
            loads[0].clone()
        })
        .collect();
    assert_eq!(loads[0], loads[1], "every stage loads into the same pages");
    for leaf in 0..2u16 {
        let landed: Vec<u32> = loads[0]
            .iter()
            .filter(|(l, _, _)| l.0 == leaf)
            .flat_map(|(_, _, dst)| dst.iter().copied())
            .collect();
        assert_eq!(landed.len(), 2);
        assert_eq!(
            rows[0].page_tables[usize::from(leaf)].pages[..2],
            landed[..]
        );
    }
    harness.shutdown().await;
}

/// A prefix only a peer's dKV holds loads when the router's hint names the
/// peer: every stage looks up and loads with the hint, and the same prompt
/// with no hint recomputes it.
#[tokio::test(flavor = "current_thread")]
async fn a_prefix_a_peer_holds_loads_on_every_stage_with_the_hint() {
    let harness = tiered_harness().await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    saved(&harness, 6).await;
    // Only a peer holds the prefix now, on every stage.
    for tier in &harness.tiers {
        let store = tier.store();
        let held = std::mem::take(&mut *store.blocks.lock().unwrap());
        *store.peer_blocks.lock().unwrap() = held;
    }
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    let cold = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, cold)[0].cached_length, 0);
    // The recompute saved the pages again; only the peer may serve them.
    saved(&harness, 12).await;
    for tier in &harness.tiers {
        tier.store().blocks.lock().unwrap().clear();
    }
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    let hint: Arc<[u8]> = Arc::from(&br#"{"version":2}"#[..]);
    let mut hinted = Submission::text(&a, 1, true);
    let SubmitKind::Text(text) = &mut hinted.kind else {
        unreachable!("a text submission")
    };
    text.dkv_cache_hint = Some(Arc::clone(&hint));
    let stream = harness.engine.submit(hinted).unwrap();
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    // The last page is always computed, so two of three load.
    assert_eq!(rows_of(&harness, 0, stream.id().0)[0].cached_length, 32);
    for tier in &harness.tiers {
        let hints = tier.store().hints.lock().unwrap();
        let (lookups, loads): (Vec<_>, Vec<_>) =
            hints.iter().partition(|(call, _)| *call == "lookup");
        assert_eq!(lookups.last().unwrap().1.as_deref(), Some(&hint[..]));
        assert!(
            lookups[..lookups.len() - 1]
                .iter()
                .all(|(_, h)| h.is_none())
        );
        assert_eq!(loads.len(), 1, "one load per stage, the hinted one");
        assert_eq!(loads[0].1.as_deref(), Some(&hint[..]));
    }
    harness.shutdown().await;
}

/// `prompt`, with the router's hint that a peer's dKV holds its prefix.
fn hinted(prompt: &[i64]) -> Submission<'_> {
    let mut submission = Submission::text(prompt, 1, true);
    let SubmitKind::Text(text) = &mut submission.kind else {
        unreachable!("a text submission")
    };
    text.dkv_cache_hint = Some(Arc::from(&br#"{"version":2}"#[..]));
    submission
}

async fn run_hinted(harness: &Harness, prompt: &[i64]) -> u64 {
    let stream = harness.engine.submit(hinted(prompt)).unwrap();
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    stream.id().0
}

/// An engine whose stages reach, through the hint, the dKV shares of another
/// engine's stages, which computed `prompt` and saved its pages there.
/// `peer_writeback` is the engine's `--dkv-offload-peer-loads`.
async fn behind_a_peer_holding(prompt: &[i64], peer_writeback: bool) -> Harness {
    let peer = tiered_harness().await;
    run_prompt(&peer, prompt).await;
    saved(&peer, 6).await;
    let harness = tiered_harness_with(peer_writeback).await;
    for (tier, peer_tier) in harness.tiers.iter().zip(&peer.tiers) {
        let held = peer_tier.store().blocks.lock().unwrap().clone();
        *tier.store().peer_blocks.lock().unwrap() = held;
    }
    peer.shutdown().await;
    harness
}

/// A prefix a hinted peer's dKV filled is written back to every stage's own
/// share as its load lands, so the next load of it on this engine is served
/// there and asks the peer for nothing.
#[tokio::test(flavor = "current_thread")]
async fn a_peer_filled_page_is_written_back_on_every_stage_and_served_locally_next_time() {
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let harness = behind_a_peer_holding(&a, true).await;
    let first = run_hinted(&harness, &a).await;
    // The last page is always computed, so two of three load, from the peer.
    assert_eq!(rows_of(&harness, 0, first)[0].cached_length, 32);
    let pulled: Vec<Vec<_>> = harness
        .tiers
        .iter()
        .map(|tier| tier.store().peer_reads.lock().unwrap().clone())
        .collect();
    assert!(
        pulled.iter().all(|blocks| blocks.len() == 4),
        "each stage reads both leaves' two pages from the peer: {pulled:?}"
    );
    until(
        || {
            harness.tiers.iter().zip(&pulled).all(|(tier, blocks)| {
                let held = tier.store().blocks.lock().unwrap();
                blocks.iter().all(|block| held.contains(block))
            })
        },
        "every stage to write back the pages the peer filled",
    )
    .await;
    // The write-backs and the computed page, polled.
    saved(&harness, 6).await;
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    let second = run_hinted(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, second)[0].cached_length, 32);
    for (tier, blocks) in harness.tiers.iter().zip(&pulled) {
        let store = tier.store();
        assert_eq!(store.loads.lock().unwrap().len(), 2, "the prefix loads");
        assert_eq!(
            *store.peer_reads.lock().unwrap(),
            *blocks,
            "the peer was asked for blocks this stage's dKV now holds"
        );
    }
    harness.shutdown().await;
}

/// With `--dkv-offload-peer-loads=false` a prefix a hinted peer filled stays
/// out of every stage's own share: no stage saves it or holds a save behind
/// it, so its next load reads the peer again.
#[tokio::test(flavor = "current_thread")]
async fn with_peer_writeback_off_a_peer_filled_page_is_read_from_the_peer_again() {
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let harness = behind_a_peer_holding(&a, false).await;
    let first = run_hinted(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, first)[0].cached_length, 32);
    // The computed page, both leaves, polled.
    saved(&harness, 2).await;
    for tier in &harness.tiers {
        let store = tier.store();
        let pulled = store.peer_reads.lock().unwrap().clone();
        assert_eq!(pulled.len(), 4, "both leaves' two pages, from the peer");
        let saves = store.saves.lock().unwrap().clone();
        assert_eq!(saves.len(), 2, "only the computed page saves: {saves:?}");
        let held = store.blocks.lock().unwrap().clone();
        assert!(
            pulled.iter().all(|block| !held.contains(block)),
            "a page the peer filled was written back"
        );
        assert_eq!(tier.writeback_holds().held, 0);
    }
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    let second = run_hinted(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, second)[0].cached_length, 32);
    for tier in &harness.tiers {
        assert_eq!(
            tier.store().peer_reads.lock().unwrap().len(),
            8,
            "the peer is read for the prefix again"
        );
    }
    harness.shutdown().await;
}

/// A dKV block on one stage: the leaf and the page's hash.
type Block = (engine_kv::pool::LeafId, u64);

/// Serves `prompt` behind a hinted peer holding it, with every stage's copies
/// landing only when told: the page computed past the pulled prefix first,
/// then, 300 ms later, the prefix. Checks that the computed page waits for the
/// prefix, and returns per stage the pulled blocks and the computed ones once
/// all of them registered.
async fn hold_the_computed_page_behind_the_pulled_prefix(
    prompt: &[i64],
) -> (Harness, Vec<(Vec<Block>, Vec<Block>)>) {
    let harness = behind_a_peer_holding(prompt, true).await;
    for tier in &harness.tiers {
        tier.store().gate_saves.store(true, Ordering::Release);
    }
    // The tail holds the request's step until the head stage posted the
    // write-back, so the computed page's save is a later call.
    harness.tail_hold_step.store(0, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    let stream = harness.engine.submit(hinted(prompt)).unwrap();
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "the tail to hold the request's step",
    )
    .await;
    until(
        || harness.tiers[0].store().saves.lock().unwrap().len() >= 4,
        "the head stage to post the write-back",
    )
    .await;
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    assert_eq!(rows_of(&harness, 0, stream.id().0)[0].cached_length, 32);
    until(
        || {
            harness
                .tiers
                .iter()
                .all(|tier| tier.store().saves.lock().unwrap().len() == 6)
        },
        "every stage to post the computed page",
    )
    .await;
    let blocks: Vec<(Vec<Block>, Vec<Block>)> = harness
        .tiers
        .iter()
        .map(|tier| {
            let store = tier.store();
            let prefix = store.peer_reads.lock().unwrap().clone();
            let tail = store
                .saves
                .lock()
                .unwrap()
                .iter()
                .map(|&(_, leaf, hash, _)| (leaf, hash))
                .filter(|block| !prefix.contains(block))
                .collect();
            (prefix, tail)
        })
        .collect();

    // The computed page's copy lands while the write-back's is still out.
    for (tier, (_, tail)) in harness.tiers.iter().zip(&blocks) {
        tier.store().land_copies(tail.iter().copied());
    }
    tokio::time::sleep(Duration::from_millis(300)).await;
    for (tier, (_, tail)) in harness.tiers.iter().zip(&blocks) {
        let registered = tier.store().registered.lock().unwrap();
        assert!(
            tail.iter().all(|block| !registered.contains(block)),
            "the computed page registered ahead of the pulled prefix"
        );
    }

    for (tier, (prefix, _)) in harness.tiers.iter().zip(&blocks) {
        tier.store().land_copies(prefix.iter().copied());
    }
    until(
        || {
            harness
                .tiers
                .iter()
                .all(|tier| tier.store().registered.lock().unwrap().len() == 6)
        },
        "every stage to register the prefix and the page past it",
    )
    .await;
    (harness, blocks)
}

/// A page computed past a prefix a hinted peer filled registers in each
/// stage's own share only after that prefix's write-back there, even when its
/// own copy lands first, so no stage's share holds the computed page without
/// the prefix in front of it.
#[tokio::test(flavor = "current_thread")]
async fn the_pulled_prefix_registers_on_every_stage_before_the_page_computed_past_it() {
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let (harness, blocks) = hold_the_computed_page_behind_the_pulled_prefix(&a).await;
    for (tier, (prefix, tail)) in harness.tiers.iter().zip(&blocks) {
        let registered = tier.store().registered.lock().unwrap().clone();
        let at = |block: &Block| registered.iter().position(|b| b == block).unwrap();
        let prefix_done = prefix.iter().map(at).max().unwrap();
        let tail_first = tail.iter().map(at).min().unwrap();
        assert!(
            prefix_done < tail_first,
            "registered out of order: {registered:?}"
        );
        let holds = tier.writeback_holds();
        assert_eq!(holds.held, 1, "one run, both leaves, held per stage");
        assert_eq!(holds.expired, 0);
    }
    harness.shutdown().await;
}

/// The coordinator exports its stages' write-backs: the pages its pool
/// staged, once per page as every stage wrote the same pages back, and the
/// holds every stage reported, summed over the stages.
#[tokio::test(flavor = "current_thread")]
async fn the_coordinator_exports_the_write_backs_and_holds_of_every_stage() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    // A counter's value, or a histogram's sample count or sum.
    let value = |family: &str| -> f64 {
        let histogram = family
            .strip_suffix("_count")
            .or_else(|| family.strip_suffix("_sum"));
        registry
            .gather()
            .iter()
            .filter(|f| f.name() == family || Some(f.name()) == histogram)
            .flat_map(|f| f.get_metric().iter())
            .map(|m| match histogram {
                Some(_) if family.ends_with("_sum") => m.get_histogram().get_sample_sum(),
                #[allow(clippy::cast_precision_loss, reason = "a small test count")]
                Some(_) => m.get_histogram().get_sample_count() as f64,
                None => m.get_counter().value(),
            })
            .sum()
    };
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let (harness, blocks) = hold_the_computed_page_behind_the_pulled_prefix(&a).await;
    let holds: Vec<_> = harness
        .tiers
        .iter()
        .map(|tier| tier.writeback_holds())
        .collect();
    let held: u64 = holds.iter().map(|h| h.held).sum();
    assert_eq!(held, 2, "each stage held one run");
    #[allow(clippy::cast_precision_loss, reason = "a small test count")]
    let held = held as f64;
    until(
        || (value("max_dkv_peer_writeback_held_offloads_total") - held).abs() < f64::EPSILON,
        "the coordinator to export every stage's holds",
    )
    .await;
    for (prefix, _) in &blocks {
        #[allow(clippy::cast_precision_loss, reason = "a small test count")]
        let pulled = prefix.len() as f64;
        assert!(
            (value("max_dkv_peer_writeback_blocks_total") - pulled).abs() < f64::EPSILON,
            "the pages written back, once each"
        );
    }
    for family in [
        "max_dkv_peer_writeback_blocks_evicted_total",
        "max_dkv_peer_writeback_blocks_dropped_total",
        "max_dkv_peer_writeback_hold_expired_total",
    ] {
        assert!(value(family).abs() < f64::EPSILON, "{family}");
    }
    // Each sample is the mean hold of the runs one poll released.
    let samples = value("max_dkv_peer_writeback_hold_latency_milliseconds_count");
    let mean = value("max_dkv_peer_writeback_hold_latency_milliseconds_sum") / samples;
    let (shortest, longest) = holds.iter().fold((f64::MAX, 0.0_f64), |(lo, hi), h| {
        (lo.min(h.held_ms), hi.max(h.held_ms))
    });
    assert!(samples >= 1.0, "{samples} hold samples");
    assert!(
        shortest >= 300.0 && mean > shortest - 0.01 && mean < longest + 0.01,
        "a mean hold of {mean} ms, against holds of {shortest} to {longest} ms"
    );
    harness.shutdown().await;
}

/// A load that fails on any stage rolls the request back to its local hit:
/// it recomputes the prefix instead of reading what one stage never wrote.
#[tokio::test(flavor = "current_thread")]
async fn a_load_any_stage_fails_recomputes_the_prefix() {
    let harness = tiered_harness().await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    saved(&harness, 6).await;
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    *harness.tiers[1].store().short_loads.lock().unwrap() = Some(Vec::new());
    let warm = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 0);
    assert_eq!(harness.tiers[0].store().loads.lock().unwrap().len(), 1);
    harness.shutdown().await;
}

/// A load that comes back short on one stage keeps the joint depth every
/// stage landed: stage 1 lands leaf 0 whole and only the first page of leaf
/// 1, so the request starts one page in.
#[tokio::test(flavor = "current_thread")]
async fn a_short_load_on_one_stage_keeps_the_depth_every_stage_landed() {
    let harness = tiered_harness().await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    saved(&harness, 6).await;
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    *harness.tiers[1].store().short_loads.lock().unwrap() = Some(vec![
        (engine_kv::pool::LeafId(0), 2),
        (engine_kv::pool::LeafId(1), 1),
    ]);
    let warm = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 16);
    harness.shutdown().await;
}

/// A stage that does not answer a lookup in time is a miss: the request
/// computes its prompt instead of waiting on the stage.
#[tokio::test(flavor = "current_thread")]
async fn a_late_lookup_is_a_miss_not_a_hang() {
    let harness = tiered_harness().await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    saved(&harness, 6).await;
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    harness.tiers[1]
        .store()
        .lookup_delay_ms
        .store(2_300, Ordering::Release);
    let stream = harness
        .engine
        .submit(Submission::text(&a, 1, true))
        .unwrap();
    let out = tokio::time::timeout(Duration::from_secs(15), async {
        let mut out = vec![];
        while let Some(token) = stream.pop().await {
            out.push(token);
        }
        out
    })
    .await
    .expect("a late stage must not hang the request");
    assert_eq!(out.len(), 1);
    assert_eq!(rows_of(&harness, 0, stream.id().0)[0].cached_length, 0);
    assert!(
        harness
            .tiers
            .iter()
            .all(|t| t.store().loads.lock().unwrap().is_empty())
    );
    harness.tiers[1]
        .store()
        .lookup_delay_ms
        .store(0, Ordering::Release);
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_missing_export_descriptor_fails_startup_before_admission() {
    let result = Harness::try_start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            export: true,
            missing_descriptor: Some(1),
            ..BatchGeometry::default()
        },
    )
    .await;
    let error = result
        .err()
        .expect("an incomplete export pipeline cannot serve");
    assert!(
        error.contains("missing export descriptor for stage 1"),
        "{error}"
    );
}

/// The coordinator retains all pages until both stages settle.
#[tokio::test(flavor = "current_thread")]
async fn an_export_joins_every_stages_fragment_and_holds_until_released() {
    use engine_core::disagg::{Disaggregation, KvExport};
    use engine_disagg::transport::{KvTransport, PeerSpec};
    use engine_kv::KvTransferConnector as _;

    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 16,
            admission_queue: 1,
            full_attention: true,
            prefix_caching: true,
            export: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let prompt: Vec<i64> = (0..40).map(|i| 10 + i).collect();
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(
        tokens(&stream).await.is_empty(),
        "an export samples nothing"
    );
    assert!(stream.error().is_none(), "{:?}", stream.error());
    let rows = rows_of(&harness, 1, stream.id().0);
    assert!(
        rows.iter().all(|row| !row.sample),
        "the decoder samples the last token"
    );
    let handle = export.result().unwrap().as_ref().unwrap();
    let joined = engine_disagg::pipeline::PipelineKvHandle::decode_checked(handle).unwrap();
    assert_eq!(joined.stages.len(), 2);
    assert_eq!(joined.reservation, vec![3; 24]);
    assert!(harness.exports.iter().all(|e| !e.connector.pending()));
    assert!(
        !harness
            .engine
            .release_kv_export(ExportRelease::Sent(handle))
    );
    // A 100-token prompt needs 14 of 16 pages. The export holds six.
    let next = harness
        .engine
        .submit(Submission::text(&[5; 100], 1, true))
        .unwrap();
    let reader = &harness.exports[0].transport;
    for (stage, fragment) in joined.stages.iter().enumerate() {
        let fragment = engine_disagg::KvHandle::decode_checked(fragment).unwrap();
        assert_eq!(fragment.pipeline_stage as usize, stage);
        assert_eq!(fragment.num_tokens as usize, prompt.len());
        assert_eq!(fragment.reservation, vec![3; 24]);
        assert_eq!(fragment.groups[1].page_ids.len(), 3);
        let peer = reader
            .attach(&PeerSpec {
                instance: &fragment.source_instance,
                devices: &fragment.devices,
            })
            .unwrap();
        let message = engine_disagg::notice::message(
            engine_disagg::notice::DI_PREFIX,
            if stage == 0 { "read" } else { "drop" },
            fragment.lease_id,
            0,
        );
        reader.notify(peer, &message).unwrap();
        if stage == 0 {
            reader.notify(peer, &message).unwrap();
            // The only queue slot is occupied even though there are free seats.
            let overflow = harness
                .engine
                .submit(Submission::text(&[6; 100], 1, true))
                .unwrap();
            assert!(tokens(&overflow).await.is_empty());
            assert!(matches!(
                overflow.error(),
                Some(StreamError::KvAdmissionExhausted)
            ));
            assert!(!next.is_done());
        }
        reader.detach(peer);
    }
    assert_eq!(tokens(&next).await, vec![6]);
    assert!(next.error().is_none());
    harness.shutdown().await;
}

/// A page only one stage holds is a miss: no load is posted.
#[tokio::test(flavor = "current_thread")]
async fn a_page_one_stage_lacks_is_a_miss() {
    let harness = tiered_harness().await;
    let a: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    run_prompt(&harness, &a).await;
    saved(&harness, 6).await;
    harness.engine.reset_prefix_cache().unwrap().await.unwrap();
    harness.tiers[0].store().blocks.lock().unwrap().clear();
    let warm = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, warm)[0].cached_length, 0);
    assert!(
        harness
            .tiers
            .iter()
            .all(|t| t.store().loads.lock().unwrap().is_empty())
    );
    harness.shutdown().await;
}

/// Without prefix caching the engine has no cache to reset: answering it would
/// tell a caller measuring from cold that it had nothing warm.
#[tokio::test(flavor = "current_thread")]
async fn a_pipeline_without_a_prefix_cache_has_none_to_reset() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefill_only: true,
            full_attention: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    assert!(harness.engine.reset_prefix_cache().is_none());
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_window_leaf_is_prefix_shared_with_an_absolute_table() {
    // Gemma 4's window leaf (16 tokens) shares a prefix: the second
    // prompt's window table starts at the page its first query reads.
    let harness = caching_harness(64, false).await;
    let a: Vec<i64> = (0..64).map(|i| 10 + i % 40).collect();
    let mut longer = a.clone();
    longer.extend(20..36);
    let cold = run_prompt(&harness, &a).await;
    let warm = run_prompt(&harness, &longer).await;
    let last_cold = rows_of(&harness, 0, cold).pop().unwrap();
    let first_warm = rows_of(&harness, 0, warm).remove(0);
    assert_eq!(first_warm.cached_length, 64);
    let window = &first_warm.page_tables[0];
    // ws(64) with a 16-token window and 16-token pages is page 3.
    assert_eq!(window.start_position, 48);
    // The cold run's last row covered window pages 2 and 3: page 3 is shared.
    assert_eq!(window.pages[0], last_cold.page_tables[0].pages[1]);
    // The full leaf is read from page 0.
    assert_eq!(first_warm.page_tables[1].start_position, 0);
    assert_eq!(
        first_warm.page_tables[1].pages[..4],
        last_cold.page_tables[1].pages[..4]
    );
    harness.shutdown().await;
}

/// A replayed window (a `DSpark` draft's) needs only the pages below a hit
/// that the drafter reads from the prompt end on. A 38-token prompt that
/// forks from a cached one at token 32, where the pool kept no window, reads
/// its 16-token window from token 22, so its hit stops at 16: its rows start
/// there, with no replay bounds, and the export still ships the whole window
/// ending at the prompt's end.
#[tokio::test(flavor = "current_thread")]
async fn a_replayed_window_stops_the_hit_where_the_prompt_end_reads() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefix_caching: true,
            export: true,
            replayed_window: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let a: Vec<i64> = (0..64).map(|i| 10 + i % 40).collect();
    let mut longer = a[..32].to_vec();
    longer.extend((0..6).map(|i| 11 + (i * 7) % 30));
    run_prompt(&harness, &a).await;
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &longer,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(tokens(&stream).await.is_empty());
    assert!(stream.error().is_none(), "{:?}", stream.error());
    let rows = rows_of(&harness, 0, stream.id().0);
    for row in &rows {
        assert_eq!((row.write_floor, row.window_start), (0, 0), "{rows:?}");
    }
    let warm = &rows[0];
    assert_eq!(
        warm.cached_length, 16,
        "the hit stops where the prompt end reads"
    );
    let window = &warm.page_tables[0];
    assert_eq!(window.start_position, 16);
    assert_eq!(window.pages.len(), 1);
    assert_eq!(warm.page_tables[1].start_position, 0);
    let handle = export
        .result()
        .expect("published")
        .clone()
        .expect("an export handle");
    let joined = engine_disagg::pipeline::PipelineKvHandle::decode_checked(&handle).unwrap();
    for fragment in &joined.stages {
        let fragment = engine_disagg::KvHandle::decode_checked(fragment).unwrap();
        // The decoder's window at token 38 starts in page 1.
        assert_eq!(fragment.groups[0].first_slot, 1);
        assert_eq!(fragment.groups[0].page_ids.len(), 2);
        assert_eq!(fragment.groups[1].first_slot, 0);
        assert_eq!(fragment.groups[1].page_ids.len(), 3);
    }
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

/// A replayed window accepts a hit whose prompt end reads only pages the pool
/// holds. A 70-token prompt that forks from a cached one at token 32 reads its
/// 16-token window from token 54, past the hit, so its hit stays at 32 and its
/// window table starts at the first page it holds. A prompt that extends the
/// cached one by 6 tokens also reads from 54, so its hit at 64 claims the kept
/// prompt-end window page and its table starts there. No row has replay
/// bounds.
#[tokio::test(flavor = "current_thread")]
async fn a_replayed_window_hit_accepts_what_its_prompt_end_reads() {
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefix_caching: true,
            replayed_window: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let a: Vec<i64> = (0..64).map(|i| 10 + i % 40).collect();
    run_prompt(&harness, &a).await;
    let mut fork = a[..32].to_vec();
    fork.extend((0..38).map(|i| 11 + (i * 7) % 30));
    let mut extended = a.clone();
    extended.extend((0..6).map(|i| 13 + (i * 5) % 30));
    // The fork holds no window page below its hit; the extension claims the
    // kept page at 48.
    for (prompt, hit, table_start) in [(fork, 32, 32), (extended, 64, 48)] {
        let id = run_prompt(&harness, &prompt).await;
        let rows = rows_of(&harness, 0, id);
        for row in &rows {
            assert_eq!((row.write_floor, row.window_start), (0, 0), "{rows:?}");
        }
        let warm = &rows[0];
        assert_eq!(warm.cached_length, hit, "the hit at {hit} is accepted");
        let window = &warm.page_tables[0];
        assert_eq!(window.start_position, table_start, "{window:?}");
        assert!(!window.pages.is_empty());
    }
    harness.shutdown().await;
}

/// A request-private window rebuilds its pages below a prefix hit. A 70-token
/// prompt that forks from a cached one at token 32 replays its 16-token window
/// from token 16: every row keeps the shared pages below the hit (`write_floor`
/// 32) and reads the window from 16 (`window_start`), and the export ships the
/// window ending at the prompt's end.
#[tokio::test(flavor = "current_thread")]
async fn a_private_window_replays_its_window_below_the_hit() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 64,
            admission_queue: 4,
            prefix_caching: true,
            export: true,
            private_window: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let a: Vec<i64> = (0..64).map(|i| 10 + i % 40).collect();
    let mut longer = a[..32].to_vec();
    longer.extend((0..38).map(|i| 11 + (i * 7) % 30));
    run_prompt(&harness, &a).await;
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &longer,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(tokens(&stream).await.is_empty());
    assert!(stream.error().is_none(), "{:?}", stream.error());
    let rows = rows_of(&harness, 0, stream.id().0);
    assert!(
        rows.iter().any(|row| row.cached_length >= 32),
        "the replay prefills in chunks past the hit: {rows:?}"
    );
    for row in &rows {
        assert_eq!(
            (row.write_floor, row.window_start),
            (32, 16),
            "no stage zeroes a shared page below the hit"
        );
    }
    let warm = &rows[0];
    assert_eq!(warm.cached_length, 16, "the hit at 32 replays its window");
    let window = &warm.page_tables[0];
    assert_eq!(window.start_position, 16);
    assert_eq!(window.pages.len(), 1);
    assert_eq!(warm.page_tables[1].start_position, 0);
    let handle = export
        .result()
        .expect("published")
        .clone()
        .expect("an export handle");
    let joined = engine_disagg::pipeline::PipelineKvHandle::decode_checked(&handle).unwrap();
    for fragment in &joined.stages {
        let fragment = engine_disagg::KvHandle::decode_checked(fragment).unwrap();
        // The decoder's window at token 70 starts in page 3.
        assert_eq!(fragment.groups[0].first_slot, 3);
        assert_eq!(fragment.groups[0].page_ids.len(), 2);
        assert_eq!(fragment.groups[1].first_slot, 0);
        assert_eq!(fragment.groups[1].page_ids.len(), 5);
    }
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn cached_pages_make_room_for_a_new_prompt() {
    // 16 huge pages hold one maximum-length request. A cached 32-token prompt
    // holds 4 pages; a 100-token prompt (7 + 7 pages) fits only by evicting some.
    let harness = caching_harness(16, true).await;
    let a: Vec<i64> = (0..32).map(|i| 10 + i).collect();
    let big: Vec<i64> = (0..100).map(|i| 50 - i % 40).collect();
    let first = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, first)[0].cached_length, 0);
    let again = run_prompt(&harness, &a).await;
    assert_eq!(rows_of(&harness, 0, again)[0].cached_length, 16);
    run_prompt(&harness, &big).await;
    let after = run_prompt(&harness, &a).await;
    let cached = rows_of(&harness, 0, after)[0].cached_length;
    assert!(cached <= 16 && cached.is_multiple_of(16), "{cached}");
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn free_pages_bound_admission_when_seats_exceed_the_worst_case() {
    // 14 huge pages hold one 120-token request (8 full + 4 window pages, one
    // more of each for the page being filled) and a short one beside it, so only
    // the page check can refuse work before all eight seats fill.
    let harness = Harness::start_with_geometry(
        2,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            seats: 8,
            huge_pages: 14,
            ..BatchGeometry::default()
        },
    )
    .await;
    harness.tail_hold.store(1, Ordering::Release);
    let long = [3; 100];
    let first = harness
        .engine
        .submit(Submission::text(&long, 20, true))
        .unwrap();
    tokio::time::timeout(TIMEOUT, async {
        while harness.tail_hold.load(Ordering::Acquire) != 2 {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }
    })
    .await
    .expect("the long request must hold its pages");
    let refused = harness
        .engine
        .submit(Submission::text(&long, 20, true))
        .unwrap();
    assert!(tokens(&refused).await.is_empty());
    assert!(matches!(
        refused.error(),
        Some(StreamError::KvAdmissionExhausted)
    ));
    let short = harness
        .engine
        .submit(Submission::text(&[5], 1, true))
        .unwrap();
    harness.tail_hold.store(3, Ordering::Release);
    assert_eq!(tokens(&short).await, vec![6], "a seat must still be free");
    assert_eq!(tokens(&first).await, (4..24).collect::<Vec<i64>>());
    // The finished requests returned their pages.
    let admitted = tokio::time::timeout(TIMEOUT, async {
        loop {
            let stream = harness
                .engine
                .submit(Submission::text(&long, 20, true))
                .unwrap();
            let generated = tokens(&stream).await;
            match stream.error() {
                Some(StreamError::KvAdmissionExhausted) => {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
                None => break generated,
                error => panic!("unexpected long-request error: {error:?}"),
            }
        }
    })
    .await
    .expect("released requests must return their pages");
    assert_eq!(admitted, (4..24).collect::<Vec<i64>>());
    harness.shutdown().await;
}

fn shape() -> PoolShape {
    PoolShape {
        page_size: 16,
        max_seq_len: 128,
        max_batch_size: 1,
        prefix_caching: true,
    }
}

fn proposal(
    leaves: &[(&str, Option<u32>, u32)],
    huge_bytes: u64,
    huge_pages: u32,
) -> StageProposal {
    StageProposal {
        leaves: leaves
            .iter()
            .map(|&(name, window_tokens, ratio)| ProposalLeaf {
                name: name.into(),
                window_tokens,
                ratio,
                replayed_window: window_tokens.is_some(),
                private_pages: false,
                rows: ProposalRows::Paged,
            })
            .collect(),
        huge_bytes,
        huge_pages,
    }
}

/// Two FP8 stage leaves (`131072 * L` and `32768 * L` bytes a page), then on
/// the last stage a window leaf only it holds (`1310720` bytes a page).
fn last_stage_leaf_proposals() -> [StageProposal; 2] {
    let shared = [("g0.full", None, 1), ("g1.full", None, 4)];
    let mut last = shared.to_vec();
    last[0].2 = 10;
    last[1].2 = 40;
    last.push(("draft0.window(4096)", Some(4096), 7));
    [
        proposal(&shared, 131_072 * 8, 101),
        proposal(&last, 9_175_040, 50),
    ]
}

#[test]
fn a_leaf_only_the_last_stage_holds_scales_the_other_stages_huge_pages() {
    use engine_driver::pipeline::agreement::check_agreed;

    let proposals = last_stage_leaf_proposals();
    let (agreed, plan) = agree_stages(&proposals, &shape()).unwrap();
    assert_eq!(
        agreed.leaves.iter().map(|l| l.ratio).collect::<Vec<_>>(),
        [10, 40, 7]
    );
    assert_eq!(agreed.leaves[2].window_tokens, Some(4096));
    // Stage 0's huge page is ten of its own, so its 101 hold ten, with no
    // dedicated null huge page among them.
    assert_eq!(agreed.stage_huge_bytes, [10 * 131_072 * 8, 9_175_040]);
    assert_eq!(agreed.huge_pages, 10);
    assert_eq!(plan.leaves.len(), 3);
    assert_eq!(
        check_agreed(&proposals[0], &agreed, 0),
        Ok(10 * 131_072 * 8)
    );
    assert_eq!(check_agreed(&proposals[1], &agreed, 1), Ok(9_175_040));
}

/// With padding on, a stage plans its own strides, the agreement scales only
/// the huge page, and a stage replanned at the agreed huge page keeps its
/// strides and takes the agreed ratios (`stride = H / agreed ratio`).
#[test]
fn padded_stages_agree_on_ratios_and_keep_their_own_strides() {
    use engine_driver::pipeline::agreement::check_agreed;
    use engine_kv::pool::{
        geometry::{SearchBounds, plan_with_bounds},
        testing::TestSpec,
    };

    let bounds = SearchBounds {
        max_padding_fraction: 0.1,
        ..SearchBounds::default()
    };
    let pool = 1u64 << 36;
    // Stage 0 holds g0.full alone; the last stage also a packed 5 MiB leaf, so
    // its huge page tiles g0.full with a padded stride.
    let stage = |last: bool| {
        let ts = TestSpec::new()
            .full_bytes("g0.full", 7_360_512)
            .stride_aligned();
        if last {
            ts.full("g1.full", 5).stride_aligned().padding(0.1)
        } else {
            ts.padding(0.1)
        }
        .spec()
    };
    let specs = [stage(false), stage(true)];
    let plans: Vec<_> = specs
        .iter()
        .map(|s| plan_with_bounds(s, pool, None, &bounds).expect("a stage plans"))
        .collect();
    let strides = |p: &engine_kv::pool::Plan| -> Vec<u64> {
        p.layout
            .as_ref()
            .unwrap()
            .leaves
            .iter()
            .map(|b| b.stride)
            .collect()
    };
    assert!(
        strides(&plans[1])[0] > 7_360_512,
        "the last stage pads g0.full"
    );
    let proposals: Vec<_> = plans
        .iter()
        .map(|p| StageProposal::from_plan(p).unwrap())
        .collect();
    let (agreed, _) = agree_stages(&proposals, &shape()).unwrap();
    for (stage, (spec, plan)) in specs.iter().zip(&plans).enumerate() {
        let huge = check_agreed(&proposals[stage], &agreed, stage).unwrap();
        let replanned = plan_with_bounds(spec, pool, Some(huge), &bounds).unwrap();
        assert_eq!(
            strides(&replanned),
            strides(plan),
            "stage {stage} keeps its strides"
        );
        for (leaf, agreed_leaf) in replanned.leaves.iter().zip(&agreed.leaves) {
            assert_eq!(leaf.ratio, agreed_leaf.ratio, "stage {stage} {}", leaf.name);
        }
    }
}

/// An uneven full/window layer split (5:3 on stage 0, 3:5 on stage 1) gives the
/// stages different page-byte proportions. Each stage plans (padded or not),
/// but no huge page multiple reconciles their ratios: padding only grows a
/// stride, and `(5 + p) * (5 + q) = 9` has no solution. The agreement names a
/// leaf, so the limit is the same with the flag on as off.
#[test]
fn an_uneven_full_window_split_is_refused_padded_or_not() {
    use engine_kv::pool::{geometry::plan_with_bounds, testing::TestSpec};

    for fraction in [0.0, 0.1] {
        let stage = |full: u64, window: u64| {
            TestSpec::new()
                .full("g0.full", full)
                .stride_aligned()
                .window("g1.window", 4096, window)
                .stride_aligned()
                .padding(fraction)
        };
        let proposals: Vec<_> = [stage(5, 3), stage(3, 5)]
            .iter()
            .map(|ts| {
                let plan = plan_with_bounds(&ts.spec(), 1 << 36, None, &ts.bounds())
                    .expect("a stage plans");
                StageProposal::from_plan(&plan).unwrap()
            })
            .collect();
        let error = agree_stages(&proposals, &shape()).unwrap_err();
        assert!(
            error.contains("no huge page multiple reconciles"),
            "{fraction}: {error}"
        );
    }
}

#[test]
fn ratios_no_huge_page_multiple_reconciles_are_refused_naming_the_leaf() {
    let mut proposals = last_stage_leaf_proposals();
    proposals[1].leaves[1].ratio = 30;
    let error = agree_stages(&proposals, &shape()).unwrap_err();
    assert!(error.contains("g1.full"), "{error}");
}

#[test]
fn a_leaf_only_some_stages_hold_comes_after_the_shared_ones() {
    let [shared, last] = last_stage_leaf_proposals();
    // The stage holding the extra leaf first: the second lacks it.
    let error = agree_stages(&[last.clone(), shared.clone()], &shape()).unwrap_err();
    assert!(error.contains("lacks leaf draft0.window(4096)"), "{error}");
    // An extra leaf in place of a shared one.
    let mut swapped = last;
    swapped.leaves.swap(1, 2);
    assert!(agree_stages(&[shared, swapped], &shape()).is_err());
}

#[test]
fn the_pipeline_handshake_and_hand_off_schema_versions_are_bumped() {
    assert_eq!(engine_pp::PROTOCOL_VERSION, 14);
    assert_eq!(engine_disagg::pipeline::PIPELINE_SCHEMA_VERSION, 3);
}

#[test]
fn a_dkv_tier_and_the_export_need_a_dkv_build() {
    use engine_driver::pipeline::tier_and_export_refusal;

    assert_eq!(tier_and_export_refusal(false, None, false), Ok(()));
    let export = tier_and_export_refusal(true, None, false);
    let tier = tier_and_export_refusal(false, Some("ipc:///dkv"), false);
    if cfg!(feature = "dkv") {
        assert_eq!(export, Ok(()));
        assert_eq!(tier, Ok(()));
    } else {
        assert!(export.unwrap_err().contains("--disagg-export"));
        assert!(tier.unwrap_err().contains("`dkv` feature"));
    }
}

#[test]
fn a_host_tier_is_served_under_pipeline_parallelism() {
    use engine_driver::pipeline::tier_and_export_refusal;

    assert_eq!(tier_and_export_refusal(false, None, true), Ok(()));
    // One tier serves a cache.
    let refusal = tier_and_export_refusal(false, Some("ipc:///tmp/dkv.sock"), true).unwrap_err();
    assert!(refusal.contains("one tier serves a cache"), "{refusal}");
    if cfg!(feature = "dkv") {
        assert_eq!(tier_and_export_refusal(true, None, true), Ok(()));
    }
}

/// One image of ten placeholder tokens at prompt positions `[20, 30)`, on a
/// prompt's second 16-token page, keyed `key`.
fn one_image(key: i64) -> engine_core::media_ingest::PreparedMedia {
    use engine_core::request::{EmbeddingSource, MediaGrid, RequestImage};
    engine_core::media_ingest::PreparedMedia {
        images: smallvec::smallvec![RequestImage {
            content_key: key,
            image_token_indices: (20..30).collect(),
            num_tokens: 10,
            source: EmbeddingSource::HostBytes(Arc::from(vec![0u8; 4].into_boxed_slice())),
            grid: MediaGrid::Unknown,
            positions: None,
        }],
        content_keys: smallvec::smallvec![key],
    }
}

fn media_harness_geometry(media: &Arc<engine_rt::PipelineMedia>) -> BatchGeometry {
    BatchGeometry {
        huge_pages: 64,
        admission_queue: 4,
        prefill_only: true,
        prefix_caching: true,
        full_attention: true,
        media: Some(media.clone()),
        ..BatchGeometry::default()
    }
}

/// A pipeline whose first stage encodes no images refuses requests with them.
#[tokio::test(flavor = "current_thread")]
async fn a_pipeline_without_an_encoder_refuses_images() {
    let harness = caching_harness(64, true).await;
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let refused = harness.engine.submit(Submission {
        tokens: &prompt,
        tracker: None,
        kind: SubmitKind::Text(TextSubmit {
            max_new_tokens: 1,
            ignore_eos: true,
            media: one_image(1),
            ..TextSubmit::default()
        }),
    });
    assert!(matches!(refused, Err(EngineError::MediaNotSupported)));
    harness.shutdown().await;
}

/// The coordinator keys a request's pages by its images as a complete
/// engine's pool does: a prompt extending a cached one hits past an image
/// only when it is the same image. Stage 0 reads the images while the request
/// lives, and they go when it retires.
#[tokio::test(flavor = "current_thread")]
async fn images_key_the_prefix_and_live_as_long_as_their_request() {
    let media = Arc::new(engine_rt::PipelineMedia::default());
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        media_harness_geometry(&media),
    )
    .await;
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let mut longer = prompt.clone();
    longer.extend(20..36);
    let run = |tokens: &[i64], images| {
        harness.engine.submit(Submission {
            tokens,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media: images,
                ..TextSubmit::default()
            }),
        })
    };
    let cold = run(&prompt, one_image(1)).unwrap();
    assert_eq!(
        media.images(cold.id().0).map(|images| images.len()),
        Some(1),
        "stage 0 finds a submitted request's images"
    );
    assert_eq!(tokens(&cold).await.len(), 1);
    assert!(cold.error().is_none(), "{:?}", cold.error());
    until(
        || media.images(cold.id().0).is_none(),
        "the retired request's images to go",
    )
    .await;
    for (images, hit) in [
        (one_image(1), 48),
        // Another image, or none, salts the second page differently.
        (one_image(2), 16),
        (engine_core::media_ingest::PreparedMedia::default(), 16),
    ] {
        let warm = run(&longer, images).unwrap();
        assert_eq!(tokens(&warm).await.len(), 1);
        assert!(warm.error().is_none(), "{:?}", warm.error());
        assert_eq!(rows_of(&harness, 0, warm.id().0)[0].cached_length, hit);
    }
    harness.shutdown().await;
}

/// An image whose rows a disaggregated encoder sent reaches stage 0 as it was
/// submitted: the coordinator shares its rows rather than copying or
/// re-deriving them, keyed by its content key like an image stage 0 encodes.
#[tokio::test(flavor = "current_thread")]
async fn pulled_rows_reach_stage_0_as_submitted() {
    use engine_core::request::EmbeddingSource;

    let media = Arc::new(engine_rt::PipelineMedia::default());
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        media_harness_geometry(&media),
    )
    .await;
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let images = one_image(3);
    let EmbeddingSource::HostBytes(pulled) = &images.images[0].source else {
        unreachable!("one_image sends host rows");
    };
    let pulled = Arc::clone(pulled);
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media: images,
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    let seen = media
        .images(stream.id().0)
        .expect("stage 0 finds the images");
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].content_key, 3);
    assert_eq!(seen[0].image_token_indices.first(), Some(&20));
    assert!(
        matches!(&seen[0].source, EmbeddingSource::HostBytes(rows) if Arc::ptr_eq(rows, &pulled)),
        "the pulled rows are shared, not copied"
    );
    drop(seen);
    assert_eq!(tokens(&stream).await.len(), 1);
    assert!(stream.error().is_none(), "{:?}", stream.error());
    harness.shutdown().await;
}

/// Pulled rows are owned host bytes, held through a published export's hold
/// as the request is, and let go with it once the export is released.
#[tokio::test(flavor = "current_thread")]
async fn pulled_rows_live_through_the_export_hold_and_go_with_it() {
    use engine_core::{
        disagg::{Disaggregation, KvExport},
        request::EmbeddingSource,
    };

    let media = Arc::new(engine_rt::PipelineMedia::default());
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            export: true,
            ..media_harness_geometry(&media)
        },
    )
    .await;
    let images = one_image(5);
    let EmbeddingSource::HostBytes(rows) = &images.images[0].source else {
        unreachable!("one_image sends host rows");
    };
    let rows = Arc::downgrade(rows);
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let exported = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media: images,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(tokens(&exported).await.is_empty());
    assert!(exported.error().is_none(), "{:?}", exported.error());
    let handle = export.result().expect("published").clone().unwrap();
    assert!(
        media.images(exported.id().0).is_some(),
        "the export's hold keeps the request's images"
    );
    assert!(rows.upgrade().is_some());
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    until(
        || media.images(exported.id().0).is_none() && rows.upgrade().is_none(),
        "the released export's images and rows to go",
    )
    .await;
    harness.shutdown().await;
}

/// An encoder-only pipeline takes pulled rows and refuses, at submission,
/// an image stage 0 would have to encode, naming its key.
#[tokio::test(flavor = "current_thread")]
async fn an_encoder_only_pipeline_refuses_an_image_that_needs_its_tower() {
    use engine_core::request::EmbeddingSource;

    let media = Arc::new(engine_rt::PipelineMedia::encoder_only());
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        media_harness_geometry(&media),
    )
    .await;
    let prompt: Vec<i64> = (0..48).map(|i| 10 + i).collect();
    let submit = |images| {
        harness.engine.submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media: images,
                ..TextSubmit::default()
            }),
        })
    };
    let pulled = submit(one_image(4)).unwrap();
    assert_eq!(tokens(&pulled).await.len(), 1);
    assert!(pulled.error().is_none(), "{:?}", pulled.error());

    let mut encode = one_image(5);
    encode.images[0].source =
        EmbeddingSource::Inputs(Arc::new(engine_core::vision_plan::VisionInputs {
            tensors: std::collections::BTreeMap::new(),
            rows: 1,
        }));
    let refused = submit(encode);
    assert!(
        matches!(&refused, Err(EngineError::MediaUnpulled(keys)) if keys == &[(5, "unusable")]),
        "{:?}",
        refused.err()
    );
    harness.shutdown().await;
}

/// Every stage's fragment of an export binds the request's images, so a
/// decoder imports it only for the same ones.
#[tokio::test(flavor = "current_thread")]
async fn an_export_binds_its_images_on_every_stage() {
    use engine_core::disagg::{Disaggregation, KvExport};

    let media = Arc::new(engine_rt::PipelineMedia::default());
    let harness = Harness::start_with_geometry(
        1,
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            prefill_only: false,
            export: true,
            ..media_harness_geometry(&media)
        },
    )
    .await;
    let prompt: Vec<i64> = (0..40).map(|i| 10 + i).collect();
    let mut export = KvExport::new(None);
    export.reservation = vec![3; 24];
    let export = Arc::new(export);
    let images = one_image(5);
    let digest = engine_disagg::handle::media_digest(&images.images);
    assert!(!digest.is_empty());
    let stream = harness
        .engine
        .submit(Submission {
            tokens: &prompt,
            tracker: None,
            kind: SubmitKind::Text(TextSubmit {
                max_new_tokens: 1,
                ignore_eos: true,
                media: images,
                disaggregation: Some(Disaggregation::Export(export.clone())),
                ..TextSubmit::default()
            }),
        })
        .unwrap();
    assert!(tokens(&stream).await.is_empty());
    assert!(stream.error().is_none(), "{:?}", stream.error());
    let handle = export
        .result()
        .expect("published")
        .clone()
        .expect("a handle");
    let joined = engine_disagg::pipeline::PipelineKvHandle::decode_checked(&handle).unwrap();
    for fragment in &joined.stages {
        let fragment = engine_disagg::KvHandle::decode_checked(fragment).unwrap();
        assert_eq!(fragment.media_digest, digest);
    }
    assert!(
        harness
            .engine
            .release_kv_export(ExportRelease::Unsent(&handle))
    );
    harness.shutdown().await;
}

/// A request whose next chunk cannot get its reserved pages fails alone:
/// its neighbor finishes, the replica keeps serving, the refusal is counted,
/// and its pages return once every stage has retired its chunks. The test
/// forces the shortfall, since admission reserves enough for every request
/// it seats. With `overlap`, the short chunk comes while the first chunk is
/// still at the tail and the second behind it, and the neighbor arrives after
/// the failure so the request keeps its share of the window.
async fn a_short_grow_fails_only_its_request(overlap: bool) {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    engine_telemetry::metrics::set_model("pipeline-grow-shortfall");
    let shortfalls = || -> f64 {
        registry
            .gather()
            .iter()
            .filter(|f| f.name() == "max_pipeline_admission_refusals_total")
            .flat_map(|f| f.get_metric().iter())
            .filter(|m| {
                m.get_label()
                    .iter()
                    .any(|l| l.name() == "reason" && l.value() == "grow_shortfall")
            })
            .map(|m| m.get_counter().value())
            .sum()
    };
    // A 48-token request needs six usable huge pages and its 16-token
    // neighbor two, so together they fill eight. A second 48-token request is
    // seated only once the failed request's pages are free.
    let harness = Harness::start_with_geometry(
        if overlap { 4 } else { 1 },
        false,
        false,
        false,
        64,
        vec![9],
        BatchGeometry {
            huge_pages: 8,
            max_context: 48,
            max_tokens: 16,
            full_attention: true,
            prefill_only: true,
            ..BatchGeometry::default()
        },
    )
    .await;
    let submit = |prompt: &[i64]| {
        harness
            .engine
            .submit(Submission::text(prompt, 1, true))
            .unwrap()
    };
    harness.tail_hold_step.store(0, Ordering::Release);
    harness.tail_hold.store(1, Ordering::Release);
    harness
        .engine
        .short_grow_next_for_test(if overlap { 32 } else { 16 });
    let first = submit(&[10; 48]);
    until(
        || harness.tail_hold.load(Ordering::Acquire) == 2,
        "first chunk",
    )
    .await;
    if overlap {
        // Alone, the request keeps three chunks of the window; the third
        // comes up short behind the two in flight.
        until(
            || first.is_done() && head_rows(&harness, first.id().0) == 2,
            "the short grow with two chunks in flight",
        )
        .await;
    } else {
        assert!(shortfalls().abs() < f64::EPSILON);
    }
    let other = submit(&[8; 16]);
    harness.tail_hold.store(3, Ordering::Release);
    assert!(tokens(&first).await.is_empty());
    assert!(matches!(
        first.error(),
        Some(StreamError::KvAdmissionExhausted)
    ));
    assert_eq!(tokens(&other).await, vec![9]);
    assert!((shortfalls() - 1.0).abs() < f64::EPSILON);
    let again = submit(&[11; 48]);
    assert_eq!(tokens(&again).await, vec![12]);
    assert!(harness.engine.is_serving());
    harness.shutdown().await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_short_grow_fails_only_its_request_between_chunks() {
    a_short_grow_fails_only_its_request(false).await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_short_grow_fails_only_its_request_with_chunks_in_flight() {
    a_short_grow_fails_only_its_request(true).await;
}

/// A prefix hit that would pin a huge page a seated request still needs is
/// refused, so the seated request grows to its end; with one more huge page
/// the hit is admitted and claims its cached page.
#[tokio::test(flavor = "current_thread")]
async fn a_prefix_hit_leaves_seated_reservations_whole() {
    for huge_pages in [7, 8] {
        let harness = Harness::start_with_geometry(
            1,
            false,
            false,
            false,
            64,
            vec![9],
            BatchGeometry {
                huge_pages,
                second_full_ratio: 4,
                max_context: 48,
                max_tokens: 16,
                full_attention: true,
                prefix_caching: true,
                prefill_only: true,
                ..BatchGeometry::default()
            },
        )
        .await;
        let submit = |prompt: &[i64]| {
            harness
                .engine
                .submit(Submission::text(prompt, 1, true))
                .unwrap()
        };
        // The pinned page has three usable slots. The fourth prefix opens
        // another huge page that becomes evictable when the request finishes.
        for id in 1..=4 {
            let stream = submit(&[id; 16]);
            assert_eq!(tokens(&stream).await, vec![id + 1]);
        }
        // So the three seats awaited below are this request and the two after.
        all_retired(&harness).await;
        harness.tail_hold.store(1, Ordering::Release);
        let first = submit(&[10; 48]);
        until(
            || harness.tail_hold.load(Ordering::Acquire) == 2,
            "first chunk",
        )
        .await;
        let other = submit(&[8; 16]);
        let hit = submit(&[4; 32]);
        until(
            || harness.engine.capacity_snapshot().unwrap().active == 3 || hit.is_done(),
            "prefix admission",
        )
        .await;
        harness.tail_hold.store(3, Ordering::Release);
        // Seven pages fit before the claim, but only eight fit with the
        // fourth prefix pinned. With no queue the unsafe hit is refused.
        assert_eq!(tokens(&first).await, vec![11]);
        assert_eq!(tokens(&other).await, vec![9]);
        if huge_pages == 7 {
            assert!(tokens(&hit).await.is_empty());
            assert!(matches!(
                hit.error(),
                Some(StreamError::KvAdmissionExhausted)
            ));
        } else {
            assert_eq!(tokens(&hit).await, vec![5]);
            assert_eq!(rows_of(&harness, 0, hit.id().0)[0].cached_length, 16);
        }
        assert!(harness.engine.is_serving());
        harness.shutdown().await;
    }
}

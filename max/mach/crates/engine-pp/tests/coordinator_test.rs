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
use std::time::{Duration, Instant};

use engine_pp::coordinator::Coordinator;
use engine_proto::v1::{
    PipelineCompletion, PipelineCompletionKind as Kind, PipelineEvent, PipelineIdentity,
    PipelinePageTable, PipelinePlan, PipelineRow, PipelineSamples, pipeline_event::Payload,
};

fn identity() -> PipelineIdentity {
    PipelineIdentity {
        replica_id: "test".into(),
        epoch: 7,
    }
}
fn row(id: u64, cached: u32, sample: bool) -> PipelineRow {
    PipelineRow {
        draft_tokens: 0,
        write_floor: 0,
        window_start: 0,
        seat: 1,
        sampling: None,
        request_id: id,
        step_id: 0,
        cached_length: cached,
        chunk_end: cached + 1,
        sample,
        page_tables: vec![PipelinePageTable {
            cache_class: 0,
            pages: vec![u32::try_from(id).unwrap()],
            start_position: 0,
        }],
    }
}
fn reserve(c: &mut Coordinator, row: PipelineRow, token: i64) -> PipelinePlan {
    c.reserve(vec![row], vec![token], vec![0, 1], Instant::now())
        .unwrap()
}
fn event(plan: &PipelinePlan, stage: u32, payload: Payload) -> PipelineEvent {
    PipelineEvent {
        identity: plan.identity.clone(),
        work_id: plan.work_id,
        stage_id: stage,
        slot_id: plan.slot_id,
        slot_generation: plan.slot_generation,
        payload: Some(payload),
    }
}
fn completion(c: &mut Coordinator, p: &PipelinePlan, stage: u32, kind: Kind) {
    c.event(
        &event(
            p,
            stage,
            Payload::Completion(PipelineCompletion { kind: kind as i32 }),
        ),
        Instant::now(),
    )
    .unwrap();
}
fn samples(c: &mut Coordinator, p: &PipelinePlan, stage: u32, token: i64) {
    c.event(
        &event(
            p,
            stage,
            Payload::Samples(PipelineSamples {
                tokens: vec![token],
                ..PipelineSamples::default()
            }),
        ),
        Instant::now(),
    )
    .unwrap();
}
fn computes(c: &mut Coordinator, p: &PipelinePlan, stages: u32) {
    for stage in 0..stages {
        completion(c, p, stage, Kind::Acknowledged);
        if stage > 0 {
            completion(c, p, stage, Kind::Receive);
        }
        completion(c, p, stage, Kind::Compute);
    }
}

#[test]
fn token_commit_does_not_recycle_a_pending_send() {
    let mut c = Coordinator::new(identity(), 2, 2).unwrap();
    let p = reserve(&mut c, row(1, 0, true), 12);
    c.publish(p.work_id).unwrap();
    samples(&mut c, &p, 1, 42);
    assert!(c.take_commits().is_empty());
    computes(&mut c, &p, 2);
    assert_eq!(c.take_commits()[0].tokens, [42]);
    assert!(c.carries(1));
    assert_eq!(c.in_flight(), 1);
    let next = reserve(&mut c, row(1, 1, true), 42);
    assert_ne!(p.slot_id, next.slot_id);
    completion(&mut c, &p, 0, Kind::Send);
    assert_eq!(c.in_flight(), 1);
    assert!(c.carries(1));
    c.rollback(next.work_id).unwrap();
    assert!(!c.carries(1));
}

#[test]
fn a_sampling_ticket_commits_once_its_samples_arrive() {
    let mut c = Coordinator::new(identity(), 2, 4).unwrap();
    let a = reserve(&mut c, row(1, 0, true), 8);
    c.publish(a.work_id).unwrap();
    let b = reserve(&mut c, row(2, 0, true), 9);
    c.publish(b.work_id).unwrap();
    computes(&mut c, &a, 2);
    completion(&mut c, &a, 0, Kind::Send);
    assert!(c.take_commits().is_empty());
    samples(&mut c, &a, 1, 31);
    assert_eq!(c.take_commits()[0].request, 1);
    assert_eq!(c.in_flight(), 1);
    assert!(!c.carries(1));
    assert!(c.carries(2));
}

#[test]
fn nonfinal_prefill_makes_progress_without_another_launch() {
    let mut c = Coordinator::new(identity(), 2, 1).unwrap();
    let p = reserve(&mut c, row(1, 0, false), 5);
    c.publish(p.work_id).unwrap();
    computes(&mut c, &p, 2);
    completion(&mut c, &p, 0, Kind::Send);
    assert_eq!(c.in_flight(), 0);
    let commit = c.take_commits().pop().unwrap();
    assert!(commit.tokens.is_empty());
    assert_eq!(commit.cached_length, 1);
    reserve(&mut c, row(1, 1, true), 6);
}

/// A row commits once every stage computed it, but its request's pages stay
/// read until every stage also moved its boundary tensors.
#[test]
fn a_ticket_carries_its_rows_until_every_stage_retires_it() {
    let mut c = Coordinator::new(identity(), 2, 1).unwrap();
    let p = reserve(&mut c, row(1, 0, true), 5);
    c.publish(p.work_id).unwrap();
    computes(&mut c, &p, 2);
    samples(&mut c, &p, 1, 17);
    assert_eq!(c.take_commits().len(), 1);
    assert!(c.carries(1));
    completion(&mut c, &p, 0, Kind::Send);
    assert!(!c.carries(1));
}

#[test]
fn timeout_and_partial_publication_never_authorize_reuse() {
    let mut c = Coordinator::new(identity(), 2, 1).unwrap();
    let p = reserve(&mut c, row(1, 0, true), 5);
    c.publish(p.work_id).unwrap();
    assert!(c.rollback(p.work_id).is_err());
    assert!(
        c.check_deadlines(
            Instant::now() + Duration::from_secs(2),
            Duration::from_secs(1)
        )
        .is_err()
    );
    assert_eq!(c.in_flight(), 1);
    assert!(c.carries(1));
    assert!(
        c.reserve(vec![row(2, 0, true)], vec![6], vec![0, 1], Instant::now())
            .is_err()
    );
}

#[test]
fn late_epoch_and_reused_slot_generations_are_rejected() {
    let mut c = Coordinator::new(identity(), 2, 1).unwrap();
    let p = reserve(&mut c, row(1, 0, false), 5);
    c.publish(p.work_id).unwrap();
    let mut late = event(
        &p,
        0,
        Payload::Completion(PipelineCompletion {
            kind: Kind::Compute as i32,
        }),
    );
    late.identity.as_mut().unwrap().epoch = 6;
    assert!(c.event(&late, Instant::now()).is_err());
    late.identity = p.identity.clone();
    late.slot_generation += 1;
    assert!(c.event(&late, Instant::now()).is_err());
    computes(&mut c, &p, 2);
    completion(&mut c, &p, 0, Kind::Send);
    let next = reserve(&mut c, row(1, 1, false), 6);
    assert_eq!(next.slot_id, p.slot_id);
    assert!(next.slot_generation > p.slot_generation);
    c.publish(next.work_id).unwrap();
    assert!(
        c.event(
            &event(
                &p,
                0,
                Payload::Completion(PipelineCompletion {
                    kind: Kind::Send as i32
                })
            ),
            Instant::now()
        )
        .is_err()
    );
}

#[test]
fn three_and_four_stages_wait_for_every_owner() {
    for stages in [3, 4] {
        let mut c = Coordinator::new(identity(), stages, 2).unwrap();
        let p = reserve(&mut c, row(1, 0, true), 5);
        c.publish(p.work_id).unwrap();
        computes(&mut c, &p, u32::try_from(stages).unwrap());
        samples(&mut c, &p, u32::try_from(stages).unwrap() - 1, 42);
        assert_eq!(c.take_commits().len(), 1);
        for stage in 0..u32::try_from(stages).unwrap() - 1 {
            assert_eq!(c.in_flight(), 1);
            completion(&mut c, &p, stage, Kind::Send);
        }
        assert_eq!(c.in_flight(), 0);
    }
}

#[test]
fn reserved_work_rolls_back_and_frees_its_slot() {
    let mut c = Coordinator::new(identity(), 2, 1).unwrap();
    let p = reserve(&mut c, row(1, 0, true), 5);
    assert!(
        c.reserve(vec![row(2, 0, true)], vec![6], vec![0, 1], Instant::now())
            .is_err()
    );
    assert_eq!(c.in_flight(), 1);
    c.rollback(p.work_id).unwrap();
    assert_eq!(c.in_flight(), 0);
    assert!(!c.carries(1));
    let again = reserve(&mut c, row(1, 0, true), 5);
    assert_eq!(again.slot_id, p.slot_id);
    assert!(again.slot_generation > p.slot_generation);
}

fn spec_samples(
    c: &mut Coordinator,
    p: &PipelinePlan,
    tokens: &[i64],
    emitted: &[u32],
    next_drafts: &[i64],
) -> Result<(), String> {
    c.event(
        &event(
            p,
            1,
            Payload::Samples(PipelineSamples {
                tokens: tokens.to_vec(),
                emitted: emitted.to_vec(),
                next_drafts: next_drafts.to_vec(),
            }),
        ),
        Instant::now(),
    )
}

fn verify_row(id: u64, cached: u32, drafts: u32) -> PipelineRow {
    PipelineRow {
        chunk_end: cached + 1 + drafts,
        draft_tokens: drafts,
        page_tables: vec![PipelinePageTable {
            cache_class: 0,
            pages: vec![1, 9],
            start_position: 0,
        }],
        ..row(id, cached, true)
    }
}

#[test]
fn a_verify_commit_keeps_the_first_token_and_the_accepted_drafts() {
    let mut c = Coordinator::new(identity(), 2, 2)
        .unwrap()
        .with_draft_width(3);
    // A context step emits one token and proposes the first drafts.
    let p = reserve(&mut c, row(1, 0, true), 12);
    c.publish(p.work_id).unwrap();
    spec_samples(&mut c, &p, &[42], &[1], &[5, 6, 7]).unwrap();
    computes(&mut c, &p, 2);
    let commit = c.take_commits().remove(0);
    assert_eq!(
        (commit.cached_length, commit.tokens, commit.drafts),
        (1, vec![42], vec![5, 6, 7])
    );

    // Two of three drafts accepted: the row computed its first token and
    // those two, then samples the token after them.
    let p = c
        .reserve(
            vec![verify_row(1, 1, 3)],
            vec![42, 5, 6, 7],
            vec![0, 4],
            Instant::now(),
        )
        .unwrap();
    c.publish(p.work_id).unwrap();
    spec_samples(&mut c, &p, &[5, 6, 99], &[3], &[11, 12, 13]).unwrap();
    computes(&mut c, &p, 2);
    let commit = c.take_commits().remove(0);
    assert_eq!(
        (commit.cached_length, commit.tokens, commit.drafts),
        (4, vec![5, 6, 99], vec![11, 12, 13])
    );
}

/// Rows of one verify ticket accept independently: each commits its own
/// first token, accepted drafts and next drafts.
#[test]
fn each_verify_row_commits_its_own_accepted_drafts() {
    let mut c = Coordinator::new(identity(), 2, 2)
        .unwrap()
        .with_draft_width(3);
    let p = c
        .reserve(
            vec![row(1, 0, true), row(2, 0, true)],
            vec![10, 20],
            vec![0, 1, 2],
            Instant::now(),
        )
        .unwrap();
    c.publish(p.work_id).unwrap();
    spec_samples(&mut c, &p, &[42, 52], &[1, 1], &[5, 6, 7, 15, 16, 17]).unwrap();
    computes(&mut c, &p, 2);
    assert_eq!(c.take_commits().len(), 2);

    // The first row rejects every draft and the second accepts all three.
    let second = PipelineRow {
        page_tables: vec![PipelinePageTable {
            cache_class: 0,
            pages: vec![2, 10],
            start_position: 0,
        }],
        ..verify_row(2, 1, 3)
    };
    let p = c
        .reserve(
            vec![verify_row(1, 1, 3), second],
            vec![42, 5, 6, 7, 52, 15, 16, 17],
            vec![0, 4, 8],
            Instant::now(),
        )
        .unwrap();
    c.publish(p.work_id).unwrap();
    spec_samples(
        &mut c,
        &p,
        &[99, 15, 16, 17, 88],
        &[1, 4],
        &[11, 12, 13, 21, 22, 23],
    )
    .unwrap();
    computes(&mut c, &p, 2);
    let mut commits: Vec<_> = c
        .take_commits()
        .into_iter()
        .map(|commit| {
            (
                commit.request,
                commit.cached_length,
                commit.tokens,
                commit.drafts,
            )
        })
        .collect();
    commits.sort_by_key(|commit| commit.0);
    assert_eq!(
        commits,
        vec![
            (1, 2, vec![99], vec![11, 12, 13]),
            (2, 5, vec![15, 16, 17, 88], vec![21, 22, 23]),
        ]
    );
}

#[test]
fn speculative_samples_must_fit_each_rows_drafts() {
    let mut c = Coordinator::new(identity(), 2, 2)
        .unwrap()
        .with_draft_width(3);
    let p = reserve(&mut c, row(1, 0, true), 12);
    c.publish(p.work_id).unwrap();
    // A context row has no drafts to accept, so it emits exactly one token.
    assert!(spec_samples(&mut c, &p, &[42, 43], &[2], &[5, 6, 7]).is_err());
}

#[test]
fn only_a_sampling_row_carries_drafts() {
    let mut c = Coordinator::new(identity(), 2, 2)
        .unwrap()
        .with_draft_width(1);
    let row = PipelineRow {
        sample: false,
        ..verify_row(1, 0, 1)
    };
    assert!(
        c.reserve(vec![row], vec![1, 2], vec![0, 2], Instant::now())
            .is_err()
    );
}

/// A chunk of request `id` over positions `start..end`, whose allocation's
/// pages are `10 * id` on from page 0.
fn chunk(id: u64, start: u32, end: u32, sample: bool) -> PipelineRow {
    let first = u32::try_from(10 * id).unwrap();
    let pages = end.div_ceil(4);
    PipelineRow {
        draft_tokens: 0,
        sampling: None,
        write_floor: 0,
        window_start: 0,
        seat: 1,
        request_id: id,
        step_id: 0,
        cached_length: start,
        chunk_end: end,
        sample,
        page_tables: vec![PipelinePageTable {
            cache_class: 0,
            pages: (first..first + pages).collect(),
            start_position: 0,
        }],
    }
}
fn reserve_chunk(c: &mut Coordinator, row: PipelineRow) -> Result<PipelinePlan, String> {
    let tokens: Vec<i64> = (row.cached_length..row.chunk_end).map(i64::from).collect();
    let offsets = vec![0, u32::try_from(tokens.len()).unwrap()];
    c.reserve(vec![row], tokens, offsets, Instant::now())
}
fn retire(c: &mut Coordinator, p: &PipelinePlan, stages: u32) {
    computes(c, p, stages);
    for stage in 0..stages - 1 {
        completion(c, p, stage, Kind::Send);
    }
}

#[test]
fn a_prompt_keeps_chunks_in_flight_until_a_sampling_row() {
    let mut c = Coordinator::new(identity(), 2, 4).unwrap();
    let first = reserve_chunk(&mut c, chunk(1, 0, 4, false)).unwrap();
    let second = reserve_chunk(&mut c, chunk(1, 4, 8, false)).unwrap();
    let last = reserve_chunk(&mut c, chunk(1, 8, 9, true)).unwrap();
    for plan in [&first, &second, &last] {
        c.publish(plan.work_id).unwrap();
    }
    retire(&mut c, &first, 2);
    assert!(c.carries(1));
    retire(&mut c, &second, 2);
    computes(&mut c, &last, 2);
    samples(&mut c, &last, 1, 42);
    let commits = c.take_commits();
    assert_eq!(
        commits
            .iter()
            .map(|commit| commit.cached_length)
            .collect::<Vec<_>>(),
        [4, 8, 9]
    );
    assert_eq!(commits[2].tokens, [42]);
    completion(&mut c, &last, 0, Kind::Send);
    assert!(!c.carries(1));
    reserve_chunk(&mut c, chunk(1, 9, 10, true)).unwrap();
}

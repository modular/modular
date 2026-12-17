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
//! Bounded work tickets. Sampling and resource retirement are separate transitions.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::{Duration, Instant},
};

use engine_proto::v1::{
    PipelineCompletionKind, PipelineEvent, PipelineIdentity, PipelinePlan, PipelineRow,
    PipelineSamples, pipeline_event::Payload,
};

use crate::manifest::SCHEMA_VERSION;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RequestKey {
    pub id: u64,
    pub generation: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct PageKey {
    /// The KV leaf the page belongs to.
    pub leaf: u32,
    pub page: u32,
    pub generation: u64,
}

impl PageKey {
    fn generations(self) -> std::ops::RangeInclusive<Self> {
        Self {
            generation: 0,
            ..self
        }..=Self {
            generation: u64::MAX,
            ..self
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Commit {
    pub request: RequestKey,
    pub step: u64,
    pub cached_length: u32,
    /// The tokens a sampling row emitted: one, or under speculation its
    /// accepted drafts and then the token after them. Empty otherwise.
    pub tokens: Vec<i64>,
    /// The drafts a sampling row proposes for its next step under
    /// speculation, the replica's draft width of them.
    pub drafts: Vec<i64>,
    /// The drafts this step verified, of which `tokens` holds the accepted
    /// ones before its last token.
    pub verified: u32,
}

#[derive(Debug, Default)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent completion facts must not imply one another"
)]
struct Completion {
    acknowledged: bool,
    compute: bool,
    send: bool,
    receive: bool,
}

#[derive(Debug)]
struct Ticket {
    plan: PipelinePlan,
    published: bool,
    stages: Vec<Completion>,
    samples: Option<PipelineSamples>,
    committed: bool,
    /// Each leased page, and whether the plan writes it.
    pages: BTreeMap<PageKey, bool>,
    last_progress: Instant,
}

/// Tickets leasing one page under one allocation generation.
#[derive(Debug, Default)]
struct Lease {
    tickets: usize,
    writers: usize,
}

#[derive(Debug, Default)]
struct RequestProgress {
    next_step: u64,
    cached_length: u32,
    canceled: bool,
    unresolved: Option<u64>,
}

/// Owns one slot per stage per work item and leases all referenced logical pages.
pub struct Coordinator {
    identity: PipelineIdentity,
    stages: usize,
    page_size: usize,
    slots: Vec<Option<u64>>,
    generations: Vec<u64>,
    next_work: u64,
    requests: BTreeMap<RequestKey, RequestProgress>,
    tickets: BTreeMap<u64, Ticket>,
    page_leases: BTreeMap<PageKey, Lease>,
    commits: Vec<Commit>,
    failed: Option<String>,
    draining: bool,
    /// Drafts the tail proposes per sampling row; zero without speculation.
    draft_width: usize,
    /// The tail fuses self-drafting (GLM's `NextN` head reads each position's
    /// successor token), so a prompt chunk that starts after cached tokens
    /// replays the last cached position: its row starts one below the
    /// committed length.
    replays_successors: bool,
}

/// Most work tickets a replica keeps in flight. Each slot costs every
/// non-head stage one `[max_tokens, hidden]` BF16 receive buffer per
/// boundary tensor.
pub const MAX_WINDOW: usize = 32;

impl Coordinator {
    pub fn new(
        identity: PipelineIdentity,
        stages: usize,
        window: usize,
        page_size: usize,
    ) -> Result<Self, String> {
        if identity.replica_id.is_empty()
            || identity.epoch == 0
            || stages == 0
            || page_size == 0
            || !(1..=MAX_WINDOW).contains(&window)
        {
            return Err(format!(
                "pipeline requires a replica, nonzero epoch/stages/page size, and window 1–{MAX_WINDOW}"
            ));
        }
        Ok(Self {
            identity,
            stages,
            page_size,
            slots: vec![None; window],
            generations: vec![0; window],
            next_work: 1,
            requests: BTreeMap::new(),
            tickets: BTreeMap::new(),
            page_leases: BTreeMap::new(),
            commits: vec![],
            failed: None,
            draining: false,
            draft_width: 0,
            replays_successors: false,
        })
    }

    /// Speculates with `draft_width` drafts per row: the tail returns how
    /// many tokens each sampling row emitted and the drafts it proposes next.
    #[must_use]
    pub const fn with_draft_width(mut self, draft_width: usize) -> Self {
        self.draft_width = draft_width;
        self
    }

    /// Marks the pipeline's tail as fused self-drafting, so a prompt chunk
    /// that starts after cached tokens replays the last cached position.
    #[must_use]
    pub const fn with_successor_replay(mut self, replays: bool) -> Self {
        self.replays_successors = replays;
        self
    }

    pub fn admit(&mut self, request: RequestKey) -> Result<(), String> {
        self.check_live()?;
        if self.draining
            || request.id == 0
            || request.generation == 0
            || self.requests.keys().any(|k| k.id == request.id)
        {
            return Err("request cannot be admitted".into());
        }
        self.requests.insert(request, RequestProgress::default());
        Ok(())
    }

    /// Starts `request`'s first step at `cached_length`: every stage already
    /// holds that much of its prefix, restored from an external KV tier or in
    /// pages another request computed.
    pub fn restore_prefix(
        &mut self,
        request: RequestKey,
        cached_length: u32,
    ) -> Result<(), String> {
        let progress = self.requests.get_mut(&request).ok_or("unknown request")?;
        if progress.next_step != 0 || progress.cached_length != 0 || progress.unresolved.is_some() {
            return Err("a restored prefix must precede the request's first step".into());
        }
        progress.cached_length = cached_length;
        Ok(())
    }

    /// Reserves before publication; a failed validation changes no resource ownership.
    /// The work id the next [`Self::reserve`] assigns, for what a plan's
    /// rows are prepared as before it is reserved.
    #[must_use]
    pub fn next_work_id(&self) -> u64 {
        self.next_work
    }

    pub fn reserve(
        &mut self,
        rows: Vec<PipelineRow>,
        tokens: Vec<i64>,
        offsets: Vec<u32>,
        now: Instant,
    ) -> Result<PipelinePlan, String> {
        self.check_live()?;
        if self.draining {
            return Err("pipeline is draining".into());
        }
        validate_rows(&rows, &tokens, &offsets)?;
        let slot = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or("pipeline window full")?;
        let generation = self.generations[slot]
            .checked_add(1)
            .ok_or("slot generation exhausted")?;
        let next_work = self.next_work.checked_add(1).ok_or("work ID exhausted")?;
        let mut requests = BTreeSet::new();
        let mut pages = BTreeMap::<PageKey, bool>::new();
        for row in &rows {
            let key = request_key(row);
            let progress = self
                .requests
                .get(&key)
                .ok_or("unknown request generation")?;
            if progress.canceled
                || progress.unresolved.is_some()
                || !requests.insert(key)
                || row.step_id != progress.next_step
                || (row.cached_length != progress.cached_length
                    && !(self.replays_successors
                        && progress.cached_length.saturating_sub(row.cached_length) == 1))
            {
                return Err(
                    "request has an unresolved step, stale metadata, or is canceled".into(),
                );
            }
            self.lease_row_pages(row, progress.cached_length, &mut pages)?;
        }
        let logical_tokens = u32::try_from(tokens.len()).map_err(|e| e.to_string())?;
        let plan = PipelinePlan {
            identity: Some(self.identity.clone()),
            work_id: self.next_work,
            slot_id: u32::try_from(slot).map_err(|e| e.to_string())?,
            slot_generation: generation,
            rows,
            token_ids: tokens,
            row_offsets: offsets,
            logical_tokens,
            padded_tokens: logical_tokens,
            boundary_schema_version: SCHEMA_VERSION,
            kv_ops: Vec::new(),
        };
        self.next_work = next_work;
        self.generations[slot] = generation;
        self.slots[slot] = Some(plan.work_id);
        for row in &plan.rows {
            self.requests
                .get_mut(&request_key(row))
                .expect("validated request")
                .unresolved = Some(plan.work_id);
        }
        for (&page, &writes) in &pages {
            let lease = self.page_leases.entry(page).or_default();
            lease.tickets += 1;
            lease.writers += usize::from(writes);
        }
        self.tickets.insert(
            plan.work_id,
            Ticket {
                plan: plan.clone(),
                published: false,
                stages: (0..self.stages).map(|_| Completion::default()).collect(),
                samples: None,
                committed: false,
                pages,
                last_progress: now,
            },
        );
        Ok(plan)
    }

    /// Adds the pages `row` reads and writes to a plan's `pages`, checking
    /// them against live leases and the plan's other rows. Complete prefix
    /// pages are only read, so requests sharing them may lease one under
    /// different allocations; a page anyone writes belongs to one allocation.
    /// Pages below the committed length `cached` count as read even when the
    /// row replays its boundary position. As on a complete engine's replay,
    /// the target leaves rewrite that position's KV with the same
    /// computation, so the row's first own page is the committed length's.
    /// TODO(brodriguez): a `NextN` leaf's boundary entry depends on the
    /// request's next token, so a replay into a shared prefix page changes it
    /// for every request that reads the page, as on the complete engine.
    fn lease_row_pages(
        &self,
        row: &PipelineRow,
        cached: u32,
        pages: &mut BTreeMap<PageKey, bool>,
    ) -> Result<(), String> {
        let first_written = cached as usize / self.page_size;
        for table in &row.page_tables {
            if table.allocation_generation == 0 {
                return Err("page generation is zero".into());
            }
            let first_slot = table.start_position as usize / self.page_size;
            for (index, &page) in table.pages.iter().enumerate() {
                let key = PageKey {
                    leaf: table.cache_class,
                    page,
                    generation: table.allocation_generation,
                };
                let writes = first_slot + index >= first_written;
                if self
                    .page_leases
                    .range(key.generations())
                    .any(|(leased, lease)| {
                        leased.generation != key.generation && (writes || lease.writers > 0)
                    })
                {
                    return Err("logical page is still leased by an older allocation".into());
                }
                if pages.range(key.generations()).any(|(leased, &written)| {
                    leased.generation != key.generation && (writes || written)
                }) {
                    return Err("logical page has conflicting allocations within one plan".into());
                }
                *pages.entry(key).or_default() |= writes;
            }
        }
        Ok(())
    }

    /// Call before the first worker can see the plan. Partial publication is replica failure.
    pub fn publish(&mut self, work: u64) -> Result<(), String> {
        self.check_live()?;
        let ticket = self.tickets.get_mut(&work).ok_or("unknown work ID")?;
        if ticket.published {
            return Err("work already published".into());
        }
        ticket.published = true;
        Ok(())
    }

    pub fn rollback(&mut self, work: u64) -> Result<(), String> {
        self.check_live()?;
        if self.tickets.get(&work).ok_or("unknown work ID")?.published {
            return Err("published work cannot be rolled back".into());
        }
        let ticket = self.release_ticket(work);
        for row in ticket.plan.rows {
            self.requests
                .get_mut(&request_key(&row))
                .expect("live request")
                .unresolved = None;
        }
        Ok(())
    }

    pub fn event(&mut self, event: &PipelineEvent, now: Instant) -> Result<(), String> {
        self.check_live()?;
        if event.identity.as_ref() != Some(&self.identity) {
            return Err("event belongs to another replica or pipeline epoch".into());
        }
        let ticket = self
            .tickets
            .get_mut(&event.work_id)
            .ok_or("unknown or retired work ID")?;
        let stage = usize::try_from(event.stage_id).map_err(|e| e.to_string())?;
        if !ticket.published
            || stage >= self.stages
            || event.slot_id != ticket.plan.slot_id
            || event.slot_generation != ticket.plan.slot_generation
        {
            return Err("event has a stale slot or invalid stage".into());
        }
        let progress = match event.payload.as_ref().ok_or("event has no payload")? {
            Payload::Failure(failure) => {
                let reason = format!("stage {stage}: {}", failure.reason);
                self.fail(reason.clone());
                return Err(reason);
            }
            Payload::Completion(completion) => {
                let bits = &mut ticket.stages[stage];
                let bit = match PipelineCompletionKind::try_from(completion.kind) {
                    Ok(PipelineCompletionKind::Acknowledged) => &mut bits.acknowledged,
                    Ok(PipelineCompletionKind::Compute) => &mut bits.compute,
                    Ok(PipelineCompletionKind::Send) if stage + 1 < self.stages => &mut bits.send,
                    Ok(PipelineCompletionKind::Receive) if stage > 0 => &mut bits.receive,
                    _ => return Err("invalid completion kind for stage role".into()),
                };
                let changed = !*bit;
                *bit = true;
                changed
            }
            Payload::Samples(samples) => {
                if stage + 1 != self.stages
                    || !samples_fit(&ticket.plan.rows, samples, self.draft_width)
                {
                    return Err(
                        "samples must come from the tail with the declared row count".into(),
                    );
                }
                match &ticket.samples {
                    Some(previous) if previous != samples => {
                        return Err("conflicting duplicate samples".into());
                    }
                    Some(_) => false,
                    None => {
                        ticket.samples = Some(samples.clone());
                        true
                    }
                }
            }
        };
        if progress {
            ticket.last_progress = now;
        }
        self.advance(event.work_id);
        Ok(())
    }

    fn advance(&mut self, work: u64) {
        let ticket = self.tickets.get_mut(&work).expect("live ticket");
        let computes_done = ticket.stages.iter().all(|s| s.compute);
        let sampling_done = ticket.samples.is_some() || ticket.plan.rows.iter().all(|r| !r.sample);
        if !ticket.committed && computes_done && sampling_done {
            let empty = PipelineSamples::default();
            let samples = ticket.samples.as_ref().unwrap_or(&empty);
            let mut tokens = samples.tokens.as_slice();
            let mut emitted = samples.emitted.iter();
            let mut drafts = samples.next_drafts.chunks_exact(self.draft_width.max(1));
            for row in &ticket.plan.rows {
                let key = request_key(row);
                let progress = self
                    .requests
                    .get_mut(&key)
                    .expect("request retained while leased");
                let (row_tokens, row_drafts) = if row.sample {
                    let count = emitted.next().map_or(1, |&n| n as usize);
                    let (row_tokens, rest) = tokens.split_at(count);
                    tokens = rest;
                    let row_drafts = if self.draft_width == 0 {
                        &[][..]
                    } else {
                        drafts.next().expect("validated draft count")
                    };
                    (row_tokens, row_drafts)
                } else {
                    (&[][..], &[][..])
                };
                // A verify row computed its first token and the drafts it
                // accepted; the KV the rest wrote lies past this and is
                // rewritten by the next step.
                let cached_length = row.chunk_end - row.draft_tokens
                    + u32::try_from(row_tokens.len().saturating_sub(1))
                        .expect("emitted count fits u32");
                progress.unresolved = None;
                if !progress.canceled {
                    progress.next_step += 1;
                    progress.cached_length = cached_length;
                    self.commits.push(Commit {
                        request: key,
                        step: row.step_id,
                        cached_length,
                        tokens: row_tokens.to_vec(),
                        drafts: row_drafts.to_vec(),
                        verified: row.draft_tokens,
                    });
                }
            }
            ticket.committed = true;
        }
        let retired = ticket.committed
            && ticket.stages.iter().enumerate().all(|(stage, s)| {
                s.acknowledged
                    && s.compute
                    && (stage == 0 || s.receive)
                    && (stage + 1 == self.stages || s.send)
            });
        if retired {
            self.release_ticket(work);
        }
    }

    fn release_ticket(&mut self, work: u64) -> Ticket {
        let ticket = self.tickets.remove(&work).expect("live ticket");
        self.slots[ticket.plan.slot_id as usize] = None;
        for (page, &writes) in &ticket.pages {
            let lease = self.page_leases.get_mut(page).expect("ticket owns a lease");
            lease.tickets -= 1;
            lease.writers -= usize::from(writes);
            if lease.tickets == 0 {
                self.page_leases.remove(page);
            }
        }
        ticket
    }

    pub fn cancel(&mut self, request: RequestKey) -> Result<(), String> {
        self.requests
            .get_mut(&request)
            .ok_or("unknown request")?
            .canceled = true;
        self.commits.retain(|c| c.request != request);
        Ok(())
    }

    pub fn forget_request(&mut self, request: RequestKey) -> Result<(), String> {
        if !self.requests.contains_key(&request) {
            return Err("unknown request".into());
        }
        if self
            .tickets
            .values()
            .any(|t| t.plan.rows.iter().any(|r| request_key(r) == request))
        {
            return Err("request still has published or reserved work".into());
        }
        self.requests.remove(&request);
        Ok(())
    }

    #[must_use]
    pub fn take_commits(&mut self) -> Vec<Commit> {
        std::mem::take(&mut self.commits)
    }

    #[must_use]
    pub fn page_is_leased(&self, leaf: u32, page: u32) -> bool {
        self.page_generations(leaf, page).next().is_some()
    }

    fn page_generations(&self, leaf: u32, page: u32) -> impl Iterator<Item = &PageKey> {
        self.page_leases
            .range(
                PageKey {
                    leaf,
                    page,
                    generation: 0,
                }
                .generations(),
            )
            .map(|(key, _)| key)
    }

    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.tickets.len()
    }

    #[must_use]
    pub fn leased_pages(&self) -> usize {
        self.page_leases.len()
    }

    pub fn drain(&mut self) {
        self.draining = true;
    }

    pub fn fail(&mut self, reason: String) {
        self.failed.get_or_insert(reason);
        self.draining = true;
        self.commits.clear();
    }

    /// A deadline fails the replica; it never frees a ticket's buffers or pages.
    pub fn check_deadlines(&mut self, now: Instant, timeout: Duration) -> Result<(), String> {
        self.check_live()?;
        if self
            .tickets
            .values()
            .any(|t| t.published && now.saturating_duration_since(t.last_progress) >= timeout)
        {
            let reason = "pipeline work progress deadline exceeded".to_string();
            self.fail(reason.clone());
            return Err(reason);
        }
        Ok(())
    }

    fn check_live(&self) -> Result<(), String> {
        self.failed
            .as_ref()
            .map_or(Ok(()), |reason| Err(format!("replica failed: {reason}")))
    }
}

fn request_key(row: &PipelineRow) -> RequestKey {
    RequestKey {
        id: row.request_id,
        generation: row.request_generation,
    }
}

/// Whether `samples` answer every sampling row of `rows`: one token each, or
/// under speculation between one and one more than the row's drafts, with
/// `draft_width` next drafts per row.
fn samples_fit(rows: &[PipelineRow], samples: &PipelineSamples, draft_width: usize) -> bool {
    let sampling: Vec<_> = rows.iter().filter(|row| row.sample).collect();
    if draft_width == 0 {
        return samples.tokens.len() == sampling.len()
            && samples.emitted.is_empty()
            && samples.next_drafts.is_empty();
    }
    samples.emitted.len() == sampling.len()
        && samples.next_drafts.len() == sampling.len() * draft_width
        && samples
            .emitted
            .iter()
            .zip(&sampling)
            .all(|(&count, row)| (1..=row.draft_tokens + 1).contains(&count))
        && samples.emitted.iter().map(|&n| n as usize).sum::<usize>() == samples.tokens.len()
}

pub fn validate_rows(rows: &[PipelineRow], tokens: &[i64], offsets: &[u32]) -> Result<(), String> {
    if rows.is_empty()
        || offsets.len() != rows.len() + 1
        || offsets.first() != Some(&0)
        || usize::try_from(*offsets.last().ok_or("empty offsets")?).map_err(|e| e.to_string())?
            != tokens.len()
    {
        return Err("invalid ragged row offsets".into());
    }
    for (row, bounds) in rows.iter().zip(offsets.windows(2)) {
        if bounds[1] <= bounds[0]
            || row.chunk_end.checked_sub(row.cached_length) != Some(bounds[1] - bounds[0])
        {
            return Err("chunk positions and ragged token counts disagree".into());
        }
        // Drafts follow the row's first token, and only a sampling row
        // verifies them.
        if row.draft_tokens > 0 && (!row.sample || row.draft_tokens >= bounds[1] - bounds[0]) {
            return Err("a row's drafts must follow its first token on a sampling row".into());
        }
        let mut leaves = BTreeSet::new();
        if row
            .page_tables
            .iter()
            .any(|table| !leaves.insert(table.cache_class))
        {
            return Err("duplicate KV leaf in row".into());
        }
    }
    Ok(())
}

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
//! Clip admission and decode lifetime for disaggregated video.

use engine_core::{VideoItemPreprocessor, media_ingest::video_plan::VideoPlan};

use super::{
    AdmitError, Arc, AtomicU64, Checked, DTYPE_BF16, Duration, Ensure, HashMap, Instant, Item,
    ItemResult, Job, JobPart, MediaKind, Meta, Mutex, Ordering, PreprocessError, Reservation,
    Response, Semaphore, Serialize, Service, Unchecked, Unfinished, WaitingSlot, await_rows,
    check_item, check_items, codes, encode_reserved, every_item, item_bytes, overloaded,
    queue_overrun, ready_handles, ready_reply, reserve_ready,
};

const NEGATIVE_TTL: Duration = Duration::from_secs(600);
const NEGATIVE_CAPACITY: usize = 4096;

struct Rejection {
    at: Instant,
    code: &'static str,
    reason: String,
}

/// Video resources independent of the image preprocessing pool.
pub struct VideoState {
    pub pipeline: Option<Arc<dyn VideoItemPreprocessor>>,
    pub permits: Arc<Semaphore>,
    pub max_decodes: usize,
    pub segmented_video: bool,
    pub outcomes: super::ReadyCounters,
    pub rejected: AtomicU64,
    pub items: AtomicU64,
    negative: Mutex<HashMap<i64, Rejection>>,
}

impl Default for VideoState {
    fn default() -> Self {
        Self::new(None, 1)
    }
}

impl VideoState {
    #[must_use]
    pub fn new(pipeline: Option<Arc<dyn VideoItemPreprocessor>>, max_decodes: usize) -> Self {
        Self {
            pipeline,
            permits: Arc::new(Semaphore::new(max_decodes)),
            max_decodes,
            segmented_video: false,
            rejected: AtomicU64::new(0),
            outcomes: super::ReadyCounters::default(),
            items: AtomicU64::new(0),
            negative: Mutex::new(HashMap::new()),
        }
    }

    #[must_use]
    pub fn with_segmented_video(mut self, enabled: bool) -> Self {
        self.segmented_video = enabled;
        self
    }

    #[must_use]
    pub fn contract(&self, profile: Option<&multimodal::Profile>) -> u32 {
        let Some(profile) = profile else { return 0 };
        if profile.name() == "minimax-m3" && !(cfg!(feature = "hevc") && self.segmented_video) {
            return 0;
        }
        engine_core::video_contract(
            profile,
            self.pipeline
                .as_ref()
                .map_or(engine_core::VideoPipeline::None, |video| video.pipeline()),
        )
    }

    fn reject(&self, key: i64, code: &'static str, reason: String) {
        let mut cache = self
            .negative
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.retain(|_, value| value.at.elapsed() < NEGATIVE_TTL);
        if cache.len() >= NEGATIVE_CAPACITY
            && let Some(oldest) = cache.iter().min_by_key(|(_, v)| v.at).map(|(&key, _)| key)
        {
            cache.remove(&oldest);
        }
        cache.insert(
            key,
            Rejection {
                at: Instant::now(),
                code,
                reason,
            },
        );
    }

    fn rejection(&self, key: i64) -> Option<Unchecked> {
        let mut cache = self
            .negative
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.retain(|_, value| value.at.elapsed() < NEGATIVE_TTL);
        cache
            .get(&key)
            .map(|r| Unchecked::Rejected(Some(r.code), r.reason.clone()))
    }
}

#[derive(Serialize)]
pub(super) struct PartResult {
    part_id: u32,
    content_key: i64,
    rows: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    handle: Option<String>,
}

pub(super) fn video_code(code: &'static str) -> &'static str {
    match code {
        codes::INVALID_IMAGE_URL => "invalid_video_url",
        codes::IMAGE_FETCH_STATUS => "video_fetch_status",
        codes::IMAGE_FETCH_TIMEOUT => "video_fetch_timeout",
        codes::IMAGE_FETCH_FAILED => "video_fetch_failed",
        codes::IMAGE_TOO_LARGE => "video_too_large",
        codes::INVALID_IMAGE_FORMAT => "invalid_video_format",
        codes::MEDIA_OVER_BUDGET | codes::MEDIA_CHANGED => code,
        _ => "invalid_video_data",
    }
}

fn decode_code(error: &PreprocessError) -> &'static str {
    match error {
        PreprocessError::TooLarge(_) => "video_too_large",
        PreprocessError::UnsupportedFormat
        | PreprocessError::UnsupportedVideoCodec(_)
        | PreprocessError::Layout(_) => "invalid_video_format",
        _ => "invalid_video_data",
    }
}

fn deterministic_input_error(error: &PreprocessError) -> bool {
    matches!(
        error,
        PreprocessError::Decode(_)
            | PreprocessError::TooLarge(_)
            | PreprocessError::UnsupportedFormat
            | PreprocessError::UnsupportedVideoCodec(_)
            | PreprocessError::Clip(_)
            | PreprocessError::Layout(_)
            | PreprocessError::Resize(_)
    )
}

struct Clip {
    key: i64,
    bytes: Vec<u8>,
    plan: VideoPlan,
}

enum CheckedMedia {
    Image(Checked),
    Video(Clip),
}

fn meta(service: &Service, rows: u32) -> Meta {
    Meta {
        dtype: DTYPE_BF16,
        rows: u64::from(rows),
        hidden: service.hidden as u64,
        compat: [0; 32],
    }
}

fn check(service: &Service, item: &mut Item) -> Result<CheckedMedia, Unchecked> {
    if !item.is_video() {
        return check_item(service, item).map(CheckedMedia::Image);
    }
    let bad = |reason| Unchecked::Rejected(Some("invalid_video_data"), reason);
    if service.video.contract(service.profile) != 1 {
        return Err(Unchecked::Rejected(
            Some("invalid_video_format"),
            "this encoder does not serve video".into(),
        ));
    }
    let hint = item.hint(service.profile).map_err(bad)?;
    let bytes = if let Some(bytes) = item.fetched.take() {
        bytes
    } else {
        item_bytes(item).map_err(bad)?
    };
    let key = multimodal::content_key(&bytes, hint.content_key_tier(MediaKind::Video));
    if item.expected_key.is_some_and(|expected| expected != key)
        || item.content_key != 0 && item.content_key != key
    {
        return Err(Unchecked::Rejected(
            Some(codes::MEDIA_CHANGED),
            "clip key changed".into(),
        ));
    }
    item.content_key = key;
    if let Some(error) = service.video.rejection(key) {
        return Err(error);
    }
    let limit = service
        .profile
        .map_or(256 << 20, multimodal::Profile::max_video_bytes);
    if (item.data.is_some() && bytes.len() > 256 << 20) || (limit > 0 && bytes.len() as u64 > limit)
    {
        return Err(Unchecked::Rejected(
            Some("video_too_large"),
            "clip exceeds its byte budget".into(),
        ));
    }
    let pipeline = service
        .video
        .pipeline
        .as_ref()
        .ok_or_else(|| bad("no video pipeline".into()))?;
    let plan = VideoPlan::new(pipeline.pipeline(), &bytes, key, &hint).map_err(|error| {
        if !deterministic_input_error(&error) {
            return Unchecked::Failed(error.to_string());
        }
        let code = decode_code(&error);
        service.video.reject(key, code, error.to_string());
        Unchecked::Rejected(Some(code), error.to_string())
    })?;
    let total = plan.parts.iter().try_fold(0usize, |total, part| {
        let bytes = usize::try_from(meta(service, part.rows).byte_len()?).ok()?;
        total.checked_add(bytes)
    });
    if total.is_none_or(|total| total > service.store.usage().budget) {
        return Err(Unchecked::Rejected(
            Some("video_too_large"),
            "clip cannot fit the embedding store".into(),
        ));
    }
    Ok(CheckedMedia::Video(Clip { key, bytes, plan }))
}

#[allow(clippy::too_many_lines)]
pub(super) async fn ensure(
    service: &Arc<Service>,
    request: Ensure,
    slot: &Arc<WaitingSlot>,
    arrived: tokio::time::Instant,
    deadline: tokio::time::Instant,
    received: Instant,
    downloaded: &[Option<u64>],
) -> Response {
    let _wait = ObserveWait(service, arrived);
    let reply = |mut results: Vec<ItemResult>| {
        super::report_downloads(&mut results, downloaded);
        ready_reply(service, results)
    };
    let (request, checked) = match check_items(
        service,
        request,
        slot,
        deadline,
        check,
        "checking the media outlasted the wait",
    )
    .await
    {
        Ok(checked) => checked,
        Err(results) => {
            return reply(results);
        }
    };
    if let Some(reason) = checked.iter().find_map(|item| match item {
        Err(Unchecked::Failed(reason)) => Some(reason),
        _ => None,
    }) {
        return reply(every_item(&request, "failed", Some(reason)));
    }
    if checked.iter().any(Result::is_err) {
        let results = request
            .items
            .iter()
            .zip(checked)
            .map(|(item, checked)| {
                let (code, reason) = match checked {
                    Err(Unchecked::Rejected(code, reason)) => (code, reason),
                    _ => (None, super::SIBLING_REJECTED.into()),
                };
                ItemResult {
                    content_key: item.content_key,
                    state: "rejected",
                    reason: Some(reason),
                    code,
                    ..ItemResult::default()
                }
            })
            .collect();
        return reply(results);
    }
    let checked: Vec<_> = checked.into_iter().flatten().collect();
    let mut sizes = Vec::new();
    let mut flat = Ensure {
        request_id: request.request_id.clone(),
        model: request.model.clone(),
        items: Vec::new(),
        handles: request.handles.clone(),
        budget_bytes: request.budget_bytes,
    };
    for item in &checked {
        match item {
            CheckedMedia::Image(image) => sizes.push((image.key, image.len)),
            CheckedMedia::Video(clip) => {
                for part in &clip.plan.parts {
                    let len = meta(service, part.rows)
                        .byte_len()
                        .and_then(|n| usize::try_from(n).ok())
                        .expect("checked byte length");
                    sizes.push((part.key, len));
                }
            }
        }
    }
    for &(key, _) in &sizes {
        flat.items.push(Item {
            content_key: key,
            ..Item::default()
        });
    }
    // Header planning reveals the part count needed for the queue estimate.
    let mut new: Vec<_> = sizes
        .iter()
        .map(|&(key, _)| key)
        .filter(|key| !service.store.contains(*key))
        .collect();
    new.sort_unstable();
    new.dedup();
    let admission = service
        .waiting
        .admitting
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    slot.admit(0);
    if let Some(overrun) = queue_overrun(service, new.len(), 0, &[], deadline) {
        return super::refuse_overrun(service, overrun, deadline - arrived);
    }
    slot.admit(new.len());
    drop(admission);
    let reservation = match reserve_ready(service, &request, &sizes, deadline).await {
        Ok(reservation) => reservation,
        Err(error) => {
            if matches!(error, AdmitError::Full | AdmitError::Timeout) {
                return overloaded("busy");
            }
            let state = match error {
                AdmitError::TooLarge => "too_large",
                AdmitError::Timeout => "timeout",
                _ => "failed",
            };
            let response = reply(every_item(&request, state, Some(&error.to_string())));
            return response;
        }
    };
    if let Some(refusal) = super::admit_unexpected(
        service,
        &request,
        &reservation,
        slot,
        deadline - arrived,
        deadline,
    ) {
        return refusal;
    }
    slot.reserved();
    // A clip's parts are stored rows of their own, so each held part counts.
    let held = reservation.hits.len();
    service
        .counters
        .hits
        .fetch_add(held as u64, Ordering::Relaxed);
    let cache = super::Cache::of(held, reservation.new.len(), 0);
    let mut generations: HashMap<_, _> = reservation.new.into_iter().collect();
    let mut plans = Vec::new();
    let mut images = Vec::new();
    let mut image_new = Vec::new();
    for item in checked {
        match item {
            CheckedMedia::Image(image) => {
                plans.push((
                    image.key,
                    None,
                    image.width,
                    image.height,
                    u32::try_from(image.meta.rows).unwrap_or(u32::MAX),
                ));
                if let Some(generation) = generations.remove(&image.key) {
                    image_new.push((image.key, generation));
                    images.push(image);
                }
            }
            CheckedMedia::Video(clip) => {
                service.video.items.fetch_add(1, Ordering::Relaxed);
                plans.push((
                    clip.key,
                    Some(clip.plan.clone()),
                    clip.plan.width,
                    clip.plan.height,
                    clip.plan.tokens,
                ));
                let entries: Vec<_> = clip
                    .plan
                    .parts
                    .iter()
                    .filter_map(|part| {
                        generations
                            .remove(&part.key)
                            .map(|generation| (part.key, generation, meta(service, part.rows)))
                    })
                    .collect();
                if !entries.is_empty() {
                    tokio::spawn(encode_clip(
                        Arc::clone(service),
                        clip,
                        entries,
                        Arc::clone(slot),
                        deadline,
                        received,
                    ));
                }
            }
        }
    }
    if !images.is_empty() {
        tokio::spawn(encode_reserved(
            Arc::clone(service),
            Reservation {
                new: image_new,
                hits: Vec::new(),
                settling: HashMap::new(),
            },
            images,
            Arc::clone(slot),
            received,
        ));
    }
    let mut results = await_rows(&flat, reservation.settling, deadline).await;
    // Handles belong to part keys, before replies are folded back into clips.
    if let Some(ask) = &request.handles {
        ready_handles(
            service,
            &request.request_id,
            ask,
            arrived,
            deadline,
            &mut results,
        )
        .await;
    }
    let mut by_key: HashMap<_, _> = results
        .into_iter()
        .map(|result| (result.content_key, result))
        .collect();
    let mut replies = Vec::new();
    // A clip listed twice shares its parts' outcomes: count each part once.
    let mut counted = std::collections::HashSet::new();
    for (key, plan, width, height, tokens) in plans {
        let mut result = ItemResult {
            content_key: key,
            state: "ready",
            width: (width > 0).then_some(width),
            height: (height > 0).then_some(height),
            tokens: (width > 0 && height > 0).then_some(tokens),
            ..ItemResult::default()
        };
        if let Some(plan) = plan {
            result.runs = Some(plan.runs);
            result.labels = Some(plan.labels);
            let mut parts = Vec::new();
            for part in plan.parts {
                let Some(outcome) = by_key.get_mut(&part.key) else {
                    result.state = "failed";
                    result.code = None;
                    result.reason = None;
                    break;
                };
                if counted.insert(part.key) {
                    super::count_outcome(
                        &service.video.outcomes,
                        &service.video.rejected,
                        outcome.state,
                    );
                }
                if severity(outcome.state) > severity(result.state) {
                    result.state = outcome.state;
                    result.code = outcome.code;
                    result.reason.clone_from(&outcome.reason);
                }
                parts.push(PartResult {
                    part_id: part.part_id,
                    content_key: part.key,
                    rows: part.rows,
                    handle: outcome.handle.clone(),
                });
            }
            result.parts = Some(parts);
        } else if let Some(outcome) = by_key.get(&key) {
            result.state = outcome.state;
            result.code = outcome.code;
            result.reason.clone_from(&outcome.reason);
            result.handle.clone_from(&outcome.handle);
        }
        replies.push(result);
    }
    if let Some(histogram) = service.counters.timings.ensure_duration(true, cache) {
        histogram.observe(received.elapsed());
    }
    reply(replies)
}

fn severity(state: &str) -> u8 {
    match state {
        "rejected" => 3,
        "failed" => 2,
        "timeout" => 1,
        _ => 0,
    }
}

struct ObserveWait<'a>(&'a Service, tokio::time::Instant);

impl Drop for ObserveWait<'_> {
    fn drop(&mut self) {
        self.0.ready_counters.observe_wait(self.1.elapsed());
    }
}

// Cancellation must release pending accounting as well as fail the entries.
struct ClipSettlement {
    unfinished: Unfinished,
    slot: Arc<WaitingSlot>,
}

impl Drop for ClipSettlement {
    fn drop(&mut self) {
        for (key, generation, meta) in self.unfinished.entries.drain(..) {
            self.unfinished
                .service
                .store
                .finish(key, &generation, meta, None);
            self.slot.settled_one();
        }
    }
}

async fn encode_clip(
    service: Arc<Service>,
    clip: Clip,
    entries: Vec<(i64, Arc<()>, Meta)>,
    slot: Arc<WaitingSlot>,
    deadline: tokio::time::Instant,
    received: Instant,
) {
    let mut settlement = ClipSettlement {
        unfinished: Unfinished {
            service: Arc::clone(&service),
            entries,
        },
        slot,
    };
    let started = Instant::now();
    let prepared = async {
        let permit =
            tokio::time::timeout_at(deadline, Arc::clone(&service.video.permits).acquire_owned())
                .await
                .map_err(|_| "timeout")?
                .map_err(|_| "failed")?;
        let pipeline = service.video.pipeline.clone().ok_or("failed")?;
        let plan = clip.plan.clone();
        let slot = Arc::clone(&settlement.slot);
        let (permit, sources) = tokio::task::spawn_blocking(move || {
            let _slot = slot;
            (permit, plan.prepare(pipeline.pipeline(), &clip.bytes))
        })
        .await
        .map_err(|_| "failed")?;
        match sources {
            Ok(sources) if sources.len() == clip.plan.parts.len() => {
                Ok((Arc::new(permit), sources))
            }
            Ok(_) => Err("failed"),
            Err(error) => {
                if deterministic_input_error(&error) {
                    let code = decode_code(&error);
                    service.video.reject(clip.key, code, error.to_string());
                    for (key, generation, _) in &settlement.unfinished.entries {
                        service
                            .store
                            .reject(*key, generation, code, error.to_string());
                    }
                }
                Err("failed")
            }
        }
    }
    .await;
    if let Ok((permit, sources)) = prepared {
        let generations: HashMap<_, _> = settlement
            .unfinished
            .entries
            .iter()
            .map(|(key, generation, _)| (*key, Arc::clone(generation)))
            .collect();
        let parts = clip
            .plan
            .parts
            .iter()
            .zip(sources)
            .map(|(part, source)| JobPart {
                key: part.key,
                generation: generations.get(&part.key).cloned(),
                meta: meta(&service, part.rows),
                source,
            })
            .collect();
        let preprocess = started.elapsed();
        let queued = Instant::now();
        let in_tower = super::InTower::new(&service.counters.timings);
        if let Ok(queue) = service.queue.reserve().await {
            queue.send(Job {
                parts,
                video_permit: Some(permit),
                received,
                preprocess,
                queued,
                in_tower,
            });
            for _ in settlement.unfinished.entries.drain(..) {
                settlement.slot.settled_one();
            }
        }
    } else if matches!(prepared, Err("timeout")) {
        for (key, generation, _) in &settlement.unfinished.entries {
            service.store.reject(
                *key,
                generation,
                super::STORE_TIMEOUT,
                "video decode permit wait expired".into(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn segmented_video_requires_opt_in_and_hevc() {
        let profile = multimodal::profile("minimax-m3").unwrap();
        let video = VideoState::new(
            Some(Arc::new(
                engine_core::media_ingest::test_support::FixedPreprocessor {
                    video: engine_core::media_ingest::test_support::FixedVideo::Segments(profile),
                    ..engine_core::media_ingest::test_support::FixedPreprocessor::new(0, (0, 0))
                },
            )),
            1,
        );
        assert_eq!(video.contract(Some(profile)), 0);
        assert_eq!(
            video.with_segmented_video(true).contract(Some(profile)),
            u32::from(cfg!(feature = "hevc"))
        );
    }

    #[test]
    fn negative_cache_is_bounded_and_expires() {
        let state = VideoState::default();
        for key in 0..=4096 {
            state.reject(key, "invalid_video_data", "damaged sample".into());
        }
        assert_eq!(state.negative.lock().unwrap().len(), NEGATIVE_CAPACITY);
        assert!(state.rejection(0).is_none());
        assert!(state.rejection(4096).is_some());
        state.negative.lock().unwrap().get_mut(&4096).unwrap().at =
            Instant::now().checked_sub(NEGATIVE_TTL).unwrap();
        assert!(state.rejection(4096).is_none());
    }
}

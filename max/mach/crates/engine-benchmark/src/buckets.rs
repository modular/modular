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
//! `--buckets`: the MSN perf sim's step shapes (`max_private/utils/
//! msn_perf_sim`), run as crafted requests through the serving loop. The step
//! log (`MACH_STEP_LOG`) times the steps the loop runs for them; the file this
//! writes says which requests each bucket submitted.
//!
//! - `d<rows>x<cached>`: `rows` requests at once, each its own `cached`
//!   tokens and one more, the `cached` ones seeded. Each asks for enough
//!   tokens to keep every row decoding for `steps` steps whatever the
//!   acceptance. Rows that shared pages would read them faster than served
//!   rows do.
//! - `p<fed>x<cached>`: a seeded request of `cached` tokens, then `steps`
//!   requests one after another, each those tokens and `fed` new ones,
//!   generating one token. A model with recurrent state reuses a prefix only
//!   at a recurrent state checkpoint, which an import does not leave, so its
//!   request of `cached` tokens is prefilled and ends there to leave one.
//!   Prefill buckets run after the decode ones, by cached length, and the
//!   buckets at one length share that request. Each request must hit all
//!   `cached` tokens in the prefix cache: on a miss the prefix is made anew
//!   and the request runs again, once.
//!
//! A seeded request skips the prefill of its prompt but the last token: it
//! is a KV import that [`Seeded`] lands without moving anything, so the
//! engine admits its pages and publishes them as computed through the real
//! import path. The import reports that it writes no slot, so the engine
//! zeroes every fresh KV page it admits, the target's and a drafter's alike:
//! a page an earlier request left behind can hold bytes that are not finite,
//! and a drafter attending over them proposes token ids outside the
//! vocabulary.

use std::{
    collections::{HashMap, hash_map::Entry},
    path::Path,
    sync::{Arc, Mutex},
    thread,
    time::Duration,
};

use engine_core::{
    EngineHandle, RequestTracker, Submission, SubmitKind, TextSubmit,
    async_token_stream::AsyncTokenStream,
    disagg::{DisaggCapabilities, Disaggregation, ImportOutcome, KvImport, KvTransferError},
    request::{RequestId, RequestImage},
};
use engine_driver::Engine;
use engine_kv::{ExportSnapshot, GroupPages, ImportTargets, KvTransferConnector, TransferPoll};
use rand::{Rng, SeedableRng, rngs::StdRng};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Bucket {
    Decode { rows: usize, cached: usize },
    Prefill { fed: usize, cached: usize },
}

impl Bucket {
    fn parse(name: &str) -> Result<Self, String> {
        let bad = || format!("bucket {name:?}: want d<rows>x<cached> or p<fed>x<cached>");
        let (kind, shape) = name.split_at_checked(1).ok_or_else(bad)?;
        let (a, b) = shape.split_once('x').ok_or_else(bad)?;
        let (a, cached) = (a.parse().map_err(|_| bad())?, b.parse().map_err(|_| bad())?);
        match kind {
            "d" if a > 0 => Ok(Self::Decode { rows: a, cached }),
            "p" if a > 0 => Ok(Self::Prefill { fed: a, cached }),
            _ => Err(bad()),
        }
    }
}

/// The transfer connector of seeded requests: an import lands on the next
/// poll and writes nothing, so the engine zeroes the fresh KV pages it
/// admits.
#[derive(Default)]
struct Seeded {
    started: Mutex<Vec<RequestId>>,
}

impl KvTransferConnector for Seeded {
    fn capabilities(&self) -> DisaggCapabilities {
        DisaggCapabilities {
            kv_import: true,
            ..DisaggCapabilities::default()
        }
    }

    fn export(
        &self,
        _: RequestId,
        _: &ExportSnapshot,
        _: &[i64],
        _: Option<Duration>,
        _: &[RequestImage],
    ) -> Result<Arc<[u8]>, KvTransferError> {
        Err(KvTransferError::Unsupported)
    }

    fn on_release(&self, _: RequestId) -> bool {
        false
    }

    fn release_export(&self, _: &[u8]) -> bool {
        false
    }

    /// The prompt's last token is computed after the import, as a decode row.
    fn plan_import(
        &self,
        _: RequestId,
        _: &[u8],
        tokens: &[i64],
        _: &[RequestImage],
    ) -> Result<usize, KvTransferError> {
        Ok(tokens.len() - 1)
    }

    fn import_origins(&self, _: RequestId) -> Vec<GroupPages> {
        Vec::new()
    }

    fn start_import(&self, id: RequestId, _: &ImportTargets) -> Result<(), KvTransferError> {
        self.started.lock().expect("seeded").push(id);
        Ok(())
    }

    fn first_written_slot(&self, _: RequestId, _: usize) -> Option<usize> {
        None
    }

    fn abort_import(&self, id: RequestId) {
        self.started.lock().expect("seeded").retain(|&s| s != id);
    }

    fn poll(&self) -> TransferPoll {
        let started = std::mem::take(&mut *self.started.lock().expect("seeded"));
        TransferPoll {
            imports: started
                .into_iter()
                .map(|id| (id, ImportOutcome::Landed))
                .collect(),
            ..TransferPoll::default()
        }
    }

    fn imports_in_flight(&self) -> bool {
        !self.started.lock().expect("seeded").is_empty()
    }

    fn pending(&self) -> bool {
        self.imports_in_flight()
    }
}

/// Runs the buckets of `spec` (comma-separated names) and writes each one's
/// request ids to `out`. A decode request asks for `steps * (1 + drafts)`
/// tokens.
pub(crate) fn run(
    engine: &Engine,
    spec: &str,
    steps: usize,
    drafts: usize,
    recurrent: bool,
    seed: u64,
    out: &Path,
) -> Result<(), String> {
    let buckets = (spec.split(',').filter(|name| !name.is_empty()))
        .map(|name| Bucket::parse(name).map(|bucket| (name, bucket)))
        .collect::<Result<Vec<_>, _>>()?;
    if !engine.attach_kv_transfer(Arc::new(Seeded::default())) {
        return Err("--buckets seeds its prefixes through the unified KV cache".into());
    }
    let rng = &mut StdRng::seed_from_u64(seed);
    let mut order: Vec<usize> = (0..buckets.len()).collect();
    order.sort_by_key(|&i| match buckets[i].1 {
        Bucket::Decode { .. } => (0, 0),
        Bucket::Prefill { cached, .. } => (1, cached),
    });
    let mut prefixes = HashMap::new();
    let mut done = vec![serde_json::Value::Null; buckets.len()];
    for i in order {
        let (name, bucket) = buckets[i];
        let ran = match bucket {
            Bucket::Decode { rows, cached } => {
                let tokens = steps * (1 + drafts);
                let batch: Vec<_> = (0..rows)
                    .map(|_| (fresh(rng, cached + 1), tokens))
                    .collect();
                finish(engine, &batch, cached > 0)
                    .map(|(requests, _)| serde_json::json!({"requests": requests}))
            }
            Bucket::Prefill { fed, cached } => {
                prefill(engine, &mut prefixes, rng, (fed, cached), steps, recurrent)
            }
        };
        // A bucket the engine refuses, such as one the KV pool cannot hold,
        // is recorded and skipped, so the other buckets still get timed.
        let mut doc = ran.unwrap_or_else(|error| {
            tracing::warn!(bucket = name, %error, "bucket refused");
            serde_json::json!({"error": error})
        });
        doc["bucket"] = name.into();
        done[i] = doc;
    }
    let doc = serde_json::json!({"buckets": done});
    std::fs::write(out, doc.to_string()).map_err(|e| format!("{}: {e}", out.display()))
}

/// A prefill bucket's `steps` requests on the prefix of `cached` tokens in
/// `prefixes`, made first when absent. A request that misses part of it,
/// evicted since, gets a new prefix and runs again; a second miss fails the
/// bucket.
fn prefill(
    engine: &Engine,
    prefixes: &mut HashMap<usize, Vec<i64>>,
    rng: &mut StdRng,
    (fed, cached): (usize, usize),
    steps: usize,
    recurrent: bool,
) -> Result<serde_json::Value, String> {
    let mut requests = Vec::with_capacity(steps);
    let mut hits = Vec::with_capacity(steps);
    let mut reseeded = 0;
    for _ in 0..steps {
        let tail = fresh(rng, fed);
        for attempt in 0.. {
            let prefix = match prefixes.entry(cached) {
                Entry::Occupied(known) => known.into_mut(),
                Entry::Vacant(slot) => {
                    let prefix = fresh(rng, cached);
                    if cached > 1 {
                        finish(engine, &[(prefix.clone(), 1)], !recurrent)?;
                    }
                    slot.insert(prefix)
                }
            };
            let prompt = [&prefix[..], &tail].concat();
            let (id, hit) = finish(engine, &[(prompt, 1)], false)?;
            let (id, hit) = (id[0], hit[0]);
            if cached <= 1 || hit == cached {
                requests.push(id);
                hits.push(hit);
                break;
            }
            if attempt > 0 {
                return Err(format!(
                    "bucket request {id}: hit {hit} of its {cached} prefix tokens in the prefix \
                     cache, on a new prefix"
                ));
            }
            tracing::warn!(request = id, hit, cached, "prefix evicted; making it anew");
            prefixes.remove(&cached);
            reseeded += 1;
        }
    }
    Ok(serde_json::json!({"requests": requests, "cached": hits, "reseeded": reseeded}))
}

/// Tokens no earlier prompt holds, as far as random tokens go; the range is
/// the random workload's.
fn fresh(rng: &mut StdRng, n: usize) -> Vec<i64> {
    (0..n).map(|_| rng.gen_range(1..=32_000_i64)).collect()
}

/// Submits each `(prompt, tokens to generate)` at once, ignoring EOS, each
/// [seeded](Seeded) when `seed` is set, and waits for all of them; their
/// request ids and their prefix-cache hits. Fails when a seeded request
/// does not import its prompt but the last token: the engine computes a
/// failed import's prompt locally instead, which would time a prefill. Such
/// a request cancels the others as soon as its local prefill starts, so the
/// run does not wait out prefills it would discard.
fn finish(
    engine: &Engine,
    requests: &[(Vec<i64>, usize)],
    seed: bool,
) -> Result<(Vec<u64>, Vec<usize>), String> {
    let mut streams = Vec::with_capacity(requests.len());
    for (tokens, max_new_tokens) in requests {
        let tracker = Arc::new(RequestTracker::new());
        let stream = engine
            .submit(Submission {
                tokens,
                tracker: Some(Arc::clone(&tracker)),
                kind: SubmitKind::Text(TextSubmit {
                    max_new_tokens: *max_new_tokens,
                    ignore_eos: true,
                    disaggregation: seed.then(|| {
                        Disaggregation::Import(Arc::new(KvImport::new(Arc::from(&b"seed"[..]))))
                    }),
                    ..TextSubmit::default()
                }),
            })
            .map_err(|e| format!("bucket submit: {e}"));
        let stream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                // The run goes on to the next bucket, which must find the
                // engine idle.
                drain(engine, &streams, || false);
                return Err(e);
            }
        };
        streams.push((stream, tracker, tokens.len()));
    }
    // A landed import records its tokens before the request is scheduled,
    // so a started prefill without them is a fallback.
    drain(engine, &streams, || {
        seed && streams.iter().any(|(_, t, _)| {
            t.prefill_wait_time_ms().is_some() && t.imported_prompt_tokens().is_none()
        })
    });
    let mut hits = Vec::with_capacity(streams.len());
    for (stream, tracker, len) in &streams {
        let imported = tracker.imported_prompt_tokens();
        // Before the stream's error, which is the cancel for the requests
        // stopped behind a failed import.
        if seed && imported != Some(len - 1) {
            return Err(format!(
                "bucket request {}: imported {imported:?} of its {len} prompt tokens, not all \
                 but the last",
                stream.id().0
            ));
        }
        if let Some(e) = stream.error() {
            return Err(format!("bucket request {}: {e}", stream.id().0));
        }
        hits.push(tracker.cached_prompt_tokens().unwrap_or(0));
    }
    Ok((streams.iter().map(|(s, _, _)| s.id().0).collect(), hits))
}

/// Waits until every stream is done, emptying all of them on each pass: a
/// stream left unread while another finishes fills its buffer, and the engine
/// ends that request. Once `stop` holds, cancels the streams still running.
fn drain<T>(
    engine: &Engine,
    streams: &[(Arc<AsyncTokenStream>, T, usize)],
    stop: impl Fn() -> bool,
) {
    let mut stopped = false;
    while !streams.iter().all(|(s, _, _)| s.is_done()) {
        for (stream, _, _) in streams {
            while stream.try_pop().is_some() {}
        }
        if !stopped && stop() {
            stopped = true;
            for (stream, _, _) in streams.iter().filter(|(s, _, _)| !s.is_done()) {
                engine.cancel(stream.id());
            }
        }
        thread::sleep(Duration::from_micros(100));
    }
}

fn artifact(model: &Path) -> serde_json::Value {
    std::fs::read(model.join(engine_core::pipeline_artifact::ARTIFACT_FILE))
        .ok()
        .and_then(|bytes| serde_json::from_slice(&bytes).ok())
        .unwrap_or_default()
}

/// The drafts a verify row checks, from the artifact at `model`; 0 without
/// speculative decoding.
pub(crate) fn drafts(model: &Path) -> usize {
    artifact(model)["engine_config"]["speculative"]["num_speculative_tokens"]
        .as_u64()
        .map_or(0, |k| usize::try_from(k).expect("drafts"))
}

/// Whether the artifact at `model` keeps recurrent state.
pub(crate) fn recurrent(model: &Path) -> bool {
    (artifact(model)["kv_cache"]["caches"].as_array())
        .is_some_and(|caches| caches.iter().any(|c| c["kind"] == "recurrent"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bucket_name_is_its_kind_and_shape() {
        assert_eq!(
            Bucket::parse("d8x4096"),
            Ok(Bucket::Decode {
                rows: 8,
                cached: 4096
            })
        );
        assert_eq!(
            Bucket::parse("p512x0"),
            Ok(Bucket::Prefill {
                fed: 512,
                cached: 0
            })
        );
        for bad in ["", "d", "d8", "x8x1", "d0x1", "p8xq"] {
            assert!(Bucket::parse(bad).is_err(), "{bad:?}");
        }
    }
}

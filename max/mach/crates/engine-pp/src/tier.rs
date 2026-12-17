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
//! The PP-only dKV tier wire: what the coordinator asks of each stage's tier.
//!
//! The coordinator's pool plans every lookup, load and save exactly as a
//! complete engine's does (design 3.15, 4.2); a stage only moves its own
//! layers' bytes through its per-leaf dKV tier. Every call rides one opaque
//! `Tier` RPC: the coordinator and its stages share one build, checked by
//! `PROTOCOL_VERSION` at initialization, so the payload is plain JSON of the
//! types here. Ids are the pool's (`LeafId`, `LittleId`, `LoadId`, `SaveId`)
//! as integers, because this crate does not depend on `engine-kv`.
//!
//! [`StageJoin`] is the coordinator's half of "every stage or none": a load or
//! save is terminal only once every stage reported it, and succeeded only if
//! every stage's did.

use std::{
    collections::{BTreeMap, BTreeSet},
    time::Duration,
};

use engine_proto::v1::{
    PipelineIdentity, PipelineWorkerTierRequest, pipeline_worker_client::PipelineWorkerClient,
};
use serde::{Deserialize, Serialize, de::IgnoredAny};
use tonic::transport::Channel;

/// A page key as its two 64-bit halves (high, low): JSON has no `u128`.
pub type WireKey = [u64; 2];

#[must_use]
pub fn key_to_wire(key: u128) -> WireKey {
    #[allow(clippy::cast_possible_truncation, reason = "split into halves")]
    [(key >> 64) as u64, key as u64]
}

#[must_use]
pub fn key_from_wire(key: WireKey) -> u128 {
    (u128::from(key[0]) << 64) | u128::from(key[1])
}

/// One leaf's lookup ask: chain page indices into [`TierCall::Lookup::keys`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireAsk {
    pub leaf: u16,
    pub pages: Vec<u32>,
}

/// One page to load into the little page `dst` of `leaf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireLoadItem {
    pub leaf: u16,
    pub key: WireKey,
    pub page_index: u32,
    pub dst: u32,
}

/// One page to save from the little page `src` of `leaf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireSaveItem {
    pub id: u64,
    pub leaf: u16,
    pub key: WireKey,
    pub page_index: u32,
    pub src: u32,
    /// The key of the request that first published the page, which the
    /// stage's dKV connector reads only under sequence-major striping. Always
    /// present: the coordinator and its stages share one build.
    pub placement_key: u64,
}

/// One leaf's pages of an exported prompt, from `start_position` (a window
/// leaf's first slot a reader at the prompt's end reads) through its end.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WireTable {
    pub leaf: u32,
    pub start_position: u32,
    pub pages: Vec<u32>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TierCall {
    /// Which asked pages this stage's tier holds.
    Lookup {
        keys: Vec<WireKey>,
        asks: Vec<WireAsk>,
    },
    /// Post one load into pinned, unpublished landing pages.
    Load {
        id: u64,
        request: u64,
        items: Vec<WireLoadItem>,
    },
    /// Post saves of committed pages. The stage serves it on its execution
    /// thread once every step that wrote the pages has finished on the
    /// device.
    Save {
        items: Vec<WireSaveItem>,
        /// Requests whose commits staged these saves: the stage waits for
        /// their latest steps, not for the whole device.
        #[serde(default)]
        requests: Vec<u64>,
    },
    /// Loads and saves that reached a terminal state since the last poll.
    Poll,
    /// Refresh dKV recency for a released request's pages: per leaf, its
    /// keys root first (`TouchItem`). Nothing is reported back.
    Touch {
        request: u64,
        leaves: Vec<(u16, Vec<WireKey>)>,
    },
    /// Mint this stage's fragment of a disaggregation export (PP-only
    /// `--disagg-export`): a handle over the request's pages, which the
    /// coordinator keeps assigned until the stage reports them released.
    Export {
        request: u64,
        tokens: Vec<i64>,
        tables: Vec<WireTable>,
        reservation: Vec<u8>,
        lease_ms: u64,
        /// The request's images bound to its KV (`media_digest`), which the
        /// decoder checks against its own; empty for a text request.
        #[serde(default)]
        media_digest: Vec<u8>,
    },
    /// Release published handles (`releases`) or never-published ones
    /// (`unpublished`), then report the requests whose exports settled.
    PollExports {
        releases: Vec<Vec<u8>>,
        unpublished: Vec<Vec<u8>>,
    },
}

/// A load or save reached a terminal state on one stage (or, from
/// [`StageJoin`], on every stage).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierDone {
    pub load: bool,
    pub id: u64,
    pub ok: bool,
    /// A failed load's per-leaf landed runs (`TierCompletion::Load`), empty
    /// otherwise. A failed stage that lists no leaf landed nothing.
    #[serde(default)]
    pub landed: Vec<(u16, u32)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum TierReply {
    /// Per chain page, a bit per leaf the tier holds (`TierPresence::masks`).
    Presence {
        masks: Vec<u64>,
    },
    /// The load or save was posted (or refused; a refusal is reported by the
    /// next poll as a failure).
    Accepted,
    Completions {
        done: Vec<TierDone>,
    },
    /// This stage's export fragment.
    Exported {
        handle: Vec<u8>,
    },
    /// Requests whose export no reader can still read on this stage.
    Released {
        requests: Vec<u64>,
    },
}

/// [`TierCall`]'s variants with their bodies skipped, to route a call without
/// building it.
#[derive(Deserialize)]
enum CallKind {
    Lookup(IgnoredAny),
    Load(IgnoredAny),
    Save(IgnoredAny),
    Poll,
    Touch(IgnoredAny),
    Export(IgnoredAny),
    PollExports(IgnoredAny),
}

/// Whether an encoded call moves no bytes to or from device memory (a
/// lookup, a poll, a touch, an export release poll), so a stage may serve it
/// beside its plans rather than between them. An undecodable call is not.
#[must_use]
pub fn off_device(payload: &[u8]) -> bool {
    matches!(
        serde_json::from_slice::<CallKind>(payload),
        Ok(CallKind::Lookup(_) | CallKind::Poll | CallKind::Touch(_) | CallKind::PollExports(_))
    )
}

/// # Errors
/// The call cannot be encoded.
pub fn encode<T: Serialize>(value: &T) -> Result<Vec<u8>, String> {
    serde_json::to_vec(value).map_err(|e| e.to_string())
}

/// # Errors
/// The bytes are not a `T`.
pub fn decode<T: for<'de> Deserialize<'de>>(bytes: &[u8]) -> Result<T, String> {
    serde_json::from_slice(bytes).map_err(|e| format!("bad PP tier payload: {e}"))
}

/// Joins per-stage completions: a transfer is terminal once every stage
/// reported it, and it succeeded only if every stage's did. A failed load
/// keeps, per leaf, the shortest run any failed stage landed.
#[derive(Debug)]
pub struct StageJoin {
    stages: usize,
    /// (load?, id) -> the reports so far.
    pending: BTreeMap<(bool, u64), Reports>,
}

/// One transfer's per-stage reports so far.
#[derive(Debug)]
struct Reports {
    seen: BTreeSet<usize>,
    ok: bool,
    /// Per leaf, the shortest run a failed stage landed; a stage that
    /// succeeded landed all of it. A failed stage lists every leaf of the
    /// load, since every stage holds every cacheable leaf (the one leaf some
    /// stages lack, the `DSpark` draft's, is uncached).
    landed: BTreeMap<u16, u32>,
    /// A failed stage listed no leaf, so it landed nothing it holds.
    landed_none: bool,
}

impl StageJoin {
    #[must_use]
    pub fn new(stages: usize) -> Self {
        Self {
            stages,
            pending: BTreeMap::new(),
        }
    }

    /// Track a transfer posted to every stage.
    pub fn expect(&mut self, load: bool, id: u64) {
        self.pending.entry((load, id)).or_insert_with(|| Reports {
            seen: BTreeSet::new(),
            ok: true,
            landed: BTreeMap::new(),
            landed_none: false,
        });
    }

    /// Whether [`Self::report`] takes `stage`'s report of `done`: one for a
    /// tracked transfer, from a stage it has not heard from yet.
    #[must_use]
    pub fn accepts(&self, stage: usize, done: &TierDone) -> bool {
        stage < self.stages
            && self
                .pending
                .get(&(done.load, done.id))
                .is_some_and(|r| !r.seen.contains(&stage))
    }

    /// `stage` reported `done`; the joint completion once every stage has. A
    /// report [`Self::accepts`] refuses is ignored.
    pub fn report(&mut self, stage: usize, done: TierDone) -> Option<TierDone> {
        if !self.accepts(stage, &done) {
            return None;
        }
        let key = (done.load, done.id);
        let r = self.pending.get_mut(&key).expect("accepted");
        r.seen.insert(stage);
        r.ok &= done.ok;
        if !done.ok {
            r.landed_none |= done.landed.is_empty();
            for (leaf, n) in done.landed {
                r.landed
                    .entry(leaf)
                    .and_modify(|m| *m = (*m).min(n))
                    .or_insert(n);
            }
        }
        if r.seen.len() < self.stages {
            return None;
        }
        let r = self.pending.remove(&key).expect("tracked transfer");
        let landed = if r.ok || r.landed_none {
            Vec::new()
        } else {
            r.landed.into_iter().collect()
        };
        Some(TierDone {
            load: done.load,
            id: done.id,
            ok: r.ok,
            landed,
        })
    }

    /// Transfers some stage has not reported yet.
    #[must_use]
    pub fn in_flight(&self) -> usize {
        self.pending.len()
    }

    /// Loads some stage has not reported yet.
    #[must_use]
    pub fn loads_in_flight(&self) -> usize {
        self.pending.keys().filter(|(load, _)| *load).count()
    }
}

/// The coordinator's tier connections, one per stage. Cheap to clone into
/// tasks: tonic clients share their channel.
#[derive(Clone)]
pub struct TierClient {
    pub(crate) clients: Vec<PipelineWorkerClient<Channel>>,
    pub(crate) identity: PipelineIdentity,
}

impl TierClient {
    #[must_use]
    pub fn stages(&self) -> usize {
        self.clients.len()
    }

    /// Sends `call` to every stage at once; one result per stage, in stage
    /// order. A stage that does not answer within `timeout` is an error.
    pub async fn call_all(
        &self,
        call: &TierCall,
        timeout: Duration,
    ) -> Vec<Result<TierReply, String>> {
        let payload = match encode(call) {
            Ok(payload) => payload,
            Err(error) => return vec![Err(error); self.clients.len()],
        };
        let calls = self.clients.iter().cloned().map(|mut client| {
            let request = PipelineWorkerTierRequest {
                identity: Some(self.identity.clone()),
                payload: payload.clone(),
            };
            async move {
                let response = tokio::time::timeout(timeout, client.tier(request))
                    .await
                    .map_err(|_| format!("PP tier call timed out after {timeout:?}"))?
                    .map_err(|e| e.to_string())?;
                decode::<TierReply>(&response.into_inner().payload)
            }
        });
        let mut set = tokio::task::JoinSet::new();
        for (stage, call) in calls.enumerate() {
            set.spawn(async move { (stage, call.await) });
        }
        let mut out = vec![Err("PP tier call did not run".to_string()); self.clients.len()];
        while let Some(joined) = set.join_next().await {
            if let Ok((stage, result)) = joined {
                out[stage] = result;
            }
        }
        out
    }

    /// Sends `calls[s]` to stage `s`, all at once; one result per stage.
    pub async fn call_each(
        &self,
        calls: Vec<TierCall>,
        timeout: Duration,
    ) -> Vec<Result<TierReply, String>> {
        let mut set = tokio::task::JoinSet::new();
        for (stage, (call, mut client)) in calls
            .into_iter()
            .zip(self.clients.iter().cloned())
            .enumerate()
        {
            let identity = self.identity.clone();
            set.spawn(async move {
                let result = async {
                    let request = PipelineWorkerTierRequest {
                        identity: Some(identity),
                        payload: encode(&call)?,
                    };
                    let response = tokio::time::timeout(timeout, client.tier(request))
                        .await
                        .map_err(|_| format!("PP tier call timed out after {timeout:?}"))?
                        .map_err(|e| e.to_string())?;
                    decode::<TierReply>(&response.into_inner().payload)
                }
                .await;
                (stage, result)
            });
        }
        let mut out = vec![Err("PP tier call did not run".to_string()); self.clients.len()];
        while let Some(joined) = set.join_next().await {
            if let Ok((stage, result)) = joined {
                out[stage] = result;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_round_trip_through_their_halves() {
        for key in [0, 1, u128::from(u64::MAX), u128::MAX, 0xdead_beef << 70] {
            assert_eq!(key_from_wire(key_to_wire(key)), key);
        }
    }

    #[test]
    fn only_calls_that_move_no_device_bytes_are_off_device() {
        let routes = |call: &TierCall| off_device(&encode(call).unwrap());
        assert!(routes(&TierCall::Lookup {
            keys: vec![key_to_wire(1)],
            asks: vec![WireAsk {
                leaf: 0,
                pages: vec![0],
            }],
        }));
        assert!(routes(&TierCall::Poll));
        assert!(routes(&TierCall::Touch {
            request: 1,
            leaves: vec![(0, vec![key_to_wire(1)])],
        }));
        assert!(routes(&TierCall::PollExports {
            releases: vec![vec![1]],
            unpublished: Vec::new(),
        }));
        assert!(!routes(&TierCall::Load {
            id: 1,
            request: 1,
            items: Vec::new(),
        }));
        assert!(!routes(&TierCall::Save {
            items: Vec::new(),
            requests: Vec::new(),
        }));
        assert!(!routes(&TierCall::Export {
            request: 1,
            tokens: Vec::new(),
            tables: Vec::new(),
            reservation: Vec::new(),
            lease_ms: 0,
            media_digest: Vec::new(),
        }));
        assert!(!off_device(b"not json"));
    }

    #[test]
    fn calls_and_replies_round_trip() {
        let call = TierCall::Load {
            id: 3,
            request: 9,
            items: vec![WireLoadItem {
                leaf: 1,
                key: key_to_wire(u128::MAX - 5),
                page_index: 2,
                dst: 17,
            }],
        };
        assert_eq!(decode::<TierCall>(&encode(&call).unwrap()).unwrap(), call);
        let reply = TierReply::Presence {
            masks: vec![0b11, 0, u64::MAX],
        };
        assert_eq!(
            decode::<TierReply>(&encode(&reply).unwrap()).unwrap(),
            reply
        );
        assert!(decode::<TierCall>(b"not json").is_err());
    }

    /// A save keeps its placement key on the wire. A save without one is a
    /// coordinator from another build, which `PROTOCOL_VERSION` refuses
    /// before any call, so the payload does not decode.
    #[test]
    fn a_save_round_trips_its_placement_key() {
        let item = WireSaveItem {
            id: 4,
            leaf: 1,
            key: key_to_wire(9),
            page_index: 2,
            src: 6,
            placement_key: 77,
        };
        let call = TierCall::Save {
            items: vec![item],
            requests: vec![3],
        };
        assert_eq!(decode::<TierCall>(&encode(&call).unwrap()).unwrap(), call);
        let old = br#"{"Save":{"items":[{"id":4,"leaf":1,"key":[0,9],"page_index":2,"src":6}],"requests":[3]}}"#;
        assert!(decode::<TierCall>(old).is_err());
    }

    #[test]
    fn a_transfer_completes_once_every_stage_reports_and_fails_if_any_did() {
        let mut join = StageJoin::new(2);
        join.expect(true, 1);
        join.expect(false, 1);
        let done = |load, ok| TierDone {
            load,
            id: 1,
            ok,
            landed: Vec::new(),
        };
        assert_eq!(join.report(0, done(true, true)), None);
        // A stage's repeat does not stand in for the other stage.
        assert_eq!(join.report(0, done(true, true)), None);
        assert_eq!(join.report(1, done(true, true)), Some(done(true, true)));
        assert_eq!(join.report(1, done(false, false)), None);
        assert_eq!(join.report(0, done(false, true)), Some(done(false, false)));
        assert_eq!(join.in_flight(), 0);
        // Untracked transfers and unknown stages are ignored.
        assert_eq!(join.report(0, done(true, true)), None);
        join.expect(true, 2);
        assert_eq!(
            join.report(
                5,
                TierDone {
                    load: true,
                    id: 2,
                    ok: true,
                    landed: Vec::new(),
                }
            ),
            None
        );
        assert_eq!(join.in_flight(), 1);
    }

    /// `accepts` answers for exactly the reports `report` would take, so a
    /// caller counting per-stage reports agrees with the join.
    #[test]
    fn accepts_matches_what_report_takes() {
        let mut join = StageJoin::new(2);
        join.expect(true, 1);
        let done = |load| TierDone {
            load,
            id: 1,
            ok: true,
            landed: Vec::new(),
        };
        assert!(!join.accepts(0, &done(false)), "a save with the load's id");
        assert!(!join.accepts(2, &done(true)), "a stage past the last");
        assert!(join.accepts(0, &done(true)));
        assert_eq!(join.report(0, done(true)), None);
        assert!(!join.accepts(0, &done(true)), "a stage's repeat");
        assert!(join.accepts(1, &done(true)));
        assert_eq!(join.report(1, done(true)), Some(done(true)));
        assert!(!join.accepts(1, &done(true)), "a transfer already joined");
    }

    fn load_done(ok: bool, landed: &[(u16, u32)]) -> TierDone {
        TierDone {
            load: true,
            id: 1,
            ok,
            landed: landed.to_vec(),
        }
    }

    /// A failed load keeps, per leaf, the shortest run any failed stage
    /// landed; a stage that succeeded landed all of it.
    #[test]
    fn a_failed_load_joins_the_shortest_landed_run_of_each_leaf() {
        let mut join = StageJoin::new(3);
        join.expect(true, 1);
        assert_eq!(join.report(0, load_done(true, &[])), None);
        assert_eq!(join.report(1, load_done(false, &[(0, 4), (1, 2)])), None);
        assert_eq!(
            join.report(2, load_done(false, &[(0, 3)])),
            Some(load_done(false, &[(0, 3), (1, 2)]))
        );
    }

    /// The shortest run wins whichever stage reports first.
    #[test]
    fn the_shortest_run_wins_in_either_report_order() {
        let mut join = StageJoin::new(2);
        join.expect(true, 1);
        assert_eq!(join.report(0, load_done(false, &[(0, 3), (1, 2)])), None);
        assert_eq!(
            join.report(1, load_done(false, &[(0, 4), (1, 1)])),
            Some(load_done(false, &[(0, 3), (1, 1)]))
        );
    }

    /// A failed stage that lists no leaf landed nothing it holds, which no
    /// per-leaf minimum can say: the joint keeps nothing.
    #[test]
    fn a_failed_stage_that_lists_no_leaf_keeps_nothing() {
        let mut join = StageJoin::new(2);
        join.expect(true, 1);
        assert_eq!(join.report(0, load_done(false, &[(0, 4)])), None);
        assert_eq!(
            join.report(1, load_done(false, &[])),
            Some(load_done(false, &[]))
        );
    }

    #[test]
    fn a_load_every_stage_landed_reports_no_runs() {
        let mut join = StageJoin::new(2);
        join.expect(true, 1);
        assert_eq!(join.report(0, load_done(true, &[])), None);
        assert_eq!(
            join.report(1, load_done(true, &[])),
            Some(load_done(true, &[]))
        );
    }

    /// The landed runs ride the wire, and a completion without them decodes
    /// as one that lists none.
    #[test]
    fn landed_runs_round_trip_and_default_to_none() {
        let done = load_done(false, &[(0, 3), (1, 0)]);
        assert_eq!(decode::<TierDone>(&encode(&done).unwrap()).unwrap(), done);
        assert_eq!(
            decode::<TierDone>(br#"{"load":true,"id":1,"ok":false}"#).unwrap(),
            load_done(false, &[])
        );
    }
}

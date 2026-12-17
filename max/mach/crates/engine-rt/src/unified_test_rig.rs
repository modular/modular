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
//! The unified test rig: a [`UnifiedKv`] on the fake bridge plus the three
//! things every executor and input-map test does with it. Seat fake requests
//! (`admit` + `grow`), build the manager's step inputs for hand-described rows
//! (`build_step_for`), and attach those steps and the leaf bindings to a
//! hand-built [`ReadyBatch`]. A test then asserts on the inputs wired from that
//! batch, without a model, a scheduler or a GPU.

#![allow(
    dead_code,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]

use std::collections::HashSet;

use engine_core::{
    BatchRow, BatchView, Config, KvAdmit, KvStepInputs, ModelHandle, ModelParams, ReadyBatch,
    RequestId, StepPhase, ready_batch::SequenceInfo, test_util::FakeBridge,
};
use smallvec::SmallVec;

use crate::{
    kv_leaves::{
        UnifiedKv,
        test_models::{Shape, unified, unified_for},
    },
    spec_runtime::SpecOverlapHelpers,
};

/// Returns the row counts and cache lengths warmup claims.
pub(crate) fn planned_targets(
    adapter: &dyn crate::spec_runtime::RuntimeSpecStepExecutor,
    max_batch: usize,
    sm_count: usize,
    k: usize,
    max_cache_len: usize,
) -> Option<Vec<(usize, usize)>> {
    let plan = adapter.boot_capture_plan(&crate::spec_capture::CaptureCtx {
        max_batch,
        sm_count,
        k,
        max_cache_len,
    })?;
    Some(crate::spec_capture::boot_targets(&plan))
}

/// Every spec overlap helper served by one sentinel model, in-place feed included.
pub(crate) fn overlap_helpers(helper: &ModelHandle) -> SpecOverlapHelpers<'_> {
    SpecOverlapHelpers {
        update_cache_lengths: helper,
        realize_spec_tokens: helper,
        realize_drafts: helper,
        spec_realize_inplace: Some(helper),
    }
}

/// Pool bytes the rigs default to: more than any fixture needs.
pub(crate) const POOL: u64 = 256 << 20;

/// One row of a hand-built batch.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Row {
    pub id: u64,
    /// Tokens already resident before the forward.
    pub cache: usize,
    /// Query tokens the forward processes.
    pub query: usize,
    pub phase: StepPhase,
    /// A speculative verify row: the accepted length is not known at stamp.
    pub speculative: bool,
    /// The DP replica pool the request lives in.
    pub replica: u32,
}

impl Row {
    /// A one-token decode of request `id` with `cache` tokens resident.
    pub(crate) fn decode(id: u64, cache: usize) -> Self {
        Self {
            id,
            cache,
            query: 1,
            phase: StepPhase::Decode,
            speculative: false,
            replica: 0,
        }
    }

    /// A prefill chunk of `query` tokens after `cache` resident ones.
    pub(crate) fn prefill(id: u64, cache: usize, query: usize) -> Self {
        Self {
            phase: StepPhase::Prefill,
            query,
            ..Self::decode(id, cache)
        }
    }

    /// A speculative verify of `query` tokens (`k + 1`).
    pub(crate) fn verify(id: u64, cache: usize, query: usize) -> Self {
        Self {
            query,
            speculative: true,
            ..Self::decode(id, cache)
        }
    }

    /// The same row with `query` query tokens.
    pub(crate) fn queries(self, query: usize) -> Self {
        Self { query, ..self }
    }

    pub(crate) fn on(self, replica: u32) -> Self {
        Self { replica, ..self }
    }
}

/// The unique prompt of request `id`, so no two requests share a prefix.
pub(crate) fn tokens_of(id: u64, len: usize) -> Vec<u32> {
    (0..len as u32).map(|i| i + 10_000 * id as u32).collect()
}

/// A unified cache over the fake bridge, with its seated requests and forward
/// counter.
pub(crate) struct Rig {
    pub kv: UnifiedKv,
    pub rt: FakeBridge,
    forward: u64,
    seated: HashSet<u64>,
    /// Tokens every row is grown beyond `cache + query` (a verify's headroom).
    pub headroom: usize,
}

impl Rig {
    /// A rig over [`crate::kv_leaves::test_models::model`] of `shape`.
    pub(crate) fn of_shape(shape: Shape) -> Self {
        let (kv, rt) = unified(shape, POOL);
        Self::over(kv, rt)
    }

    /// A rig over any run on a bridge the test already configured (declared
    /// input sizes and the like).
    pub(crate) fn of_on(
        config: &Config,
        model: &ModelParams,
        pool_bytes: u64,
        rt: FakeBridge,
    ) -> Self {
        Self::with_sm_count(config, model, pool_bytes, rt, FakeBridge::SM_COUNT)
    }

    pub(crate) fn with_sm_count(
        config: &Config,
        model: &ModelParams,
        pool_bytes: u64,
        mut rt: FakeBridge,
        sm_count: usize,
    ) -> Self {
        let cache = engine_kv::UnifiedKvCache::new(config, model, pool_bytes, sm_count)
            .expect("the fixture plans");
        cache.allocate(&mut rt).expect("the fake arena allocates");
        Self::over(UnifiedKv::new(cache), rt)
    }

    /// A rig over any run, with `pool_bytes` of pool.
    pub(crate) fn of(config: &Config, model: &ModelParams, pool_bytes: u64) -> Self {
        let (kv, rt) = unified_for(config, model, pool_bytes);
        Self::over(kv, rt)
    }

    pub(crate) fn over(kv: UnifiedKv, rt: FakeBridge) -> Self {
        Self {
            kv,
            rt,
            forward: 0,
            seated: HashSet::new(),
            headroom: 0,
        }
    }

    /// Admit request `id` once, with `len` prompt tokens resident, on
    /// `replica`.
    pub(crate) fn seat_on(&mut self, id: u64, len: usize, replica: u32) {
        if !self.seated.insert(id) {
            return;
        }
        let toks = tokens_of(id, len.max(1));
        self.kv
            .cache()
            .admit(&KvAdmit {
                id: RequestId(id),
                tokens: &toks,
                media: &[],
                through: toks.len() as u32,
                replica,
                tier: None,
                hint: None,
            })
            .unwrap_or_else(|e| panic!("admit {id}: {e:?}"));
    }

    /// Seat every row's request (once) and grow it over `cache + query`.
    pub(crate) fn seat(&mut self, rows: &[Row]) {
        for r in rows {
            let need = r.cache + r.query + self.headroom;
            self.seat_on(r.id, need, r.replica);
            self.kv
                .cache()
                .grow(RequestId(r.id), need as u32, 0)
                .unwrap_or_else(|e| panic!("grow {}: {e:?}", r.id));
        }
    }

    fn batch_rows(rows: &[Row]) -> Vec<BatchRow> {
        rows.iter()
            .map(|r| BatchRow {
                id: RequestId(r.id),
                cache_len: r.cache as u32,
                query_len: r.query as u32,
                phase: r.phase,
                speculative: r.speculative,
                discarded_tail: 0,
            })
            .collect()
    }

    /// The manager's step inputs for `rows` (all on `replica`), padded to
    /// `pad_to` rows. Seats the requests first.
    pub(crate) fn step_for(&mut self, replica: u32, rows: &[Row], pad_to: usize) -> KvStepInputs {
        self.seat(rows);
        self.forward += 1;
        self.kv.cache().build_step_for(
            replica,
            &BatchView {
                forward: self.forward,
                rows: &Self::batch_rows(rows),
                pad_to,
                decode_width: 1,
            },
        )
    }

    /// [`Self::step_for`] on replica 0.
    pub(crate) fn step(&mut self, rows: &[Row], pad_to: usize) -> KvStepInputs {
        self.step_for(0, rows, pad_to)
    }

    /// A batch of `rows` with its KV step attached, padded to `pad_to` KV rows
    /// (the batch itself carries only the real rows). Tokens are `10 + row`
    /// per query token; the test overwrites `tokens` when it needs others.
    pub(crate) fn batch_padded(&mut self, rows: &[Row], pad_to: usize) -> ReadyBatch {
        let step = self.step(rows, pad_to);
        let mut b = Self::shell(rows);
        b.attach_kv_steps([step], self.kv.bindings());
        b
    }

    /// [`Self::batch_padded`] with no padding.
    pub(crate) fn batch(&mut self, rows: &[Row]) -> ReadyBatch {
        self.batch_padded(rows, rows.len())
    }

    /// A data-parallel batch: `per_replica[r]` are the rows of replica `r`,
    /// concatenated in replica order, one step per replica.
    pub(crate) fn batch_dp(&mut self, per_replica: &[&[Row]]) -> ReadyBatch {
        let steps: Vec<KvStepInputs> = per_replica
            .iter()
            .enumerate()
            .map(|(r, rows)| self.step_for(r as u32, rows, rows.len()))
            .collect();
        let all: Vec<Row> = per_replica.iter().flat_map(|r| r.iter().copied()).collect();
        let mut b = Self::shell(&all);
        let mut at = 0usize;
        b.data_parallel_splits.push(0);
        for r in per_replica {
            at += r.len();
            b.data_parallel_splits.push(at);
        }
        b.attach_kv_steps(steps, self.kv.bindings());
        b
    }

    /// The batch around `rows`, without KV inputs.
    pub(crate) fn shell(rows: &[Row]) -> ReadyBatch {
        let mut b = ReadyBatch::default();
        let mut offset = 0u32;
        b.row_offsets.push(0);
        for (i, r) in rows.iter().enumerate() {
            let toks: SmallVec<[i64; 8]> = (0..r.query).map(|j| 10 + (i + j) as i64).collect();
            b.tokens.extend(toks.iter().copied());
            b.sequences.push(SequenceInfo {
                id: RequestId(r.id),
                active_tokens: toks,
                cached_token_count: r.cache,
                is_prefilling: r.phase == StepPhase::Prefill,
                ..SequenceInfo::default()
            });
            offset += r.query as u32;
            b.row_offsets.push(offset);
        }
        b
    }
}

/// An image whose placeholder tokens sit at `indices` of its prompt.
pub(crate) fn test_image(indices: std::ops::Range<i32>) -> engine_core::RequestImage {
    engine_core::RequestImage {
        content_key: i64::from(indices.start),
        num_tokens: u32::try_from(indices.len()).unwrap(),
        image_token_indices: indices.collect(),
        source: engine_core::EmbeddingSource::HostBytes(std::sync::Arc::from(
            Vec::new().into_boxed_slice(),
        )),
        grid: engine_core::request::MediaGrid::Unknown,
        positions: None,
    }
}

/// The proposal width the scripted confidence outputs carry.
fn confidence_width() -> usize {
    5
}

/// Scripts one confidence output for `b` rows from a value maker over
/// flattened positions, at the export's proposal width.
pub(crate) fn script_confidence_values(
    rt: &mut FakeBridge,
    name: &str,
    id: u32,
    b: usize,
    value: impl Fn(usize) -> f32,
) {
    let width = confidence_width();
    let values = (0..b * width).map(value).collect::<Vec<_>>();
    let data = values
        .iter()
        .flat_map(|v| v.to_ne_bytes())
        .collect::<Vec<_>>();
    rt.set_map_lookup(name, id);
    rt.set_tensor_meta(
        id,
        engine_core::test_util::FakeTensorMeta {
            dtype: engine_core::Dtype::Float32,
            num_elements: values.len(),
            data,
        },
    );
    rt.set_tensor_shape(
        id,
        vec![
            i64::try_from(b).expect("batch fits i64"),
            i64::try_from(width).expect("proposal width fits i64"),
        ],
    );
}

/// Scripts the scores for `b` rows: every value in row `r` is `r` itself,
/// so a readback's row order is readable from the values that survive it.
pub(crate) fn script_confidence_output(rt: &mut FakeBridge, name: &str, id: u32, b: usize) {
    let width = confidence_width();
    script_confidence_values(rt, name, id, b, |i| {
        f32::from(u16::try_from(i / width).expect("row index fits u16"))
    });
}

/// One recorded `HtoD` copy: the bridge call kind, the byte count, and the
/// destination root's allocation name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct RecordedCopy {
    pub kind: &'static str,
    pub bytes: usize,
    pub destination: String,
}

/// Every `HtoD` copy `rt` recorded, in issue order: the range copies the
/// stagers and the readback issued, then any whole-tensor uploads.
pub(crate) fn htod_copies(rt: &FakeBridge) -> Vec<RecordedCopy> {
    let names: std::collections::HashMap<u32, String> = rt
        .alloc_calls()
        .into_iter()
        .map(|call| (call.id, call.name))
        .collect();
    let name_of = |id: Option<u32>| match id {
        Some(id) => names
            .get(&id)
            .cloned()
            .unwrap_or_else(|| format!("unknown:{id}")),
        None => "null".to_owned(),
    };
    let mut out: Vec<_> = rt
        .range_copy_calls()
        .into_iter()
        .map(|call| RecordedCopy {
            kind: if call.from_pad { "pad" } else { "pageable" },
            bytes: call.byte_len,
            destination: name_of(call.root_id),
        })
        .collect();
    out.extend(
        rt.upload_to_gpu_calls()
            .into_iter()
            .map(|call| RecordedCopy {
                kind: "upload",
                bytes: call.src.len(),
                destination: format!("upload:{}", call.shape.first().map_or(0, |&d| d)),
            }),
    );
    out
}

/// The `key` array of a JSON recording of [`htod_copies`], each entry
/// `[kind, bytes, destination]`.
pub(crate) fn recorded_htod_copies(json: &str, key: &str) -> Vec<RecordedCopy> {
    let recorded: serde_json::Value = serde_json::from_str(json).unwrap();
    recorded[key]
        .as_array()
        .expect("the recording holds an array")
        .iter()
        .map(|entry| RecordedCopy {
            kind: match entry[0].as_str().expect("kind") {
                "pad" => "pad",
                "pageable" => "pageable",
                _ => "upload",
            },
            bytes: usize::try_from(entry[1].as_u64().expect("bytes")).expect("bytes fit usize"),
            destination: entry[2].as_str().expect("destination").to_owned(),
        })
        .collect()
}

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
//! Reads the EPLB expert-load tallies back once per stat interval.
//!
//! The copy is enqueued on each device's stream right after a forward, into
//! pinned host memory, behind a fence per device; a later step hands the
//! bytes to the [`LoadCollector`] once every fence is done. The step thread
//! never waits on the device for it. A bridge without pinned memory falls
//! back to a blocking read, once per interval.

use engine_core::{
    DeviceFence, FenceState, HostPadToken, RuntimeBridge, TensorHandle,
    eplb::{BatchMix, ExpertLoadShape, LoadCollector, LoadReading},
};
use tracing::warn;

struct InFlight {
    fences: Vec<Box<dyn DeviceFence>>,
    mix: BatchMix,
}

pub(crate) struct ExpertLoadSampler {
    every: u64,
    steps: u64,
    bytes: usize,
    /// Batches run since the last reading was taken.
    mix: BatchMix,
    pads: Vec<HostPadToken>,
    in_flight: Option<InFlight>,
    blocking: bool,
    collector: LoadCollector,
}

impl ExpertLoadSampler {
    pub(crate) fn new(every: u32, shape: ExpertLoadShape, collector: LoadCollector) -> Self {
        Self {
            every: u64::from(every.max(1)),
            steps: 0,
            bytes: usize::try_from(shape.bytes()).expect("a tally fits in memory"),
            mix: BatchMix::default(),
            pads: Vec::new(),
            in_flight: None,
            blocking: false,
            collector,
        }
    }

    /// Call once per serving forward, after it is enqueued. The first forward
    /// takes the baseline, which absorbs everything counted before serving.
    pub(crate) fn after_forward(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tallies: &[TensorHandle],
        mix: BatchMix,
    ) {
        self.collect();
        self.absorb(mix);
        self.steps += 1;
        if !(self.steps - 1).is_multiple_of(self.every) {
            return;
        }
        if self.in_flight.is_some() {
            // An interval's worth of steps later the copy is long done unless
            // the device failed; this interval joins the next one's row.
            return;
        }
        let mix = std::mem::take(&mut self.mix);
        if !self.blocking && self.enqueue(rt, tallies, mix) {
            return;
        }
        let gpus = tallies.iter().map(|t| read_blocking(rt, t)).collect();
        if let Some(mix) = self.collector.submit(LoadReading { gpus, mix }) {
            self.absorb(mix);
        }
    }

    /// Adds tokens to the mix the next reading carries. A reading that never
    /// reaches the window gives its mix back here: the device totals are
    /// cumulative, so the next reading's counts cover its steps too.
    fn absorb(&mut self, mix: BatchMix) {
        self.mix.prefill_tokens += mix.prefill_tokens;
        self.mix.decode_tokens += mix.decode_tokens;
        self.mix.draft_tokens += mix.draft_tokens;
        self.mix.padding_tokens += mix.padding_tokens;
    }

    /// Hands a finished copy to the collector.
    fn collect(&mut self) {
        let Some(flight) = &mut self.in_flight else {
            return;
        };
        let states: Vec<FenceState> = flight.fences.iter_mut().map(|f| f.poll()).collect();
        if states.contains(&FenceState::Failed) {
            engine_telemetry::metrics::record_eplb_reading_dropped("device");
            warn!("EPLB expert-load copy failed on the device; reading dropped");
            let flight = self.in_flight.take().expect("checked above");
            self.absorb(flight.mix);
            return;
        }
        if states.iter().any(|s| *s != FenceState::Done) {
            return;
        }
        let flight = self.in_flight.take().expect("checked above");
        let gpus = self
            .pads
            .iter()
            .map(|pad| decode(&pad.bytes()[..self.bytes]))
            .collect();
        if let Some(mix) = self.collector.submit(LoadReading {
            gpus,
            mix: flight.mix,
        }) {
            self.absorb(mix);
        }
    }

    fn enqueue(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        tallies: &[TensorHandle],
        mix: BatchMix,
    ) -> bool {
        if self.pads.is_empty() {
            let pads: Option<Vec<_>> = (0..tallies.len())
                .map(|d| rt.alloc_host_pad(self.bytes, d))
                .collect();
            let Some(pads) = pads else {
                return self.fall_back("no pinned host memory");
            };
            self.pads = pads;
        }
        for (tally, pad) in tallies.iter().zip(&self.pads) {
            if !rt.copy_tensor_to_host_pad_async(tally, pad) {
                return self.fall_back("no async device-to-host copy");
            }
        }
        let fences = (0..tallies.len()).map(|d| rt.record_fence(d)).collect();
        self.in_flight = Some(InFlight { fences, mix });
        true
    }

    fn fall_back(&mut self, why: &str) -> bool {
        warn!(
            every = self.every,
            "EPLB: {why}; reading the expert-load tally back blocking once per stat interval"
        );
        self.blocking = true;
        false
    }
}

impl Drop for ExpertLoadSampler {
    /// Keeps a copy that already landed; never waits on the device, which may
    /// be what is shutting down.
    fn drop(&mut self) {
        self.collect();
    }
}

fn read_blocking(rt: &mut dyn RuntimeBridge, tally: &TensorHandle) -> Vec<u64> {
    let host = rt.copy_tensor_to_host(tally);
    host_u64s(rt, &host)
}

/// The values of a host tensor of uint64 elements.
pub(crate) fn host_u64s(rt: &dyn RuntimeBridge, host: &TensorHandle) -> Vec<u64> {
    let n = rt.tensor_num_elements(host);
    // SAFETY: `host` is a live host tensor of `n` uint64 elements, read
    // before the next bridge call. Byte-wise read: the C-side host buffer
    // carries no alignment guarantee.
    let bytes = unsafe { std::slice::from_raw_parts(rt.tensor_data(host), n * 8) };
    decode(bytes)
}

fn decode(bytes: &[u8]) -> Vec<u64> {
    bytes
        .as_chunks::<8>()
        .0
        .iter()
        .copied()
        .map(u64::from_le_bytes)
        .collect()
}

#[cfg(test)]
mod tests {
    use std::path::{Path, PathBuf};

    use engine_core::{
        Dtype, TensorHandle,
        eplb::{EplbSpec, LoadWindow, RuntimeConfig, StatsFile},
        test_util::{FakeBridge, FakeTensorMeta},
    };

    use super::*;

    const SHAPE: ExpertLoadShape = ExpertLoadShape {
        rows: 3,
        slots_per_gpu: 2,
    };

    /// Two GPUs of two slots, layers 1 and 2 `MoE`, top-2, identity placement.
    fn spec() -> EplbSpec {
        EplbSpec::parse(
            &serde_json::json!({
                "format": "mach-eplb-spec",
                "version": 1,
                "mef_sha256": "h",
                "export": {"redundant_experts_per_gpu": 0},
                "ep_size": 2,
                "redundant_experts_per_gpu": 0,
                "slots_per_gpu": 2,
                "max_replicas": 1,
                "counters": true,
                "num_layers": 3,
                "moe_layer_indices": [1, 2],
                "num_logical_experts": 4,
                "num_experts_per_token": 2,
            })
            .to_string(),
        )
        .unwrap()
    }

    /// A window of two rows, each `every` steps.
    fn sampler(every: u32, dump: &Path) -> ExpertLoadSampler {
        let mut runtime = RuntimeConfig {
            window_steps: 2 * every,
            interval_steps: 2 * every,
            stat_interval_steps: every,
            ..RuntimeConfig::default()
        };
        runtime.debug.dump_stats_path = Some(dump.to_path_buf());
        let window = LoadWindow::new(&spec(), &runtime).unwrap();
        ExpertLoadSampler::new(every, SHAPE, LoadCollector::spawn(window))
    }

    fn dump_path(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("eplb-sampler-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stats.json");
        let _ = std::fs::remove_file(&path);
        path
    }

    struct Tallies {
        handles: Vec<TensorHandle>,
        ids: Vec<u32>,
    }

    fn tallies(rt: &mut FakeBridge) -> Tallies {
        let handles: Vec<_> = (0..2)
            .map(|d| {
                rt.alloc_zeroed_gpu_tensor_on(&format!("t{d}"), &SHAPE.dims(), Dtype::Uint64, d)
            })
            .collect();
        let ids = rt.alloc_calls().iter().map(|a| a.id).collect();
        Tallies { handles, ids }
    }

    /// Both GPUs' totals after `n` two-token intervals: layer 1 spreads its
    /// picks evenly, layer 2 sends them to experts 0 and 2.
    fn set_totals(rt: &FakeBridge, t: &Tallies, n: u64) {
        for &id in &t.ids {
            let values = [0, 0, n, n, 2 * n, 0];
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Uint64,
                    num_elements: 6,
                    data: values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                },
            );
        }
    }

    fn step(s: &mut ExpertLoadSampler, rt: &mut FakeBridge, t: &Tallies) {
        let mix = BatchMix {
            prefill_tokens: 0,
            decode_tokens: 2,
            draft_tokens: 0,
            padding_tokens: 0,
        };
        s.after_forward(rt, &t.handles, mix);
    }

    #[test]
    fn readings_ride_pinned_copies_and_fill_the_stats_window() {
        let mut rt = FakeBridge::new().with_devices(2).with_host_pad_copies();
        let t = tallies(&mut rt);
        let path = dump_path("async");
        let mut s = sampler(2, &path);
        // Steps 1, 3 and 5 sample: the baseline, then two rows.
        for (n, total) in [0, 0, 1, 1, 2].into_iter().enumerate() {
            set_totals(&rt, &t, total);
            step(&mut s, &mut rt, &t);
            assert!(n > 0 || s.in_flight.is_some(), "the baseline is in flight");
        }
        step(&mut s, &mut rt, &t);
        drop(s);

        assert_eq!(rt.copy_tensor_to_host_calls(), 0, "never a blocking read");
        assert_eq!(rt.fence_devices(), [0, 1, 0, 1, 0, 1]);
        let stats = StatsFile::read(&path).unwrap();
        assert_eq!(stats.load, [vec![2, 2, 2, 2], vec![4, 0, 4, 0]]);
        assert_eq!(stats.total_routed_tokens, 4);
        assert_eq!(stats.non_draft_tokens, Some(4));
        assert_eq!(stats.draft_candidate_tokens, Some(0));
    }

    #[test]
    fn a_copy_still_in_flight_defers_the_next_reading() {
        let mut rt = FakeBridge::new().with_devices(2).with_host_pad_copies();
        let t = tallies(&mut rt);
        let path = dump_path("held");
        let mut s = sampler(1, &path);
        rt.hold_fences(true);
        set_totals(&rt, &t, 0);
        step(&mut s, &mut rt, &t);
        set_totals(&rt, &t, 1);
        step(&mut s, &mut rt, &t);
        assert_eq!(rt.fence_devices().len(), 2, "no second copy over the first");
        rt.complete_fences();
        rt.hold_fences(false);
        // The deferred interval's tokens join this row.
        for total in [2, 3] {
            set_totals(&rt, &t, total);
            step(&mut s, &mut rt, &t);
        }
        step(&mut s, &mut rt, &t);
        drop(s);
        let stats = StatsFile::read(&path).unwrap();
        assert_eq!(stats.load, [vec![3, 3, 3, 3], vec![6, 0, 6, 0]]);
    }

    #[test]
    fn a_copy_that_fails_on_the_device_keeps_its_tokens() {
        let mut rt = FakeBridge::new().with_devices(2).with_host_pad_copies();
        let t = tallies(&mut rt);
        let path = dump_path("failed");
        let mut s = sampler(1, &path);
        // Baseline, then the copy of total 1 fails when it is polled: the
        // reading of total 2 covers both intervals, so it carries both mixes.
        for (total, fail) in [(0, false), (1, true), (2, false), (3, false)] {
            set_totals(&rt, &t, total);
            step(&mut s, &mut rt, &t);
            rt.fail_fences(fail);
        }
        step(&mut s, &mut rt, &t);
        drop(s);
        let stats = StatsFile::read(&path).unwrap();
        assert_eq!(stats.load, [vec![3, 3, 3, 3], vec![6, 0, 6, 0]]);
        assert_eq!(stats.total_routed_tokens, 6);
        assert_eq!(
            stats.non_draft_tokens,
            Some(6),
            "no tokens lost with the reading"
        );
        assert_eq!(stats.draft_candidate_tokens, Some(0));
    }

    #[test]
    fn without_pinned_memory_it_reads_blocking_once_per_interval() {
        let mut rt = FakeBridge::new().with_devices(2);
        let t = tallies(&mut rt);
        let path = dump_path("blocking");
        let mut s = sampler(2, &path);
        for total in [0, 0, 1, 1, 2] {
            set_totals(&rt, &t, total);
            step(&mut s, &mut rt, &t);
        }
        drop(s);
        assert_eq!(rt.copy_tensor_to_host_calls(), 6, "two GPUs, three samples");
        assert!(rt.fence_devices().is_empty());
        let stats = StatsFile::read(&path).unwrap();
        assert_eq!(stats.load, [vec![2, 2, 2, 2], vec![4, 0, 4, 0]]);
    }
}

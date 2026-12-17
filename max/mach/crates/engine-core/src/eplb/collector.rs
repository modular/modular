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
//! Turns the tally readings the step thread copies back into the load window,
//! on a thread of its own: differencing, folding and writing the stats file
//! never run on the step thread.

use std::{
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        mpsc::{self, SyncSender, TrySendError},
    },
    thread::JoinHandle,
};

use engine_eplb::{BatchMix, Loads, Placement, Placements, Summary, TallyShape, Window};
use engine_telemetry::{
    eplb_debug::{self, EplbDebugSource},
    metrics::{
        EplbWindowSample, record_eplb_reading_dropped, record_eplb_window,
        register_eplb_series_at_zero,
    },
};
use serde::Serialize;
use tracing::{info, warn};

use super::{
    config::{Report, RuntimeConfig},
    files::StatsFile,
    spec::EplbSpec,
};

/// Readings the step thread may queue before it drops one rather than wait.
const QUEUE_DEPTH: usize = 4;

/// Every GPU's running tally at one sample, `[gpu][row * slots + slot]`, and
/// the batches run since the previous sample.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadReading {
    pub gpus: Vec<Vec<u64>>,
    pub mix: BatchMix,
}

#[derive(Debug, PartialEq, Eq)]
pub enum CollectorError {
    /// The export installed a placement the engine cannot read yet.
    PlacementUnknown,
    Window(engine_eplb::WindowError),
    Fold(engine_eplb::FoldError),
    Stats(String),
}

impl std::fmt::Display for CollectorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::PlacementUnknown => f.write_str(
                "EPLB load folding needs the export's placement, which the engine does not \
                 read yet; profile an export with no redundant experts",
            ),
            Self::Window(e) => write!(f, "EPLB load window: {e}"),
            Self::Fold(e) => write!(f, "EPLB load fold: {e}"),
            Self::Stats(e) => write!(f, "EPLB stats file: {e}"),
        }
    }
}

impl std::error::Error for CollectorError {}

impl From<engine_eplb::WindowError> for CollectorError {
    fn from(e: engine_eplb::WindowError) -> Self {
        Self::Window(e)
    }
}

impl From<engine_eplb::FoldError> for CollectorError {
    fn from(e: engine_eplb::FoldError) -> Self {
        Self::Fold(e)
    }
}

/// What one new row says about the window.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowUpdate {
    /// Per `MoE` layer, in `moe_layer_indices` order; dense layers count
    /// nothing and would read as perfectly balanced.
    pub summary: Summary,
    pub sample: EplbWindowSample,
    /// Set on the row that completes a window: the cadence of the per-layer
    /// log and of the stats file.
    pub window_full: bool,
    /// The full window's stats file, when `runtime.debug.dump_stats_path` is
    /// set.
    pub stats: Option<StatsFile>,
}

/// `/debug/eplb/stats`: the window's rows, oldest first, and its summary
/// over the `MoE` layers.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct StatsView {
    pub stat_interval_steps: u32,
    pub capacity: usize,
    pub moe_layer_indices: Vec<u32>,
    pub rows: Vec<RowView>,
    /// `None` while the window holds no row.
    pub window: Option<WindowView>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct RowView {
    pub generation: u64,
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    /// Verify-step drafts the experts also routed.
    pub draft_tokens: u64,
    /// Inert rows a captured speculative step padded its batch with:
    /// `routed_tokens` is the sum of all four when the device and the
    /// scheduler agree.
    pub padding_tokens: u64,
    pub routed_tokens: u64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct WindowView {
    pub balancedness: f64,
    pub max_gpu_imbalance: f64,
    pub max_expert_imbalance: f64,
    pub routed_tokens: u64,
    pub layers: Vec<LayerView>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LayerView {
    pub layer: u32,
    pub tokens: u64,
    pub gpu_imbalance: f64,
    pub expert_imbalance: f64,
}

/// The load window a profiled engine keeps, and the stats file it writes once
/// per window when `runtime.debug.dump_stats_path` is set.
pub struct LoadWindow {
    window: Window,
    placements: Placements,
    num_layers: u32,
    moe_layer_indices: Vec<u32>,
    num_experts_per_token: u32,
    rows_since_full: usize,
    stat_interval_steps: u32,
    dump_path: Option<PathBuf>,
    report: Report,
    /// The summary of the newest row, for the debug view.
    last: Option<WindowUpdate>,
}

impl LoadWindow {
    /// # Errors
    /// An export whose placement the engine cannot fold through.
    pub fn new(spec: &EplbSpec, runtime: &RuntimeConfig) -> Result<Self, CollectorError> {
        // Without redundancy the export installs no placement, so slot `e`
        // serves expert `e`.
        if spec.redundant_experts_per_gpu != 0 {
            return Err(CollectorError::PlacementUnknown);
        }
        let shape = TallyShape {
            ep_size: spec.ep_size,
            slots_per_gpu: spec.slots_per_gpu,
            num_layers: spec.num_layers,
        };
        let mut placements = Placements::default();
        placements.insert(0, Placement::trivial(shape)?);
        Ok(Self {
            window: Window::new(shape, runtime.rows_per_window() as usize)?,
            placements,
            num_layers: spec.num_layers,
            moe_layer_indices: spec.moe_layer_indices.clone(),
            num_experts_per_token: spec.num_experts_per_token,
            rows_since_full: 0,
            stat_interval_steps: runtime.stat_interval_steps,
            dump_path: runtime.debug.dump_stats_path.clone(),
            report: runtime.report,
            last: None,
        })
    }

    #[must_use]
    pub fn window(&self) -> &Window {
        &self.window
    }

    /// Adds a reading; `None` for the baseline, which adds no row.
    ///
    /// # Errors
    /// A reading that does not fit the window, or a window that folds into
    /// no valid stats file.
    pub fn push(&mut self, reading: &LoadReading) -> Result<Option<WindowUpdate>, CollectorError> {
        if !self.window.push(&reading.gpus, 0, reading.mix)? {
            return Ok(None);
        }
        let loads = self.moe_loads()?;
        self.rows_since_full += 1;
        let window_full = self.rows_since_full == self.window.capacity();
        if window_full {
            self.rows_since_full = 0;
        }
        let stats = if window_full && self.dump_path.is_some() {
            Some(
                StatsFile::from_loads(
                    self.num_layers,
                    self.moe_layer_indices.clone(),
                    self.num_experts_per_token,
                    &loads,
                )
                .map_err(|e| CollectorError::Stats(e.to_string()))?,
            )
        } else {
            None
        };
        let summary = loads.summary();
        let worst = |f: fn(&engine_eplb::LayerStats) -> f64| {
            summary.layers.iter().map(f).fold(1.0, f64::max)
        };
        let picks: u64 = loads.logical.first().map_or(0, |row| row.iter().sum());
        let sample = EplbWindowSample {
            balancedness: summary.balancedness,
            max_gpu_imbalance: worst(|l| l.gpu_imbalance),
            max_expert_imbalance: worst(|l| l.expert_imbalance),
            rows: self.window.rows().len() as u64,
            routed_tokens: picks / u64::from(self.num_experts_per_token.max(1)),
        };
        let update = WindowUpdate {
            summary,
            sample,
            window_full,
            stats,
        };
        self.last = Some(update.clone());
        Ok(Some(update))
    }

    /// Drops every row and restarts the window's cadence; the baseline stays,
    /// and the device tally is never touched.
    pub fn reset(&mut self) {
        self.window.reset();
        self.rows_since_full = 0;
        self.last = None;
    }

    #[must_use]
    pub fn view(&self) -> StatsView {
        let first_moe = self.moe_layer_indices.first().map_or(0, |&l| l as usize);
        let top_k = u64::from(self.num_experts_per_token.max(1));
        StatsView {
            stat_interval_steps: self.stat_interval_steps,
            capacity: self.window.capacity(),
            moe_layer_indices: self.moe_layer_indices.clone(),
            rows: self
                .window
                .rows()
                .map(|row| RowView {
                    generation: row.generation,
                    prefill_tokens: row.mix.prefill_tokens,
                    decode_tokens: row.mix.decode_tokens,
                    draft_tokens: row.mix.draft_tokens,
                    padding_tokens: row.mix.padding_tokens,
                    routed_tokens: row.layer(first_moe).iter().sum::<u64>() / top_k,
                })
                .collect(),
            window: self.last.as_ref().map(|u| WindowView {
                balancedness: u.sample.balancedness,
                max_gpu_imbalance: u.sample.max_gpu_imbalance,
                max_expert_imbalance: u.sample.max_expert_imbalance,
                routed_tokens: u.sample.routed_tokens,
                layers: self
                    .moe_layer_indices
                    .iter()
                    .zip(&u.summary.layers)
                    .map(|(&layer, l)| LayerView {
                        layer,
                        tokens: l.tokens,
                        gpu_imbalance: l.gpu_imbalance,
                        expert_imbalance: l.expert_imbalance,
                    })
                    .collect(),
            }),
        }
    }

    /// The window's loads, with only the `MoE` layers' rows: the tally has
    /// one per layer.
    fn moe_loads(&self) -> Result<Loads, CollectorError> {
        let mut loads = self
            .window
            .fold_window(&self.placements)?
            .expect("a row just landed");
        let pick = |rows: &[Vec<u64>]| -> Vec<Vec<u64>> {
            self.moe_layer_indices
                .iter()
                .map(|&layer| rows[layer as usize].clone())
                .collect()
        };
        loads.logical = pick(&loads.logical);
        loads.gpu = pick(&loads.gpu);
        Ok(loads)
    }

    /// Reports `update` the way `runtime.report` asks, and writes its stats
    /// file.
    fn publish(&self, update: &WindowUpdate) {
        let (log, metrics) = match self.report {
            Report::Off => (false, false),
            Report::Log => (true, false),
            Report::Prometheus => (false, true),
            Report::Both => (true, true),
        };
        if metrics {
            record_eplb_window(update.sample);
        }
        if log && update.window_full {
            let gpu_imbalance: Vec<String> = update
                .summary
                .layers
                .iter()
                .map(|l| format!("{:.2}", l.gpu_imbalance))
                .collect();
            info!(
                balancedness = format!("{:.3}", update.sample.balancedness),
                max_expert_imbalance = format!("{:.2}", update.sample.max_expert_imbalance),
                routed_tokens = update.sample.routed_tokens,
                moe_layers = ?self.moe_layer_indices,
                gpu_imbalance = ?gpu_imbalance,
                "EPLB load window"
            );
        }
        if let (Some(stats), Some(path)) = (&update.stats, &self.dump_path) {
            write_stats(stats, path);
        }
    }
}

enum Message {
    Reading(LoadReading),
    Reset,
}

/// The collector as `/debug/eplb/stats` sees it: the latest view, and the
/// queue a reset rides so only the collector thread touches the window.
struct DebugSource {
    tx: SyncSender<Message>,
    view: Arc<Mutex<String>>,
}

impl EplbDebugSource for DebugSource {
    fn stats_json(&self) -> String {
        self.view.lock().expect("eplb view").clone()
    }

    fn reset(&self) -> bool {
        self.tx.try_send(Message::Reset).is_ok()
    }
}

fn render(window: &LoadWindow) -> String {
    serde_json::to_string_pretty(&window.view())
        .unwrap_or_else(|e| serde_json::json!({ "error": e.to_string() }).to_string())
}

/// Runs a [`LoadWindow`] on its own thread and serves it on
/// `/debug/eplb/stats`. Dropping it drains the queue and joins the thread.
pub struct LoadCollector {
    tx: Option<SyncSender<Message>>,
    worker: Option<JoinHandle<()>>,
    /// Holds a sender too, so it is dropped before the thread is joined.
    debug: Option<Arc<dyn EplbDebugSource>>,
}

impl LoadCollector {
    #[must_use]
    pub fn spawn(mut window: LoadWindow) -> Self {
        register_eplb_series_at_zero();
        let (tx, rx) = mpsc::sync_channel::<Message>(QUEUE_DEPTH);
        let view = Arc::new(Mutex::new(render(&window)));
        let debug: Arc<dyn EplbDebugSource> = Arc::new(DebugSource {
            tx: tx.clone(),
            view: Arc::clone(&view),
        });
        let worker = std::thread::Builder::new()
            .name("eplb-load".into())
            .spawn(move || {
                for message in rx {
                    match message {
                        Message::Reading(reading) => match window.push(&reading) {
                            Ok(Some(update)) => window.publish(&update),
                            Ok(None) => {}
                            Err(e) => {
                                record_eplb_reading_dropped("invalid");
                                warn!("{e}; reading dropped");
                            }
                        },
                        Message::Reset => {
                            window.reset();
                            info!("EPLB load window reset");
                        }
                    }
                    *view.lock().expect("eplb view") = render(&window);
                }
            })
            .expect("spawn the EPLB load thread");
        eplb_debug::register(Arc::clone(&debug));
        Self {
            tx: Some(tx),
            worker: Some(worker),
            debug: Some(debug),
        }
    }

    /// Queues a reading without blocking. A full queue drops it and hands
    /// back its batch mix: the next reading's counts cover both intervals, so
    /// its mix must too.
    pub fn submit(&self, reading: LoadReading) -> Option<BatchMix> {
        let tx = self.tx.as_ref().expect("live until drop");
        match tx.try_send(Message::Reading(reading)) {
            Err(TrySendError::Full(Message::Reading(reading))) => {
                record_eplb_reading_dropped("queue_full");
                warn!("EPLB load thread is behind; reading dropped");
                Some(reading.mix)
            }
            Ok(()) | Err(TrySendError::Full(_)) => None,
            Err(TrySendError::Disconnected(_)) => {
                warn!("EPLB load thread exited");
                None
            }
        }
    }

    /// The window as `/debug/eplb/stats` serves it.
    #[must_use]
    pub fn stats_json(&self) -> String {
        self.debug.as_ref().expect("live until drop").stats_json()
    }

    /// Asks the collector thread to drop the window's rows; false when its
    /// queue is full.
    #[must_use]
    pub fn reset(&self) -> bool {
        self.debug.as_ref().expect("live until drop").reset()
    }
}

impl Drop for LoadCollector {
    fn drop(&mut self) {
        if let Some(debug) = self.debug.take() {
            eplb_debug::unregister(&debug);
        }
        self.tx = None;
        if let Some(worker) = self.worker.take()
            && worker.join().is_err()
        {
            warn!("EPLB load thread panicked");
        }
    }
}

/// Writes beside `path` and renames, so a reader never sees half a file.
fn write_stats(stats: &StatsFile, path: &Path) {
    let tmp = path.with_extension("tmp");
    let written = stats
        .write(&tmp)
        .map_err(|e| e.to_string())
        .and_then(|()| std::fs::rename(&tmp, path).map_err(|e| e.to_string()));
    match written {
        Ok(()) => info!(
            path = %path.display(),
            routed_tokens = stats.total_routed_tokens,
            "EPLB stats window written"
        ),
        Err(e) => warn!(path = %path.display(), "EPLB stats window not written: {e}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eplb::spec::tests::spec_json;

    /// Two GPUs of two slots, three layers of which 1 and 2 are `MoE`, top-2,
    /// no redundancy: slot `s` of GPU `g` serves expert `2g + s`.
    fn spec() -> EplbSpec {
        let mut body = spec_json("h");
        body["export"]["redundant_experts_per_gpu"] = 0.into();
        for (field, value) in [
            ("ep_size", 2),
            ("redundant_experts_per_gpu", 0),
            ("slots_per_gpu", 2),
            ("num_layers", 3),
            ("num_logical_experts", 4),
            ("num_experts_per_token", 2),
        ] {
            body[field] = value.into();
        }
        body["moe_layer_indices"] = serde_json::json!([1, 2]);
        EplbSpec::parse(&body.to_string()).unwrap()
    }

    fn runtime(dump: Option<PathBuf>) -> RuntimeConfig {
        let mut runtime = RuntimeConfig {
            window_steps: 2,
            interval_steps: 2,
            stat_interval_steps: 1,
            ..RuntimeConfig::default()
        };
        runtime.debug.dump_stats_path = dump;
        runtime
    }

    /// Running totals after `n` intervals of two tokens: layer 1 spreads its
    /// picks evenly, layer 2 sends them to experts 0 and 2.
    fn reading(n: u64) -> LoadReading {
        let gpu = |g: u64| {
            let mut v = vec![0; 6];
            v[2] = n;
            v[3] = n;
            v[4] = 2 * n * u64::from(g < 2);
            v
        };
        LoadReading {
            gpus: vec![gpu(0), gpu(1)],
            mix: BatchMix {
                prefill_tokens: 0,
                decode_tokens: 2,
                draft_tokens: 0,
                padding_tokens: 0,
            },
        }
    }

    #[test]
    fn a_full_window_folds_into_one_stats_row_per_moe_layer() {
        let mut window = LoadWindow::new(&spec(), &runtime(Some("unused".into()))).unwrap();
        assert_eq!(window.push(&reading(0)).unwrap(), None, "baseline");
        let first = window.push(&reading(1)).unwrap().expect("a row");
        assert!(!first.window_full && first.stats.is_none());
        let full = window.push(&reading(2)).unwrap().expect("a row");
        assert!(full.window_full);
        let stats = full.stats.expect("the window filled");
        assert_eq!(stats.moe_layer_indices, [1, 2]);
        assert_eq!(stats.load, [vec![2, 2, 2, 2], vec![4, 0, 4, 0]]);
        assert_eq!(stats.num_experts_per_token, 2);
        assert_eq!(stats.total_routed_tokens, 4);
        assert_eq!(window.window().rows().len(), 2);

        let next = window.push(&reading(3)).unwrap().expect("a row");
        assert!(next.stats.is_none(), "one file per window");
        assert!(window.push(&reading(4)).unwrap().unwrap().stats.is_some());
    }

    #[test]
    fn each_row_summarizes_the_moe_layers_of_the_window() {
        let mut window = LoadWindow::new(&spec(), &runtime(None)).unwrap();
        window.push(&reading(0)).unwrap();
        let update = window.push(&reading(1)).unwrap().expect("a row");
        // Layer 1 is even; layer 2 sends everything to one slot per GPU, so
        // its experts are 2x skewed while its GPUs stay even. Dense layer 0
        // is left out rather than averaged in as balanced.
        assert_eq!(update.summary.layers.len(), 2);
        assert!((update.summary.layers[1].expert_imbalance - 2.0).abs() < 1e-12);
        assert_eq!(
            update.sample,
            EplbWindowSample {
                balancedness: 1.0,
                max_gpu_imbalance: 1.0,
                max_expert_imbalance: 2.0,
                rows: 1,
                routed_tokens: 2,
            }
        );
        assert!(update.stats.is_none(), "no dump path");
    }

    #[test]
    fn a_skewed_gpu_lowers_balancedness() {
        let mut window = LoadWindow::new(&spec(), &runtime(None)).unwrap();
        let skewed = |n: u64| LoadReading {
            gpus: vec![vec![0, 0, 2 * n, 2 * n, 2 * n, 2 * n], vec![0; 6]],
            mix: BatchMix::default(),
        };
        window.push(&skewed(0)).unwrap();
        let update = window.push(&skewed(1)).unwrap().expect("a row");
        // Every pick lands on GPU 0: max over mean is 2, mean over max 0.5.
        assert!((update.sample.max_gpu_imbalance - 2.0).abs() < 1e-12);
        assert!((update.sample.balancedness - 0.5).abs() < 1e-12);
    }

    #[test]
    fn the_view_lists_rows_and_the_moe_layers_summary() {
        let mut window = LoadWindow::new(&spec(), &runtime(None)).unwrap();
        let empty = window.view();
        assert_eq!((empty.capacity, empty.stat_interval_steps), (2, 1));
        assert!(empty.rows.is_empty() && empty.window.is_none());

        window.push(&reading(0)).unwrap();
        window.push(&reading(1)).unwrap();
        window.push(&reading(3)).unwrap();
        let view = window.view();
        let routed: Vec<u64> = view.rows.iter().map(|r| r.routed_tokens).collect();
        assert_eq!(routed, [2, 4]);
        assert_eq!(view.rows[0].decode_tokens, 2);
        let summary = view.window.expect("rows landed");
        assert_eq!(summary.routed_tokens, 6);
        let layers: Vec<(u32, u64)> = summary.layers.iter().map(|l| (l.layer, l.tokens)).collect();
        assert_eq!(layers, [(1, 12), (2, 12)]);
        let json: serde_json::Value = serde_json::from_str(&render(&window)).unwrap();
        assert_eq!(json["rows"].as_array().unwrap().len(), 2);
        assert_eq!(json["moe_layer_indices"], serde_json::json!([1, 2]));
    }

    #[test]
    fn a_reset_drops_the_rows_but_keeps_the_baseline() {
        let mut window = LoadWindow::new(&spec(), &runtime(Some("unused".into()))).unwrap();
        for n in [0, 1, 2] {
            window.push(&reading(n)).unwrap();
        }
        window.reset();
        assert!(window.view().rows.is_empty() && window.view().window.is_none());
        // The next row counts from the latest reading, not from startup, and
        // the window fills afresh before its next stats file.
        let row = window.push(&reading(3)).unwrap().expect("a row");
        assert_eq!(row.sample.routed_tokens, 2);
        assert!(!row.window_full);
        assert!(window.push(&reading(4)).unwrap().unwrap().window_full);
    }

    /// Polls `cond` while the collector thread catches up.
    fn eventually(cond: impl Fn() -> bool) {
        for _ in 0..500 {
            if cond() {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        }
        panic!("the collector thread never caught up");
    }

    #[test]
    fn the_collector_serves_its_view_and_resets_on_its_own_thread() {
        let collector = LoadCollector::spawn(LoadWindow::new(&spec(), &runtime(None)).unwrap());
        let rows = |c: &LoadCollector| -> usize {
            let json: serde_json::Value = serde_json::from_str(&c.stats_json()).unwrap();
            json["rows"].as_array().unwrap().len()
        };
        assert_eq!(rows(&collector), 0);
        for n in 0..3 {
            collector.submit(reading(n));
        }
        eventually(|| rows(&collector) == 2);
        assert!(collector.reset());
        eventually(|| rows(&collector) == 0);
        collector.submit(reading(4));
        eventually(|| rows(&collector) == 1);
    }

    #[test]
    fn a_reading_that_runs_backwards_is_refused() {
        let mut window = LoadWindow::new(&spec(), &runtime(None)).unwrap();
        window.push(&reading(2)).unwrap();
        assert!(matches!(
            window.push(&reading(1)),
            Err(CollectorError::Window(_))
        ));
    }

    #[test]
    fn an_installed_placement_cannot_be_folded_yet() {
        let mut redundant = spec();
        redundant.redundant_experts_per_gpu = 1;
        assert_eq!(
            LoadWindow::new(&redundant, &runtime(None)).err(),
            Some(CollectorError::PlacementUnknown)
        );
    }

    #[test]
    fn the_collector_writes_each_window_off_the_caller_thread() {
        let dir = std::env::temp_dir().join(format!("eplb-collector-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stats.json");
        let collector =
            LoadCollector::spawn(LoadWindow::new(&spec(), &runtime(Some(path.clone()))).unwrap());
        for n in 0..3 {
            collector.submit(reading(n));
        }
        drop(collector);
        let stats = StatsFile::read(&path).unwrap();
        assert_eq!(stats.load, [vec![2, 2, 2, 2], vec![4, 0, 4, 0]]);
        assert!(!path.with_extension("tmp").exists());
    }
}

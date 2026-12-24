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
//! The live cost overlay: per-cell sample rings whose robust medians
//! correct the boot cost table when they drift beyond a band.

use std::collections::HashMap;

use engine_core::StepTiming;

use crate::adaptive_width::AdaptiveVerifyWidthParams;

/// One cell's live samples, newest last.
#[derive(Default)]
struct Cell {
    samples: Vec<f64>,
}

impl Cell {
    /// The robust median; `None` until the minimum sample count is met.
    fn median(&self, min_samples: usize) -> Option<f64> {
        if self.samples.len() < min_samples {
            return None;
        }
        let mut sorted = self.samples.clone();
        sorted.sort_unstable_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        Some(sorted[sorted.len() / 2])
    }
}

/// The live cost table: one sample ring per (width, rows) cell, read as
/// an overlay over the boot costs. The boot table stays pristine; only
/// the retire path records.
pub(crate) struct LiveCostTable {
    params: AdaptiveVerifyWidthParams,
    /// The samples per cell, keyed by the cell the choice reads.
    cells: HashMap<(usize, usize), Cell>,
}

impl LiveCostTable {
    /// An empty table: no samples, no corrections.
    #[must_use]
    pub(crate) fn new(params: AdaptiveVerifyWidthParams) -> Self {
        Self {
            params,
            cells: HashMap::new(),
        }
    }

    /// The samples recorded at a cell, newest last.
    pub(crate) fn samples(&self, width: usize, rows: usize) -> &[f64] {
        self.cells
            .get(&(width, rows))
            .map_or(&[], |cell| &cell.samples)
    }

    /// Folds one retired step's timing into its cell. An eager step pays
    /// costs the captured replay never sees, so its time would poison
    /// the cell.
    pub(crate) fn record(&mut self, timing: &StepTiming) {
        if !timing.captured {
            return;
        }
        // A zero ring length means collect nothing, not a panic.
        if self.params.live_ring_len == 0 {
            return;
        }
        let ring_len = self.params.live_ring_len;
        let cell = self.cells.entry((timing.width, timing.rows)).or_default();
        if cell.samples.len() >= ring_len {
            cell.samples.remove(0);
        }
        cell.samples.push(timing.seconds);
    }

    /// The correction a cell's effective cost carries over its boot
    /// cost: its own gated median's drift, else the additive transfer
    /// from a gated sibling at the same rows.
    pub(crate) fn correction(
        &self,
        width: usize,
        rows: usize,
        boot: f64,
        boot_of: impl Fn(usize, usize) -> Option<f64>,
    ) -> f64 {
        if let Some(median) = self.gated_live_median(width, rows, boot) {
            return median - boot;
        }
        // A width with enough samples measured the boot cost as right;
        // a transfer would override its own measurement.
        if self.samples(width, rows).len() >= self.params.live_min_samples {
            return 0.0;
        }
        let transfer = self.transferred_correction(width, rows, &boot_of);
        // A transfer that would price a step at zero or below leaves the
        // additive model's domain; the cell keeps its boot cost.
        match transfer {
            Some(transfer) if boot + transfer > 0.0 => transfer,
            _ => 0.0,
        }
    }

    /// The cell's live median when the ring holds the minimum count and
    /// the median leaves the boot cost by more than the band. A zero
    /// reading is no live cost, so it keeps the boot cost.
    pub(crate) fn gated_live_median(&self, width: usize, rows: usize, boot: f64) -> Option<f64> {
        let median = self
            .cells
            .get(&(width, rows))?
            .median(self.params.live_min_samples)?;
        // Multiplication, not division: a zero boot cost must not divide.
        // A zero median must not price the cell at zero either.
        (median > 0.0 && (median - boot).abs() > self.params.live_drift_band * boot)
            .then_some(median)
    }

    /// The additive transfer: a width whose own gate did not fire takes
    /// the correction of the gated sibling with the most live samples at
    /// the same rows, `SGLang`'s separable model in difference form.
    /// `None` when no sibling's gate fired.
    pub(crate) fn transferred_correction(
        &self,
        width: usize,
        rows: usize,
        boot_of: &impl Fn(usize, usize) -> Option<f64>,
    ) -> Option<f64> {
        let mut best: Option<(usize, f64, usize)> = None;
        for (&(sib_width, sib_rows), cell) in &self.cells {
            if sib_width == width || sib_rows != rows {
                continue;
            }
            // A cell the boot table does not price is never a source.
            let Some(boot) = boot_of(sib_width, sib_rows) else {
                continue;
            };
            let Some(median) = self.gated_live_median(sib_width, sib_rows, boot) else {
                continue;
            };
            let take = match best {
                None => true,
                // Ties go to the narrower width, so the pick stays
                // deterministic over the map's order.
                Some((best_width, _, best_count)) => {
                    cell.samples.len() > best_count
                        || (cell.samples.len() == best_count && sib_width < best_width)
                }
            };
            if take {
                best = Some((sib_width, median - boot, cell.samples.len()));
            }
        }
        best.map(|(_, correction, _)| correction)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The ring keeps only the last `ring_len` samples.
    #[test]
    fn the_ring_keeps_the_last_samples() {
        let params = AdaptiveVerifyWidthParams::default();
        let mut table = LiveCostTable::new(params);
        for i in 0..(params.live_ring_len + 4) {
            table.record(&StepTiming {
                width: 1,
                rows: 2,
                captured: true,
                seconds: crate::adaptive_width::count_f64(i),
            });
        }
        let samples = table.samples(1, 2);
        assert_eq!(
            samples.len(),
            params.live_ring_len,
            "the ring drops the oldest samples"
        );
        assert!(
            samples.iter().all(|&s| s >= 4.0),
            "the oldest samples were dropped first"
        );
    }
}

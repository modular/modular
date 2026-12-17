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
//! The window: a ring of per-interval rows built from running totals.

use std::collections::VecDeque;

/// The tally layout of one engine: `ep_size` GPUs, each holding
/// `slots_per_gpu` expert slots in each of `num_layers` `MoE` layers. Physical
/// slot `p` lives on GPU `p / slots_per_gpu`, the convention of the placement
/// file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TallyShape {
    pub ep_size: u32,
    pub slots_per_gpu: u32,
    pub num_layers: u32,
}

impl TallyShape {
    /// Entries in one GPU's reading: `[num_layers, slots_per_gpu]`, row-major.
    #[must_use]
    pub fn reading_len(&self) -> usize {
        self.num_layers as usize * self.slots_per_gpu as usize
    }

    /// Physical slots across the engine, the width of one layer of a row.
    #[must_use]
    pub fn physical_slots(&self) -> usize {
        self.ep_size as usize * self.slots_per_gpu as usize
    }
}

/// Tokens the steps a row covers ran through the experts, by role. The device
/// counts every routed token in one load; this tag lets a consumer weigh
/// prefill-heavy and decode-heavy rows, and tell confirmed tokens from the
/// speculative drafts a verify step also routes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BatchMix {
    pub prefill_tokens: u64,
    pub decode_tokens: u64,
    pub draft_tokens: u64,
    /// Tokens of the inert rows a captured speculative step adds to reach its
    /// graph's row bucket. They hold no request, but the experts route them.
    pub padding_tokens: u64,
}

impl BatchMix {
    /// Tokens the experts saw: confirmed, draft and padding alike.
    #[must_use]
    pub fn routed_tokens(&self) -> u64 {
        self.prefill_tokens + self.decode_tokens + self.draft_tokens + self.padding_tokens
    }
}

/// Routed-token counts of one stat interval per (layer, physical slot).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    /// The placement every count in the row was routed under.
    pub generation: u64,
    pub mix: BatchMix,
    physical_slots: usize,
    load: Vec<u64>,
}

impl Row {
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.load.len() / self.physical_slots
    }

    /// Counts of one layer, indexed by physical slot.
    #[must_use]
    pub fn layer(&self, layer: usize) -> &[u64] {
        let start = layer * self.physical_slots;
        &self.load[start..start + self.physical_slots]
    }

    #[must_use]
    pub fn total(&self) -> u64 {
        self.load.iter().sum()
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum WindowError {
    #[error("an EPLB window needs at least one row")]
    NoRows,
    #[error("expected one reading per GPU ({expected}), got {got}")]
    GpuCount { expected: usize, got: usize },
    #[error("GPU {gpu} reading has {got} entries, expected {expected}")]
    ReadingLength {
        gpu: usize,
        expected: usize,
        got: usize,
    },
    #[error(
        "GPU {gpu} layer {layer} slot {slot} total went from {previous} to {current}; \
         the device tally is never reset"
    )]
    Backwards {
        gpu: usize,
        layer: usize,
        slot: usize,
        previous: u64,
        current: u64,
    },
}

/// The last `capacity` rows, oldest first, and the reading the next row is
/// differenced against.
///
/// The caller pushes one reading per stat interval and one at every placement
/// change, so no row spans two placements.
#[derive(Debug)]
pub struct Window {
    shape: TallyShape,
    capacity: usize,
    previous: Option<Vec<Vec<u64>>>,
    rows: VecDeque<Row>,
}

impl Window {
    /// # Errors
    /// [`WindowError::NoRows`] for a zero capacity.
    pub fn new(shape: TallyShape, capacity: usize) -> Result<Self, WindowError> {
        if capacity == 0 {
            return Err(WindowError::NoRows);
        }
        Ok(Self {
            shape,
            capacity,
            previous: None,
            rows: VecDeque::with_capacity(capacity),
        })
    }

    #[must_use]
    pub fn shape(&self) -> TallyShape {
        self.shape
    }

    #[must_use]
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Takes one running-total reading per GPU. The first reading only sets
    /// the baseline; each later one appends the difference as a row counted
    /// under `generation`, dropping the oldest row once the ring is full.
    /// Returns whether a row was appended. A rejected reading changes nothing.
    ///
    /// # Errors
    /// A reading of the wrong shape, or a total below the previous one.
    pub fn push(
        &mut self,
        readings: &[Vec<u64>],
        generation: u64,
        mix: BatchMix,
    ) -> Result<bool, WindowError> {
        self.check(readings)?;
        let Some(previous) = self.previous.replace(readings.to_vec()) else {
            return Ok(false);
        };
        let spg = self.shape.slots_per_gpu as usize;
        let physical = self.shape.physical_slots();
        let mut load = vec![0; self.shape.num_layers as usize * physical];
        for (gpu, (now, before)) in readings.iter().zip(&previous).enumerate() {
            for (i, (n, b)) in now.iter().zip(before).enumerate() {
                let (layer, slot) = (i / spg, i % spg);
                load[layer * physical + gpu * spg + slot] = n - b;
            }
        }
        if self.rows.len() == self.capacity {
            self.rows.pop_front();
        }
        self.rows.push_back(Row {
            generation,
            mix,
            physical_slots: physical,
            load,
        });
        Ok(true)
    }

    fn check(&self, readings: &[Vec<u64>]) -> Result<(), WindowError> {
        let gpus = self.shape.ep_size as usize;
        if readings.len() != gpus {
            return Err(WindowError::GpuCount {
                expected: gpus,
                got: readings.len(),
            });
        }
        let len = self.shape.reading_len();
        if let Some((gpu, r)) = readings.iter().enumerate().find(|(_, r)| r.len() != len) {
            return Err(WindowError::ReadingLength {
                gpu,
                expected: len,
                got: r.len(),
            });
        }
        let Some(previous) = &self.previous else {
            return Ok(());
        };
        let spg = self.shape.slots_per_gpu as usize;
        for (gpu, (now, before)) in readings.iter().zip(previous).enumerate() {
            if let Some((i, (&current, &previous))) =
                now.iter().zip(before).enumerate().find(|(_, (n, b))| n < b)
            {
                return Err(WindowError::Backwards {
                    gpu,
                    layer: i / spg,
                    slot: i % spg,
                    previous,
                    current,
                });
            }
        }
        Ok(())
    }

    /// Rows oldest first.
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &Row> {
        self.rows.iter()
    }

    #[must_use]
    pub fn latest(&self) -> Option<&Row> {
        self.rows.back()
    }

    /// Drops every row. The baseline stays, so the next reading yields a row
    /// of the tokens routed since the last one, not since startup; the device
    /// is never touched.
    pub fn reset(&mut self) {
        self.rows.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHAPE: TallyShape = TallyShape {
        ep_size: 2,
        slots_per_gpu: 3,
        num_layers: 2,
    };

    /// GPU readings whose entry `(layer, slot)` on GPU `g` is
    /// `base + 100 * g + 10 * layer + slot` times `scale`.
    fn readings(base: u64, scale: u64) -> Vec<Vec<u64>> {
        (0..2)
            .map(|g| {
                (0..2)
                    .flat_map(|l| (0..3).map(move |s| base + (100 * g + 10 * l + s) * scale))
                    .collect()
            })
            .collect()
    }

    fn mix(prefill: u64, decode: u64) -> BatchMix {
        BatchMix {
            prefill_tokens: prefill,
            decode_tokens: decode,
            draft_tokens: 0,
            padding_tokens: 0,
        }
    }

    #[test]
    fn first_reading_is_only_a_baseline() {
        let mut w = Window::new(SHAPE, 4).unwrap();
        assert_eq!(w.push(&readings(0, 1), 0, mix(0, 0)), Ok(false));
        assert_eq!(w.rows().len(), 0);
        assert!(w.latest().is_none());
    }

    #[test]
    fn rows_are_differences_laid_out_by_physical_slot() {
        let mut w = Window::new(SHAPE, 4).unwrap();
        w.push(&readings(7, 1), 0, mix(0, 0)).unwrap();
        assert_eq!(w.push(&readings(7, 3), 5, mix(1, 2)), Ok(true));
        let row = w.latest().unwrap();
        assert_eq!(row.generation, 5);
        assert_eq!(row.mix, mix(1, 2));
        assert_eq!(row.num_layers(), 2);
        // Delta is 2 * (100 g + 10 l + s); physical slot = g * 3 + s.
        assert_eq!(row.layer(0), &[0, 2, 4, 200, 202, 204]);
        assert_eq!(row.layer(1), &[20, 22, 24, 220, 222, 224]);
        assert_eq!(row.total(), 1344);
    }

    #[test]
    fn totals_above_32_bits_difference_exactly() {
        let mut w = Window::new(SHAPE, 4).unwrap();
        let base = 1u64 << 33;
        w.push(&readings(base, 1), 0, mix(0, 0)).unwrap();
        w.push(&readings(base, 2), 0, mix(0, 0)).unwrap();
        assert_eq!(w.latest().unwrap().layer(1)[5], 112);
    }

    #[test]
    fn full_ring_drops_the_oldest_row() {
        let mut w = Window::new(SHAPE, 2).unwrap();
        for step in 0..=4 {
            w.push(&readings(0, step), step, mix(0, 0)).unwrap();
        }
        let generations: Vec<u64> = w.rows().map(|r| r.generation).collect();
        assert_eq!(generations, vec![3, 4]);
    }

    #[test]
    fn reset_keeps_the_baseline() {
        let mut w = Window::new(SHAPE, 4).unwrap();
        w.push(&readings(0, 1), 0, mix(0, 0)).unwrap();
        w.push(&readings(0, 2), 0, mix(0, 0)).unwrap();
        w.reset();
        assert_eq!(w.rows().len(), 0);
        assert_eq!(w.push(&readings(0, 5), 0, mix(0, 0)), Ok(true));
        // 5x - 2x, not 5x - 0.
        assert_eq!(w.latest().unwrap().layer(0)[1], 3);
    }

    #[test]
    fn a_falling_total_is_refused_and_changes_nothing() {
        let mut w = Window::new(SHAPE, 4).unwrap();
        w.push(&readings(10, 2), 0, mix(0, 0)).unwrap();
        let mut bad = readings(10, 3);
        bad[1][4] = 0;
        assert_eq!(
            w.push(&bad, 1, mix(0, 0)),
            Err(WindowError::Backwards {
                gpu: 1,
                layer: 1,
                slot: 1,
                previous: 232,
                current: 0,
            })
        );
        assert_eq!(w.rows().len(), 0);
        w.push(&readings(10, 3), 1, mix(0, 0)).unwrap();
        assert_eq!(w.latest().unwrap().layer(0)[1], 1);
    }

    #[test]
    fn wrong_shapes_are_refused() {
        let mut w = Window::new(SHAPE, 4).unwrap();
        assert_eq!(
            w.push(&readings(0, 1)[..1], 0, mix(0, 0)),
            Err(WindowError::GpuCount {
                expected: 2,
                got: 1
            })
        );
        let mut short = readings(0, 1);
        short[0].pop();
        assert_eq!(
            w.push(&short, 0, mix(0, 0)),
            Err(WindowError::ReadingLength {
                gpu: 0,
                expected: 6,
                got: 5
            })
        );
        assert_eq!(Window::new(SHAPE, 0).unwrap_err(), WindowError::NoRows);
    }
}

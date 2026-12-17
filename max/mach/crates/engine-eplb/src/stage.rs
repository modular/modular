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
//! Pipeline stages: each stage owns a contiguous range of the `MoE` layers and
//! a tally sized for those layers alone, indexed stage-locally. The stages'
//! readings are stitched back into one reading per GPU of the full shape.

use std::ops::Range;

use crate::window::TallyShape;

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum StageError {
    #[error("stage layer counts sum to {got}, expected the {expected} MoE layers")]
    LayerSum { expected: u32, got: u32 },
    #[error("stage {0} owns no layers")]
    EmptyStage(usize),
    #[error("expected readings from {expected} stages, got {got}")]
    StageCount { expected: usize, got: usize },
    #[error("stage {stage}: expected one reading per GPU ({expected}), got {got}")]
    GpuCount {
        stage: usize,
        expected: usize,
        got: usize,
    },
    #[error("stage {stage} GPU {gpu} reading has {got} entries, expected {expected}")]
    ReadingLength {
        stage: usize,
        gpu: usize,
        expected: usize,
        got: usize,
    },
}

/// How the `MoE` layers split over pipeline stages; one stage without
/// pipeline parallelism.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StageLayout {
    shape: TallyShape,
    ranges: Vec<Range<u32>>,
}

impl StageLayout {
    /// `stage_layers[s]` is the number of `MoE` layers stage `s` owns, in
    /// pipeline order.
    ///
    /// # Errors
    /// A stage with no layers, or counts that do not cover the shape.
    pub fn new(shape: TallyShape, stage_layers: &[u32]) -> Result<Self, StageError> {
        if let Some(s) = stage_layers.iter().position(|&n| n == 0) {
            return Err(StageError::EmptyStage(s));
        }
        let total: u32 = stage_layers.iter().sum();
        if total != shape.num_layers {
            return Err(StageError::LayerSum {
                expected: shape.num_layers,
                got: total,
            });
        }
        let mut start = 0;
        let ranges = stage_layers
            .iter()
            .map(|&n| {
                let range = start..start + n;
                start += n;
                range
            })
            .collect();
        Ok(Self { shape, ranges })
    }

    /// Global `MoE` layer indices stage `stage` owns; its tally row `i` is
    /// global layer `range.start + i`.
    #[must_use]
    pub fn layers(&self, stage: usize) -> Range<u32> {
        self.ranges[stage].clone()
    }

    #[must_use]
    pub fn num_stages(&self) -> usize {
        self.ranges.len()
    }

    /// Joins one reading per GPU from every stage, `stage_readings[s][gpu]`,
    /// into one full-shape reading per GPU for [`crate::Window::push`].
    ///
    /// # Errors
    /// Readings that do not match the layout.
    pub fn assemble(&self, stage_readings: &[Vec<Vec<u64>>]) -> Result<Vec<Vec<u64>>, StageError> {
        if stage_readings.len() != self.ranges.len() {
            return Err(StageError::StageCount {
                expected: self.ranges.len(),
                got: stage_readings.len(),
            });
        }
        let gpus = self.shape.ep_size as usize;
        let spg = self.shape.slots_per_gpu as usize;
        for (stage, (readings, range)) in stage_readings.iter().zip(&self.ranges).enumerate() {
            if readings.len() != gpus {
                return Err(StageError::GpuCount {
                    stage,
                    expected: gpus,
                    got: readings.len(),
                });
            }
            let len = range.len() * spg;
            if let Some((gpu, r)) = readings.iter().enumerate().find(|(_, r)| r.len() != len) {
                return Err(StageError::ReadingLength {
                    stage,
                    gpu,
                    expected: len,
                    got: r.len(),
                });
            }
        }
        Ok((0..gpus)
            .map(|gpu| {
                stage_readings
                    .iter()
                    .flat_map(|stage| stage[gpu].iter().copied())
                    .collect()
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::{BatchMix, Window};

    const SHAPE: TallyShape = TallyShape {
        ep_size: 2,
        slots_per_gpu: 2,
        num_layers: 5,
    };

    /// Full-shape reading of GPU `g`: entry `(layer, slot)` is
    /// `scale * (100 g + 10 layer + slot)`.
    fn full(scale: u64) -> Vec<Vec<u64>> {
        (0..2u64)
            .map(|g| {
                (0..5u64)
                    .flat_map(|l| (0..2u64).map(move |s| scale * (100 * g + 10 * l + s)))
                    .collect()
            })
            .collect()
    }

    /// The same totals as each stage's tally holds them: rows for its own
    /// layers only, indexed from zero.
    fn split(layout: &StageLayout, scale: u64) -> Vec<Vec<Vec<u64>>> {
        let whole = full(scale);
        (0..layout.num_stages())
            .map(|s| {
                let r = layout.layers(s);
                whole
                    .iter()
                    .map(|gpu| gpu[r.start as usize * 2..r.end as usize * 2].to_vec())
                    .collect()
            })
            .collect()
    }

    #[test]
    fn stages_own_contiguous_layer_ranges() {
        let layout = StageLayout::new(SHAPE, &[3, 2]).unwrap();
        assert_eq!(layout.num_stages(), 2);
        assert_eq!(layout.layers(0), 0..3);
        assert_eq!(layout.layers(1), 3..5);
    }

    #[test]
    fn assembled_stages_equal_one_unsplit_reading() {
        let layout = StageLayout::new(SHAPE, &[3, 2]).unwrap();
        assert_eq!(layout.assemble(&split(&layout, 7)).unwrap(), full(7));
        let single = StageLayout::new(SHAPE, &[5]).unwrap();
        assert_eq!(single.assemble(&split(&single, 7)).unwrap(), full(7));
    }

    #[test]
    fn a_window_over_stages_matches_one_without_them() {
        let layout = StageLayout::new(SHAPE, &[1, 2, 2]).unwrap();
        let mut staged = Window::new(SHAPE, 4).unwrap();
        let mut whole = Window::new(SHAPE, 4).unwrap();
        for scale in 1..=3 {
            let reading = layout.assemble(&split(&layout, scale)).unwrap();
            staged.push(&reading, 0, BatchMix::default()).unwrap();
            whole.push(&full(scale), 0, BatchMix::default()).unwrap();
        }
        assert!(staged.rows().eq(whole.rows()));
    }

    #[test]
    fn layouts_must_cover_every_layer() {
        assert_eq!(
            StageLayout::new(SHAPE, &[3, 1]),
            Err(StageError::LayerSum {
                expected: 5,
                got: 4
            })
        );
        assert_eq!(
            StageLayout::new(SHAPE, &[5, 0]),
            Err(StageError::EmptyStage(1))
        );
    }

    #[test]
    fn mismatched_stage_readings_are_refused() {
        let layout = StageLayout::new(SHAPE, &[3, 2]).unwrap();
        let mut readings = split(&layout, 1);
        assert_eq!(
            layout.assemble(&readings[..1]),
            Err(StageError::StageCount {
                expected: 2,
                got: 1
            })
        );
        readings[1].pop();
        assert_eq!(
            layout.assemble(&readings),
            Err(StageError::GpuCount {
                stage: 1,
                expected: 2,
                got: 1
            })
        );
        let mut readings = split(&layout, 1);
        readings[0][1].push(0);
        assert_eq!(
            layout.assemble(&readings),
            Err(StageError::ReadingLength {
                stage: 0,
                gpu: 1,
                expected: 6,
                got: 7
            })
        );
    }
}

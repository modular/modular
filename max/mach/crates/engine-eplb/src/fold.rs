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
//! Folds of rows: per-layer loads by logical expert and by GPU, and the
//! imbalance numbers the gate and the gauges read.

use std::collections::BTreeMap;

use crate::window::{Row, TallyShape, Window};

/// One placement: `phy2log[layer][physical_slot]` is the logical expert the
/// slot serves, the table of the placement file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Placement {
    num_logical_experts: u32,
    phy2log: Vec<Vec<u32>>,
}

impl Placement {
    /// # Errors
    /// A table that does not have one row of `shape.physical_slots()` ids per
    /// layer, or an id at or above `num_logical_experts`.
    pub fn new(
        shape: TallyShape,
        num_logical_experts: u32,
        phy2log: Vec<Vec<u32>>,
    ) -> Result<Self, FoldError> {
        if phy2log.len() != shape.num_layers as usize {
            return Err(FoldError::Placement(format!(
                "{} layers, expected {}",
                phy2log.len(),
                shape.num_layers
            )));
        }
        for (layer, row) in phy2log.iter().enumerate() {
            if row.len() != shape.physical_slots() {
                return Err(FoldError::Placement(format!(
                    "layer {layer} has {} slots, expected {}",
                    row.len(),
                    shape.physical_slots()
                )));
            }
            if let Some(&id) = row.iter().find(|&&id| id >= num_logical_experts) {
                return Err(FoldError::Placement(format!(
                    "layer {layer} names expert {id}, but there are {num_logical_experts}"
                )));
            }
        }
        Ok(Self {
            num_logical_experts,
            phy2log,
        })
    }

    /// The placement with logical expert `e` in physical slot `e` of every
    /// layer, the engine's start without EPLB redundancy.
    ///
    /// # Errors
    /// More physical slots than logical experts would leave slots unnamed.
    pub fn trivial(shape: TallyShape) -> Result<Self, FoldError> {
        let slots = u32::try_from(shape.physical_slots())
            .map_err(|_| FoldError::Placement("too many slots".into()))?;
        Self::new(
            shape,
            slots,
            vec![(0..slots).collect(); shape.num_layers as usize],
        )
    }

    #[must_use]
    pub fn num_logical_experts(&self) -> u32 {
        self.num_logical_experts
    }
}

/// Placements by generation, so every row folds through the table it was
/// counted under.
#[derive(Clone, Debug, Default)]
pub struct Placements(BTreeMap<u64, Placement>);

impl Placements {
    pub fn insert(&mut self, generation: u64, placement: Placement) {
        self.0.insert(generation, placement);
    }

    /// Drops every placement older than `generation`, once no row needs them.
    pub fn retain_from(&mut self, generation: u64) {
        self.0.retain(|&g, _| g >= generation);
    }

    fn get(&self, generation: u64) -> Result<&Placement, FoldError> {
        self.0
            .get(&generation)
            .ok_or(FoldError::UnknownGeneration(generation))
    }
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum FoldError {
    #[error("invalid EPLB placement: {0}")]
    Placement(String),
    #[error("no placement recorded for generation {0}")]
    UnknownGeneration(u64),
    #[error("rows disagree on the number of logical experts: {0} and {1}")]
    LogicalExperts(u32, u32),
}

/// Tokens per logical expert and per GPU of every layer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loads {
    /// `[layer][logical_expert]`, replicas summed.
    pub logical: Vec<Vec<u64>>,
    /// `[layer][gpu]`.
    pub gpu: Vec<Vec<u64>>,
    pub mix_prefill_tokens: u64,
    pub mix_decode_tokens: u64,
    pub mix_draft_tokens: u64,
    pub mix_padding_tokens: u64,
}

impl Loads {
    fn zeroed(shape: TallyShape, num_logical_experts: u32) -> Self {
        let layers = shape.num_layers as usize;
        Self {
            logical: vec![vec![0; num_logical_experts as usize]; layers],
            gpu: vec![vec![0; shape.ep_size as usize]; layers],
            mix_prefill_tokens: 0,
            mix_decode_tokens: 0,
            mix_draft_tokens: 0,
            mix_padding_tokens: 0,
        }
    }

    fn add(&mut self, shape: TallyShape, row: &Row, placement: &Placement) {
        let spg = shape.slots_per_gpu as usize;
        for (layer, (logical, gpu)) in self.logical.iter_mut().zip(&mut self.gpu).enumerate() {
            for (slot, (&count, &expert)) in row
                .layer(layer)
                .iter()
                .zip(&placement.phy2log[layer])
                .enumerate()
            {
                logical[expert as usize] += count;
                gpu[slot / spg] += count;
            }
        }
        self.mix_prefill_tokens += row.mix.prefill_tokens;
        self.mix_decode_tokens += row.mix.decode_tokens;
        self.mix_draft_tokens += row.mix.draft_tokens;
        self.mix_padding_tokens += row.mix.padding_tokens;
    }

    /// Per-layer imbalance and the layer average of balancedness.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn summary(&self) -> Summary {
        let layers: Vec<LayerStats> = self
            .logical
            .iter()
            .zip(&self.gpu)
            .map(|(logical, gpu)| LayerStats {
                tokens: gpu.iter().sum(),
                expert_imbalance: max_over_mean(logical),
                gpu_imbalance: max_over_mean(gpu),
            })
            .collect();
        let balancedness = if layers.is_empty() {
            1.0
        } else {
            layers.iter().map(|l| 1.0 / l.gpu_imbalance).sum::<f64>() / layers.len() as f64
        };
        Summary {
            layers,
            balancedness,
        }
    }
}

/// Max over mean; an all-zero layer counts as balanced (1.0), since there is
/// nothing to move.
#[allow(clippy::cast_precision_loss)]
fn max_over_mean(values: &[u64]) -> f64 {
    let total: u64 = values.iter().sum();
    if total == 0 {
        return 1.0;
    }
    let max = values.iter().copied().max().unwrap_or(0);
    max as f64 * values.len() as f64 / total as f64
}

#[derive(Clone, Debug, PartialEq)]
pub struct LayerStats {
    pub tokens: u64,
    /// Max over mean of tokens per logical expert: the traffic skew EPLB
    /// fights.
    pub expert_imbalance: f64,
    /// Max over mean of tokens per GPU: how well the placement absorbs the
    /// skew, the gate's pre-check.
    pub gpu_imbalance: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Summary {
    pub layers: Vec<LayerStats>,
    /// Mean over layers of mean-over-max tokens per GPU, in (0, 1]; 1 is a
    /// perfectly even spread.
    pub balancedness: f64,
}

impl Window {
    /// Loads of the latest row, or `None` before the first row.
    ///
    /// # Errors
    /// The row's generation has no recorded placement.
    pub fn fold_latest(&self, placements: &Placements) -> Result<Option<Loads>, FoldError> {
        self.latest()
            .map(|row| self.fold(std::iter::once(row), placements))
            .transpose()
    }

    /// Loads summed over every row in the window, each through its own
    /// placement, or `None` while the window is empty.
    ///
    /// # Errors
    /// A row's generation has no recorded placement, or two rows' placements
    /// disagree on the number of logical experts.
    pub fn fold_window(&self, placements: &Placements) -> Result<Option<Loads>, FoldError> {
        if self.rows().len() == 0 {
            return Ok(None);
        }
        self.fold(self.rows(), placements).map(Some)
    }

    fn fold<'a>(
        &self,
        rows: impl Iterator<Item = &'a Row>,
        placements: &Placements,
    ) -> Result<Loads, FoldError> {
        let shape = self.shape();
        let mut loads: Option<(u32, Loads)> = None;
        for row in rows {
            let placement = placements.get(row.generation)?;
            let n = placement.num_logical_experts;
            let (expected, acc) = loads.get_or_insert_with(|| (n, Loads::zeroed(shape, n)));
            if *expected != n {
                return Err(FoldError::LogicalExperts(*expected, n));
            }
            acc.add(shape, row, placement);
        }
        Ok(loads
            .map(|(_, l)| l)
            .expect("caller passes at least one row"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::window::BatchMix;

    /// Two GPUs with two slots each, one layer: physical slots 0..4.
    const SHAPE: TallyShape = TallyShape {
        ep_size: 2,
        slots_per_gpu: 2,
        num_layers: 1,
    };

    fn reading_pair(gpu0: [u64; 2], gpu1: [u64; 2]) -> Vec<Vec<u64>> {
        vec![gpu0.to_vec(), gpu1.to_vec()]
    }

    fn window_with(rows: &[(u64, [u64; 4], BatchMix)]) -> Window {
        let mut w = Window::new(SHAPE, 8).unwrap();
        let mut total = [0u64; 4];
        w.push(&reading_pair([0, 0], [0, 0]), 0, BatchMix::default())
            .unwrap();
        for (generation, delta, mix) in rows {
            for (t, d) in total.iter_mut().zip(delta) {
                *t += d;
            }
            w.push(
                &reading_pair([total[0], total[1]], [total[2], total[3]]),
                *generation,
                *mix,
            )
            .unwrap();
        }
        w
    }

    /// Three logical experts; expert 0 is replicated in slots 0 and 3.
    fn replicated() -> Placement {
        Placement::new(SHAPE, 3, vec![vec![0, 1, 2, 0]]).unwrap()
    }

    fn book(entries: Vec<(u64, Placement)>) -> Placements {
        let mut p = Placements::default();
        for (g, placement) in entries {
            p.insert(g, placement);
        }
        p
    }

    #[test]
    fn replicas_sum_into_their_logical_expert() {
        let w = window_with(&[(1, [5, 3, 2, 7], BatchMix::default())]);
        let loads = w
            .fold_latest(&book(vec![(1, replicated())]))
            .unwrap()
            .unwrap();
        assert_eq!(loads.logical, vec![vec![12, 3, 2]]);
        assert_eq!(loads.gpu, vec![vec![8, 9]]);
    }

    #[test]
    fn imbalance_is_max_over_mean() {
        let w = window_with(&[(1, [5, 3, 2, 7], BatchMix::default())]);
        let s = w
            .fold_latest(&book(vec![(1, replicated())]))
            .unwrap()
            .unwrap()
            .summary();
        let layer = &s.layers[0];
        assert_eq!(layer.tokens, 17);
        // Logical [12, 3, 2]: mean 17/3.
        assert!((layer.expert_imbalance - 36.0 / 17.0).abs() < 1e-12);
        // GPU [8, 9]: mean 8.5.
        assert!((layer.gpu_imbalance - 18.0 / 17.0).abs() < 1e-12);
        assert!((s.balancedness - 17.0 / 18.0).abs() < 1e-12);
    }

    #[test]
    fn an_idle_layer_counts_as_balanced() {
        let w = window_with(&[(1, [0, 0, 0, 0], BatchMix::default())]);
        let s = w
            .fold_latest(&book(vec![(1, replicated())]))
            .unwrap()
            .unwrap()
            .summary();
        for x in [
            s.layers[0].expert_imbalance,
            s.layers[0].gpu_imbalance,
            s.balancedness,
        ] {
            assert!((x - 1.0).abs() < 1e-12, "{x}");
        }
    }

    #[test]
    fn each_row_folds_through_its_own_generation() {
        let mix = |p, d, k| BatchMix {
            prefill_tokens: p,
            decode_tokens: d,
            draft_tokens: k,
            padding_tokens: 0,
        };
        let w = window_with(&[
            (1, [5, 3, 2, 7], mix(10, 0, 0)),
            (2, [1, 1, 4, 0], mix(0, 3, 21)),
        ]);
        // Generation 2 swaps experts 1 and 2 between slots 1 and 2.
        let swapped = Placement::new(SHAPE, 3, vec![vec![0, 2, 1, 0]]).unwrap();
        let placements = book(vec![(1, replicated()), (2, swapped)]);
        let loads = w.fold_window(&placements).unwrap().unwrap();
        // Row 1: [12, 3, 2]; row 2 through the swap: expert 1 gets slot 2's 4,
        // expert 2 gets slot 1's 1.
        assert_eq!(loads.logical, vec![vec![13, 7, 3]]);
        assert_eq!(loads.gpu, vec![vec![10, 13]]);
        assert_eq!(loads.mix_prefill_tokens, 10);
        assert_eq!(loads.mix_decode_tokens, 3);
        assert_eq!(loads.mix_draft_tokens, 21);
        let latest = w.fold_latest(&placements).unwrap().unwrap();
        assert_eq!(latest.logical, vec![vec![1, 4, 1]]);
    }

    #[test]
    fn an_unrecorded_generation_is_an_error() {
        let w = window_with(&[(7, [1, 1, 1, 1], BatchMix::default())]);
        assert_eq!(
            w.fold_window(&book(vec![(1, replicated())])),
            Err(FoldError::UnknownGeneration(7))
        );
    }

    #[test]
    fn retained_placements_still_fold_newer_rows() {
        let w = window_with(&[(2, [1, 1, 1, 1], BatchMix::default())]);
        let mut placements = book(vec![(1, replicated()), (2, replicated())]);
        placements.retain_from(2);
        assert!(w.fold_window(&placements).unwrap().is_some());
        placements.retain_from(3);
        assert_eq!(
            w.fold_window(&placements),
            Err(FoldError::UnknownGeneration(2))
        );
    }

    #[test]
    fn rows_must_agree_on_the_logical_expert_count() {
        let w = window_with(&[
            (1, [1, 1, 1, 1], BatchMix::default()),
            (2, [1, 1, 1, 1], BatchMix::default()),
        ]);
        let four = Placement::new(SHAPE, 4, vec![vec![0, 1, 2, 3]]).unwrap();
        assert_eq!(
            w.fold_window(&book(vec![(1, replicated()), (2, four)])),
            Err(FoldError::LogicalExperts(3, 4))
        );
    }

    #[test]
    fn an_empty_window_folds_to_none() {
        let w = window_with(&[]);
        assert_eq!(w.fold_window(&Placements::default()), Ok(None));
        assert_eq!(w.fold_latest(&Placements::default()), Ok(None));
    }

    #[test]
    fn the_trivial_placement_is_the_identity() {
        let p = Placement::trivial(SHAPE).unwrap();
        assert_eq!(p.num_logical_experts(), 4);
        let w = window_with(&[(0, [4, 3, 2, 1], BatchMix::default())]);
        let loads = w.fold_latest(&book(vec![(0, p)])).unwrap().unwrap();
        assert_eq!(loads.logical, vec![vec![4, 3, 2, 1]]);
    }

    #[test]
    fn malformed_placements_are_refused() {
        assert!(matches!(
            Placement::new(SHAPE, 3, vec![]),
            Err(FoldError::Placement(_))
        ));
        assert!(matches!(
            Placement::new(SHAPE, 3, vec![vec![0, 1, 2]]),
            Err(FoldError::Placement(_))
        ));
        assert!(matches!(
            Placement::new(SHAPE, 3, vec![vec![0, 1, 2, 3]]),
            Err(FoldError::Placement(_))
        ));
    }
}

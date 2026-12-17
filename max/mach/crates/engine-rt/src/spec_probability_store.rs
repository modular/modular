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
//! Device-resident sampled-draft distributions, keyed by request identity.

use std::collections::{HashMap, HashSet};

use engine_core::{
    Dtype, ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle, phase, phase::Phase,
    ready_batch::SequenceInfo, request::RequestId,
};

use crate::kv_leaves::KvSrc;

/// First output index containing a saved proposal distribution.
pub(crate) const FIRST_DISTRIBUTIONS_OUTPUT: usize = 3;

/// Free bytes a device keeps beyond save tensors and capture-map allocation
/// checks, for the next forward's transient allocations.
pub(crate) const SAVE_HEADROOM_BYTES: usize = 512 << 20;

/// A sampled-proposal step returned no distributions.
#[derive(Debug)]
pub struct MissingDistributions;

/// Returns whether a request is in the batch or still owns KV pages.
pub(crate) fn live_requests<'a>(
    batch: &'a ReadyBatch,
    holds_kv: impl Fn(RequestId) -> bool + 'a,
) -> impl Fn(RequestId) -> bool + 'a {
    let ids: HashSet<RequestId> = batch
        .sequences
        .iter()
        .filter(|seq| !seq.is_padding)
        .map(|seq| seq.id)
        .collect();
    move |id| ids.contains(&id) || holds_kv(id)
}

/// Proposal source for one execution row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreRow {
    Decode(RequestId),
    Prefill,
    Padding,
    /// A decode row whose drafts are not the ones its saved distribution
    /// proposed, such as drafts the scheduler corrected or filled. It
    /// restores zeros, so the graph verifies them with the exact argmax test.
    Redrafted,
}

/// How one restored row counts toward the store's populations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Count {
    Hit,
    Miss,
    Prefill,
    Padding,
}

/// Keeps proposals across captured-output reuse.
pub struct SpecProbabilityStore {
    rows: HashMap<RequestId, Saved>,
    steps: [StepBuffer; 2],
    next_step: usize,
    k: usize,
    vocab: usize,
    dtype: Dtype,
    row_bytes: usize,
    device: usize,
}
enum Saved {
    Own(TensorHandle),
    Step { buffer: usize, row: usize },
}

#[derive(Default)]
struct StepBuffer {
    tensor: Option<TensorHandle>,
    rows: usize,
}

impl SpecProbabilityStore {
    #[must_use]
    pub fn new(k: usize, vocab: usize, dtype: Dtype) -> Self {
        Self::on_device(k, vocab, dtype, 0)
    }

    #[must_use]
    pub fn on_device(k: usize, vocab: usize, dtype: Dtype, device: usize) -> Self {
        assert!(k > 0 && vocab > 0);
        assert!(matches!(dtype, Dtype::Bfloat16 | Dtype::Float32));
        Self {
            rows: HashMap::new(),
            steps: Default::default(),
            next_step: 0,
            k,
            vocab,
            dtype,
            row_bytes: k
                .checked_mul(vocab)
                .and_then(|n| n.checked_mul(dtype.size_bytes()))
                .expect("proposal distribution size fits usize"),
            device,
        }
    }

    /// How many of `ids` a save allocates a tensor of their own for: every row
    /// the store does not hold yet.
    fn own_rows(&self, ids: impl IntoIterator<Item = RequestId>) -> usize {
        ids.into_iter()
            .filter(|id| !matches!(self.rows.get(id), Some(Saved::Own(_))))
            .count()
    }

    /// Copies one held row's distribution into its own backing, as its own
    /// submit.
    fn copy_row(
        &self,
        rt: &mut dyn RuntimeBridge,
        id: RequestId,
        src: &TensorHandle,
        src_offset: usize,
    ) {
        let Saved::Own(dst) = &self.rows[&id] else {
            unreachable!("step rows are not owned")
        };
        rt.copy_tensor_range(dst, 0, src, src_offset, self.row_bytes);
    }

    /// Rows the store holds, which the tests bound: a released request's row
    /// must not accumulate.
    #[cfg(test)]
    fn held_rows(&self) -> usize {
        self.rows.len()
    }

    fn check_tensor(
        &self,
        rt: &dyn RuntimeBridge,
        tensor: &TensorHandle,
        rows: usize,
        positions: usize,
    ) {
        assert_eq!(rt.tensor_dtype(tensor), self.dtype);
        assert_eq!(
            rt.tensor_num_elements(tensor),
            rows * positions * self.vocab
        );
    }

    fn alloc(&self, rt: &mut dyn RuntimeBridge, rows: usize) -> TensorHandle {
        let mut shape = vec![
            i64::try_from(self.k).expect("K fits i64"),
            i64::try_from(self.vocab).expect("vocab fits i64"),
        ];
        if rows > 1 {
            shape.insert(0, i64::try_from(rows).expect("rows fit i64"));
        }
        // A restore reads only rows a save copied in, so the store needs no zeros.
        rt.alloc_gpu_tensor_uninitialized_on(
            "_spec_saved_probabilities",
            &shape,
            self.dtype,
            self.device,
        )
    }

    pub fn save(&mut self, rt: &mut dyn RuntimeBridge, ids: &[RequestId], output: &TensorHandle) {
        self.check_tensor(rt, output, ids.len(), self.k);
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), ids.len());
        for (row, id) in ids.iter().enumerate() {
            if !matches!(self.rows.get(id), Some(Saved::Own(_))) {
                let saved = Saved::Own(self.alloc(rt, 1));
                self.rows.insert(*id, saved);
            }
            self.copy_row(rt, *id, output, row * self.row_bytes);
        }
    }

    pub fn save_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        output: &TensorHandle,
    ) {
        self.check_tensor(rt, output, ids.len(), self.k);
        let saved: HashSet<_> = ids.iter().copied().collect();
        assert_eq!(saved.len(), ids.len());
        let buffer = self.next_step;
        self.next_step = 1 - buffer;
        let stale: Vec<(RequestId, usize)> = self
            .rows
            .iter()
            .filter_map(|(id, at)| match at {
                Saved::Step { buffer: b, row } if *b == buffer && !saved.contains(id) => {
                    Some((*id, *row))
                }
                _ => None,
            })
            .collect();
        for (id, row) in stale {
            let own = Saved::Own(self.alloc(rt, 1));
            self.rows.insert(id, own);
            let source = self.steps[buffer]
                .tensor
                .as_ref()
                .expect("a saved row's buffer");
            self.copy_row(rt, id, source, row * self.row_bytes);
        }
        if self.steps[buffer].rows < ids.len() {
            self.steps[buffer] = StepBuffer {
                tensor: Some(self.alloc(rt, ids.len().max(2))),
                rows: ids.len().max(2),
            };
        }
        let tensor = self.steps[buffer].tensor.as_ref().expect("allocated above");
        rt.copy_tensor_range(tensor, 0, output, 0, ids.len() * self.row_bytes);
        for (row, id) in ids.iter().enumerate() {
            self.rows.insert(*id, Saved::Step { buffer, row });
        }
    }

    #[must_use]
    pub fn save_step_bytes(&self, ids: &[RequestId]) -> usize {
        let buffer = self.next_step;
        let saved: HashSet<_> = ids.iter().collect();
        let moved: Vec<RequestId> = self
            .rows
            .iter()
            .filter(|(id, at)| {
                matches!(at, Saved::Step { buffer: b, .. } if *b == buffer) && !saved.contains(id)
            })
            .map(|(id, _)| *id)
            .collect();
        let grown = if self.steps[buffer].rows < ids.len() {
            ids.len().max(2)
        } else {
            0
        };
        (self.own_rows(moved) + grown) * self.row_bytes
    }

    #[must_use]
    pub fn save_bytes(&self, ids: &[RequestId]) -> usize {
        self.own_rows(ids.iter().copied()) * self.row_bytes
    }

    /// Restores saved proposals and zeroes rows without a matching proposal.
    #[cfg(test)]
    fn restore_rows(&self, rt: &mut dyn RuntimeBridge, rows: &[RestoreRow], input: &TensorHandle) {
        self.restore_into(rt, rows, input, self.k, None);
    }

    fn restore_into(
        &self,
        rt: &mut dyn RuntimeBridge,
        rows: &[RestoreRow],
        input: &TensorHandle,
        positions: usize,
        mut zeroed: Option<&mut ZeroedRows>,
    ) {
        assert!(
            positions > 0 && positions <= self.k,
            "a restore copies one to K positions"
        );
        let row_bytes = positions
            .checked_mul(self.vocab)
            .and_then(|n| n.checked_mul(self.dtype.size_bytes()))
            .expect("restore row size fits usize");
        self.check_tensor(rt, input, rows.len(), positions);
        // (source, source offset, destination offset, bytes); no source zeroes.
        let mut runs: Vec<(Option<&TensorHandle>, usize, usize, usize)> = Vec::new();
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut padding = 0u64;
        let mut prefills = 0u64;
        for (row, &kind) in rows.iter().enumerate() {
            let saved = match kind {
                RestoreRow::Decode(id) => self.rows.get(&id),
                RestoreRow::Prefill | RestoreRow::Padding | RestoreRow::Redrafted => None,
            };
            let (source, offset) = match saved {
                Some(Saved::Own(tensor)) => (Some(tensor), 0),
                Some(Saved::Step { buffer, row }) => {
                    (self.steps[*buffer].tensor.as_ref(), row * self.row_bytes)
                }
                None => (None, 0),
            };
            match Self::count_of(kind, source.is_some()) {
                Count::Hit => hits += 1,
                Count::Miss => misses += 1,
                Count::Prefill => prefills += 1,
                Count::Padding => padding += 1,
            }
            if let Some(zeroed) = zeroed.as_deref_mut() {
                let unchanged = source.is_none() && zeroed.is_zero(row, row_bytes);
                zeroed.record(row, row_bytes, source.is_none());
                if unchanged {
                    continue;
                }
            }
            let dst = row * row_bytes;
            // A partial-row source copy reads a stride of K positions, so it
            // never joins the next row's; zero runs still merge.
            let mergeable = source.is_none() || positions == self.k;
            if let Some(last) = runs.last_mut() {
                let same = match (last.0, source) {
                    (Some(a), Some(b)) => std::ptr::eq(a, b) && last.1 + last.3 == offset,
                    (None, None) => true,
                    _ => false,
                };
                if mergeable && same && last.2 + last.3 == dst {
                    last.3 += row_bytes;
                    continue;
                }
            }
            runs.push((source, offset, dst, row_bytes));
        }
        for (source, offset, dst, len) in runs {
            match source {
                Some(source) => rt.copy_tensor_range(input, dst, source, offset, len),
                None => rt.zero_tensor_range(input, dst, len),
            }
        }
        engine_telemetry::metrics::record_spec_store_rows(hits, misses);
        engine_telemetry::metrics::record_spec_store_padding_rows(padding);
        engine_telemetry::metrics::record_spec_store_prefill_rows(prefills);
    }

    /// How a restored row counts: a hit, a miss, or one of the row kinds the
    /// decode populations exclude.
    fn count_of(kind: RestoreRow, source: bool) -> Count {
        match kind {
            RestoreRow::Decode(_) if source => Count::Hit,
            RestoreRow::Decode(_) | RestoreRow::Redrafted => Count::Miss,
            RestoreRow::Prefill => Count::Prefill,
            RestoreRow::Padding => Count::Padding,
        }
    }

    #[must_use]
    pub fn rows_to_restore(rows: &[SequenceInfo]) -> Vec<RestoreRow> {
        rows.iter()
            .map(|seq| {
                if seq.is_padding {
                    RestoreRow::Padding
                } else if seq.is_prefilling {
                    RestoreRow::Prefill
                } else {
                    RestoreRow::Decode(seq.id)
                }
            })
            .collect()
    }

    #[must_use]
    pub fn unheld_id(row: usize) -> RequestId {
        RequestId(u64::MAX - (1 << 32) + u64::try_from(row).expect("row fits u64"))
    }

    /// Request key for each row, using an unheld key for padding.
    #[must_use]
    pub fn row_ids(rows: &[SequenceInfo]) -> Vec<RequestId> {
        rows.iter()
            .enumerate()
            .map(|(row, seq)| {
                if seq.is_padding {
                    Self::unheld_id(row)
                } else {
                    seq.id
                }
            })
            .collect()
    }

    pub fn retain(&mut self, mut live: impl FnMut(RequestId) -> bool) {
        self.rows.retain(|id, _| live(*id));
    }
}

/// The rows of a restore target that hold zeros, kept by the target's owner
/// across restores so a restore skips a row it would zero again. It stays
/// exact only while restores are the target's one writer.
#[derive(Debug)]
pub(crate) struct ZeroedRows {
    row_bytes: usize,
    zero: Vec<bool>,
}

impl ZeroedRows {
    /// `rows` rows of `row_bytes` each, all zero, as a zeroed allocation
    /// leaves them.
    pub(crate) fn all_zero(rows: usize, row_bytes: usize) -> Self {
        Self {
            row_bytes,
            zero: vec![true; rows],
        }
    }

    fn is_zero(&self, row: usize, row_bytes: usize) -> bool {
        row_bytes == self.row_bytes && self.zero.get(row).copied().unwrap_or(false)
    }

    /// Records whether a restore of `row_bytes` rows leaves `row` zero. A
    /// different row size forgets every row, whose bytes no longer line up.
    fn record(&mut self, row: usize, row_bytes: usize, zero: bool) {
        if row_bytes != self.row_bytes {
            self.row_bytes = row_bytes;
            self.zero.fill(false);
        }
        if row >= self.zero.len() {
            self.zero.resize(row + 1, false);
        }
        self.zero[row] = zero;
    }
}

/// Proposal stores on device 0 or on each replica's leader.
pub struct ProposalStores {
    stores: Vec<SpecProbabilityStore>,
    per_replica: bool,
}

impl ProposalStores {
    #[must_use]
    pub fn on_device0(k: usize, vocab: usize, dtype: Dtype) -> Self {
        Self {
            stores: vec![SpecProbabilityStore::new(k, vocab, dtype)],
            per_replica: false,
        }
    }

    /// One store per replica on its leader; requires at least two replicas.
    #[must_use]
    pub fn per_replica(k: usize, vocab: usize, dtype: Dtype, leaders: &[usize]) -> Self {
        assert!(
            leaders.len() >= 2,
            "a per-replica proposal store needs two or more replicas, got {}",
            leaders.len()
        );
        Self {
            stores: leaders
                .iter()
                .map(|&device| SpecProbabilityStore::on_device(k, vocab, dtype, device))
                .collect(),
            per_replica: true,
        }
    }

    fn parts<'a, T>(
        &self,
        ids: &'a [T],
        splits: &[usize],
    ) -> impl Iterator<Item = (usize, &'a [T])> {
        let per_replica = self.per_replica;
        let stores = self.stores.len();
        if per_replica {
            assert_eq!(splits.len(), stores + 1, "one row bound per replica");
            assert_eq!(splits[stores], ids.len(), "bounds cover the rows");
        }
        (0..stores).map(move |r| {
            let rows = if per_replica {
                &ids[splits[r]..splits[r + 1]]
            } else {
                ids
            };
            (r, rows)
        })
    }

    /// Saves each store's rows from its matching output tensor.
    pub fn save(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        splits: &[usize],
        outputs: &[&TensorHandle],
    ) {
        assert_eq!(outputs.len(), self.stores.len());
        let parts: Vec<_> = self.parts(ids, splits).collect();
        for (r, rows) in parts {
            if !rows.is_empty() {
                self.stores[r].save(rt, rows, outputs[r]);
            }
        }
    }

    /// Saves each store's decode step.
    pub fn save_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        splits: &[usize],
        outputs: &[&TensorHandle],
    ) {
        assert_eq!(outputs.len(), self.stores.len());
        let parts: Vec<_> = self.parts(ids, splits).collect();
        for (r, rows) in parts {
            if !rows.is_empty() {
                self.stores[r].save_step(rt, rows, outputs[r]);
            }
        }
    }

    #[must_use]
    pub fn save_bytes(
        &self,
        ids: &[RequestId],
        splits: &[usize],
        decode: bool,
    ) -> Vec<(usize, usize)> {
        self.parts(ids, splits)
            .filter(|(_, rows)| !rows.is_empty())
            .map(|(r, rows)| {
                let store = &self.stores[r];
                let bytes = if decode {
                    store.save_step_bytes(rows)
                } else {
                    store.save_bytes(rows)
                };
                (store.device, bytes)
            })
            .collect()
    }

    #[cfg(test)]
    pub(crate) fn restore_rows(
        &self,
        rt: &mut dyn RuntimeBridge,
        rows: &[RestoreRow],
        splits: &[usize],
        inputs: &[&TensorHandle],
    ) {
        assert_eq!(inputs.len(), self.stores.len());
        for (r, rows) in self.parts(rows, splits) {
            if !rows.is_empty() {
                self.stores[r].restore_rows(rt, rows, inputs[r]);
            }
        }
    }

    /// Restores each store's rows, skipping the rows each input's `zeroed`
    /// records as zero.
    pub(crate) fn restore_rows_skipping_zeroed(
        &self,
        rt: &mut dyn RuntimeBridge,
        rows: &[RestoreRow],
        splits: &[usize],
        inputs: &[&TensorHandle],
        zeroed: &mut [&mut ZeroedRows],
    ) {
        assert_eq!(inputs.len(), self.stores.len());
        assert_eq!(zeroed.len(), self.stores.len());
        for (r, rows) in self.parts(rows, splits) {
            if rows.is_empty() {
                continue;
            }
            self.restore_store_rows_skipping_zeroed(
                rt,
                r,
                rows,
                inputs[r],
                self.stores[r].k,
                &mut *zeroed[r],
            );
        }
    }

    /// Restores one store's rows into its input: under the per-replica
    /// layout `rows` are that replica's own, as its input holds them.
    /// Copies only the leading `positions` of each row's saved
    /// distribution into an input of `[rows, positions, vocab]`.
    pub fn restore_store_rows(
        &self,
        rt: &mut dyn RuntimeBridge,
        store: usize,
        rows: &[RestoreRow],
        input: &TensorHandle,
        positions: usize,
    ) {
        self.restore_store_rows_into(rt, store, rows, input, positions, None);
    }

    /// Restores leading positions in one store and skips rows tracked as zero.
    pub(crate) fn restore_store_rows_skipping_zeroed(
        &self,
        rt: &mut dyn RuntimeBridge,
        store: usize,
        rows: &[RestoreRow],
        input: &TensorHandle,
        positions: usize,
        zeroed: &mut ZeroedRows,
    ) {
        self.restore_store_rows_into(rt, store, rows, input, positions, Some(zeroed));
    }

    fn restore_store_rows_into(
        &self,
        rt: &mut dyn RuntimeBridge,
        store: usize,
        rows: &[RestoreRow],
        input: &TensorHandle,
        positions: usize,
        zeroed: Option<&mut ZeroedRows>,
    ) {
        if !rows.is_empty() {
            self.stores[store].restore_into(rt, rows, input, positions, zeroed);
        }
    }

    pub fn retain(&mut self, mut live: impl FnMut(RequestId) -> bool) {
        for store in &mut self.stores {
            store.retain(&mut live);
        }
    }

    /// Rows the stores hold, across replicas.
    #[cfg(test)]
    pub(crate) fn held_rows(&self) -> usize {
        self.stores
            .iter()
            .map(SpecProbabilityStore::held_rows)
            .sum()
    }

    pub fn release_finished(&mut self, kv: KvSrc<'_>, batch: &ReadyBatch) {
        self.release_unless(batch, |id| kv.holds_kv(id));
    }

    fn release_unless(&mut self, batch: &ReadyBatch, holds_kv: impl Fn(RequestId) -> bool) {
        self.retain(live_requests(batch, holds_kv));
    }

    /// Saves a step's distributions before a replay can overwrite its outputs.
    /// `first` is the output index the distributions start at.
    pub fn save_outputs(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        splits: &[usize],
        outputs: &mut TensorMapHandle,
        decode: bool,
        first: usize,
    ) -> Result<(), MissingDistributions> {
        let tensors: Vec<_> = (0..self.stores.len())
            .map(|r| rt.get_tensor_from_map(outputs, &format!("output{}", first + r)))
            .collect();
        if tensors.iter().any(TensorHandle::is_null) {
            return Err(MissingDistributions);
        }
        let tensors: Vec<_> = tensors.iter().collect();
        if decode {
            self.save_step(rt, ids, splits, &tensors);
        } else {
            self.save(rt, ids, splits, &tensors);
        }
        Ok(())
    }

    /// Syncs before a save if stream-ordered frees have not returned to the pool.
    pub fn prepare_save(
        &self,
        rt: &mut dyn RuntimeBridge,
        ids: &[RequestId],
        splits: &[usize],
        decode: bool,
    ) {
        let need = self.save_bytes(ids, splits, decode);
        if need.iter().any(|&(device, bytes)| {
            bytes > 0 && rt.free_gpu_memory_bytes_on(device) < bytes + SAVE_HEADROOM_BYTES
        }) {
            phase!(Phase::ExecGpuWait);
            phase!(Phase::ExecDeviceSync);
            rt.synchronize_devices();
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_core::test_util::FakeBridge;

    use super::*;

    /// A partial-width restore copies each row's leading positions only, one
    /// range per row; a whole-row restore still merges runs.
    #[test]
    fn a_narrow_restore_copies_each_rows_leading_positions() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        store.save_step(&mut rt, &ids(&[1, 2]), &output);
        let saved = &rt.copy_tensor_range_calls()[0].dst_id;

        let narrow = rt.alloc_gpu_tensor("probs2", &[2, 2, 7], Dtype::Bfloat16);
        store.restore_into(&mut rt, &decode_rows(&[1, 2]), &narrow, 2, None);
        let restored = &rt.copy_tensor_range_calls()[1..];
        assert_eq!(restored.len(), 2, "a partial-row copy never spans rows");
        assert_eq!(
            (
                restored[0].src_offset,
                restored[0].dst_offset,
                restored[0].byte_len
            ),
            (0, 0, 2 * 7 * 2)
        );
        assert_eq!(
            (
                restored[1].src_offset,
                restored[1].dst_offset,
                restored[1].byte_len
            ),
            (ROW, 2 * 7 * 2, 2 * 7 * 2)
        );
        assert!(restored.iter().all(|c| c.src_id == *saved));

        let whole = rt.alloc_gpu_tensor("probs3", &[2, 3, 7], Dtype::Bfloat16);
        store.restore_rows(&mut rt, &decode_rows(&[1, 2]), &whole);
        let merged = &rt.copy_tensor_range_calls()[3..];
        assert_eq!(merged.len(), 1, "whole rows still copy as one run");
        assert_eq!(merged[0].byte_len, 2 * ROW);
    }

    /// The estimates name exactly what a save would allocate, so the caller
    /// can make room first.
    #[test]
    fn save_estimates_count_the_tensors_a_save_allocates() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let row = 3 * 7 * 2;
        let ids = [RequestId(1), RequestId(2), RequestId(3)];
        let output = rt.alloc_gpu_tensor("output3", &[3, 3, 7], Dtype::Bfloat16);
        assert_eq!(store.save_bytes(&ids), 3 * row);
        assert_eq!(store.save_step_bytes(&ids), 3 * row, "a first step buffer");
        store.save_step(&mut rt, &ids, &output);
        assert_eq!(store.save_bytes(&ids[..1]), row);
        // The other buffer's first use allocates; its later reuse does not.
        assert_eq!(store.save_step_bytes(&ids), 3 * row);
        store.save_step(&mut rt, &ids, &output);
        assert_eq!(store.save_step_bytes(&ids), 0);
        // A row the reused buffer still holds for a request outside the step
        // moves out: request 3 sits in the second buffer until its next reuse.
        let two = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        assert_eq!(store.save_step_bytes(&ids[..2]), 0);
        store.save_step(&mut rt, &ids[..2], &two);
        assert_eq!(store.save_step_bytes(&ids[..2]), row);
        store.save_step(&mut rt, &ids[..2], &two);
        assert_eq!(store.save_bytes(&ids), 2 * row);
    }

    #[test]
    fn saved_rows_survive_capture_reuse_and_follow_request_reordering() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        store.save(&mut rt, &[RequestId(10), RequestId(20)], &output);
        let saved = rt.copy_tensor_range_calls();
        assert_eq!(saved.len(), 2);
        assert_eq!(saved[0].src_offset, 0);
        assert_eq!(saved[1].src_offset, 42);
        assert_ne!(saved[0].dst_id, saved[0].src_id);
        assert_ne!(saved[1].dst_id, saved[1].src_id);

        let input = rt.alloc_gpu_tensor("probabilities", &[3, 3, 7], Dtype::Bfloat16);
        store.restore_rows(&mut rt, &decode_rows(&[20, 30, 10]), &input);
        let copies = rt.copy_tensor_range_calls();
        assert_eq!(copies[2].src_id, saved[1].dst_id);
        assert_eq!(copies[2].dst_offset, 0);
        assert_eq!(copies[3].src_id, saved[0].dst_id);
        assert_eq!(copies[3].dst_offset, 84);
        assert_eq!(rt.zero_tensor_range_calls()[0].byte_offset, 42);
        assert_eq!(rt.copy_to_tensor_calls().len(), 0);

        store.retain(|id| id == RequestId(10));
        assert_eq!(store.rows.len(), 1);
    }

    const ROW: usize = 3 * 7 * 2;

    fn ids(raw: &[u64]) -> Vec<RequestId> {
        raw.iter().copied().map(RequestId).collect()
    }

    fn decode_rows(raw: &[u64]) -> Vec<RestoreRow> {
        ids(raw).into_iter().map(RestoreRow::Decode).collect()
    }

    #[test]
    fn a_step_saves_and_restores_contiguous_rows_with_one_copy() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[4, 3, 7], Dtype::Bfloat16);
        store.save_step(&mut rt, &ids(&[1, 2, 3, 4]), &output);
        let saved = rt.copy_tensor_range_calls();
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].byte_len, 4 * ROW);

        let input = rt.alloc_gpu_tensor("probabilities", &[4, 3, 7], Dtype::Bfloat16);
        store.restore_rows(&mut rt, &decode_rows(&[1, 2, 3, 4]), &input);
        let restored = &rt.copy_tensor_range_calls()[1..];
        assert_eq!(restored.len(), 1);
        assert_eq!(restored[0].src_id, saved[0].dst_id);
        assert_eq!(restored[0].byte_len, 4 * ROW);

        store.restore_rows(&mut rt, &decode_rows(&[3, 4, 1, 2]), &input);
        let reordered = &rt.copy_tensor_range_calls()[2..];
        assert_eq!(reordered.len(), 2);
        assert_eq!(
            (reordered[0].src_offset, reordered[0].dst_offset),
            (2 * ROW, 0)
        );
        assert_eq!(
            (reordered[1].src_offset, reordered[1].dst_offset),
            (0, 2 * ROW)
        );
    }

    #[test]
    fn a_row_missing_a_step_moves_out_before_its_buffer_is_reused() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let two = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        let three = rt.alloc_gpu_tensor("output3", &[3, 3, 7], Dtype::Bfloat16);
        store.save_step(&mut rt, &ids(&[1, 2]), &two);
        let first = rt.copy_tensor_range_calls()[0].dst_id;
        store.save_step(&mut rt, &ids(&[1, 3]), &two);
        let before = rt.copy_tensor_range_calls().len();
        store.save_step(&mut rt, &ids(&[1, 3, 4]), &three);
        let calls = &rt.copy_tensor_range_calls()[before..];
        assert_eq!(calls.len(), 2, "move request 2 out, then save the step");
        assert_eq!(calls[0].src_id, first);
        assert_eq!(calls[0].src_offset, ROW);
        assert_ne!(calls[1].dst_id, first, "three rows need a larger buffer");
        assert!(matches!(store.rows[&RequestId(2)], Saved::Own(_)));

        let input = rt.alloc_gpu_tensor("probabilities", &[2, 3, 7], Dtype::Bfloat16);
        store.restore_rows(&mut rt, &decode_rows(&[2, 1]), &input);
        let restored = &rt.copy_tensor_range_calls()[before + 2..];
        assert_eq!(restored[0].src_id, calls[0].dst_id);
        assert_eq!(restored[1].src_id, calls[1].dst_id);
    }

    #[test]
    fn per_replica_stores_keep_each_replicas_rows_on_its_leader() {
        let mut rt = FakeBridge::new();
        let mut stores = ProposalStores::per_replica(3, 7, Dtype::Bfloat16, &[0, 4, 6]);
        let rows = ids(&[1, 2, 3, 4]);
        let splits = [0, 2, 2, 4];
        let out0 = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        let out1 = rt.alloc_gpu_tensor("output4", &[3, 7], Dtype::Bfloat16);
        let out2 = rt.alloc_gpu_tensor("output5", &[2, 3, 7], Dtype::Bfloat16);
        let outputs = [&out0, &out1, &out2];
        let planned = stores.save_bytes(&rows, &splits, true);
        assert_eq!(planned, vec![(0, 2 * ROW), (6, 2 * ROW)]);
        stores.save_step(&mut rt, &rows, &splits, &outputs);
        let allocs = rt.alloc_calls();
        let devices: Vec<_> = allocs
            .iter()
            .filter(|a| a.name == "_spec_saved_probabilities")
            .map(|a| a.device_index)
            .collect();
        assert_eq!(devices, vec![0, 6]);
        let saved = rt.copy_tensor_range_calls();
        assert_eq!(saved.len(), 2);
        assert!(saved.iter().all(|c| c.byte_len == 2 * ROW));

        let p0 = rt.alloc_gpu_tensor("p0", &[2, 3, 7], Dtype::Bfloat16);
        let p1 = rt.alloc_gpu_tensor("p1", &[3, 7], Dtype::Bfloat16);
        let p2 = rt.alloc_gpu_tensor("p2", &[2, 3, 7], Dtype::Bfloat16);
        stores.restore_rows(
            &mut rt,
            &decode_rows(&[2, 1, 3, 9]),
            &splits,
            &[&p0, &p1, &p2],
        );
        let restored = &rt.copy_tensor_range_calls()[2..];
        assert_eq!(restored.len(), 3, "two runs of replica 0, one of replica 2");
        assert_eq!(restored[0].src_offset, ROW);
        assert_eq!(restored[1].src_offset, 0);
        assert_eq!(restored[2].src_offset, 0);
        assert_eq!(rt.zero_tensor_range_calls().len(), 1);

        stores.retain(|id| id == RequestId(3));
        assert_eq!(stores.save_bytes(&rows, &splits, false)[0].1, 2 * ROW);
    }

    #[test]
    fn restoring_one_store_touches_only_that_replicas_rows() {
        let mut rt = FakeBridge::new();
        let mut stores = ProposalStores::per_replica(3, 7, Dtype::Bfloat16, &[0, 4, 6]);
        let splits = [0, 2, 2, 4];
        let out0 = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        let out1 = rt.alloc_gpu_tensor("output4", &[3, 7], Dtype::Bfloat16);
        let out2 = rt.alloc_gpu_tensor("output5", &[2, 3, 7], Dtype::Bfloat16);
        stores.save_step(
            &mut rt,
            &ids(&[1, 2, 3, 4]),
            &splits,
            &[&out0, &out1, &out2],
        );
        let saved = rt.copy_tensor_range_calls();
        let (replica0_buffer, replica2_buffer) = (saved[0].dst_id, saved[1].dst_id);

        let p2 = rt.alloc_gpu_tensor("p2", &[2, 3, 7], Dtype::Bfloat16);
        let p2_id = rt.alloc_calls().last().unwrap().id;
        stores.restore_store_rows(&mut rt, 2, &decode_rows(&[4, 3]), &p2, 3);
        let restored: Vec<_> = rt.copy_tensor_range_calls()[saved.len()..]
            .iter()
            .map(|c| (c.src_id, c.src_offset, c.dst_id, c.dst_offset))
            .collect();
        assert_eq!(
            restored,
            vec![
                (replica2_buffer, ROW, Some(p2_id), 0),
                (replica2_buffer, 0, Some(p2_id), ROW),
            ]
        );
        assert!(rt.zero_tensor_range_calls().is_empty(), "both rows hit");

        let copies = rt.copy_tensor_range_calls().len();
        let p1 = rt.alloc_gpu_tensor("p1", &[3, 7], Dtype::Bfloat16);
        stores.restore_store_rows(&mut rt, 1, &[], &p1, 3);
        assert_eq!(rt.copy_tensor_range_calls().len(), copies);
        assert!(rt.zero_tensor_range_calls().is_empty());

        let p0 = rt.alloc_gpu_tensor("p0", &[2, 3, 7], Dtype::Bfloat16);
        let p0_id = rt.alloc_calls().last().unwrap().id;
        stores.restore_store_rows(&mut rt, 0, &decode_rows(&[1, 2]), &p0, 3);
        let restored = &rt.copy_tensor_range_calls()[copies..];
        assert_eq!(restored.len(), 1, "replica 0 still holds both its rows");
        assert_eq!(
            (restored[0].src_id, restored[0].dst_id, restored[0].byte_len),
            (replica0_buffer, Some(p0_id), 2 * ROW)
        );
    }

    #[test]
    fn a_prompt_row_restores_zeros_in_its_replicas_store() {
        let mut rt = FakeBridge::new();
        let mut stores =
            ProposalStores::per_replica(3, 7, Dtype::Bfloat16, &[0, 1, 2, 3, 4, 5, 6, 7]);
        let splits = [0, 0, 0, 0, 0, 0, 2, 2, 2];
        let output = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        stores.save(&mut rt, &ids(&[7, 8]), &splits, &[&output; 8]);
        let saved = rt.copy_tensor_range_calls().len();

        let rows: Vec<_> = [7, 8]
            .map(|id| SequenceInfo {
                id: RequestId(id),
                is_prefilling: id == 7,
                ..SequenceInfo::default()
            })
            .into();
        let inputs: Vec<_> = (0..8)
            .map(|r| rt.alloc_gpu_tensor(&format!("p{r}"), &[2, 3, 7], Dtype::Bfloat16))
            .collect();
        stores.restore_rows(
            &mut rt,
            &SpecProbabilityStore::rows_to_restore(&rows),
            &splits,
            &inputs.iter().collect::<Vec<_>>(),
        );
        let replica5 = rt.alloc_calls().iter().find(|a| a.name == "p5").unwrap().id;
        let zeroed = rt.zero_tensor_range_calls();
        assert_eq!(zeroed.len(), 1);
        assert_eq!(
            (
                zeroed[0].tensor_id,
                zeroed[0].byte_offset,
                zeroed[0].byte_len
            ),
            (Some(replica5), 0, ROW)
        );
        let restored = &rt.copy_tensor_range_calls()[saved..];
        assert_eq!(restored.len(), 1, "only the decode row copies");
        assert_eq!(
            (
                restored[0].dst_id,
                restored[0].dst_offset,
                restored[0].byte_len
            ),
            (Some(replica5), ROW, ROW)
        );
    }

    #[test]
    fn a_step_missing_a_stores_distributions_saves_nothing() {
        let mut rt = FakeBridge::new();
        let mut stores = ProposalStores::per_replica(3, 7, Dtype::Bfloat16, &[0, 4]);
        rt.alloc_gpu_tensor("output3", &[1, 3, 7], Dtype::Bfloat16);
        let output3 = rt.alloc_calls().last().unwrap().id;
        rt.set_map_lookup("output3", output3);
        let mut step_outputs = TensorMapHandle::test_sentinel(9_000);
        let rows = ids(&[1, 2]);
        let splits = [0, 1, 2];
        let copies = rt.copy_tensor_range_calls().len();

        let err = stores.save_outputs(
            &mut rt,
            &rows,
            &splits,
            &mut step_outputs,
            true,
            FIRST_DISTRIBUTIONS_OUTPUT,
        );
        assert!(matches!(err, Err(MissingDistributions)));
        assert_eq!(rt.copy_tensor_range_calls().len(), copies);
        assert_eq!(
            stores.save_bytes(&rows, &splits, false),
            vec![(0, ROW), (4, ROW)]
        );

        rt.alloc_gpu_tensor("output4", &[1, 3, 7], Dtype::Bfloat16);
        let output4 = rt.alloc_calls().last().unwrap().id;
        rt.set_map_lookup("output4", output4);
        stores
            .save_outputs(
                &mut rt,
                &rows,
                &splits,
                &mut step_outputs,
                true,
                FIRST_DISTRIBUTIONS_OUTPUT,
            )
            .unwrap();
        assert_eq!(rt.copy_tensor_range_calls().len(), copies + 2);
    }

    /// A restore that tracks its input's zeroed rows zeroes a row only when
    /// the row last held a copy.
    #[test]
    fn a_tracked_restore_zeroes_only_rows_that_held_a_copy() {
        use RestoreRow::{Decode, Padding};
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        store.save_step(&mut rt, &ids(&[1, 2]), &output);
        let input = rt.alloc_gpu_tensor("probabilities", &[4, 3, 7], Dtype::Bfloat16);
        let mut zeroed = ZeroedRows::all_zero(4, ROW);
        let zeros = |rt: &FakeBridge| {
            rt.zero_tensor_range_calls()
                .iter()
                .map(|z| (z.byte_offset, z.byte_len))
                .collect::<Vec<_>>()
        };
        let (one, two) = (Decode(RequestId(1)), Decode(RequestId(2)));

        store.restore_into(
            &mut rt,
            &[one, two, Padding, Padding],
            &input,
            3,
            Some(&mut zeroed),
        );
        assert!(zeros(&rt).is_empty(), "padding over a zeroed allocation");

        store.restore_into(
            &mut rt,
            &[one, Padding, Padding, Padding],
            &input,
            3,
            Some(&mut zeroed),
        );
        assert_eq!(zeros(&rt), [(ROW, ROW)], "only row 1 held a copy");

        store.restore_rows(&mut rt, &[one, Padding, Padding, Padding], &input);
        assert_eq!(
            zeros(&rt)[1..],
            [(ROW, 3 * ROW)],
            "an untracked restore zeroes all"
        );
    }

    #[test]
    fn a_tracked_store_restore_copies_leading_positions_and_skips_zero_rows() {
        use RestoreRow::{Decode, Padding};
        let mut rt = FakeBridge::new();
        let mut stores = ProposalStores::per_replica(3, 7, Dtype::Bfloat16, &[0, 4]);
        let empty = rt.alloc_gpu_tensor("empty", &[0, 3, 7], Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output", &[2, 3, 7], Dtype::Bfloat16);
        stores.save_step(&mut rt, &ids(&[1, 2]), &[0, 0, 2], &[&empty, &output]);
        let saved = rt.copy_tensor_range_calls();

        let narrow_row = 2 * 7 * 2;
        let input = rt.alloc_gpu_tensor("narrow", &[4, 2, 7], Dtype::Bfloat16);
        let mut zeroed = ZeroedRows::all_zero(4, narrow_row);
        let (one, two) = (Decode(RequestId(1)), Decode(RequestId(2)));

        stores.restore_store_rows_skipping_zeroed(
            &mut rt,
            1,
            &[two, one, Padding, Padding],
            &input,
            2,
            &mut zeroed,
        );
        let copies = rt.copy_tensor_range_calls();
        let restored: Vec<_> = copies[saved.len()..]
            .iter()
            .map(|c| (c.src_id, c.src_offset, c.dst_offset, c.byte_len))
            .collect();
        assert_eq!(
            restored,
            [
                (saved[0].dst_id, ROW, 0, narrow_row),
                (saved[0].dst_id, 0, narrow_row, narrow_row),
            ]
        );
        assert!(rt.zero_tensor_range_calls().is_empty());

        stores.restore_store_rows_skipping_zeroed(
            &mut rt,
            1,
            &[two, Padding, Padding, Padding],
            &input,
            2,
            &mut zeroed,
        );
        let zeros = rt.zero_tensor_range_calls();
        assert_eq!(zeros.len(), 1);
        assert_eq!(
            (zeros[0].byte_offset, zeros[0].byte_len),
            (narrow_row, narrow_row)
        );
    }

    /// The store allocates uninitialized memory, so a restore must read only
    /// bytes a save copied in.
    #[test]
    fn a_restore_reads_back_only_what_a_save_wrote() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        let written: Vec<u8> = (0..2 * ROW)
            .map(|i| u8::try_from(i % 251).unwrap())
            .collect();
        rt.write_device_bytes_id(rt.sentinel_id_of(&output).unwrap(), 0, &written);
        store.save(&mut rt, &ids(&[1, 2]), &output);
        store.save_step(&mut rt, &ids(&[3, 4]), &output);
        assert!(
            rt.alloc_calls()
                .iter()
                .filter(|a| a.name == "_spec_saved_probabilities")
                .all(|a| a.uninitialized)
        );

        let input = rt.alloc_gpu_tensor("probabilities", &[4, 3, 7], Dtype::Bfloat16);
        store.restore_rows(&mut rt, &decode_rows(&[2, 1, 4, 3]), &input);
        let (first, second) = written.split_at(ROW);
        assert_eq!(
            rt.device_bytes(&input),
            [second, first, second, first].concat()
        );
    }

    #[test]
    fn a_new_row_size_forgets_the_zeroed_rows() {
        let mut zeroed = ZeroedRows::all_zero(2, ROW);
        assert!(zeroed.is_zero(1, ROW));
        assert!(!zeroed.is_zero(1, 2 * ROW));
        zeroed.record(0, 2 * ROW, true);
        assert!(zeroed.is_zero(0, 2 * ROW));
        assert!(!zeroed.is_zero(1, 2 * ROW));
    }

    #[test]
    fn a_plain_store_copies_each_row_and_run_alone() {
        let mut rt = FakeBridge::new();
        let mut store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[3, 3, 7], Dtype::Bfloat16);
        store.save(&mut rt, &ids(&[1, 2, 3]), &output);
        let input = rt.alloc_gpu_tensor("probabilities", &[4, 3, 7], Dtype::Bfloat16);
        store.restore_rows(
            &mut rt,
            &[
                RestoreRow::Decode(RequestId(3)),
                RestoreRow::Decode(RequestId(1)),
                RestoreRow::Decode(RequestId(2)),
                RestoreRow::Padding,
            ],
            &input,
        );
        let two = rt.alloc_gpu_tensor("output3", &[2, 3, 7], Dtype::Bfloat16);
        let one = rt.alloc_gpu_tensor("output3", &[1, 3, 7], Dtype::Bfloat16);
        store.save_step(&mut rt, &ids(&[5, 6]), &two);
        store.save_step(&mut rt, &ids(&[5]), &one);
        // Row 6 left the step, so its buffer's reuse moves it to its own tensor.
        store.save_step(&mut rt, &ids(&[5]), &one);

        assert!(rt.copy_tensor_ranges_batches().is_empty());
        let calls = rt.copy_tensor_range_calls();
        let id = |tensor: &TensorHandle| rt.sentinel_id_of(tensor);
        let own: Vec<_> = calls[..3].iter().map(|c| c.dst_id).collect();
        let (step0, step1, moved) = (calls[6].dst_id, calls[7].dst_id, calls[8].dst_id);
        let copies: Vec<_> = calls
            .iter()
            .map(|c| (c.dst_id, c.dst_offset, c.src_id, c.src_offset, c.byte_len))
            .collect();
        assert_eq!(
            copies,
            [
                (own[0], 0, id(&output), 0, ROW),
                (own[1], 0, id(&output), ROW, ROW),
                (own[2], 0, id(&output), 2 * ROW, ROW),
                (id(&input), 0, own[2], 0, ROW),
                (id(&input), ROW, own[0], 0, ROW),
                (id(&input), 2 * ROW, own[1], 0, ROW),
                (step0, 0, id(&two), 0, 2 * ROW),
                (step1, 0, id(&one), 0, ROW),
                (moved, 0, step0, ROW, ROW),
                (step0, 0, id(&one), 0, ROW),
            ]
        );
        let zeroed = rt.zero_tensor_range_calls();
        assert_eq!(
            zeroed
                .iter()
                .map(|z| (z.byte_offset, z.byte_len))
                .collect::<Vec<_>>(),
            [(3 * ROW, ROW)]
        );
    }

    #[test]
    fn a_redrafted_row_counts_as_a_miss() {
        let mut rt = FakeBridge::new();
        let store = SpecProbabilityStore::new(3, 7, Dtype::Bfloat16);
        let input = rt.alloc_gpu_tensor("probabilities", &[3, 7], Dtype::Bfloat16);
        store.restore_rows(&mut rt, &[RestoreRow::Redrafted], &input);
        assert_eq!(
            SpecProbabilityStore::count_of(RestoreRow::Redrafted, false),
            Count::Miss
        );
        assert_eq!(
            SpecProbabilityStore::count_of(RestoreRow::Prefill, false),
            Count::Prefill
        );
        assert_eq!(
            SpecProbabilityStore::count_of(RestoreRow::Padding, false),
            Count::Padding
        );
        assert_eq!(rt.zero_tensor_range_calls().len(), 1);
    }

    #[test]
    fn a_release_keeps_the_batch_and_paused_requests() {
        let mut rt = FakeBridge::new();
        let mut stores = ProposalStores::on_device0(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[4, 3, 7], Dtype::Bfloat16);
        stores.save(&mut rt, &ids(&[1, 2, 3, 4]), &[], &[&output]);
        let batch = ReadyBatch {
            sequences: [(1, false), (4, true)]
                .map(|(id, is_padding)| SequenceInfo {
                    id: RequestId(id),
                    is_padding,
                    ..SequenceInfo::default()
                })
                .into_iter()
                .collect(),
            ..ReadyBatch::default()
        };

        stores.release_unless(&batch, |id| id == RequestId(2));
        let kept: Vec<_> = [1, 2, 3, 4]
            .into_iter()
            .filter(|&id| stores.save_bytes(&ids(&[id]), &[], false)[0].1 == 0)
            .collect();
        assert_eq!(kept, vec![1, 2]);
    }

    #[test]
    fn unheld_ids_stay_below_padding_scratch_ids_until_two_to_the_32() {
        let bound = usize::try_from(u32::MAX).expect("a 64-bit usize");
        for replica in [0, 1, 3, 255] {
            let scratch = crate::dp_spec::pad_scratch_id(replica);
            let below = SpecProbabilityStore::unheld_id(bound - 1 - replica);
            assert!(below.0 < scratch.0, "replica {replica}");
            assert_eq!(SpecProbabilityStore::unheld_id(bound - replica), scratch);
        }
    }

    #[test]
    fn a_device0_store_takes_every_row() {
        let mut rt = FakeBridge::new();
        let mut stores = ProposalStores::on_device0(3, 7, Dtype::Bfloat16);
        let output = rt.alloc_gpu_tensor("output3", &[3, 3, 7], Dtype::Bfloat16);
        stores.save_step(&mut rt, &ids(&[1, 2, 3]), &[0, 2, 3], &[&output]);
        assert_eq!(rt.copy_tensor_range_calls()[0].byte_len, 3 * ROW);
    }
}

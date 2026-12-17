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
use std::sync::{Arc, Mutex};

use engine_core::{
    GRAMMAR_MASK_GATE_TIMEOUT, GrammarMaskGate, HostPadToken, HostTask, RuntimeBridge,
    SpecBitmaskRows,
};

use crate::{
    gemma_mtp_spec_step_executor::{overlay_pinned_bitmask_row, refresh_pinned_bitmask},
    graph_input_stager::as_bytes,
    sampler::SampleableMask,
};

pub(crate) struct PinnedHost {
    pad: Option<HostPadToken>,
    heap: Vec<u32>,
    len: usize,
    /// Where the pad goes back once the host drops, for one taken from a pool.
    pool: Option<PadPool>,
}

/// Page-locked pads on device 0 that pooled [`PinnedHost`]s return to when they
/// drop, so a step that stages a fresh bitmask each time reuses the pages.
#[derive(Clone, Default)]
pub(crate) struct PadPool {
    free: Arc<Mutex<Vec<HostPadToken>>>,
}

/// Pads a pool keeps. When it is full, a pad that comes back replaces the
/// smallest one if it is larger, and is freed otherwise.
const POOLED_PADS: usize = 4;

impl PadPool {
    /// A host holding `words` in the smallest free pad that fits them, or in a
    /// new one; on the heap when the bridge has no page-locked memory.
    pub(crate) fn host(&self, rt: &mut dyn RuntimeBridge, words: Vec<u32>) -> PinnedHost {
        let len = std::mem::size_of_val(words.as_slice());
        let pad = {
            let mut free = self.free.lock().expect("pad pool lock");
            free.iter()
                .enumerate()
                .filter(|(_, pad)| pad.len() >= len)
                .min_by_key(|(_, pad)| pad.len())
                .map(|(i, _)| i)
                .map(|i| free.swap_remove(i))
        };
        let pad = pad.or_else(|| rt.alloc_host_pad(len, 0));
        let mut host = PinnedHost::with_pad(pad, words, len);
        if host.is_pinned() {
            host.pool = Some(self.clone());
        }
        host
    }

    #[cfg(test)]
    pub(crate) fn pooled(&self) -> usize {
        self.free.lock().expect("pad pool lock").len()
    }

    fn give_back(&self, pad: HostPadToken) {
        let mut free = self.free.lock().expect("pad pool lock");
        if free.len() < POOLED_PADS {
            free.push(pad);
            return;
        }
        // Keep the larger pads, so a step that outgrows the first ones the
        // pool kept still finds one that fits.
        let smallest = free
            .iter()
            .enumerate()
            .min_by_key(|(_, pooled)| pooled.len())
            .map(|(i, pooled)| (i, pooled.len()));
        let freed = match smallest {
            Some((i, len)) if len < pad.len() => std::mem::replace(&mut free[i], pad),
            _ => pad,
        };
        drop(free);
        drop(freed);
    }
}

impl Drop for PinnedHost {
    fn drop(&mut self) {
        if let (Some(pool), Some(pad)) = (self.pool.take(), self.pad.take()) {
            pool.give_back(pad);
        }
    }
}

impl PinnedHost {
    pub(crate) fn new(
        rt: &mut dyn RuntimeBridge,
        words: Vec<u32>,
        device: usize,
        pinned: bool,
    ) -> Self {
        let len = std::mem::size_of_val(words.as_slice());
        let pad = if pinned {
            rt.alloc_host_pad(len, device)
        } else {
            None
        };
        Self::with_pad(pad, words, len)
    }

    fn with_pad(pad: Option<HostPadToken>, words: Vec<u32>, len: usize) -> Self {
        if let Some(pad) = pad {
            let mut host = Self {
                pad: Some(pad),
                heap: Vec::new(),
                len,
                pool: None,
            };
            host.bytes_mut().copy_from_slice(as_bytes(&words));
            return host;
        }
        Self {
            pad: None,
            heap: words,
            len,
            pool: None,
        }
    }

    pub(crate) fn bytes_mut(&mut self) -> &mut [u8] {
        let base = match &self.pad {
            Some(pad) => pad.host_ptr(),
            None => self.heap.as_mut_ptr().cast::<u8>(),
        };
        // SAFETY: the pad, or the heap words, hold at least `len` bytes while
        // `self` lives, and `&mut self` excludes any other host access.
        unsafe { std::slice::from_raw_parts_mut(base, self.len) }
    }

    pub(crate) fn words_mut(&mut self) -> &mut [u32] {
        // SAFETY: any bit pattern is a valid word.
        let (head, words, tail) = unsafe { self.bytes_mut().align_to_mut::<u32>() };
        assert!(
            head.is_empty() && tail.is_empty(),
            "bitmask words misaligned"
        );
        words
    }

    pub(crate) fn pointer(&mut self) -> *mut u8 {
        self.bytes_mut().as_mut_ptr()
    }

    pub(crate) fn is_pinned(&self) -> bool {
        self.pad.is_some()
    }
}

pub(crate) struct BitmaskFill {
    words: *mut u32,
    len: usize,
    masks: Option<Vec<Vec<Option<Vec<u32>>>>>,
    late: Option<LateFill>,
    batch: usize,
    positions: usize,
    sampleable: Arc<SampleableMask>,
}

struct LateFill {
    masks: Arc<GrammarMaskGate>,
    rows: Option<Arc<[usize]>>,
}

// SAFETY: `words` is the slot of a retained capture's map. The step this fill is
// for replays that capture, so the map outlives the step, and the step cannot
// finish before the fill signals. While the fill is pending the engine loop
// leaves the slot alone and the gate closed, so nothing else reads or writes it.
// A leased eager set's lease holds it until the step retires, which is after
// the fill has run.
unsafe impl Send for BitmaskFill {}

impl BitmaskFill {
    pub(crate) fn new(
        words: &mut [u32],
        masks: Option<SpecBitmaskRows>,
        late: Option<Arc<GrammarMaskGate>>,
        batch: usize,
        positions: usize,
        sampleable: Arc<SampleableMask>,
    ) -> Self {
        Self {
            words: words.as_mut_ptr(),
            len: words.len(),
            masks,
            late: late.map(|masks| LateFill { masks, rows: None }),
            batch,
            positions,
            sampleable,
        }
    }

    pub(crate) fn write(self) {
        let Self {
            words,
            len,
            masks,
            late,
            batch,
            positions,
            sampleable,
        } = self;
        let mut rows = None;
        let late_masks = late.and_then(|late| {
            rows = late.rows;
            late.masks.take(GRAMMAR_MASK_GATE_TIMEOUT)
        });
        // SAFETY: see `Send`: the slot holds `len` words and nothing else
        // touches it until this returns.
        let words = unsafe { std::slice::from_raw_parts_mut(words, len) };
        if let Some(late_masks) = late_masks {
            if let Some(rows) = rows {
                if !Self::valid_row_map(&rows, &late_masks, batch) {
                    // A bad map leaves masks Taken, unlike a timeout's Abandoned state;
                    // the commit-side grammar check is the backstop.
                    refresh_pinned_bitmask(words, None, batch, positions, &sampleable, true);
                    return;
                }
                refresh_pinned_bitmask(words, None, batch, positions, &sampleable, true);
                for (row, row_masks) in rows.iter().copied().zip(&late_masks) {
                    overlay_pinned_bitmask_row(words, row, row_masks, positions, &sampleable);
                }
                return;
            }
            refresh_pinned_bitmask(
                words,
                Some(&late_masks),
                batch,
                positions,
                &sampleable,
                true,
            );
        } else {
            refresh_pinned_bitmask(words, masks.as_deref(), batch, positions, &sampleable, true);
        }
    }

    pub(crate) fn set_rows(&mut self, rows: Arc<[usize]>) {
        if let Some(late) = self.late.as_mut() {
            late.rows = Some(rows);
        }
    }

    pub(crate) fn late(&self) -> Option<&Arc<GrammarMaskGate>> {
        self.late.as_ref().map(|late| &late.masks)
    }

    fn valid_row_map(rows: &[usize], masks: &SpecBitmaskRows, batch: usize) -> bool {
        rows.len() == masks.len()
            && rows
                .iter()
                .enumerate()
                .all(|(idx, row)| *row < batch && !rows[..idx].contains(row))
    }
}

/// MAX uses `1` for this equality-tested flag, which is reset before each execute.
pub const BITMASK_FLAG_VALUE: u64 = 1;

pub(crate) struct BitmaskGate {
    flag: usize,
}

impl BitmaskGate {
    pub(crate) fn new(flag: usize) -> Self {
        Self { flag }
    }

    /// Returns the fill unrun when the bridge cannot enqueue a gated host task.
    pub(crate) fn defer(
        &self,
        rt: &mut dyn RuntimeBridge,
        fill: BitmaskFill,
    ) -> Result<(), HostTask> {
        let task: HostTask = Box::new(move || fill.write());
        rt.enqueue_gated_host_task(
            self.flag as *mut core::ffi::c_void,
            BITMASK_FLAG_VALUE,
            task,
        )
    }
}

#[cfg(test)]
mod tests {
    use engine_core::test_util::FakeBridge;

    use super::*;

    #[test]
    fn an_unpinned_host_keeps_the_words_it_was_given() {
        let mut rt = FakeBridge::new();
        let words = vec![0b101u32; 4];
        let addr = words.as_ptr() as usize;
        let mut host = PinnedHost::new(&mut rt, words, 0, false);
        assert!(!host.is_pinned());
        assert_eq!(host.pointer() as usize, addr, "the heap fallback moved it");
        assert_eq!(host.words_mut().to_vec(), vec![0b101u32; 4]);
    }

    #[test]
    fn a_refused_pad_keeps_a_requested_pinned_host_pageable() {
        let mut rt = FakeBridge::new().with_host_pads();
        rt.refuse_host_pads(1);
        let words = vec![0b101; 4];
        let original = words.as_ptr() as usize;
        let mut host = PinnedHost::new(&mut rt, words, 0, true);
        assert!(!host.is_pinned());
        assert_eq!(host.pointer() as usize, original);
        assert_eq!(host.words_mut(), &[0b101; 4]);
    }

    #[test]
    fn a_bad_late_row_map_restores_the_baseline() {
        let sampleable = Arc::new(SampleableMask::new(64, 64));
        for rows in [vec![0, 0], vec![2]] {
            let baseline = sampleable.filled_rows(2);
            let mut words = vec![0; baseline.len()];
            assert_ne!(words, baseline);
            let late = Arc::new(GrammarMaskGate::default());
            let mut fill = BitmaskFill::new(
                &mut words,
                None,
                Some(Arc::clone(&late)),
                2,
                1,
                Arc::clone(&sampleable),
            );
            let masks = vec![vec![Some(vec![0]); 1]; rows.len()];
            fill.set_rows(Arc::from(rows));
            assert!(late.publish(masks));
            fill.write();
            assert!(!late.abandoned());
            assert!(late.worker_wait().is_some());
            assert_eq!(words, baseline);
        }
    }
}

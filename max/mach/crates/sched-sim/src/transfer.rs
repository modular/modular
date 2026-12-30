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
//! The KV copies that run off the compute stream, in virtual time.
//!
//! The engine copies a prefix page a peer replica holds on a side stream per
//! device (`PeerCopyEngine`), and the request waits as for a tier load until
//! the host sees the copy's fence. The simulator hands the KV cache a copy
//! engine whose fences complete when the virtual clock passes the time the
//! step-time model gives the copy; the cache's own bookkeeping (pins, the
//! request's `Loading` state, publishing the pages) is the engine's.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

use engine_core::{ArenaCopy, DeviceFence, FenceState, HostCopy, PeerCopyEngine};

use crate::model::Link;

/// The virtual clock's reading in nanoseconds, shared with whatever has to
/// know the time without a scheduler: the copy engine's fences.
pub(crate) type Now = Arc<AtomicU64>;

/// The cross-replica copies a run made.
#[derive(Clone, Copy, Debug, Default)]
pub struct CopyStats {
    /// Batches submitted, one per destination device a step.
    pub batches: u64,
    /// Bytes moved, summed over the destination devices.
    pub bytes: u64,
    /// Nanoseconds from each batch's submit to its completion, summed: its
    /// own time and the time it queued behind an earlier batch.
    pub wait_ns: u64,
}

/// A side-stream copy engine with one copy stream per device: a batch starts
/// when the stream is free and takes what [`Link`] prices its bytes at.
pub(crate) struct SimCopier {
    now: Now,
    link: Link,
    /// When each device's copy stream is free again.
    free_at: Vec<u64>,
    stats: Arc<Mutex<CopyStats>>,
}

impl SimCopier {
    pub(crate) fn new(now: Now, link: Link, devices: usize, stats: Arc<Mutex<CopyStats>>) -> Self {
        Self {
            now,
            link,
            free_at: vec![0; devices],
            stats,
        }
    }

    fn enqueue(&mut self, device: usize, bytes: u64) -> Box<dyn DeviceFence> {
        let now = self.now.load(Ordering::Relaxed);
        let free = &mut self.free_at[device];
        let done = (*free).max(now) + self.link.ns(bytes);
        *free = done;
        let mut stats = self.stats.lock().expect("copy stats");
        stats.batches += 1;
        stats.bytes += bytes;
        stats.wait_ns += done - now;
        Box::new(SimFence {
            now: Arc::clone(&self.now),
            done,
        })
    }
}

impl PeerCopyEngine for SimCopier {
    fn submit(&mut self, dst_device: usize, copies: &[ArenaCopy]) -> Box<dyn DeviceFence> {
        let bytes = copies.iter().map(|c| c.len as u64).sum();
        self.enqueue(dst_device, bytes)
    }

    fn submit_to_host(&mut self, device: usize, copies: &[HostCopy]) -> Box<dyn DeviceFence> {
        let bytes = copies.iter().map(|c| c.len as u64).sum();
        self.enqueue(device, bytes)
    }
}

/// Done once the virtual clock reaches `done`.
struct SimFence {
    now: Now,
    done: u64,
}

impl DeviceFence for SimFence {
    fn poll(&mut self) -> FenceState {
        if self.now.load(Ordering::Relaxed) >= self.done {
            FenceState::Done
        } else {
            FenceState::Pending
        }
    }
}

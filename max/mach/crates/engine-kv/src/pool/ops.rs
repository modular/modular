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
//! What the device adapter must execute: zero and copy ops inside the arena
//! (design 3.11), executed on the compute stream before the forward in a
//! fixed order (copies out of live pages, zeros, peer copies, copies into live
//! pages).

use super::spec::{LeafId, LittleId};

/// Which side of the forward-order a copy sits on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum CopyDir {
    /// Snapshot of a live page (a rung's successor copy).
    OutOfLive,
    /// Restore of a rung into a live page.
    IntoLive,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Op {
    /// Zero a whole little page.
    Zero { leaf: LeafId, id: LittleId },
    /// Copy one little page onto another of the same leaf.
    Copy {
        leaf: LeafId,
        src: LittleId,
        dst: LittleId,
        dir: CopyDir,
    },
    /// Copy one little page of `leaf` from DP replica `src_replica`'s arena
    /// onto this replica's page `dst` (cross-replica prefix hit). The copy
    /// overwrites the whole page, so it runs after the zeros and before any
    /// restore that reads `dst`.
    PeerCopy {
        leaf: LeafId,
        src_replica: u32,
        src: LittleId,
        dst: LittleId,
    },
}

impl Op {
    /// Execution phase: copies out of live pages, then zeros, then peer
    /// copies, then copies into live pages.
    #[must_use]
    pub fn phase(&self) -> u8 {
        match self {
            Op::Copy {
                dir: CopyDir::OutOfLive,
                ..
            } => 0,
            Op::Zero { .. } => 1,
            Op::PeerCopy { .. } => 2,
            Op::Copy {
                dir: CopyDir::IntoLive,
                ..
            } => 3,
        }
    }
}

/// Sort ops into execution order, keeping emission order within a phase.
pub fn order_ops(ops: &mut [Op]) {
    ops.sort_by_key(Op::phase);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn execution_order_is_copy_out_zero_peer_copy_in() {
        let l = LeafId(0);
        let mut ops = vec![
            Op::Copy {
                leaf: l,
                src: LittleId(1),
                dst: LittleId(2),
                dir: CopyDir::IntoLive,
            },
            Op::Zero {
                leaf: l,
                id: LittleId(3),
            },
            Op::Copy {
                leaf: l,
                src: LittleId(4),
                dst: LittleId(5),
                dir: CopyDir::OutOfLive,
            },
            Op::PeerCopy {
                leaf: l,
                src_replica: 1,
                src: LittleId(6),
                dst: LittleId(7),
            },
        ];
        order_ops(&mut ops);
        let phases: Vec<u8> = ops.iter().map(Op::phase).collect();
        assert_eq!(phases, vec![0, 1, 2, 3]);
        assert!(matches!(ops[1], Op::Zero { .. }), "stable within a phase");
    }
}

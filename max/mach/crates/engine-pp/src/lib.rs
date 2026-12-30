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
//! Pipeline control transport and resource retirement.

pub mod client;
pub mod coordinator;
pub mod rendezvous;
pub mod tier;
pub mod worker;

/// 3: the PP-only `Tier` RPC (a stage dKV tier over the unified pool).
/// 4: a failed tier load reports each leaf's landed run (`TierDone::landed`).
/// 5: every tier save carries its placement key (`WireSaveItem::placement_key`).
/// 6: a replaying row carries its replay bounds (`PipelineRow::write_floor`,
///    `PipelineRow::window_start`), and a stage zeroes no shared page below
///    the floor.
/// 7: the pool agreement names each leaf's `replayed_window` in place of
///    `cacheable`.
/// 8: a row carries no request generation, and a page table no allocation
///    generation.
/// 9: Initialize names the artifact digest and no NCCL unique ID, and a plan
///    names no boundary schema version.
/// 10: base64 export fragments.
/// 11: static export descriptors and transport notices replace per-request exports.
/// 12: Initialize carries the stage's optional KV export descriptor.
/// 13: Derive export geometry from the handle template and pipeline contract.
/// 14: a row names the seat its request holds, and a stage refuses one that
///     names none.
pub const PROTOCOL_VERSION: u32 = 14;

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
//! Cargo and Bazel link these integration tests once per crate. Both nextest
//! and Bazel run each test in its own process.
//! `peer_copy_connector_only.rs` stays a binary of its own because it sets a
//! process-wide environment variable that every cache in the process reads.

#![allow(
    clippy::duplicate_mod,
    reason = "each test module includes its own copy of the shared test helpers"
)]

#[path = "../agentx_sim_workload.rs"]
mod agentx_sim_workload;
#[path = "../agentx_workload.rs"]
mod agentx_workload;
#[cfg(feature = "device")]
#[path = "../arena_views.rs"]
mod arena_views;
#[path = "../cache_working_set.rs"]
mod cache_working_set;
#[path = "../dkv_sim_parity.rs"]
mod dkv_sim_parity;
#[cfg(feature = "device")]
#[path = "../fabric_layout.rs"]
mod fabric_layout;
#[path = "../full_lru_recovery.rs"]
mod full_lru_recovery;
#[cfg(feature = "device")]
#[path = "../hisparse_mirror.rs"]
mod hisparse_mirror;
#[path = "../hybrid_agentx_workload.rs"]
mod hybrid_agentx_workload;
#[path = "../large_cache_workloads.rs"]
mod large_cache_workloads;
#[cfg(feature = "device")]
#[path = "../mla_dispatch_test.rs"]
mod mla_dispatch_test;
#[cfg(feature = "device")]
#[path = "../padded_arena.rs"]
mod padded_arena;
#[cfg(feature = "device")]
#[path = "../peer_copy.rs"]
mod peer_copy;
#[cfg(feature = "device")]
#[path = "../peer_copy_side.rs"]
mod peer_copy_side;
#[path = "../pool_boundary.rs"]
mod pool_boundary;
#[path = "../prop_alloc.rs"]
mod prop_alloc;
#[path = "../prop_geometry.rs"]
mod prop_geometry;
#[path = "../prop_hit.rs"]
mod prop_hit;
#[path = "../prop_holds.rs"]
mod prop_holds;
#[path = "../prop_progress.rs"]
mod prop_progress;
#[path = "../prop_workload.rs"]
mod prop_workload;
#[cfg(feature = "device")]
#[path = "../step_inputs.rs"]
mod step_inputs;
#[cfg(feature = "device")]
#[path = "../unified_cache.rs"]
mod unified_cache;

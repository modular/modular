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
//! The scheduler simulator: a trace's sessions replayed through the engine's
//! real loop, scheduler and KV pool in virtual time, with a step-time model
//! in place of the device. See `max/mach/docs/sched-sim.md`.
//!
//! [`trace`] and [`replay`] are the client of a run and keep no clock.

pub mod config;
mod device;
mod engine;
mod model;
pub mod replay;
pub mod report;
mod rng;
pub mod sim;
pub mod tier;
pub mod trace;
pub mod transfer;
pub mod workload;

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
//! Larger CPU-only cache regressions for the allocator optimization change.

#[allow(dead_code)] // Shared helper also defines the smaller unit workloads.
#[path = "support/hybrid_agentx.rs"]
mod hybrid_agentx;

use hybrid_agentx::{Model, Shape, Workload};

// Recovery targets retain main's AgentX reuse and the measured long-chat gains.
// Other floors allow at most two percentage points or 20% relative loss,
// rounded down to a tenth of a percentage point, as in the smaller suite.
#[allow(clippy::cast_precision_loss)] // Bounded PPM rates for failure messages.
fn run_large_case(model: Model, workload: Workload, minimum: u64, roomy_minimum: u64) {
    let shape = match workload {
        Workload::AgentBranches => Shape {
            sessions: 4,
            turns: 4,
            initial_pages: 512,
            growth_pages: 48,
            cold_pages: 96,
            cold_requests: 1,
            workload,
        },
        Workload::LongChat => Shape {
            sessions: 6,
            turns: 6,
            initial_pages: 256,
            growth_pages: 64,
            cold_pages: 32,
            cold_requests: 1,
            workload,
        },
        _ => unreachable!("only the two bounded larger patterns run here"),
    };
    let geometry = model.geometry();
    // Larger pools retain cheap lifecycle checks at every idle boundary;
    // full structural scans run every eight cohorts and at the final boundary.
    let pressure = hybrid_agentx::replay_with_validation_stride(
        model,
        geometry.scaled_capacity(2048),
        shape,
        8,
    );
    let roomy = hybrid_agentx::replay_with_validation_stride(
        model,
        geometry.scaled_capacity(16384),
        shape,
        8,
    );
    assert!(pressure.evictions > 0, "larger pressure fixture must evict");
    assert!(pressure.oracle_tokens > 0);
    assert!(
        pressure.cached_tokens * 1_000_000 >= pressure.prompt_tokens * minimum,
        "{} {} larger pressure hit {:.6} below {:.6}",
        model.name(),
        workload.name(),
        pressure.hit_rate(),
        minimum as f64 / 1_000_000.0
    );
    assert!(
        roomy.cached_tokens * 1_000_000 >= roomy.prompt_tokens * roomy_minimum,
        "{} {} larger roomy hit {:.6} below {:.6}",
        model.name(),
        workload.name(),
        roomy.hit_rate(),
        roomy_minimum as f64 / 1_000_000.0
    );
    assert_eq!(
        pressure.by_class[4].1, 0,
        "independent cold roots falsely hit"
    );
}

// Each named unit test states pressure and roomy floors in parts per million.
macro_rules! case {
    ($name:ident, $model:ident, $workload:ident, $minimum:expr, $roomy:expr) => {
        #[test]
        fn $name() {
            run_large_case(Model::$model, Workload::$workload, $minimum, $roomy);
        }
    };
}

case!(
    large_llama_agent_branches,
    Llama,
    AgentBranches,
    475_000,
    784_000
);
// Locks in the measured 46.3% / 78.5% (pressure / roomy) of the leaf-block pool.
case!(
    large_gemma_agent_branches,
    Gemma,
    AgentBranches,
    451_000,
    769_000
);
// Locks in the measured 47.6% / 79.0% (pressure / roomy) of the leaf-block pool.
case!(
    large_qwen_agent_branches,
    Qwen,
    AgentBranches,
    461_000,
    767_000
);
// Ideal block-level LRU on this trace reaches 49.6%.
case!(
    large_minimax_agent_branches,
    MiniMax,
    AgentBranches,
    485_000,
    784_000
);
// Ideal block-level LRU on this trace reaches 46.1%.
case!(
    large_mimo_agent_branches,
    Mimo,
    AgentBranches,
    454_000,
    781_000
);
case!(large_llama_long_chat, Llama, LongChat, 588_000, 749_000);
// Locks in the measured 38.6% / 76.9% (pressure / roomy) of the leaf-block pool.
case!(large_gemma_long_chat, Gemma, LongChat, 370_000, 749_000);
// Locks in the measured 46.0% / 76.9% (pressure / roomy) of the leaf-block pool.
case!(large_qwen_long_chat, Qwen, LongChat, 449_000, 746_000);
// Locks in the measured 60.8% / 76.9% (pressure / roomy) of the leaf-block pool.
case!(large_minimax_long_chat, MiniMax, LongChat, 592_000, 749_000);
case!(large_mimo_long_chat, Mimo, LongChat, 413_000, 749_000);

// Actual 500 GiB per-device KV budgets, excluding weights and workspace. These
// pools allocate CPU metadata only. Cold requests deliberately exceed capacity;
// MiMo needs more cold pages because its small Full page packs 26 per huge page.
// The oracle measures token-prefix reuse without capacity or checkpoint limits.
// Assert both raw hit rate and recovered oracle reuse so cold traffic cannot
// hide a cache regression. Sampling structural scans keeps these metadata-heavy
// cases within the unit-test budget; cache and lifecycle assertions run throughout.
#[allow(clippy::cast_precision_loss)]
fn run_500_gib_case(model: Model, minimum: u64, reuse_minimum: u64) {
    let geometry = model.geometry();
    let mimo = matches!(model, Model::Mimo);
    let report = hybrid_agentx::replay_with_validation_stride(
        model,
        geometry.capacity(500 * hybrid_agentx::GIB),
        Shape {
            sessions: 16,
            turns: 3,
            initial_pages: 1024,
            growth_pages: 64,
            cold_pages: if mimo { 4096 } else { 1024 },
            cold_requests: if mimo { 4 } else { 1 },
            workload: Workload::AgentBranches,
        },
        32,
    );
    assert!(report.evictions > 0, "500 GiB pressure fixture must evict");
    assert!(report.oracle_tokens > 0);
    assert!(
        report.cached_tokens * 1_000_000 >= report.prompt_tokens * minimum,
        "{} 500 GiB raw hit {:.6} below {:.6}: cached {} of {} prompt tokens",
        model.name(),
        report.hit_rate(),
        minimum as f64 / 1_000_000.0,
        report.cached_tokens,
        report.prompt_tokens
    );
    assert!(
        report.cached_tokens * 1_000_000 >= report.oracle_tokens * reuse_minimum,
        "{} 500 GiB cached {} of {} oracle tokens below {} ppm",
        model.name(),
        report.cached_tokens,
        report.oracle_tokens,
        reuse_minimum
    );
    assert_eq!(
        report.by_class[4].1, 0,
        "independent cold roots falsely hit"
    );
}

macro_rules! case_500_gib {
    ($name:ident, $model:ident, $minimum:expr, $reuse:expr) => {
        #[test]
        fn $name() {
            run_500_gib_case(Model::$model, $minimum, $reuse);
        }
    };
}

case_500_gib!(llama_500_gib, Llama, 355_000, 623_000);
case_500_gib!(gemma_500_gib, Gemma, 345_000, 605_000);
// Locks in the measured 36.6% / 62.7% (raw / oracle) of the leaf-block pool.
case_500_gib!(qwen_500_gib, Qwen, 351_000, 612_000);
case_500_gib!(minimax_500_gib, MiniMax, 355_000, 623_000);
// Locks in the measured 10.5% / 98.9% (raw / oracle) of the leaf-block pool.
case_500_gib!(mimo_500_gib, Mimo, 77_000, 974_000);

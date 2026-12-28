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
#[path = "support/hybrid_agentx.rs"]
mod hybrid_agentx;

use hybrid_agentx::{Model, Shape, Workload};

fn run_case(model: Model, workload: Workload, expected: [(u64, u64); 2]) {
    let geometry = model.geometry();
    let expected_huge_pages = match model {
        Model::Llama => 31_999,
        Model::Gemma => 5_119,
        Model::Qwen => 710,
        Model::MiniMax => 35_928,
        Model::Mimo => 17_503,
        Model::BeamDflash2 | Model::BeamFullOnly => 2_115,
        Model::Glm53Flash => unreachable!("replayed by the session simulator only"),
    };
    assert_eq!(
        geometry.capacity(500 * hybrid_agentx::GIB),
        expected_huge_pages,
        "{} registered 500 GiB geometry changed",
        model.name()
    );
    let shape = Shape::for_workload(workload);
    // Eight huge pages past the scaled pool keep every pressure replay out of
    // the range where a single huge page swings the hit rate.
    let pressure = hybrid_agentx::replay(model, geometry.scaled_capacity(768) + 8, shape, true);
    let roomy = hybrid_agentx::replay(model, geometry.scaled_capacity(8192), shape, true);
    assert!(
        pressure.evictions > 0,
        "{} {} pressure fixture must evict",
        model.name(),
        workload.name()
    );
    assert_eq!(
        [
            (pressure.cached_tokens, pressure.prompt_tokens),
            (roomy.cached_tokens, roomy.prompt_tokens),
        ],
        expected,
        "{} {} pressure / roomy (cached, prompt) tokens moved; hit rates {:.6} / {:.6}",
        model.name(),
        workload.name(),
        pressure.hit_rate(),
        roomy.hit_rate()
    );
    assert!(
        pressure.oracle_tokens > 0,
        "fixture must offer prefix reuse"
    );
    assert_eq!(
        pressure.by_class[4].1, 0,
        "independent cold roots falsely hit"
    );
}

// Each case pins the pressure and roomy replays' `(cached_tokens,
// prompt_tokens)`. The replays are seeded and integer-only, so the counts are
// exact; a change that moves them, up or down, updates the case.
macro_rules! case {
    ($name:ident, $model:ident, $workload:ident, $expected:expr) => {
        #[test]
        fn $name() {
            run_case(Model::$model, Workload::$workload, $expected);
        }
    };
}

case!(
    llama_agent_branches,
    Llama,
    AgentBranches,
    [(211_200, 318_720), (211_200, 318_720)]
);
case!(
    gemma_agent_branches,
    Gemma,
    AgentBranches,
    [(94_464, 318_720), (211_200, 318_720)]
);
case!(
    qwen_agent_branches,
    Qwen,
    AgentBranches,
    [(384_768, 637_440), (385_536, 637_440)]
);
case!(
    minimax_agent_branches,
    MiniMax,
    AgentBranches,
    [(211_200, 318_720), (211_200, 318_720)]
);
case!(
    mimo_agent_branches,
    Mimo,
    AgentBranches,
    [(101_632, 318_720), (211_200, 318_720)]
);
case!(
    llama_long_chat,
    Llama,
    LongChat,
    [(489_472, 993_280), (748_032, 993_280)]
);
case!(
    gemma_long_chat,
    Gemma,
    LongChat,
    [(268_416, 993_280), (748_032, 993_280)]
);
case!(
    qwen_long_chat,
    Qwen,
    LongChat,
    [(1_054_720, 1_986_560), (1_490_944, 1_986_560)]
);
case!(
    minimax_long_chat,
    MiniMax,
    LongChat,
    [(487_296, 993_280), (748_032, 993_280)]
);
case!(
    mimo_long_chat,
    Mimo,
    LongChat,
    [(321_024, 993_280), (748_032, 993_280)]
);
case!(
    llama_root_churn,
    Llama,
    RootChurn,
    [(199_424, 776_960), (322_304, 776_960)]
);
case!(
    gemma_root_churn,
    Gemma,
    RootChurn,
    [(129_664, 776_960), (289_024, 776_960)]
);
case!(
    qwen_root_churn,
    Qwen,
    RootChurn,
    [(333_056, 1_553_920), (591_616, 1_553_920)]
);
case!(
    minimax_root_churn,
    MiniMax,
    RootChurn,
    [(199_424, 776_960), (322_304, 776_960)]
);
case!(
    mimo_root_churn,
    Mimo,
    RootChurn,
    [(134_016, 776_960), (305_664, 776_960)]
);
case!(
    llama_anchor_boundary,
    Llama,
    AnchorBoundary,
    [(246_528, 403_200), (252_672, 403_200)]
);
case!(
    gemma_anchor_boundary,
    Gemma,
    AnchorBoundary,
    [(71_168, 403_200), (245_504, 403_200)]
);
case!(
    qwen_anchor_boundary,
    Qwen,
    AnchorBoundary,
    [(409_088, 806_400), (458_240, 806_400)]
);
case!(
    minimax_anchor_boundary,
    MiniMax,
    AnchorBoundary,
    [(244_480, 403_200), (252_672, 403_200)]
);
case!(
    mimo_anchor_boundary,
    Mimo,
    AnchorBoundary,
    [(99_200, 403_200), (252_288, 403_200)]
);
case!(
    llama_shared_system,
    Llama,
    SharedSystem,
    [(398_208, 597_504), (420_352, 597_504)]
);
case!(
    gemma_shared_system,
    Gemma,
    SharedSystem,
    [(319_488, 597_504), (410_624, 597_504)]
);
case!(
    qwen_shared_system,
    Qwen,
    SharedSystem,
    [(707_584, 1_195_008), (815_360, 1_195_008)]
);
case!(
    minimax_shared_system,
    MiniMax,
    SharedSystem,
    [(394_240, 597_504), (420_352, 597_504)]
);
case!(
    mimo_shared_system,
    Mimo,
    SharedSystem,
    [(329_216, 597_504), (417_024, 597_504)]
);
case!(
    llama_delayed_return,
    Llama,
    DelayedReturn,
    [(90_112, 220_672), (90_112, 220_672)]
);
case!(
    gemma_delayed_return,
    Gemma,
    DelayedReturn,
    [(45_312, 220_672), (85_248, 220_672)]
);
case!(
    qwen_delayed_return,
    Qwen,
    DelayedReturn,
    [(147_200, 441_344), (147_200, 441_344)]
);
case!(
    minimax_delayed_return,
    MiniMax,
    DelayedReturn,
    [(90_112, 220_672), (90_112, 220_672)]
);
case!(
    mimo_delayed_return,
    Mimo,
    DelayedReturn,
    [(45_312, 220_672), (89_728, 220_672)]
);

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
//! GPU-test parity catalog for the Engine driver.
//!
//! The bd task description names `IntegrationTest.cpp` and
//! `Gemma4Test.cpp` from the C++ prototype as the test scope. All
//! `Gemma4*GPUTest` and `IntegrationTest::*` cases (62 total in C++)
//! require a real MAX runtime, live model weights, and a CUDA device —
//! they can't be exercised against the `FakeRuntimeBridge` /
//! `FakeKVCache` / `FakeExecutor` used by `tests/engine_test.rs`.
//!
//! Each entry stays as an `#[ignore]`d test with an `unimplemented!()`
//! body — so `cargo test -- --ignored` panics with a clear "not yet
//! ported" message instead of false-greening — until a GPU CI lane
//! exists to validate the real bodies. Porting those bodies is
//! tracked separately under the bd follow-up (see the comment at the
//! head of the bd task) rather than landing speculative untested
//! code here. CPU-portable subsets of `Gemma4Test.cpp` (page math,
//! KV claim/extend, weight-name transform, model/slot assertions)
//! are already ported to their owning crates (`engine-kv`,
//! `engine-rt`, `engine-core`) and run on every `cargo test`.

#![allow(clippy::missing_const_for_fn, dead_code)]

macro_rules! deferred_gpu_test {
    ($name:ident, $cpp_file:literal, $cpp_test:literal $(, $note:literal)?) => {
        #[test]
        #[ignore = "GPU test; needs real MAX + model weights — see T18/T19 lane"]
        fn $name() {
            // C++ counterpart: $cpp_file :: $cpp_test
            $(let _ = $note;)?
            unimplemented!(
                "GPU integration test, deferred until a real MAX/GPU CI lane is in place"
            );
        }
    };
    // Tests with no C++ counterpart: the reason stands in for the citation.
    ($name:ident, $why:literal) => {
        #[test]
        #[ignore = "GPU test; needs real MAX + model weights — see T18/T19 lane"]
        fn $name() {
            unimplemented!($why);
        }
    };
}

// ===== IntegrationTest.cpp (37 tests) ======================================

deferred_gpu_test!(
    integration_initialize,
    "IntegrationTest.cpp",
    "IntegrationTest::Initialize"
);
deferred_gpu_test!(
    integration_single_request_generation,
    "IntegrationTest.cpp",
    "IntegrationTest::SingleRequestGeneration"
);
deferred_gpu_test!(
    integration_sequential_requests,
    "IntegrationTest.cpp",
    "IntegrationTest::SequentialRequests"
);
deferred_gpu_test!(
    integration_concurrent_batch,
    "IntegrationTest.cpp",
    "IntegrationTest::ConcurrentBatch"
);
deferred_gpu_test!(
    integration_correctness_against_reference,
    "IntegrationTest.cpp",
    "IntegrationTest::CorrectnessAgainstReference"
);
deferred_gpu_test!(
    integration_async_two_thread,
    "IntegrationTest.cpp",
    "IntegrationTest::AsyncTwoThread"
);
deferred_gpu_test!(
    integration_async_multiple_requests,
    "IntegrationTest.cpp",
    "IntegrationTest::AsyncMultipleRequests"
);
deferred_gpu_test!(
    integration_async_correctness,
    "IntegrationTest.cpp",
    "IntegrationTest::AsyncCorrectness"
);
deferred_gpu_test!(
    integration_greedy_sampling_is_default,
    "IntegrationTest.cpp",
    "IntegrationTest::GreedySamplingIsDefault"
);
deferred_gpu_test!(
    integration_temperature_sampling_produces_different_output,
    "IntegrationTest.cpp",
    "IntegrationTest::TemperatureSamplingProducesDifferentOutput"
);
deferred_gpu_test!(
    integration_same_seed_produces_identical_output,
    "IntegrationTest.cpp",
    "IntegrationTest::SameSeedProducesIdenticalOutput"
);
deferred_gpu_test!(
    integration_sampling_params_passed_to_gpu_sampler,
    "IntegrationTest.cpp",
    "IntegrationTest::SamplingParamsPassedToGPUSampler"
);

// Gemma4GPUTest fixture inside IntegrationTest.cpp — dual-cache GPU
// integration cases.
deferred_gpu_test!(
    gemma4_gpu_dual_kv_cache_allocation,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::DualKVCacheGPUAllocation"
);
deferred_gpu_test!(
    gemma4_gpu_empty_image_tensors_accepted,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::EmptyImageTensorsAccepted"
);
deferred_gpu_test!(
    gemma4_gpu_decode_across_page256_boundary,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::DecodeAcrossPage256Boundary"
);
deferred_gpu_test!(
    gemma4_gpu_long_prompt_multiple_pages,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::LongPromptMultiplePagesGPU"
);
deferred_gpu_test!(
    gemma4_gpu_concurrent_requests_dual_cache,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::ConcurrentRequestsDualCacheGPU"
);
deferred_gpu_test!(
    gemma4_gpu_greedy_determinism_dual_cache,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::GreedyDeterminismDualCache"
);
deferred_gpu_test!(
    gemma4_gpu_async_dual_cache,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::AsyncDualCacheGPU"
);
deferred_gpu_test!(
    gemma4_gpu_kv_cache_budget_sizing,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::KVCacheBudgetSizingGPU"
);
deferred_gpu_test!(
    gemma4_gpu_sequential_kv_cache_recycling,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::SequentialRequestsKVCacheRecycling"
);
deferred_gpu_test!(
    gemma4_gpu_correctness_against_reference,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::CorrectnessAgainstReference"
);
deferred_gpu_test!(
    gemma4_gpu_graph_capture_warmup,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::GraphCaptureWarmup"
);
deferred_gpu_test!(
    gemma4_gpu_graph_capture_correctness_vs_eager,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::GraphCaptureCorrectnessVsEager"
);
deferred_gpu_test!(
    gemma4_gpu_graph_capture_determinism,
    "IntegrationTest.cpp",
    "Gemma4GPUTest::GraphCaptureDeterminism"
);

// IntegrationTest graph-capture cases.
deferred_gpu_test!(
    integration_graph_capture_initialize,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureInitialize"
);
deferred_gpu_test!(
    integration_graph_capture_correctness_vs_eager,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureCorrectnessVsEager"
);
deferred_gpu_test!(
    integration_graph_capture_determinism,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureDeterminism"
);
deferred_gpu_test!(
    integration_graph_capture_concurrent_requests,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureConcurrentRequests"
);
deferred_gpu_test!(
    integration_graph_capture_sequential_requests,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureSequentialRequests"
);
deferred_gpu_test!(
    integration_graph_capture_async_correctness,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureAsyncCorrectness"
);
deferred_gpu_test!(
    integration_graph_capture_no_memory_leak,
    "IntegrationTest.cpp",
    "IntegrationTest::GraphCaptureNoMemoryLeak"
);
deferred_gpu_test!(
    integration_pim_view_recreation_correctness,
    "IntegrationTest.cpp",
    "IntegrationTest::PersistentInputMapViewRecreationCorrectness"
);
deferred_gpu_test!(
    integration_pim_variable_prompt_lengths,
    "IntegrationTest.cpp",
    "IntegrationTest::PersistentInputMapVariablePromptLengths"
);
deferred_gpu_test!(
    integration_no_memory_leak_over_many_steps,
    "IntegrationTest.cpp",
    "IntegrationTest::NoMemoryLeakOverManySteps"
);
deferred_gpu_test!(
    integration_prefix_cache_output_is_correct,
    "IntegrationTest.cpp",
    "IntegrationTest::PrefixCacheOutputIsCorrect"
);
deferred_gpu_test!(
    integration_prefix_cache_output_matches_baseline,
    "IntegrationTest.cpp",
    "IntegrationTest::PrefixCacheOutputMatchesBaseline"
);

// ===== Gemma4Test.cpp (25 tests) ===========================================
//
// Most Gemma4Test cases exercise pure-CPU code paths (KVCacheConfig
// page math, weight name prefixing, EOS token sets, InputSlotMap
// arithmetic). They BELONG_ELSEWHERE — T4 / T11 already cover the
// underlying types and should be the home for these cases. Stubbed
// here only for cross-reference; the GPU-only ones are also marked.

deferred_gpu_test!(
    gemma4_model_name_is_set,
    "Gemma4Test.cpp",
    "Gemma4ModelTest::NameIsSet",
    "BELONGS_ELSEWHERE: pure-CPU ModelParams test, T4 territory"
);
deferred_gpu_test!(
    gemma4_model_dual_cache_configs,
    "Gemma4Test.cpp",
    "Gemma4ModelTest::DualCacheConfigs",
    "BELONGS_ELSEWHERE: pure-CPU, T4 territory"
);
deferred_gpu_test!(
    gemma4_model_llama_has_single_cache,
    "Gemma4Test.cpp",
    "Gemma4ModelTest::LLaMAHasSingleCache",
    "BELONGS_ELSEWHERE: pure-CPU, T4 territory"
);
deferred_gpu_test!(
    gemma4_model_hidden_size_set_for_multimodal,
    "Gemma4Test.cpp",
    "Gemma4ModelTest::HiddenSizeSetForMultimodal",
    "BELONGS_ELSEWHERE: pure-CPU, T4 territory"
);
deferred_gpu_test!(
    gemma4_input_slot_has_image_and_signal_slots,
    "Gemma4Test.cpp",
    "Gemma4InputSlotTest::Gemma4HasImageAndSignalSlots",
    "BELONGS_ELSEWHERE: pure-CPU InputSlotMap test, T3 territory"
);
deferred_gpu_test!(
    gemma4_input_slot_llama_lacks_image_and_signal_slots,
    "Gemma4Test.cpp",
    "Gemma4InputSlotTest::LLaMALacksImageAndSignalSlots",
    "BELONGS_ELSEWHERE: pure-CPU, T3 territory"
);
deferred_gpu_test!(
    gemma4_input_slot_dual_kv_group_slots,
    "Gemma4Test.cpp",
    "Gemma4InputSlotTest::DualKVGroupSlots",
    "BELONGS_ELSEWHERE: pure-CPU, T3 territory"
);
deferred_gpu_test!(
    gemma4_input_slot_total_slots_16,
    "Gemma4Test.cpp",
    "Gemma4InputSlotTest::TotalSlots16",
    "BELONGS_ELSEWHERE: pure-CPU, T3 territory"
);
deferred_gpu_test!(
    gemma4_input_slot_llama_8_slots,
    "Gemma4Test.cpp",
    "Gemma4InputSlotTest::LLaMA8Slots",
    "BELONGS_ELSEWHERE: pure-CPU, T3 territory"
);
deferred_gpu_test!(
    gemma4_page_bytes_combines_both_caches,
    "Gemma4Test.cpp",
    "Gemma4PageTest::BytesPerPageCombinesBothCaches",
    "BELONGS_ELSEWHERE: pure-CPU KVCacheConfig test, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_page_size_256_paging_arithmetic,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::PageSize256PagingArithmetic",
    "BELONGS_ELSEWHERE: pure-CPU KV page math, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_claim_with_large_page_size,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::ClaimWithLargePageSize",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_claim_crossing_page_boundary,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::ClaimCrossingPageBoundary",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_claim_exact_page_boundary,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::ClaimExactPageBoundary",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_extend_at_page_boundary,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::ExtendAtPageBoundary",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_multiple_sequences_concurrent,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::MultipleSequencesConcurrent",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_build_metadata_decode_with_page_256,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::BuildMetadataDecodeWithPage256",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_kv_build_metadata_prefill_with_page_256,
    "Gemma4Test.cpp",
    "Gemma4KVCacheTest::BuildMetadataPrefillWithPage256",
    "BELONGS_ELSEWHERE: pure-CPU, T11 territory"
);
deferred_gpu_test!(
    gemma4_weight_transform_gemma4_prefix,
    "Gemma4Test.cpp",
    "Gemma4WeightTransformTest::Gemma4Prefix",
    "BELONGS_ELSEWHERE: pure-CPU, T7 (SafeTensors / WeightLoader) territory"
);
deferred_gpu_test!(
    gemma4_weight_transform_gemma4_embed_tokens,
    "Gemma4Test.cpp",
    "Gemma4WeightTransformTest::Gemma4EmbedTokens",
    "BELONGS_ELSEWHERE: pure-CPU, T7 territory"
);
deferred_gpu_test!(
    gemma4_weight_transform_llama_prefix,
    "Gemma4Test.cpp",
    "Gemma4WeightTransformTest::LLaMAPrefix",
    "BELONGS_ELSEWHERE: pure-CPU, T7 territory"
);
deferred_gpu_test!(
    gemma4_weight_transform_no_prefix,
    "Gemma4Test.cpp",
    "Gemma4WeightTransformTest::NoPrefix",
    "BELONGS_ELSEWHERE: pure-CPU, T7 territory"
);
deferred_gpu_test!(
    gemma4_weight_transform_model_dot_only,
    "Gemma4Test.cpp",
    "Gemma4WeightTransformTest::ModelDotOnly",
    "BELONGS_ELSEWHERE: pure-CPU, T7 territory"
);
deferred_gpu_test!(
    gemma4_eos_gemma4_eos_tokens,
    "Gemma4Test.cpp",
    "Gemma4EOSTest::Gemma4EOSTokens",
    "BELONGS_ELSEWHERE: pure-CPU ModelParams test, T4 territory"
);
deferred_gpu_test!(
    gemma4_eos_llama_eos_tokens,
    "Gemma4Test.cpp",
    "Gemma4EOSTest::LLaMAEOSTokens",
    "BELONGS_ELSEWHERE: pure-CPU, T4 territory"
);

// ===== Overlap scheduling: device behavior no fake can assert ==============

deferred_gpu_test!(
    greedy_parity_overlap_matches_non_overlap,
    "needs real logits: only a device run shows that deferring the D2H copy by one \
     step leaves the argmax unchanged"
);

deferred_gpu_test!(
    prefix_cache_pages_are_committed_exactly_once_under_overlap,
    "needs a real KV cache: page-commit counting says nothing against a fake that \
     owns no pages"
);

deferred_gpu_test!(
    prefill_scatter_lands_before_the_first_decode_gather,
    "needs the device helper MEFs: the scatter/gather ordering is stream-ordered \
     device work with no host-observable proxy"
);

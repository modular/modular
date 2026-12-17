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
//! Runtime layer crate. Provides [`RuntimeBridge`] (the engine's sole
//! consumer of MAX C-API and MLRT internals), [`PersistentInputMap`],
//! [`GraphCaptureManager`], the [`ArgmaxSampler`] / [`GPUSampler`]
//! implementations, and the [`Executor`] that wires them together.

pub mod batch_trace;
pub mod block_spec_step_executor;
pub mod cpu_graph;
pub mod dp_spec;
pub(crate) mod driver;
pub use driver::attn_dispatch::KernelAttnDispatch;
pub mod ep_init;
pub mod executor;
mod expert_load_sampler;
pub mod gemma_mtp_spec_step_executor;
pub mod glm_mtp_shared;
pub mod glm_next_mtp_spec_step_executor;
mod helper_signature;
pub mod kv_leaves;
pub mod minimax_m3_dspark_input_map;
pub mod minimax_m3_dspark_spec_step_executor;
#[cfg(test)]
mod mixed_verify_conformance;
#[cfg(test)]
mod narrow_verify_conformance;

/// On-demand, request-correlated profiler control (the design's Mechanism B),
/// re-exported from the runtime shim so the binary can wire it without a
/// direct `max-sys-internal` dependency. See [`max_sys_internal::profiling`].
pub use max_sys_internal::profiling;
pub use vision_landing::publish_embedding_views;

/// Reconcile the kernel capture with the armed state on the calling thread, and
/// run the side effects a stopped capture owes its consumers.
///
/// Must run on the thread holding the CUDA context: `ensure_recording` is what
/// starts or stops the backend trace, and CUPTI subscribes on the calling
/// thread. Two things have to happen on the stopped edge and are easy to forget
/// at a second call site — the scheduler's batch-span stashing has to be turned
/// off, and the flushed trace has to be replayed into OTLP spans. A reconcile
/// without them loses the last capture's export and leaves the stashing flag set
/// for whatever runs next in the process.
pub fn reconcile_capture() {
    // Fire a linger-deferred disarm before reading the capture state, so it
    // stops and saves in this iteration rather than the next.
    engine_telemetry::prometheus::reconcile_arm_linger();
    let was_recording = profiling::is_recording();
    profiling::ensure_recording();
    let now_recording = profiling::is_recording();
    if now_recording != was_recording {
        engine_telemetry::kernel_export::set_capture_recording(now_recording);
    }
    if was_recording && !now_recording {
        // Replayed on a detached thread so a GPU loop calling this never blocks.
        engine_telemetry::kernel_export::export_last_kineto_trace();
    }
}

/// A new driver C API handle to `tensor`'s memory, an `M_DriverBuffer *` as
/// an integer, which is how a tensor's device memory crosses to a library that
/// copies through the driver C API, such as the dKV connector, without its
/// address. The caller owns the handle and releases it with
/// `M_DriverBufferDestroy`.
///
/// # Errors
/// A null tensor, or one with no storage.
pub fn tensor_driver_buffer_handle(tensor: &engine_core::TensorHandle) -> Result<u64, String> {
    driver::Buffer::from_tensor(tensor)
        .map(|buffer| buffer.into_raw() as u64)
        .map_err(|e| e.to_string())
}

pub mod diffusion_av_executor;
pub mod diffusion_executor;
pub mod graph_capture_manager;
mod graph_input_stager;

/// The stager's surface a caller outside this crate feeds a graph through:
/// the stager itself, the descriptor each input is declared with, the
/// device backing its buffers take, the staging handle one step writes
/// through and the receipt of its send, and the scalars it stages, with their
/// byte view and a shape's element count. The rest of the module stays free
/// to change.
pub mod graph_staging {
    pub use crate::graph_input_stager::{
        DeviceBacking, GraphInputStager, InputDescriptor, Scalar, Sent, Staging, StagingLayout,
        as_bytes, elements,
    };
}
pub mod hisparse;
mod label_scores;
mod logit_argmax;
#[cfg(test)]
mod minimax_h3_golden_replay;
#[cfg(test)]
mod minimax_h3_vision_golden_replay;
pub mod numa;
pub mod overlap_executor;
pub mod persistent_input_map;
pub mod pinned_host;
pub mod pipeline_media;
pub mod pipeline_spec_stage;
pub mod pipeline_stage_executor;
pub mod pipeline_stage_runner;
pub mod pipeline_transport;
pub mod registry_launch_gate;
pub mod runtime_bridge;
pub mod sampler;
pub mod spec_capture;
#[cfg(test)]
mod spec_context_conformance;
mod spec_context_overlap;
pub mod spec_feed;
pub mod spec_probability_store;
pub mod spec_runtime;
pub mod step_chain;
#[cfg(test)]
mod unified_test_rig;
pub mod unified_warmup;
mod vision_arena;
#[cfg(test)]
mod vision_arena_fill_tests;
pub mod vision_executor;
pub mod vision_identity;
pub mod vision_landing;
pub mod vision_preprocess_graph;
pub mod vision_weights;

pub use block_spec_step_executor::BlockSpecStepExecutor;
pub use diffusion_av_executor::{
    AvCapabilities, AvDiffusionExecutor, AvDumpSink, AvDumpTensor, AvEncodeInput, AvEncoder,
    AvHooks, AvKeyframes, AvRequestError, AvStateRows, AvTensorBytes, new_diffusion_executor,
};
pub use diffusion_executor::DiffusionExecutor;
pub use driver::{accelerator_api, accelerator_geometry};
pub use executor::{
    Executor, LoadedVisionEncoder, load_artifact_vision_encoder, load_vision_encoder,
};
pub use gemma_mtp_spec_step_executor::GemmaMtpSpecStepExecutor;
pub use graph_capture_manager::{
    CaptureTarget, CapturedEntry, GraphCaptureManager, decode_probe_lengths,
};
pub use graph_input_stager::CachedGPUView;
pub use minimax_m3_dspark_spec_step_executor::MiniMaxM3DsparkSpecStepExecutor;
pub use persistent_input_map::PersistentInputMap;
pub use pipeline_media::{PipelineMedia, PipelineMediaGuard};
pub use pipeline_spec_stage::PipelineSpecStage;
pub use pipeline_stage_executor::{
    BoundaryTensorShape, PendingForward, PipelineStageExecutor, PipelineStageKind,
    PipelineStageOutput,
};
pub use pipeline_stage_runner::{
    PipelineStageRunner, PipelineStageRunnerConfig, StageCompute, StageForward, StageGeometry,
    StageGroup, pipeline_plan_to_batch, validate_activation,
};
pub use pipeline_transport::{PipelineActivationTransport, PipelineNcclChannel};
pub use runtime_bridge::{RuntimeBridge, ensure_mojo_jit_lib_paths};
pub use sampler::{ArgmaxSampler, DEFAULT_TOP_K, DEFAULT_TOP_P, GPUSampler};
pub use spec_runtime::{
    ContextStaging, ContextSubmit, RuntimeSpecStepExecutor, SpecContextForward, SpecOverlapHelpers,
    WarmupCapture, fused_forward_batch, record_committed_verify, spec_step_inputs,
};
pub use vision_executor::{
    GEMMA4_VISION_SUBMODEL_NAME, Gemma4Encoder, MINIMAX_M3_VISION_SUBMODEL_NAME, MiniMaxM3Encoder,
    PlannedVisionEncoder, QWEN3_5_VISION_SUBMODEL_NAME, Qwen3_5Encoder, VisionEncoder,
    fill_batch_vision,
};

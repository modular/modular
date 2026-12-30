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
//! Engine parts over a scheduler-test cache, for the tests that boot an
//! engine around a fake executor.

use std::sync::Arc;

use engine_core::{Executor, RuntimeBridge, SamplerConfig, pipeline_artifact::KVCacheLayout};
use engine_driver::{EngineParts, EngineSettings};
use engine_sched::{DefaultSchedulingPolicy, Scheduler, SchedulerConfig};
use smallvec::SmallVec;

/// Width of the fixture's logits.
pub const VOCAB: usize = 128_256;

/// A text engine's settings: `max_batch_size` rows of `max_seq_len` tokens,
/// default sampling, every optional mode off.
pub fn settings(max_batch_size: usize, max_seq_len: usize) -> EngineSettings {
    EngineSettings {
        max_batch_size,
        max_seq_len,
        max_queue_size: 0,
        sampler: SamplerConfig::default(),
        min_new_tokens: 0,
        media: false,
        overlap: false,
        ep_idle_step: false,
        block_diffusion: false,
        block_diffusion_canvas_length: 0,
        reasoning_token_ids: None,
        diffusion: None,
        watermark: None,
    }
}

/// The schedule `settings` implies: its rows and context, the rest the
/// scheduler's test defaults.
pub fn schedule(settings: &EngineSettings) -> SchedulerConfig {
    SchedulerConfig {
        max_batch_size: settings.max_batch_size,
        max_seq_len: settings.max_seq_len,
        ..SchedulerConfig::default()
    }
}

/// A layout with no KV cache.
pub fn no_kv() -> KVCacheLayout {
    KVCacheLayout {
        page_size: 128,
        caches: Vec::new(),
    }
}

/// The parts of an engine on device 0 over a 64-page scheduler-test cache
/// for `layout`, scheduling by `schedule` under `policy` and stopping on
/// `eos_token_ids`.
pub fn parts(
    settings: EngineSettings,
    schedule: SchedulerConfig,
    layout: &KVCacheLayout,
    eos_token_ids: &[i64],
    policy: Option<DefaultSchedulingPolicy>,
    rt: Box<dyn RuntimeBridge>,
    executor: Box<dyn Executor>,
) -> EngineParts {
    let bounds = engine_kv::LayoutBounds {
        data_parallel_degree: schedule.data_parallel_degree,
        prefix_caching: schedule.enable_prefix_caching,
        ..engine_kv::LayoutBounds::for_test(settings.max_seq_len, settings.max_batch_size)
    };
    let kv = Arc::new(engine_kv::UnifiedKvCache::for_scheduler_test(
        layout, &bounds, 64,
    ));
    let speculation = schedule.speculation;
    EngineParts {
        settings,
        rt,
        executor,
        scheduler: Scheduler::for_test(schedule, Arc::clone(&kv), policy, VOCAB),
        kv,
        eos_token_ids: SmallVec::from_slice(eos_token_ids),
        vocab_size: VOCAB,
        speculation,
        device_ordinals: vec![0],
        host_tier: None,
        transfer: None,
        dkv: None,
    }
}

/// Llama 3's end-of-turn ids.
pub const LLAMA3_EOS: [i64; 3] = [128_001, 128_008, 128_009];

/// [`parts`] of a cache-less engine with `max_batch_size` rows of
/// `max_seq_len` tokens that stops on [`LLAMA3_EOS`].
pub fn plain_parts(
    max_batch_size: usize,
    max_seq_len: usize,
    policy: Option<DefaultSchedulingPolicy>,
    rt: Box<dyn RuntimeBridge>,
    executor: Box<dyn Executor>,
) -> EngineParts {
    let settings = settings(max_batch_size, max_seq_len);
    let schedule = schedule(&settings);
    parts(
        settings,
        schedule,
        &no_kv(),
        &LLAMA3_EOS,
        policy,
        rt,
        executor,
    )
}

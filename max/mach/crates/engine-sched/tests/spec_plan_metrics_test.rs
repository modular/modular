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
//! One isolated registry observes the scheduler's final plans.

use std::{collections::BTreeMap, sync::Arc};

use engine_core::{
    Config, EmbeddingSource, Request, RequestId, RequestImage, SampledToken, SpecAlgorithm,
    SpecDecodeConfig,
    ready_batch::{ExecutionResult, ReadyBatch, SpecStepPlan},
    request::MediaGrid,
};
use engine_sched::{DefaultSchedulingConfig, DefaultSchedulingPolicy, Scheduler};
use smallvec::smallvec;

mod common;

use common::{model, samples_by_label, unified_sched};

fn scheduler(spec: bool) -> Scheduler {
    scheduler_for_id(
        spec,
        "modular/MiniMax-M3.1-preview-tp",
        SpecAlgorithm::Dflash,
    )
}

fn scheduler_for_id(spec: bool, id: &str, algorithm: SpecAlgorithm) -> Scheduler {
    let mut model = model();
    if spec {
        model.name = id.into();
        model.kv_cache_configs.push(
            engine_core::model_registry::spec_draft_kv_group(&model.name, algorithm).unwrap(),
        );
    }
    unified_sched(
        Config {
            max_batch_size: 4,
            max_seq_len: 8192,
            spec: SpecDecodeConfig {
                enabled: spec,
                k: 7,
                algorithm,
                ..SpecDecodeConfig::default()
            },
            ..Config::default()
        },
        model,
        256,
        Some(DefaultSchedulingPolicy::new(DefaultSchedulingConfig {
            enable_in_flight_batching: true,
            ..DefaultSchedulingConfig::default()
        })),
    )
}

fn request(id: u64, tokens: &[i64]) -> Request {
    Request {
        id: RequestId(id),
        prompt_tokens: tokens.iter().copied().collect(),
        max_new_tokens: 64,
        ignore_eos: true,
        ..Request::default()
    }
}

fn vision_request(id: u64, tokens: &[i64]) -> Request {
    let mut req = request(id, tokens);
    req.images.push(RequestImage {
        content_key: 100,
        image_token_indices: smallvec![1, 2],
        num_tokens: 2,
        source: EmbeddingSource::HostBytes(Arc::from(Vec::new().into_boxed_slice())),
        grid: MediaGrid::Unknown,
        positions: None,
    });
    req.media_content_keys.push(100);
    req
}

fn result(batch: ReadyBatch) -> ExecutionResult {
    let rows = batch.batch_size();
    ExecutionResult {
        batch,
        sampled_tokens: (0..rows)
            .map(|_| smallvec![SampledToken::new(99)])
            .collect(),
        request_errors: Vec::new(),
        spec_next_draft_tokens: Some(
            (0..rows)
                .map(|_| smallvec![10, 11, 12, 13, 14, 15, 16])
                .collect(),
        ),
        spec_next_draft_scores: None,
        spec_verify_lengths: None,
        step_timing: None,
    }
}

#[test]
fn constructed_plans_reach_metrics() {
    // The engine loop runs on a 16 MiB stack; a debug `construct_batch` with
    // images outgrows a test thread's default 2 MiB.
    std::thread::Builder::new()
        .stack_size(16 << 20)
        .spawn(|| {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .unwrap();
            let _guard = runtime.enter();
            plans_reach_metrics();
        })
        .unwrap()
        .join()
        .unwrap();
}

fn plans_reach_metrics() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    let mut plain = scheduler(false);
    assert!(plain.construct_batch().is_none());
    plain.enqueue(request(1, &[1, 2, 3]));
    assert_eq!(
        plain.construct_batch().unwrap().spec_plan,
        SpecStepPlan::Plain
    );

    let mut spec = scheduler(true);
    spec.enqueue(request(1, &[1, 2, 3]));
    let context = spec.construct_batch().unwrap();
    assert_eq!(context.spec_plan, SpecStepPlan::Context);
    spec.advance(&result(context));
    for _ in 0..3 {
        let verify = spec.construct_batch().unwrap();
        assert_eq!(verify.spec_plan, SpecStepPlan::Verify { k: 7 });
        spec.advance(&result(verify));
    }

    assert_eq!(
        samples_by_label(
            &registry,
            "max_spec_decode_planned_step_count_total",
            "plan"
        ),
        BTreeMap::from([
            ("plain".into(), 1),
            ("verify".into(), 3),
            ("context".into(), 1),
        ])
    );

    let mut dspark = scheduler_for_id(
        true,
        "modular/MiniMax-M3.1-preview-ep8-dp8",
        SpecAlgorithm::Dspark,
    );
    dspark.enqueue(vision_request(1, &[1, 2, 3, 4, 5]));
    let context = dspark.construct_batch().unwrap();
    assert!(context.vision.is_some());
    assert_eq!(context.spec_plan, SpecStepPlan::Context);
    dspark.advance(&result(context));
    for _ in 0..3 {
        let verify = dspark.construct_batch().unwrap();
        assert_eq!(verify.spec_plan, SpecStepPlan::Verify { k: 7 });
        assert!(verify.vision.is_none());
        assert_eq!(
            verify.spec_draft_tokens.as_ref().unwrap()[0].as_slice(),
            [10, 11, 12, 13, 14, 15, 16],
        );
        dspark.advance(&result(verify));
    }
}

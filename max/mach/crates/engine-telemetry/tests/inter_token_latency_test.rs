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
//! ITL export contract, isolated because the meter provider is process-global.

use engine_telemetry::{
    metrics::{RequestFinishReason, record_request_itl_ms, record_request_metrics, set_model},
    timing::RequestTracker,
};

mod common;

#[tokio::test]
async fn itl_exports_max_name_milliseconds_model_and_latency_buckets() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    set_model("itl-test");
    record_request_itl_ms(12.0);
    record_request_itl_ms(30.0);

    let tracker = RequestTracker::new();
    tracker.begin_decode_phase();
    tracker.record_osl(2);
    tracker.finish_request();
    record_request_metrics(&tracker, RequestFinishReason::Stop);

    let (count, sum, buckets) = common::histogram(&registry, "max_itl_milliseconds");
    assert_eq!((count, sum), (2, 42));
    let (_, _, tpot_buckets) = common::histogram(&registry, "max_request_tpot_milliseconds");
    let (_, _, ttft_buckets) = common::histogram(&registry, "max_request_ttft_milliseconds");
    assert_eq!(
        buckets.keys().collect::<Vec<_>>(),
        tpot_buckets.keys().collect::<Vec<_>>()
    );
    assert_eq!(
        buckets.keys().collect::<Vec<_>>(),
        ttft_buckets.keys().collect::<Vec<_>>()
    );
    let exposition = common::exposition(&registry);
    assert!(exposition.lines().any(|line| {
        line.starts_with("max_itl_milliseconds_count{") && line.contains("model=\"itl-test\"")
    }));
}

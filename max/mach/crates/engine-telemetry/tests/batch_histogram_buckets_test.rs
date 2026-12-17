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
//! Discrete counts retain useful resolution through the Prometheus exporter.

use engine_telemetry::metrics::{
    BatchKind, record_batch_constructed, record_batch_pending_reqs, record_batch_terminated_reqs,
    record_prefix_defer_claim,
};

mod common;

#[tokio::test]
async fn discrete_histograms_export_exact_small_counts_and_bounded_large_counts() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();
    let values = [0_u64, 1, 40, 64, 80, 128, 512, 16_384, 20_000];
    for value in values {
        record_batch_constructed(value, 0, 0, 0.0, BatchKind::Decode);
        record_batch_pending_reqs(value, BatchKind::Decode);
        record_batch_terminated_reqs(value);
        record_prefix_defer_claim(0, u32::try_from(value).unwrap());
    }

    let families = [
        "max_batch_size",
        "max_scheduler_batch_pending_reqs",
        "max_batch_terminated_reqs",
        "max_cache_prefix_defer_wait_steps",
    ];
    for name in families {
        let (count, sum, buckets) = common::histogram(registry, name);
        assert_eq!((count, sum), (9, 37_209), "{name}");
        for bound in 0..=128 {
            assert!(buckets.contains_key(&bound.to_string()), "{name}: {bound}");
        }
        assert_eq!(buckets["0"], 1, "{name}");
        assert_eq!(buckets["79"], 4, "{name}");
        assert_eq!(buckets["80"], 5, "{name}");
        assert_eq!(buckets["16384"], 8, "{name}");
        assert_eq!(buckets["+Inf"], 9, "{name}");

        let mut finite: Vec<f64> = buckets
            .keys()
            .filter(|bound| bound.as_str() != "+Inf")
            .map(|bound| bound.parse().unwrap())
            .collect();
        finite.sort_by(f64::total_cmp);
        assert_eq!(
            finite.len(),
            180,
            "{name}: keep the bucket-series budget bounded"
        );
        assert!(finite.windows(2).all(|pair| pair[0] < pair[1]), "{name}");
        assert!(
            finite
                .windows(2)
                .filter(|pair| pair[0] >= 128.0)
                .all(|pair| pair[1] / pair[0] <= 1.1 + 1e-12),
            "{name}"
        );
        assert_eq!(finite.last(), Some(&16_384.0), "{name}");
    }

    for kind in [BatchKind::Prefill, BatchKind::Mixed] {
        record_batch_constructed(1, 0, 0, 0.0, kind);
        record_batch_pending_reqs(1, kind);
    }
    let exposition = common::exposition(registry);
    let series = exposition
        .lines()
        .filter(|line| !line.starts_with('#'))
        .filter_map(|line| line.split(['{', ' ']).next())
        .filter(|sample| {
            families.iter().any(|family| {
                sample
                    .strip_prefix(family)
                    .is_some_and(|suffix| matches!(suffix, "_bucket" | "_sum" | "_count"))
            })
        })
        .count();
    assert_eq!(
        series, 1_464,
        "eight label sets must stay within the per-pod budget"
    );
}

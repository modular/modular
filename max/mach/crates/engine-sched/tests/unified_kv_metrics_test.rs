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
//! The unified KV pool's `max.kv.*` series: the scheduler exports
//! `UnifiedKvCache::stats` once per constructed batch, gauges as sampled and
//! counters as deltas. Scraped back out of a real registry.

use std::sync::Arc;

use engine_core::request::{Request, RequestId};
use engine_kv::{
    UnifiedKvCache,
    pool::testing::{TestSpec, family_prompt},
};
use engine_sched::{Scheduler, SchedulerConfig};

mod common;

const PAGE: usize = 16;

fn series(text: &str, name: &str) -> Vec<(String, f64)> {
    text.lines()
        .filter(|l| l.starts_with(name) && !l.starts_with('#'))
        .filter_map(|l| {
            let (k, v) = l.rsplit_once(' ')?;
            Some((k.to_owned(), v.parse().ok()?))
        })
        .collect()
}

#[tokio::test]
async fn the_pool_exports_its_gauges_and_counter_deltas_per_batch() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    let ts = TestSpec::new().full("kv", 1).max_seq_len(128).max_batch(4);
    let kv = Arc::new(UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(16)));
    let config = SchedulerConfig {
        max_batch_size: 4,
        max_seq_len: 128,
        enable_prefix_caching: true,
        ..SchedulerConfig::default()
    };
    let mut sched = Scheduler::for_test(config, kv.clone(), None, 1000);
    let tokens: Vec<i64> = family_prompt(1, usize::MAX / 2, 0, 3 * PAGE)
        .into_iter()
        .map(i64::from)
        .collect();
    sched.request_manager().enqueue(Request {
        id: RequestId(1),
        prompt_tokens: tokens.iter().copied().collect(),
        max_new_tokens: 2,
        ..Request::default()
    });
    let batch = sched.construct_batch().expect("prefill");
    assert!(batch.is_prefill());
    let text = common::exposition(&registry);
    let admits = series(&text, "max_kv_events_total");
    assert!(
        admits
            .iter()
            .any(|(k, v)| k.contains("event=\"admits\"") && *v >= 1.0),
        "the admission is counted: {admits:?}"
    );
    assert!(
        series(&text, "max_kv_leaf_pages")
            .iter()
            .any(|(k, v)| k.contains("state=\"active\"") && *v > 0.0),
        "the seated request holds pages"
    );
    assert!(!series(&text, "max_kv_pool_bytes").is_empty());
    assert!(!series(&text, "max_kv_fragmentation").is_empty());
    assert!(!series(&text, "max_kv_huge_pages").is_empty());
    assert!(!series(&text, "max_kv_missing_free_huge_blocks").is_empty());
    assert!(!series(&text, "max_kv_leaf_evictable_huge_blocks").is_empty());
    assert!(!series(&text, "max_kv_leaf_active_density").is_empty());
}

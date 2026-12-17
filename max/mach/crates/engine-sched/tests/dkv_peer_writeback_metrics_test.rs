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
//! The peer write-back counters reach the registry under the names MAX
//! exports, as deltas, and the hold latency as each interval's mean hold.
//!
//! One test per binary: `install_meter_provider` is process-global.

use engine_core::KvStats;

mod common;

fn value(text: &str, name: &str) -> f64 {
    text.lines()
        .find(|l| l.starts_with(name) && !l.starts_with('#'))
        .and_then(|l| l.rsplit_once(' '))
        .and_then(|(_, v)| v.parse().ok())
        .unwrap_or_else(|| panic!("no sample of {name} in\n{text}"))
}

#[tokio::test]
async fn the_peer_write_back_counters_export_under_max_names() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();
    let first = KvStats {
        peer_writeback_blocks: 4,
        peer_writeback_blocks_evicted: 1,
        peer_writeback_blocks_dropped: 2,
        peer_writeback_held_offloads: 2,
        peer_writeback_hold_ms: 30.0,
        peer_writeback_hold_expired: 1,
        ..KvStats::default()
    };
    first.record_metrics(None);
    let second = KvStats {
        peer_writeback_blocks: 10,
        peer_writeback_held_offloads: 3,
        peer_writeback_hold_ms: 70.0,
        ..first.clone()
    };
    second.record_metrics(Some(&first));
    // Nothing new, so no hold sample either.
    second.record_metrics(Some(&second));

    let text = common::exposition(&registry);
    for (name, want) in [
        ("max_dkv_peer_writeback_blocks_total", 10.0),
        ("max_dkv_peer_writeback_blocks_evicted_total", 1.0),
        ("max_dkv_peer_writeback_blocks_dropped_total", 2.0),
        ("max_dkv_peer_writeback_hold_expired_total", 1.0),
        ("max_dkv_peer_writeback_held_offloads_total", 3.0),
        (
            "max_dkv_peer_writeback_hold_latency_milliseconds_count",
            2.0,
        ),
        ("max_dkv_peer_writeback_hold_latency_milliseconds_sum", 55.0),
    ] {
        assert_eq!(value(&text, name), want, "{name}");
    }
}

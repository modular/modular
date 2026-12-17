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
//! Per-class default-bucket eviction attribution, scraped from a real registry.

use engine_telemetry::metrics::record_default_bucket_evictions;

mod common;

use common::samples_by_label;

#[tokio::test]
async fn default_bucket_evictions_are_separate_per_class() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    record_default_bucket_evictions(0, 3);
    record_default_bucket_evictions(1, 5);
    record_default_bucket_evictions(0, 2);

    let evictions = samples_by_label(
        &registry,
        "max_cache_default_bucket_evictions_total",
        "class",
    );
    assert_eq!(evictions.get("0").copied(), Some(5));
    assert_eq!(evictions.get("1").copied(), Some(5));
    assert_eq!(evictions.get("").copied(), None);
    assert_eq!(evictions.len(), 2);
}

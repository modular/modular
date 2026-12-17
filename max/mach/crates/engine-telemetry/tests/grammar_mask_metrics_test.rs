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
//! Grammar mask timing and cache churn instruments, scraped from a real
//! registry.
//!
//! One test per binary, for the reason `graph_capture_test.rs` documents:
//! `install_meter_provider` is process-global and the registry is a `OnceLock`,
//! so a second test here would bind to the first test's provider.

use std::time::Duration;

use engine_telemetry::metrics::{
    GrammarCacheChurn, GrammarFillPosition, GrammarSizeBucket, GrammarWalkMode,
    record_grammar_cache_churn, record_grammar_mask_fill, record_grammar_spec_walk,
};

/// `max/mach/docs/instrumentation.md` documents these names and label values as a
/// contract, so this asserts exact exported names and tags.
#[tokio::test]
async fn grammar_mask_instruments_export_exact_names_and_tags() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    let sample = |name: &str, tags: &[(&str, &str)]| -> Option<f64> {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        buf.lines()
            .filter(|line| !line.starts_with('#'))
            .find(|line| {
                line.split(['{', ' ']).next() == Some(name)
                    && tags
                        .iter()
                        .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
            })
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse::<f64>().ok())
    };

    let size = GrammarSizeBucket::of(200 << 20);
    record_grammar_mask_fill(Duration::from_millis(1), GrammarFillPosition::First, size);
    for _ in 0..3 {
        record_grammar_mask_fill(Duration::from_millis(1), GrammarFillPosition::Window, size);
    }
    record_grammar_spec_walk(Duration::from_millis(4), size, GrammarWalkMode::Split);
    record_grammar_cache_churn(GrammarCacheChurn {
        evicted_for_entries: 2,
        evicted_for_bytes: 1,
        recompiled: true,
    });
    record_grammar_cache_churn(GrammarCacheChurn {
        evicted_for_bytes: 1,
        ..GrammarCacheChurn::default()
    });

    assert_eq!(
        sample(
            "max_grammar_mask_fill_duration_milliseconds_count",
            &[("position", "first"), ("grammar_size", "lt_256mib")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample(
            "max_grammar_mask_fill_duration_milliseconds_count",
            &[("position", "window"), ("grammar_size", "lt_256mib")]
        ),
        Some(3.0),
        "draft-position fills are their own series",
    );
    assert_eq!(
        sample(
            "max_grammar_spec_walk_duration_milliseconds_count",
            &[("grammar_size", "lt_256mib"), ("walk", "split")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample(
            "max_grammar_cache_eviction_count_total",
            &[("reason", "entries")]
        ),
        Some(2.0),
    );
    assert_eq!(
        sample(
            "max_grammar_cache_eviction_count_total",
            &[("reason", "bytes")]
        ),
        Some(2.0),
    );
    assert_eq!(
        sample("max_grammar_cache_recompile_count_total", &[]),
        Some(1.0),
        "a churn without a recompile adds none",
    );
}

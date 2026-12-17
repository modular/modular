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
//! Per-tier prefix-cache hit attribution, scraped from a real registry.
//!
//! Lives in its own integration binary for the same reason as
//! `batch_throughput_test.rs`: `install_meter_provider` is process-global and
//! the registry is a `OnceLock`, so one test per binary is the only way to know
//! the provider was installed before first use.

// Exported counter values are exact small integers; the text exposition renders
// them as floats, so reading them back through `f64` cannot lose anything.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::collections::BTreeMap;

use engine_telemetry::metrics::{PrefixTierTokens, record_prefix_cache_admission};
use prometheus::Registry;

/// Every exported sample of the metric family whose mangled name starts with
/// `prefix`, as tier label (empty string when untagged) to value.
///
/// Prefix matching rather than an exact name because the exporter appends the
/// unit and `_total`; the tier labels themselves are what the assertions pin.
fn samples_by_tier(registry: &Registry, prefix: &str) -> BTreeMap<String, u64> {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    let mut out = BTreeMap::new();
    for line in buf.lines().filter(|l| !l.starts_with('#')) {
        let Some(name) = line.split(['{', ' ']).next() else {
            continue;
        };
        if !name.starts_with(prefix) {
            continue;
        }
        let tier = line
            .split_once("tier=\"")
            .and_then(|(_, rest)| rest.split_once('"'))
            .map_or(String::new(), |(t, _)| t.to_string());
        let Some((_, value)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(value) = value.parse::<f64>() else {
            continue;
        };
        *out.entry(tier).or_insert(0u64) += value as u64;
    }
    out
}

/// CLIN-1785: `max.cache.hits` carries a `tier` attribute, and the whole design
/// rests on one invariant — the per-tier series SUM to the counter's untagged
/// total. That is what lets the dashboard replace a cross-service subtraction
/// (which went negative) with a direct grouped query while every existing
/// ungrouped query keeps reading the same number.
///
/// So this asserts three things that together pin the invariant:
/// every tier's own value, that they sum to the tokens recorded, and that NO
/// untagged hit series exists alongside them — an untagged point emitted next to
/// the tagged ones would double the total for any query that does not filter,
/// which is the subtlest way to break a counter that looks correct per tier.
///
/// Misses stay untagged on purpose: a missed token was served by no tier.
#[tokio::test]
async fn cache_hit_tiers_sum_to_the_untagged_total() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    // A resolved split across device and both dKV tiers, then an unresolved one
    // (the shape a multi-group round or MAX v1 reports): 768 of 1024 cached,
    // then 512 of 1024.
    record_prefix_cache_admission(
        PrefixTierTokens {
            g0: 128,
            g1: 256,
            g2: 384,
            external: 0,
        },
        1024,
    );
    record_prefix_cache_admission(
        PrefixTierTokens {
            g0: 0,
            g1: 0,
            g2: 0,
            external: 512,
        },
        1024,
    );

    let hits = samples_by_tier(&registry, "max_cache_hits");
    assert!(
        !hits.is_empty(),
        "max.cache.hits must be exported; nothing matched the name prefix"
    );

    // Each tier carries exactly its own tokens: a regression that folds one
    // tier into another, or drops the unresolved bucket, fails here rather than
    // only in a total that still happens to add up.
    assert_eq!(hits.get("g0").copied(), Some(128), "device tokens");
    assert_eq!(hits.get("g1").copied(), Some(256), "dKV G1 tokens");
    assert_eq!(hits.get("g2").copied(), Some(384), "dKV G2 tokens");
    assert_eq!(
        hits.get("external").copied(),
        Some(512),
        "off-device tokens whose tier was not attributable"
    );

    // No untagged hit series: an untagged point alongside the tagged ones would
    // double every ungrouped query's total.
    assert_eq!(
        hits.get("").copied(),
        None,
        "every hit point must carry a tier; an untagged one double-counts"
    );

    // THE invariant: the tiers partition the hit total exactly.
    let recorded = PrefixTierTokens {
        g0: 128,
        g1: 256,
        g2: 384,
        external: 0,
    }
    .total()
        + PrefixTierTokens {
            external: 512,
            ..Default::default()
        }
        .total();
    let exported: u64 = hits.values().sum();
    assert_eq!(
        exported, recorded,
        "per-tier hit series must sum to the tokens recorded ({recorded})"
    );

    // Misses are untagged, and count only what no tier served.
    let misses = samples_by_tier(&registry, "max_cache_misses");
    assert_eq!(
        misses.get("").copied(),
        Some(768),
        "misses stay untagged: (1024-768) + (1024-512)"
    );
    assert_eq!(
        misses.len(),
        1,
        "misses must carry no tier attribute at all"
    );

    // A full miss adds no hit tokens but must still stamp g0, so the counter
    // exists from the first admission. Before the tier attribute a full miss
    // recorded 0 and an ungrouped query read 0; skipping every empty tier would
    // leave the family absent and that query would read no-data instead, which
    // looks like a broken panel rather than a cold cache.
    let g0_before = hits.get("g0").copied();
    record_prefix_cache_admission(PrefixTierTokens::default(), 512);
    let after = samples_by_tier(&registry, "max_cache_hits");
    assert_eq!(
        after.get("g0").copied(),
        g0_before,
        "a full miss must keep the g0 series present without adding tokens"
    );
    assert_eq!(
        after.get("external").copied(),
        Some(512),
        "a full miss must not disturb the other tiers"
    );
}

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
//! Shared fixtures for the scheduler test binaries that read process-global
//! telemetry: one registry per binary, a unified-pool scheduler, and exposition
//! readers.

// Compiled into each binary separately, and no binary uses all of it.
#![allow(dead_code)]
// Exported counter and histogram values are exact small integers; the text
// exposition renders them as floats, so reading them back through `f64` cannot
// lose anything. `cast_precision_loss` likewise: the fixture's page counts are
// two-digit.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]

use std::{collections::BTreeMap, sync::Arc};

use engine_core::{Config, KVCacheConfig, ModelParams};
use engine_kv::UnifiedKvCache;
use engine_sched::{DefaultSchedulingPolicy, Scheduler};
use prometheus::Registry;
use smallvec::smallvec;

/// Page size the fixture models. Deliberately NOT 128: a registry entry raises
/// `page_size` to `head_dim`, so a call site that hard-coded the common value
/// would report the right shape at the wrong scale, and only a token count that
/// is not a multiple of 128 catches it.
pub const PAGE_SIZE: usize = 256;

/// A scheduler over the real unified KV pool (one full-attention leaf) on a fake
/// bridge, `pages` pages big, with the seat cap and context bound of `config`:
/// the same wiring the engine boots, nothing faked but the forward.
#[must_use]
#[allow(clippy::needless_pass_by_value)] // call sites build the model inline
pub fn unified_sched(
    config: Config,
    model: ModelParams,
    pages: u64,
    policy: Option<DefaultSchedulingPolicy>,
) -> Scheduler {
    let cache = UnifiedKvCache::for_scheduler_test(&config, &model, pages);
    Scheduler::new(config, &model, Arc::new(cache), policy)
}

pub fn model() -> ModelParams {
    ModelParams {
        name: "test/windowed".into(),
        kv_cache_configs: smallvec![KVCacheConfig {
            num_layers: 4,
            num_kv_heads: 4,
            head_dim: PAGE_SIZE,
            ..Default::default()
        }],
        page_size: PAGE_SIZE,
        vocab_size: 1024,
        ..Default::default()
    }
}

#[must_use]
pub fn exposition(registry: &Registry) -> String {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf
}

/// Every exported sample of the family named exactly `name`, as the value of
/// the `label` attribute to value.
#[must_use]
pub fn samples_by_label(registry: &Registry, name: &str, label: &str) -> BTreeMap<String, u64> {
    let needle = format!("{label}=\"");
    let mut out = BTreeMap::new();
    for line in exposition(registry).lines().filter(|l| !l.starts_with('#')) {
        if line.split(['{', ' ']).next() != Some(name) {
            continue;
        }
        let value = line
            .split_once(&needle)
            .and_then(|(_, rest)| rest.split_once('"'))
            .map_or(String::new(), |(v, _)| v.to_string());
        let Some((_, count)) = line.rsplit_once(' ') else {
            continue;
        };
        *out.entry(value).or_insert(0u64) += count.parse::<f64>().unwrap() as u64;
    }
    out
}

/// One histogram family's `_count` and `_sum`.
#[must_use]
pub fn histogram_count_and_sum(registry: &Registry, family: &str) -> (u64, u64) {
    let (mut count, mut sum) = (0u64, 0u64);
    for line in exposition(registry).lines().filter(|l| !l.starts_with('#')) {
        let Some(series) = line.split(['{', ' ']).next() else {
            continue;
        };
        let Some((_, value)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(value) = value.parse::<f64>() else {
            continue;
        };
        match series.strip_prefix(family) {
            Some("_count") => count += value as u64,
            Some("_sum") => sum += value as u64,
            _ => {}
        }
    }
    (count, sum)
}

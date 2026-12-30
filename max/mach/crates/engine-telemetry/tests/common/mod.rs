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
//! Registry-scraping fixtures shared by the crate's integration tests.

// Each test module includes its own copy and uses only some of the helpers.
#![allow(dead_code)]
// Exported counter and histogram values are exact small integers; the text
// exposition renders them as floats, so reading them back through `f64` cannot
// lose anything.
#![allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]

use std::{
    collections::BTreeMap,
    net::{TcpListener, TcpStream},
    time::{Duration, Instant},
};

use prometheus::Registry;

/// The exposition text, as the exporter renders it.
#[must_use]
pub fn exposition(registry: &Registry) -> String {
    let mut buf = String::new();
    prometheus::TextEncoder::new()
        .encode_utf8(&registry.gather(), &mut buf)
        .unwrap();
    buf
}

/// Every exported sample of the metric family named exactly `name`, as the
/// value of its `label` attribute (empty string when untagged) to value.
///
/// Exact name matching, not a prefix: the exporter mangles dots to underscores
/// and appends both the unit and `_total`, so a substring match cannot tell
/// `max_batch_executed_time_total` from `..._milliseconds_total`.
#[must_use]
pub fn samples_by_label(registry: &Registry, name: &str, label: &str) -> BTreeMap<String, u64> {
    let needle = format!("{label}=\"");
    let mut out = BTreeMap::new();
    for line in exposition(registry).lines().filter(|l| !l.starts_with('#')) {
        if line.split(['{', ' ']).next() != Some(name) {
            continue;
        }
        let attribute = line
            .split_once(&needle)
            .and_then(|(_, rest)| rest.split_once('"'))
            .map_or(String::new(), |(a, _)| a.to_string());
        let Some((_, value)) = line.rsplit_once(' ') else {
            continue;
        };
        let Ok(value) = value.parse::<f64>() else {
            continue;
        };
        *out.entry(attribute).or_insert(0u64) += value as u64;
    }
    out
}

/// One histogram family's `_count`, `_sum`, and cumulative buckets keyed by
/// their `le` bound.
#[must_use]
pub fn histogram(registry: &Registry, family: &str) -> (u64, u64, BTreeMap<String, u64>) {
    let (mut count, mut sum) = (0u64, 0u64);
    let mut buckets = BTreeMap::new();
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
            Some("_bucket") => {
                if let Some((_, rest)) = line.split_once("le=\"")
                    && let Some((le, _)) = rest.split_once('"')
                {
                    buckets.insert(le.to_string(), value as u64);
                }
            }
            _ => {}
        }
    }
    (count, sum, buckets)
}

/// One histogram family's `_count` and `_sum`, for a caller with no bucket
/// bound to check.
#[must_use]
pub fn histogram_count_and_sum(registry: &Registry, family: &str) -> (u64, u64) {
    let (count, sum, _) = histogram(registry, family);
    (count, sum)
}

/// The first connection to `listener`, or a panic once `limit` passes, so a
/// missing export fails the test instead of hanging it.
pub fn accept_within(listener: &TcpListener, limit: Duration) -> TcpStream {
    listener
        .set_nonblocking(true)
        .expect("a nonblocking listener");
    let deadline = Instant::now() + limit;
    loop {
        match listener.accept() {
            Ok((stream, _)) => {
                stream.set_nonblocking(false).expect("a blocking stream");
                return stream;
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock && Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(50));
            }
            Err(e) => panic!("no OTLP request arrived within {limit:?}: {e}"),
        }
    }
}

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
#[path = "support/agentx.rs"]
mod agentx;

/// Replays `geometry` at the pressure, doubled and roomy capacities and pins
/// each replay's `(cached_tokens, prompt_tokens)`. The replay is a fixed trace
/// with no randomness or floating point, so the counts are exact; a change that
/// moves them, up or down, updates `expected`; the failure message prints the
/// hit rates.
fn assert_reuse(geometry: agentx::Geometry, expected: [(u64, u64); 3]) {
    let reports =
        [agentx::BASE_CAPACITY, 192, 1024].map(|capacity| agentx::replay(geometry, capacity, true));
    assert!(
        reports[0].evictions > 0,
        "pressure fixture must exercise eviction"
    );
    let observed = reports
        .each_ref()
        .map(|r| (r.cached_tokens, r.prompt_tokens));
    assert_eq!(
        observed,
        expected,
        "{} (cached, prompt) tokens at capacity 96 / 192 / 1024 moved; hit rates {:.6} / {:.6} / {:.6}",
        geometry.name(),
        reports[0].hit_rate(),
        reports[1].hit_rate(),
        reports[2].hit_rate()
    );
}

#[test]
fn full_attention_sessions_reuse_prefixes() {
    assert_reuse(
        agentx::Geometry::ALL[0],
        [(15_696, 27_488), (20_160, 27_488), (20_160, 27_488)],
    );
}

#[test]
fn sliding_window_sessions_reuse_prefixes() {
    // Doubling capacity must retain the additional SWA reuse.
    assert_reuse(
        agentx::Geometry::ALL[1],
        [(14_336, 27_488), (20_032, 27_488), (20_160, 27_488)],
    );
}

#[test]
fn recurrent_sessions_reuse_prefixes() {
    // The unbounded prefix oracle does not account for checkpoint availability.
    assert_reuse(
        agentx::Geometry::ALL[2],
        [(13_568, 27_488), (14_032, 27_488), (20_013, 27_488)],
    );
}

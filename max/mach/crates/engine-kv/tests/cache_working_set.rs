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
//! Exact cache-fit and cyclic-thrashing controls, without device allocation.

use engine_kv::pool::{
    Release, ReqId,
    testing::{Sim, TestSpec},
};

fn two_pass_hits(contexts: u32) -> ([u32; 2], u64) {
    const PAGE: u32 = 16;
    const CACHED_PREFIXES: u64 = 100;
    // Each prompt has one complete reusable page and one token to recompute.
    // The extra physical page holds that partial tail while a request runs.
    let spec = TestSpec::new()
        .full("kv", 1)
        .max_seq_len(2 * PAGE)
        .max_batch(1);
    let mut sim = Sim::new(&spec, CACHED_PREFIXES + 1);
    let mut hits = [0; 2];
    let mut next_request = 0;
    for pass_hits in &mut hits {
        for context in 0..contexts {
            next_request += 1;
            let id = ReqId(next_request);
            let tokens: Vec<_> = (0..=PAGE)
                .map(|offset| context * (PAGE + 1) + offset)
                .collect();
            let admitted = sim.admit(id, &tokens, &[], PAGE + 1).unwrap();
            assert!(matches!(admitted.cached_tokens, 0 | PAGE));
            *pass_hits += u32::from(admitted.cached_tokens == PAGE);
            sim.prefill(id, PAGE + 1).unwrap();
            sim.release(id, Release::Finish).unwrap();
            sim.drop_lease(0);
        }
        sim.check().unwrap();
    }
    (hits, sim.eng.stats().evictions.values().sum())
}

#[test]
fn repeating_100_fitting_prompts_hits_every_reusable_prefix() {
    let (hits, evictions) = two_pass_hits(100);
    assert_eq!(hits, [0, 100]);
    assert_eq!(evictions, 0);
}

#[test]
fn repeating_200_prompts_through_a_100_prefix_cache_thrashes() {
    let (hits, evictions) = two_pass_hits(200);
    assert_eq!(hits, [0, 0]);
    assert!(evictions > 0);
}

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
//! Microbenchmark: CPU argmax row scan at real decode shapes.
//!
//! The default sampler when no sampler MEF is configured, so this scan is on the
//! per-token critical path: 4.2 M elements per step at batch 16 and a
//! Gemma-4-class vocabulary.
//!
//! `cargo test --release -p engine-rt --test argmax_bench -- --ignored
//! --nocapture`
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::time::{Duration, Instant};

use engine_core::{
    Dtype, TensorMapHandle,
    ready_batch::{ReadyBatch, SequenceInfo},
    request::RequestId,
    test_util::{FakeBridge, FakeTensorMeta},
    traits::Sampler,
};
use engine_rt::ArgmaxSampler;
use smallvec::smallvec;

const VOCAB: usize = 262_144;

fn f32_to_bf16(v: f32) -> u16 {
    (v.to_bits() >> 16) as u16
}

/// Rounds `v` to the nearest IEEE half. The bench's values are normal-range
/// (magnitudes 0 to 12), so zero and the carry out of the mantissa are the
/// only edges to handle.
fn f32_to_f16(v: f32) -> u16 {
    let sign = if v.is_sign_negative() { 0x8000_u16 } else { 0 };
    let mag = v.abs();
    if mag == 0.0 {
        return sign;
    }
    // 2^e <= mag < 2^(e+1)
    let e = mag.log2().floor();
    let mut exp = (e as i32 + 15) as u32;
    let mut frac = ((mag / 2.0_f32.powi(e as i32) - 1.0) * 1024.0).round() as u32;
    if frac == 1024 {
        // Rounded up to the next power of two: carry into the exponent.
        frac = 0;
        exp += 1;
    }
    sign | ((exp << 10) as u16) | frac as u16
}

/// One clear winner per row, everything else lower, as a real distribution is.
fn logits<const N: usize>(rows: usize, encode: fn(f32) -> [u8; N]) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows * VOCAB * N);
    for r in 0..rows {
        let winner = (r * 7919) % VOCAB;
        for c in 0..VOCAB {
            let v = if c == winner {
                12.0_f32
            } else {
                ((c % 251) as f32) * 0.01 - 2.0
            };
            out.extend_from_slice(&encode(v));
        }
    }
    out
}

#[derive(Clone, Copy, PartialEq)]
enum Mask {
    None,
    /// A suspended gate. Worst case: no word can be skipped.
    AllAllowed,
    /// As a JSON-schema grammar is mid-object.
    Sparse,
}

impl Mask {
    fn label(self) -> &'static str {
        match self {
            Mask::None => "none",
            Mask::AllAllowed => "all-allowed",
            Mask::Sparse => "sparse",
        }
    }

    fn build(self) -> Option<Vec<u32>> {
        let words = VOCAB.div_ceil(32);
        match self {
            Mask::None => None,
            Mask::AllAllowed => Some(vec![!0_u32; words]),
            Mask::Sparse => {
                let mut m = vec![0_u32; words];
                for w in (0..words).step_by(words / 16) {
                    m[w] = !0;
                }
                Some(m)
            }
        }
    }
}

fn batch(rows: usize, mask: Mask) -> ReadyBatch {
    let mut b = ReadyBatch::default();
    for i in 0..rows {
        b.sequences.push(SequenceInfo {
            id: RequestId(i as u64),
            active_tokens: smallvec![1],
            cached_token_count: 8,
            page_ids: smallvec![],
            is_prefilling: false,
            token_mask: mask.build(),
            images: smallvec![],
            ..Default::default()
        });
    }
    b
}

fn bench_sample(rows: usize, dtype: Dtype, data: Vec<u8>, mask: Mask) -> Duration {
    let mut bridge = FakeBridge::new();
    bridge.set_map_lookup("output0", 1);
    bridge.set_tensor_meta(
        1,
        FakeTensorMeta {
            dtype,
            num_elements: rows * VOCAB,
            data,
        },
    );
    let mut sampler = ArgmaxSampler::new(VOCAB, VOCAB);
    let mut map = TensorMapHandle::null();
    let b = batch(rows, mask);

    // Warm the cache and the output-name probe.
    for _ in 0..3 {
        std::hint::black_box(sampler.sample(&mut bridge, &mut map, &b));
    }
    let mut runs: Vec<Duration> = (0..15)
        .map(|_| {
            let t = Instant::now();
            std::hint::black_box(sampler.sample(&mut bridge, &mut map, &b));
            t.elapsed()
        })
        .collect();
    runs.sort_unstable();
    runs[runs.len() / 2]
}

#[test]
#[ignore = "microbenchmark; run explicitly with --ignored --nocapture"]
fn argmax_row_scan_cost_at_decode_shapes() {
    println!("\nCPU argmax row scan, vocab {VOCAB} (median of 15 runs)\n");
    println!(
        "{:>5}  {:>8}  {:>11}  {:>12}  {:>14}",
        "rows", "dtype", "mask", "per-step", "per-row"
    );

    for rows in [1_usize, 16] {
        for (label, dtype) in [
            ("bf16", Dtype::Bfloat16),
            ("f16", Dtype::Float16),
            ("f32", Dtype::Float32),
        ] {
            for mask in [Mask::None, Mask::AllAllowed, Mask::Sparse] {
                let data = match dtype {
                    Dtype::Bfloat16 => logits(rows, |v| f32_to_bf16(v).to_le_bytes()),
                    Dtype::Float16 => logits(rows, |v| f32_to_f16(v).to_le_bytes()),
                    _ => logits(rows, f32::to_le_bytes),
                };
                let d = bench_sample(rows, dtype, data, mask);
                println!(
                    "{rows:>5}  {label:>8}  {:>11}  {:>9.3} ms  {:>11.3} ms",
                    mask.label(),
                    d.as_secs_f64() * 1000.0,
                    d.as_secs_f64() * 1000.0 / rows as f64,
                );
            }
        }
    }
    println!();
}

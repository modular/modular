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
//! Block-diffusion text generation: the contract a registered
//! `BLOCK_DIFFUSION` denoiser MEF carries, and the per-request job that rides
//! the token spine.
//!
//! A block-diffusion model serves through two graphs over one paged KV cache:
//! the ordinary decoder (the causal encoder, the boot's main model) commits
//! tokens into the cache, and the denoiser runs one denoise step over a
//! canvas, reading the committed context and writing the canvas's keys and
//! values into the slots after it without committing them. The engine loop
//! runs the whole denoise loop inside one `execute` call — up to
//! `max_denoising_steps` denoiser dispatches with entropy-bound acceptance,
//! a linear temperature schedule, self-conditioning feedback and
//! stable-and-confident early stopping — then commits the accepted canvas
//! through the encoder and returns it as the row's multi-token window, the
//! same shape a speculative verify step returns.
//!
//! The canvas geometry and the denoise schedule are export-time constants of
//! the model (HF `DiffusionGemmaGenerationConfig` defaults, overridable per
//! checkpoint), recorded in the artifact's `block_diffusion` section
//! (`block_diffusion_config.json`, hash-bound) and validated at boot, so an
//! artifact exported against other constants fails its load rather than
//! serving a skewed schedule.

use serde::Deserialize;

/// The artifact's `block_diffusion` section: the canvas geometry and
/// denoise schedule the denoiser graph was exported under. The graph's
/// input tree is recorded per-role in the artifact's `model` section, like
/// every other graph's, so the engine plans its slots from there.
#[derive(Clone, Debug, PartialEq, Deserialize)]
pub struct BlockDiffusionContract {
    /// Tokens denoised per canvas. Every denoise step and the canvas commit
    /// run at exactly this width.
    pub canvas_length: u32,
    /// The denoise loop's step bound; the linear temperature schedule runs
    /// from `t_max` at the first step down to `t_min` at the last.
    pub max_denoising_steps: u32,
    /// The schedule's cold end (the last step's temperature).
    pub t_min: f32,
    /// The schedule's hot end (the first step's temperature).
    pub t_max: f32,
    /// Entropy-bound acceptance: accepts the k lowest-entropy canvas tokens
    /// whose sorted cumulative entropy minus the head stays within this
    /// bound; the rest are renoised uniformly over the vocabulary.
    pub entropy_bound: f32,
    /// Stable-and-confident early stopping: how many consecutive steps the
    /// argmax canvas must hold before the row can stop early.
    pub stability_threshold: u32,
    /// Stable-and-confident early stopping: the mean-entropy bound a stable
    /// canvas must meet to stop early.
    pub confidence_threshold: f32,
    /// The token id padding the canvas batch's tail rows (v1 serves one
    /// canvas per row, so it is unused; recorded for the batched forward).
    pub pad_token_id: i64,
    /// The top-k the graph's `top_k_probs`/`top_k_indices` outputs carry
    /// (the host samples categorically over them, renormalized).
    pub top_k: u32,
    /// The most canvases one denoise step takes. The Python pipeline caps a
    /// step at 16; a registered denoiser may bound it lower.
    pub max_canvas_batch: u32,
}

/// The engine's resolved block-diffusion parameters: the served pipeline
/// artifact's `block_diffusion` section, parsed and validated at load.
#[derive(Clone, Debug, PartialEq)]
pub struct BlockDiffusionParams {
    /// The artifact's `block_diffusion` contract.
    pub contract: BlockDiffusionContract,
}

impl BlockDiffusionParams {
    /// Parses the artifact's `block_diffusion` section, refusing a
    /// degenerate one by name: the engine would otherwise have to guess at
    /// a canvas geometry or schedule the graph was not compiled for.
    ///
    /// # Errors
    /// A message naming what the section gets wrong.
    pub fn parse(section: serde_json::Value) -> Result<Self, String> {
        let contract: BlockDiffusionContract = serde_json::from_value(section)
            .map_err(|e| format!("the block_diffusion section is malformed: {e}"))?;
        if contract.canvas_length == 0 {
            return Err("the block_diffusion section declares a zero-length canvas".into());
        }
        if contract.max_denoising_steps == 0 {
            return Err("the block_diffusion section declares zero denoise steps".into());
        }
        if contract.max_canvas_batch == 0 {
            return Err("the block_diffusion section declares a zero canvas batch".into());
        }
        if contract.top_k == 0 {
            return Err("the block_diffusion section declares a zero top-k".into());
        }
        if !contract.entropy_bound.is_finite() || contract.entropy_bound < 0.0 {
            return Err(format!(
                "the block_diffusion section declares a degenerate entropy \
                 bound ({})",
                contract.entropy_bound
            ));
        }
        if !contract.confidence_threshold.is_finite() || contract.confidence_threshold < 0.0 {
            return Err(format!(
                "the block_diffusion section declares a degenerate confidence \
                 threshold ({})",
                contract.confidence_threshold
            ));
        }
        if !contract.t_min.is_finite()
            || !contract.t_max.is_finite()
            || contract.t_min <= 0.0
            || contract.t_max < contract.t_min
        {
            return Err(format!(
                "the block_diffusion section declares a degenerate temperature \
                 schedule (t_min {}, t_max {})",
                contract.t_min, contract.t_max
            ));
        }
        Ok(Self { contract })
    }
}

/// The step's temperature under the linear schedule: `t_max` at the first
/// step, `t_min` at the last, interpolating between. `cur_step` counts down
/// from `max_denoising_steps` to 1, matching the HF schedule.
#[must_use]
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // step counts are small; the schedule is a ratio, truncated once
pub fn schedule_temperature(contract: &BlockDiffusionContract, cur_step: u32) -> f32 {
    let steps = contract.max_denoising_steps.max(1);
    let t_min = contract.t_min;
    let t_max = contract.t_max;
    t_min + (t_max - t_min) * (f64::from(cur_step) / f64::from(steps)) as f32
}

/// The per-canvas input the denoise loop derives its sampling from: the
/// canvas seed. Not carried on the `Request` or `SequenceInfo` — it is a
/// pure function of the row's resolved sampling seed (the client's `seed`
/// when it passed one) and the row's committed context length, both of
/// which the step's `SequenceInfo` already holds, so the executor computes
/// it where it denoises. The canvas geometry and schedule live in the
/// engine's [`BlockDiffusionParams`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockDiffusionJob {
    /// The seed the canvas init and the per-step categorical sampling draw
    /// from, so a request reproduces its tokens.
    pub seed: u64,
}

impl BlockDiffusionJob {
    /// The job a canvas derives from: the row's resolved sampling seed
    /// mixed with its committed context length, so a request reproduces
    /// its tokens and each of its canvases starts from its own noise
    /// instead of replaying the first block's draws.
    #[must_use]
    pub fn from_step(sampling_seed: u64, committed: usize) -> Self {
        // SplitMix64 over the mixed seed: cheap, deterministic, and
        // well-spread. Not a cryptographic guarantee — the same contract
        // the image path's per-request default seed keeps.
        let mut z = sampling_seed
            .wrapping_add(committed as u64)
            .wrapping_add(0x9e37_79b9_7f4a_7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        Self {
            seed: z ^ (z >> 31),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn contract() -> BlockDiffusionContract {
        BlockDiffusionContract {
            canvas_length: 256,
            max_denoising_steps: 48,
            t_min: 0.4,
            t_max: 0.8,
            entropy_bound: 0.1,
            stability_threshold: 1,
            confidence_threshold: 0.005,
            pad_token_id: 0,
            top_k: 64,
            max_canvas_batch: 16,
        }
    }

    #[test]
    fn the_schedule_runs_from_hot_to_cold() {
        let c = contract();
        assert!((schedule_temperature(&c, 48) - 0.8).abs() < 1e-6);
        assert!((schedule_temperature(&c, 24) - 0.6).abs() < 1e-6);
        // The last step sits one schedule increment above t_min, matching
        // the HF loop's `cur_step / max_steps` at cur_step = 1.
        assert!((schedule_temperature(&c, 1) - (0.4 + 0.4 / 48.0)).abs() < 1e-6);
    }

    #[test]
    fn a_one_step_schedule_stays_finite() {
        let mut c = contract();
        c.max_denoising_steps = 1;
        // A one-step loop runs at the schedule's hottest point: cur_step =
        // max_steps = 1, so the ratio is 1.
        assert!((schedule_temperature(&c, 1) - 0.8).abs() < 1e-6);
    }

    #[test]
    fn a_canvas_seed_spreads_over_requests_and_positions() {
        // Two requests (distinct resolved seeds) and two canvases of one
        // request (distinct committed lengths) all draw from distinct
        // seeds; the same request at the same position reproduces.
        let a = BlockDiffusionJob::from_step(1, 0).seed;
        let b = BlockDiffusionJob::from_step(2, 0).seed;
        let a2 = BlockDiffusionJob::from_step(1, 256).seed;
        assert_ne!(a, b);
        assert_ne!(a, a2);
        assert_ne!(b, a2);
        assert_eq!(a, BlockDiffusionJob::from_step(1, 0).seed);
    }

    #[test]
    fn parse_refuses_degenerate_fields_by_name() {
        let section = |patch: serde_json::Value| -> serde_json::Value {
            let mut base = serde_json::json!({
                "canvas_length": 256,
                "max_denoising_steps": 48,
                "t_min": 0.4,
                "t_max": 0.8,
                "entropy_bound": 0.1,
                "stability_threshold": 1,
                "confidence_threshold": 0.005,
                "pad_token_id": 0,
                "top_k": 64,
                "max_canvas_batch": 16,
            });
            for (key, value) in patch.as_object().expect("an object") {
                base[key] = value.clone();
            }
            base
        };
        for (patch, what) in [
            (serde_json::json!({"top_k": 0}), "top-k"),
            (serde_json::json!({"entropy_bound": -1.0}), "entropy"),
            (
                serde_json::json!({"confidence_threshold": -1.0}),
                "confidence",
            ),
        ] {
            let err = BlockDiffusionParams::parse(section(patch))
                .expect_err("the degenerate section is refused");
            assert!(err.contains(what), "refusal {err} names {what}");
        }
        // The unpatched section parses.
        BlockDiffusionParams::parse(section(serde_json::json!({})))
            .expect("the well-formed section parses");
    }
}

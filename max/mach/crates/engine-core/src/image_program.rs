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
//! Image generation described by a bounded tensor program. The exporter owns
//! graph math, padding of embeddings, casting, schedules and cache updates;
//! the engine supplies admitted prompt IDs, seeded noise and decoded RGB8.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

use crate::{
    Dtype,
    diffusion::{BundleDevices, DiffusionJob, MAX_DIFFUSION_STEPS},
    tensor_program::TensorProgram,
};

pub const IMAGE_PROGRAM_MANIFEST_NAME: &str = "image_program.json";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageInputBindings {
    pub token_ids: String,
    pub attention_bias: Option<String>,
    pub initial_latents: String,
    pub conditioning_image: Option<String>,
}

/// One exported image recipe. A different geometry, step count or guidance
/// value requires a new export rather than silently changing graph constants.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageProgramManifest {
    pub model_id: String,
    pub devices: BundleDevices,
    pub bootstrap_model: String,
    pub vocab_size: usize,
    pub width: u32,
    pub height: u32,
    #[serde(rename = "num_steps")]
    pub num_denoise_steps: u32,
    pub guidance: f32,
    pub max_prompt_tokens: usize,
    pub pad_token_id: i64,
    pub latent_rng: String,
    pub inputs: ImageInputBindings,
    pub program: TensorProgram,
}

impl ImageProgramManifest {
    pub fn validate(&self) -> Result<(), String> {
        self.program.validate()?;
        if self.model_id.is_empty()
            || !self.program.models.contains_key(&self.bootstrap_model)
            || self.devices.ordinals.len() != 1
            || self.vocab_size == 0
            || self.vocab_size > 16_777_216
            || usize::try_from(self.pad_token_id)
                .ok()
                .is_none_or(|id| id >= self.vocab_size)
            || self.width == 0
            || self.height == 0
            || self.width > 16384
            || self.height > 16384
            || !(1..=MAX_DIFFUSION_STEPS).contains(&self.num_denoise_steps)
            || !self.guidance.is_finite()
            || self.guidance < 0.0
            || self.max_prompt_tokens == 0
            || self.max_prompt_tokens > 1_048_576
            || self.latent_rng != "engine_splitmix12_v1"
            || self.program.phases.len() != self.num_denoise_steps as usize + 2
        {
            return Err(
                "invalid image-program identity, geometry, schedule or noise contract".into(),
            );
        }
        let mut bindings = vec![
            self.inputs.token_ids.as_str(),
            self.inputs.initial_latents.as_str(),
        ];
        bindings.extend(self.inputs.attention_bias.as_deref());
        bindings.extend(self.inputs.conditioning_image.as_deref());
        let expected: BTreeSet<_> = bindings.iter().copied().collect();
        if expected.len() != bindings.len()
            || expected.len() != self.program.inputs.len()
            || self
                .program
                .inputs
                .iter()
                .any(|id| !expected.contains(id.as_str()))
        {
            return Err("image-program input bindings do not match program inputs".into());
        }
        let cap =
            i64::try_from(self.max_prompt_tokens).map_err(|_| "image token capacity overflow")?;
        let tokens = self.program.tensor(&self.inputs.token_ids)?;
        if tokens.dtype()? != Dtype::Int64
            || tokens.host
            || !(tokens.shape == [cap] || tokens.shape == [-1] && tokens.bounded_shape()? == [cap])
        {
            return Err(
                "image-program tokens must be device int64 [capacity] or bounded [-1]".into(),
            );
        }
        if let Some(id) = &self.inputs.attention_bias {
            let bias = self.program.tensor(id)?;
            if tokens.is_dynamic()
                || bias.host
                || bias.dtype()? != Dtype::Float32
                || bias.shape != [1, 1, cap, cap]
                || bias.is_dynamic()
            {
                return Err("image-program attention bias must cover the padded prompt".into());
            }
        }
        let latents = self.program.tensor(&self.inputs.initial_latents)?;
        if latents.host
            || latents.dtype()? != Dtype::Float32
            || latents.is_dynamic()
            || latents.byte_len()? == 0
        {
            return Err("image-program initial latents must be nonempty device float32".into());
        }
        if let Some(id) = &self.inputs.conditioning_image {
            let image = self.program.tensor(id)?;
            let bounds = image.bounded_shape()?;
            if image.host
                || image.dtype()? != Dtype::Uint8
                || bounds.len() != 3
                || bounds[0] <= 0
                || bounds[1] <= 0
                || bounds[0] > 16384
                || bounds[1] > 16384
                || image.shape[2] != 3
                || bounds[2] != 3
            {
                return Err("image-program conditioning input must be bounded HWC RGB8".into());
            }
        }
        let output = self.program.tensor(&self.program.output)?;
        if output.dtype()? != Dtype::Uint8
            || output.shape != [1, i64::from(self.height), i64::from(self.width), 3]
        {
            return Err("image-program output must be [1, height, width, 3] RGB8".into());
        }
        Ok(())
    }

    pub fn check_request(
        &self,
        width: u32,
        height: u32,
        steps: u32,
        guidance: f32,
    ) -> Result<(), String> {
        if width != self.width
            || height != self.height
            || steps != self.num_denoise_steps
            || guidance.to_bits() != self.guidance.to_bits()
        {
            return Err("image request differs from the exported geometry or schedule".into());
        }
        Ok(())
    }

    pub fn check_job(&self, tokens: &[i64], job: &DiffusionJob) -> Result<(), String> {
        self.check_request(self.width, self.height, job.num_denoise_steps, job.guidance)?;
        if job.video.is_some() || job.duration_s.is_some() || job.skip_video {
            return Err("image program cannot execute an audio-video request".into());
        }
        if tokens.is_empty()
            || tokens.len() > self.max_prompt_tokens
            || tokens.iter().any(|&id| {
                usize::try_from(id)
                    .ok()
                    .is_none_or(|id| id >= self.vocab_size)
            })
        {
            return Err("image prompt exceeds exported token bounds".into());
        }
        match (
            &self.inputs.conditioning_image,
            job.conditioning_images.as_ref(),
        ) {
            (None, []) => {}
            (Some(id), [image]) => {
                let shape = [i64::from(image.height), i64::from(image.width), 3];
                let size = usize::try_from(image.width)
                    .ok()
                    .and_then(|w| {
                        usize::try_from(image.height)
                            .ok()
                            .and_then(|h| w.checked_mul(h))
                    })
                    .and_then(|pixels| pixels.checked_mul(3));
                if image.width == 0
                    || image.height == 0
                    || size != Some(image.rgb8.len())
                    || !self.program.tensor(id)?.admits_shape(&shape)?
                {
                    return Err(
                        "conditioning RGB8 dimensions or bytes differ from the exported input"
                            .into(),
                    );
                }
            }
            _ => {
                return Err(
                    "image program conditioning requires exactly the exported image input".into(),
                );
            }
        }
        Ok(())
    }
}

#[cfg(any(test, feature = "test-util"))]
pub mod test_support {
    use super::{DiffusionJob, ImageProgramManifest};

    /// A small program for bridge tests; graph results are supplied by the
    /// fake runtime, never presented as model inference or GPU validation.
    #[must_use]
    pub fn manifest(natural: bool, conditioning: bool) -> ImageProgramManifest {
        let mut value = serde_json::json!({
            "model_id":"image-fixture", "devices":{"api":"metal","ordinals":[0]},
            "bootstrap_model":"prefill", "vocab_size":100, "width":2, "height":2,
            "num_steps":2,"guidance":3.5,"max_prompt_tokens":4,"pad_token_id":0,
            "latent_rng":"engine_splitmix12_v1",
            "inputs":{"token_ids":"tokens","attention_bias":null,"initial_latents":"noise","conditioning_image":null},
            "program":{"schema_version":1, "models":{}, "constants":[],
                "values":{"tokens":{"dtype":"int64","shape":[4]},
                          "noise":{"dtype":"float32","shape":[1,4]},
                          "condition":{"dtype":"float32","shape":[1,4]},
                          "image":{"dtype":"uint8","shape":[1,2,2,3]}},
                "inputs":["tokens","noise"],"output":"image",
                "phases":[{"kind":"prefill","instructions":[{"op":"call","model":"prefill","inputs":["tokens","noise"],"outputs":["condition"]}]},
                          {"kind":"denoise","instructions":[{"op":"call","model":"step","inputs":["noise","condition"],"outputs":["noise"]}]},
                          {"kind":"denoise","instructions":[{"op":"call","model":"step","inputs":["noise","condition"],"outputs":["noise"]}]},
                          {"kind":"tail","instructions":[{"op":"call","model":"decode","inputs":["noise"],"outputs":["image"]}]}]}
        });
        for (name, output) in [
            ("prefill", "condition"),
            ("step", "state"),
            ("decode", "pixels"),
        ] {
            value["program"]["models"][name] = serde_json::json!({
                "entrypoint":name,"weights_sha256":"0".repeat(64),
                "artifact":{"name":name,"placement":"primary","mef":"graphs.mef","mef_sha256":"0".repeat(64),
                    "weights":"weights.safetensors","inputs":[],"outputs":[output]}
            });
        }
        if natural {
            value["program"]["values"]["tokens"] =
                serde_json::json!({"dtype":"int64","shape":[-1],"max_shape":[4]});
        } else {
            value["inputs"]["attention_bias"] = serde_json::json!("bias");
            value["program"]["inputs"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!("bias"));
            value["program"]["values"]["bias"] =
                serde_json::json!({"dtype":"float32","shape":[1,1,4,4]});
            value["program"]["phases"][0]["instructions"][0]["inputs"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!("bias"));
        }
        if conditioning {
            value["inputs"]["conditioning_image"] = serde_json::json!("rgb");
            value["program"]["inputs"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!("rgb"));
            value["program"]["values"]["rgb"] =
                serde_json::json!({"dtype":"uint8","shape":[-1,-1,3],"max_shape":[4,4,3]});
            value["program"]["phases"][0]["instructions"][0]["inputs"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!("rgb"));
        }
        serde_json::from_value(value).expect("image program fixture")
    }

    #[must_use]
    pub fn job() -> DiffusionJob {
        DiffusionJob {
            num_denoise_steps: 2,
            seed: 0,
            guidance: 3.5,
            duration_s: None,
            skip_video: false,
            conditions: Vec::new(),
            conditioning_images: std::sync::Arc::from([]),
            video: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::diffusion::ConditioningImage;

    #[test]
    fn recipes_validate_natural_and_padded_tokens_without_weakening_bounds() {
        for natural in [false, true] {
            let mut manifest = test_support::manifest(natural, false);
            manifest.validate().expect("typed program");
            manifest
                .check_job(&[11, 12], &test_support::job())
                .expect("admitted prompt");
            for tokens in [vec![], vec![1; 5], vec![-1], vec![100]] {
                assert!(manifest.check_job(&tokens, &test_support::job()).is_err());
            }
            manifest.program.values.get_mut("tokens").unwrap().shape = vec![-1, -1];
            assert!(manifest.validate().is_err());
        }
    }

    #[test]
    fn terminal_rgb_may_already_be_on_host() {
        let mut manifest = test_support::manifest(true, false);
        manifest.program.values.get_mut("image").unwrap().host = true;
        manifest
            .validate()
            .expect("CPU terminal output from an exported transfer");
    }

    #[test]
    fn image_recipe_and_conditioning_are_exact() {
        let manifest = test_support::manifest(true, true);
        manifest.validate().expect("conditioned program");
        let mut job = test_support::job();
        assert!(manifest.check_job(&[1], &job).is_err());
        job.conditioning_images = std::sync::Arc::from([ConditioningImage {
            width: 3,
            height: 2,
            rgb8: std::sync::Arc::from(vec![37; 18]),
        }]);
        manifest.check_job(&[1], &job).expect("bounded HWC RGB8");
        job.guidance = 4.0;
        assert!(manifest.check_job(&[1], &job).is_err());
        job.guidance = 3.5;
        job.num_denoise_steps = 3;
        assert!(manifest.check_job(&[1], &job).is_err());
        assert!(manifest.check_request(3, 2, 2, 3.5).is_err());
        let mut manifest = manifest;
        manifest.program.values.get_mut("rgb").unwrap().dtype = "float32".into();
        assert!(manifest.validate().is_err());
    }
}

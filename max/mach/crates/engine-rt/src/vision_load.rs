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
//! Loading a pipeline artifact's vision tower, and the images a vision
//! warmup step carries.

use std::sync::Arc;

use engine_core::{
    RuntimeBridge, TensorSide, pipeline_artifact::WeightTransform, safetensors::WeightLoader,
    vision_plan::VisionPlan,
};
use tracing::{error, info};

use crate::vision_executor::{PlannedVisionEncoder, VisionEncoder};

/// The images of the vision warmup step, whose window is `window_len` prompt
/// positions from `window_start` and holds at most `capacity` embedding rows:
/// as many copies of `image` as fit, their placeholder runs laid end to end
/// from the window's start. An item longer than that is admitted as a served
/// one is, spanning chunks: one copy whose first rows fill the end of the
/// window, which the step encodes whole as the chunk that first reaches it
/// does. `None` for an empty image or window.
#[must_use]
pub fn vision_warmup_images(
    image: &engine_core::RequestImage,
    capacity: usize,
    window_start: usize,
    window_len: usize,
) -> Option<Vec<engine_core::RequestImage>> {
    let rows = image.num_tokens as usize;
    let capacity = capacity.min(window_len);
    if rows == 0 || capacity == 0 {
        return None;
    }
    let at = |first: usize| engine_core::RequestImage {
        image_token_indices: (first..first + rows)
            .map(|p| i32::try_from(p).expect("prompt positions fit in i32"))
            .collect(),
        ..image.clone()
    };
    if rows > capacity {
        return Some(vec![at(window_start + window_len - capacity)]);
    }
    Some(
        (0..capacity / rows)
            .map(|i| at(window_start + i * rows))
            .collect(),
    )
}

/// A vision encoder with the weights it reads: the graph reads them from
/// their mapping as it runs, so the encoder, declared first, drops first.
pub struct LoadedVisionEncoder {
    encoder: Box<dyn VisionEncoder>,
    _loader: WeightLoader,
}

impl LoadedVisionEncoder {
    /// `encoder`, keeping `loader`, whose weights it reads, alive past it.
    #[must_use]
    pub fn new(encoder: Box<dyn VisionEncoder>, loader: WeightLoader) -> Self {
        Self {
            encoder,
            _loader: loader,
        }
    }

    /// The encoder.
    #[must_use]
    pub fn encoder(&self) -> &dyn VisionEncoder {
        self.encoder.as_ref()
    }

    /// Borrows the encoder while its host weight owners remain alive.
    pub fn encoder_mut(&mut self) -> &mut dyn VisionEncoder {
        self.encoder.as_mut()
    }
}

/// Loads a pipeline artifact's vision graph, `plan`, from the MEF at
/// `vision_mef_path` and the checkpoint at `weights_path`, whose weight entry,
/// `naming`, names the checkpoint's weights as the graph declares them, as
/// `engine-executor` binds them: as stored.
pub fn load_artifact_vision_encoder(
    rt: &mut dyn RuntimeBridge,
    vision_mef_path: &str,
    weights_path: &str,
    plan: &Arc<VisionPlan>,
    naming: &WeightTransform,
) -> LoadedVisionEncoder {
    let loader = artifact_vision_weights(weights_path, naming);
    planned_encoder(rt, vision_mef_path, loader, plan).unwrap_or_else(|e| {
        error!("{e}");
        engine_core::exit_now(1);
    })
}

/// Loads the vision graph at `mef_path`, checks its signature against
/// `plan`, and binds it to `weights` as the checkpoint stores them. The
/// encoder owns `weights`, which the graph reads from their mapping as it
/// runs.
///
/// # Errors
/// A runtime that cannot read the graph's signature, or a signature that
/// does not match `plan`.
pub fn planned_encoder(
    rt: &mut dyn RuntimeBridge,
    mef_path: &str,
    weights: WeightLoader,
    plan: &Arc<VisionPlan>,
) -> Result<LoadedVisionEncoder, String> {
    info!(mef_path, "loading the vision graph");
    let compiled = rt.load_mef(mef_path);
    let declared = |side| rt.submodel_tensors(&compiled, None, side);
    let (Some(inputs), Some(outputs)) =
        (declared(TensorSide::Inputs), declared(TensorSide::Outputs))
    else {
        return Err(
            "the runtime cannot read the vision graph's signature, so the artifact's vision \
             tree cannot be checked against it"
                .to_string(),
        );
    };
    plan.check_signature(&inputs, &outputs).map_err(|e| {
        format!("the artifact's vision tree does not match its compiled graph: {e}")
    })?;
    let binding = crate::vision_weights::bind_vision_weights(&weights);
    let names: Vec<&str> = binding.names.iter().map(String::as_str).collect();
    // SAFETY: each pointer is a tensor of `weights`' mapping, which the
    // returned encoder owns and drops after the model.
    let model = unsafe { rt.init_mef_with_weights(&compiled, &names, &binding.ptrs) };
    info!(tensors = names.len(), "vision graph ready");
    let encoder = PlannedVisionEncoder::new(rt, compiled, model, Arc::clone(plan));
    Ok(LoadedVisionEncoder::new(Box::new(encoder), weights))
}

fn artifact_vision_weights(weights_path: &str, naming: &WeightTransform) -> WeightLoader {
    WeightLoader::load_with_transform(weights_path, naming).unwrap_or_else(|err| {
        error!(
            %weights_path,
            %err,
            "failed to load the artifact vision graph's weights",
        );
        engine_core::exit_now(1);
    })
}

#[cfg(test)]
mod vision_warmup_image_tests {
    use super::*;

    fn image(rows: u32) -> engine_core::RequestImage {
        engine_core::RequestImage {
            content_key: 0,
            image_token_indices: smallvec::SmallVec::new(),
            num_tokens: rows,
            source: engine_core::EmbeddingSource::HostBytes(std::sync::Arc::from(Vec::new())),
            grid: engine_core::request::MediaGrid::Unknown,
            positions: None,
        }
    }

    /// The step holds as many copies as fit the capacity, their runs end to
    /// end from the row's first query position; an item past the capacity is
    /// one copy reaching into the window's end.
    #[test]
    fn the_vision_step_fills_the_capacity_from_the_window_start() {
        let images = vision_warmup_images(&image(280), 8192, 1000, 8192).unwrap();
        assert_eq!(images.len(), 29);
        assert_eq!(images[0].image_token_indices.first(), Some(&1000));
        assert_eq!(
            images[28].image_token_indices.last(),
            Some(&(1000 + 29 * 280 - 1))
        );
        assert!(images.iter().all(|i| i.image_token_indices.len() == 280));
        // A clip longer than the chunk: one copy, its first rows ending the
        // window, so the step carries exactly the capacity and encodes the
        // whole clip.
        let clip = vision_warmup_images(&image(24_576), 8192, 0, 1024).unwrap();
        assert_eq!(clip.len(), 1);
        assert_eq!(clip[0].active_rows(0, 1024), 0..1024);
        let clip = vision_warmup_images(&image(24_576), 512, 0, 1024).unwrap();
        assert_eq!(clip[0].active_rows(0, 1024), 0..512);
        assert!(vision_warmup_images(&image(0), 8192, 0, 8192).is_none());
    }
}

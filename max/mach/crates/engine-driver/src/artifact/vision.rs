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
//! The vision graph an artifact records, loaded with the checkpoint's
//! weights, and the embedding cache a request's images are served from.

use std::sync::{Arc, Mutex};

use engine_batch::{Dim, Field};
use engine_core::{
    Dtype, ReadyBatch, RequestId, RequestImage, RuntimeBridge, TensorHandle, TensorSide,
    VisionEmbeddingCache,
    config::WeightAdaptation,
    kv_manager::KvImageLayout,
    pipeline_artifact::{CheckpointRole, GraphRole, PipelineArtifact},
};
use engine_rt::{
    kv_leaves::UnifiedKv,
    step_chain,
    unified_warmup::PrefillShape,
    vision_executor::{ArenaImages, PlannedVisionEncoder, VisionEncoder},
    vision_weights::bind_vision_weights,
};
use engine_safetensors::WeightLoader;
use tracing::{info, warn};

use crate::artifact::{Images, decoder_plan::DecoderPlan};

/// Encodes the images on a batch's prefilling rows into the embedding rows
/// the decoder takes in place of their placeholder tokens.
pub(crate) struct Vision {
    /// Declared first so it drops before the weights it reads: the vision
    /// graph reads its weights from the checkpoint's mapping as it runs.
    encoder: Box<dyn VisionEncoder>,
    _weights: WeightLoader,
    /// Tensors the binding adapted, which the vision graph reads in place of
    /// the checkpoint's.
    _adapted: Vec<Vec<u8>>,
    cache: Arc<Mutex<VisionEmbeddingCache>>,
    /// The width of an embedding row, which the vision graph emits and the
    /// decoder's image input takes.
    width: usize,
    /// The KV arena's embedding leaf, when the cache declares one
    /// (`--enable-device-vision-cache`): the encoder writes a miss's rows
    /// into the pages the scheduler gave it, and the decoder's image input
    /// copies them from there.
    arena: Option<ArenaRows>,
    /// The largest image the media preprocessor lays out, and the most
    /// embedding rows a step takes: what the vision warmup fills the widest
    /// prefill with.
    warmup: Option<(RequestImage, usize)>,
}

/// The embedding leaf an engine holds image rows in.
struct ArenaRows {
    layout: KvImageLayout,
    /// The leaf's view on every device, for the encoder's writes.
    views: Vec<TensorHandle>,
    /// Marks an image's rows written in the cache.
    ready: Box<dyn FnMut(RequestId, i64) + Send>,
}

impl Vision {
    #[cfg(test)]
    pub(crate) fn fake(
        encoder: Box<dyn VisionEncoder>,
        weights: WeightLoader,
        width: usize,
    ) -> Self {
        Self {
            encoder,
            _weights: weights,
            _adapted: Vec::new(),
            cache: Arc::new(Mutex::new(VisionEmbeddingCache::new(1024))),
            width,
            arena: None,
            warmup: None,
        }
    }

    /// Loads `artifact`'s vision graph, bound from `images`' plan of it, and
    /// its embedding cache.
    ///
    /// # Errors
    /// An artifact that records no vision graph, no weight entry for it, or a
    /// vision tree its compiled graph does not match; a decoder that takes no
    /// image embeddings or takes rows of another width; or weights the vision
    /// graph cannot bind.
    pub(crate) fn load(
        rt: &mut dyn RuntimeBridge,
        artifact: &PipelineArtifact,
        plan: &DecoderPlan,
        images: &Images,
        weights_path: &str,
    ) -> Result<Self, String> {
        let graph = artifact
            .graph(GraphRole::Vision)
            .ok_or("it records no vision graph")?;
        let slot = plan
            .input(Field::ImageEmbeddings)
            .ok_or("its decoder takes no image embeddings")?;
        let width = match plan.shapes[slot].last() {
            Some(Dim::Static(width)) => usize::try_from(*width).ok(),
            _ => None,
        }
        .ok_or("its decoder's image embeddings have no static width")?;
        let emitted = images.plan.embedding_width();
        if emitted != Some(width) {
            return Err(format!(
                "its vision graph emits rows of width {emitted:?}, but its decoder takes \
                 rows of width {width}"
            ));
        }
        // Image inputs the input set cannot size at a static row are refused.
        row_bytes(plan).ok_or("its decoder's image inputs have no static row size")?;
        let naming = artifact
            .weight_naming
            .transform(GraphRole::Vision, CheckpointRole::Target)
            .ok_or("it records no weight entry naming the vision graph's checkpoint weights")?;
        let weights = WeightLoader::load_with_transform(weights_path, naming)
            .map_err(|e| format!("cannot load the vision weights in {weights_path}: {e}"))?;
        let mef_path = graph.path()?;
        info!(mef_path, "loading the vision graph");
        let compiled = rt.load_mef(&mef_path);
        let declared = |side| rt.submodel_tensors(&compiled, None, side);
        let (Some(inputs), Some(outputs)) =
            (declared(TensorSide::Inputs), declared(TensorSide::Outputs))
        else {
            return Err(
                "the runtime cannot read its vision graph's signature, so its vision tree \
                 cannot be checked against it"
                    .to_string(),
            );
        };
        (images.plan)
            .check_signature(&inputs, &outputs)
            .map_err(|e| {
                format!("its vision tree does not match its compiled vision graph: {e}")
            })?;
        // The artifact's weight entry names the checkpoint's tensors; the
        // vision graph reads them as stored.
        let binding = bind_vision_weights(
            &weights,
            &WeightAdaptation::Standard,
            &mef_path,
            std::path::Path::new(weights_path),
            false,
        )?;
        let names: Vec<&str> = binding.names.iter().map(String::as_str).collect();
        // SAFETY: each pointer is a tensor of `weights`' mapping or of
        // `binding.owned`, which `Self` keeps until after the encoder that owns
        // the model drops.
        let model = unsafe { rt.init_mef_with_weights(&compiled, &names, &binding.ptrs) };
        info!(
            tensors = names.len(),
            cache_bytes = images.cache_bytes,
            "vision graph ready"
        );
        Ok(Self {
            encoder: Box::new(PlannedVisionEncoder::new(
                rt,
                compiled,
                model,
                Arc::clone(&images.plan),
            )),
            _weights: weights,
            _adapted: binding.owned,
            cache: Arc::new(Mutex::new(VisionEmbeddingCache::new(images.cache_bytes))),
            width,
            arena: None,
            warmup: images
                .warmup_image
                .clone()
                .map(|image| (image, images.rows)),
        })
    }

    /// The bytes of one embedding row, which an embedding leaf holds.
    pub(crate) fn row_bytes(&self) -> usize {
        self.width * Dtype::Bfloat16.size_bytes()
    }

    /// Holds image rows in `kv`'s embedding leaf, when its sized cache
    /// declares one, as the legacy executor does: the leaf's views are
    /// published for the decoder's image input to copy rows from, and a set
    /// of its own is kept for the encoder's writes. Returns the leaf's
    /// layout.
    pub(crate) fn hold_in_arena(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
    ) -> Option<KvImageLayout> {
        let cache = kv.cache();
        let layout = cache.image_layout()?;
        let binding = cache.leaf_binding(layout.leaf);
        let devices = cache.derived().n_devices;
        let views = || -> Vec<TensorHandle> {
            (0..devices)
                .map(|device| {
                    rt.create_view(
                        cache.leaf_view(layout.leaf, device),
                        &binding.shape,
                        binding.dtype,
                    )
                })
                .collect()
        };
        engine_rt::publish_embedding_views(views());
        let views = views();
        let kv = kv.clone();
        self.arena = Some(ArenaRows {
            layout,
            views,
            ready: Box::new(move |id, key| kv.cache().image_ready(id, key)),
        });
        Some(layout)
    }

    /// The embedding leaf's layout, when image rows are held in it and the
    /// encoder writes its misses on the device.
    pub(crate) fn arena_layout(&self) -> Option<KvImageLayout> {
        (self.arena.as_ref())
            .filter(|_| self.encoder.launches_on_device())
            .map(|arena| arena.layout)
    }

    /// Fills `batch`'s image rows from the cache, encoding each image it
    /// misses.
    pub(crate) fn encode(&mut self, rt: &mut dyn RuntimeBridge, batch: &mut ReadyBatch) {
        self.images().fill(rt, batch);
    }

    /// What fills a batch's image rows on an overlap chain.
    pub(crate) fn images(&mut self) -> step_chain::Images<'_> {
        step_chain::Images {
            encoder: self.encoder.as_mut(),
            cache: &self.cache,
            hidden: self.width,
            arena: self.arena.as_mut().map(|arena| ArenaImages {
                layout: arena.layout,
                views: &arena.views,
                ready: &mut *arena.ready,
            }),
        }
    }

    pub(crate) fn cache(&self) -> &Arc<Mutex<VisionEmbeddingCache>> {
        &self.cache
    }

    /// The prefill a vision warmup runs on the stand-in `kv`, a step of
    /// `width` tokens a replica at the tail of the longest sequence, and the
    /// images it carries: as many copies of the warmup's image as the step's
    /// embedding rows take, each under its own key, so the encoder runs every
    /// one, as it does for a request of distinct images. `None` when the boot
    /// was handed no image, or no image row fits the step.
    pub(crate) fn warmup_prefill(
        &self,
        kv: &UnifiedKv,
        width: usize,
    ) -> Option<(PrefillShape, Vec<RequestImage>)> {
        let (image, capacity) = self.warmup.as_ref()?;
        let max_seq_len = kv.cache().derived().spec.max_seq_len as usize;
        let tail = max_seq_len.saturating_sub(width);
        let Some(mut images) =
            engine_rt::executor::vision_warmup_images(image, *capacity, tail, width)
        else {
            warn!(
                item_rows = image.num_tokens,
                width, capacity, "vision warmup skipped: no image rows fit a prefill step"
            );
            return None;
        };
        for (i, image) in images.iter_mut().enumerate() {
            // Negative: no content hash a request carries.
            image.content_key = -1 - i64::try_from(i).unwrap_or(i64::MAX - 1);
        }
        Some((PrefillShape::row(width, tail), images))
    }

    /// Drops every cached embedding: the warmup's are zero pixels' under keys
    /// no request carries.
    pub(crate) fn clear_cache(&self) {
        self.cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
    }
}

/// The bytes the decoder's image inputs take per embedding row: each one's
/// dims past the row dim, at its dtype.
fn row_bytes(plan: &DecoderPlan) -> Option<usize> {
    [Field::ImageEmbeddings, Field::ImageTokenIndices]
        .into_iter()
        .filter_map(|field| plan.input(field))
        .try_fold(0, |sum, slot| {
            let element = Dtype::from_max_name(&plan.inputs[slot].dtype)?.size_bytes();
            let row =
                plan.shapes[slot]
                    .iter()
                    .skip(1)
                    .try_fold(element, |bytes, dim| match dim {
                        Dim::Static(n) => usize::try_from(*n).ok().map(|n| bytes * n),
                        Dim::Symbolic(_) => None,
                    })?;
            Some(sum + row)
        })
}

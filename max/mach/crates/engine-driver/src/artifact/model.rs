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
//! The graphs an artifact serves text with, loaded on the runtime: the
//! decoder with the checkpoint's weights, and the sampler its `engine_config`
//! selects (a label-scoring sampler when it records `label_scores`), or the
//! fused speculative-decoding graph, which samples itself.

use engine_batch::{Device, plan::parse_device};
use engine_core::{
    CompiledModelHandle, ModelHandle, RuntimeBridge, Sampler, SamplerConfig, TensorSide,
    pipeline_artifact::{ArtifactDecoder, CheckpointRole, GraphRole},
    safetensors::WeightLoader,
};
use engine_rt::{
    label_scorer::LabelScorer,
    sampler::{GPUSampler, SamplerPlacement},
};
use tracing::info;

use crate::artifact::{debug_outputs, decoder_plan::DecoderPlan, spec_decode::SpecDecoder};

/// The decoder, and how each row's next tokens come out of its forward.
pub struct Model {
    /// Declared first so it drops before the compiled graph and the weights
    /// its registry borrows.
    pub(crate) decoder: ModelHandle,
    _compiled: CompiledModelHandle,
    _weights: Vec<WeightLoader>,
}

impl Model {
    /// The bytes of checkpoint tensor data this model uploaded to each
    /// device, which a second graph over the same weights (the
    /// block-diffusion denoiser) uploads again after the pool is sized.
    #[must_use]
    #[allow(clippy::used_underscore_binding)] // the field is held for lifetime; this reads its bytes
    pub(crate) fn weight_bytes(&self) -> usize {
        self._weights
            .iter()
            .flat_map(WeightLoader::iter)
            .map(|(_, bytes)| bytes.len())
            .sum()
    }
}

/// How a forward's tokens come out of it.
pub(crate) enum Tokens {
    /// The sampler picks each row's next token from the decoder's logits.
    Sampled(Box<dyn Sampler>),
    /// The fused speculative-decoding graph verifies each row's drafts,
    /// samples, and drafts the next step's.
    Speculative(Box<SpecDecoder>),
    /// The block-diffusion denoiser turns each row's committed context
    /// into its accepted canvas; the decoder's logits are discarded.
    BlockDiffusion(Box<crate::artifact::block_diffusion::BlockDiffusion>),
    /// The label scorer reads each scoring row's candidate scores from the
    /// decoder's logits; no row samples a token.
    LabelScores(Box<LabelScorer>),
}

/// What [`Model::load`] takes besides the artifact.
pub(crate) struct Load<'a> {
    pub weights_path: &'a str,
    /// The speculative-decoding draft model's own checkpoint; `None` reads
    /// the draft from the target's, which ships it.
    pub draft_weights_path: Option<&'a str>,
    /// The sampling a request gets for each parameter it leaves unset.
    pub sampler: &'a SamplerConfig,
    /// One past the largest token id the tokenizer emits.
    pub token_bound: usize,
    /// The ids a sampler with MAX's `min_tokens_mask` keeps out of a request's
    /// first `min_new_tokens`.
    pub eos_token_ids: &'a [i64],
    pub max_batch_size: usize,
    /// Drop the checkpoint's resident pages once the weights are on the
    /// devices.
    pub release_weight_pages: bool,
}

impl Model {
    /// Loads `decoder`, whose inputs `plan` lays out, and its
    /// sampler on `rt`; or its fused speculative-decoding graph, with the
    /// draft model's weights beside the target's. Returns the decoder and
    /// how its forward's tokens come out of it.
    ///
    /// # Errors
    /// An artifact that records no weight entry for its decoder or no logits
    /// output, a decoder tree that does not match its compiled graph, a
    /// checkpoint that does not load, or a vocabulary wider than the logits.
    pub(crate) fn load(
        rt: &mut dyn RuntimeBridge,
        decoder: ArtifactDecoder<'_>,
        plan: &DecoderPlan,
        load: &Load<'_>,
    ) -> Result<(Self, Tokens), String> {
        if decoder.role() != GraphRole::SpecDecoder {
            debug_outputs::refuse()?;
        }
        let tokens = match decoder.role() {
            GraphRole::SpecDecoder => {
                Tokens::Speculative(Box::new(SpecDecoder::new(decoder, plan)?))
            }
            _ if decoder.artifact().engine_config.sampling.label_scores => {
                Tokens::LabelScores(Box::new(scorer(rt, decoder, plan)?))
            }
            _ => Tokens::Sampled(sampler(rt, decoder, plan, load)?),
        };
        Ok((Self::load_decoder(rt, decoder, plan, load)?, tokens))
    }

    /// Loads `decoder`, whose inputs `plan` lays out, with the checkpoint's
    /// weights, and nothing that turns its outputs into tokens: a pipeline
    /// stage before the last hands its outputs on.
    ///
    /// # Errors
    /// As [`Self::load`], but for the sampler.
    pub(crate) fn load_decoder(
        rt: &mut dyn RuntimeBridge,
        decoder: ArtifactDecoder<'_>,
        plan: &DecoderPlan,
        load: &Load<'_>,
    ) -> Result<Self, String> {
        let artifact = decoder.artifact();
        let role = decoder.role();
        let graph = decoder
            .graph(role)
            .ok_or_else(|| format!("it has no {} graph", role.as_str()))?;
        let mut checkpoints = vec![(CheckpointRole::Target, load.weights_path)];
        if decoder
            .weight_transform(role, CheckpointRole::Draft)
            .is_some()
        {
            let path = load.draft_weights_path.unwrap_or(load.weights_path);
            checkpoints.push((CheckpointRole::Draft, path));
        }
        let mut weights = Vec::with_capacity(checkpoints.len());
        for (checkpoint, path) in checkpoints {
            let naming = decoder.weight_transform(role, checkpoint).ok_or_else(|| {
                format!(
                    "it records no weight entry naming the {} graph's {} weights",
                    role.as_str(),
                    checkpoint.as_str()
                )
            })?;
            info!(
                weights_path = path,
                checkpoint = checkpoint.as_str(),
                "loading weights"
            );
            let loaded = crate::artifact::weights::load(artifact, role, checkpoint, path, naming)?;
            for ignored in loaded.ignored() {
                info!(
                    count = ignored.count,
                    reason = %ignored.reason,
                    "the weight_loader entry ignored checkpoint weights",
                );
            }
            weights.push(loaded);
        }
        let mef_path = graph.path()?;
        info!(mef_path, graph = role.as_str(), "loading the decoder");
        let compiled = rt.load_mef(&mef_path);
        let declared = |side| rt.submodel_tensors(&compiled, None, side);
        let (Some(inputs), Some(outputs)) =
            (declared(TensorSide::Inputs), declared(TensorSide::Outputs))
        else {
            return Err(format!(
                "the runtime cannot read its {} graph's signature, so its trees cannot be \
                 checked against it",
                role.as_str()
            ));
        };
        plan.check_signature(&inputs, &outputs).map_err(|e| {
            format!(
                "its {} trees do not match its compiled graph: {e}",
                role.as_str()
            )
        })?;
        let (names, data): (Vec<&str>, Vec<*const u8>) = weights
            .iter()
            .flat_map(WeightLoader::iter)
            .map(|(name, bytes)| (name, bytes.as_ptr()))
            .unzip();
        info!(tensors = names.len(), "uploading weights to the devices");
        // SAFETY: each pointer is a tensor of `weights`' mappings, which
        // `Self` keeps until after the model it registers drops.
        let decoder_model = unsafe { rt.init_mef_with_weights(&compiled, &names, &data) };
        if load.release_weight_pages {
            let bytes: usize = weights.iter().map(WeightLoader::release_all_pages).sum();
            info!(
                bytes,
                "checkpoint pages released from the host (mappings kept)"
            );
        }
        Ok(Self {
            decoder: decoder_model,
            _compiled: compiled,
            _weights: weights,
        })
    }
}

/// The label scorer that reads each scoring row's candidate scores from the
/// decoder's logits.
///
/// # Errors
/// A decoder without a logits output.
fn scorer(
    rt: &mut dyn RuntimeBridge,
    decoder: ArtifactDecoder<'_>,
    plan: &DecoderPlan,
) -> Result<LabelScorer, String> {
    let logits = plan
        .logits_output()
        .ok_or("its decoder names no logits output")?;
    let path = decoder.artifact().sampler()?.path()?;
    info!(scorer_path = %path, "loading the label scorer");
    Ok(LabelScorer::new(rt, &path, logits))
}

/// The sampler that picks each row's next token from the decoder's logits.
///
/// # Errors
/// A decoder without a logits output of a static vocabulary, a vocabulary
/// wider than its logits, padding logits a sampler without a bitmask would
/// leave sampleable, or a min-tokens mask with no EOS token, or with one
/// outside the sampleable vocabulary, to hold back.
fn sampler(
    rt: &mut dyn RuntimeBridge,
    decoder: ArtifactDecoder<'_>,
    plan: &DecoderPlan,
    load: &Load<'_>,
) -> Result<Box<dyn Sampler>, String> {
    let role = decoder.role();
    let graph = decoder
        .graph(role)
        .ok_or_else(|| format!("it has no {} graph", role.as_str()))?;
    let logits = plan
        .logits_slot()
        .ok_or("its decoder names no logits output")?;
    let vocab_size = graph.outputs[logits]
        .shape
        .last()
        .and_then(serde_json::Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or("its decoder's logits have no static vocabulary width")?;
    if load.token_bound > vocab_size {
        return Err(format!(
            "the checkpoint's vocabulary of {} tokens is wider than the decoder's \
             {vocab_size} logits",
            load.token_bound
        ));
    }
    let enable_min_tokens = decoder.artifact().engine_config.sampling.enable_min_tokens;
    if enable_min_tokens && load.eos_token_ids.is_empty() {
        return Err(
            "it was exported with enable_min_tokens, but the checkpoint names no EOS token \
             for min_new_tokens to hold back"
                .into(),
        );
    }
    if enable_min_tokens
        && let Some(id) = load
            .eos_token_ids
            .iter()
            .find(|&&id| !usize::try_from(id).is_ok_and(|id| id < load.token_bound))
    {
        return Err(format!(
            "its EOS token {id} is outside the checkpoint's {} sampleable tokens, so \
             min_new_tokens cannot hold it back",
            load.token_bound
        ));
    }
    let sampler_graph = decoder.artifact().sampler()?;
    let path = sampler_graph.path()?;
    let placement = sampler_placement(sampler_graph);
    info!(sampler_path = %path, "loading the sampler");
    let sampler = GPUSampler::new(
        vocab_size,
        load.token_bound,
        load.max_batch_size,
        rt,
        &path,
        load.sampler,
        placement,
        enable_min_tokens.then_some(load.eos_token_ids),
    )
    .with_logits_output(plan.logits_output());
    // `artifact.sampler()` already checked the JSON layout against the same
    // record; this compares the MEF's own declared input count against it.
    // The count alone is ambiguous once MAX appends other inputs (per-row
    // logit offsets, min-token masks) after the penalty block, so a
    // disagreement is a misread, not a wiring to guess at. When the runtime
    // cannot read the count, the flags are guesses and are left unverified.
    if sampler.input_count().is_some() {
        check_sampler_flags(
            sampler.penalty_capable(),
            sampler.bitmask_capable(),
            decoder.artifact().engine_config.sampling,
        )?;
    } else {
        tracing::warn!(
            "sampler MEF input count not introspectable; its capability flags are unverified"
        );
    }
    if load.token_bound < vocab_size && !sampler.bitmask_capable() {
        return Err(format!(
            "its sampler takes no bitmask, so the decoder's {} padding logits past the \
             vocabulary stay sampleable",
            vocab_size - load.token_bound
        ));
    }
    Ok(Box::new(sampler))
}

/// Refuse a sampler whose introspected inputs disagree with the export's
/// record.
fn check_sampler_flags(
    penalty_capable: bool,
    bitmask_capable: bool,
    recorded: engine_core::pipeline_artifact::EngineSamplingConfig,
) -> Result<(), String> {
    if penalty_capable != recorded.enable_penalties {
        return Err(format!(
            "its sampler's inputs disagree with the export: engine_config records \
             enable_penalties={}, the MEF {}",
            recorded.enable_penalties,
            if penalty_capable {
                "carries penalty inputs"
            } else {
                "carries none"
            },
        ));
    }
    if bitmask_capable != recorded.needs_bitmask_constraints {
        return Err(format!(
            "its sampler's inputs disagree with the export: engine_config records \
             needs_bitmask_constraints={}, the MEF {}",
            recorded.needs_bitmask_constraints,
            if bitmask_capable {
                "carries the bitmask input"
            } else {
                "carries none"
            },
        ));
    }
    Ok(())
}

/// Where the sampler graph's first input layout places it. The decoder's
/// inputs and outputs resolve their devices the same way.
#[must_use]
pub(crate) fn sampler_placement(
    graph: &engine_core::pipeline_artifact::CompiledGraph,
) -> SamplerPlacement {
    let device = graph
        .inputs
        .first()
        .and_then(|layout| layout.mesh.devices.first())
        .and_then(|named| parse_device(&format!("{}:{}", named.kind, named.id)));
    if device == Some(Device::Cpu) {
        SamplerPlacement::Host
    } else {
        SamplerPlacement::Device
    }
}

#[cfg(test)]
impl Model {
    /// `decoder` and `sampler`, with `weights` standing in for the
    /// checkpoint a load keeps resident.
    pub(crate) fn fake(
        decoder: ModelHandle,
        sampler: Box<dyn Sampler>,
        weights: WeightLoader,
    ) -> (Self, Tokens) {
        (
            Self {
                decoder,
                _compiled: CompiledModelHandle::test_sentinel(1),
                _weights: vec![weights],
            },
            Tokens::Sampled(sampler),
        )
    }

    /// A fused speculative-decoding graph over `decoder`, which `spec` reads.
    pub(crate) fn fake_spec(
        decoder: ModelHandle,
        spec: SpecDecoder,
        weights: WeightLoader,
    ) -> (Self, Tokens) {
        (
            Self {
                decoder,
                _compiled: CompiledModelHandle::test_sentinel(1),
                _weights: vec![weights],
            },
            Tokens::Speculative(Box::new(spec)),
        )
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        DeclaredTensor, Dtype, SamplerConfig, TensorSide,
        pipeline_artifact::{EngineSamplingConfig, GraphRole, PipelineArtifact, test_support},
        ready_batch::LogitRows,
        test_util::FakeBridge,
    };

    use super::{Load, Model, check_sampler_flags};
    use crate::artifact::decoder_plan::{DecoderPlan, Resources};

    fn recorded(enable_penalties: bool, needs_bitmask_constraints: bool) -> EngineSamplingConfig {
        EngineSamplingConfig {
            needs_bitmask_constraints,
            enable_variable_logits: false,
            enable_penalties,
            enable_min_tokens: false,
            label_scores: false,
        }
    }

    /// The input count is ambiguous once other inputs follow the penalty
    /// block: a 17-input MEF that is 9 base plus 7 penalties plus a min-token
    /// mask reads as bitmask plus penalties. The export's record settles it.
    #[test]
    fn sampler_flags_must_match_the_export() {
        assert!(check_sampler_flags(true, false, recorded(true, false)).is_ok());
        assert!(check_sampler_flags(false, true, recorded(false, true)).is_ok());
        let err = check_sampler_flags(true, true, recorded(true, false)).unwrap_err();
        assert!(err.contains("needs_bitmask_constraints"), "{err}");
        let err = check_sampler_flags(false, false, recorded(true, false)).unwrap_err();
        assert!(err.contains("enable_penalties"), "{err}");
    }

    /// Loads `dir`'s artifact on a fake bridge and returns the bridge with
    /// the loaded model, for the sampler-placement tests.
    fn load_sampler_artifact(dir: &std::path::Path) -> (FakeBridge, Model) {
        try_load_sampler_artifact(dir, false, &[]).expect("the artifact loads")
    }

    /// As [`load_sampler_artifact`], with the export's `enable_min_tokens`
    /// and the checkpoint's EOS ids set, returning the load's refusal.
    fn try_load_sampler_artifact(
        dir: &std::path::Path,
        enable_min_tokens: bool,
        eos_token_ids: &[i64],
    ) -> Result<(FakeBridge, Model), String> {
        let mut artifact = PipelineArtifact::load(dir).expect("the artifact loads");
        artifact.engine_config.sampling.enable_min_tokens = enable_min_tokens;
        let decoder = artifact.graph(GraphRole::Decoder).expect("decoder graph");
        let inputs = decoder
            .input_tree()
            .expect("input tree")
            .expect("named inputs");
        let outputs = decoder.output_tree().expect("output tree");
        let plan = DecoderPlan::gathering(
            &inputs,
            outputs.as_ref(),
            &std::collections::BTreeMap::new(),
            &Resources {
                data_parallel_degree: 1,
                n_devices: 1,
                compute: engine_batch::Compute::Gpus,
            },
            Some(LogitRows::Last),
        )
        .expect("plan");
        let mut bridge = FakeBridge::new();
        for (side, tree) in [
            (TensorSide::Inputs, Some(&inputs)),
            (TensorSide::Outputs, outputs.as_ref()),
        ] {
            let declared = tree.map_or_else(Vec::new, |tree| {
                engine_batch::tree::leaves(tree)
                    .into_iter()
                    .map(|(_, tensor)| DeclaredTensor {
                        dtype: Dtype::from_max_name(&tensor.dtype).expect("dtype"),
                        shape: None,
                        device: None,
                    })
                    .collect()
            });
            bridge.set_submodel_tensors("", side, declared);
        }
        let checkpoint = test_support::write_checkpoint(
            &dir.join("weights"),
            &[("model.weight", "F32", &[2, 2], &[0; 16])],
        );
        let weights_path = checkpoint.to_str().expect("checkpoint path");
        let (model, _) = Model::load(
            &mut bridge,
            artifact.decoder(),
            &plan,
            &Load {
                weights_path,
                draft_weights_path: None,
                sampler: &SamplerConfig::default(),
                token_bound: 16,
                eos_token_ids,
                max_batch_size: 4,
                release_weight_pages: false,
            },
        )?;
        Ok((bridge, model))
    }

    /// A min-tokens mask needs an EOS token to hold back, inside the
    /// sampleable vocabulary: an empty list would serve no minimum, and an
    /// id past it would mask a logit the row does not own.
    #[test]
    fn a_min_tokens_mask_needs_sampleable_eos_tokens() {
        let dir = test_support::temp_artifact("sampler-min-tokens");
        let dir = test_support::write_serving_decoder(&dir, 8, 3, 16);
        let refusal = try_load_sampler_artifact(&dir, true, &[])
            .err()
            .expect("no EOS token to hold back");
        assert!(refusal.contains("names no EOS token"), "{refusal}");
        for id in [16, -1, i64::from(i32::MAX) + 1] {
            let refusal = try_load_sampler_artifact(&dir, true, &[2, id])
                .err()
                .expect("an EOS token outside the vocabulary");
            assert!(
                refusal.contains(&format!("EOS token {id} is outside")),
                "{refusal}"
            );
        }
        try_load_sampler_artifact(&dir, false, &[]).expect("no mask, no EOS tokens needed");
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A sampler whose layouts place it on the host allocates no device
    /// buffers.
    #[test]
    fn a_host_sampler_allocates_no_device_buffers() {
        let dir = test_support::temp_artifact("sampler-host");
        let dir = test_support::write_serving_decoder(&dir, 8, 3, 16);
        test_support::set_in_layouts(&dir, "sampler", &test_support::host_sampler_layouts(false));
        let (bridge, _model) = load_sampler_artifact(&dir);
        assert!(
            bridge
                .alloc_calls()
                .iter()
                .all(|call| !call.name.starts_with("_samp")),
            "a host sampler stages its inputs in host memory",
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// A sampler on device 0 keeps the device stager's allocation.
    #[test]
    fn a_device_sampler_keeps_its_stager_allocation() {
        let dir = test_support::temp_artifact("sampler-device");
        let dir = test_support::write_serving_decoder(&dir, 8, 3, 16);
        let (bridge, _model) = load_sampler_artifact(&dir);
        assert!(
            bridge
                .alloc_calls()
                .iter()
                .any(|call| call.name == "_samp_arena0"),
            "the device sampler allocates its stager arena as before"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }
}

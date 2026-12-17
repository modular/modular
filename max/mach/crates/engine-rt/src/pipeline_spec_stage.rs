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
//! A speculating last pipeline stage: the fused MTP graph over the
//! stage's own layers verifies each row's drafts and proposes the next ones.
//!
//! Earlier stages compute a verify row's first token and its drafts as one
//! ordinary chunk, so the boundary they hand on already covers the merged
//! window the fused graph verifies.

use engine_core::{Config, ModelParams, ReadyBatch, RuntimeBridge, TensorHandle};
use engine_proto::v1::{PipelinePlan, PipelineSamples};
use engine_safetensors::WeightLoader;

use crate::{
    BoundaryTensorShape, GemmaMtpSpecStepExecutor,
    executor::{
        collect_weight_pointers, draft_spec_weights, target_spec_weights, validate_spec_registry,
    },
    gemma_mtp_spec_step_executor::{GEMMA_MTP_SPEC_MODEL_NAME, validate_graph_inputs},
    glm_next_mtp_spec_step_executor::{
        GLM_NEXT_MTP_MODEL_NAME, GlmNextMtpLayout, GlmNextMtpSpecStepExecutor,
        glm_next_mtp_layout_mismatch, glm_next_mtp_spec_weight_name,
    },
    kv_leaves::UnifiedKv,
    pipeline_stage_runner::split_drafts,
    spec_runtime::{RuntimeSpecStepExecutor, spec_step_inputs},
    unified_warmup,
};

/// Owns a speculating last stage's fused graph on its execution thread.
pub struct PipelineSpecStage {
    spec: PipelineSpecExecutor,
    draft_width: usize,
    /// The tensors each cut carries in, in boundary order: the previous
    /// stage's hidden states.
    boundary: Vec<BoundaryTensorShape>,
}

enum PipelineSpecExecutor {
    Gemma(Box<GemmaMtpSpecStepExecutor>),
    GlmNext(Box<GlmNextMtpSpecStepExecutor>),
}

impl PipelineSpecExecutor {
    fn as_spec(&mut self) -> &mut dyn RuntimeSpecStepExecutor {
        match self {
            Self::Gemma(spec) => spec.as_mut(),
            Self::GlmNext(spec) => spec.as_mut(),
        }
    }

    fn set_stage_boundary(&mut self, boundary: Vec<TensorHandle>) {
        match self {
            Self::Gemma(spec) => spec.set_stage_boundary(
                boundary
                    .into_iter()
                    .next()
                    .expect("load pins a Gemma stage to one boundary"),
            ),
            Self::GlmNext(spec) => spec.set_stage_boundary(boundary),
        }
    }
}

/// The fused graph's input layout on a one-device stage, and the dispatch
/// widths its sidecar declares, checked slot for slot against the sidecar.
fn glm_next_stage_layout(
    manifest: &serde_json::Value,
    model: &ModelParams,
    boundary: &[BoundaryTensorShape],
) -> Result<(GlmNextMtpLayout, usize, usize), String> {
    let [hidden] = boundary else {
        return Err(
            "a GLM-5.3-Flash speculating stage takes only the previous stage's residual \
             streams"
                .into(),
        );
    };
    // Flash has no mixed verify, so the records it declares stay zero.
    let layout = GlmNextMtpLayout::new(1)
        .with_kv_mixed_step_split(
            engine_core::mixed_step_split::MixedStepSplitInputs::for_graph(
                engine_core::mixed_step_split::sidecar_declares_mixed_step_split(manifest),
                false,
            ),
        )
        .with_images(engine_core::model_registry::sidecar_declares_image_inputs(
            manifest,
            model.hidden_size,
        ))
        .with_ep_inputs(false)
        // A one-device stage graph's trace appends no signal buffer.
        .with_signal_buffers(0)
        .with_stage_boundary(1, hidden.width);
    let dispatch_at = layout.mla(
        0,
        crate::glm_next_mtp_spec_step_executor::kv_field::PAGE_STRIDE + 1,
    );
    let schema = engine_core::slot_map_check::declared_dispatch_schema(
        manifest,
        &model.kv_cache_configs[0].dispatch_metadata,
        dispatch_at,
        Some(dispatch_at + 2),
        0,
    )
    .map_err(|err| format!("GLM-5.3-Flash MTP pipeline stage dispatch width: {err}"))?;
    let (dispatch_width, scalar_width) = (schema.len(), schema.host_num_partitions_len());
    if let Some(mismatch) =
        glm_next_mtp_layout_mismatch(manifest, layout, model, 1, dispatch_width, scalar_width)
    {
        return Err(format!(
            "GLM-5.3-Flash MTP pipeline stage input layout: {mismatch}"
        ));
    }
    Ok((layout, dispatch_width, scalar_width))
}

impl PipelineSpecStage {
    /// Loads the stage MEF in `config` over its target checkpoint (the MEF
    /// declares only the stage's layers), verifying `draft_width` drafts a
    /// step, over the `boundary` tensors each cut carries. Gemma uses
    /// `draft_weights`; GLM-5.3-Flash reads its MTP layer from the target
    /// checkpoint. Loading precedes
    /// cache sizing, so the pool uses memory left after weights;
    /// [`Self::bind_kv`] then binds that cache.
    ///
    /// # Errors
    /// Returns an error when the MEF's inputs are not a later stage's fused
    /// MTP graph or a checkpoint does not load.
    pub fn load(
        rt: &mut dyn RuntimeBridge,
        model: &ModelParams,
        config: &Config,
        draft_weights: &str,
        draft_width: usize,
        boundary: Vec<BoundaryTensorShape>,
    ) -> Result<Self, String> {
        if draft_width == 0 {
            return Err("a speculating stage needs at least one draft".into());
        }
        let mef = &config.spec.spec_mef_path;
        let target_weights = &config.weights_path;
        if model.name == engine_core::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE {
            return Self::load_glm_next(rt, model, config, draft_width, boundary);
        }
        if boundary.len() != 1 {
            return Err(
                "a Gemma speculating stage takes only the previous stage's hidden states".into(),
            );
        }
        let compiled = rt.load_mef(mef);
        let kv_mixed_step_split = engine_core::config::read_input_spec_manifest(mef)
            .is_some_and(|m| engine_core::mixed_step_split::sidecar_declares_mixed_step_split(&m));
        validate_graph_inputs(
            rt,
            &compiled,
            1,
            true,
            engine_core::mixed_step_split::MixedStepSplitInputs::for_kv_leaves(kv_mixed_step_split),
        )?;
        let loaders: Vec<WeightLoader> = vec![
            target_spec_weights(target_weights, model)?,
            draft_spec_weights(draft_weights)?,
        ];
        let mut names = Vec::new();
        let mut data = Vec::new();
        for loader in &loaders {
            collect_weight_pointers(loader, &mut names, &mut data);
        }
        validate_spec_registry(&names, &data)?;
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        // SAFETY: `data` points into `loaders`, which the adapter retains for
        // as long as it holds the model.
        let handle = unsafe {
            rt.init_mef_with_weights_named(&compiled, GEMMA_MTP_SPEC_MODEL_NAME, &name_refs, &data)
        };
        let mut spec = GemmaMtpSpecStepExecutor::new_pipeline_stage();
        spec.set_kv_mixed_step_split(kv_mixed_step_split);
        spec.set_handles(
            compiled,
            handle,
            model.vocab_size,
            model.sampleable_vocab(),
            model.hidden_size,
            1,
        );
        spec.retain_weight_storage(loaders);
        Ok(Self {
            spec: PipelineSpecExecutor::Gemma(Box::new(spec)),
            draft_width,
            boundary,
        })
    }

    /// GLM-5.3-Flash's fused MTP graph as the last stage: the target's
    /// layers of the stage and the MTP layer, both from the target checkpoint,
    /// over the stage's caches, with no expert-parallel tail and the previous
    /// stage's residual streams as its last inputs.
    fn load_glm_next(
        rt: &mut dyn RuntimeBridge,
        model: &ModelParams,
        config: &Config,
        draft_width: usize,
        boundary: Vec<BoundaryTensorShape>,
    ) -> Result<Self, String> {
        let mef = &config.spec.spec_mef_path;
        let manifest = engine_core::config::read_input_spec_manifest(mef)
            .ok_or("GLM-5.3-Flash MTP pipeline stage requires an input-spec sidecar")?;
        let (layout, dispatch_width, scalar_width) =
            glm_next_stage_layout(&manifest, model, &boundary)?;
        let compiled = rt.load_mef(mef);
        let contract = engine_safetensors::read_weight_contract(mef)?
            .ok_or("GLM-5.3-Flash MTP pipeline stage requires a weight contract")?;
        if manifest["mef_sha256"].as_str() != Some(contract.mef_sha256.as_str()) {
            return Err(
                "GLM-5.3-Flash MTP pipeline stage input and weight contracts describe different \
                 MEFs"
                    .into(),
            );
        }
        let loader = WeightLoader::load(&config.weights_path, glm_next_mtp_spec_weight_name(model))
            .map_err(|err| err.to_string())?;
        let adapted = loader.adapt(&model.weight_adaptation);
        // The checkpoint holds every layer; the stage's contract names only
        // its own, so the other layers' scales are not unconsumed ones.
        let supplied: Vec<_> = engine_safetensors::supplied_from_adapted(&adapted)
            .into_iter()
            .filter(|weight| contract.weights.contains_key(weight.name))
            .collect();
        let report = engine_safetensors::check_weights_against_contract(&contract, &supplied)?;
        let violations = engine_safetensors::strict_violations(&report);
        if !violations.is_empty() {
            return Err(format!(
                "GLM-5.3-Flash MTP pipeline stage weights: {violations:?}"
            ));
        }
        let names: Vec<String> = adapted.iter().map(|w| w.name.clone()).collect();
        let pointers: Vec<*const u8> = adapted.iter().map(|w| w.bytes.as_ptr()).collect();
        validate_spec_registry(&names, &pointers)?;
        let name_refs: Vec<&str> = names.iter().map(String::as_str).collect();
        // SAFETY: every pointer borrows `loader` or an owned adaptation, both
        // retained by the adapter for the model's lifetime.
        let handle = unsafe {
            rt.init_mef_with_weights_named(
                &compiled,
                GLM_NEXT_MTP_MODEL_NAME,
                &name_refs,
                &pointers,
            )
        };
        let owned = crate::runtime_bridge::owned_bytes(adapted);
        let mut stage_config = config.clone();
        stage_config.spec.k = draft_width;
        stage_config.enable_graph_capture = false;
        let mut spec = GlmNextMtpSpecStepExecutor::new_pipeline_stage(&stage_config, model, layout)
            .with_dispatch_widths(dispatch_width, scalar_width);
        spec.set_handles(
            compiled,
            handle,
            model.vocab_size,
            model.sampleable_vocab(),
            model.hidden_size,
            1,
        );
        spec.configure_ep(rt, None)?;
        spec.retain_weight_storage(loader, owned);
        Ok(Self {
            spec: PipelineSpecExecutor::GlmNext(Box::new(spec)),
            draft_width,
            boundary,
        })
    }

    /// Binds the stage's cache, whose page ids come from the coordinator.
    ///
    /// # Errors
    /// Returns an error when the adapter refuses `kv`.
    pub fn bind_kv(&mut self, kv: UnifiedKv) -> Result<(), String> {
        if self.spec.as_spec().set_unified_kv(kv) {
            Ok(())
        } else {
            Err("the fused MTP adapter refused the stage cache".into())
        }
    }

    #[must_use]
    pub const fn draft_width(&self) -> usize {
        self.draft_width
    }

    /// The tensors each cut carries in, in boundary order.
    #[must_use]
    pub fn boundary_tensors(&self) -> &[BoundaryTensorShape] {
        &self.boundary
    }

    /// One context step of `width` fresh tokens after `cache_len` resident
    /// ones on `kv`, a stand-in cache whose rows read and write the null page,
    /// so the boot can measure what the fused graph allocates before the pool
    /// is sized. `boundary` stands in for each tensor a cut carries
    /// ([`Self::boundary_tensors`]), at least `width` rows each. Bind `kv`
    /// first ([`Self::bind_kv`]). Returns whether the step ran.
    pub fn warmup_context(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        width: usize,
        cache_len: usize,
        boundary: &[TensorHandle],
    ) -> bool {
        if !kv.is_stand_in() {
            return false;
        }
        let shape = unified_warmup::PrefillShape::row(width, cache_len);
        unified_warmup::prefill(rt, kv, shape, 1, &[], |rt, batch| {
            self.warmup_step(rt, batch, 0, boundary)
        })
    }

    /// One verify step of `rows` rows, each holding `cache_len` tokens and
    /// verifying the stage's draft width, on the stand-in `kv`, as
    /// [`Self::warmup_context`]. `boundary` holds at least
    /// `rows * (draft width + 1)` rows each: earlier stages hand on a verify
    /// row's first token and drafts as one chunk. Returns whether the step
    /// ran.
    pub fn warmup_verify(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        kv: &UnifiedKv,
        rows: usize,
        cache_len: usize,
        boundary: &[TensorHandle],
    ) -> bool {
        if !kv.is_stand_in() {
            return false;
        }
        let k = self.draft_width;
        let Some((batch, held)) = unified_warmup::claim_verify(kv, rows, cache_len, k) else {
            tracing::warn!(
                rows,
                cache_len,
                "speculating stage verify warmup skipped: KV claim failed"
            );
            return false;
        };
        kv.apply_step_ops(rt, &batch.kv_steps);
        let ran = self.warmup_step(rt, &batch, k, boundary);
        unified_warmup::release(kv, &held);
        ran
    }

    /// The fused graph over a warmup `batch` verifying `k` drafts a row,
    /// waited for, its outputs dropped unread.
    fn warmup_step(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        k: usize,
        boundary: &[TensorHandle],
    ) -> bool {
        let Some(inputs) = spec_step_inputs(batch, k, self.draft_width) else {
            return false;
        };
        let Ok(tokens) = i64::try_from(batch.tokens.len() * (k + 1)) else {
            return false;
        };
        let mut views = Vec::with_capacity(self.boundary.len());
        for (buffer, shape) in boundary.iter().zip(&self.boundary) {
            let Ok(width) = i64::try_from(shape.width) else {
                return false;
            };
            views.push(rt.create_view(buffer, &[tokens, width], shape.dtype));
        }
        self.spec.set_stage_boundary(views);
        let ran = self
            .spec
            .as_spec()
            .execute_step(&inputs, batch, rt)
            .inspect_err(|e| tracing::warn!(error = ?e, "speculating stage warmup step failed"))
            .is_ok();
        rt.synchronize_devices();
        ran
    }

    /// Runs one ticket over `boundary`, each tensor the previous stage hands
    /// on for every token of `plan`. A ticket whose rows each carry the stage's
    /// draft width verifies them; one whose rows carry none is a context step,
    /// whose sampling rows each emit one token and propose drafts.
    ///
    /// `batch` is the plain stage batch [`crate::pipeline_plan_to_batch`]
    /// builds: its KV inputs already start every row at its cached length and
    /// cover through its last draft.
    ///
    /// # Errors
    /// Returns an error for a ticket that mixes the two, or a failed step.
    pub fn execute(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        plan: &PipelinePlan,
        mut batch: ReadyBatch,
        boundary: Vec<TensorHandle>,
    ) -> Result<Option<PipelineSamples>, String> {
        let k = if plan.rows.iter().all(|row| row.draft_tokens == 0) {
            0
        } else if plan
            .rows
            .iter()
            .all(|row| row.draft_tokens as usize == self.draft_width)
        {
            self.draft_width
        } else {
            return Err("a speculating ticket verifies every row's drafts or none".into());
        };
        if k > 0 {
            split_drafts(&mut batch, k)?;
        }
        let inputs = spec_step_inputs(&batch, k, self.draft_width)
            .ok_or("a verify ticket carries no drafts")?;
        self.spec.set_stage_boundary(boundary);
        let outputs = self
            .spec
            .as_spec()
            .execute_step(&inputs, &batch, rt)
            .map_err(|e| format!("fused MTP stage step failed: {e:?}"))?;
        let mut samples = PipelineSamples::default();
        for (index, row) in plan.rows.iter().enumerate() {
            if !row.sample {
                continue;
            }
            // The graph's outputs fail the replica rather than panic the stage
            // thread, which would stall it until the progress timeout.
            let (Some(&accepted), Some(&next), Some(next_drafts), Some(drafts)) = (
                outputs.num_accepted.get(index),
                outputs.next_tokens.get(index),
                outputs.next_draft_tokens.get(index),
                inputs.draft_tokens.get(index),
            ) else {
                return Err(format!(
                    "the fused MTP graph returned no outputs for row {index}"
                ));
            };
            let accepted = accepted as usize;
            let accepted_drafts = drafts.get(..accepted).ok_or_else(|| {
                format!(
                    "the fused MTP graph accepted {accepted} of {} drafts",
                    drafts.len()
                )
            })?;
            samples.tokens.extend_from_slice(accepted_drafts);
            samples.tokens.push(next);
            samples
                .emitted
                .push(u32::try_from(accepted + 1).map_err(|e| e.to_string())?);
            samples.next_drafts.extend_from_slice(next_drafts);
        }
        Ok((!samples.emitted.is_empty()).then_some(samples))
    }
}

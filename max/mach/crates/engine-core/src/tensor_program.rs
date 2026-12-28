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
//! A bounded, exported tensor program. Model math stays in named MEF graphs;
//! this contract describes only their ordered wiring and tensor lifetimes.
//!
//! Registers have fixed or explicitly bounded shapes. Calls may overwrite registers and may mutate
//! explicitly listed input slots. Views own references to their source storage;
//! releasing a source register never invalidates a surviving view. Exporters
//! emit releases after the last use, including uses through mutable aliases.
//! Phases are prefill, one denoise phase per step, then tail. No instruction
//! performs tokenization, sampling, media processing, or model-specific math.
//!
//! A program bundle is self-contained: its one manifest,
//! [`IMAGE_PROGRAM_MANIFEST_NAME`](crate::image_program::IMAGE_PROGRAM_MANIFEST_NAME)
//! or [`VIDEO_PROGRAM_MANIFEST_NAME`], declares every graph, weight registry
//! and constant. It carries no `bundle.json`, so no second declaration of the
//! same graphs can disagree with it; [`TensorProgram::verify_artifacts`]
//! refuses a directory that carries more than one manifest.

use std::{
    collections::{BTreeMap, BTreeSet},
    path::{Component, Path, PathBuf},
};

use serde::{Deserialize, Serialize};

use crate::{
    Dtype,
    diffusion::{BUNDLE_MANIFEST_NAME, MAX_DIFFUSION_STEPS, StageManifest, StagePlacement},
    image_program::IMAGE_PROGRAM_MANIFEST_NAME,
    mef_hash::mef_sha256,
};

/// The manifest file that selects a tensor-program video bundle directory.
pub const VIDEO_PROGRAM_MANIFEST_NAME: &str = "video_program.json";

const MAX_VALUES: usize = 100_000;
const MAX_MODELS: usize = 1_000;
const MAX_INSTRUCTIONS: usize = 1_000_000;
/// Prefill, one denoise phase per step, and tail.
const MAX_PHASES: usize = MAX_DIFFUSION_STEPS as usize + 2;
const MAX_TENSOR_BYTES: usize = 1 << 40;

/// The static type of one register, in the exporter's MAX dtype spelling.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramTensor {
    pub dtype: String,
    pub shape: Vec<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_shape: Option<Vec<i64>>,
    #[serde(default)]
    pub host: bool,
}

impl ProgramTensor {
    pub fn dtype(&self) -> Result<Dtype, String> {
        Dtype::from_max_name(&self.dtype)
            .ok_or_else(|| format!("unsupported tensor-program dtype {:?}", self.dtype))
    }

    #[must_use]
    pub fn is_dynamic(&self) -> bool {
        self.shape.contains(&-1)
    }

    pub fn bounded_shape(&self) -> Result<&[i64], String> {
        if self.shape.len() > 16 || self.shape.iter().any(|&d| d < -1) {
            return Err("invalid tensor-program rank or extent".into());
        }
        if let Some(bounds) = &self.max_shape {
            if bounds.len() != self.shape.len()
                || self
                    .shape
                    .iter()
                    .zip(bounds)
                    .any(|(&d, &max)| if d == -1 { max <= 0 } else { max != d })
            {
                return Err("invalid tensor-program dynamic shape bounds".into());
            }
            Ok(bounds)
        } else if self.is_dynamic() {
            Err("dynamic tensor-program tensor has no max_shape".into())
        } else {
            Ok(&self.shape)
        }
    }

    pub fn byte_len(&self) -> Result<usize, String> {
        let bytes =
            self.bounded_shape()?
                .iter()
                .try_fold(self.dtype()?.size_bytes(), |n, &d| {
                    let dim = usize::try_from(d).map_err(|_| "negative tensor-program extent")?;
                    n.checked_mul(dim).ok_or("tensor-program size overflow")
                })?;
        if bytes > MAX_TENSOR_BYTES {
            return Err("tensor-program tensor exceeds 1 TiB".into());
        }
        Ok(bytes)
    }

    pub fn admits_shape(&self, actual: &[i64]) -> Result<bool, String> {
        let bounds = self.bounded_shape()?;
        Ok(actual.len() == self.shape.len()
            && actual
                .iter()
                .zip(&self.shape)
                .zip(bounds)
                .all(|((&actual, &dim), &max)| {
                    actual >= 0
                        && if dim == -1 {
                            actual <= max
                        } else {
                            actual == dim
                        }
                }))
    }

    /// Resolve one reshape dimension from the source's actual byte count.
    pub fn view_shape(&self, source_bytes: usize) -> Result<Vec<i64>, String> {
        self.byte_len()?;
        let mut shape = self.shape.clone();
        let unknown: Vec<_> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &d)| (d == -1).then_some(i))
            .collect();
        if unknown.len() > 1 {
            return Err("a tensor-program view has more than one inferred dimension".into());
        }
        let fixed_bytes =
            shape
                .iter()
                .filter(|&&d| d != -1)
                .try_fold(self.dtype()?.size_bytes(), |n, &d| {
                    n.checked_mul(usize::try_from(d).map_err(|_| "invalid view extent")?)
                        .ok_or("view size overflow")
                })?;
        if let Some(&axis) = unknown.first() {
            if fixed_bytes == 0 || !source_bytes.is_multiple_of(fixed_bytes) {
                return Err("tensor-program view cannot infer its shape".into());
            }
            shape[axis] =
                i64::try_from(source_bytes / fixed_bytes).map_err(|_| "view dimension overflow")?;
        } else if source_bytes != fixed_bytes {
            return Err("tensor-program view byte length mismatch".into());
        }
        if !self.admits_shape(&shape)? {
            return Err("tensor-program view exceeds its shape bounds".into());
        }
        Ok(shape)
    }
}

/// One named graph in a MEF. Several entries may share a MEF and weight file.
///
/// `artifact.name` equals the model's key in [`TensorProgram::models`].
/// `artifact.inputs` may be empty. The program's `values` table then types
/// every call argument, calls to one model must agree on arity, and the
/// graph's own signature is checked only when the MEF loads.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramModel {
    pub artifact: StageManifest,
    /// The graph's name inside the MEF, as the compiled module lists its
    /// graphs. Models that share a MEF differ only in this name.
    pub entrypoint: String,
    /// Binds the registry payload too, not just the compiled graph.
    pub weights_sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramConstant {
    pub value: String,
    pub path: String,
    pub sha256: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProgramPhaseKind {
    Prefill,
    Denoise,
    Tail,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramPhase {
    pub kind: ProgramPhaseKind,
    pub instructions: Vec<ProgramInstruction>,
}

/// Explicit execution order includes mutation-only calls with no outputs.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ProgramInstruction {
    Call {
        model: String,
        inputs: Vec<String>,
        outputs: Vec<String>,
        #[serde(default)]
        mutates: Vec<usize>,
    },
    View {
        source: String,
        output: String,
    },
    Zeros {
        output: String,
    },
    Release {
        values: Vec<String>,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TensorProgram {
    pub schema_version: u32,
    pub models: BTreeMap<String, ProgramModel>,
    pub values: BTreeMap<String, ProgramTensor>,
    pub inputs: Vec<String>,
    pub constants: Vec<ProgramConstant>,
    pub phases: Vec<ProgramPhase>,
    pub output: String,
}

impl TensorProgram {
    /// Validate the program before opening any artifacts or allocating tensors.
    pub fn validate(&self) -> Result<(), String> {
        if self.schema_version != 1 {
            return Err("unsupported tensor-program schema_version".into());
        }
        if self.values.is_empty()
            || self.values.len() > MAX_VALUES
            || self.models.len() > MAX_MODELS
        {
            return Err("tensor-program value or model table out of bounds".into());
        }
        if !(3..=MAX_PHASES).contains(&self.phases.len()) {
            return Err(format!(
                "tensor-program has {} phases; expected prefill, 1..={MAX_DIFFUSION_STEPS} \
                 denoise steps, and tail",
                self.phases.len()
            ));
        }
        for (name, tensor) in &self.values {
            check_id(name)?;
            tensor.byte_len()?;
        }
        let instruction_count = self.phases.iter().try_fold(0_usize, |n, phase| {
            n.checked_add(phase.instructions.len())
                .ok_or("instruction count overflow")
        })?;
        if instruction_count > MAX_INSTRUCTIONS {
            return Err("tensor-program instruction count out of bounds".into());
        }
        if self.phases[0].kind != ProgramPhaseKind::Prefill
            || self.phases.last().expect("bounded phases").kind != ProgramPhaseKind::Tail
            || self.phases[1..self.phases.len() - 1]
                .iter()
                .any(|p| p.kind != ProgramPhaseKind::Denoise)
        {
            return Err("tensor-program phases must be prefill, denoise steps, tail".into());
        }
        self.validate_models()?;
        // The bool follows read-only storage through aliases. A graph may
        // return an input or resident constant without allocating a copy.
        let mut defined = BTreeMap::<String, bool>::new();
        for input in &self.inputs {
            self.tensor(input)?;
            if defined.insert(input.clone(), false).is_some() {
                return Err(format!("duplicate initial value {input:?}"));
            }
        }
        let mut constant_paths = BTreeSet::new();
        for constant in &self.constants {
            if self.tensor(&constant.value)?.is_dynamic() {
                return Err("tensor-program constants must have static shapes".into());
            }
            check_relative(&constant.path)?;
            check_hash(&constant.sha256)?;
            if !constant_paths.insert(&constant.path)
                || defined.insert(constant.value.clone(), true).is_some()
            {
                return Err("duplicate tensor-program constant value or path".into());
            }
        }
        self.validate_phases(&mut defined)?;
        require_defined(&defined, &self.output)?;
        if self.is_constant(&self.output) {
            return Err("tensor-program output must be a request-owned tensor".into());
        }
        Ok(())
    }

    fn validate_models(&self) -> Result<(), String> {
        for (name, model) in &self.models {
            check_id(name)?;
            check_id(&model.entrypoint)?;
            if model.artifact.name != *name {
                return Err(format!(
                    "model {name:?} declares artifact name {:?}",
                    model.artifact.name
                ));
            }
            if model.artifact.placement != StagePlacement::Primary {
                return Err("tensor-program models require primary-device placement".into());
            }
            let Some((mef, hash, weights)) = model.artifact.artifact()? else {
                return Err(format!("model {name:?} is a placeholder"));
            };
            check_relative(mef)?;
            check_relative(weights)?;
            check_hash(hash)?;
            check_hash(&model.weights_sha256)?;
        }
        Ok(())
    }

    /// Walks every instruction in order, then requires each request input to
    /// have been read.
    fn validate_phases(&self, defined: &mut BTreeMap<String, bool>) -> Result<(), String> {
        let mut call_arities = BTreeMap::new();
        let mut read = BTreeSet::new();
        for instruction in self.phases.iter().flat_map(|phase| &phase.instructions) {
            match instruction {
                ProgramInstruction::Call { model, inputs, .. } => {
                    if call_arities
                        .insert(model, inputs.len())
                        .is_some_and(|arity| arity != inputs.len())
                    {
                        return Err(format!("calls to {model:?} disagree on input arity"));
                    }
                    read.extend(inputs.iter().map(String::as_str));
                }
                ProgramInstruction::View { source, .. } => {
                    read.insert(source.as_str());
                }
                ProgramInstruction::Zeros { .. } | ProgramInstruction::Release { .. } => {}
            }
            self.validate_instruction(instruction, defined)?;
        }
        // An unread request input would serve every request the same result.
        if let Some(unread) = self.inputs.iter().find(|id| !read.contains(id.as_str())) {
            return Err(format!(
                "tensor-program never reads request input {unread:?}"
            ));
        }
        Ok(())
    }

    fn validate_instruction(
        &self,
        instruction: &ProgramInstruction,
        defined: &mut BTreeMap<String, bool>,
    ) -> Result<(), String> {
        match instruction {
            ProgramInstruction::Call {
                model,
                inputs,
                outputs,
                mutates,
            } => {
                let graph = self
                    .models
                    .get(model)
                    .ok_or_else(|| format!("unknown model {model:?}"))?;
                if (!graph.artifact.inputs.is_empty()
                    && inputs.len() != graph.artifact.inputs.len())
                    || outputs.len() != graph.artifact.outputs.len()
                {
                    return Err(format!("call {model:?} input/output arity mismatch"));
                }
                let mut seen = BTreeSet::new();
                for &slot in mutates {
                    if slot >= inputs.len() || !seen.insert(slot) {
                        return Err(format!("call {model:?} invalid mutation slot"));
                    }
                    if *require_defined(defined, &inputs[slot])? {
                        return Err(
                            "a call mutates an immutable constant, graph output or view".into()
                        );
                    }
                    if self.tensor(&inputs[slot])?.host {
                        return Err("tensor-program host values are immutable".into());
                    }
                }
                for (slot, input) in inputs.iter().enumerate() {
                    require_defined(defined, input)?;
                    let tensor = self.tensor(input)?;
                    if let Some(expected) = graph.artifact.inputs.get(slot)
                        && (tensor.dtype != expected.dtype
                            || tensor.host != expected.host
                            || tensor.shape.len() != expected.shape.len()
                            || tensor
                                .shape
                                .iter()
                                .zip(&expected.shape)
                                .any(|(&actual, &bound)| bound >= 0 && actual != bound))
                    {
                        return Err(format!("call {model:?} input {slot} type mismatch"));
                    }
                }
                let mut seen = BTreeSet::new();
                for output in outputs {
                    self.tensor(output)?;
                    if !seen.insert(output) || self.is_constant(output) {
                        return Err("call overwrites a constant or repeats an output".into());
                    }
                    // A graph may return an input alias or a resident graph
                    // constant. Without an ownership declaration its outputs
                    // are read-only; mutable accumulators come from explicit
                    // request inputs or zero allocations instead.
                    defined.insert(output.clone(), true);
                }
            }
            ProgramInstruction::View { source, output } => {
                let immutable = *require_defined(defined, source)?;
                let src = self.tensor(source)?;
                let dst = self.tensor(output)?;
                if src.byte_len()? != dst.byte_len()?
                    || src.host != dst.host
                    || dst.shape.iter().filter(|&&d| d == -1).count() > 1
                {
                    return Err("tensor-program view changes byte size or residency".into());
                }
                if self.is_constant(output) {
                    return Err("view overwrites an immutable constant".into());
                }
                defined.insert(output.clone(), immutable);
            }
            ProgramInstruction::Zeros { output } => {
                if self.tensor(output)?.is_dynamic() {
                    return Err("tensor-program zero allocations must have static shapes".into());
                }
                if self.is_constant(output) {
                    return Err("zeros overwrites an immutable constant".into());
                }
                defined.insert(output.clone(), false);
            }
            ProgramInstruction::Release { values } => {
                for value in values {
                    if *require_defined(defined, value)?
                        && self.constants.iter().any(|c| c.value == *value)
                    {
                        return Err("release removes a boot constant".into());
                    }
                    defined.remove(value);
                }
            }
        }
        Ok(())
    }

    pub fn tensor(&self, value: &str) -> Result<&ProgramTensor, String> {
        self.values
            .get(value)
            .ok_or_else(|| format!("unknown tensor-program value {value:?}"))
    }

    fn is_constant(&self, value: &str) -> bool {
        self.constants.iter().any(|c| c.value == value)
    }

    /// Verify all files, including symlink confinement, before native loading.
    pub fn verify_artifacts(&self, bundle_dir: &Path) -> Result<(), String> {
        self.validate()?;
        let manifests: Vec<_> = [
            BUNDLE_MANIFEST_NAME,
            IMAGE_PROGRAM_MANIFEST_NAME,
            VIDEO_PROGRAM_MANIFEST_NAME,
        ]
        .into_iter()
        .filter(|name| bundle_dir.join(name).exists())
        .collect();
        if manifests.len() > 1 {
            return Err(format!(
                "a tensor-program bundle carries exactly one manifest; found {}",
                manifests.join(", ")
            ));
        }
        for model in self.models.values() {
            let (mef, hash, weights) = model.artifact.artifact()?.expect("validated artifact");
            verify_file(bundle_dir, mef, hash)?;
            verify_file(bundle_dir, weights, &model.weights_sha256)?;
        }
        for constant in &self.constants {
            let path = verify_file(bundle_dir, &constant.path, &constant.sha256)?;
            let expected = self.tensor(&constant.value)?.byte_len()?;
            let actual = std::fs::metadata(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?
                .len();
            if actual != u64::try_from(expected).map_err(|_| "constant length overflow")? {
                return Err(format!(
                    "constant {:?} byte length mismatch",
                    constant.value
                ));
            }
        }
        Ok(())
    }
}

fn require_defined<'a>(
    defined: &'a BTreeMap<String, bool>,
    value: &str,
) -> Result<&'a bool, String> {
    defined
        .get(value)
        .ok_or_else(|| format!("tensor-program reads undefined value {value:?}"))
}

fn check_id(value: &str) -> Result<(), String> {
    if value.is_empty() || value.len() > 256 || value.chars().any(char::is_control) {
        return Err("invalid tensor-program identifier".into());
    }
    Ok(())
}

fn check_relative(path: &str) -> Result<(), String> {
    if path.is_empty()
        || path.contains('\\')
        || path.contains(':')
        || Path::new(path)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(format!(
            "tensor-program artifact path escapes bundle: {path:?}"
        ));
    }
    Ok(())
}

fn check_hash(hash: &str) -> Result<(), String> {
    if hash.len() != 64 || !hash.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("tensor-program digest must be SHA-256 hex".into());
    }
    Ok(())
}

fn verify_file(bundle_dir: &Path, relative: &str, hash: &str) -> Result<PathBuf, String> {
    check_relative(relative)?;
    let root = bundle_dir
        .canonicalize()
        .map_err(|e| format!("bundle: {e}"))?;
    let path = root
        .join(relative)
        .canonicalize()
        .map_err(|e| format!("artifact {relative:?}: {e}"))?;
    if !path.starts_with(&root) {
        return Err(format!("artifact {relative:?} resolves outside the bundle"));
    }
    let actual = mef_sha256(path.to_str().ok_or("artifact path is not UTF-8")?)?;
    if !actual.eq_ignore_ascii_case(hash) {
        return Err(format!("artifact {relative:?} SHA-256 mismatch"));
    }
    Ok(path)
}

/// Request inputs bound by the exported video program. `batch_cfg_tokens`
/// places positive and negative padded token rows in `positive_tokens`;
/// otherwise a separate negative-token input may be declared.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoInputBindings {
    pub positive_tokens: String,
    pub negative_tokens: Option<String>,
    pub latents: String,
    pub conditioning_image: Option<String>,
    #[serde(default)]
    pub batch_cfg_tokens: bool,
}

/// Fixed generation recipe: changing geometry or schedule requires export.
/// Initial noise uses `engine_splitmix12_v1`, the engine's existing
/// `seeded_normal_latents` contract, not `NumPy`'s seed-to-noise mapping.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VideoProgramManifest {
    pub model_id: String,
    pub devices: crate::diffusion::BundleDevices,
    pub bootstrap_model: String,
    pub vocab_size: usize,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    #[serde(rename = "num_steps")]
    pub num_denoise_steps: u32,
    pub guidance: f32,
    pub max_prompt_tokens: usize,
    pub pad_token_id: i64,
    pub latent_rng: String,
    pub inputs: VideoInputBindings,
    pub program: TensorProgram,
}

impl VideoProgramManifest {
    pub fn validate(&self) -> Result<(), String> {
        self.program.validate()?;
        if !self.program.models.contains_key(&self.bootstrap_model) {
            return Err("video program has no bootstrap model".into());
        }
        self.check_recipe()?;
        let mut expected_inputs = BTreeSet::from([
            self.inputs.positive_tokens.as_str(),
            self.inputs.latents.as_str(),
        ]);
        if let Some(id) = &self.inputs.negative_tokens {
            expected_inputs.insert(id);
        }
        if let Some(id) = &self.inputs.conditioning_image {
            expected_inputs.insert(id);
        }
        if expected_inputs.len() != self.program.inputs.len()
            || self
                .program
                .inputs
                .iter()
                .any(|id| !expected_inputs.contains(id.as_str()))
            || self.inputs.batch_cfg_tokens && self.inputs.negative_tokens.is_some()
        {
            return Err("video-program input bindings do not match program inputs".into());
        }
        let token = self.program.tensor(&self.inputs.positive_tokens)?;
        let capacity =
            i64::try_from(self.max_prompt_tokens).map_err(|_| "video token capacity overflow")?;
        // Batched guidance packs the positive row, then the negative row.
        let has_token_layout = if self.inputs.batch_cfg_tokens {
            token.shape == [2, capacity]
        } else {
            token.byte_len()? == self.max_prompt_tokens * 8
        };
        if token.dtype()? != Dtype::Int64 || token.host || token.is_dynamic() || !has_token_layout {
            return Err("video-program positive-token input has the wrong type".into());
        }
        if let Some(id) = &self.inputs.negative_tokens {
            let token = self.program.tensor(id)?;
            if token.dtype()? != Dtype::Int64
                || token.host
                || token.is_dynamic()
                || token.byte_len()? != self.max_prompt_tokens * 8
            {
                return Err("video-program negative-token input has the wrong type".into());
            }
        }
        let latents = self.program.tensor(&self.inputs.latents)?;
        if latents.dtype()? != Dtype::Float32
            || latents.host
            || latents.is_dynamic()
            || latents.byte_len()? == 0
        {
            return Err("video-program latents must be nonempty device float32".into());
        }
        if let Some(id) = &self.inputs.conditioning_image {
            let image = self.program.tensor(id)?;
            if image.dtype()? != Dtype::Uint8
                || image.host
                || image.shape != [i64::from(self.height), i64::from(self.width), 3]
            {
                return Err("video-program conditioning image must be HWC RGB8".into());
            }
        }
        let output = self.program.tensor(&self.program.output)?;
        if output.dtype()? != Dtype::Uint8
            || output.shape
                != [
                    1,
                    i64::from(self.num_frames),
                    i64::from(self.height),
                    i64::from(self.width),
                    3,
                ]
        {
            return Err("video-program output must be [1, frames, height, width, 3] RGB8".into());
        }
        Ok(())
    }

    fn check_recipe(&self) -> Result<(), String> {
        if self.model_id.is_empty() || self.devices.ordinals.len() != 1 {
            return Err("video program needs a model id and exactly one device".into());
        }
        if self.width == 0
            || self.height == 0
            || self.width > 16384
            || self.height > 16384
            || self.num_frames == 0
            || self.num_frames > 1000
            || !(1..=240).contains(&self.fps)
        {
            return Err("invalid video-program geometry".into());
        }
        if !(1..=MAX_DIFFUSION_STEPS).contains(&self.num_denoise_steps)
            || self.program.phases.len() != self.num_denoise_steps as usize + 2
            || !self.guidance.is_finite()
        {
            return Err("invalid video-program schedule".into());
        }
        if self.vocab_size == 0
            || self.vocab_size > 16_777_216
            || usize::try_from(self.pad_token_id)
                .ok()
                .is_none_or(|token| token >= self.vocab_size)
            || self.max_prompt_tokens == 0
            || self.max_prompt_tokens > 1_048_576
        {
            return Err("invalid video-program vocabulary or token capacity".into());
        }
        if self.latent_rng != "engine_splitmix12_v1" {
            return Err("video program uses an unsupported noise contract".into());
        }
        Ok(())
    }

    pub fn check_request(
        &self,
        width: u32,
        height: u32,
        frames: u32,
        steps: u32,
        guidance: f32,
    ) -> Result<(), String> {
        if width != self.width
            || height != self.height
            || frames != self.num_frames
            || steps != self.num_denoise_steps
            || guidance.to_bits() != self.guidance.to_bits()
        {
            return Err("video request differs from the exported geometry or schedule".into());
        }
        Ok(())
    }

    pub fn check_job(&self, job: &VideoJob) -> Result<(), String> {
        if job.positive_tokens.is_empty()
            || ((self.inputs.batch_cfg_tokens || self.inputs.negative_tokens.is_some())
                && job.negative_tokens.is_empty())
        {
            return Err("video prompt tokens must include the tokenizer's special tokens, even for empty text".into());
        }
        if job.positive_tokens.len() > self.max_prompt_tokens
            || job.negative_tokens.len() > self.max_prompt_tokens
            || job
                .positive_tokens
                .iter()
                .chain(&job.negative_tokens)
                .any(|&token| {
                    usize::try_from(token)
                        .ok()
                        .is_none_or(|token| token >= self.vocab_size)
                })
        {
            return Err("video prompt exceeds exported token capacity".into());
        }
        if !self.inputs.batch_cfg_tokens
            && self.inputs.negative_tokens.is_none()
            && !job.negative_tokens.is_empty()
        {
            return Err("video program has no negative-prompt input".into());
        }
        match (&self.inputs.conditioning_image, &job.conditioning_image) {
            (None, None) => {}
            (Some(id), Some(image)) if image.len() == self.program.tensor(id)?.byte_len()? => {}
            _ => return Err("video conditioning image does not match exported input".into()),
        }
        Ok(())
    }
}

/// Fully resolved request data; front-end tokenization and media decoding have
/// already completed before engine admission.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VideoJob {
    pub positive_tokens: Vec<i64>,
    pub negative_tokens: Vec<i64>,
    pub seed: u64,
    pub conditioning_image: Option<Vec<u8>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinishedVideo {
    pub rgb8: Vec<u8>,
    pub container: Option<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub num_frames: u32,
    pub fps: u32,
    pub seed: u64,
}

/// Bounded handoff for finished videos. Size it from the executor's seat count;
/// an output finished just as its client leaves cannot accumulate indefinitely.
pub type VideoOutputStore = crate::diffusion::DiffusionOutputStore<FinishedVideo>;

#[cfg(any(test, feature = "test-util"))]
pub mod test_support {
    use super::{VideoJob, VideoProgramManifest};

    /// A small 2-frame, 2-step video program; `batch_cfg` packs the negative
    /// prompt into a second row of the positive-token input.
    #[must_use]
    pub fn video_manifest(batch_cfg: bool) -> VideoProgramManifest {
        let rows = if batch_cfg { 2 } else { 1 };
        let mut value = serde_json::json!({
            "model_id":"video-fixture", "devices":{"api":"cuda","ordinals":[0]},
            "bootstrap_model":"encode", "vocab_size":100, "width":2, "height":2,
            "num_frames":2, "fps":16, "num_steps":2, "guidance":5.0,
            "max_prompt_tokens":4, "pad_token_id":0, "latent_rng":"engine_splitmix12_v1",
            "inputs":{"positive_tokens":"tokens","negative_tokens":null,"latents":"latents",
                      "conditioning_image":null,"batch_cfg_tokens":batch_cfg},
            "program":{"schema_version":1, "models":{}, "constants":[],
                "values":{"tokens":{"dtype":"int64","shape":[rows,4]},
                          "latents":{"dtype":"float32","shape":[1,4]},
                          "context":{"dtype":"float32","shape":[rows,4]},
                          "frames":{"dtype":"uint8","shape":[1,2,2,2,3]}},
                "inputs":["tokens","latents"],"output":"frames",
                "phases":[{"kind":"prefill","instructions":[{"op":"call","model":"encode","inputs":["tokens"],"outputs":["context"]}]},
                          {"kind":"denoise","instructions":[{"op":"call","model":"step","inputs":["latents","context"],"outputs":["latents"]}]},
                          {"kind":"denoise","instructions":[{"op":"call","model":"step","inputs":["latents","context"],"outputs":["latents"]}]},
                          {"kind":"tail","instructions":[{"op":"call","model":"decode","inputs":["latents"],"outputs":["frames"]}]}]}
        });
        for name in ["encode", "step", "decode"] {
            value["program"]["models"][name] = serde_json::json!({
                "entrypoint":name,"weights_sha256":"0".repeat(64),
                "artifact":{"name":name,"placement":"primary","mef":"graphs.mef","mef_sha256":"0".repeat(64),
                    "weights":"weights.safetensors","inputs":[],"outputs":["output0"]}
            });
        }
        if !batch_cfg {
            value["inputs"]["negative_tokens"] = serde_json::json!("negative");
            value["program"]["inputs"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!("negative"));
            value["program"]["values"]["negative"] =
                serde_json::json!({"dtype":"int64","shape":[1,4]});
            value["program"]["phases"][0]["instructions"][0]["inputs"]
                .as_array_mut()
                .unwrap()
                .push(serde_json::json!("negative"));
        }
        serde_json::from_value(value).expect("video program fixture")
    }

    #[must_use]
    pub fn video_job() -> VideoJob {
        VideoJob {
            positive_tokens: vec![1, 2],
            negative_tokens: vec![3],
            seed: 7,
            conditioning_image: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(name: &str, outputs: &[&str]) -> ProgramModel {
        serde_json::from_value(serde_json::json!({
            "entrypoint":name, "weights_sha256":"0".repeat(64),
            "artifact":{"name":name,"placement":"primary","mef":"graph.mef",
              "mef_sha256":"0".repeat(64),"weights":"weights.safetensors","inputs":[],"outputs":outputs}
        }))
        .unwrap()
    }

    fn call(
        model: &str,
        inputs: &[&str],
        outputs: &[&str],
        mutates: &[usize],
    ) -> ProgramInstruction {
        ProgramInstruction::Call {
            model: model.into(),
            inputs: inputs.iter().map(|&s| s.into()).collect(),
            outputs: outputs.iter().map(|&s| s.into()).collect(),
            mutates: mutates.to_vec(),
        }
    }

    fn scratch_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "tensor-program-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn program() -> TensorProgram {
        serde_json::from_value(serde_json::json!({
            "schema_version":1,"models":{},
            "values":{"input":{"dtype":"float32","shape":[2]},
                      "alias":{"dtype":"float32","shape":[1,2]}},
            "inputs":["input"],"constants":[],"output":"alias",
            "phases":[{"kind":"prefill","instructions":[{"op":"view","source":"input","output":"alias"}]},
                      {"kind":"denoise","instructions":[{"op":"release","values":["input"]}]},
                      {"kind":"tail","instructions":[]}]
        })).unwrap()
    }

    #[test]
    fn a_view_survives_release_of_its_source_register() {
        program().validate().unwrap();
    }

    #[test]
    fn undefined_reads_and_size_changing_views_are_refused() {
        let mut p = program();
        p.inputs.clear();
        assert!(p.validate().unwrap_err().contains("undefined"));
        let mut p = program();
        p.values.get_mut("alias").unwrap().shape = vec![3];
        assert!(p.validate().unwrap_err().contains("byte size"));
    }

    #[test]
    fn one_model_cannot_reuse_a_larger_input_map_with_stale_slots() {
        let mut p = program();
        p.models.insert("graph".into(), serde_json::from_value(serde_json::json!({
            "entrypoint":"graph", "weights_sha256":"0".repeat(64),
            "artifact":{"name":"graph","placement":"primary","mef":"graph.mef",
              "mef_sha256":"0".repeat(64),"weights":"weights.safetensors","inputs":[],"outputs":["output0"]}
        })).unwrap());
        p.phases[0].instructions = vec![ProgramInstruction::Call {
            model: "graph".into(),
            inputs: vec!["input".into()],
            outputs: vec!["alias".into()],
            mutates: vec![],
        }];
        p.phases[1].instructions = vec![ProgramInstruction::Call {
            model: "graph".into(),
            inputs: vec!["input".into(), "alias".into()],
            outputs: vec!["alias".into()],
            mutates: vec![],
        }];
        assert!(p.validate().unwrap_err().contains("input arity"));
    }

    #[test]
    fn a_graph_may_finish_with_its_own_host_tensor() {
        let mut p = program();
        p.values.get_mut("alias").unwrap().host = true;
        p.models.insert("host_tail".into(), serde_json::from_value(serde_json::json!({
            "entrypoint":"host_tail", "weights_sha256":"0".repeat(64),
            "artifact":{"name":"host_tail","placement":"primary","mef":"graph.mef",
              "mef_sha256":"0".repeat(64),"weights":"weights.safetensors","inputs":[],"outputs":["output0"]}
        })).unwrap());
        p.phases[0].instructions = vec![ProgramInstruction::Call {
            model: "host_tail".into(),
            inputs: vec!["input".into()],
            outputs: vec!["alias".into()],
            mutates: vec![],
        }];
        p.validate().unwrap();
    }

    #[test]
    fn negative_overflow_and_unbounded_shapes_are_refused() {
        let mut t = ProgramTensor {
            dtype: "float32".into(),
            shape: vec![-1],
            max_shape: None,
            host: false,
        };
        assert!(t.byte_len().is_err());
        t.shape = vec![i64::MAX, i64::MAX];
        assert!(t.byte_len().is_err());
    }

    #[test]
    fn artifact_traversal_and_ambiguous_paths_are_refused() {
        for path in [
            "../secret",
            "/secret",
            "a/../secret",
            "C:/secret",
            "a\\b",
            "",
        ] {
            assert!(check_relative(path).is_err(), "{path}");
        }
        check_relative("graphs/module.mef").unwrap();
    }

    #[test]
    fn phase_order_and_unknown_json_fields_are_refused() {
        let mut p = program();
        p.phases[1].kind = ProgramPhaseKind::Prefill;
        assert!(p.validate().is_err());
        assert!(
            serde_json::from_str::<ProgramTensor>(r#"{"dtype":"float32","shape":[1],"typo":true}"#)
                .is_err()
        );
    }

    #[test]
    fn mutation_through_a_constant_view_is_refused() {
        let mut p = program();
        p.inputs.clear();
        p.constants.push(ProgramConstant {
            value: "input".into(),
            path: "input.bin".into(),
            sha256: "0".repeat(64),
        });
        p.models.insert("write".into(), serde_json::from_value(serde_json::json!({
            "entrypoint":"write", "weights_sha256":"0".repeat(64),
            "artifact":{"name":"write","placement":"primary","mef":"write.mef",
                "mef_sha256":"0".repeat(64),"weights":"write.safetensors","inputs":[],"outputs":[]}
        })).unwrap());
        p.phases[1].instructions = vec![ProgramInstruction::Call {
            model: "write".into(),
            inputs: vec!["alias".into()],
            outputs: vec![],
            mutates: vec![0],
        }];
        assert!(p.validate().unwrap_err().contains("immutable constant"));
    }

    #[test]
    fn graph_outputs_cannot_launder_constant_storage_into_a_mutable_register() {
        let mut p = program();
        p.inputs.clear();
        p.constants.push(ProgramConstant {
            value: "input".into(),
            path: "input.bin".into(),
            sha256: "0".repeat(64),
        });
        for (name, outputs) in [("identity", vec!["output0"]), ("write", vec![])] {
            p.models.insert(name.into(), serde_json::from_value(serde_json::json!({
                "entrypoint":name, "weights_sha256":"0".repeat(64),
                "artifact":{"name":name,"placement":"primary","mef":"graph.mef",
                  "mef_sha256":"0".repeat(64),"weights":"weights.safetensors","inputs":[],"outputs":outputs}
            })).unwrap());
        }
        p.phases[0].instructions = vec![ProgramInstruction::Call {
            model: "identity".into(),
            inputs: vec!["input".into()],
            outputs: vec!["alias".into()],
            mutates: vec![],
        }];
        p.phases[1].instructions = vec![ProgramInstruction::Call {
            model: "write".into(),
            inputs: vec!["alias".into()],
            outputs: vec![],
            mutates: vec![0],
        }];
        assert!(p.validate().unwrap_err().contains("immutable"));
    }

    #[test]
    fn missing_constant_payloads_and_hash_mismatches_are_refused() {
        let dir = scratch_dir("core");
        let mut p = program();
        p.constants.push(ProgramConstant {
            value: "constant".into(),
            path: "constant.bin".into(),
            sha256: "0".repeat(64),
        });
        p.values
            .insert("constant".into(), p.values["input"].clone());
        assert!(
            p.verify_artifacts(&dir)
                .unwrap_err()
                .contains("constant.bin")
        );
        std::fs::write(dir.join("constant.bin"), [0_u8; 8]).unwrap();
        assert!(
            p.verify_artifacts(&dir)
                .unwrap_err()
                .contains("SHA-256 mismatch")
        );
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn dynamic_views_infer_request_length_with_exported_bounds() {
        let tensor = ProgramTensor {
            dtype: "int64".into(),
            shape: vec![1, -1],
            max_shape: Some(vec![1, 512]),
            host: false,
        };
        assert_eq!(tensor.byte_len().unwrap(), 4096);
        assert_eq!(tensor.view_shape(11 * 8).unwrap(), vec![1, 11]);
        assert!(!tensor.admits_shape(&[1, 513]).unwrap());
        assert!(tensor.view_shape(513 * 8).is_err());
        let multiple = ProgramTensor {
            dtype: "int64".into(),
            shape: vec![-1, -1],
            max_shape: Some(vec![2, 512]),
            host: false,
        };
        assert!(multiple.view_shape(16).is_err());
    }

    #[test]
    fn a_program_bundle_carries_exactly_one_manifest() {
        let dir = scratch_dir("manifest");
        let p = program();
        p.verify_artifacts(&dir).unwrap();
        std::fs::write(dir.join(VIDEO_PROGRAM_MANIFEST_NAME), "{}").unwrap();
        p.verify_artifacts(&dir).unwrap();
        for second in [BUNDLE_MANIFEST_NAME, IMAGE_PROGRAM_MANIFEST_NAME] {
            std::fs::write(dir.join(second), "{}").unwrap();
            let err = p.verify_artifacts(&dir).unwrap_err();
            assert!(
                err.contains("exactly one manifest") && err.contains(second),
                "{err}"
            );
            std::fs::remove_file(dir.join(second)).unwrap();
        }
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn model_keys_artifact_names_and_artifacts_must_agree() {
        let mut p = program();
        p.models
            .insert("step".into(), graph("denoise_predict", &[]));
        assert!(p.validate().unwrap_err().contains("artifact name"));

        let mut p = program();
        let mut mesh = graph("graph", &[]);
        mesh.artifact.placement = StagePlacement::Mesh;
        p.models.insert("graph".into(), mesh);
        assert!(p.validate().unwrap_err().contains("primary-device"));

        let mut p = program();
        let mut placeholder = graph("graph", &[]);
        placeholder.artifact.mef = None;
        placeholder.artifact.mef_sha256 = None;
        placeholder.artifact.weights = None;
        p.models.insert("graph".into(), placeholder);
        assert!(p.validate().unwrap_err().contains("placeholder"));

        let mut p = program();
        let mut partial = graph("graph", &[]);
        partial.artifact.weights = None;
        p.models.insert("graph".into(), partial);
        assert!(p.validate().unwrap_err().contains("partial artifact"));
    }

    #[test]
    fn phase_count_names_the_step_bound() {
        let mut p = program();
        let denoise = ProgramPhase {
            kind: ProgramPhaseKind::Denoise,
            instructions: vec![],
        };
        p.phases.splice(
            2..2,
            std::iter::repeat_n(denoise.clone(), MAX_DIFFUSION_STEPS as usize - 1),
        );
        p.validate().unwrap();
        p.phases.insert(2, denoise);
        let err = p.validate().unwrap_err();
        assert!(err.contains(&format!("1..={MAX_DIFFUSION_STEPS}")), "{err}");
    }

    #[test]
    fn every_request_input_must_be_read() {
        let mut p = program();
        p.values
            .insert("seed_noise".into(), p.values["input"].clone());
        p.inputs.push("seed_noise".into());
        assert!(
            p.validate()
                .unwrap_err()
                .contains("never reads request input")
        );
        // A release is not a read.
        p.phases[2].instructions.push(ProgramInstruction::Release {
            values: vec!["seed_noise".into()],
        });
        assert!(p.validate().unwrap_err().contains("\"seed_noise\""));
    }

    #[test]
    fn zeros_allocate_a_mutable_static_accumulator() {
        let mut p = program();
        p.values.insert("acc".into(), p.values["input"].clone());
        p.models
            .insert("accumulate".into(), graph("accumulate", &[]));
        p.phases[1].instructions = vec![
            ProgramInstruction::Zeros {
                output: "acc".into(),
            },
            call("accumulate", &["acc", "input"], &[], &[0]),
        ];
        p.validate().unwrap();

        let mut dynamic = p.clone();
        dynamic.values.get_mut("acc").unwrap().shape = vec![-1];
        dynamic.values.get_mut("acc").unwrap().max_shape = Some(vec![2]);
        assert!(dynamic.validate().unwrap_err().contains("static shapes"));

        let mut over_constant = program();
        over_constant
            .values
            .insert("table".into(), over_constant.values["input"].clone());
        over_constant.constants.push(ProgramConstant {
            value: "table".into(),
            path: "table.bin".into(),
            sha256: "0".repeat(64),
        });
        over_constant.phases[1].instructions = vec![ProgramInstruction::Zeros {
            output: "table".into(),
        }];
        assert!(
            over_constant
                .validate()
                .unwrap_err()
                .contains("immutable constant")
        );
    }

    #[test]
    fn releasing_a_boot_constant_is_refused() {
        let mut p = program();
        p.values.insert("table".into(), p.values["input"].clone());
        p.constants.push(ProgramConstant {
            value: "table".into(),
            path: "table.bin".into(),
            sha256: "0".repeat(64),
        });
        p.phases[1].instructions = vec![ProgramInstruction::Release {
            values: vec!["table".into()],
        }];
        assert!(p.validate().unwrap_err().contains("boot constant"));
    }

    #[test]
    fn mutation_slots_must_be_in_range_and_unique() {
        for mutates in [vec![1], vec![0, 0]] {
            let mut p = program();
            p.models.insert("write".into(), graph("write", &[]));
            p.phases[0]
                .instructions
                .insert(0, call("write", &["input"], &[], &mutates));
            assert!(
                p.validate().unwrap_err().contains("invalid mutation slot"),
                "{mutates:?}"
            );
        }
    }

    #[test]
    fn program_video_refuses_a_job_with_a_second_representation() {
        let mut job = crate::image_program::test_support::job();
        assert_eq!(job.program_video(), Ok(None));
        job.video = Some(std::sync::Arc::new(test_support::video_job()));
        assert_eq!(job.program_video(), Ok(Some(&test_support::video_job())));
        job.duration_s = Some(2.0);
        assert!(job.program_video().is_err());
        job.duration_s = None;
        job.skip_video = true;
        assert!(job.program_video().is_err());
        job.skip_video = false;
        job.conditioning_images = std::sync::Arc::from([crate::diffusion::ConditioningImage {
            width: 1,
            height: 1,
            rgb8: std::sync::Arc::from(vec![0; 3]),
        }]);
        assert!(job.program_video().is_err());
        job.conditioning_images = std::sync::Arc::from([]);
        job.conditions
            .push(crate::diffusion_condition::DiffusionCondition {
                kind: crate::diffusion_condition::ConditionKind::Image,
                media_type: "image/png".into(),
                role: crate::diffusion_condition::ConditionRole::Keyframe,
                frame_index: Some(0),
                data: std::sync::Arc::from(vec![0_u8]),
                params: BTreeMap::new(),
            });
        assert!(job.program_video().is_err());
    }

    #[test]
    fn video_recipes_validate_with_and_without_batched_guidance_tokens() {
        for batch_cfg in [false, true] {
            let manifest = test_support::video_manifest(batch_cfg);
            manifest.validate().expect("video program");
            manifest
                .check_request(2, 2, 2, 2, 5.0)
                .expect("exported recipe");
            for (width, height, frames, steps, guidance) in [
                (4, 2, 2, 2, 5.0),
                (2, 4, 2, 2, 5.0),
                (2, 2, 3, 2, 5.0),
                (2, 2, 2, 3, 5.0),
                (2, 2, 2, 2, 4.0),
            ] {
                assert!(
                    manifest
                        .check_request(width, height, frames, steps, guidance)
                        .is_err()
                );
            }
        }
    }

    #[test]
    fn batched_guidance_tokens_double_the_token_capacity_and_forbid_a_negative_input() {
        let manifest = test_support::video_manifest(true);
        for shape in [vec![1, 4], vec![8], vec![4, 2]] {
            let mut wrong = manifest.clone();
            wrong.program.values.get_mut("tokens").unwrap().shape = shape;
            assert!(wrong.validate().unwrap_err().contains("positive-token"));
        }

        let separate = test_support::video_manifest(false);
        let mut both = separate.clone();
        both.inputs.batch_cfg_tokens = true;
        assert!(both.validate().unwrap_err().contains("input bindings"));

        let mut short_negative = separate;
        short_negative
            .program
            .values
            .get_mut("negative")
            .unwrap()
            .shape = vec![1, 3];
        assert!(
            short_negative
                .validate()
                .unwrap_err()
                .contains("negative-token")
        );
    }

    #[test]
    fn video_bindings_latents_and_output_are_typed() {
        let mut unbound = test_support::video_manifest(false);
        unbound.inputs.negative_tokens = None;
        assert!(unbound.validate().unwrap_err().contains("input bindings"));

        let mut host_tokens = test_support::video_manifest(true);
        host_tokens.program.values.get_mut("tokens").unwrap().host = true;
        assert!(
            host_tokens
                .validate()
                .unwrap_err()
                .contains("positive-token")
        );

        let mut bf16_latents = test_support::video_manifest(true);
        bf16_latents
            .program
            .values
            .get_mut("latents")
            .unwrap()
            .dtype = "bfloat16".into();
        assert!(bf16_latents.validate().unwrap_err().contains("latents"));

        let mut frames = test_support::video_manifest(true);
        frames.program.values.get_mut("frames").unwrap().shape = vec![1, 3, 2, 2, 3];
        assert!(
            frames
                .validate()
                .unwrap_err()
                .contains("[1, frames, height, width, 3]")
        );

        let mut bootstrap = test_support::video_manifest(true);
        bootstrap.bootstrap_model = "missing".into();
        assert!(bootstrap.validate().unwrap_err().contains("bootstrap"));

        let mut geometry = test_support::video_manifest(true);
        geometry.fps = 0;
        assert!(geometry.validate().unwrap_err().contains("geometry"));

        let mut steps = test_support::video_manifest(true);
        steps.num_denoise_steps = 3;
        assert!(steps.validate().unwrap_err().contains("schedule"));

        let mut pad = test_support::video_manifest(true);
        pad.pad_token_id = 100;
        assert!(pad.validate().unwrap_err().contains("vocabulary"));

        let mut rng = test_support::video_manifest(true);
        rng.latent_rng = "numpy".into();
        assert!(rng.validate().unwrap_err().contains("noise contract"));
    }

    #[test]
    fn video_jobs_fill_the_exported_token_inputs() {
        for batch_cfg in [false, true] {
            let manifest = test_support::video_manifest(batch_cfg);
            let job = test_support::video_job();
            manifest.check_job(&job).expect("admitted video");
            let full = VideoJob {
                positive_tokens: vec![99; 4],
                negative_tokens: vec![0; 4],
                ..test_support::video_job()
            };
            manifest
                .check_job(&full)
                .expect("prompts that fill the capacity");
            for edit in [
                (|job: &mut VideoJob| job.positive_tokens.clear()) as fn(&mut VideoJob),
                |job| job.negative_tokens.clear(),
                |job| job.positive_tokens = vec![1; 5],
                |job| job.negative_tokens = vec![1; 5],
                |job| job.positive_tokens = vec![100],
                |job| job.negative_tokens = vec![-1],
                |job| job.conditioning_image = Some(vec![0; 12]),
            ] {
                let mut job = test_support::video_job();
                edit(&mut job);
                assert!(manifest.check_job(&job).is_err(), "{job:?}");
            }
        }
    }

    #[test]
    fn a_video_without_a_negative_input_refuses_negative_tokens() {
        let mut manifest = test_support::video_manifest(false);
        manifest.inputs.negative_tokens = None;
        manifest.program.inputs.retain(|id| id != "negative");
        manifest.program.values.remove("negative");
        manifest.program.phases[0].instructions[0] = call("encode", &["tokens"], &["context"], &[]);
        manifest.validate().expect("positive-only video program");
        let mut job = test_support::video_job();
        assert!(
            manifest
                .check_job(&job)
                .unwrap_err()
                .contains("no negative-prompt input")
        );
        job.negative_tokens.clear();
        manifest.check_job(&job).expect("positive prompt only");
    }

    #[test]
    fn video_conditioning_is_exact_hwc_rgb8() {
        let mut manifest = test_support::video_manifest(true);
        manifest.inputs.conditioning_image = Some("rgb".into());
        manifest.program.inputs.push("rgb".into());
        manifest.program.values.insert(
            "rgb".into(),
            ProgramTensor {
                dtype: "uint8".into(),
                shape: vec![2, 2, 3],
                max_shape: None,
                host: false,
            },
        );
        manifest.program.phases[0].instructions[0] =
            call("encode", &["tokens", "rgb"], &["context"], &[]);
        manifest
            .validate()
            .expect("image-conditioned video program");
        let mut job = test_support::video_job();
        assert!(
            manifest
                .check_job(&job)
                .unwrap_err()
                .contains("conditioning")
        );
        job.conditioning_image = Some(vec![0; 12]);
        manifest.check_job(&job).expect("exact RGB8 frame");
        job.conditioning_image = Some(vec![0; 11]);
        assert!(manifest.check_job(&job).is_err());

        manifest.program.values.get_mut("rgb").unwrap().shape = vec![2, 3, 3];
        assert!(manifest.validate().unwrap_err().contains("HWC RGB8"));
    }
}

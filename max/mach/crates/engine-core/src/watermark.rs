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
//! Request intent, profile admission and state initialization for text
//! watermarks.
//!
//! The executor carries each request's state from step to step, as it does
//! the draft distributions. The selected profile owns the controls and the
//! state to restore from the request's committed tokens.

pub mod dual_key;

use std::collections::BTreeMap;

use engine_batch::{Device, Dim, Kind, Slot};
use engine_telemetry::timing::WatermarkAdmission;
use smallvec::SmallVec;

use crate::{Dtype, EngineError, Request, SamplerConfig, SequenceInfo};

/// Deployment settings available before the decoder's profile is known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WatermarkConfig {
    pub thinking_enabled: bool,
}

/// The watermark profile an artifact's `engine_config.watermark` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
pub enum WatermarkProfileId {
    #[serde(rename = "synthid_dual_key")]
    DualKey,
}

impl WatermarkProfileId {
    /// The name the artifact records and `GetModelInfo` reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::DualKey => "synthid_dual_key",
        }
    }
}

/// A checked artifact layout. Even an inactive deployment must bind its graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WatermarkLayout {
    DualKey(dual_key::Layout),
}

/// An enabled profile with its deployment defaults and secrets.
#[derive(Clone, Debug)]
pub enum WatermarkProfile {
    DualKey(dual_key::Config),
}

impl WatermarkProfile {
    #[must_use]
    pub fn id(&self) -> WatermarkProfileId {
        match self {
            Self::DualKey(_) => WatermarkProfileId::DualKey,
        }
    }
}

/// How the driver supplies one input on one replica.
pub enum WatermarkBinding<'a> {
    Constant {
        shape: [i64; 2],
        bytes: &'a [u8],
    },
    /// Each row's state as its request's last step returned it, in
    /// `next_watermark_state`.
    Carried,
    PerStep(StepInput),
}

/// The packer selected at load for a per-step input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepInput {
    DualKey(dual_key::Step),
}

impl StepInput {
    /// Packs one replica, including its padding rows, at the exported width.
    #[must_use]
    pub fn stage(self, rows: &[SequenceInfo]) -> ([i64; 2], SmallVec<[u8; 32]>) {
        match self {
            Self::DualKey(step) => step.stage(rows),
        }
    }
}

impl WatermarkLayout {
    /// Plans the `watermark` group of the profile the artifact records. Each
    /// input is a tuple, in replica order, on the verifier devices.
    ///
    /// # Errors
    /// The group and the record disagree, or the group is incomplete or
    /// inconsistent across replicas.
    pub fn from_inputs(
        inputs: &mut [Slot],
        shapes: &[Vec<Dim>],
        dims: &BTreeMap<String, i64>,
        replicas: usize,
        devices: usize,
        profile: Option<WatermarkProfileId>,
    ) -> Result<Option<Self>, String> {
        if inputs.len() != shapes.len() {
            return Err("decoder inputs and shapes differ in length".into());
        }
        let mut fields = inputs
            .iter_mut()
            .zip(shapes.iter().map(Vec::as_slice))
            .enumerate()
            .filter(|(_, (slot, _))| slot.kind == Kind::Watermark)
            .peekable();
        let profile = match (profile, fields.peek().is_some()) {
            (None, false) => return Ok(None),
            (Some(profile), true) => profile,
            (None, true) => {
                return Err(
                    "the decoder takes watermark inputs, but the artifact records no \
                     watermark profile"
                        .into(),
                );
            }
            (Some(profile), false) => {
                return Err(format!(
                    "the artifact records watermark profile {}, but the decoder takes no \
                     watermark inputs",
                    profile.name()
                ));
            }
        };
        if replicas == 0 || devices == 0 || !devices.is_multiple_of(replicas) {
            return Err("watermark requires equal-sized replicas".into());
        }
        let layout = match profile {
            WatermarkProfileId::DualKey => Self::DualKey(dual_key::Layout::plan(
                &mut fields,
                dims,
                replicas,
                devices / replicas,
            )?),
        };
        if let Some((_, (slot, _))) = fields.next() {
            return Err(format!("{}: unexpected extra watermark input", slot.path));
        }
        Ok(Some(layout))
    }

    /// Loads only the selected profile's deployment settings.
    ///
    /// # Errors
    /// A required setting is absent or invalid.
    pub fn activate(&self, config: WatermarkConfig) -> Result<WatermarkProfile, String> {
        match self {
            Self::DualKey(_) => dual_key::Config::from_env(config.thinking_enabled)
                .map(WatermarkProfile::DualKey)
                .map_err(|e| e.to_string()),
        }
    }

    /// The inputs that carry each row's state from step to step, which the
    /// driver keeps in a device scratch of its own rather than staging.
    #[must_use]
    pub fn carried(&self) -> Vec<usize> {
        (self.bindings(None).into_iter())
            .filter_map(|(at, binding)| matches!(binding, WatermarkBinding::Carried).then_some(at))
            .collect()
    }

    /// Resolves the graph inputs once, before the KV capacity measurement.
    #[must_use]
    pub fn bindings<'a>(
        &self,
        profile: Option<&'a WatermarkProfile>,
    ) -> Vec<(usize, WatermarkBinding<'a>)> {
        match self {
            Self::DualKey(layout) => layout.bindings(profile.map(|profile| match profile {
                WatermarkProfile::DualKey(config) => config,
            })),
        }
    }
}

/// The profile validates names and shapes. Placement is common to all profiles.
fn check_replica(
    slot: &Slot,
    name: &str,
    dtype: Dtype,
    replica: usize,
    device: usize,
) -> Result<(), String> {
    if slot.name != name
        || slot.index != [replica]
        || !matches!(slot.device, Device::Gpu(d) if d as usize == device)
        || Dtype::from_max_name(&slot.dtype) != Some(dtype)
    {
        return Err(format!(
            "{}: expected watermark {name} ({dtype:?}) on gpu:{device} for replica {replica}",
            slot.path
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WatermarkSession {
    DualKey(dual_key::Session),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowWatermark {
    DualKey(dual_key::Row),
}

impl WatermarkSession {
    /// Only a new or restarted state needs the request's committed prefix.
    #[must_use]
    pub fn row(&self, request: &Request, restart: bool) -> RowWatermark {
        match self {
            Self::DualKey(session) => RowWatermark::DualKey(session.row(request, restart)),
        }
    }
}

impl RowWatermark {
    /// Whether the row continues the state its request's last step returned,
    /// rather than starting its state over.
    #[must_use]
    pub fn carries_state(&self) -> bool {
        match self {
            Self::DualKey(row) => row.start.is_none(),
        }
    }
}

/// A single request chooses either the deployment's watermark or per-request
/// parameters. An omitted request is distinct from an explicit opt-out.
pub enum WatermarkRequest {
    Deployment(bool),
    Parameters(Box<WatermarkParameters>),
}

/// The typed object supplied by a client. Keep key material and the payload
/// out of diagnostics. Only the selected profile can resolve defaults.
#[derive(Default)]
pub struct WatermarkParameters {
    pub enabled: Option<bool>,
    pub version: Option<String>,
    pub message: Option<String>,
    pub key: Option<String>,
    pub hash_key: Option<u64>,
    pub delta: Option<f64>,
    pub reasoning: Option<bool>,
    pub context_window: Option<u64>,
}

/// A skipped request reports a status and holds no state.
#[derive(Debug, PartialEq, Eq)]
pub struct WatermarkDecision {
    pub status: WatermarkAdmission,
    pub session: Option<WatermarkSession>,
}

/// Resolves the request after sampling overrides and before it runs.
/// A legacy switch on an unconfigured engine remains a no-op.
///
/// # Errors
/// An object needs an artifact that understands its parameters. Silently
/// ignoring one would serve unmarked text to a client expecting a payload.
pub fn admit(
    profile: Option<&WatermarkProfile>,
    request: Option<&WatermarkRequest>,
    sampling: &SamplerConfig,
    reasoning: Option<[i64; 2]>,
    prompt: &[i64],
) -> Result<Option<WatermarkDecision>, EngineError> {
    match profile {
        Some(WatermarkProfile::DualKey(config)) => {
            config.admit(request, sampling, reasoning, prompt).map(Some)
        }
        None if matches!(request, Some(WatermarkRequest::Parameters(_))) => {
            Err(unsupported_parameters())
        }
        None => Ok(None),
    }
}

fn unsupported_parameters() -> EngineError {
    EngineError::RequestNotSupported("per-request watermark parameters".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unconfigured_engine_ignores_only_the_deployment_switch() {
        let request = WatermarkRequest::Deployment(true);
        assert_eq!(
            admit(None, Some(&request), &SamplerConfig::default(), None, &[]).unwrap(),
            None
        );
        let request = WatermarkRequest::Parameters(Box::default());
        assert!(matches!(
            admit(None, Some(&request), &SamplerConfig::default(), None, &[]),
            Err(EngineError::RequestNotSupported(_))
        ));
    }
}

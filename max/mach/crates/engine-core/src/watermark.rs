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
//! A watermark is one state, [`STATE`], that the graph keeps for each request.
//! The selected profile builds the row a request starts from, out of its
//! parameters, the deployment's keys and its committed tokens. To the rest of
//! the engine the row is as opaque as any other state's.

pub mod binomial;
pub mod dual_key;

use std::collections::BTreeMap;

use engine_telemetry::timing::WatermarkAdmission;

use crate::{EngineError, Request, SamplerConfig, ready_batch::StateSegment};

/// The request state a watermarked graph keeps.
pub const STATE: &str = "watermark";

/// Deployment settings available before the decoder's profile is known.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WatermarkConfig {
    pub thinking_enabled: bool,
    /// The binomial profile's request defaults.
    pub binomial: binomial::Settings,
}

/// The watermark profile an artifact's `engine_config.watermark` names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Deserialize)]
pub enum WatermarkProfileId {
    #[serde(rename = "binomial")]
    Binomial,
    #[serde(rename = "synthid_dual_key")]
    DualKey,
}

impl WatermarkProfileId {
    /// The name the artifact records and `GetModelInfo` reports.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Binomial => "binomial",
            Self::DualKey => "synthid_dual_key",
        }
    }
}

/// An enabled profile with its deployment defaults and secrets.
#[derive(Clone, Debug)]
pub enum WatermarkProfile {
    Binomial(binomial::Config),
    DualKey(dual_key::Config),
}

impl WatermarkProfile {
    /// The profile `id` with its deployment settings. `dims` are the artifact's,
    /// which give the layout of the state.
    ///
    /// # Errors
    /// A size or a required setting is absent or invalid.
    pub fn load(
        id: WatermarkProfileId,
        dims: &BTreeMap<String, i64>,
        config: WatermarkConfig,
    ) -> Result<Self, String> {
        match id {
            WatermarkProfileId::Binomial => Ok(Self::Binomial(binomial::Config::with_settings(
                binomial::Dims::from_artifact(dims)?,
                config.binomial,
            ))),
            WatermarkProfileId::DualKey => {
                dual_key::Config::from_env(dims, config.thinking_enabled).map(Self::DualKey)
            }
        }
    }

    #[must_use]
    pub fn id(&self) -> WatermarkProfileId {
        match self {
            Self::Binomial(_) => WatermarkProfileId::Binomial,
            Self::DualKey(_) => WatermarkProfileId::DualKey,
        }
    }
}

/// A positive size of the state's layout, which the artifact records as `name`.
fn size(dims: &BTreeMap<String, i64>, name: &str) -> Result<usize, String> {
    (dims.get(name))
        .and_then(|&size| u32::try_from(size).ok())
        .filter(|&size| size > 0)
        .map(|size| size as usize)
        .ok_or_else(|| format!("the watermark needs a positive `{name}` artifact dim"))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WatermarkSession {
    Binomial(binomial::Session),
    DualKey(dual_key::Session),
}

impl WatermarkSession {
    /// The row of [`STATE`] that `request` starts from, as an uninterrupted run
    /// would have left it after its committed tokens. The rest of the row is
    /// zeros.
    #[must_use]
    pub fn start(&self, request: &Request) -> Vec<StateSegment> {
        match self {
            Self::Binomial(session) => session.start(
                &request.prompt_tokens,
                &request.generated_tokens,
                is_greedy(&request.sampling),
            ),
            Self::DualKey(session) => session.start(&request.generated_tokens),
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
        Some(WatermarkProfile::Binomial(config)) => {
            config.admit(request, sampling, reasoning, prompt).map(Some)
        }
        Some(WatermarkProfile::DualKey(config)) => {
            config.admit(request, sampling, reasoning, prompt).map(Some)
        }
        None if matches!(request, Some(WatermarkRequest::Parameters(_))) => {
            Err(unsupported_parameters())
        }
        None => Ok(None),
    }
}

/// A row that decodes greedily is never watermarked.
pub(crate) fn is_greedy(sampling: &SamplerConfig) -> bool {
    sampling.temperature <= 0.0 || sampling.top_k == 1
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

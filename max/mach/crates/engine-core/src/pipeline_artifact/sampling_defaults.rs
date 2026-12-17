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
//! The `sampling_defaults` section: the sampling MAX Serve gives a request
//! that sets none, which `max export` resolves from the checkpoint's
//! `generation_config.json` and MAX's own defaults.

use serde::Deserialize;

use crate::config::SamplerConfig;

/// The sampling a request that sets none gets, as MAX Serve resolves it.
#[derive(Clone, Copy, Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SamplingDefaults {
    /// `0` is greedy.
    pub temperature: f32,
    /// `None` for no top-k limit.
    pub top_k: Option<i64>,
    pub top_p: f32,
    /// `1` is none; the engine's default unless a request overrides it.
    pub repetition_penalty: f32,
    /// The fewest tokens a request generates before an EOS id may end it,
    /// unless the request sets its own. Absent in an artifact exported before
    /// MAX wrote it, which is 0.
    #[serde(default)]
    pub min_new_tokens: u32,
}

impl SamplingDefaults {
    /// The engine's sampler under these defaults: each of `temperature`,
    /// `top_k` and `top_p` that is `Some` overrides its default, a `None`
    /// top-k keeps the engine's own ceiling, and the repetition penalty is the
    /// checkpoint's, which a request can only change by setting one.
    #[must_use]
    pub fn sampler(
        self,
        temperature: Option<f32>,
        top_k: Option<i64>,
        top_p: Option<f32>,
        seed: u64,
    ) -> SamplerConfig {
        SamplerConfig {
            repetition_penalty: self.repetition_penalty,
            temperature: temperature.unwrap_or(self.temperature),
            top_k: top_k
                .or(self.top_k)
                .unwrap_or(SamplerConfig::default().top_k),
            top_p: top_p.unwrap_or(self.top_p),
            min_p: SamplerConfig::default().min_p,
            seed,
            thinking_temperature: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        super::{
            ARTIFACT_FILE, PipelineArtifact,
            test_support::{temp_artifact, write_artifact, write_metadata},
        },
        *,
    };

    fn load(name: &str, sections: &serde_json::Value) -> Result<PipelineArtifact, String> {
        let dir = write_artifact(
            &temp_artifact(name),
            &[("decoder", b"decoder mef")],
            sections,
        );
        let loaded = PipelineArtifact::load(&dir);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
        loaded
    }

    #[test]
    fn the_section_loads_as_written() {
        let artifact = load(
            "sampling-defaults",
            &serde_json::json!({
                "sampling_defaults": {"temperature": 1.0, "top_k": null, "top_p": 0.95, "repetition_penalty": 1.0},
            }),
        )
        .expect("load");
        assert_eq!(
            artifact.sampling_defaults,
            SamplingDefaults {
                temperature: 1.0,
                top_k: None,
                top_p: 0.95,
                repetition_penalty: 1.0,
                min_new_tokens: 0,
            }
        );
        let artifact = load(
            "sampling-defaults-min-tokens",
            &serde_json::json!({
                "sampling_defaults": {
                    "temperature": 1.0, "top_k": null, "top_p": 0.95, "repetition_penalty": 1.0,
                    "min_new_tokens": 4,
                },
            }),
        )
        .expect("load");
        assert_eq!(artifact.sampling_defaults.min_new_tokens, 4);
    }

    #[test]
    fn a_missing_or_malformed_section_is_refused() {
        for section in [
            serde_json::Value::Null,
            serde_json::json!({"temperature": 1.0, "top_k": null, "top_p": 1.0}),
            serde_json::json!({
                "temperature": 1.0, "top_k": null, "top_p": 1.0, "repetition_penalty": 1.0,
                "min_p": 0.1,
            }),
        ] {
            let sections = if section.is_null() {
                serde_json::json!({})
            } else {
                serde_json::json!({"sampling_defaults": section})
            };
            let dir = write_artifact(
                &temp_artifact("bad-sampling-defaults"),
                &[("decoder", b"decoder mef")],
                &sections,
            );
            if section.is_null() {
                // An artifact exported before MAX wrote the section.
                let path = dir.join(ARTIFACT_FILE);
                let mut all: serde_json::Value =
                    serde_json::from_slice(&std::fs::read(&path).expect("read sections"))
                        .expect("parse sections");
                all.as_object_mut()
                    .expect("sections object")
                    .remove("sampling_defaults");
                std::fs::write(&path, all.to_string()).expect("write sections");
                let names = [ARTIFACT_FILE, "decoder/model.mef"].map(String::from);
                write_metadata(&dir, &names);
            }
            let err = PipelineArtifact::load(&dir).expect_err("no usable section");
            std::fs::remove_dir_all(&dir).expect("remove artifact");
            assert!(err.contains("sampling_defaults"), "{err}");
        }
    }

    #[test]
    fn a_set_flag_overrides_its_default() {
        let defaults = SamplingDefaults {
            temperature: 1.0,
            top_k: Some(64),
            top_p: 0.95,
            repetition_penalty: 1.0,
            min_new_tokens: 0,
        };
        assert_eq!(
            defaults.sampler(None, None, None, 7),
            SamplerConfig {
                repetition_penalty: 1.0,
                temperature: 1.0,
                top_k: 64,
                top_p: 0.95,
                min_p: 0.0,
                seed: 7,
                thinking_temperature: None,
            }
        );
        let sampler = defaults.sampler(Some(0.0), Some(8), Some(1.0), 7);
        assert_eq!(
            (sampler.temperature, sampler.top_k, sampler.top_p),
            (0.0, 8, 1.0)
        );
        let unlimited = SamplingDefaults {
            top_k: None,
            ..defaults
        };
        assert_eq!(
            unlimited.sampler(None, None, None, 7).top_k,
            SamplerConfig::default().top_k
        );
    }
}

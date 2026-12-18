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
    /// Whether `max export` wrote `top_k` itself rather than taking it from
    /// a `--top-k` flag or the checkpoint: `true` for the top-k of 1 it wrote
    /// beside a `do_sample: false` checkpoint's temperature of 0, which the
    /// engine then drops. `None` in an artifact exported before MAX wrote it,
    /// whose top-k of 1 beside a temperature of 0 the engine drops as well.
    #[serde(default)]
    pub top_k_synthesized: Option<bool>,
}

impl SamplingDefaults {
    /// The engine's sampler under these defaults: each of `temperature`,
    /// `top_k` and `top_p` that is `Some` overrides its default, a `None`
    /// top-k keeps the engine's own ceiling, and the repetition penalty is the
    /// checkpoint's, which a request can only change by setting one. The
    /// artifact's top-k is dropped when `max export` marks it synthesized, so a
    /// request that sets a temperature does not inherit a greedy top-k of 1. An
    /// artifact without the marker drops a top-k of 1 beside a temperature of
    /// 0, the pair an export before the marker wrote for a greedy checkpoint.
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
                .or(self.artifact_top_k())
                .unwrap_or(SamplerConfig::default().top_k),
            top_p: top_p.unwrap_or(self.top_p),
            min_p: SamplerConfig::default().min_p,
            seed,
            thinking_temperature: None,
        }
    }

    /// The artifact's own top-k, without one `max export` synthesized.
    fn artifact_top_k(self) -> Option<i64> {
        match self.top_k_synthesized {
            Some(true) => None,
            Some(false) => self.top_k,
            // Exported before the marker: a greedy checkpoint's top-k of 1.
            None => self.top_k.filter(|&k| self.temperature > 0.0 || k != 1),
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
    use crate::config::SamplerOverrides;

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
                top_k_synthesized: None,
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
        assert_eq!(artifact.sampling_defaults.top_k_synthesized, None);
        for marker in [false, true] {
            let artifact = load(
                "sampling-defaults-top-k-synthesized",
                &serde_json::json!({
                    "sampling_defaults": {
                        "temperature": 0.0, "top_k": 1, "top_p": 1.0, "repetition_penalty": 1.0,
                        "top_k_synthesized": marker,
                    },
                }),
            )
            .expect("load");
            assert_eq!(artifact.sampling_defaults.top_k_synthesized, Some(marker));
        }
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
            top_k_synthesized: None,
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

    #[test]
    fn a_greedy_artifact_carries_no_top_k_of_its_own() {
        // An export before the marker wrote `do_sample: false` as temperature
        // 0 beside top_k 1.
        let greedy = SamplingDefaults {
            temperature: 0.0,
            top_k: Some(1),
            top_p: 0.95,
            repetition_penalty: 1.0,
            min_new_tokens: 0,
            top_k_synthesized: None,
        };
        let engine = greedy.sampler(None, None, None, 7);
        assert_eq!(engine.temperature, 0.0);
        assert_eq!(engine.top_k, SamplerConfig::default().top_k);
        // The request that sets a temperature then samples, not takes the top token.
        let sampled = SamplerOverrides {
            temperature: Some(1.0),
            top_p: Some(0.95),
            ..SamplerOverrides::default()
        };
        assert_eq!(
            sampled.resolve(&engine).unwrap().top_k,
            SamplerConfig::default().top_k
        );
        // A flag still wins, with or without a temperature of its own.
        assert_eq!(greedy.sampler(None, Some(1), None, 7).top_k, 1);
        assert_eq!(greedy.sampler(Some(0.7), Some(20), None, 7).top_k, 20);
        // A sampling artifact keeps its own top-k.
        let sampling = SamplingDefaults {
            temperature: 0.6,
            ..greedy
        };
        assert_eq!(sampling.sampler(None, None, None, 7).top_k, 1);
    }

    #[test]
    fn a_greedy_artifact_keeps_a_published_top_k_other_than_one() {
        // `do_sample: false` beside a published top_k of 20.
        let greedy = SamplingDefaults {
            temperature: 0.0,
            top_k: Some(20),
            top_p: 0.95,
            repetition_penalty: 1.0,
            min_new_tokens: 0,
            top_k_synthesized: None,
        };
        let engine = greedy.sampler(None, None, None, 7);
        assert_eq!(engine.temperature, 0.0);
        assert_eq!(engine.top_k, 20);
        let sampled = SamplerOverrides {
            temperature: Some(1.0),
            ..SamplerOverrides::default()
        };
        assert_eq!(sampled.resolve(&engine).unwrap().top_k, 20);
    }

    #[test]
    fn only_a_marked_top_k_is_dropped() {
        // `max export --temperature 0 --top-k 1`: the operator's top-k stays.
        let requested = SamplingDefaults {
            temperature: 0.0,
            top_k: Some(1),
            top_p: 1.0,
            repetition_penalty: 1.0,
            min_new_tokens: 0,
            top_k_synthesized: Some(false),
        };
        assert_eq!(requested.sampler(None, None, None, 7).top_k, 1);
        let sampled = SamplerOverrides {
            temperature: Some(0.8),
            ..SamplerOverrides::default()
        };
        let engine = requested.sampler(None, None, None, 7);
        assert_eq!(sampled.resolve(&engine).unwrap().top_k, 1);
        // A top-k the export wrote itself is dropped, whatever its value.
        for top_k in [1, 20] {
            let synthesized = SamplingDefaults {
                top_k: Some(top_k),
                top_k_synthesized: Some(true),
                ..requested
            };
            assert_eq!(
                synthesized.sampler(None, None, None, 7).top_k,
                SamplerConfig::default().top_k
            );
            assert_eq!(synthesized.sampler(None, Some(1), None, 7).top_k, 1);
        }
    }
}

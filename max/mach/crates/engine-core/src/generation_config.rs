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
//! Sampling provenance: what the checkpoint publishes, what the engine will
//! actually do, and where the two disagree.
//!
//! Nothing else in the engine reads `generation_config.json`. The engine's
//! sampler defaults are greedy ([`SamplerConfig::default`]) because a greedy
//! *engine default* is what the fused speculative path requires unless its
//! spec MEF declares stochastic per-row acceptance, while a
//! checkpoint that publishes `do_sample: true` expects sampled decoding. Both
//! are correct in isolation, and their combination is the silent failure: an
//! eval client that sends no per-request sampling gets greedy, produces a
//! perfectly plausible accuracy number, and nothing anywhere says that the
//! number is not comparable to the one published for the checkpoint.
//!
//! This module does not change what the engine samples; `--temperature` and
//! `--top-p` do. It makes the choice legible, so the disagreement is in the
//! run's own log and artefacts rather than discovered afterwards.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::SamplerConfig;

/// The sampling block of a checkpoint's `generation_config.json`.
///
/// Every field is optional: the file is written by the publisher's tooling and
/// carries whatever that tooling set. An absent field is "the checkpoint says
/// nothing", which is different from "the checkpoint agrees".
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
pub struct PublishedSampling {
    pub do_sample: Option<bool>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<i64>,
    /// `eos_token_id` is a scalar in some checkpoints and a list in others;
    /// both normalize to a list here.
    #[serde(default, deserialize_with = "de_id_list")]
    pub eos_token_id: Vec<i64>,
}

fn de_id_list<'de, D>(deserializer: D) -> Result<Vec<i64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum OneOrMany {
        One(i64),
        Many(Vec<i64>),
        Null,
    }
    Ok(match OneOrMany::deserialize(deserializer)? {
        OneOrMany::One(id) => vec![id],
        OneOrMany::Many(ids) => ids,
        OneOrMany::Null => Vec::new(),
    })
}

/// Filename inside the weights directory.
const GENERATION_CONFIG: &str = "generation_config.json";

/// What reading the checkpoint's `generation_config.json` produced.
///
/// Three states rather than two. A checkpoint that publishes nothing and a
/// checkpoint whose published block cannot be read both leave the engine with
/// no baseline, but only the first is a normal state: the second means the
/// provenance record would be wrong rather than missing, which is the failure
/// this module exists to prevent. So the type does not offer that collapse.
#[derive(Clone, Debug, PartialEq)]
pub enum PublishedConfig {
    /// Read and parsed.
    Present(PublishedSampling),
    /// No `generation_config.json`, which several checkpoints legitimately do
    /// not ship.
    Absent,
    /// The file is there and unusable. Carries the reason, for the log.
    Unavailable(String),
}

impl PublishedConfig {
    /// The parsed block, when there is one.
    #[must_use]
    pub fn sampling(&self) -> Option<&PublishedSampling> {
        match self {
            Self::Present(p) => Some(p),
            Self::Absent | Self::Unavailable(_) => None,
        }
    }

    /// Why the file could not be read, for the caller to warn with.
    #[must_use]
    pub fn unavailable_reason(&self) -> Option<&str> {
        match self {
            Self::Unavailable(reason) => Some(reason),
            Self::Present(_) | Self::Absent => None,
        }
    }
}

/// Read `<weights_dir>/generation_config.json`.
///
/// Returns [`PublishedConfig::Unavailable`] instead of an error so the
/// distinction survives into the record. Every caller wants to warn and carry
/// on, and a `Result` here invites exactly the `Err(_) => None` that makes an
/// unreadable file indistinguishable from an absent one.
#[must_use]
pub fn load_published_sampling(weights_dir: &str) -> PublishedConfig {
    let path = Path::new(weights_dir).join(GENERATION_CONFIG);
    let raw = match std::fs::read_to_string(&path) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return PublishedConfig::Absent,
        Err(e) => {
            return PublishedConfig::Unavailable(format!("cannot read {}: {e}", path.display()));
        }
    };
    match serde_json::from_str(&raw) {
        Ok(parsed) => PublishedConfig::Present(parsed),
        Err(e) => PublishedConfig::Unavailable(format!("cannot parse {}: {e}", path.display())),
    }
}

/// The decoding protocol a checkpoint publishes, once `do_sample` is resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PublishedDecoding {
    /// `do_sample: false`: greedy, whatever else the file carries.
    Greedy,
    /// `do_sample: true`.
    Sampled,
    /// No `do_sample` key. The file does not say, and this module will not
    /// infer one from the other fields.
    Unspecified,
}

impl PublishedSampling {
    /// Resolve `do_sample` into the protocol the checkpoint actually publishes.
    ///
    /// `do_sample: false` is greedy even with temperature, `top_p` and `top_k`
    /// still populated underneath it, which checkpoints routinely leave them:
    /// HF's `generate` ignores all three without sampling, and MAX resolves the
    /// same case to temperature 0 / `top_k` 1
    /// (`max/python/max/pipelines/context/sampling_params.py`). Comparing those
    /// dormant fields raw would call an engine sampling at temperature 1
    /// "comparable" to a protocol that is greedy.
    fn decoding(&self) -> PublishedDecoding {
        match self.do_sample {
            Some(true) => PublishedDecoding::Sampled,
            Some(false) => PublishedDecoding::Greedy,
            None => PublishedDecoding::Unspecified,
        }
    }
}

/// Where a sampling parameter's effective value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum SamplingSource {
    /// The checkpoint publishes nothing for this parameter. Says nothing about
    /// where the effective value came from: both binaries build their
    /// `SamplerConfig` from CLI flags, so it is as readily an operator's
    /// `--temperature` as the engine's own default, and nothing reaches this
    /// module that could tell the two apart.
    NotPublished,
    /// The engine's effective value equals what the checkpoint publishes.
    MatchesCheckpoint,
    /// The engine's effective value differs from what the checkpoint
    /// publishes. Legitimate — an eval protocol overrides the published
    /// defaults on purpose — but it must be stated, not inferred.
    DivergesFromCheckpoint,
}

/// One sampling parameter's provenance.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ParameterProvenance {
    /// Effective value, rendered so one struct covers `f32` and `i64`.
    pub effective: String,
    /// What the checkpoint publishes, when it publishes anything.
    pub published: Option<String>,
    pub source: SamplingSource,
}

/// Which of the three read outcomes produced this record.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum PublishedConfigState {
    Present,
    Absent,
    Unavailable,
}

/// Whether this run's numbers can be set beside a number published for the
/// checkpoint.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Comparability {
    /// The engine reproduces the published protocol.
    Comparable,
    /// It does not; `divergences` says how.
    Diverges,
    /// The checkpoint publishes no sampling, so there is no published number to
    /// be comparable to. Not the same as agreement.
    NoBaseline,
    /// A published block exists and could not be read, so comparability cannot
    /// be established either way.
    Unknown,
}

/// The whole record: what will be sampled, against what the checkpoint says.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SamplingProvenance {
    /// What reading `generation_config.json` produced.
    pub published_config: PublishedConfigState,
    /// Why it was unusable, when it was.
    pub published_config_error: Option<String>,
    pub temperature: ParameterProvenance,
    pub top_p: ParameterProvenance,
    pub top_k: ParameterProvenance,
    /// Human-readable divergences, each naming the consequence. An empty list
    /// means only that nothing disagreed, which for an absent or unreadable
    /// published block is vacuous -- read [`Self::comparability`] instead.
    pub divergences: Vec<String>,
}

impl SamplingProvenance {
    /// Whether an eval run under this configuration can be compared with a
    /// number published for the checkpoint without further qualification.
    ///
    /// Three-valued rather than a bool, because "no divergences were recorded"
    /// is not "there was something to diverge from": an absent or unreadable
    /// published block must not read as agreement.
    #[must_use]
    pub fn comparability(&self) -> Comparability {
        match self.published_config {
            PublishedConfigState::Absent => Comparability::NoBaseline,
            PublishedConfigState::Unavailable => Comparability::Unknown,
            PublishedConfigState::Present if self.divergences.is_empty() => {
                Comparability::Comparable
            }
            PublishedConfigState::Present => Comparability::Diverges,
        }
    }

    /// Whether this run may be quoted against a published number with no
    /// qualification. False for every state that is not an established match.
    #[must_use]
    pub fn comparable_to_published(&self) -> bool {
        self.comparability() == Comparability::Comparable
    }
}

/// Render an `f32` the way both sides are written, so `1.0` and `1` compare
/// equal as text and `0.6` does not become `0.60000002`.
fn f32_text(v: f32) -> String {
    format!("{v}")
}

fn provenance<T: PartialEq>(
    effective: &T,
    published: Option<&T>,
    render: impl Fn(&T) -> String,
) -> ParameterProvenance {
    let source = match published {
        None => SamplingSource::NotPublished,
        Some(p) if p == effective => SamplingSource::MatchesCheckpoint,
        Some(_) => SamplingSource::DivergesFromCheckpoint,
    };
    ParameterProvenance {
        effective: render(effective),
        published: published.map(&render),
        source,
    }
}

/// Build the provenance record for `effective` sampling against `published`.
///
/// `registry_eos` is the engine's own EOS set (transcribed by hand into the
/// model registry). It is compared here because `generation_config.json` is the
/// authority for chat stopping, and a registry that dropped an id produces a
/// model that never stops — silently, and only on the chat path.
#[must_use]
pub fn describe_sampling(
    published: &PublishedConfig,
    effective: &SamplerConfig,
    registry_eos: &[i64],
) -> SamplingProvenance {
    let block = published.sampling();
    let decoding = block.map_or(PublishedDecoding::Unspecified, PublishedSampling::decoding);
    // Under a greedy published protocol the remaining knobs never reach the
    // output, so the record compares against greedy itself rather than against
    // the dormant values the file still carries.
    let (pub_temperature, pub_top_p, pub_top_k) = match decoding {
        PublishedDecoding::Greedy => (Some(0.0_f32), None, None),
        PublishedDecoding::Sampled | PublishedDecoding::Unspecified => (
            block.and_then(|p| p.temperature),
            block.and_then(|p| p.top_p),
            block.and_then(|p| p.top_k),
        ),
    };

    let temperature = provenance(&effective.temperature, pub_temperature.as_ref(), |v| {
        f32_text(*v)
    });
    let top_p = provenance(&effective.top_p, pub_top_p.as_ref(), |v| f32_text(*v));
    let top_k = provenance(&effective.top_k, pub_top_k.as_ref(), ToString::to_string);

    let engine_is_greedy = effective.temperature == 0.0;
    let mut divergences = Vec::new();
    if let Some(published) = block {
        // The greedy-versus-sampled split is called out separately from the
        // per-parameter diff because it is the one that changes the meaning of
        // an eval number rather than merely its value. Greedy on both sides is
        // a match whatever top_p and top_k say, since neither reaches the
        // output; a per-parameter diff there would be a false alarm.
        match (decoding, engine_is_greedy) {
            (PublishedDecoding::Sampled, true) => divergences.push(format!(
                "the checkpoint publishes sampled decoding (do_sample true, temperature {}, \
                 top_p {}, top_k {}) but the engine default is greedy (temperature 0), so a \
                 run that sends no per-request sampling is not comparable to any number \
                 published for this checkpoint",
                published.temperature.map_or("unset".to_owned(), f32_text),
                published.top_p.map_or("unset".to_owned(), f32_text),
                published
                    .top_k
                    .map_or("unset".to_owned(), |v| v.to_string()),
            )),
            (PublishedDecoding::Greedy, false) => divergences.push(format!(
                "the checkpoint publishes greedy decoding (do_sample false, which leaves its \
                 temperature {}, top_p {}, top_k {} inert) but the engine samples at \
                 temperature {}, so this run is not comparable to any number published for \
                 this checkpoint",
                published.temperature.map_or("unset".to_owned(), f32_text),
                published.top_p.map_or("unset".to_owned(), f32_text),
                published
                    .top_k
                    .map_or("unset".to_owned(), |v| v.to_string()),
                f32_text(effective.temperature),
            )),
            (PublishedDecoding::Greedy, true) => {}
            (PublishedDecoding::Sampled | PublishedDecoding::Unspecified, _) => {
                for (name, p) in [
                    ("temperature", &temperature),
                    ("top_p", &top_p),
                    ("top_k", &top_k),
                ] {
                    if p.source == SamplingSource::DivergesFromCheckpoint {
                        divergences.push(format!(
                            "{name} is {} but the checkpoint publishes {}",
                            p.effective,
                            p.published.as_deref().unwrap_or("nothing"),
                        ));
                    }
                }
            }
        }

        if !published.eos_token_id.is_empty() {
            let mut want = published.eos_token_id.clone();
            want.sort_unstable();
            want.dedup();
            let mut have = registry_eos.to_vec();
            have.sort_unstable();
            have.dedup();
            if want != have {
                divergences.push(format!(
                    "the engine stops on {have:?} but generation_config.json publishes \
                     {want:?}; an id only the checkpoint names is an end-of-turn the \
                     engine will generate and stream instead of stopping on"
                ));
            }
        }
    }

    SamplingProvenance {
        published_config: match published {
            PublishedConfig::Present(_) => PublishedConfigState::Present,
            PublishedConfig::Absent => PublishedConfigState::Absent,
            PublishedConfig::Unavailable(_) => PublishedConfigState::Unavailable,
        },
        published_config_error: published.unavailable_reason().map(ToOwned::to_owned),
        temperature,
        top_p,
        top_k,
        divergences,
    }
}

/// What speculative decoding requires of the sampling configuration, as a
/// sentence to log next to the provenance.
///
/// A sampled row rides the fused spec graph only on a spec MEF whose
/// `--input-spec` sidecar declares stochastic per-row acceptance; on any
/// other, startup refuses a sampled engine default and admission refuses a
/// sampled request. A checkpoint that publishes sampled decoding invites both,
/// so a boot whose graph serves no sampled rows (`spec_refuses_sampled`) says
/// so: that is cheaper than finding the refusals in an eval.
#[must_use]
pub fn spec_sampling_note(
    spec_refuses_sampled: bool,
    published: &PublishedConfig,
) -> Option<String> {
    if !spec_refuses_sampled {
        return None;
    }
    let block = published.sampling()?;
    // A populated temperature under `do_sample: false` is inert, so it must not
    // raise the note either.
    let published_nongreedy = match block.decoding() {
        PublishedDecoding::Sampled => true,
        PublishedDecoding::Greedy => false,
        PublishedDecoding::Unspecified => block.temperature.is_some_and(|t| t > 0.0),
    };
    if !published_nongreedy {
        return None;
    }
    Some(
        "this checkpoint publishes sampled decoding, but the spec MEF serves no sampled \
         rows: startup refuses a sampled engine default and admission refuses a sampled \
         request. A stochastic export that declares per_row_sampling_acceptance serves them"
            .to_owned(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// This checkpoint's published sampling, from
    /// `RadixArk/Qwen3.8-Flash-Next-NVFP4/generation_config.json`.
    fn qwen38_flash() -> PublishedSampling {
        serde_json::from_str(
            r#"{
                "bos_token_id": 248044,
                "do_sample": true,
                "eos_token_id": [248046, 248044],
                "pad_token_id": 248044,
                "temperature": 1.0,
                "top_k": 20,
                "top_p": 0.95
            }"#,
        )
        .expect("parses")
    }

    #[test]
    fn the_published_block_parses_with_the_unmodelled_fields_ignored() {
        let p = qwen38_flash();
        assert_eq!(p.do_sample, Some(true));
        assert_eq!(p.temperature, Some(1.0));
        assert_eq!(p.top_p, Some(0.95));
        assert_eq!(p.top_k, Some(20));
        assert_eq!(p.eos_token_id, vec![248_046, 248_044]);
    }

    #[test]
    fn a_scalar_eos_normalizes_to_a_list() {
        let p: PublishedSampling =
            serde_json::from_str(r#"{"eos_token_id": 248044}"#).expect("parses");
        assert_eq!(p.eos_token_id, vec![248_044]);
    }

    #[test]
    fn a_checkpoint_with_no_generation_config_reads_as_absent() {
        let dir =
            std::env::temp_dir().join(format!("engine-core-gencfg-absent-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        assert_eq!(
            load_published_sampling(&dir.to_string_lossy()),
            PublishedConfig::Absent
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A `generation_config.json` that exists and does not parse is its own
    /// state. Folding it into `Absent` is what lets a run whose provenance
    /// could not be read be reported as comparable to a published number.
    #[test]
    fn a_malformed_generation_config_is_unavailable_not_absent() {
        let dir =
            std::env::temp_dir().join(format!("engine-core-gencfg-bad-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        std::fs::write(dir.join(GENERATION_CONFIG), b"{ not json").expect("write");

        let published = load_published_sampling(&dir.to_string_lossy());
        let reason = published
            .unavailable_reason()
            .expect("a file that does not parse is unavailable");
        assert!(reason.contains("cannot parse"), "{reason}");

        let record = describe_sampling(&published, &SamplerConfig::default(), &[248_044]);
        assert_eq!(record.published_config, PublishedConfigState::Unavailable);
        assert_eq!(record.comparability(), Comparability::Unknown);
        assert!(
            !record.comparable_to_published(),
            "unknown provenance is not comparability",
        );
        assert!(record.published_config_error.is_some());

        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The silent path the audit names: engine defaults against a checkpoint
    /// that publishes sampled decoding.
    #[test]
    fn greedy_defaults_against_a_sampled_checkpoint_are_reported_as_incomparable() {
        let published = qwen38_flash();
        let record = describe_sampling(
            &PublishedConfig::Present(published),
            &SamplerConfig::default(),
            &[248_046, 248_044],
        );
        assert!(!record.comparable_to_published());
        let joined = record.divergences.join(" | ");
        assert!(joined.contains("do_sample true"), "{joined}");
        assert!(joined.contains("not comparable"), "{joined}");
        // The per-parameter records still say which way each one moved.
        assert_eq!(
            record.temperature.source,
            SamplingSource::DivergesFromCheckpoint
        );
        assert_eq!(record.top_k.source, SamplingSource::DivergesFromCheckpoint);
    }

    #[test]
    fn the_published_protocol_reproduced_exactly_is_reported_as_comparable() {
        let published = qwen38_flash();
        let effective = SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            thinking_temperature: None,
        };
        let record = describe_sampling(
            &PublishedConfig::Present(published),
            &effective,
            &[248_044, 248_046],
        );
        assert!(record.comparable_to_published(), "{:?}", record.divergences);
        assert_eq!(record.temperature.source, SamplingSource::MatchesCheckpoint);
        assert_eq!(record.top_p.source, SamplingSource::MatchesCheckpoint);
        assert_eq!(record.top_k.source, SamplingSource::MatchesCheckpoint);
    }

    /// GSM8K's published protocol is t0.6, which the checkpoint's own defaults
    /// do not describe. That is a legitimate override and must still be stated.
    #[test]
    fn an_eval_protocol_that_overrides_the_published_defaults_names_each_parameter() {
        let published = qwen38_flash();
        let effective = SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.6,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            thinking_temperature: None,
        };
        let record = describe_sampling(
            &PublishedConfig::Present(published),
            &effective,
            &[248_044, 248_046],
        );
        assert_eq!(record.divergences.len(), 1, "{:?}", record.divergences);
        assert!(record.divergences[0].contains("temperature is 0.6"));
        assert!(record.divergences[0].contains("publishes 1"));
    }

    /// No published block is no baseline, which is not agreement: an empty
    /// divergence list here means only that nothing was compared.
    #[test]
    fn no_published_config_is_reported_as_having_no_baseline() {
        let record = describe_sampling(
            &PublishedConfig::Absent,
            &SamplerConfig::default(),
            &[248_044],
        );
        assert_eq!(record.published_config, PublishedConfigState::Absent);
        assert_eq!(record.comparability(), Comparability::NoBaseline);
        assert!(!record.comparable_to_published());
        assert_eq!(record.temperature.source, SamplingSource::NotPublished);
    }

    /// `NotPublished` is a statement about the checkpoint, not about where the
    /// effective value came from: an operator's `--temperature` reaches this
    /// module indistinguishable from the engine's own default.
    #[test]
    fn an_operator_override_against_an_unpublished_parameter_is_not_called_a_default() {
        let effective = SamplerConfig {
            temperature: 0.7,
            ..SamplerConfig::default()
        };
        let record = describe_sampling(&PublishedConfig::Absent, &effective, &[248_044]);
        assert_eq!(record.temperature.source, SamplingSource::NotPublished);
        assert_eq!(record.temperature.effective, "0.7");
        assert!(record.temperature.published.is_none());
    }

    /// `do_sample: false` is greedy however populated the other fields are, so
    /// an engine that samples at exactly those values is NOT reproducing the
    /// published protocol. Matching the dormant numbers is what made this read
    /// as comparable.
    #[test]
    fn a_do_sample_false_checkpoint_is_greedy_however_populated_its_other_fields() {
        let published: PublishedSampling = serde_json::from_str(
            r#"{"do_sample": false, "temperature": 1.0, "top_p": 0.95, "top_k": 20}"#,
        )
        .expect("parses");
        let effective = SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            thinking_temperature: None,
        };
        let record =
            describe_sampling(&PublishedConfig::Present(published), &effective, &[248_044]);
        assert_eq!(record.comparability(), Comparability::Diverges);
        let joined = record.divergences.join(" | ");
        assert!(joined.contains("do_sample false"), "{joined}");
        assert!(joined.contains("inert"), "{joined}");
        assert!(joined.contains("samples at temperature 1"), "{joined}");
    }

    /// The other half of the same rule: greedy on both sides is a match, and
    /// the engine's own `top_k` / `top_p` must not be diffed against the dormant
    /// published ones to manufacture a divergence.
    #[test]
    fn greedy_defaults_against_a_do_sample_false_checkpoint_are_comparable() {
        let published: PublishedSampling = serde_json::from_str(
            r#"{"do_sample": false, "temperature": 1.0, "top_p": 0.95, "top_k": 20}"#,
        )
        .expect("parses");
        let record = describe_sampling(
            &PublishedConfig::Present(published),
            &SamplerConfig::default(),
            &[248_044],
        );
        assert_eq!(
            record.comparability(),
            Comparability::Comparable,
            "{:?}",
            record.divergences,
        );
        assert_eq!(record.temperature.source, SamplingSource::MatchesCheckpoint);
        assert_eq!(record.top_k.source, SamplingSource::NotPublished);
    }

    /// The registry's EOS set is hand-transcribed; a dropped id is a model that
    /// never stops on the chat path.
    #[test]
    fn an_eos_set_that_drops_a_published_id_is_reported() {
        let published = qwen38_flash();
        let effective = SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            thinking_temperature: None,
        };
        let record =
            describe_sampling(&PublishedConfig::Present(published), &effective, &[248_044]);
        let joined = record.divergences.join(" | ");
        assert!(joined.contains("248046"), "{joined}");
        assert!(joined.contains("instead of stopping"), "{joined}");
    }

    #[test]
    fn eos_order_and_duplicates_do_not_count_as_divergence() {
        let published = qwen38_flash();
        let effective = SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.0,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.0,
            seed: 0,
            thinking_temperature: None,
        };
        let record = describe_sampling(
            &PublishedConfig::Present(published),
            &effective,
            &[248_046, 248_044, 248_046],
        );
        assert!(record.comparable_to_published(), "{:?}", record.divergences);
    }

    #[test]
    fn the_spec_note_fires_only_for_a_sampled_checkpoint_on_a_graph_without_sampled_rows() {
        let published = PublishedConfig::Present(qwen38_flash());
        assert!(spec_sampling_note(false, &published).is_none());
        assert!(spec_sampling_note(true, &PublishedConfig::Absent).is_none());
        // A temperature left populated under `do_sample: false` is inert, so it
        // must not raise the note either.
        let greedy = PublishedConfig::Present(
            serde_json::from_str(r#"{"do_sample": false, "temperature": 1.0}"#).expect("parses"),
        );
        assert!(spec_sampling_note(true, &greedy).is_none());
        let note = spec_sampling_note(true, &published).expect("note");
        assert!(note.contains("per_row_sampling_acceptance"), "{note}");
        assert!(note.contains("refuses a sampled request"), "{note}");
    }
}

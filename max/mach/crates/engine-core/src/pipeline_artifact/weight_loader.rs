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
//! The artifact's `weight_loader` section: for each graph role, the entries
//! that name its weights. An entry is a checkpoint, by role (`target` or
//! `draft`), and a weight transform: an ordered list of rules that maps that
//! checkpoint's weights onto the weights the graph declares. The graph binds
//! the names it declares and skips the rest. These are MAX's `WeightNaming`,
//! `WeightEntry` and `WeightTransform`
//! (`max/python/max/pipelines/lib/weight_transform.py`), applied with the same
//! semantics, so a load needs no hand-written map.
//!
//! Each checkpoint weight goes through the rules in order, and each rule sees
//! the name the rules before it produced:
//!
//! - `WeightRenaming` replaces every match of its pattern, as Python's
//!   `re.sub` does.
//! - `Ignore` drops a weight whose name matches, ending its rules.
//! - `Bitcast` relabels a matching weight stored as `src` as `dst`. The bytes
//!   do not change.
//!
//! A weight no rule touches keeps its name. Patterns use the regex syntax
//! Python's `re` shares with the `regex` crate (MAX refuses look-around and
//! back-references when it builds the transform). Replacements keep Python's
//! group syntax, `\1` and `\g<name>`, and are translated here.

use std::collections::BTreeMap;

use regex::Regex;
use serde::Deserialize;

use super::GraphRole;
use crate::dtype::{canonical_dtype, dtype_bits};

/// What a [`WeightTransform`] makes of one checkpoint weight.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Adapted<'a> {
    /// The weight binds under `name`. `dtype` is its safetensors spelling
    /// after a `Bitcast`, or `None` when no bitcast relabeled it.
    Weight {
        name: String,
        dtype: Option<&'static str>,
    },
    /// An `Ignore` rule dropped the weight, for `reason`.
    Ignored { reason: &'a str },
}

/// Maps a checkpoint's weights onto the names and dtypes a graph loads.
///
/// Deserializes from the form `WeightTransform.__serialize__` writes.
#[derive(Clone, Debug)]
pub struct WeightTransform {
    rules: Vec<WeightRule>,
}

/// A checkpoint, by its role in the pipeline. The artifact names checkpoints
/// by role, so the engine supplies each: the target from `--weights`, the
/// draft from `--spec-model-path`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CheckpointRole {
    /// The pipeline's model.
    Target,
    /// The speculative-decoding draft model's own checkpoint.
    Draft,
}

impl CheckpointRole {
    /// The role's name in `artifact.json`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Draft => "draft",
        }
    }
}

/// Names one checkpoint's weights in a graph.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightEntry {
    pub checkpoint: CheckpointRole,
    pub transform: WeightTransform,
}

/// The artifact's `weight_loader` section: each graph role's entries. Empty
/// when the export names no graph's weights. A decoder cut into pipeline
/// stages can name a role's weights per stage instead, as stages that name
/// their layers from zero do.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightNaming {
    graphs: BTreeMap<String, Vec<WeightEntry>>,
    /// Each stage's own entries for a role, in stage order, or `None` for a
    /// stage that does not run the role.
    stage_graphs: BTreeMap<String, Vec<Option<Vec<WeightEntry>>>>,
}

impl WeightNaming {
    /// Whether the artifact names no graph's weights.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty() && self.stage_graphs.is_empty()
    }

    /// The roles of the graphs whose weights the artifact names.
    pub fn roles(&self) -> impl Iterator<Item = &str> {
        (self.graphs.keys())
            .chain(self.stage_graphs.keys())
            .map(String::as_str)
    }

    /// The transform that names `checkpoint`'s weights in the `graph` graph,
    /// or `None` when the artifact names none.
    #[must_use]
    pub fn transform(
        &self,
        graph: GraphRole,
        checkpoint: CheckpointRole,
    ) -> Option<&WeightTransform> {
        find(self.graphs.get(graph.as_str())?, checkpoint)
    }

    /// The transform that names `checkpoint`'s weights in pipeline stage
    /// `stage`'s `graph` graph: the stage's own when the artifact names the
    /// role per stage, else the role's. `None` when the artifact names none.
    #[must_use]
    pub fn stage_transform(
        &self,
        graph: GraphRole,
        stage: usize,
        checkpoint: CheckpointRole,
    ) -> Option<&WeightTransform> {
        match self.stage_graphs.get(graph.as_str()) {
            Some(stages) => find(stages.get(stage)?.as_ref()?, checkpoint),
            None => self.transform(graph, checkpoint),
        }
    }
}

fn find(entries: &[WeightEntry], checkpoint: CheckpointRole) -> Option<&WeightTransform> {
    (entries.iter())
        .find(|entry| entry.checkpoint == checkpoint)
        .map(|entry| &entry.transform)
}

/// One compiled rule. The variants are MAX's rule classes.
#[derive(Clone, Debug)]
enum WeightRule {
    WeightRenaming {
        regex: Regex,
        /// As serialized, in Python syntax.
        replacement: String,
        /// The same replacement in the `regex` crate's syntax.
        expansion: String,
    },
    Bitcast {
        regex: Regex,
        src: &'static str,
        dst: &'static str,
    },
    Ignore {
        regex: Regex,
        reason: String,
    },
}

impl WeightRule {
    /// The rule's class and fields, as serialized.
    fn record(&self) -> (&'static str, &str, &str, &str) {
        match self {
            Self::WeightRenaming {
                regex, replacement, ..
            } => ("WeightRenaming", regex.as_str(), replacement, ""),
            Self::Bitcast { regex, src, dst } => ("Bitcast", regex.as_str(), src, dst),
            Self::Ignore { regex, reason } => ("Ignore", regex.as_str(), reason, ""),
        }
    }
}

impl WeightTransform {
    /// The number of rules.
    #[must_use]
    pub fn len(&self) -> usize {
        self.rules.len()
    }

    /// Whether the transform has no rules, so every weight keeps its name.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.rules.is_empty()
    }

    /// Adapts the checkpoint weight named `name` and stored as `dtype`, in
    /// either the safetensors or MAX spelling.
    #[must_use]
    pub fn adapt(&self, name: &str, dtype: &str) -> Adapted<'_> {
        let mut name = name.to_owned();
        let mut relabeled: Option<&'static str> = None;
        for rule in &self.rules {
            match rule {
                WeightRule::WeightRenaming {
                    regex, expansion, ..
                } => {
                    if let std::borrow::Cow::Owned(renamed) =
                        regex.replace_all(&name, expansion.as_str())
                    {
                        name = renamed;
                    }
                }
                WeightRule::Ignore { regex, reason } => {
                    if regex.is_match(&name) {
                        return Adapted::Ignored { reason };
                    }
                }
                WeightRule::Bitcast { regex, src, dst } => {
                    let stored = relabeled.or_else(|| canonical_dtype(dtype));
                    if stored == Some(*src) && regex.is_match(&name) {
                        relabeled = Some(*dst);
                    }
                }
            }
        }
        Adapted::Weight {
            name,
            dtype: relabeled,
        }
    }
}

/// Two transforms are equal when they were built from the same rules.
impl PartialEq for WeightTransform {
    fn eq(&self, other: &Self) -> bool {
        self.rules
            .iter()
            .map(WeightRule::record)
            .eq(other.rules.iter().map(WeightRule::record))
    }
}

impl Eq for WeightTransform {}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedTransform {
    rules: Vec<SerializedRule>,
}

#[derive(Deserialize)]
#[serde(tag = "rule", deny_unknown_fields)]
enum SerializedRule {
    WeightRenaming {
        pattern: String,
        replacement: String,
    },
    Bitcast {
        pattern: String,
        src: String,
        dst: String,
    },
    Ignore {
        pattern: String,
        reason: String,
    },
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SerializedEntry {
    checkpoint: CheckpointRole,
    rules: Vec<SerializedRule>,
}

impl WeightTransform {
    fn from_serialized(rules: Vec<SerializedRule>) -> Result<Self, String> {
        let rules = rules.into_iter().map(compile).collect::<Result<_, _>>()?;
        Ok(Self { rules })
    }
}

impl<'de> Deserialize<'de> for WeightTransform {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let serialized = SerializedTransform::deserialize(deserializer)?;
        Self::from_serialized(serialized.rules).map_err(serde::de::Error::custom)
    }
}

/// Reads a role's list of entries, or its list of each stage's entries or
/// `null`, and refuses a graph with two entries for one checkpoint: each load
/// applies one transform to its checkpoint.
impl<'de> Deserialize<'de> for WeightNaming {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let serialized = BTreeMap::<String, Vec<serde_json::Value>>::deserialize(deserializer)?;
        let mut naming = Self::default();
        for (role, items) in serialized {
            if items.iter().all(serde_json::Value::is_object) {
                let entries = entries(&role, items).map_err(serde::de::Error::custom)?;
                naming.graphs.insert(role, entries);
            } else if (items.iter()).all(|item| item.is_null() || item.is_array()) {
                let mut stages = Vec::with_capacity(items.len());
                for (stage, item) in items.into_iter().enumerate() {
                    stages.push(match item {
                        serde_json::Value::Array(items) => Some(
                            entries(&format!("{role}[{stage}]"), items)
                                .map_err(serde::de::Error::custom)?,
                        ),
                        _ => None,
                    });
                }
                naming.stage_graphs.insert(role, stages);
            } else {
                return Err(serde::de::Error::custom(format!(
                    "graph {role:?} must be a list of entries, or a list with each stage's \
                     entries or null"
                )));
            }
        }
        Ok(naming)
    }
}

fn entries(graph: &str, items: Vec<serde_json::Value>) -> Result<Vec<WeightEntry>, String> {
    let mut named: Vec<WeightEntry> = Vec::with_capacity(items.len());
    for item in items {
        let entry: SerializedEntry =
            serde_json::from_value(item).map_err(|e| format!("graph {graph:?}: {e}"))?;
        if named.iter().any(|e| e.checkpoint == entry.checkpoint) {
            return Err(format!(
                "graph {graph:?} has two entries for the {} checkpoint; the engine applies one \
                 per checkpoint",
                entry.checkpoint.as_str()
            ));
        }
        named.push(WeightEntry {
            checkpoint: entry.checkpoint,
            transform: WeightTransform::from_serialized(entry.rules)?,
        });
    }
    Ok(named)
}

fn compile(rule: SerializedRule) -> Result<WeightRule, String> {
    let regex = |pattern: &str| {
        Regex::new(pattern).map_err(|e| format!("weight transform pattern {pattern:?}: {e}"))
    };
    Ok(match rule {
        SerializedRule::WeightRenaming {
            pattern,
            replacement,
        } => {
            let regex = regex(&pattern)?;
            let expansion = rust_expansion(&regex, &replacement)?;
            WeightRule::WeightRenaming {
                regex,
                replacement,
                expansion,
            }
        }
        SerializedRule::Bitcast { pattern, src, dst } => {
            let known = |dtype: &str| {
                canonical_dtype(dtype)
                    .ok_or_else(|| format!("Bitcast {pattern:?}: unknown dtype {dtype:?}"))
            };
            let (src, dst) = (known(&src)?, known(&dst)?);
            if dtype_bits(src) != dtype_bits(dst) {
                return Err(format!(
                    "Bitcast {pattern:?}: {src} and {dst} differ in width"
                ));
            }
            WeightRule::Bitcast {
                regex: regex(&pattern)?,
                src,
                dst,
            }
        }
        SerializedRule::Ignore { pattern, reason } => {
            if reason.is_empty() {
                return Err(format!("Ignore {pattern:?} needs a reason"));
            }
            WeightRule::Ignore {
                regex: regex(&pattern)?,
                reason,
            }
        }
    })
}

/// Translates a Python `re.sub` replacement into the `regex` crate's syntax:
/// `\N` and `\g<N>` or `\g<name>` become `${N}` or `${name}`, `\\` is a
/// backslash, and a `$`, plain text in Python, is escaped. Python's other
/// escapes (`\n`, `\t`, ...) have no place in a weight name and are refused,
/// as is a group the pattern does not define.
fn rust_expansion(regex: &Regex, replacement: &str) -> Result<String, String> {
    let defined = |group: &str| match group.parse::<usize>() {
        Ok(index) => index < regex.captures_len(),
        Err(_) => regex.capture_names().flatten().any(|name| name == group),
    };
    let mut out = String::with_capacity(replacement.len());
    let mut chars = replacement.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '$' {
            out.push_str("$$");
            continue;
        }
        if c != '\\' {
            out.push(c);
            continue;
        }
        let group = match chars.next() {
            Some('\\') => {
                out.push('\\');
                continue;
            }
            Some('g') if chars.next_if_eq(&'<').is_some() => {
                let mut group = String::new();
                loop {
                    match chars.next() {
                        Some('>') => break group,
                        Some(c) => group.push(c),
                        None => {
                            return Err(format!("replacement {replacement:?}: unterminated \\g<"));
                        }
                    }
                }
            }
            // Python reads up to two digits, so `\10` is group 10.
            Some(first @ '1'..='9') => {
                let mut group = first.to_string();
                if let Some(second) = chars.next_if(char::is_ascii_digit) {
                    group.push(second);
                }
                group
            }
            other => {
                return Err(format!(
                    "replacement {replacement:?}: escape \\{} is not supported",
                    other.map_or_else(String::new, String::from)
                ));
            }
        };
        if !defined(&group) {
            return Err(format!(
                "replacement {replacement:?} refers to group {group:?}, which its pattern \
                 does not define"
            ));
        }
        out.push_str("${");
        out.push_str(&group);
        out.push('}');
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_role_named_per_stage_takes_each_stages_entries() {
        let naming: WeightNaming = serde_json::from_str(
            r#"{
            "decoder": [
                [{"checkpoint": "target", "rules": [
                    {"rule": "WeightRenaming", "pattern": "^layers\\.4\\.", "replacement": "layers.0."}
                ]}],
                null
            ],
            "sampler": [{"checkpoint": "target", "rules": []}]
        }"#,
        )
        .expect("per-stage naming parses");
        let renamed =
            |transform: Option<&WeightTransform>| match transform?.adapt("layers.4.w", "BF16") {
                Adapted::Weight { name, .. } => Some(name),
                Adapted::Ignored { .. } => None,
            };
        assert_eq!(
            renamed(naming.stage_transform(GraphRole::Decoder, 0, CheckpointRole::Target)),
            Some("layers.0.w".to_owned())
        );
        assert_eq!(
            naming.stage_transform(GraphRole::Decoder, 1, CheckpointRole::Target),
            None
        );
        assert_eq!(
            naming.transform(GraphRole::Decoder, CheckpointRole::Target),
            None
        );
        assert_eq!(
            renamed(naming.stage_transform(GraphRole::Sampler, 1, CheckpointRole::Target)),
            Some("layers.4.w".to_owned())
        );
        assert_eq!(naming.roles().collect::<Vec<_>>(), ["sampler", "decoder"]);
    }

    #[test]
    fn a_role_mixing_entries_and_stages_is_refused() {
        let err = serde_json::from_str::<WeightNaming>(
            r#"{"decoder": [{"checkpoint": "target", "rules": []}, null]}"#,
        )
        .expect_err("a mixed list must refuse");
        assert!(
            err.to_string().contains("each stage's entries or null"),
            "{err}"
        );
    }

    fn transform(json: &str) -> Result<WeightTransform, serde_json::Error> {
        serde_json::from_str(json)
    }

    fn weight(name: &str, dtype: Option<&'static str>) -> Adapted<'static> {
        Adapted::Weight {
            name: name.to_owned(),
            dtype,
        }
    }

    #[test]
    fn renames_apply_in_order_to_every_match() {
        let a = transform(
            r#"{"rules": [
                {"rule": "WeightRenaming", "pattern": "^model\\.", "replacement": ""},
                {"rule": "WeightRenaming", "pattern": "w", "replacement": "proj"},
                {"rule": "WeightRenaming", "pattern": "^layers\\.(\\d+)\\.",
                 "replacement": "blocks.\\1."}
            ]}"#,
        )
        .unwrap();
        assert_eq!(
            a.adapt("model.layers.0.w.w", "BF16"),
            weight("blocks.0.proj.proj", None)
        );
        assert_eq!(a.adapt("norm", "BF16"), weight("norm", None));
    }

    #[test]
    fn replacements_keep_python_semantics() {
        let a = transform(
            r#"{"rules": [
                {"rule": "WeightRenaming", "pattern": "^(?P<head>\\w+)\\.x$",
                 "replacement": "$\\g<head>\\\\\\g<1>"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(a.adapt("a.x", "F32"), weight("$a\\a", None));
    }

    #[test]
    fn ignore_stops_the_rules() {
        let a = transform(
            r#"{"rules": [
                {"rule": "Ignore", "pattern": "_scale$", "reason": "unused"},
                {"rule": "WeightRenaming", "pattern": "^", "replacement": "never."}
            ]}"#,
        )
        .unwrap();
        assert_eq!(
            a.adapt("attn.k_scale", "F32"),
            Adapted::Ignored { reason: "unused" }
        );
        assert_eq!(
            a.adapt("attn.weight", "F32"),
            weight("never.attn.weight", None)
        );
    }

    #[test]
    fn bitcast_relabels_only_weights_stored_as_src() {
        let a = transform(
            r#"{"rules": [{"rule": "Bitcast", "pattern": "\\.weight_scale$",
                           "src": "uint8", "dst": "float8_e8m0fnu"}]}"#,
        )
        .unwrap();
        assert_eq!(
            a.adapt("mx.weight_scale", "U8"),
            weight("mx.weight_scale", Some("F8_E8M0"))
        );
        assert_eq!(
            a.adapt("nvfp4.weight_scale", "F8_E4M3"),
            weight("nvfp4.weight_scale", None)
        );
    }

    #[test]
    fn malformed_rules_are_refused() {
        for (json, error) in [
            (
                r#"{"rules": [{"rule": "Ignore", "pattern": "^(?!model\\.)", "reason": "r"}]}"#,
                "look-around",
            ),
            (
                r#"{"rules": [{"rule": "Split", "pattern": "x"}]}"#,
                "unknown variant",
            ),
            (
                r#"{"rules": [{"rule": "Ignore", "pattern": "x"}]}"#,
                "missing field",
            ),
            (
                r#"{"rules": [{"rule": "Ignore", "pattern": "x", "reason": "r", "n": "1"}]}"#,
                "unknown field",
            ),
            (
                r#"{"rules": [{"rule": "Ignore", "pattern": "x", "reason": ""}]}"#,
                "needs a reason",
            ),
            (
                r#"{"rules": [{"rule": "Bitcast", "pattern": "x", "src": "u9", "dst": "U8"}]}"#,
                "unknown dtype",
            ),
            (
                r#"{"rules": [{"rule": "Bitcast", "pattern": "x", "src": "uint8",
                               "dst": "bfloat16"}]}"#,
                "differ in width",
            ),
            (
                r#"{"rules": [{"rule": "WeightRenaming", "pattern": "x", "replacement": "\\1"}]}"#,
                "does not define",
            ),
            (
                r#"{"rules": [{"rule": "WeightRenaming", "pattern": "x", "replacement": "\\n"}]}"#,
                "not supported",
            ),
        ] {
            let err = transform(json).unwrap_err().to_string();
            assert!(err.contains(error), "{json}: {err}");
        }
    }

    #[test]
    fn a_scoped_infix_strips_only_under_its_prefix() {
        // DiffusionGemma's `.linear.` strip, which must reach a `linear`
        // directly after the vision prefix and one nested deeper, while a
        // text FQN containing `.linear.` keeps its name.
        let a = transform(
            r#"{"rules": [
                {"rule": "WeightRenaming",
                 "pattern": "^(model\\.encoder\\.(?:embed_vision|vision_tower))\\.((?:[^.]+\\.)*?)linear\\.",
                 "replacement": "\\1.\\2"},
                {"rule": "WeightRenaming", "pattern": "^model\\.encoder\\.vision_tower\\.", "replacement": ""},
                {"rule": "WeightRenaming", "pattern": "^model\\.encoder\\.embed_vision", "replacement": "embed_vision"}
            ]}"#,
        )
        .unwrap();
        assert_eq!(
            a.adapt("model.encoder.embed_vision.linear.weight", "BF16"),
            weight("embed_vision.weight", None)
        );
        assert_eq!(
            a.adapt(
                "model.encoder.vision_tower.patch_embed.linear.proj.weight",
                "BF16"
            ),
            weight("patch_embed.proj.weight", None)
        );
        assert_eq!(
            a.adapt("model.decoder.layers.0.linear.weight", "BF16"),
            weight("model.decoder.layers.0.linear.weight", None)
        );
    }
}

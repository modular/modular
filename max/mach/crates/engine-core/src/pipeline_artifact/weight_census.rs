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
//! The artifact's `weight_census` section: every tensor of each checkpoint
//! the export built on, by name, with its dtype and shape as the checkpoint's
//! safetensors headers spell them (`max/python/max/_artifact/weight_census.py`).
//!
//! The artifact binds weights by name, so a checkpoint that drifted from the
//! exported one would otherwise boot and fail late or serve garbage. The
//! engine checks the served checkpoint's headers against the census before it
//! loads anything.
//!
//! Each checkpoint's census is a file of one `<name>\t<dtype>\t<dims>\n` line
//! per tensor, `dims` comma-joined, in byte-order name order. The section
//! records its sha256, [`census_sha256`], beside it.

use std::{collections::BTreeMap, fmt, path::Path};

use serde::Deserialize;

use super::{ArtifactMetadata, CheckpointRole, METADATA_FILE, model::FileRef};

/// How many differing tensors a refusal names.
const NAMED: usize = 5;

/// One checkpoint tensor's dtype and shape, as its header spells them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorRecord {
    pub dtype: String,
    pub shape: Vec<usize>,
}

impl fmt::Display for TensorRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {:?}", self.dtype, self.shape)
    }
}

/// Every tensor of one checkpoint, by name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CheckpointCensus {
    sha256: String,
    tensors: BTreeMap<String, TensorRecord>,
}

/// The census of each checkpoint the artifact's weights come from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WeightCensus {
    checkpoints: BTreeMap<CheckpointRole, CheckpointCensus>,
}

/// How a served checkpoint differs from its census.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CensusDiff {
    /// Tensors the census records that the checkpoint lacks, in name order.
    pub missing: Vec<String>,
    /// Tensors whose dtype or shape changed: the name, the census's record
    /// and the checkpoint's, in name order.
    pub changed: Vec<(String, TensorRecord, TensorRecord)>,
    /// Tensors the checkpoint holds that the census does not, in name order.
    /// The graphs bind the names they declare and skip the rest, so these
    /// are not refused.
    pub extra: Vec<String>,
}

/// SHA-256 over a census: one `<name>\t<dtype>\t<dims>\n` line per tensor,
/// `dims` comma-joined, in byte-order name order. MAX's exporter writes the
/// same lines to the census file, so this is that file's sha256.
#[must_use]
pub fn census_sha256<'a>(
    census: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
) -> String {
    use sha2::{Digest, Sha256};
    let mut rows: Vec<(&str, &str, &[usize])> = census.into_iter().collect();
    rows.sort_unstable_by(|a, b| a.0.cmp(b.0));
    let mut hasher = Sha256::new();
    for (name, dtype, dims) in rows {
        hasher.update(name.as_bytes());
        hasher.update(b"\t");
        hasher.update(dtype.as_bytes());
        hasher.update(b"\t");
        for (i, dim) in dims.iter().enumerate() {
            if i > 0 {
                hasher.update(b",");
            }
            hasher.update(dim.to_string().as_bytes());
        }
        hasher.update(b"\n");
    }
    format!("{:x}", hasher.finalize())
}

impl WeightCensus {
    /// The census of the `role` checkpoint, if the export recorded one.
    #[must_use]
    pub fn checkpoint(&self, role: CheckpointRole) -> Option<&CheckpointCensus> {
        self.checkpoints.get(&role)
    }

    /// Each recorded checkpoint's census, by role.
    pub fn checkpoints(&self) -> impl Iterator<Item = (CheckpointRole, &CheckpointCensus)> {
        self.checkpoints
            .iter()
            .map(|(role, census)| (*role, census))
    }
}

impl CheckpointCensus {
    /// The census of `tensors`, `(name, dtype, dims)` each.
    #[must_use]
    pub fn new<'a>(tensors: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>) -> Self {
        let tensors: BTreeMap<String, TensorRecord> = tensors
            .into_iter()
            .map(|(name, dtype, shape)| {
                (
                    name.to_owned(),
                    TensorRecord {
                        dtype: dtype.to_owned(),
                        shape: shape.to_vec(),
                    },
                )
            })
            .collect();
        let sha256 = census_sha256(
            tensors
                .iter()
                .map(|(name, t)| (name.as_str(), t.dtype.as_str(), t.shape.as_slice())),
        );
        Self { sha256, tensors }
    }

    /// The census digest.
    #[must_use]
    pub fn sha256(&self) -> &str {
        &self.sha256
    }

    /// The number of tensors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Each tensor's name and record, in name order.
    pub fn tensors(&self) -> impl Iterator<Item = (&str, &TensorRecord)> {
        self.tensors.iter().map(|(name, t)| (name.as_str(), t))
    }

    /// Whether the census records no tensor.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// How the served checkpoint's tensors, `(name, dtype, dims)` from its
    /// headers, differ from the census. A name served twice is read at its
    /// last record.
    #[must_use]
    pub fn compare<'a>(
        &self,
        served: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
    ) -> CensusDiff {
        let served: BTreeMap<&str, (&str, &[usize])> = served
            .into_iter()
            .map(|(name, dtype, shape)| (name, (dtype, shape)))
            .collect();
        let mut diff = CensusDiff::default();
        for (name, recorded) in &self.tensors {
            match served.get(name.as_str()) {
                None => diff.missing.push(name.clone()),
                Some(&(dtype, shape)) if dtype != recorded.dtype || shape != recorded.shape => {
                    diff.changed.push((
                        name.clone(),
                        recorded.clone(),
                        TensorRecord {
                            dtype: dtype.to_owned(),
                            shape: shape.to_vec(),
                        },
                    ));
                }
                Some(_) => {}
            }
        }
        diff.extra = served
            .keys()
            .filter(|name| !self.tensors.contains_key(**name))
            .map(|name| (*name).to_owned())
            .collect();
        diff
    }
}

impl CensusDiff {
    /// Why a checkpoint that differs this way must not serve, naming the
    /// first differing tensors in name order; `None` when no recorded tensor
    /// is missing or changed.
    #[must_use]
    pub fn refusal(&self) -> Option<String> {
        if self.missing.is_empty() && self.changed.is_empty() {
            return None;
        }
        let mut first: Vec<(&str, String)> = self
            .missing
            .iter()
            .map(|name| (name.as_str(), format!("{name:?} is missing")))
            .chain(self.changed.iter().map(|(name, recorded, served)| {
                (
                    name.as_str(),
                    format!("{name:?} was exported as {recorded} but is {served}"),
                )
            }))
            .collect();
        first.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let named: Vec<String> = first.into_iter().take(NAMED).map(|(_, why)| why).collect();
        Some(format!(
            "{} recorded tensors missing and {} changed in dtype or shape; first: {}",
            self.missing.len(),
            self.changed.len(),
            named.join("; ")
        ))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CensusEntry {
    sha256: String,
    tensors: FileRef,
}

/// Reads the `weight_census` section, if the artifact has one: each
/// checkpoint's census file, which must be hash-bound in `metadata.json` and
/// hash to its recorded digest.
pub(super) fn read(
    dir: &Path,
    metadata: &ArtifactMetadata,
    section: Option<serde_json::Value>,
) -> Result<Option<WeightCensus>, String> {
    section
        .map(|section| read_section(dir, metadata, section))
        .transpose()
        .map_err(|e| format!("{}: weight_census section: {e}", dir.display()))
}

fn read_section(
    dir: &Path,
    metadata: &ArtifactMetadata,
    section: serde_json::Value,
) -> Result<WeightCensus, String> {
    let entries: BTreeMap<CheckpointRole, CensusEntry> =
        serde_json::from_value(section).map_err(|e| format!("malformed: {e}"))?;
    let mut checkpoints = BTreeMap::new();
    for (role, entry) in entries {
        let role_name = role.as_str();
        let file = &entry.tensors.file;
        if !metadata.files.contains_key(file) {
            return Err(format!(
                "the {role_name} census {file} is not listed in {METADATA_FILE}, so its hash \
                 is not bound"
            ));
        }
        let text = std::fs::read_to_string(dir.join(file))
            .map_err(|e| format!("cannot read the {role_name} census {file}: {e}"))?;
        let census = parse_rows(&text).map_err(|e| format!("{file}: {e}"))?;
        if census.sha256 != entry.sha256 {
            return Err(format!(
                "the {role_name} census {file} does not hash to its recorded sha256"
            ));
        }
        checkpoints.insert(role, census);
    }
    Ok(WeightCensus { checkpoints })
}

/// Parses a census file: one `<name>\t<dtype>\t<dims>\n` line per tensor, in
/// strictly increasing name order.
fn parse_rows(text: &str) -> Result<CheckpointCensus, String> {
    if text.is_empty() {
        return Ok(CheckpointCensus::new([]));
    }
    let body = text
        .strip_suffix('\n')
        .ok_or("the last line has no newline")?;
    let mut rows: Vec<(&str, &str, Vec<usize>)> = Vec::new();
    for (number, line) in body.split('\n').enumerate() {
        let number = number + 1;
        let mut fields = line.split('\t');
        let (Some(name), Some(dtype), Some(dims), None) =
            (fields.next(), fields.next(), fields.next(), fields.next())
        else {
            return Err(format!(
                "line {number}: expected name, dtype and dims, got {line:?}"
            ));
        };
        if rows.last().is_some_and(|(previous, ..)| *previous >= name) {
            return Err(format!(
                "line {number}: {name:?} is out of order or repeated"
            ));
        }
        let shape = if dims.is_empty() {
            Vec::new()
        } else {
            dims.split(',')
                .map(str::parse::<usize>)
                .collect::<Result<_, _>>()
                .map_err(|e| format!("line {number}: malformed dims {dims:?}: {e}"))?
        };
        rows.push((name, dtype, shape));
    }
    Ok(CheckpointCensus::new(rows.iter().map(
        |(name, dtype, shape)| (*name, *dtype, shape.as_slice()),
    )))
}

#[cfg(test)]
mod tests {
    use super::{
        super::{
            PipelineArtifact,
            test_support::{graphs, temp_artifact, write_artifact, write_artifact_with_census},
        },
        *,
    };

    const TARGET: &[(&str, &str, &[usize])] = &[
        ("model.layers.0.mlp.gate.weight", "F8_E4M3", &[16, 512]),
        ("model.layers.0.self_attn.q_proj.weight", "BF16", &[512, 64]),
        ("model.norm.weight", "BF16", &[512]),
    ];

    fn census() -> CheckpointCensus {
        CheckpointCensus::new(TARGET.iter().copied())
    }

    /// The digest is order-independent and content-bound, and is the sha256
    /// of the census file's lines.
    #[test]
    fn the_census_digest_is_order_independent_and_content_bound() {
        use sha2::{Digest, Sha256};
        let forward = census_sha256(TARGET.iter().copied());
        assert_eq!(census_sha256(TARGET.iter().rev().copied()), forward);
        let text = "model.layers.0.mlp.gate.weight\tF8_E4M3\t16,512\n\
                    model.layers.0.self_attn.q_proj.weight\tBF16\t512,64\n\
                    model.norm.weight\tBF16\t512\n";
        assert_eq!(forward, format!("{:x}", Sha256::digest(text.as_bytes())));
        let drifted = [("model.norm.weight", "BF16", &[513][..])];
        assert_ne!(
            census_sha256(TARGET[..2].iter().copied().chain(drifted)),
            forward
        );
    }

    #[test]
    fn a_matching_checkpoint_differs_in_nothing() {
        let diff = census().compare(TARGET.iter().copied());
        assert_eq!(diff, CensusDiff::default());
        assert_eq!(diff.refusal(), None);
    }

    #[test]
    fn a_missing_tensor_is_refused_by_name() {
        let diff = census().compare(TARGET[..2].iter().copied());
        assert_eq!(diff.missing, ["model.norm.weight"]);
        let why = diff.refusal().expect("a missing tensor refuses");
        assert!(
            why.contains("1 recorded tensors missing and 0 changed"),
            "{why}"
        );
        assert!(why.contains("\"model.norm.weight\" is missing"), "{why}");
    }

    #[test]
    fn a_shape_or_dtype_drift_is_refused_by_name() {
        let served = [
            ("model.layers.0.mlp.gate.weight", "F8_E4M3", &[16, 512][..]),
            // dtype drift
            ("model.layers.0.self_attn.q_proj.weight", "F16", &[512, 64]),
            // shape drift
            ("model.norm.weight", "BF16", &[1024]),
        ];
        let diff = census().compare(served);
        assert!(diff.missing.is_empty());
        assert_eq!(diff.changed.len(), 2);
        let why = diff.refusal().expect("a drift refuses");
        assert!(
            why.contains("0 recorded tensors missing and 2 changed"),
            "{why}"
        );
        assert!(
            why.contains(
                "\"model.layers.0.self_attn.q_proj.weight\" was exported as BF16 [512, 64] \
                 but is F16 [512, 64]"
            ),
            "{why}"
        );
        assert!(
            why.contains("\"model.norm.weight\" was exported as BF16 [512] but is BF16 [1024]"),
            "{why}"
        );
    }

    /// The graphs skip names they do not declare, so a tensor the export did
    /// not see is reported, not refused.
    #[test]
    fn an_extra_tensor_is_not_refused() {
        let extra = [("lm_head.weight", "BF16", &[512, 100][..])];
        let diff = census().compare(TARGET.iter().copied().chain(extra));
        assert_eq!(diff.extra, ["lm_head.weight"]);
        assert_eq!(diff.refusal(), None);
    }

    /// A refusal names at most the first five differing tensors, in name
    /// order across missing and changed ones.
    #[test]
    fn a_refusal_names_the_first_differing_tensors() {
        let names: Vec<String> = (0..8).map(|i| format!("w{i}")).collect();
        let recorded = CheckpointCensus::new(names.iter().map(|n| (n.as_str(), "BF16", &[1][..])));
        let served: Vec<(&str, &str, &[usize])> = names
            .iter()
            .enumerate()
            .filter(|(i, _)| i % 2 == 1)
            .map(|(_, n)| (n.as_str(), "F32", &[1][..]))
            .collect();
        let why = recorded.compare(served).refusal().expect("drift refuses");
        assert!(
            why.contains("4 recorded tensors missing and 4 changed"),
            "{why}"
        );
        assert!(why.contains("\"w4\" is missing"), "{why}");
        assert!(!why.contains("\"w5\""), "{why}");
    }

    #[test]
    fn loads_the_census_section() {
        let dir = write_artifact_with_census(&temp_artifact("census"), &[("target", TARGET)]);
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        let census = artifact.weight_census.expect("a census");
        let target = census
            .checkpoint(CheckpointRole::Target)
            .expect("the target's census");
        assert_eq!(target.len(), 3);
        assert_eq!(target.sha256(), census_sha256(TARGET.iter().copied()));
        assert!(census.checkpoint(CheckpointRole::Draft).is_none());

        // A census edited after export no longer matches metadata.json.
        std::fs::write(dir.join("weight_census/target.tsv"), "a\tBF16\t1\n").expect("tamper");
        let err = PipelineArtifact::load(&dir).expect_err("a tampered census refuses");
        assert!(
            err.contains("weight_census/target.tsv does not match"),
            "{err}"
        );
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    /// An artifact exported before the census loads with none.
    #[test]
    fn an_old_artifact_has_no_census() {
        let dir = write_artifact(
            &temp_artifact("no-census"),
            &graphs(),
            &serde_json::json!({}),
        );
        let artifact = PipelineArtifact::load(&dir).expect("load artifact");
        assert_eq!(artifact.weight_census, None);
        std::fs::remove_dir_all(&dir).expect("remove artifact");
    }

    #[test]
    fn a_malformed_census_is_refused() {
        for (text, error) in [
            ("b\tBF16\t1\na\tBF16\t1\n", "out of order"),
            ("a\tBF16\t1\na\tBF16\t1\n", "out of order"),
            ("a\tBF16\n", "expected name, dtype and dims"),
            ("a\tBF16\tx\n", "malformed dims"),
            ("a\tBF16\t1", "no newline"),
        ] {
            let err = parse_rows(text).expect_err(text);
            assert!(err.contains(error), "{text:?}: {err}");
        }
        assert!(parse_rows("").expect("an empty census").is_empty());
        let scalar = parse_rows("s\tF32\t\n").expect("a scalar");
        assert_eq!(
            scalar.compare([("s", "F32", &[][..])]),
            CensusDiff::default()
        );
    }
}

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
//! The EPLB placement and stats files: a placement is the `phy2log` table of
//! every expert layer, the format `runtime.initial_placement.placement` reads
//! and `runtime.save_placement_path` writes; stats are per-layer routed-token
//! counts. `max/mach/tools/gen-mef/eplb_files.py` writes and checks the same
//! rules. The engine writes its own load window as a stats file through
//! [`StatsFile::from_loads`].

use std::{
    fmt,
    path::{Path, PathBuf},
};

use engine_eplb::Loads;
use serde::{Deserialize, Serialize, de::DeserializeOwned};

use super::config::MAX_REPLICAS_LIMIT;

pub const PLACEMENT_FORMAT: &str = "mach-eplb-placement";
pub const STATS_FORMAT: &str = "mach-eplb-stats";
pub const FILE_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PlacementFile {
    pub format: String,
    pub version: u32,
    pub ep_size: u32,
    pub num_logical_experts: u32,
    /// Physical slot `p` lives on GPU `p / slots_per_gpu`.
    pub slots_per_gpu: u32,
    pub num_layers: u32,
    pub moe_layer_indices: Vec<u32>,
    /// One row of `ep_size * slots_per_gpu` logical expert ids per expert layer.
    pub phy2log: Vec<Vec<u32>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatsFile {
    pub format: String,
    pub version: u32,
    pub num_layers: u32,
    pub moe_layer_indices: Vec<u32>,
    pub num_logical_experts: u32,
    pub num_experts_per_token: u32,
    pub total_routed_tokens: u64,
    /// Confirmed tokens: prefill and accepted decode, no speculative drafts.
    /// The static `--eplb-stats` snapshot's name; absent from files written
    /// before the batch mix was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub non_draft_tokens: Option<u64>,
    /// Draft tokens verify steps routed through the experts.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_candidate_tokens: Option<u64>,
    /// Tokens of the inert rows captured speculative steps padded their
    /// batches with, which the experts routed too. With `non_draft_tokens`
    /// and `draft_candidate_tokens` they make up `total_routed_tokens`;
    /// absent counts as zero.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub padding_tokens: Option<u64>,
    /// One row of `num_logical_experts` routed-token counts per expert layer.
    pub load: Vec<Vec<u64>>,
}

impl PlacementFile {
    /// # Errors
    /// The first placement rule the table breaks.
    pub fn new(
        ep_size: u32,
        num_logical_experts: u32,
        slots_per_gpu: u32,
        num_layers: u32,
        moe_layer_indices: Vec<u32>,
        phy2log: Vec<Vec<u32>>,
    ) -> Result<Self, EplbFileError> {
        let file = Self {
            format: PLACEMENT_FORMAT.to_owned(),
            version: FILE_VERSION,
            ep_size,
            num_logical_experts,
            slots_per_gpu,
            num_layers,
            moe_layer_indices,
            phy2log,
        };
        file.validate().map_err(EplbFileError::invalid)?;
        Ok(file)
    }

    fn validate(&self) -> Result<(), String> {
        check_header(&self.format, self.version, PLACEMENT_FORMAT)?;
        if self.ep_size == 0 || self.num_logical_experts == 0 || self.slots_per_gpu == 0 {
            return Err("ep_size, num_logical_experts and slots_per_gpu must be >= 1".into());
        }
        let slots = u64::from(self.ep_size) * u64::from(self.slots_per_gpu);
        if slots < u64::from(self.num_logical_experts) {
            return Err(format!(
                "slots_per_gpu * ep_size = {slots} is less than num_logical_experts = {}",
                self.num_logical_experts
            ));
        }
        check_rows(
            self.num_layers,
            &self.moe_layer_indices,
            self.phy2log.len(),
            "phy2log",
        )?;
        let experts = self.num_logical_experts as usize;
        for (r, row) in self.phy2log.iter().enumerate() {
            if row.len() as u64 != slots {
                return Err(format!(
                    "phy2log[{r}] has {} entries, expected ep_size * slots_per_gpu = {slots}",
                    row.len()
                ));
            }
            let mut copies = vec![0u32; experts];
            for (p, &expert) in row.iter().enumerate() {
                let Some(count) = copies.get_mut(expert as usize) else {
                    return Err(format!(
                        "phy2log[{r}][{p}]={expert} is outside [0, num_logical_experts={experts})"
                    ));
                };
                *count += 1;
            }
            for (expert, &count) in copies.iter().enumerate() {
                if count == 0 {
                    return Err(format!(
                        "phy2log[{r}] has no copy of logical expert {expert}"
                    ));
                }
                if count > MAX_REPLICAS_LIMIT {
                    return Err(format!(
                        "phy2log[{r}] has {count} copies of logical expert {expert}, \
                         more than {MAX_REPLICAS_LIMIT}"
                    ));
                }
            }
        }
        Ok(())
    }

    /// # Errors
    /// An unreadable file or one that breaks a placement rule.
    pub fn read(path: &Path) -> Result<Self, EplbFileError> {
        read_checked(path, Self::validate)
    }

    /// # Errors
    /// The write failure.
    pub fn write(&self, path: &Path) -> Result<(), EplbFileError> {
        write_json(path, self)
    }
}

impl StatsFile {
    /// # Errors
    /// The first stats rule the counts break.
    pub fn new(
        num_layers: u32,
        moe_layer_indices: Vec<u32>,
        num_logical_experts: u32,
        num_experts_per_token: u32,
        total_routed_tokens: u64,
        load: Vec<Vec<u64>>,
    ) -> Result<Self, EplbFileError> {
        let file = Self {
            format: STATS_FORMAT.to_owned(),
            version: FILE_VERSION,
            num_layers,
            moe_layer_indices,
            num_logical_experts,
            num_experts_per_token,
            total_routed_tokens,
            non_draft_tokens: None,
            draft_candidate_tokens: None,
            padding_tokens: None,
            load,
        };
        file.validate().map_err(EplbFileError::invalid)?;
        Ok(file)
    }

    fn validate(&self) -> Result<(), String> {
        check_header(&self.format, self.version, STATS_FORMAT)?;
        let experts = self.num_logical_experts;
        if experts == 0 {
            return Err("num_logical_experts must be >= 1".into());
        }
        if !(1..=experts).contains(&self.num_experts_per_token) {
            return Err(format!(
                "num_experts_per_token must be in [1, num_logical_experts={experts}], got {}",
                self.num_experts_per_token
            ));
        }
        let padding = self.padding_tokens.unwrap_or(0);
        match (self.non_draft_tokens, self.draft_candidate_tokens) {
            (None, None) if self.padding_tokens.is_none() => {}
            (Some(confirmed), Some(drafts))
                if confirmed + drafts + padding == self.total_routed_tokens => {}
            (Some(confirmed), Some(drafts)) => {
                return Err(format!(
                    "non_draft_tokens ({confirmed}) + draft_candidate_tokens ({drafts}) + \
                     padding_tokens ({padding}) must equal total_routed_tokens ({})",
                    self.total_routed_tokens
                ));
            }
            _ => {
                return Err(
                    "non_draft_tokens, draft_candidate_tokens and padding_tokens come together"
                        .into(),
                );
            }
        }
        check_rows(
            self.num_layers,
            &self.moe_layer_indices,
            self.load.len(),
            "load",
        )?;
        if let Some((r, row)) = self
            .load
            .iter()
            .enumerate()
            .find(|(_, row)| row.len() != experts as usize)
        {
            return Err(format!(
                "load[{r}] has {} entries, expected num_logical_experts = {experts}",
                row.len()
            ));
        }
        Ok(())
    }

    /// The stats file of a folded load window: `loads.logical` holds one row
    /// per `MoE` layer, in `moe_layer_indices` order. Every token picks
    /// `num_experts_per_token` experts in every layer, so the routed tokens
    /// are one layer's picks over that count. The window's batch mix splits
    /// them into confirmed and draft tokens; a window with no mix recorded
    /// leaves the split out.
    ///
    /// # Errors
    /// A window that breaks a stats rule.
    pub fn from_loads(
        num_layers: u32,
        moe_layer_indices: Vec<u32>,
        num_experts_per_token: u32,
        loads: &Loads,
    ) -> Result<Self, EplbFileError> {
        let num_logical_experts = loads.logical.first().map_or(0, Vec::len);
        let num_logical_experts = u32::try_from(num_logical_experts)
            .map_err(|_| EplbFileError::invalid("too many logical experts".into()))?;
        let picks: u64 = loads.logical.first().map_or(0, |row| row.iter().sum());
        let total = picks / u64::from(num_experts_per_token.max(1));
        let mut file = Self::new(
            num_layers,
            moe_layer_indices,
            num_logical_experts,
            num_experts_per_token,
            total,
            loads.logical.clone(),
        )?;
        if loads.mix_draft_tokens + loads.mix_padding_tokens > 0
            || loads.mix_prefill_tokens + loads.mix_decode_tokens > 0
        {
            // The mix comes from the scheduler and the executors; the device's
            // total is authoritative, so the drafts are what it holds beyond
            // the confirmed and padding tokens.
            let confirmed = (loads.mix_prefill_tokens + loads.mix_decode_tokens).min(total);
            let padding = loads.mix_padding_tokens.min(total - confirmed);
            file.non_draft_tokens = Some(confirmed);
            file.padding_tokens = Some(padding);
            file.draft_candidate_tokens = Some(total - confirmed - padding);
        }
        Ok(file)
    }

    /// # Errors
    /// An unreadable file or one that breaks a stats rule.
    pub fn read(path: &Path) -> Result<Self, EplbFileError> {
        read_checked(path, Self::validate)
    }

    /// # Errors
    /// The write failure.
    pub fn write(&self, path: &Path) -> Result<(), EplbFileError> {
        write_json(path, self)
    }
}

fn check_header(format: &str, version: u32, expected: &str) -> Result<(), String> {
    if format != expected {
        return Err(format!("format must be {expected:?}, got {format:?}"));
    }
    if version != FILE_VERSION {
        return Err(format!("version must be {FILE_VERSION}, got {version}"));
    }
    Ok(())
}

/// One row per expert layer, whose indices are non-empty, strictly increasing
/// and below `num_layers`.
fn check_rows(num_layers: u32, indices: &[u32], rows: usize, field: &str) -> Result<(), String> {
    if num_layers == 0 || indices.is_empty() {
        return Err("num_layers and moe_layer_indices must be non-empty".into());
    }
    if indices.windows(2).any(|w| w[0] >= w[1]) {
        return Err("moe_layer_indices must be strictly increasing".into());
    }
    if let Some(&last) = indices.last()
        && last >= num_layers
    {
        return Err(format!(
            "moe_layer_indices entry {last} is outside [0, num_layers={num_layers})"
        ));
    }
    if rows != indices.len() {
        return Err(format!(
            "{field} has {rows} rows, expected one per moe_layer_indices entry ({})",
            indices.len()
        ));
    }
    Ok(())
}

fn read_checked<T: DeserializeOwned>(
    path: &Path,
    validate: impl FnOnce(&T) -> Result<(), String>,
) -> Result<T, EplbFileError> {
    let at = |reason: String| EplbFileError::Invalid {
        path: Some(path.to_owned()),
        reason,
    };
    let raw = std::fs::read_to_string(path).map_err(|e| EplbFileError::Read {
        path: path.to_owned(),
        reason: e.to_string(),
    })?;
    let file: T = serde_json::from_str(&raw).map_err(|e| at(e.to_string()))?;
    validate(&file).map_err(at)?;
    Ok(file)
}

fn write_json(path: &Path, value: &impl Serialize) -> Result<(), EplbFileError> {
    let mut raw =
        serde_json::to_string(value).map_err(|e| EplbFileError::invalid(e.to_string()))?;
    raw.push('\n');
    std::fs::write(path, raw).map_err(|e| EplbFileError::Read {
        path: path.to_owned(),
        reason: e.to_string(),
    })
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EplbFileError {
    /// The file could not be read or written.
    Read { path: PathBuf, reason: String },
    Invalid {
        path: Option<PathBuf>,
        reason: String,
    },
}

impl EplbFileError {
    fn invalid(reason: String) -> Self {
        Self::Invalid { path: None, reason }
    }
}

impl fmt::Display for EplbFileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Read { path, reason } => write!(f, "{}: {reason}", path.display()),
            Self::Invalid {
                path: Some(path),
                reason,
            } => write!(f, "invalid EPLB file {}: {reason}", path.display()),
            Self::Invalid { path: None, reason } => write!(f, "invalid EPLB file: {reason}"),
        }
    }
}

impl std::error::Error for EplbFileError {}

#[cfg(test)]
mod tests {
    use super::*;

    type Edit<T> = Box<dyn FnOnce(&mut T)>;

    fn testdata(name: &str) -> PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/testdata")
            .join(name)
    }

    fn temp(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!("eplb-files-{}-{name}", std::process::id()))
    }

    fn placement() -> PlacementFile {
        PlacementFile::new(
            2,
            4,
            3,
            3,
            vec![1, 2],
            vec![vec![0, 1, 3, 2, 3, 0], vec![3, 2, 1, 0, 1, 2]],
        )
        .unwrap()
    }

    /// Two GPUs with two slots, two `MoE` layers, two experts per token:
    /// 6 tokens pick 12 slots in each layer.
    fn window_loads() -> engine_eplb::Loads {
        window_loads_with(engine_eplb::BatchMix::default())
    }

    fn window_loads_with(mix: engine_eplb::BatchMix) -> engine_eplb::Loads {
        use engine_eplb::{BatchMix, Placement, Placements, TallyShape, Window};
        let shape = TallyShape {
            ep_size: 2,
            slots_per_gpu: 2,
            num_layers: 2,
        };
        let mut window = Window::new(shape, 4).unwrap();
        window
            .push(&[vec![0; 4], vec![0; 4]], 1, BatchMix::default())
            .unwrap();
        window
            .push(&[vec![5, 1, 2, 2], vec![4, 2, 3, 5]], 1, mix)
            .unwrap();
        // Three logical experts; expert 0 is replicated in slots 0 and 3.
        let mut placements = Placements::default();
        placements.insert(
            1,
            Placement::new(shape, 3, vec![vec![0, 1, 2, 0], vec![0, 1, 2, 0]]).unwrap(),
        );
        window.fold_window(&placements).unwrap().unwrap()
    }

    #[test]
    fn a_load_window_becomes_a_stats_file() {
        let file = StatsFile::from_loads(4, vec![1, 3], 2, &window_loads()).unwrap();
        // Layer 0 slots [5, 1 | 4, 2]: expert 0 = 5 + 2, expert 1 = 1, expert 2 = 4.
        // Layer 1 slots [2, 2 | 3, 5]: expert 0 = 2 + 5, expert 1 = 2, expert 2 = 3.
        assert_eq!(file.load, vec![vec![7, 1, 4], vec![7, 2, 3]]);
        assert_eq!(file.num_logical_experts, 3);
        assert_eq!(file.total_routed_tokens, 6);
        // No batch mix recorded: no confirmed/draft split to report.
        assert_eq!(
            (file.non_draft_tokens, file.draft_candidate_tokens),
            (None, None)
        );
        let path = temp("from-loads.json");
        file.write(&path).unwrap();
        assert_eq!(StatsFile::read(&path).unwrap(), file);
        std::fs::remove_file(path).unwrap();
    }

    /// A verify step of two rows and k = 2 routes 2 anchors and 4 drafts.
    #[test]
    fn a_load_window_splits_confirmed_and_draft_tokens() {
        let mix = engine_eplb::BatchMix {
            prefill_tokens: 0,
            decode_tokens: 2,
            draft_tokens: 4,
            padding_tokens: 0,
        };
        let file = StatsFile::from_loads(4, vec![1, 3], 2, &window_loads_with(mix)).unwrap();
        assert_eq!(file.total_routed_tokens, 6);
        assert_eq!(file.non_draft_tokens, Some(2));
        assert_eq!(file.draft_candidate_tokens, Some(4));
        let path = temp("from-loads-drafts.json");
        file.write(&path).unwrap();
        let text = std::fs::read_to_string(&path).unwrap();
        assert_eq!(StatsFile::read(&path).unwrap(), file);
        std::fs::remove_file(path).unwrap();
        assert!(text.contains("\"non_draft_tokens\":2"), "{text}");
        assert!(text.contains("\"draft_candidate_tokens\":4"), "{text}");
        assert!(text.contains("\"padding_tokens\":0"), "{text}");
    }

    /// A verify step of one real row and one padding row, k = 2: each routes
    /// an anchor and two drafts.
    #[test]
    fn a_load_window_splits_padding_tokens_out() {
        let mix = engine_eplb::BatchMix {
            prefill_tokens: 0,
            decode_tokens: 1,
            draft_tokens: 2,
            padding_tokens: 3,
        };
        let file = StatsFile::from_loads(4, vec![1, 3], 2, &window_loads_with(mix)).unwrap();
        assert_eq!(file.total_routed_tokens, 6);
        assert_eq!(
            (
                file.non_draft_tokens,
                file.draft_candidate_tokens,
                file.padding_tokens
            ),
            (Some(1), Some(2), Some(3))
        );
        let path = temp("from-loads-padding.json");
        file.write(&path).unwrap();
        assert_eq!(StatsFile::read(&path).unwrap(), file);
        std::fs::remove_file(path).unwrap();
    }

    #[test]
    fn a_load_window_must_match_the_moe_layers() {
        assert!(StatsFile::from_loads(4, vec![1], 2, &window_loads()).is_err());
        assert!(StatsFile::from_loads(4, vec![1, 3], 4, &window_loads()).is_err());
    }

    fn stats() -> StatsFile {
        StatsFile::new(
            3,
            vec![0, 2],
            4,
            2,
            10,
            vec![vec![1, 2, 3, 4], vec![0, 0, 5, 5]],
        )
        .unwrap()
    }

    #[test]
    fn placement_round_trips() {
        let path = temp("placement.json");
        placement().write(&path).unwrap();
        let read = PlacementFile::read(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read.unwrap(), placement());
    }

    #[test]
    fn stats_round_trip() {
        let path = temp("stats.json");
        stats().write(&path).unwrap();
        let read = StatsFile::read(&path);
        std::fs::remove_file(&path).unwrap();
        assert_eq!(read.unwrap(), stats());
    }

    /// `eplb_files.py` wrote this placement.
    #[test]
    fn reads_the_python_placement() {
        assert_eq!(
            PlacementFile::read(&testdata("eplb_placement.json")).unwrap(),
            placement()
        );
    }

    /// A MiniMax-M3 window: 60 layers, the first three dense. `eplb_files.py`
    /// writes it back byte for byte.
    #[test]
    fn reads_the_m3_stats_fixture() {
        let stats = StatsFile::read(&testdata("eplb_m3_stats.json")).unwrap();
        assert_eq!((stats.num_layers, stats.load.len()), (60, 57));
        assert_eq!(stats.moe_layer_indices.first(), Some(&3));
        assert_eq!(
            (stats.num_logical_experts, stats.num_experts_per_token),
            (128, 4)
        );
        assert_eq!(stats.total_routed_tokens, 16_035_893);
        // A target-only run: every routed token was confirmed.
        assert_eq!(stats.non_draft_tokens, Some(16_035_893));
        assert_eq!(stats.draft_candidate_tokens, Some(0));
        assert!(stats.load.iter().all(|row| row.iter().sum::<u64>() > 0));
    }

    fn placement_err(edit: impl FnOnce(&mut PlacementFile)) -> String {
        let mut file = placement();
        edit(&mut file);
        file.validate().unwrap_err()
    }

    #[test]
    fn placement_refusals() {
        let cases: [(&str, Edit<PlacementFile>); 10] = [
            ("format", Box::new(|f| f.format = STATS_FORMAT.into())),
            ("version", Box::new(|f| f.version = 2)),
            ("must be >= 1", Box::new(|f| f.ep_size = 0)),
            ("less than", Box::new(|f| f.slots_per_gpu = 1)),
            ("non-empty", Box::new(|f| f.moe_layer_indices.clear())),
            (
                "strictly increasing",
                Box::new(|f| f.moe_layer_indices = vec![2, 1]),
            ),
            (
                "outside [0, num_layers",
                Box::new(|f| f.moe_layer_indices = vec![1, 3]),
            ),
            ("rows", Box::new(|f| f.phy2log.pop().map(drop).unwrap())),
            ("entries", Box::new(|f| f.phy2log[0].push(0))),
            ("no copy", Box::new(|f| f.phy2log[0][3] = 0)),
        ];
        for (message, edit) in cases {
            let err = placement_err(edit);
            assert!(err.contains(message), "{message}: {err}");
        }
        assert!(placement_err(|f| f.phy2log[1][0] = 4).contains("outside [0, num_logical"));
    }

    #[test]
    fn placement_refuses_too_many_copies() {
        let mut row = vec![0; 17];
        row.extend([1, 2, 3]);
        let err = PlacementFile::new(1, 4, 20, 1, vec![0], vec![row]).unwrap_err();
        assert!(err.to_string().contains("17 copies"), "{err}");
    }

    #[test]
    fn stats_refusals() {
        let cases: [(&str, Edit<StatsFile>); 10] = [
            ("format", Box::new(|f| f.format = PLACEMENT_FORMAT.into())),
            (
                "num_logical_experts must be",
                Box::new(|f| f.num_logical_experts = 0),
            ),
            (
                "num_experts_per_token",
                Box::new(|f| f.num_experts_per_token = 0),
            ),
            (
                "num_experts_per_token",
                Box::new(|f| f.num_experts_per_token = 5),
            ),
            ("rows", Box::new(|f| f.load.pop().map(drop).unwrap())),
            ("entries", Box::new(|f| f.load[1].pop().map(drop).unwrap())),
            ("come together", Box::new(|f| f.non_draft_tokens = Some(10))),
            (
                "must equal total_routed_tokens",
                Box::new(|f| {
                    f.non_draft_tokens = Some(4);
                    f.draft_candidate_tokens = Some(5);
                }),
            ),
            ("come together", Box::new(|f| f.padding_tokens = Some(0))),
            (
                "must equal total_routed_tokens",
                Box::new(|f| {
                    f.non_draft_tokens = Some(f.total_routed_tokens);
                    f.draft_candidate_tokens = Some(0);
                    f.padding_tokens = Some(1);
                }),
            ),
        ];
        for (message, edit) in cases {
            let mut file = stats();
            edit(&mut file);
            let err = file.validate().unwrap_err();
            assert!(err.contains(message), "{message}: {err}");
        }
    }

    #[test]
    fn schema_errors_name_the_file() {
        for (name, body) in [
            ("unknown", r#"{"format": "mach-eplb-stats", "extra": 1}"#),
            ("negative", r#"{"load": [[-1]]}"#),
            ("float", r#"{"version": 1.0}"#),
        ] {
            let path = temp(name);
            std::fs::write(&path, body).unwrap();
            let err = StatsFile::read(&path).unwrap_err();
            std::fs::remove_file(&path).unwrap();
            assert!(
                matches!(&err, EplbFileError::Invalid { path: Some(p), .. } if *p == path),
                "{name}: {err}"
            );
        }
        assert!(matches!(
            PlacementFile::read(Path::new("/nonexistent/p.json")),
            Err(EplbFileError::Read { .. })
        ));
    }
}

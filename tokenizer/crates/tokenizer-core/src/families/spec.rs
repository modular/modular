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
//! What a family *is*, as data: five axes matching the five components of a
//! HuggingFace `tokenizer.json`, the names that select it, and its templates.
//! Every family is one [`FamilySpec`] const in [`FAMILIES`](super::FAMILIES),
//! and [`Tokenizer::from_spec`] reads the axes and never a family's name, so a
//! quirk is a *value*. [`FamilySpec::verify`] checks it against the artifact.

use std::{
    collections::{HashMap, HashSet},
    sync::{Arc, OnceLock},
};

use bpe::{
    Blob,
    applicative::{ApplicativeBpe, PiecePath},
    blob::{Descriptor, EngineKind, FLAG_BYTE_FALLBACK, Section},
    byte_pair_encoding::BytePairEncoding,
};

use crate::{
    AnyEngine, Normalizer, Tokenizer, Vocabulary,
    byte_level::added_token_bytes,
    reasoning::ReasoningSpec,
    scheme::{LOOKAHEAD_ARM, Scheme},
    segment::{Pretokenizer, regex::split_arms, word_split::WordSplit},
    tables::{Recipe, TablesError},
};

/// One chat template, and what it understands about reasoning.
///
/// Reasoning hangs off the template rather than the family because templates of
/// one family disagree: Qwen 3.5 and 3.6 offer only a thinking switch while 3.8
/// added an effort setting, and all three are [`super::qwen35::QWEN35`].
pub struct TemplateSpec {
    /// The name a framing selects this template by.
    pub label: &'static str,
    /// The SHA-256 of the checkpoint's template, in lowercase hex. A built-in
    /// family ships no vendor's template: it renders the one the checkpoint
    /// ships, and this says which checkpoint template it was written against.
    pub sha256: &'static str,
    /// The template itself, for a family registered from a descriptor that
    /// carries it. `None` for every built-in family.
    pub source: Option<&'static str>,
    /// What this template understands, when it differs from the family's.
    pub reasoning: Option<ReasoningSpec>,
}

/// The environment variable naming directories of chat templates, a path list
/// as [`TABLES_DIR_ENV`] is. A built-in family whose checkpoint ships no
/// template renders the file there whose bytes hash to its
/// [`TemplateSpec::sha256`]. Tests point it at the vendored templates; no
/// shipped library carries any.
pub const TEMPLATES_DIR_ENV: &str = "FAST_TOKENIZER_TEMPLATES_DIR";

impl TemplateSpec {
    /// Whether `template` is this one, byte for byte.
    #[must_use]
    pub fn matches(&self, template: &str) -> bool {
        sha256_hex(template.as_bytes()) == self.sha256
    }

    /// The template whose bytes hash to this one's in [`TEMPLATES_DIR_ENV`]'s
    /// directories, if any.
    #[must_use]
    pub fn in_templates_dir(&self) -> Option<&'static str> {
        templates_dir().get(self.sha256).copied()
    }
}

/// The lowercase hex SHA-256 of `bytes`.
#[must_use]
pub fn sha256_hex(bytes: &[u8]) -> String {
    use sha2::Digest;
    sha2::Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Every `*.jinja` in [`TEMPLATES_DIR_ENV`]'s directories, by SHA-256, read
/// once per process. A file the process cannot read is skipped, as a missing
/// one is.
fn templates_dir() -> &'static HashMap<String, &'static str> {
    static TEMPLATES: OnceLock<HashMap<String, &'static str>> = OnceLock::new();
    TEMPLATES.get_or_init(|| {
        let Some(dirs) = std::env::var_os(TEMPLATES_DIR_ENV) else {
            return HashMap::new();
        };
        std::env::split_paths(&dirs)
            .filter_map(|dir| std::fs::read_dir(dir).ok())
            .flatten()
            .filter_map(|entry| {
                let path = entry.ok()?.path();
                if path.extension()? != "jinja" {
                    return None;
                }
                let text: &'static str = std::fs::read_to_string(path).ok()?.leak();
                Some((sha256_hex(text.as_bytes()), text))
            })
            .collect()
    })
}

/// A family, whole. `templates` is keyed by the label a framing selects.
pub struct FamilySpec {
    pub name: &'static str,
    /// Tried in order. Empty for a variant reached only through a sibling.
    pub matches: &'static [Match],
    pub artifact: Artifact,
    pub normalizer: Normalizer,
    pub segmenter: SegmenterSpec,
    pub engine: EngineSpec,
    pub decoder: Decoder,
    pub specials: SpecialsSpec,
    pub preserved: Preserve,
    pub templates: &'static [TemplateSpec],
    /// How this family is told whether to think, for a family framed in Rust
    /// rather than by a template. A template declaring its own overrides this.
    pub reasoning: ReasoningSpec,
    /// Message roles this family's template renders beyond the standard
    /// OpenAI set, which a frontend would otherwise refuse as unknown.
    pub extra_roles: &'static [&'static str],
    /// The special token the checkpoint's `tokenizer.json` post-processor puts
    /// before a text that Hugging Face encodes with `add_special_tokens=True`.
    /// Transformers ignores `tokenizer_config.json`'s `add_bos_token` once a
    /// `tokenizer.json` exists, so a template's own `bos_token` says nothing
    /// here. No fast-path checkpoint's post-processor appends a token.
    pub prompt_bos: Option<&'static str>,
    /// A published [`Vocabulary`] shadows a consumer's per-checkpoint reader,
    /// so it is claimed only where the compiled table spans every id.
    pub publishes_vocabulary: bool,
    /// How the family's chat template renders, for a family framed by its
    /// template rather than by code of its own.
    pub chat: Option<&'static super::chat::ChatSpec>,
    /// Always [`Lazy::new()`](Lazy::new).
    pub lazy: Lazy,
}

/// Without the tables: they run to tens of megabytes.
impl std::fmt::Debug for FamilySpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FamilySpec")
            .field("name", &self.name)
            .field("normalizer", &self.normalizer)
            .field("segmenter", &self.segmenter)
            .field("engine", &self.engine)
            .field("decoder", &self.decoder)
            .field("specials", &self.specials)
            .finish_non_exhaustive()
    }
}

/// The environment variable naming directories of compiled tables, one
/// `<Artifact::name>.blob` per family, that a family maps when nothing
/// [`FamilySpec::install`]ed tables. It is a path list, as `PATH` is, searched
/// in order. Tests point it at the tables compiled from the vendored
/// vocabularies; no shipped library carries any.
pub const TABLES_DIR_ENV: &str = "FAST_TOKENIZER_TABLES_DIR";

/// Where the family's tables come from: the [`Recipe`] that compiles them
/// from a checkpoint, and the name of their file in [`TABLES_DIR_ENV`]'s
/// directory. Families that share tables share the name.
pub struct Artifact {
    pub name: &'static str,
    pub recipe: Recipe,
}

/// One model-name spelling that selects a family. Token tests are
/// word-boundary aware (see [`contains_token`]), so `kimi-fork-k2500` does not
/// match on the `k25` inside it. `repo_*` tests the last `/`-separated
/// component alone, keeping a fine-tune that merely mentions a base model from
/// inheriting its framing. Empty `any`/`repo_prefix`/`repo_any`: no constraint.
pub struct Match {
    /// [`FamilySpec::name`], unless one tokenizer serves two framings.
    pub name: &'static str,
    pub all: &'static [&'static str],
    pub any: &'static [&'static str],
    pub none: &'static [&'static str],
    pub repo_prefix: &'static [&'static str],
    pub repo_any: &'static [&'static str],
    pub repo_none: &'static [&'static str],
}

impl Match {
    /// A rule that constrains nothing, to be narrowed by struct update.
    pub const ANY: Self = Self {
        name: "",
        all: &[],
        any: &[],
        none: &[],
        repo_prefix: &[],
        repo_any: &[],
        repo_none: &[],
    };

    pub(crate) fn matches(&self, lower: &str, repo: &str) -> bool {
        self.all.iter().all(|t| contains_token(lower, t))
            && (self.any.is_empty() || self.any.iter().any(|t| contains_token(lower, t)))
            && !self.none.iter().any(|t| contains_token(lower, t))
            && (self.repo_prefix.is_empty() || self.repo_prefix.iter().any(|p| repo.starts_with(p)))
            && (self.repo_any.is_empty() || self.repo_any.iter().any(|t| contains_token(repo, t)))
            && !self.repo_none.iter().any(|t| contains_token(repo, t))
    }
}

/// True when `needle` appears in `haystack` bounded by non-alphanumeric
/// characters (or string ends). Both inputs must already be lowercased.
#[must_use]
pub fn contains_token(haystack: &str, needle: &str) -> bool {
    let bytes = haystack.as_bytes();
    let nbytes = needle.as_bytes();
    if nbytes.is_empty() || nbytes.len() > bytes.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let pos = start + rel;
        let before_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
        let after = pos + nbytes.len();
        let after_ok = after == bytes.len() || !bytes[after].is_ascii_alphanumeric();
        if before_ok && after_ok {
            return true;
        }
        start = pos + 1;
    }
    false
}

#[derive(Clone, Copy, Debug)]
#[non_exhaustive]
pub enum SegmenterSpec {
    /// The checkpoint's own pattern, with a scanner declared to reproduce it.
    Scheme {
        scheme: Scheme,
        /// Verbatim; the tiktoken families have no file to read it from.
        pattern: &'static str,
    },
    /// Word starts out of a metaspace vocabulary, where the checkpoint's own
    /// normalizer defeats its declared pre-tokenizer.
    Words,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum EngineSpec {
    /// Length-optimal backtracking over an id-topological vocabulary.
    Backtracking,
    /// Rank-priority over the merge list, for a vocabulary that is not.
    Applicative(PiecePath),
}

/// One decoder step, named after the HuggingFace step it stands for. Declared
/// rather than inferred: the family that needs these spells a space `▁` and a
/// byte `<0xHH>`, and neither fact is visible in an id.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DecodeStep {
    ByteFallback,
    Metaspace,
}

/// Axis 4: what turns an id back into the bytes the model meant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Decoder {
    /// In the order the checkpoint's decoder sequence applies them.
    pub steps: &'static [DecodeStep],
}

impl Decoder {
    /// The rows are already the bytes: every byte-level and tiktoken family.
    pub const RAW: Self = Self { steps: &[] };

    pub const SENTENCEPIECE: Self = Self {
        steps: &[DecodeStep::ByteFallback, DecodeStep::Metaspace],
    };

    #[must_use]
    #[inline]
    pub fn undoes_metaspace(self) -> bool {
        self.steps.contains(&DecodeStep::Metaspace)
    }

    #[must_use]
    #[inline]
    pub fn resolves_byte_fallback(self) -> bool {
        self.steps.contains(&DecodeStep::ByteFallback)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpecialsSource {
    /// Every added token, whatever the checkpoint's `special` flag says.
    All,
    /// Only `special: true`; the rest are `model.vocab` rows at the same ids.
    MarkedSpecial,
}

#[derive(Clone, Copy, Debug)]
pub struct SpecialsSpec {
    pub source: SpecialsSource,
    /// Names for ids the artifact spells differently, or not at all. An entry
    /// *replaces* whatever holds its id, and is itself special. Layered so a
    /// generation adding to a sibling's set names only its own.
    pub overrides: &'static [&'static [(&'static str, u32)]],
}

/// Which registered specials survive a `skip_special_tokens` decode -- what a
/// tool-call or reasoning parser reads out of decoded text. HF keeps the added
/// tokens marked `special: false`; three families carry no flags and reach the
/// same set by name test, name list, or id.
#[derive(Clone, Copy, Debug)]
pub struct Preserve {
    pub non_special: bool,
    /// Registered specials whose name contains one of these.
    pub containing: &'static [&'static str],
    /// Named exactly; a name this vocabulary lacks serves the other flavor.
    pub named: &'static [&'static str],
    pub ids: &'static [u32],
}

impl Preserve {
    /// Nothing survives: every added token is `special: true`.
    pub const NOTHING: Self = Self {
        non_special: false,
        containing: &[],
        named: &[],
        ids: &[],
    };

    /// The checkpoint's own flag decides.
    pub const NON_SPECIAL: Self = Self {
        non_special: true,
        ..Self::NOTHING
    };

    fn resolve(&self, added: &[(&'static str, u32, bool)]) -> Vec<u32> {
        let mut ids: Vec<u32> = added
            .iter()
            .filter(|(content, _, special)| {
                (self.non_special && !special)
                    || self.containing.iter().any(|n| content.contains(n))
                    || self.named.contains(content)
            })
            .map(|(_, id, _)| *id)
            .chain(self.ids.iter().copied())
            .collect();
        ids.sort_unstable();
        ids.dedup();
        ids
    }
}

/// `OnceLock` rather than `LazyLock`: the initializer needs the spec itself,
/// and a `&'static FamilySpec` is only in hand at the call.
#[derive(Default)]
pub struct Lazy {
    tokenizer: OnceLock<Tokenizer>,
    vocabulary: OnceLock<Vocabulary>,
    /// The tables [`FamilySpec::install`] supplied, which every load reads.
    tables: OnceLock<&'static [u8]>,
}

impl Lazy {
    /// A function, not a const: a const here hands out a fresh cell per use.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            tokenizer: OnceLock::new(),
            vocabulary: OnceLock::new(),
            tables: OnceLock::new(),
        }
    }
}

/// Why a spec does not describe its artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpecError {
    pub family: &'static str,
    pub field: &'static str,
    pub detail: String,
}

impl std::fmt::Display for SpecError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            family,
            field,
            detail,
        } = self;
        write!(f, "{family}: `{field}` {detail}")
    }
}

impl std::error::Error for SpecError {}

impl FamilySpec {
    /// This family's tokenizer, built once. Thread-safe; later calls are O(1).
    #[must_use]
    pub fn load(&'static self) -> &'static Tokenizer {
        self.lazy
            .tokenizer
            .get_or_init(|| Tokenizer::from_spec(self))
    }

    /// The family a model name selects, and the spelling's id. The built-in
    /// list's order is the precedence: `Kimi-K2.5` reaches K2.5, listed before
    /// K2. Families registered from a descriptor are tried after every
    /// built-in one.
    #[must_use]
    pub fn detect(model: &str) -> Option<(&'static FamilySpec, &'static str)> {
        let lower = model.to_lowercase();
        let repo = lower.rsplit('/').next().unwrap_or(lower.as_str());
        let builtin = super::FAMILIES.iter().copied();
        builtin
            .chain(super::descriptor::registered())
            .find_map(|family| {
                family
                    .matches
                    .iter()
                    .find(|m| m.matches(&lower, repo))
                    .map(|m| (family, m.name))
            })
    }

    /// The tables, parsed. Installed tables were checked when they were
    /// installed.
    ///
    /// # Panics
    ///
    /// When the family has no tables (see [`tables`](Self::tables)): a caller
    /// that may lack them asks [`has_tables`](Self::has_tables) first.
    #[must_use]
    pub fn blob(&'static self) -> Blob<'static> {
        let name = self.name;
        let bytes = match self.tables() {
            Ok(Some(bytes)) => bytes,
            Ok(None) => panic!(
                "{name} has no tokenizer tables: install them from an artifact or the \
                 compile cache, or name a directory of compiled tables in {TABLES_DIR_ENV}"
            ),
            Err(e) => panic!("{name}'s tokenizer tables cannot be installed: {e}"),
        };
        Blob::parse(bytes).unwrap_or_else(|e| panic!("{name}'s tables are unreadable: {e}"))
    }

    /// The tables every load reads: those [`install`](Self::install) supplied,
    /// else the family's file in [`TABLES_DIR_ENV`]'s directory, installed on
    /// first use. `None` when neither has them.
    ///
    /// # Errors
    ///
    /// As [`install_file`](Self::install_file), for a file in the directory
    /// that does not fit the family.
    pub fn tables(&'static self) -> Result<Option<&'static [u8]>, TablesError> {
        if let Some(bytes) = self.lazy.tables.get() {
            return Ok(Some(bytes));
        }
        let Some(path) = self.tables_dir_file().filter(|path| path.is_file()) else {
            return Ok(None);
        };
        self.install_file(&path, false)?;
        Ok(self.lazy.tables.get().copied())
    }

    /// Whether the family has tables to load, installing them from
    /// [`TABLES_DIR_ENV`]'s directory when they are there.
    #[must_use]
    pub fn has_tables(&'static self) -> bool {
        matches!(self.tables(), Ok(Some(_)))
    }

    /// The family's file in the first of [`TABLES_DIR_ENV`]'s directories
    /// that has it, else in the first directory, when the variable is set.
    #[must_use]
    pub fn tables_dir_file(&self) -> Option<std::path::PathBuf> {
        let dirs = std::env::var_os(TABLES_DIR_ENV).filter(|dirs| !dirs.is_empty())?;
        let file = format!("{}.blob", self.artifact.name);
        let mut candidates = std::env::split_paths(&dirs).map(|dir| dir.join(&file));
        let first = candidates.next()?;
        if first.is_file() {
            return Some(first);
        }
        Some(candidates.find(|path| path.is_file()).unwrap_or(first))
    }

    /// Use `tables`, compiled from the checkpoint being served, for every load
    /// of this family in this process.
    ///
    /// The tables are checked against the spec before anything uses them, and
    /// their payload digest is folded unless `already_verified` says something
    /// checked the bytes, such as an artifact's sha256. Installing the
    /// vocabulary already in use is a no-op.
    ///
    /// # Errors
    ///
    /// [`TablesError`] when the bytes are not a blob, fail their digest or the
    /// spec, or a different vocabulary is already installed or loaded.
    pub fn install(
        &'static self,
        tables: &'static [u8],
        already_verified: bool,
    ) -> Result<(), TablesError> {
        let blob = self.checked_blob(tables, already_verified)?;
        let current = *self.lazy.tables.get_or_init(|| tables);
        if std::ptr::eq(current, tables) {
            return Ok(());
        }
        self.agrees_with_installed(current, blob)
    }

    /// [`install`](Self::install) the blob file at `path`, mapped in place.
    /// The mapping is kept only when it becomes the installed tables: a file
    /// that fails its checks or repeats the installed vocabulary is unmapped.
    ///
    /// # Errors
    ///
    /// As [`install`](Self::install), and when the file cannot be mapped.
    pub fn install_file(
        &'static self,
        path: &std::path::Path,
        already_verified: bool,
    ) -> Result<(), TablesError> {
        let mapped = bpe::blob::MappedBlob::open(path).map_err(|source| TablesError::Io {
            family: self.name,
            path: path.to_path_buf(),
            source,
        })?;
        let blob = self.checked_blob(mapped.bytes(), already_verified)?;
        if let Some(&current) = self.lazy.tables.get() {
            return self.agrees_with_installed(current, blob);
        }
        let tables = mapped.leak();
        let current = *self.lazy.tables.get_or_init(|| tables);
        if std::ptr::eq(current, tables) {
            return Ok(());
        }
        // Another thread installed first. This mapping stays mapped, unused:
        // the race is rare and costs one mapping, never a wrong table.
        let blob = Blob::parse(tables).expect("tables parsed above");
        self.agrees_with_installed(current, blob)
    }

    /// `tables` parsed and checked against this spec, their payload digest
    /// folded unless `already_verified`.
    fn checked_blob<'a>(
        &self,
        tables: &'a [u8],
        already_verified: bool,
    ) -> Result<Blob<'a>, TablesError> {
        let family = self.name;
        let blob = Blob::parse(tables).map_err(|source| TablesError::Blob { family, source })?;
        if !already_verified || Blob::verification_requested() {
            blob.verify()
                .map_err(|source| TablesError::Blob { family, source })?;
        }
        self.verify_blob(blob).map_err(TablesError::Spec)?;
        Ok(blob)
    }

    /// `Ok` when `offered` encodes as the `installed` tables do.
    fn agrees_with_installed(
        &self,
        installed: &'static [u8],
        offered: Blob<'_>,
    ) -> Result<(), TablesError> {
        let installed = Blob::parse(installed).expect("installed tables parsed at install");
        if self.same_tables(installed, offered) {
            return Ok(());
        }
        Err(TablesError::Conflict {
            family: self.name,
            installed: vocab_digest(installed),
            offered: vocab_digest(offered),
        })
    }

    /// Whether tables were [`install`](Self::install)ed, from a file or
    /// [`TABLES_DIR_ENV`]'s directory, without looking in the directory.
    #[must_use]
    pub fn has_installed_tables(&self) -> bool {
        self.lazy.tables.get().is_some()
    }

    /// Check freshly compiled tables against this spec, without installing them.
    ///
    /// # Errors
    ///
    /// As [`install`](Self::install), short of a conflict.
    pub fn check_tables(&self, tables: &[u8]) -> Result<(), TablesError> {
        let family = self.name;
        let aligned = Aligned::copy(tables);
        let blob =
            Blob::parse(aligned.bytes()).map_err(|source| TablesError::Blob { family, source })?;
        self.verify_blob(blob).map_err(TablesError::Spec)
    }

    /// Whether `a` and `b` encode alike for this family: one vocabulary, and
    /// the same added tokens once its overrides are layered on. The raw
    /// added-token rows may differ, since a checkpoint can spell an id the
    /// overrides respell anyway. The source digest is left out, since two
    /// spellings of one checkpoint file compile to the same tables.
    fn same_tables(&self, a: Blob<'_>, b: Blob<'_>) -> bool {
        vocab_digest(a) == vocab_digest(b) && self.added_tokens_in(a) == self.added_tokens_in(b)
    }

    /// The artifact's added tokens with [`SpecialsSpec::overrides`] layered
    /// on, by id ascending.
    #[must_use]
    pub fn added_tokens(&'static self) -> Vec<(&'static str, u32, bool)> {
        self.added_tokens_in(self.blob())
    }

    /// [`added_tokens`](Self::added_tokens) as `blob`'s tables would give them.
    #[must_use]
    pub fn added_tokens_in<'a>(&self, blob: Blob<'a>) -> Vec<(&'a str, u32, bool)> {
        let name = self.name;
        let mut added = blob
            .added_tokens()
            .unwrap_or_else(|e| panic!("{name}'s added tokens are unreadable: {e}"));
        for (content, id) in self.specials.overrides.iter().copied().flatten() {
            added.retain(|(_, existing, _)| existing != id);
            added.push((content, *id, true));
        }
        added.sort_unstable_by_key(|(_, id, _)| *id);
        added
    }

    /// What the template `label` understands about reasoning, falling back to
    /// the family's own where the template declares none.
    ///
    /// # Panics
    ///
    /// As [`FamilySpec::template_spec`].
    #[must_use]
    pub fn reasoning_for(&self, label: &str) -> ReasoningSpec {
        self.template_spec(label)
            .reasoning
            .unwrap_or(self.reasoning)
    }

    /// The chat template `label` names.
    ///
    /// # Panics
    ///
    /// When this family's spec lists no such template. Every caller passes a
    /// label from a closed `Flavor` enum or a [`ChatSpec`](super::chat::ChatSpec)
    /// flavor, and `every_flavor_label_resolves_to_a_template` pins that each
    /// one resolves, so the panic is unreachable.
    #[must_use]
    pub fn template_spec(&self, label: &str) -> &'static TemplateSpec {
        self.templates
            .iter()
            .find(|spec| spec.label == label)
            .unwrap_or_else(|| panic!("{} ships no {label:?} chat template", self.name))
    }

    #[must_use]
    pub fn scheme(&self) -> Option<Scheme> {
        match self.segmenter {
            SegmenterSpec::Scheme { scheme, .. } => Some(scheme),
            SegmenterSpec::Words => None,
        }
    }

    /// One past the highest id this family can emit.
    #[must_use]
    pub fn id_upper_bound(&'static self) -> u32 {
        let rows = self.load().num_tokens() as u32;
        let added = self
            .added_tokens()
            .iter()
            .map(|(_, id, _)| id + 1)
            .max()
            .unwrap_or(0);
        rows.max(added)
    }

    /// A flat byte table, or `None` when this family publishes none.
    #[must_use]
    pub fn vocabulary(&'static self) -> Option<&'static Vocabulary> {
        self.publishes_vocabulary
            .then(|| self.lazy.vocabulary.get_or_init(|| self.build_vocabulary()))
    }

    /// Every id's true bytes, from the same rows the encoder emits, so a
    /// grammar mask and the encoder agree by construction.
    fn build_vocabulary(&'static self) -> Vocabulary {
        let tok = self.load();
        let added: HashMap<u32, (&'static str, bool)> = self
            .added_tokens()
            .into_iter()
            .map(|(content, id, special)| (id, (content, special)))
            .collect();
        let registered = matches!(self.specials.source, SpecialsSource::All);
        let upper = self.id_upper_bound();
        let rows = tok.num_tokens() as u32;

        let mut bytes = Vec::new();
        let mut lens = Vec::with_capacity(upper as usize);
        let mut special_ids = Vec::new();
        for id in 0..upper {
            let start = bytes.len();
            match added.get(&id) {
                // A `special: false` added token this family did not register
                // is still a row of the model's own vocabulary, so it decodes.
                Some((content, special)) if registered || *special => {
                    if *special {
                        special_ids.push(id);
                    }
                    bytes.extend_from_slice(&added_token_bytes(content));
                }
                _ if id < rows => self.decoder.append_row(tok, id, &mut bytes),
                _ => {}
            }
            lens.push(
                u32::try_from(bytes.len() - start).expect("a token is far shorter than 4 GiB"),
            );
        }
        Vocabulary::new(bytes, lens, special_ids)
            .unwrap_or_else(|e| panic!("{}'s vocabulary is inconsistent: {e}", self.name))
    }

    /// Check every declaration against the compiled artifact.
    ///
    /// # Errors
    ///
    /// [`SpecError`] naming the [`FamilySpec`] field that disagrees.
    pub fn verify(&'static self) -> Result<(), SpecError> {
        self.verify_blob(self.blob())
    }

    /// [`verify`](Self::verify) against `blob` rather than the tables in use.
    pub(crate) fn verify_blob(&self, blob: Blob<'_>) -> Result<(), SpecError> {
        let err = |field: &'static str, detail: String| SpecError {
            family: self.name,
            field,
            detail,
        };
        let descriptor: &Descriptor = blob
            .descriptor()
            .map_err(|e| err("artifact", format!("has no readable descriptor: {e}")))?;

        let (want_engine, want_path) = match self.engine {
            EngineSpec::Backtracking => (EngineKind::Backtracking as u32, 0),
            EngineSpec::Applicative(PiecePath::Bytes) => (EngineKind::Applicative as u32, 1),
            EngineSpec::Applicative(PiecePath::Chars) => (EngineKind::Applicative as u32, 2),
        };
        if descriptor.engine != want_engine {
            return Err(err(
                "engine",
                format!(
                    "declares {:?} but the artifact compiled to engine {}",
                    self.engine, descriptor.engine
                ),
            ));
        }
        if descriptor.piece_path != want_path {
            return Err(err(
                "engine",
                format!(
                    "declares {:?} but the artifact's decoder implies piece path {}",
                    self.engine, descriptor.piece_path
                ),
            ));
        }

        let fallback = descriptor.flags & FLAG_BYTE_FALLBACK != 0;
        if self.decoder.resolves_byte_fallback() != fallback {
            return Err(err(
                "decoder",
                format!(
                    "declares byte fallback {} but the artifact sets it {fallback}",
                    self.decoder.resolves_byte_fallback()
                ),
            ));
        }
        if self.decoder.undoes_metaspace() != (self.normalizer == Normalizer::Metaspace) {
            return Err(err(
                "decoder",
                "undoes the metaspace marker only for the normalizer that writes it".to_string(),
            ));
        }

        // A tiktoken rank file cannot say what normalizes its input, so the
        // spec stands alone; a `tokenizer.json` says, and the two must agree.
        if let Some(declared) = blob.text(Section::NormalizerName)
            && declared != self.normalizer.artifact_name()
        {
            return Err(err(
                "normalizer",
                format!(
                    "declares {:?} but the artifact declares {declared:?}",
                    self.normalizer.artifact_name()
                ),
            ));
        }

        match self.segmenter {
            SegmenterSpec::Scheme { scheme, pattern } => {
                same_pattern(pattern, &scheme.to_regex())
                    .map_err(|detail| err("segmenter", detail))?;
                if let Some(declared) = blob.text(Section::PretokenizerPattern)
                    && declared != pattern
                {
                    return Err(err(
                        "segmenter",
                        format!(
                            "carries `{pattern}` but the artifact's pre-tokenizer is `{declared}`"
                        ),
                    ));
                }
            }
            SegmenterSpec::Words => {
                if self.normalizer != Normalizer::Metaspace {
                    return Err(err(
                        "segmenter",
                        "cuts at word starts, which only the metaspace normalizer marks"
                            .to_string(),
                    ));
                }
            }
        }

        let added = self.added_tokens_in(blob);
        let mut ids = HashSet::with_capacity(added.len());
        for (content, id, _) in &added {
            if content.is_empty() {
                return Err(err("specials", format!("gives id {id} an empty name")));
            }
            if !ids.insert(*id) {
                return Err(err("specials", format!("names id {id} twice")));
            }
        }
        for (content, id) in self.specials.overrides.iter().copied().flatten() {
            if !ids.contains(id) {
                return Err(err(
                    "specials",
                    format!("renames {content} to id {id}, which the layering lost"),
                ));
            }
        }
        let registered: HashSet<u32> = added
            .iter()
            .filter(|(_, _, special)| {
                matches!(self.specials.source, SpecialsSource::All) || *special
            })
            .map(|(_, id, _)| *id)
            .collect();
        if let Some(bos) = self.prompt_bos
            && !added
                .iter()
                .any(|(content, id, _)| *content == bos && registered.contains(id))
        {
            return Err(err(
                "prompt_bos",
                format!("names {bos}, which is not one of this family's specials"),
            ));
        }
        if let Some(id) = self
            .preserved
            .ids
            .iter()
            .find(|id| !registered.contains(id))
        {
            return Err(err(
                "preserved",
                format!("keeps id {id}, which is not one of this family's specials"),
            ));
        }
        Ok(())
    }
}

/// Whether two patterns are the same pattern: arm by arm through `regex_syntax`
/// HIR, so two spellings of a class agree. The look-ahead arm has no HIR, so it
/// is compared as text.
fn same_pattern(artifact: &str, emitted: &str) -> Result<(), String> {
    let (want, got) = (split_arms(artifact), split_arms(emitted));
    if want.len() != got.len() {
        return Err(format!(
            "declares a scheme emitting {} arms where the pattern has {}: `{emitted}` against \
             `{artifact}`",
            got.len(),
            want.len()
        ));
    }
    for (i, (want, got)) in want.iter().zip(&got).enumerate() {
        let same = if *want == LOOKAHEAD_ARM || *got == LOOKAHEAD_ARM {
            want == got
        } else {
            match (regex_syntax::parse(want), regex_syntax::parse(got)) {
                (Ok(want), Ok(got)) => want == got,
                _ => want == got,
            }
        };
        if !same {
            return Err(format!(
                "declares a scheme whose arm {i} is `{got}` where the pattern has `{want}`"
            ));
        }
    }
    Ok(())
}

impl Decoder {
    fn append_row(self, tok: &Tokenizer, id: u32, out: &mut Vec<u8>) {
        let start = out.len();
        if self.resolves_byte_fallback() {
            // The engine's own row decode turns a `<0xHH>` row into its byte.
            tok.decode_token_into(id, out);
        } else {
            out.extend_from_slice(tok.token_bytes(id));
        }
        if self.undoes_metaspace() {
            undo_metaspace(out, start);
        }
    }
}

const METASPACE: &[u8] = "\u{2581}".as_bytes();

/// Replace the metaspace markers in `out[start..]` with spaces, on bytes: a
/// byte-fallback token is one byte and need not be UTF-8.
fn undo_metaspace(out: &mut Vec<u8>, start: usize) {
    if !out[start..]
        .windows(METASPACE.len())
        .any(|w| w == METASPACE)
    {
        return;
    }
    let raw: Vec<u8> = out.split_off(start);
    let mut i = 0;
    while i < raw.len() {
        if raw[i..].starts_with(METASPACE) {
            out.push(b' ');
            i += METASPACE.len();
        } else {
            out.push(raw[i]);
            i += 1;
        }
    }
}

impl Tokenizer {
    /// Build the tokenizer a [`FamilySpec`] describes -- the only constructor
    /// production uses, and it branches on no family.
    #[must_use]
    pub fn from_spec(spec: &'static FamilySpec) -> Self {
        // Release trusts `every_family_spec_matches_its_artifact` instead.
        if cfg!(debug_assertions)
            && let Err(e) = spec.verify()
        {
            panic!("{e}");
        }
        let blob = spec.blob();
        let name = spec.name;

        let applicative = || {
            ApplicativeBpe::from_blob(&blob)
                .unwrap_or_else(|e| panic!("{name}'s blob is not an applicative engine: {e}"))
        };
        let (engine, pre) = match spec.segmenter {
            SegmenterSpec::Words => {
                let bpe = applicative();
                let split = WordSplit::from_vocabulary(&bpe);
                (
                    AnyEngine::Applicative(Arc::new(bpe)),
                    Pretokenizer::words(split),
                )
            }
            SegmenterSpec::Scheme { scheme, pattern } => {
                let engine = match spec.engine {
                    EngineSpec::Backtracking => {
                        AnyEngine::Backtracking(BytePairEncoding::from_blob(&blob).unwrap_or_else(
                            |e| panic!("{name}'s blob is not a backtracking engine: {e}"),
                        ))
                    }
                    EngineSpec::Applicative(_) => AnyEngine::from(applicative()),
                };
                let pre = Pretokenizer::from_scheme(pattern, scheme).unwrap_or_else(|e| {
                    panic!("{name}'s checkpoint pattern does not compile: {e}")
                });
                (engine, pre)
            }
        };

        let added = spec.added_tokens();
        let preserved = spec.preserved.resolve(&added);
        let registered = added
            .iter()
            .filter(|(_, _, special)| {
                matches!(spec.specials.source, SpecialsSource::All) || *special
            })
            .map(|(content, id, _)| ((*content).to_string(), *id));

        let mut tokenizer = Self::over(engine, Some(pre), spec.normalizer, spec.decoder);
        tokenizer
            .set_special_tokens(registered)
            .unwrap_or_else(|e| panic!("{name}'s special tokens do not build: {e:?}"));
        tokenizer.preserve_special_ids(preserved);
        tokenizer
    }
}

/// The vocabulary a blob's tables encode, from its descriptor.
fn vocab_digest(blob: Blob<'_>) -> u64 {
    blob.descriptor().map_or(0, |d| d.vocab_digest)
}

/// A copy of some bytes starting on a [`bpe::blob::ALIGN`] boundary, which
/// [`Blob::parse`] requires and a `Vec<u8>` does not promise.
struct Aligned {
    lines: Vec<Line>,
    len: usize,
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Line([u8; bpe::blob::ALIGN]);

impl Aligned {
    fn copy(bytes: &[u8]) -> Self {
        let mut lines = vec![Line([0; bpe::blob::ALIGN]); bytes.len().div_ceil(bpe::blob::ALIGN)];
        for (line, chunk) in lines.iter_mut().zip(bytes.chunks(bpe::blob::ALIGN)) {
            line.0[..chunk.len()].copy_from_slice(chunk);
        }
        Self {
            lines,
            len: bytes.len(),
        }
    }

    fn bytes(&self) -> &[u8] {
        let whole: &[[u8; bpe::blob::ALIGN]] =
            // SAFETY: `Line` is `repr(C)` over one `[u8; ALIGN]`, so a slice of
            // lines is a slice of byte arrays of the same length.
            unsafe { std::slice::from_raw_parts(self.lines.as_ptr().cast(), self.lines.len()) };
        &whole.as_flattened()[..self.len]
    }
}

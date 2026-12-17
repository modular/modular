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
//! Each family's tables, compiled from a checkpoint's own files, encode as the
//! vendored tables do.
//!
//! Every fast-path model of `testdata/models.json` whose tokenizer files are on
//! disk is compiled with its family's [`Recipe`](tokenizer_core::tables::Recipe)
//! and compared with the tables built from the vendored data: the same
//! sections, the same descriptor bar the source digest, and the same added
//! tokens once the family's overrides are layered on. Files are read from
//! `$TOKENIZER_CHECKPOINTS/<org>__<repo>/`, else from the Hugging Face cache;
//! a model with neither is listed and skipped, as the other HF suites do.

use std::path::{Path, PathBuf};

use bpe::{
    Blob,
    blob::{Descriptor, Section},
};
use tokenizer_core::{
    FamilySpec,
    tables::{self, CheckpointFiles},
};

/// Every section but the descriptor and the added tokens, which are compared
/// field by field and after the family's overrides.
const SECTIONS: &[Section] = &[
    Section::TokenBytes,
    Section::TokenStarts,
    Section::IndexSlots,
    Section::PairTags,
    Section::PairEntries,
    Section::SplitTable,
    Section::NextPrefix,
    Section::AutomatonLongest,
    Section::AutomatonOverlapping,
    Section::AutomatonOverlappingRev,
    Section::ByteSymbols,
    Section::ByteFallback,
    Section::AsciiSymbols,
    Section::NormalizerName,
    Section::PretokenizerPattern,
];

#[test]
fn every_cached_checkpoint_compiles_to_its_vendored_tables() {
    let mut compared = Vec::new();
    let mut skipped = Vec::new();
    let mut failures = Vec::new();
    for case in tokenizer_testdata::models::all() {
        let Some((spec, _)) = FamilySpec::detect(&case.name) else {
            continue;
        };
        let Some(files) = checkpoint_files(&case.repo, spec) else {
            skipped.push(case.repo);
            continue;
        };
        match compare(spec, &files) {
            Ok(()) => compared.push(case.repo),
            Err(e) => failures.push(format!("{} ({}): {e}", case.repo, spec.name)),
        }
    }
    eprintln!("compared {}: {compared:?}", compared.len());
    eprintln!(
        "skipped {} with no tokenizer files on disk: {skipped:?}",
        skipped.len()
    );
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

fn compare(spec: &'static FamilySpec, files: &CheckpointFiles) -> Result<(), String> {
    let compiled = tables::compile(spec, files).map_err(|e| e.to_string())?;
    let compiled = aligned(&compiled);
    let ours = Blob::parse(compiled).map_err(|e| e.to_string())?;
    let vendored = spec.blob();

    let (a, b): (&Descriptor, &Descriptor) = (
        ours.descriptor().map_err(|e| e.to_string())?,
        vendored.descriptor().map_err(|e| e.to_string())?,
    );
    let fields = |d: &Descriptor| {
        (
            d.engine,
            d.piece_path,
            d.flags,
            d.token_count,
            d.index_len,
            d.pair_len,
            d.vocab_digest,
            d.vocab_fingerprint,
        )
    };
    if fields(a) != fields(b) {
        return Err(format!(
            "descriptor differs: compiled {:?}, vendored {:?}",
            fields(a),
            fields(b)
        ));
    }
    for &kind in SECTIONS {
        if ours.bytes_of(kind) != vendored.bytes_of(kind) {
            return Err(format!("section {kind:?} differs"));
        }
    }
    let (ours, vendored) = (spec.added_tokens_in(ours), spec.added_tokens_in(vendored));
    if ours != vendored {
        let only = |a: &[(&str, u32, bool)], b: &[(&str, u32, bool)]| {
            a.iter()
                .filter(|t| !b.contains(t))
                .take(3)
                .map(|(content, id, special)| format!("{content}={id}/{special}"))
                .collect::<Vec<_>>()
        };
        return Err(format!(
            "added tokens differ: {} compiled, {} vendored; only compiled {:?}, only vendored {:?}",
            ours.len(),
            vendored.len(),
            only(&ours, &vendored),
            only(&vendored, &ours)
        ));
    }
    // A process that loaded the vendored tables must accept the checkpoint's
    // own over them: the two encode alike once the family's overrides apply.
    let _ = spec.load();
    spec.install(compiled, false).map_err(|e| e.to_string())
}

fn checkpoint_files(repo: &str, spec: &FamilySpec) -> Option<CheckpointFiles> {
    let mut files = CheckpointFiles::default();
    for name in spec.artifact.recipe.files() {
        files = files.with(name, find(repo, name)?);
    }
    Some(files)
}

fn find(repo: &str, name: &str) -> Option<PathBuf> {
    if let Some(root) = std::env::var_os("TOKENIZER_CHECKPOINTS") {
        let path = Path::new(&root).join(repo.replace('/', "__")).join(name);
        if path.is_file() {
            return Some(path);
        }
    }
    let hub = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::var_os("HF_HOME")
                .map(|home| PathBuf::from(home).join("hub"))
                .or_else(|| {
                    std::env::var_os("HOME")
                        .map(|h| PathBuf::from(h).join(".cache/huggingface/hub"))
                })
        })?;
    let snapshots = hub
        .join(format!("models--{}", repo.replace('/', "--")))
        .join("snapshots");
    std::fs::read_dir(snapshots)
        .ok()?
        .filter_map(Result::ok)
        .map(|snapshot| snapshot.path().join(name))
        .find(|path| path.is_file())
}

/// A compiled `Vec<u8>` starts wherever the allocator put it, and a blob
/// parses only from a 64-byte boundary.
fn aligned(bytes: &[u8]) -> &'static [u8] {
    let raw: &'static mut [u8] = Box::leak(vec![0u8; bytes.len() + 64].into_boxed_slice());
    let skip = (64 - raw.as_ptr() as usize % 64) % 64;
    raw[skip..skip + bytes.len()].copy_from_slice(bytes);
    &raw[skip..skip + bytes.len()]
}

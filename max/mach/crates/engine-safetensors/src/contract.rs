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
//! Cross-check the weights Mach supplies against the contract the MEF was
//! compiled against.
//!
//! The host-origin weight path hands MAX a bare `(name, pointer)` table: no
//! dtype, no shape, no byte length (`engine-rt/src/runtime_bridge.rs`,
//! `M_newWeightsRegistry`). MAX then reads `elems x mef_dtype_width` bytes
//! from each pointer. When the MEF's declared width disagrees with the
//! checkpoint's stored width, the read runs off the end of the intended tensor
//! — and because the safetensors parser *guarantees* a fully contiguous data
//! region, it lands inside a plausible neighbouring tensor rather than
//! faulting. The model then produces fluent, wrong output with every existing
//! check green.
//!
//! `gen_mef --weight-registry` already records the other half of the contract:
//! every external-constant name the compiled graphs resolve at init, with the
//! dtype and shape MAX resolved it at. This module reads that sidecar and
//! diffs it against what the loader is about to supply, so a width or extent
//! disagreement is a boot failure naming the tensor instead of a silent
//! misread.
//!
//! Sidecar shape, path and hash binding mirror `gen_mef --input-spec` (see
//! `engine_core::config::check_mef_runtime_shapes`): `<mef>.weight-registry.json`,
//! bound by `mef_sha256` so a manifest left over from a different export at
//! the same path is refused rather than trusted.

use std::{
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
};

pub use engine_core::dtype::{canonical_dtype, dtype_bits};
use serde::Deserialize;

/// Suffixes that carry a quantized checkpoint's calibration. A scale the graph
/// never reads means the tensor it calibrates is being read at the wrong
/// precision — MAX's export-time gate calls that "not a degradation, a
/// different model" (`qwen3_5/model.py`). Mach cannot know which layer would
/// have consumed it, so it reports rather than refuses; see
/// [`ContractReport::unconsumed_scales`].
const SCALE_SUFFIXES: &[&str] = &[".weight_scale", ".weight_scale_2", ".input_scale"];

/// Dtype spellings that mean "an 8-bit FLOAT", i.e. a storage format whose
/// values are meaningless without a scale. Deliberately excludes `U8` / `uint8`:
/// packed NVFP4 and ordinary byte tensors are both spelled that way, so keying
/// on them would fire on every expert weight.
const FP8_FLOAT_DTYPES: &[&str] = &[
    "f8_e5m2",
    "f8_e4m3",
    "f8_e8m0",
    "f8_e4m3fnuz",
    "f8_e5m2fnuz",
    "float8_e4m3fn",
    "float8_e4m3fnuz",
    "float8_e5m2",
    "float8_e5m2fnuz",
    "float8_e8m0fnu",
];

/// The logical table a `<table>.shard_<N>` stem is one storage shard of: the
/// shards share the table's one scale (Qwen3.8-Flash-Next's PLE n-gram table,
/// 128 shards under one `weight_scale`).
fn sharded_table_stem(stem: &str) -> Option<&str> {
    let (table, shard) = stem.rsplit_once(".shard_")?;
    shard.parse::<usize>().ok().map(|_| table)
}

/// Whether `dtype` names an 8-bit float. Normalizes the spelling the same way
/// [`dtype_bits`] does, so `DType.float8_e4m3fn` and `F8_E4M3` both match.
fn is_fp8_float(dtype: &str) -> bool {
    let d = dtype
        .rsplit_once('.')
        .map_or(dtype, |(_, name)| name)
        .trim()
        .to_ascii_lowercase();
    FP8_FLOAT_DTYPES.contains(&d.as_str())
}

/// Sidecar path for `mef_path`: `<stem>.weight-registry.json`, as for
/// `input-spec.json` and `transient-profile.json`.
#[must_use]
pub fn weight_contract_path(mef_path: &str) -> PathBuf {
    std::path::Path::new(mef_path).with_extension("weight-registry.json")
}

/// One external constant the compiled graphs resolve at init.
#[derive(Clone, Debug, Deserialize)]
pub struct ContractEntry {
    /// Dtype MAX resolved the weight at, in whatever spelling the exporter
    /// wrote. [`dtype_bits`] normalizes it.
    pub dtype: String,
    pub shape: Vec<usize>,
    /// Where the graph declares the constant: `cpu` for a host-origin
    /// weight, `gpu:<i>` for one read in place from GPU `i`. Absent from
    /// contracts that predate per-shard residency.
    #[serde(default)]
    pub device: Option<String>,
}

impl ContractEntry {
    /// Byte length MAX will read through this weight's pointer, or `None` when
    /// the dtype spelling is not recognized.
    #[must_use]
    pub fn byte_len(&self) -> Option<usize> {
        let bits = dtype_bits(&self.dtype)?;
        let elems: usize = self.shape.iter().copied().try_fold(1usize, |a, d| {
            // A registry naming a shape whose product overflows `usize` is
            // malformed, not merely large; fall through to the unknown path.
            a.checked_mul(d)
        })?;
        // Sub-byte dtypes round up, matching the parser's own
        // `ceil(elems * bits / 8)`.
        Some(elems.checked_mul(bits)?.div_ceil(8))
    }
}

/// The `gen_mef --weight-registry` contract, after hash binding.
#[derive(Clone, Debug, Deserialize)]
pub struct WeightContract {
    #[serde(default)]
    pub model: String,
    /// The exact entry count the exporter declared alongside `weights`.
    /// `gen_mef` records `len(merged)`; a contract whose declared count
    /// disagrees with the entries it parses is malformed, not merely
    /// miscounted — the registry is the authority on which names the
    /// graphs resolve, and a silent collapse there is exactly the
    /// missing/extra-name failure this module exists to catch.
    #[serde(default)]
    pub num_weights: Option<u64>,
    /// sha256 of the MEF this contract describes.
    pub mef_sha256: String,
    /// The attention TP degree the MEF was exported at
    /// (`n_devices / data_parallel_degree`). Contracts that predate the
    /// field deserialize to `None`; one that requires a fused,
    /// TP-interleaved leaf must carry it, so a runtime of a different
    /// degree is refused rather than allowed to interleave at the wrong
    /// mesh (the registry check itself is name- and byte-keyed only).
    #[serde(default)]
    pub attention_tp_degree: Option<usize>,
    /// The checkpoint's shard digests the export recorded: shard file name
    /// → sha256 of its bytes, as the pipeline-stage manifest records them
    /// (`checkpoint_weights_sha256`). Empty on contracts that predate
    /// shard recording — the boot then verifies no shard and the identity
    /// folds the [`UNRECORDED_SHARDS`] marker in their place.
    #[serde(default)]
    pub checkpoint_weights_sha256: BTreeMap<String, String>,
    pub weights: HashMap<String, ContractEntry>,
}

/// Folded into [`WeightContract::checkpoint_identity_digest`] in place of
/// shard digests by a contract that records none — plain text, so the line
/// never collides with a `shard.` one — keeping such an export's identity
/// distinct from every recorded checkpoint's, the same marker the
/// pipeline-stage manifest folds (engine-pp's `UNRECORDED_SHARDS`).
const UNRECORDED_SHARDS: &str = "unrecorded-shards";

impl WeightContract {
    /// SHA-256 over the checkpoint-derived content of the contract: the
    /// model name, every weight's name, dtype, shape and device (sorted by
    /// name), and the recorded shard digests — `shard.<name>=<sha256>` in
    /// `BTreeMap` order, the same canonical lines the pipeline-stage
    /// manifest's `checkpoint_identity_digest` folds. A contract that
    /// records no shards folds the [`UNRECORDED_SHARDS`] marker in their
    /// place, so its identity keys apart from every recorded checkpoint's.
    /// The registry-only base [`Self::binding_identity_digest`] folds
    /// beside the MEF binding; private so no future term can fold the
    /// registry half without the binding by mistake.
    #[must_use]
    fn checkpoint_identity_digest(&self) -> String {
        use std::fmt::Write as _;

        use sha2::{Digest, Sha256};
        let mut canonical = format!("model={}\n", self.model);
        let mut names: Vec<&String> = self.weights.keys().collect();
        names.sort_unstable();
        for name in names {
            let entry = &self.weights[name];
            let _ = writeln!(
                canonical,
                "{name} dtype={} shape={:?} device={}",
                entry.dtype,
                entry.shape,
                entry.device.as_deref().unwrap_or("-")
            );
        }
        if self.checkpoint_weights_sha256.is_empty() {
            let _ = writeln!(canonical, "shards={UNRECORDED_SHARDS}");
        } else {
            for (shard, digest) in &self.checkpoint_weights_sha256 {
                let _ = writeln!(canonical, "shard.{shard}={digest}");
            }
        }
        format!("{:x}", Sha256::digest(canonical.as_bytes()))
    }

    /// SHA-256 over [`Self::checkpoint_identity_digest`] plus this MEF's
    /// binding hash: the identity the dKV store hash folds (v5) for both
    /// MEF-bound terms — the complete engine's target term and the vision
    /// encoder term (DISTINF-799). The two sit on separate canonical-form
    /// lines, so the one digest needs no domain separation.
    ///
    /// What the fold covers: the recorded registry and the recorded shard
    /// digests beside the MEF's exact bytes, so a re-export whose MEF moved
    /// — a graph change, a compiler or toolchain bump, a pure recompile
    /// with them — rekeys at an unchanged registry, and a fine-tune at
    /// identical shapes rekeys through the shard digests its re-export
    /// records: the exact revision classes a registry-only digest kept
    /// silent on. A recompile republishes the share each time; that is
    /// the stated trade of the coverage. A contract that records no
    /// shards folds the [`UNRECORDED_SHARDS`] marker rather than claiming
    /// bytes no load verified.
    ///
    /// The digests are only meaningful once a load verified them:
    /// [`Self::verify_checkpoint_shards`] refuses a checkpoint whose bytes
    /// disagree, so callers fold this only over the contract their load
    /// checked (the same captured-at-load discipline the vision term
    /// uses).
    ///
    /// Folding the binding costs no extra hash: `read_weight_contract`
    /// already computed it to bind the sidecar, so any contract that
    /// reaches this call names the exact bytes it describes.
    #[must_use]
    pub fn binding_identity_digest(&self) -> String {
        use sha2::{Digest, Sha256};

        let composite = format!(
            "registry={}\nmef_sha256={}\n",
            self.checkpoint_identity_digest(),
            self.mef_sha256
        );
        format!("{:x}", Sha256::digest(composite.as_bytes()))
    }

    /// Verifies the recorded shard digests against the checkpoint the load
    /// reads: `weights_path` (a directory, or one shard file) must hold
    /// exactly the recorded shard set — every `*.safetensors` file the
    /// loader opens, and no other — each file's bytes at its recorded
    /// sha256 ([`verify_shards`], the rule every shard record shares).
    /// A contract that records no shards verifies nothing; `Ok(0)` says
    /// the load's shards went unchecked, not that they agreed.
    ///
    /// The cost, stated plainly, because the pass is expensive enough to
    /// gate: it re-reads every shard from storage, and only its caller's
    /// gate — the dKV tier attaching, the only consumer of the identity —
    /// keeps it off the boots that do not need it. Even on a warm page
    /// cache it is up to [`SHARD_HASH_THREADS`] cores of SHA-256 over the
    /// full checkpoint (the stage tier measured one thread at about
    /// 130 MB/s over M3.1's 236 GB checkpoint, so the pool hashes at
    /// about 2 GB/s and a 165 GB checkpoint costs on the order of one to
    /// two minutes); a checkpoint larger than the page cache — exactly the
    /// hundreds-of-GiB ones this record targets — pays a second full
    /// storage pass, not a free re-read of cached bytes.
    ///
    /// The check re-opens each shard by path; it does not hash the bytes
    /// through the loader's own mapping (`SafeTensorsFile` keeps its mmap
    /// private). A mapping pins the inode it served, so a shard replaced
    /// by atomic rename between the load and this read verifies bytes the
    /// engine is not serving — the one window this check leaves open. It
    /// is minutes wide on large checkpoints, it needs a same-instant
    /// republish of shards and sidecar, and on the gates above it exists
    /// only on the boots whose tier attached.
    ///
    /// # Errors
    /// A malformed recorded digest, a shard set that disagrees with the
    /// recorded one, an unreadable shard, or one whose bytes hash
    /// differently — the refusal every caller turns into a dKV tier
    /// skip (never a boot exit), since the identity that would be folded
    /// from the contract then describes a checkpoint the engine is not
    /// serving.
    pub fn verify_checkpoint_shards(&self, weights_path: &Path) -> Result<usize, String> {
        if self.checkpoint_weights_sha256.is_empty() {
            return Ok(0);
        }
        for digest in self.checkpoint_weights_sha256.values() {
            check_digest_form(digest)?;
        }
        // A single-file checkpoint names the one shard the loader opens, so
        // its set is that file alone, not the directory's.
        if weights_path.is_file() {
            let root = weights_path.parent().unwrap_or(weights_path);
            let name = weights_path
                .file_name()
                .ok_or_else(|| {
                    format!(
                        "{}: cannot read the checkpoint the weight-registry contract records",
                        weights_path.display()
                    )
                })?
                .to_string_lossy()
                .into_owned();
            if self.checkpoint_weights_sha256.len() != 1
                || !self.checkpoint_weights_sha256.contains_key(name.as_str())
            {
                return Err(format!(
                    "{} names one shard the weight-registry contract does not record exactly",
                    weights_path.display(),
                ));
            }
            let recorded = &self.checkpoint_weights_sha256[name.as_str()];
            verify_one_shard(root, &name, recorded, "the weight-registry contract")?;
            return Ok(1);
        }
        verify_shards(
            weights_path,
            &self.checkpoint_weights_sha256,
            "the weight-registry contract",
        )
        .map_err(|err| contract_moved_advice(&err))
    }
}

/// The refusal advice every weight-registry shard mismatch carries: the
/// record and the MEF travel together, so a disagreement between them is
/// cured by re-exporting the pair.
fn contract_moved_advice(err: &str) -> String {
    format!(
        "{err}; the checkpoint moved under its MEF, so re-export it with gen_mef \
             --weight-registry"
    )
}

/// Threads hashing checkpoint shards; the reads are independent, so the
/// bound is the disk. The stage tier measured one thread at about 30
/// minutes over M3.1's 236 GB checkpoint (about 130 MB/s).
pub(crate) const SHARD_HASH_THREADS: usize = 16;

/// Runs `check` over `items` on up to [`SHARD_HASH_THREADS`] threads and
/// returns the first error in item order.
///
/// # Errors
/// The first `check` failure in item order, or a panic message if a
/// hashing thread panics.
pub fn check_in_parallel<T: Sync>(
    items: &[T],
    check: impl Fn(&T) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut outcomes: Vec<(usize, Result<(), String>)> = std::thread::scope(|scope| {
        let workers = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(SHARD_HASH_THREADS)
            .min(items.len())
            .max(1);
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        let Some(item) = items.get(i) else {
                            break;
                        };
                        done.push((i, check(item)));
                    }
                    done
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|handle| handle.join().expect("shard hashing thread panicked"))
            .collect()
    });
    outcomes.sort_unstable_by_key(|(i, _)| *i);
    outcomes.into_iter().try_for_each(|(_, outcome)| outcome)
}

/// Checks that `root` holds exactly `digests`' safetensors shards — every
/// `*.safetensors` file directly under `root`, and no other — each file's
/// bytes at its recorded sha256, hashed on up to [`SHARD_HASH_THREADS`]
/// threads. The one rule every checkpoint-shard record shares: the
/// pipeline-stage manifest's boot, the PP decode import and the
/// weight-registry sidecar's load all verify through here.
///
/// `what` names the record the error text quotes ("the pipeline
/// manifest", "the weight-registry contract", ...). Returns the number of
/// shards verified.
///
/// # Errors
/// An unreadable directory, a malformed recorded digest, a shard set that
/// disagrees with the record, or one whose bytes hash differently.
pub fn verify_shards(
    root: &Path,
    digests: &BTreeMap<String, String>,
    what: &str,
) -> Result<usize, String> {
    let shards = shard_set(root)?;
    for digest in digests.values() {
        check_digest_form(digest)?;
    }
    if !digests.keys().eq(shards.iter()) {
        return Err(format!(
            "{} holds {} safetensors shard(s) that {what} does not record exactly",
            root.display(),
            shards.len(),
        ));
    }
    let entries: Vec<(&String, &String)> = digests.iter().collect();
    check_in_parallel(&entries, |&(name, digest)| {
        verify_one_shard(root, name, digest, what)
    })?;
    Ok(digests.len())
}

/// Every `*.safetensors` file directly under `root`, sorted, as the weight
/// loader opens them.
///
/// # Errors
/// An unreadable directory.
fn shard_set(root: &Path) -> Result<Vec<String>, String> {
    if !root.is_dir() {
        return Err(format!(
            "{}: no checkpoint directory to read shards from",
            root.display()
        ));
    }
    let mut names: Vec<String> = std::fs::read_dir(root)
        .map_err(|e| format!("{}: {e}", root.display()))?
        .filter_map(Result::ok)
        .map(|entry| entry.file_name().to_string_lossy().into_owned())
        .filter(|name| name.ends_with(".safetensors"))
        .collect();
    names.sort();
    Ok(names)
}

/// One shard's digest check over the file's full bytes.
///
/// # Errors
/// An unreadable shard, or one whose digest disagrees with the record.
fn verify_one_shard(root: &Path, name: &str, recorded: &str, what: &str) -> Result<(), String> {
    let path = root.join(name);
    let digest = engine_core::mef_hash::mef_sha256(
        path.to_str()
            .ok_or_else(|| format!("{}: the shard path is not UTF-8", path.display()))?,
    )?;
    if digest != recorded {
        return Err(format!(
            "checkpoint shard {} does not match the sha256 that {what} records",
            path.display(),
        ));
    }
    Ok(())
}

/// A recorded digest must be a SHA-256 hex string in the lowercase form
/// every writer emits and the comparison in [`verify_one_shard`] expects;
/// anything else is a malformed record, never a checkpoint mismatch.
fn check_digest_form(digest: &str) -> Result<(), String> {
    if digest.len() != 64
        || !digest
            .bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
    {
        return Err(format!(
            "a recorded shard digest ({digest:?}) is not a lowercase SHA-256 hex string"
        ));
    }
    Ok(())
}

/// One weight Mach is about to hand MAX, with the metadata the pointer table
/// drops.
#[derive(Clone, Copy, Debug)]
pub struct SuppliedWeight<'a> {
    pub name: &'a str,
    /// safetensors dtype string, post-adaptation.
    pub dtype: &'a str,
    pub shape: &'a [usize],
    /// Bytes actually behind the pointer.
    pub byte_len: usize,
}

/// The same view over an adapted weight set. The adaptation's output is what
/// MAX sees, so the check must run on it rather than on the raw header: a
/// bf16-to-f32 upcast changes both the dtype and the byte length.
#[must_use]
pub fn supplied_from_adapted<'a>(
    adapted: &'a [crate::AdaptedWeight<'_>],
) -> Vec<SuppliedWeight<'a>> {
    adapted
        .iter()
        .map(|w| SuppliedWeight {
            name: w.name.as_str(),
            dtype: w.dtype.as_str(),
            shape: w.shape.as_slice(),
            byte_len: w.bytes.len(),
        })
        .collect()
}

/// What the check confirmed, for the boot log.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ContractReport {
    /// Contract entries matched against a supplied weight.
    pub checked: usize,
    /// Supplied weights the contract does not name. Benign in general — MAX
    /// resolves the names it wants and ignores the rest — except for scales.
    pub unused: usize,
    /// Unused weights whose names end in a [`SCALE_SUFFIXES`] entry, i.e. the
    /// calibration-dropped case.
    pub unconsumed_scales: Vec<String>,
    /// Contract entries whose dtype spelling this crate does not know, so
    /// their width could not be checked.
    pub unknown_dtypes: Vec<String>,
    /// Contract entries whose supplied weight has the MEF's byte extent but
    /// not its shape. MAX reads the right number of bytes, but a layout-
    /// bearing shape can still describe different bytes: row-major expert
    /// scales declared over the kernel's interleaved stack.
    pub reshaped: Vec<String>,
    /// FP8-stored weights whose contract also DECLARES a scale constant.
    ///
    /// Declaration, not use. Measured, because the stronger reading is the
    /// tempting one: an export with the in-graph multiply deleted from
    /// `_dequantize` produced a weight registry name-identical to the correct
    /// one — 295,945 entries either side, the scale present in both — because
    /// `gen_mef --weight-registry` captures the Python state dict handed to
    /// `init_all`, and the scale `Weight` is declared whenever the table is FP8
    /// regardless of whether the graph reads it. The signature does exist, but
    /// only in the compiled artifact: the correct MEF contains the constant's
    /// name once and the corrupted one zero times, MAX having eliminated the
    /// dead constant. Nothing on this path sees that.
    ///
    /// So this list is a weak positive, useful as a "the exporter modelled this
    /// table as scaled at all" statement, and NOT evidence that the dequant
    /// happens. Only a numerical test on the un-normalized PLE output can say
    /// that — the scale cancels through `norm_key`, `norm_conv` and the gate.
    pub fp8_weights_with_scale: Vec<String>,
}

/// Diff `supplied` against `contract` by name, dtype and shape, with no
/// tolerance: the check for a set whose every tensor the MEF must declare
/// exactly as supplied, such as a vision tower's.
///
/// Unlike [`check_weights_against_contract`], a same-width dtype relabel or a
/// reshape at the same byte extent is refused, as is an unknown dtype. With
/// `exhaustive`, every supplied name must also be declared: set it when
/// `supplied` is exactly what the MEF binds (an adaptation's output), and
/// clear it for a rename-only load that hands MAX the whole checkpoint and
/// lets it pick its names.
///
/// # Errors
/// Every missing, extra, duplicated or mismatched weight, in one message.
pub fn check_weights_exactly(
    contract: &WeightContract,
    supplied: &[SuppliedWeight<'_>],
    exhaustive: bool,
) -> Result<usize, String> {
    let mut by_name: HashMap<&str, &SuppliedWeight<'_>> = HashMap::with_capacity(supplied.len());
    let mut duplicated: Vec<&str> = Vec::new();
    let mut extra: Vec<&str> = Vec::new();
    for w in supplied {
        let declared = contract.weights.contains_key(w.name);
        if by_name.insert(w.name, w).is_some() && declared {
            duplicated.push(w.name);
        }
        if exhaustive && !declared {
            extra.push(w.name);
        }
    }

    let mut names: Vec<&String> = contract.weights.keys().collect();
    names.sort_unstable();
    let mut missing: Vec<&str> = Vec::new();
    let mut mismatched: Vec<String> = Vec::new();
    for name in names {
        let entry = &contract.weights[name];
        let Some(w) = by_name.get(name.as_str()) else {
            missing.push(name);
            continue;
        };
        let declared = canonical_dtype(&entry.dtype);
        if declared.is_none()
            || declared != canonical_dtype(w.dtype)
            || entry.shape != w.shape
            || entry.byte_len() != Some(w.byte_len)
        {
            mismatched.push(format!(
                "{name}: MEF declares dtype={} shape={:?}, Mach supplies dtype={} shape={:?} \
                 ({} bytes)",
                entry.dtype, entry.shape, w.dtype, w.shape, w.byte_len,
            ));
        }
    }

    let mut problems: Vec<String> = Vec::new();
    for (what, list) in [
        ("declared by the MEF but not supplied", &missing),
        ("supplied but not declared by the MEF", &extra),
        ("supplied more than once", &duplicated),
    ] {
        if !list.is_empty() {
            let mut list = list.clone();
            list.sort_unstable();
            problems.push(format!(
                "{} weight(s) {what}: {}{}",
                list.len(),
                join_capped(&list, MAX_REPORTED),
                more_suffix(list.len(), MAX_REPORTED),
            ));
        }
    }
    if !mismatched.is_empty() {
        problems.push(format!(
            "{} weight(s) differ in dtype or shape: {}{}",
            mismatched.len(),
            join_capped(&mismatched, MAX_REPORTED),
            more_suffix(mismatched.len(), MAX_REPORTED),
        ));
    }
    if problems.is_empty() {
        Ok(contract.weights.len())
    } else {
        Err(problems.join("; "))
    }
}

/// Read and hash-bind the weight contract beside `mef_path`.
///
/// `Ok(None)` is "no sidecar": an export predating `--weight-registry` cannot
/// be checked, and that silence is reported by the caller rather than treated
/// as agreement.
///
/// # Errors
/// An unreadable or unparseable sidecar, one with a duplicate object key
/// anywhere in it (a repeated weight name would otherwise collapse
/// silently into the `HashMap`), one with no `mef_sha256`, or one whose
/// hash names a different MEF.
pub fn read_weight_contract(mef_path: &str) -> Result<Option<WeightContract>, String> {
    let sidecar = weight_contract_path(mef_path);
    let raw = match std::fs::read_to_string(&sidecar) {
        Ok(raw) => raw,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(format!("cannot read {}: {e}", sidecar.display())),
    };
    let mef_sha256 = engine_core::mef_hash::mef_sha256(mef_path)?;
    Ok(Some(parse_weight_contract_bytes(
        &raw,
        &sidecar.to_string_lossy(),
        &mef_sha256,
    )?))
}

/// Strictly parses the weight-registry sidecar's exact bytes and binds them
/// to `mef_sha256` — the digest the caller already computed from the MEF's
/// own file bytes. The same strictness and the same refusals as
/// [`read_weight_contract`]; a caller that already holds the MEF's bytes
/// passes their digest here rather than forcing a second full MEF read.
///
/// # Errors
/// An unparseable sidecar, a declared `num_weights` that disagrees with the
/// parsed entries, an empty `mef_sha256`, or one whose hash names a different
/// MEF than `mef_sha256`.
pub fn parse_weight_contract_bytes(
    raw: &str,
    sidecar: &str,
    mef_sha256: &str,
) -> Result<WeightContract, String> {
    // Strict parse of the SAME bytes the hash binding will trust: a plain
    // `serde_json::from_str` into a `HashMap` silently collapses duplicate
    // weight names, so a registry that lists one weight twice would pass
    // as a smaller, different registry. The strict pass rejects duplicate
    // object keys at every nesting level before deserialization; the MEF
    // sha binding below then runs on exactly these bytes.
    let strict = engine_core::strict_json::parse_strict_json(raw).map_err(|e| {
        format!(
            "cannot parse {sidecar} as a weight-registry contract: {e} (re-export with \
             gen_mef --weight-registry)"
        )
    })?;
    let parsed: WeightContract = serde_json::from_value(strict).map_err(|e| {
        format!(
            "cannot parse {sidecar} as a weight-registry contract: {e} (re-export with \
             gen_mef --weight-registry)"
        )
    })?;
    // Exact comparison of the declared count to the parsed entries. A
    // mismatch is a malformed or tampered sidecar, never a small census:
    // `num_weights` exists precisely so a registry that lost or duplicated
    // names cannot pass as complete.
    if let Some(declared) = parsed.num_weights {
        let actual = parsed.weights.len() as u64;
        if declared != actual {
            return Err(format!(
                "{sidecar} declares num_weights {declared} but carries {actual} \
                 entries: the registry is not the one that was exported",
            ));
        }
    }
    if parsed.mef_sha256.is_empty() {
        return Err(format!(
            "{sidecar} has no mef_sha256 (contract predates MEF binding; re-export with \
             gen_mef --weight-registry)"
        ));
    }
    if parsed.mef_sha256 != mef_sha256 {
        return Err(format!(
            "{sidecar} describes a different MEF (contract sha256 {}, loaded MEF \
             {mef_sha256}); refusing to trust it",
            parsed.mef_sha256,
        ));
    }
    Ok(parsed)
}

/// Where Mach supplies a weight: a host pointer MAX slices per device, or a
/// device pointer the graph reads in place on registration-order GPU `i`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WeightResidency {
    Host,
    Gpu(usize),
}

impl WeightResidency {
    /// Parses a contract's `device` spelling: `cpu` or `cpu:<i>`, `gpu:<i>`.
    fn parse(device: &str) -> Option<Self> {
        match device.split_once(':') {
            None if device == "cpu" => Some(Self::Host),
            Some(("cpu", _)) => Some(Self::Host),
            Some(("gpu", i)) => i.parse().ok().map(Self::Gpu),
            _ => None,
        }
    }
}

/// Diff where each weight is supplied against the device its contract entry
/// records.
///
/// MAX reads each pointer from the address space its MEF declares without
/// checking it, so a host pointer handed to a device-resident constant (a
/// registry exported with `gen_mef --engine-owned-weights`) is misread. This
/// makes that a boot failure naming the weight. `require_device` refuses an
/// entry with no recorded device instead of skipping it, for a model whose
/// export must record every one.
///
/// # Errors
/// Every disagreement, in one message.
pub fn check_weight_devices(
    contract: &WeightContract,
    supplied: &[(&str, WeightResidency)],
    require_device: bool,
) -> Result<usize, String> {
    let mut problems: Vec<String> = Vec::new();
    let mut checked = 0usize;
    let mut sorted: Vec<&(&str, WeightResidency)> = supplied.iter().collect();
    sorted.sort_unstable_by_key(|(name, _)| *name);
    for (name, residency) in sorted {
        let Some(entry) = contract.weights.get(*name) else {
            continue;
        };
        match entry
            .device
            .as_deref()
            .map(|d| (d, WeightResidency::parse(d)))
        {
            None if require_device => {
                problems.push(format!("{name}: the contract records no device"));
            }
            None => {}
            Some((d, None)) => problems.push(format!("{name}: unknown contract device {d:?}")),
            Some((d, Some(declared))) => {
                checked += 1;
                if declared != *residency {
                    problems.push(format!(
                        "{name}: the MEF declares it on {d}, Mach supplies it as {residency:?}"
                    ));
                }
            }
        }
    }
    if problems.is_empty() {
        return Ok(checked);
    }
    Err(format!(
        "{} weight(s) are supplied on a different device than the MEF reads them \
         from: {}{}",
        problems.len(),
        join_capped(&problems, MAX_REPORTED),
        more_suffix(problems.len(), MAX_REPORTED),
    ))
}

/// What a strict load refuses in a contract check that otherwise passed:
/// scales the graph never consumes, entries whose width could not be
/// checked, and weights whose shape differs from the MEF's at the same byte
/// extent. Empty when the report is clean.
#[must_use]
pub fn strict_violations(report: &ContractReport) -> Vec<String> {
    let mut out = Vec::new();
    if !report.unconsumed_scales.is_empty() {
        out.push(format!(
            "{} supplied scale tensor(s) the graph does not consume: {}{}",
            report.unconsumed_scales.len(),
            join_capped(&report.unconsumed_scales, MAX_REPORTED),
            more_suffix(report.unconsumed_scales.len(), MAX_REPORTED),
        ));
    }
    if !report.unknown_dtypes.is_empty() {
        out.push(format!(
            "{} contract entr(ies) with a dtype this engine cannot size: {}{}",
            report.unknown_dtypes.len(),
            join_capped(&report.unknown_dtypes, MAX_REPORTED),
            more_suffix(report.unknown_dtypes.len(), MAX_REPORTED),
        ));
    }
    if !report.reshaped.is_empty() {
        out.push(format!(
            "{} weight(s) have the MEF's byte extent but not its shape: {}{}",
            report.reshaped.len(),
            join_capped(&report.reshaped, MAX_REPORTED),
            more_suffix(report.reshaped.len(), MAX_REPORTED),
        ));
    }
    out
}

/// Number of leading disagreements to name before summarizing the rest. Enough
/// to show the pattern (one systematic rename hits every layer) without
/// printing a 300,000-entry registry.
const MAX_REPORTED: usize = 10;

/// Diff `supplied` against `contract`.
///
/// Checks, in the order a mismatch matters:
///
/// 1. Every contract entry has a supplied weight. A name MAX resolves and Mach
///    does not supply is a rename drift; MAX would fail the lookup, but this
///    says which name and on which side.
/// 2. The byte extent agrees. This is the guard the module exists for: MAX
///    reads `elems x mef_width` bytes through a pointer into a region sized
///    `elems x checkpoint_width`, and an over-read lands in the neighbouring
///    tensor rather than faulting.
///
/// Shape and dtype are reported alongside the extent so the message says which
/// of the two moved, but the extent is what decides: a dtype relabel that
/// keeps the width (`U8` to `F8_E8M0`) is deliberate and must pass. A shape
/// change at the same extent passes here too, and is recorded in
/// [`ContractReport::reshaped`] for a strict load to refuse.
///
/// # Errors
/// Every disagreement found, in one message.
#[allow(clippy::too_many_lines)] // one pass over the contract, one arm per check
pub fn check_weights_against_contract(
    contract: &WeightContract,
    supplied: &[SuppliedWeight<'_>],
) -> Result<ContractReport, String> {
    let by_name: HashMap<&str, &SuppliedWeight<'_>> =
        supplied.iter().map(|w| (w.name, w)).collect();

    let mut report = ContractReport::default();
    let mut missing: Vec<&str> = Vec::new();
    let mut mismatched: Vec<String> = Vec::new();
    let mut unscaled_fp8: Vec<String> = Vec::new();

    // Sorted so a diff of two boot logs is readable and the reported prefix is
    // stable across runs (the loader's within-file order is HashMap order).
    let mut names: Vec<&String> = contract.weights.keys().collect();
    names.sort_unstable();

    for name in &names {
        let entry = &contract.weights[*name];
        // An FP8-stored weight is meaningless without a scale, so a contract
        // that declares one and no scale describes a graph reading the bytes
        // raw. On this checkpoint's PLE table that is a 5,017x overstatement of
        // every embedding, and it cancels through `norm_key`, `norm_conv` and
        // the gate, so no output check downstream would notice it either.
        //
        // Scope, measured rather than assumed: this sees a MISSING DECLARATION,
        // not a dropped multiply. See `ContractReport::fp8_weights_with_scale`
        // for the control that failed to fire and what does carry the signal.
        if is_fp8_float(&entry.dtype)
            && let Some(stem) = name.strip_suffix(".weight")
        {
            let declares_scale = |stem: &str| {
                contract
                    .weights
                    .contains_key(&format!("{stem}.weight_scale"))
                    || contract
                        .weights
                        .contains_key(&format!("{stem}.weight_scale_2"))
                    || contract
                        .weights
                        .contains_key(&format!("{stem}.weight_scale_inv"))
                    || contract.weights.contains_key(&format!("{stem}.scale"))
            };
            if declares_scale(stem) || sharded_table_stem(stem).is_some_and(declares_scale) {
                report.fp8_weights_with_scale.push((*name).clone());
            } else {
                unscaled_fp8.push(format!(
                    "{name} (dtype {}, shape {:?})",
                    entry.dtype, entry.shape
                ));
            }
        }
        let Some(w) = by_name.get(name.as_str()) else {
            missing.push(name.as_str());
            continue;
        };
        let Some(expected) = entry.byte_len() else {
            report.unknown_dtypes.push(format!(
                "{name}: contract dtype {:?} is not a dtype this engine knows",
                entry.dtype
            ));
            continue;
        };
        report.checked += 1;
        if expected != w.byte_len {
            // A 2:1 byte ratio between an f32-declared MEF leaf and a bf16
            // checkpoint leaf is the dtype-change signature (e.g. a weight
            // the pipeline stopped upcasting): the MEF predates the change
            // and must be re-exported, not just re-loaded. Both sides spell
            // dtypes differently (the sidecar may say `DType.float32`, the
            // adapted checkpoint `BF16`), so compare canonical forms.
            let dtype_change_hint = if expected == 2 * w.byte_len
                && canonical_dtype(&entry.dtype) == Some("F32")
                && canonical_dtype(w.dtype) == Some("BF16")
            {
                " (the MEF predates this weight's dtype change; re-export it)"
            } else {
                ""
            };
            mismatched.push(format!(
                "{name}: MEF declares dtype={} shape={:?} ({expected} bytes), checkpoint \
                 supplies dtype={} shape={:?} ({} bytes){dtype_change_hint}",
                entry.dtype, entry.shape, w.dtype, w.shape, w.byte_len,
            ));
        } else if entry.shape != w.shape {
            report.reshaped.push(format!(
                "{name}: MEF declares shape {:?}, Mach supplies {:?}",
                entry.shape, w.shape,
            ));
        }
    }

    for w in supplied {
        if contract.weights.contains_key(w.name) {
            continue;
        }
        report.unused += 1;
        if SCALE_SUFFIXES.iter().any(|s| w.name.ends_with(s)) {
            report.unconsumed_scales.push(w.name.to_owned());
        }
    }
    report.unconsumed_scales.sort_unstable();
    report.fp8_weights_with_scale.sort_unstable();

    if missing.is_empty() && mismatched.is_empty() && unscaled_fp8.is_empty() {
        return Ok(report);
    }

    let mut problems: Vec<String> = Vec::new();
    if !unscaled_fp8.is_empty() {
        // A refusal, not a warning, unlike `unconsumed_scales`. There the
        // engine cannot know which layer should have consumed a scale it
        // supplied; here the contract is self-contradictory — it declares an
        // FP8 weight and no scale for it at all, which cannot describe a
        // correct graph at any precision.
        problems.push(format!(
            "{} FP8 weight(s) the MEF declares have no scale constant anywhere in \
             its contract, so nothing can dequantize them: {}{}",
            unscaled_fp8.len(),
            join_capped(&unscaled_fp8, MAX_REPORTED),
            more_suffix(unscaled_fp8.len(), MAX_REPORTED),
        ));
    }
    if !missing.is_empty() {
        problems.push(format!(
            "{} weight(s) the MEF resolves are absent from the checkpoint the loader \
             saw: {}{}",
            missing.len(),
            join_capped(&missing, MAX_REPORTED),
            more_suffix(missing.len(), MAX_REPORTED),
        ));
    }
    if !mismatched.is_empty() {
        problems.push(format!(
            "{} weight(s) disagree in byte extent: {}{}",
            mismatched.len(),
            join_capped(&mismatched, MAX_REPORTED),
            more_suffix(mismatched.len(), MAX_REPORTED),
        ));
    }
    Err(format!(
        "the weights on disk do not match the contract the MEF was compiled against. \
         Mach hands MAX a bare pointer per weight, so MAX would read each one at the \
         MEF's declared width; the safetensors data region is contiguous, so a \
         mis-sized read lands in a neighbouring tensor and the model generates \
         fluent, wrong output instead of failing. {}",
        problems.join("; "),
    ))
}

fn join_capped<T: std::fmt::Display>(items: &[T], cap: usize) -> String {
    items
        .iter()
        .take(cap)
        .map(std::string::ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ")
}

fn more_suffix(len: usize, cap: usize) -> String {
    if len > cap {
        format!(" (+{} more)", len - cap)
    } else {
        String::new()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn entry(dtype: &str, shape: &[usize]) -> ContractEntry {
        ContractEntry {
            dtype: dtype.to_owned(),
            shape: shape.to_vec(),
            device: None,
        }
    }

    fn on(device: &str) -> ContractEntry {
        ContractEntry {
            device: Some(device.to_owned()),
            ..entry("uint8", &[4])
        }
    }

    #[test]
    fn devices_are_checked_per_shard_and_a_swapped_pair_fails_by_name() {
        let c = contract(&[
            ("router", on("cpu:0")),
            ("stack[0]", on("gpu:0")),
            ("stack[1]", on("gpu:1")),
        ]);
        let right = [
            ("router", WeightResidency::Host),
            ("stack[0]", WeightResidency::Gpu(0)),
            ("stack[1]", WeightResidency::Gpu(1)),
        ];
        assert_eq!(check_weight_devices(&c, &right, true), Ok(3));
        let swapped = [
            ("router", WeightResidency::Host),
            ("stack[0]", WeightResidency::Gpu(1)),
            ("stack[1]", WeightResidency::Gpu(0)),
        ];
        let err = check_weight_devices(&c, &swapped, true).unwrap_err();
        assert!(err.starts_with("2 weight(s)"), "{err}");
        assert!(
            err.contains("stack[0]: the MEF declares it on gpu:0"),
            "{err}"
        );
        let host_shard = [("stack[1]", WeightResidency::Host)];
        assert!(check_weight_devices(&c, &host_shard, true).is_err());
    }

    #[test]
    fn an_entry_without_a_device_fails_only_when_one_is_required() {
        let c = contract(&[("a", entry("uint8", &[4]))]);
        let supplied = [("a", WeightResidency::Gpu(0))];
        assert_eq!(check_weight_devices(&c, &supplied, false), Ok(0));
        let err = check_weight_devices(&c, &supplied, true).unwrap_err();
        assert!(err.contains("a: the contract records no device"), "{err}");
    }

    #[test]
    fn strict_violations_name_unconsumed_scales_and_unsized_dtypes() {
        assert!(strict_violations(&ContractReport::default()).is_empty());
        let report = ContractReport {
            unconsumed_scales: vec!["x.weight_scale".into()],
            unknown_dtypes: vec!["y: contract dtype \"fp8\"".into()],
            ..ContractReport::default()
        };
        let v = strict_violations(&report);
        assert_eq!(v.len(), 2);
        assert!(
            v[0].contains("x.weight_scale") && v[1].contains("fp8"),
            "{v:?}"
        );
    }

    /// A MEF declaring row-major `[E, N, K/32]` expert scales over the
    /// kernel's rank-6 interleaved stack: the same bytes, so the extent check
    /// passes, and the graph would interleave the scales a second time. Only
    /// a strict load refuses it; a dtype relabel at the same shape still
    /// passes.
    #[test]
    fn a_strict_load_refuses_a_reshape_at_the_same_byte_extent() {
        let name = "layers.1.mlp.experts.down_proj_scale[0]";
        let c = contract(&[
            (name, entry("DType.float8_e8m0fnu", &[4, 256, 4])),
            ("scales", entry("F8_E8M0", &[8])),
        ]);
        let supplied = [
            SuppliedWeight {
                name,
                dtype: "F8_E8M0",
                shape: &[4, 2, 1, 32, 4, 4],
                byte_len: 4 * 256 * 4,
            },
            SuppliedWeight {
                name: "scales",
                dtype: "U8",
                shape: &[8],
                byte_len: 8,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied).expect("same byte extent");
        let v = strict_violations(&report);
        assert_eq!(v.len(), 1, "{v:?}");
        assert!(v[0].contains(name) && v[0].contains("[4, 256, 4]"), "{v:?}");
        assert!(v[0].contains("[4, 2, 1, 32, 4, 4]"), "{v:?}");
    }

    fn contract(weights: &[(&str, ContractEntry)]) -> WeightContract {
        WeightContract {
            model: "test".to_owned(),
            num_weights: Some(weights.len() as u64),
            mef_sha256: "deadbeef".to_owned(),
            attention_tp_degree: None,
            checkpoint_weights_sha256: BTreeMap::default(),
            weights: weights
                .iter()
                .map(|(n, e)| ((*n).to_owned(), e.clone()))
                .collect(),
        }
    }

    /// The binding identity the dKV store hash folds (v5) for both the
    /// target term and the vision term: the registry digest above plus
    /// the recorded shard digests plus the MEF binding, so a re-export
    /// whose MEF bytes moved — a graph change, a compiler or toolchain
    /// bump, a pure recompile — rekeys at an unchanged registry, and a
    /// fine-tune at identical shapes rekeys through its recorded shard
    /// digests: together the revision classes a registry-only digest kept
    /// silent on.
    #[test]
    fn the_binding_identity_folds_the_mef_binding_beside_the_registry() {
        let c = contract(&[
            ("a.weight", entry("DType.bfloat16", &[4, 8])),
            ("b.weight", entry("DType.float32", &[2])),
        ]);
        assert_eq!(
            c.binding_identity_digest(),
            c.clone().binding_identity_digest()
        );
        // A re-exported MEF of the same registry — the shape a graph-only
        // fix and a compiler bump arrive in, and a pure recompile with
        // them. The term must rekey on all of them; the republish each
        // costs is the stated trade of that coverage.
        let mut reexported = c.clone();
        reexported.mef_sha256 = "0badf00d".to_owned();
        assert_ne!(
            reexported.binding_identity_digest(),
            c.binding_identity_digest(),
            "a re-exported MEF rekeys the binding identity"
        );
        // The registry half stays load-bearing: a revised registry rekeys
        // at one MEF binding.
        let mut renamed = c.clone();
        renamed
            .weights
            .insert("c.weight".to_owned(), entry("BF16", &[1]));
        assert_ne!(
            renamed.binding_identity_digest(),
            c.binding_identity_digest(),
            "a revised registry rekeys the binding identity"
        );
        // The fold is real: the composite never aliases the registry-only
        // base, so no share keyed on it survives the term's upgrade.
        assert_ne!(
            c.binding_identity_digest(),
            c.checkpoint_identity_digest(),
            "the folded identity is distinct from the registry-only base"
        );
        // The shard half: a fine-tune at identical shapes — the same
        // registry, the same MEF bytes, different weight bytes — rekeys
        // through the shard digests its re-export records. This is the
        // revision class the registry-plus-binding fold kept silent on.
        let mut finetuned = c.clone();
        finetuned
            .checkpoint_weights_sha256
            .insert("shard-0.safetensors".to_owned(), "f1ne7uned".to_owned());
        assert_ne!(
            finetuned.binding_identity_digest(),
            c.binding_identity_digest(),
            "a fine-tune at identical shapes rekeys the binding identity"
        );
        // The same checkpoint re-exported records the same digests, so an
        // unchanged checkpoint never spuriously rekeys.
        let mut resnapshotted = finetuned.clone();
        resnapshotted
            .checkpoint_weights_sha256
            .insert("shard-0.safetensors".to_owned(), "f1ne7uned".to_owned());
        assert_eq!(
            resnapshotted.binding_identity_digest(),
            finetuned.binding_identity_digest()
        );
    }

    /// The registry-and-shards base the binding identity folds: stable
    /// across a recompile of the same checkpoint (the MEF binding is
    /// folded by the composite, not here) and moved by anything that
    /// changes what the export recorded — the registry, or the recorded
    /// shards.
    #[test]
    fn the_checkpoint_identity_ignores_the_mef_binding_and_tracks_the_registry() {
        let c = contract(&[
            ("a.weight", entry("DType.bfloat16", &[4, 8])),
            ("b.weight", entry("DType.float32", &[2])),
        ]);
        assert_eq!(
            c.checkpoint_identity_digest(),
            c.clone().checkpoint_identity_digest()
        );
        // A recompile of the same checkpoint: another MEF, the same registry.
        let mut recompiled = c.clone();
        recompiled.mef_sha256 = "0badf00d".to_owned();
        assert_eq!(
            recompiled.checkpoint_identity_digest(),
            c.checkpoint_identity_digest(),
            "a recompile keeps the identity"
        );
        // Every recorded field is load-bearing.
        let base = c.checkpoint_identity_digest();
        let mut other_model = c.clone();
        other_model.model = "test-2".to_owned();
        assert_ne!(other_model.checkpoint_identity_digest(), base);
        let mut renamed = c.clone();
        renamed
            .weights
            .insert("c.weight".to_owned(), entry("BF16", &[1]));
        assert_ne!(renamed.checkpoint_identity_digest(), base);
        let mut reshaped = c.clone();
        reshaped
            .weights
            .insert("a.weight".to_owned(), entry("DType.bfloat16", &[8, 4]));
        assert_ne!(reshaped.checkpoint_identity_digest(), base);
        let mut retyped = c.clone();
        retyped
            .weights
            .insert("b.weight".to_owned(), entry("BF16", &[2]));
        assert_ne!(retyped.checkpoint_identity_digest(), base);
        let mut moved = c.clone();
        moved.weights.insert(
            "b.weight".to_owned(),
            ContractEntry {
                device: Some("gpu:1".to_owned()),
                ..entry("DType.float32", &[2])
            },
        );
        assert_ne!(moved.checkpoint_identity_digest(), base);
        // The recorded shards are load-bearing too: a re-recorded digest
        // (a fine-tune re-exported) moves the base at one registry.
        let mut resharded = c.clone();
        resharded
            .checkpoint_weights_sha256
            .insert("shard-0.safetensors".to_owned(), "f1ne7uned".to_owned());
        assert_ne!(resharded.checkpoint_identity_digest(), base);
    }

    #[test]
    fn dtype_bits_accepts_every_spelling_both_sides_produce() {
        // safetensors header spellings.
        assert_eq!(dtype_bits("BF16"), Some(16));
        assert_eq!(dtype_bits("F8_E4M3"), Some(8));
        assert_eq!(dtype_bits("F32"), Some(32));
        // MAX DType `str()` (enum-qualified) and `.name`.
        assert_eq!(dtype_bits("DType.bfloat16"), Some(16));
        assert_eq!(dtype_bits("bfloat16"), Some(16));
        assert_eq!(dtype_bits("DType.float8_e4m3fn"), Some(8));
        // numpy dtype `str()`.
        assert_eq!(dtype_bits("float32"), Some(32));
        assert_eq!(dtype_bits("uint8"), Some(8));
        // Sub-byte packed.
        assert_eq!(dtype_bits("float4_e2m1fn"), Some(4));
        // An unknown spelling must not resolve to a width.
        assert_eq!(dtype_bits("fp8"), None);
    }

    #[test]
    fn byte_len_rounds_sub_byte_dtypes_up() {
        assert_eq!(entry("F4", &[3]).byte_len(), Some(2));
        assert_eq!(entry("BF16", &[2, 3]).byte_len(), Some(12));
        assert_eq!(entry("F32", &[]).byte_len(), Some(4));
    }

    #[test]
    fn a_matching_set_passes_and_counts_what_it_checked() {
        let c = contract(&[
            ("a.weight", entry("DType.bfloat16", &[4, 8])),
            ("b.weight", entry("DType.float32", &[2])),
        ]);
        let supplied = [
            SuppliedWeight {
                name: "a.weight",
                dtype: "BF16",
                shape: &[4, 8],
                byte_len: 64,
            },
            SuppliedWeight {
                name: "b.weight",
                dtype: "F32",
                shape: &[2],
                byte_len: 8,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied).expect("matching set");
        assert_eq!(report.checked, 2);
        assert_eq!(report.unused, 0);
    }

    /// The exact silent-corruption path: the MEF declares f32 where the
    /// checkpoint stores bf16, so MAX would read twice the bytes the tensor
    /// owns and pull the tail out of whatever the parser laid down next.
    #[test]
    fn an_f32_mef_over_a_bf16_checkpoint_is_refused() {
        let c = contract(&[("layers.0.linear_attn.A_log", entry("DType.float32", &[16]))]);
        let supplied = [SuppliedWeight {
            name: "layers.0.linear_attn.A_log",
            dtype: "BF16",
            shape: &[16],
            byte_len: 32,
        }];
        let err = check_weights_against_contract(&c, &supplied).expect_err("width mismatch");
        assert!(err.contains("layers.0.linear_attn.A_log"), "{err}");
        assert!(err.contains("64 bytes"), "expected width, got: {err}");
        assert!(err.contains("32 bytes"), "expected actual, got: {err}");
        assert!(err.contains("neighbouring tensor"), "{err}");
    }

    /// The PLE trap's shape half: an FP8 table read as bf16 doubles the read
    /// even though the dtype names differ in the "right" direction.
    #[test]
    fn an_fp8_table_declared_bf16_is_refused() {
        let c = contract(&[("ple_embed.weight", entry("bfloat16", &[1024, 160]))]);
        let supplied = [SuppliedWeight {
            name: "ple_embed.weight",
            dtype: "F8_E4M3",
            shape: &[1024, 160],
            byte_len: 1024 * 160,
        }];
        let err = check_weights_against_contract(&c, &supplied).expect_err("width mismatch");
        assert!(err.contains("ple_embed.weight"), "{err}");
    }

    #[test]
    fn a_shape_disagreement_is_refused_even_at_the_same_dtype() {
        let c = contract(&[("lm_head.weight", entry("BF16", &[248_320, 2560]))]);
        let supplied = [SuppliedWeight {
            name: "lm_head.weight",
            dtype: "BF16",
            shape: &[248_077, 2560],
            byte_len: 248_077 * 2560 * 2,
        }];
        let err = check_weights_against_contract(&c, &supplied).expect_err("shape mismatch");
        assert!(err.contains("lm_head.weight"), "{err}");
        assert!(err.contains("248320"), "expected the MEF shape, got: {err}");
    }

    /// A deliberate relabel that keeps the width must pass: `adapt.rs` renames
    /// a `U8` block scale to `F8_E8M0` byte-identically.
    #[test]
    fn a_width_preserving_dtype_relabel_passes() {
        let c = contract(&[("e.weight_scale", entry("float8_e8m0fnu", &[8]))]);
        let supplied = [SuppliedWeight {
            name: "e.weight_scale",
            dtype: "U8",
            shape: &[8],
            byte_len: 8,
        }];
        check_weights_against_contract(&c, &supplied).expect("relabel is byte-identical");
    }

    #[test]
    fn a_name_the_mef_resolves_and_the_loader_lacks_is_refused() {
        let c = contract(&[("only.in.mef", entry("BF16", &[2]))]);
        let err = check_weights_against_contract(&c, &[]).expect_err("missing name");
        assert!(err.contains("only.in.mef"), "{err}");
        assert!(err.contains("absent from the checkpoint"), "{err}");
    }

    #[test]
    fn an_unconsumed_scale_is_reported_not_silently_dropped() {
        let c = contract(&[("e.weight", entry("BF16", &[2]))]);
        let supplied = [
            SuppliedWeight {
                name: "e.weight",
                dtype: "BF16",
                shape: &[2],
                byte_len: 4,
            },
            SuppliedWeight {
                name: "ple_embed.weight_scale",
                dtype: "F32",
                shape: &[],
                byte_len: 4,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied).expect("scales do not refuse");
        assert_eq!(report.unconsumed_scales, vec!["ple_embed.weight_scale"]);
        assert_eq!(report.unused, 1);
    }

    /// An unknown dtype spelling must be reported as unchecked. Silently
    /// treating it as agreement would reopen the whole failure class the next
    /// time either side renames a dtype.
    #[test]
    fn an_unknown_contract_dtype_is_reported_as_unchecked() {
        let c = contract(&[("a.weight", entry("mystery9", &[4]))]);
        let supplied = [SuppliedWeight {
            name: "a.weight",
            dtype: "BF16",
            shape: &[4],
            byte_len: 8,
        }];
        let report =
            check_weights_against_contract(&c, &supplied).expect("unknown is not a refusal");
        assert_eq!(report.checked, 0);
        assert_eq!(report.unknown_dtypes.len(), 1);
        assert!(report.unknown_dtypes[0].contains("mystery9"));
    }

    #[test]
    fn many_disagreements_are_capped_with_a_count() {
        let entries: Vec<(String, ContractEntry)> = (0..25)
            .map(|i| (format!("w{i}"), entry("F32", &[4])))
            .collect();
        let c = WeightContract {
            model: "test".to_owned(),
            mef_sha256: "deadbeef".to_owned(),
            attention_tp_degree: None,
            checkpoint_weights_sha256: BTreeMap::default(),
            weights: entries.into_iter().collect(),
            num_weights: None,
        };
        let err = check_weights_against_contract(&c, &[]).expect_err("all missing");
        assert!(err.contains("+15 more"), "{err}");
    }

    /// The declared count must equal the parsed entries exactly: a registry
    /// that lost or duplicated names is malformed, not small. Contracts
    /// that predate the field stay readable (`None`), per `#[serde(default)]`.
    #[test]
    fn a_declared_num_weights_that_disagrees_with_the_parsed_entries_is_refused() {
        let mut c = contract(&[("a", entry("BF16", &[2])), ("b", entry("F32", &[4]))]);
        c.num_weights = Some(3);
        c.mef_sha256.clear();
        let err = read_weight_contract_error(&c);
        assert!(
            err.contains("declares num_weights 3 but carries 2 entries"),
            "{err}"
        );
        c.num_weights = Some(2);
        // The count now agrees; the refusal moves to the empty MEF hash,
        // which proves the count check ran first and passed.
        let err = read_weight_contract_error(&c);
        assert!(err.contains("mef_sha256"), "{err}");
    }

    /// A missing declared count is absent, not zero: pre-`num_weights`
    /// contracts stay readable, and an explicit zero over a nonempty
    /// registry refuses.
    #[test]
    fn a_contract_without_a_declared_count_stays_readable_and_zero_is_not_one() {
        let mut c = contract(&[("a", entry("BF16", &[2]))]);
        assert_eq!(c.num_weights, Some(1));
        c.num_weights = None;
        c.mef_sha256.clear();
        let err = read_weight_contract_error(&c);
        assert!(err.contains("mef_sha256"), "{err}");
        c.num_weights = Some(0);
        let err = read_weight_contract_error(&c);
        assert!(err.contains("carries 1 entries"), "{err}");
    }

    /// A registry that lists one weight name TWICE must be refused on the
    /// exact bytes beside the MEF: deserializing straight into the
    /// `HashMap` silently keeps the last entry, so a tampered sidecar
    /// would otherwise pass as a smaller, different registry whose
    /// `num_weights` still names the pre-collapse count. The strict pass
    /// rejects the duplicate key before the MEF-hash binding is even
    /// reached.
    #[test]
    fn a_duplicate_weight_name_in_the_registry_bytes_is_refused() {
        let dir =
            std::env::temp_dir().join(format!("mach-registry-duplicates-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mef = dir.join("model.mef");
        std::fs::write(&mef, b"mef bytes").unwrap();
        // Raw text on purpose: serialization can never emit the duplicate
        // this test exists to catch.
        let raw = format!(
            "{{\"model\":\"test\",\"mef_sha256\":\"{}\",\"num_weights\":2,\
             \"weights\":{{\
             \"a.weight\":{{\"dtype\":\"bfloat16\",\"shape\":[2]}},\
             \"a.weight\":{{\"dtype\":\"bfloat16\",\"shape\":[4]}}\
             }}}}",
            "f".repeat(64),
        );
        std::fs::write(weight_contract_path(&mef.to_string_lossy()), raw).unwrap();
        let err = read_weight_contract(&mef.to_string_lossy())
            .expect_err("a duplicated weight name must refuse, not collapse");
        assert!(err.contains("duplicate object key"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Serializes `c` as the sidecar beside a fresh MEF and returns
    /// `read_weight_contract`'s error. The fixture's `deadbeef` MEF hash
    /// never binds a real MEF, so the error returned is the first refusal
    /// the reader hit — the count check when it disagrees, the hash when
    /// it passes.
    fn read_weight_contract_error(c: &WeightContract) -> String {
        let dir =
            std::env::temp_dir().join(format!("mach-num-weights-{}-{:p}", std::process::id(), c));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mef = dir.join("model.mef");
        std::fs::write(&mef, b"mef bytes").unwrap();
        // `WeightContract` is `Deserialize`-only by design; the test sidecar
        // is written as a plain JSON value so the reader parses the same
        // fields it would from a real export.
        let weights: serde_json::Map<String, serde_json::Value> = c
            .weights
            .iter()
            .map(|(name, e)| {
                let mut entry = serde_json::Map::new();
                entry.insert("dtype".to_owned(), json!(e.dtype));
                entry.insert("shape".to_owned(), json!(e.shape));
                if let Some(device) = &e.device {
                    entry.insert("device".to_owned(), json!(device));
                }
                (name.clone(), serde_json::Value::Object(entry))
            })
            .collect();
        let mut sidecar = serde_json::Map::new();
        sidecar.insert("model".to_owned(), json!(c.model));
        sidecar.insert("mef_sha256".to_owned(), json!(c.mef_sha256));
        if let Some(n) = c.num_weights {
            sidecar.insert("num_weights".to_owned(), json!(n));
        }
        if let Some(tp) = c.attention_tp_degree {
            sidecar.insert("attention_tp_degree".to_owned(), json!(tp));
        }
        sidecar.insert("weights".to_owned(), serde_json::Value::Object(weights));
        std::fs::write(
            weight_contract_path(&mef.to_string_lossy()),
            serde_json::to_string(&serde_json::Value::Object(sidecar)).unwrap(),
        )
        .unwrap();
        let err = read_weight_contract(&mef.to_string_lossy())
            .expect_err("deadbeef never binds a real MEF");
        let _ = std::fs::remove_dir_all(&dir);
        err
    }

    fn supplied<'a>(name: &'a str, dtype: &'a str, shape: &'a [usize]) -> SuppliedWeight<'a> {
        let bytes = dtype_bits(dtype).unwrap() * shape.iter().product::<usize>() / 8;
        SuppliedWeight {
            name,
            dtype,
            shape,
            byte_len: bytes,
        }
    }

    #[test]
    fn canonical_dtype_equates_spellings_of_one_type_only() {
        assert_eq!(canonical_dtype("DType.bfloat16"), Some("BF16"));
        assert_eq!(canonical_dtype("bfloat16"), canonical_dtype("BF16"));
        assert_eq!(canonical_dtype("float8_e8m0fnu"), Some("F8_E8M0"));
        assert_ne!(canonical_dtype("F16"), canonical_dtype("BF16"));
        assert_ne!(canonical_dtype("U8"), canonical_dtype("F8_E8M0"));
        assert_eq!(canonical_dtype("float4_e2m1fnx2"), None);
    }

    #[test]
    fn an_exact_set_passes_and_counts_the_contract() {
        let c = contract(&[
            ("a.weight", entry("bfloat16", &[2, 3])),
            ("b.bias", entry("DType.bfloat16", &[3])),
        ]);
        let set = [
            supplied("b.bias", "BF16", &[3]),
            supplied("a.weight", "BF16", &[2, 3]),
        ];
        assert_eq!(check_weights_exactly(&c, &set, true), Ok(2));
    }

    #[test]
    fn the_exact_check_names_every_kind_of_disagreement() {
        let c = contract(&[
            ("missing", entry("bfloat16", &[2])),
            ("relabelled", entry("bfloat16", &[2])),
            ("reshaped", entry("bfloat16", &[2, 3])),
            ("doubled", entry("bfloat16", &[2])),
        ]);
        let set = [
            supplied("relabelled", "F16", &[2]),
            supplied("reshaped", "BF16", &[3, 2]),
            supplied("doubled", "BF16", &[2]),
            supplied("doubled", "BF16", &[2]),
            supplied("extra", "BF16", &[2]),
        ];
        let err = check_weights_exactly(&c, &set, true).unwrap_err();
        for needle in [
            "1 weight(s) declared by the MEF but not supplied: missing",
            "1 weight(s) supplied but not declared by the MEF: extra",
            "1 weight(s) supplied more than once: doubled",
            "2 weight(s) differ in dtype or shape",
            "relabelled: MEF declares dtype=bfloat16 shape=[2], Mach supplies dtype=F16",
            "reshaped: MEF declares dtype=bfloat16 shape=[2, 3], Mach supplies dtype=BF16 \
             shape=[3, 2]",
        ] {
            assert!(err.contains(needle), "{needle:?} not in {err}");
        }
    }

    /// A rename-only load hands MAX the whole checkpoint, so its undeclared
    /// names are not extra; a declared one still has to match.
    #[test]
    fn a_non_exhaustive_check_ignores_undeclared_names_only() {
        let c = contract(&[("vision.w", entry("bfloat16", &[2]))]);
        let set = [
            supplied("vision.w", "BF16", &[2]),
            supplied("language.w", "F32", &[9]),
        ];
        assert_eq!(check_weights_exactly(&c, &set, false), Ok(1));
        assert!(check_weights_exactly(&c, &set, true).is_err());
        let wrong = [supplied("vision.w", "F32", &[2])];
        assert!(check_weights_exactly(&c, &wrong, false).is_err());
    }

    #[test]
    fn an_unknown_dtype_or_a_short_buffer_is_refused_by_the_exact_check() {
        let c = contract(&[("w", entry("mystery9", &[2]))]);
        assert!(check_weights_exactly(&c, &[supplied("w", "BF16", &[2])], true).is_err());
        let c = contract(&[("w", entry("bfloat16", &[2]))]);
        let short = SuppliedWeight {
            byte_len: 2,
            ..supplied("w", "BF16", &[2])
        };
        assert!(check_weights_exactly(&c, &[short], true).is_err());
    }

    #[test]
    fn the_sidecar_path_mirrors_the_input_spec_convention() {
        assert_eq!(
            weight_contract_path("/mefs/qwen.mef"),
            PathBuf::from("/mefs/qwen.weight-registry.json"),
        );
    }

    /// An FP8 weight the contract declares with no scale for it anywhere: the
    /// byte extents agree, so lane S1's width guard passes, and nothing could
    /// dequantize the table. On this model that is a 5,017x overstatement of
    /// every PLE embedding, and D18 measured that it cancels through `norm_key`,
    /// `norm_conv` and the gate, so no output check sees it either.
    ///
    /// This is a MISSING-DECLARATION guard. It is deliberately not claimed as a
    /// dropped-multiply guard — see
    /// `the_contract_cannot_see_a_dropped_in_graph_multiply` below.
    #[test]
    fn an_fp8_weight_with_no_scale_declared_is_refused() {
        const TABLE: &str = "layers.1.ple.ple_embedding.ngram_embedding";
        let c = contract(&[(
            &format!("{TABLE}.weight"),
            entry("DType.float8_e4m3fn", &[320_001_536, 160]),
        )]);
        let name = format!("{TABLE}.weight");
        let supplied = [SuppliedWeight {
            name: &name,
            dtype: "F8_E4M3",
            shape: &[320_001_536, 160],
            byte_len: 51_200_245_760,
        }];
        let err = check_weights_against_contract(&c, &supplied)
            .expect_err("an FP8 weight with no scale must be refused");
        assert!(err.contains("ngram_embedding.weight"), "{err}");
        assert!(err.contains("nothing can dequantize them"), "{err}");
    }

    /// The same contract with the scale declared: accepted, and listed.
    #[test]
    fn an_fp8_weight_with_its_scale_passes_and_is_reported() {
        const TABLE: &str = "layers.1.ple.ple_embedding.ngram_embedding";
        let c = contract(&[
            (
                &format!("{TABLE}.weight"),
                entry("DType.float8_e4m3fn", &[4, 2]),
            ),
            (
                &format!("{TABLE}.weight_scale"),
                entry("DType.bfloat16", &[1]),
            ),
        ]);
        let table = format!("{TABLE}.weight");
        let scale = format!("{TABLE}.weight_scale");
        let supplied = [
            SuppliedWeight {
                name: &table,
                dtype: "F8_E4M3",
                shape: &[4, 2],
                byte_len: 8,
            },
            SuppliedWeight {
                name: &scale,
                dtype: "BF16",
                shape: &[1],
                byte_len: 2,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied).expect("scaled FP8 passes");
        assert_eq!(report.fp8_weights_with_scale, vec![table]);
    }

    /// A table stored as shards takes the table's one scale, and a shard of a
    /// table with no scale is still refused.
    #[test]
    fn an_fp8_table_stored_as_shards_takes_its_tables_scale() {
        const TABLE: &str = "layers.1.ple.ple_embedding.ngram_embedding";
        let shards: Vec<String> = (0..2)
            .map(|n| format!("{TABLE}.shard_{n}.weight"))
            .collect();
        let scale = format!("{TABLE}.weight_scale");
        let mut weights: Vec<(&str, ContractEntry)> = shards
            .iter()
            .map(|name| (name.as_str(), entry("DType.float8_e4m3fn", &[4, 2])))
            .collect();
        weights.push((scale.as_str(), entry("DType.bfloat16", &[1])));
        let supplied: Vec<SuppliedWeight<'_>> = weights
            .iter()
            .map(|(name, e)| SuppliedWeight {
                name,
                dtype: if e.dtype.contains("float8") {
                    "F8_E4M3"
                } else {
                    "BF16"
                },
                shape: &e.shape,
                byte_len: if e.dtype.contains("float8") { 8 } else { 2 },
            })
            .collect();
        let report = check_weights_against_contract(&contract(&weights), &supplied)
            .expect("shards take the table's scale");
        assert_eq!(report.fp8_weights_with_scale, shards);

        let err = check_weights_against_contract(&contract(&weights[..2]), &supplied[..2])
            .expect_err("a shard of an unscaled table must be refused");
        assert!(err.contains("nothing can dequantize them"), "{err}");
    }

    #[test]
    fn an_mxfp8_weight_requires_its_declared_and_supplied_scale() {
        let mut c = contract(&[
            ("q.weight", entry("float8_e4m3fn", &[32, 32])),
            ("q.scale", entry("float8_e8m0fnu", &[1, 1])),
        ]);
        let mut supplied = [
            SuppliedWeight {
                name: "q.weight",
                dtype: "F8_E4M3",
                shape: &[32, 32],
                byte_len: 1024,
            },
            SuppliedWeight {
                name: "q.scale",
                dtype: "F8_E8M0",
                shape: &[1, 1],
                byte_len: 1,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied)
            .expect("a declared and supplied MXFP8 block scale is valid");
        assert_eq!(report.fp8_weights_with_scale, vec!["q.weight"]);
        assert!(check_weights_against_contract(&c, &supplied[..1]).is_err());
        supplied[1].byte_len = 2;
        assert!(check_weights_against_contract(&c, &supplied).is_err());
        supplied[1].byte_len = 1;
        let scale = c.weights.remove("q.scale").unwrap();
        assert!(check_weights_against_contract(&c, &supplied).is_err());
        c.weights.insert("another.scale".to_owned(), scale);
        supplied[1].name = "another.scale";
        let err = check_weights_against_contract(&c, &supplied)
            .expect_err("an unrelated supplied scale cannot dequantize q.weight");
        assert!(err.contains("nothing can dequantize them"), "{err}");
    }

    /// The check must not fire on NVFP4, whose packed weights are `uint8` and
    /// whose per-block `weight_scale` is itself FP8. There are 73,728 of those
    /// on this checkpoint, so a rule keyed on "8-bit" rather than "8-bit FLOAT
    /// named `.weight`" would refuse every correct export.
    #[test]
    fn an_nvfp4_expert_triple_does_not_trip_the_fp8_scale_check() {
        let c = contract(&[
            (
                "layers.0.mlp.experts.0.gate_proj.weight",
                entry("uint8", &[640, 1280]),
            ),
            (
                "layers.0.mlp.experts.0.gate_proj.weight_scale",
                entry("DType.float8_e4m3fn", &[640, 160]),
            ),
        ]);
        let supplied = [
            SuppliedWeight {
                name: "layers.0.mlp.experts.0.gate_proj.weight",
                dtype: "U8",
                shape: &[640, 1280],
                byte_len: 640 * 1280,
            },
            SuppliedWeight {
                name: "layers.0.mlp.experts.0.gate_proj.weight_scale",
                dtype: "F8_E4M3",
                shape: &[640, 160],
                byte_len: 640 * 160,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied).expect("nvfp4 triple passes");
        assert!(
            report.fp8_weights_with_scale.is_empty(),
            "the FP8 block scale is not itself a scaled FP8 weight: {:?}",
            report.fp8_weights_with_scale,
        );
    }

    /// `weight_scale_2` alone satisfies the rule: a per-tensor global scale is
    /// as much a dequant as a per-block one, and a graph that resolves either is
    /// multiplying by something.
    #[test]
    fn a_global_scale_alone_satisfies_the_fp8_rule() {
        let c = contract(&[
            ("q.weight", entry("F8_E4M3", &[2])),
            ("q.weight_scale_2", entry("F32", &[])),
        ]);
        let supplied = [
            SuppliedWeight {
                name: "q.weight",
                dtype: "F8_E4M3",
                shape: &[2],
                byte_len: 2,
            },
            SuppliedWeight {
                name: "q.weight_scale_2",
                dtype: "F32",
                shape: &[],
                byte_len: 4,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied).expect("global scale suffices");
        assert_eq!(report.fp8_weights_with_scale, vec!["q.weight".to_owned()]);
    }

    /// So does `weight_scale_inv`, the inverse per-block scale a block-scaled
    /// FP8 checkpoint stores beside each weight.
    #[test]
    fn an_inverse_block_scale_satisfies_the_fp8_rule() {
        let c = contract(&[
            ("q.weight", entry("F8_E4M3", &[128, 128])),
            ("q.weight_scale_inv", entry("F32", &[1, 1])),
        ]);
        let supplied = [
            SuppliedWeight {
                name: "q.weight",
                dtype: "F8_E4M3",
                shape: &[128, 128],
                byte_len: 128 * 128,
            },
            SuppliedWeight {
                name: "q.weight_scale_inv",
                dtype: "F32",
                shape: &[1, 1],
                byte_len: 4,
            },
        ];
        let report =
            check_weights_against_contract(&c, &supplied).expect("inverse block scale suffices");
        assert_eq!(report.fp8_weights_with_scale, vec!["q.weight".to_owned()]);
    }

    /// The control that failed to fire, kept as a test so the stronger claim is
    /// not re-derived from the weaker guard above.
    ///
    /// A production NVFP4 export was repeated with the multiply deleted from the
    /// PLE dequant — `rows.cast(dtype)` instead of `rows.cast(dtype) * scale` —
    /// and its `gen_mef --weight-registry` sidecar came back NAME-IDENTICAL to
    /// the correct one: 295,945 entries either side, the FP8 table and its
    /// bfloat16 scale present in both, byte extents unchanged. The sidecar
    /// records the Python state dict handed to `init_all`, and the scale
    /// `Weight` is declared whenever the table is FP8, so a graph that stops
    /// reading it changes nothing the sidecar can see.
    ///
    /// The signature is real but lives only in the compiled artifact: the
    /// correct MEF contains `ngram_embedding.weight_scale` once, the corrupted
    /// one zero times, MAX having eliminated the now-dead external constant.
    /// That cannot be generalized into a check here — most registry names never
    /// appear literally in the MEF at all (394 of a 407-name sample were
    /// absent; subgraph factoring interns the per-expert constants), so
    /// "name present in the MEF bytes" is not a usable validator.
    ///
    /// Conclusion for whoever reads this next: a dropped in-graph multiply is
    /// not detectable from the weight contract, and the guard that catches it is
    /// a numerical test on the UN-NORMALIZED PLE output (the residual `Vg`),
    /// because the scale cancels everywhere else.
    #[test]
    fn the_contract_cannot_see_a_dropped_in_graph_multiply() {
        const TABLE: &str = "layers.1.ple.ple_embedding.ngram_embedding";
        // Exactly what both exports produced, correct and corrupted alike.
        let c = contract(&[
            (
                &format!("{TABLE}.weight"),
                entry("DType.float8_e4m3fn", &[4, 2]),
            ),
            (
                &format!("{TABLE}.weight_scale"),
                entry("DType.bfloat16", &[1]),
            ),
        ]);
        let table = format!("{TABLE}.weight");
        let scale = format!("{TABLE}.weight_scale");
        let supplied = [
            SuppliedWeight {
                name: &table,
                dtype: "F8_E4M3",
                shape: &[4, 2],
                byte_len: 8,
            },
            SuppliedWeight {
                name: &scale,
                dtype: "BF16",
                shape: &[1],
                byte_len: 2,
            },
        ];
        let report = check_weights_against_contract(&c, &supplied)
            .expect("the corrupted export passes this check, which is the finding");
        assert_eq!(report.fp8_weights_with_scale, vec![table]);
    }

    // ===== Recorded shard digests (DISTINF-815) ================================

    /// A unique temp directory per call, so concurrent runs of this binary
    /// never share one checkpoint directory.
    fn shard_tempdir(tag: &str) -> std::path::PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static COUNTER: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "mach-contract-shards-{tag}-{}-{}",
            std::process::id(),
            COUNTER.fetch_add(1, Ordering::Relaxed),
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn sha256_bytes(bytes: &[u8]) -> String {
        use sha2::{Digest, Sha256};
        format!("{:x}", Sha256::digest(bytes))
    }

    /// Two shards on disk, with the contract recording them.
    fn recorded_checkpoint(tag: &str) -> (std::path::PathBuf, WeightContract) {
        let dir = shard_tempdir(tag);
        std::fs::write(dir.join("shard-00001.safetensors"), b"target bytes A").unwrap();
        std::fs::write(dir.join("shard-00002.safetensors"), b"target bytes B").unwrap();
        let mut c = contract(&[("a.weight", entry("BF16", &[2]))]);
        c.checkpoint_weights_sha256 = BTreeMap::from([
            (
                "shard-00001.safetensors".to_owned(),
                sha256_bytes(b"target bytes A"),
            ),
            (
                "shard-00002.safetensors".to_owned(),
                sha256_bytes(b"target bytes B"),
            ),
        ]);
        (dir, c)
    }

    /// A recorded checkpoint verifies: every shard the loader would open,
    /// each at its recorded digest.
    #[test]
    fn recorded_shards_verify_against_the_checkpoint() {
        let (dir, c) = recorded_checkpoint("verify");
        assert_eq!(c.verify_checkpoint_shards(&dir), Ok(2));
        // The same checkpoint through one shard's file path — a
        // single-file checkpoint — verifies against its own name.
        let one = dir.join("shard-00001.safetensors");
        let mut single = contract(&[("a.weight", entry("BF16", &[2]))]);
        single.checkpoint_weights_sha256 = BTreeMap::from([(
            "shard-00001.safetensors".to_owned(),
            sha256_bytes(b"target bytes A"),
        )]);
        assert_eq!(single.verify_checkpoint_shards(&one), Ok(1));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The fine-tune case this module exists for: same names, dtypes and
    /// shapes — the registry agrees — but the shard bytes moved, so the
    /// boot that verifies the record must refuse the checkpoint.
    #[test]
    fn a_fine_tuned_checkpoint_is_refused_at_its_recorded_digest() {
        let (dir, c) = recorded_checkpoint("finetune");
        std::fs::write(dir.join("shard-00002.safetensors"), b"fine-tuned B").unwrap();
        let err = c
            .verify_checkpoint_shards(&dir)
            .expect_err("different bytes must refuse");
        assert!(
            err.contains("shard-00002.safetensors does not match the sha256"),
            "{err}"
        );
        assert!(err.contains("re-export it with gen_mef"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The recorded set must be exactly the shards the loader opens: a
    /// checkpoint holding one more (or one fewer) shard than the record
    /// serves different bytes than the identity claims, so both directions
    /// refuse.
    #[test]
    fn a_shard_set_disagreement_is_refused_in_both_directions() {
        let (dir, c) = recorded_checkpoint("set");
        std::fs::write(dir.join("shard-00003.safetensors"), b"extra shard").unwrap();
        let err = c
            .verify_checkpoint_shards(&dir)
            .expect_err("an unrecorded shard must refuse");
        assert!(err.contains("does not record exactly"), "{err}");
        std::fs::remove_file(dir.join("shard-00003.safetensors")).unwrap();
        assert_eq!(c.verify_checkpoint_shards(&dir), Ok(2));
        std::fs::remove_file(dir.join("shard-00001.safetensors")).unwrap();
        assert!(
            c.verify_checkpoint_shards(&dir).is_err(),
            "a missing recorded shard must refuse"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A contract that records no shards verifies nothing: pre-recording
    /// exports keep booting, `Ok(0)` saying the shards went unchecked.
    #[test]
    fn a_record_less_contract_verifies_nothing() {
        let (dir, mut c) = recorded_checkpoint("unrecorded");
        c.checkpoint_weights_sha256.clear();
        assert_eq!(c.verify_checkpoint_shards(&dir), Ok(0));
        // Even over a checkpoint the record never described.
        std::fs::write(dir.join("shard-00003.safetensors"), b"extra shard").unwrap();
        assert_eq!(c.verify_checkpoint_shards(&dir), Ok(0));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A malformed recorded digest is a broken contract, never a
    /// checkpoint mismatch: it refuses before any file is read.
    #[test]
    fn a_malformed_recorded_digest_is_refused() {
        let (dir, mut c) = recorded_checkpoint("malformed");
        c.checkpoint_weights_sha256.insert(
            "shard-00001.safetensors".to_owned(),
            "not-a-digest".to_owned(),
        );
        let err = c
            .verify_checkpoint_shards(&dir)
            .expect_err("a malformed digest must refuse");
        assert!(err.contains("not a lowercase SHA-256 hex string"), "{err}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The form check and the comparison agree on case: a digest in
    /// uppercase hex — the bytes may be right, the record is malformed —
    /// refuses at the form check rather than falling through to a
    /// case-sensitive mismatch that reads as a moved checkpoint.
    #[test]
    fn an_uppercase_recorded_digest_is_refused_at_the_form_check() {
        let (dir, c) = recorded_checkpoint("uppercase");
        let uppercase = sha256_bytes(b"target bytes A").to_uppercase();
        let mut upper = c.clone();
        upper
            .checkpoint_weights_sha256
            .insert("shard-00001.safetensors".to_owned(), uppercase);
        let err = upper
            .verify_checkpoint_shards(&dir)
            .expect_err("an uppercase digest is a malformed record");
        assert!(
            err.contains("not a lowercase SHA-256 hex string")
                && !err.contains("does not match the sha256"),
            "{err}"
        );
        // The lowercase record of the same bytes still verifies.
        assert_eq!(c.verify_checkpoint_shards(&dir), Ok(2));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The sidecar parses the recorded digests under the same name the
    /// pipeline-stage manifest uses, and contracts that predate the field
    /// deserialize with none.
    #[test]
    fn the_sidecar_carries_the_recorded_shard_digests() {
        let dir = shard_tempdir("sidecar");
        let mef = dir.join("model.mef");
        std::fs::write(&mef, b"mef bytes").unwrap();
        let sha = sha256_bytes(b"mef bytes");
        let raw = format!(
            r#"{{"model":"m","mef_sha256":"{sha}","num_weights":1,"weights":{{"a.weight":{{"dtype":"BF16","shape":[2]}}}},"checkpoint_weights_sha256":{{"s0.safetensors":"{sha}"}}}}"#
        );
        std::fs::write(weight_contract_path(&mef.to_string_lossy()), raw).unwrap();
        let c = read_weight_contract(&mef.to_string_lossy())
            .expect("sidecar parses")
            .expect("bound sidecar");
        assert_eq!(
            c.checkpoint_weights_sha256,
            BTreeMap::from([("s0.safetensors".to_owned(), sha.clone())]),
        );
        let legacy = format!(
            r#"{{"model":"m","mef_sha256":"{sha}","num_weights":1,"weights":{{"a.weight":{{"dtype":"BF16","shape":[2]}}}}}}"#
        );
        std::fs::write(weight_contract_path(&mef.to_string_lossy()), legacy).unwrap();
        let c = read_weight_contract(&mef.to_string_lossy())
            .expect("legacy sidecar parses")
            .expect("bound sidecar");
        assert!(
            c.checkpoint_weights_sha256.is_empty(),
            "a pre-recording contract deserializes with no shard records"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}

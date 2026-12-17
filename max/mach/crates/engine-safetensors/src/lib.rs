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
//! Memory-mapped safetensors parser + `WeightLoader`.
//!
//! Direct port of `InferenceEngine/SafeTensors.{h,cpp}` from the C++
//! prototype. Two public types:
//!
//! - [`SafeTensorsFile`] — reads a single `.safetensors` file via
//!   memory mapping. Holds the mmap and a name → [`TensorEntry`] map
//!   that records each tensor's dtype, shape, and byte slice within
//!   the file. Zero-copy: the slice returned by
//!   [`SafeTensorsFile::tensor_bytes`] borrows from the mmap.
//!
//! - [`WeightLoader`] — opens every `.safetensors` file in a directory
//!   (sorted) and exposes their tensors as a single flat iterator,
//!   renaming each tensor through a closure or a pipeline artifact's weight
//!   transform ([`engine_core::pipeline_artifact::WeightTransform`]).
//!
//! [`contract`] adds the third: the dtype/shape cross-check against the MEF's
//! own weight-registry contract, which the `(name, pointer)` handoff to MAX
//! cannot express.
//!
//! ## File format
//!
//! ```text
//! [8 bytes: header_length LE] [JSON header] [raw tensor data]
//! ```
//!
//! The JSON header maps tensor names to `{ dtype, shape,
//! data_offsets: [start, end] }`. Offsets are relative to the start
//! of the raw-data region (i.e. byte `8 + header_length`).

use std::{
    borrow::Cow,
    fmt,
    fs::File,
    path::{Path, PathBuf},
};

use engine_core::{
    WeightAdaptation,
    pipeline_artifact::{Adapted, WeightTransform},
};
use hashbrown::HashMap;
use memmap2::Mmap;
use serde::{
    Deserializer,
    de::{MapAccess, Visitor},
};
use serde_json::Value;
use smallvec::SmallVec;
use thiserror::Error;

mod adapt;
pub mod contract;
mod minimax_m3;
mod minimax_m3_vision;
mod pinned;
mod prefetch;
use adapt::RawWeight;
pub use adapt::{AdaptedWeight, f32_bits_to_bf16_bits, narrow_f32_to_bf16};
pub use contract::{
    ContractEntry, ContractReport, SuppliedWeight, WeightContract, WeightResidency,
    canonical_dtype, check_in_parallel, check_weight_devices, check_weights_against_contract,
    check_weights_exactly, read_weight_contract, strict_violations, supplied_from_adapted,
    verify_shards, weight_contract_path,
};
use minimax_m3::{adapt_minimax_m3, adapt_minimax_m3_dspark_draft};
pub use minimax_m3_vision::{MINIMAX_M3_VISION_PATCH_EMBED, minimax_m3_vision_weight_name};
use pinned::PinnedSpans;
pub use pinned::{host_page_size, page_span};
pub use prefetch::prefetch_files;

/// JSON header parsed as an ordered list of (key, value) pairs that
/// preserves duplicate keys. `serde_json::Value::Object` collapses
/// duplicate keys silently; this newtype lets `open()` detect and
/// reject the safetensors-format violation of repeated tensor names.
struct OrderedEntries(Vec<(String, Value)>);

impl<'de> serde::Deserialize<'de> for OrderedEntries {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        struct OrderedEntriesVisitor;
        impl<'de> Visitor<'de> for OrderedEntriesVisitor {
            type Value = OrderedEntries;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a JSON object")
            }
            fn visit_map<M>(self, mut access: M) -> Result<Self::Value, M::Error>
            where
                M: MapAccess<'de>,
            {
                let mut entries: Vec<(String, Value)> = Vec::new();
                while let Some((k, v)) = access.next_entry::<String, Value>()? {
                    entries.push((k, v));
                }
                Ok(OrderedEntries(entries))
            }
        }
        deserializer.deserialize_map(OrderedEntriesVisitor)
    }
}

/// Reject headers larger than 100 MiB. Mirrors the C++ cap at
/// `SafeTensors.cpp:240` — a sanity guard against a malformed
/// `header_length` (or a malicious file) tricking us into asking
/// `serde_json` to parse an arbitrarily large region of the mmap.
const HEADER_LENGTH_CAP_BYTES: u64 = 100 * 1024 * 1024;

/// Bits-per-element for each safetensors dtype. Mirrors
/// `safetensors::Dtype::bitsize()` from the upstream crate. The
/// spec defines a closed set; `None` means the dtype is malformed
/// or out-of-spec, and the caller rejects the entry with
/// [`SafeTensorsError::UnknownDtype`]. Deliberately stricter than
/// `engine_core::dtype::dtype_bits`, which also accepts MAX's spellings
/// and any case: a header must use the spec's exact names.
///
/// Returns *bits* rather than bytes so sub-byte packed dtypes (`F4`,
/// `F6_E2M3`, `F6_E3M2`) compute the expected byte size correctly via
/// `ceil(num_elements * bits / 8)`.
///
/// Names per
/// <https://github.com/huggingface/safetensors/blob/main/safetensors/src/tensor.rs>.
fn dtype_bits(dtype: &str) -> Option<usize> {
    Some(match dtype {
        "F4" => 4,
        "F6_E2M3" | "F6_E3M2" => 6,
        "BOOL" | "U8" | "I8" | "F8_E5M2" | "F8_E4M3" | "F8_E8M0" | "F8_E4M3FNUZ"
        | "F8_E5M2FNUZ" => 8,
        "I16" | "U16" | "F16" | "BF16" => 16,
        "I32" | "U32" | "F32" => 32,
        "I64" | "U64" | "F64" | "C64" => 64,
        _ => return None,
    })
}

/// Errors returned by the safetensors parser.
#[derive(Debug, Error)]
pub enum SafeTensorsError {
    #[error("io error on {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("file too small (need at least 8 bytes for header length): {path}")]
    TooSmall { path: PathBuf },
    #[error("header length {header_len} exceeds remaining file size {remaining}: {path}")]
    BadHeaderLength {
        path: PathBuf,
        header_len: u64,
        remaining: u64,
    },
    #[error("header length {header_len} exceeds the {cap}-byte cap: {path}")]
    HeaderLengthOverCap {
        path: PathBuf,
        header_len: u64,
        cap: u64,
    },
    #[error("header is not valid JSON: {path}: {source}")]
    BadJson {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("tensor {name:?} in {path}: {reason}")]
    BadTensorEntry {
        path: PathBuf,
        name: String,
        reason: String,
    },
    #[error(
        "tensor {name:?} data_offsets [{start}, {end}] out of bounds (data region size {size}): {path}"
    )]
    OffsetsOutOfBounds {
        path: PathBuf,
        name: String,
        start: u64,
        end: u64,
        size: u64,
    },
    #[error("no .safetensors files in directory: {directory}")]
    EmptyDirectory { directory: PathBuf },
    #[error(
        "tensor {name:?} dtype={dtype} shape={shape:?} expects {expected} bytes but data_offsets gives {actual}: {path}"
    )]
    ByteSizeMismatch {
        path: PathBuf,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        expected: usize,
        actual: usize,
    },
    #[error(
        "tensor data is not contiguous: {reason} (data region size {data_region_size}): {path}"
    )]
    NonContiguousRanges {
        path: PathBuf,
        data_region_size: usize,
        reason: String,
    },
    #[error("duplicate tensor name {name:?} in header: {path}")]
    DuplicateTensorName { path: PathBuf, name: String },
    #[error("unknown dtype {dtype:?} for tensor {name:?}: {path}")]
    UnknownDtype {
        path: PathBuf,
        name: String,
        dtype: String,
    },
    #[error("checkpoint weights {first:?} and {second:?} both adapt to {name:?}")]
    WeightTransformCollision {
        name: String,
        first: String,
        second: String,
    },
}

/// Metadata for a single tensor within a safetensors file. The
/// raw bytes are accessed via [`SafeTensorsFile::tensor_bytes`].
///
/// Stores byte offsets relative to the file's raw-data region (i.e.
/// relative to byte `8 + header_length`). The C++ port stores a raw
/// pointer `data: *const std::byte`; Rust uses offsets so the entry
/// doesn't self-reference into the mmap that owns it.
#[derive(Clone, Debug)]
pub struct TensorEntry {
    pub dtype: String,
    pub shape: SmallVec<[usize; 6]>,
    /// Offset from the start of the data region.
    pub data_offset: usize,
    pub byte_size: usize,
}

/// Memory-mapped reader for a single `.safetensors` file.
pub struct SafeTensorsFile {
    path: PathBuf,
    mmap: Mmap,
    /// Byte offset from the start of the file to the start of the
    /// raw-tensor-data region (i.e. `8 + header_length`).
    data_region_start: usize,
    tensors: HashMap<String, TensorEntry>,
    /// Page spans registered with the driver; `release_all_pages` skips them.
    pinned: PinnedSpans,
}

impl SafeTensorsFile {
    /// Open a `.safetensors` file via memory mapping and parse its
    /// header. Mirrors the C++ `SafeTensorsFile::open(path)` factory.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SafeTensorsError> {
        let path = path.as_ref().to_path_buf();
        let file = File::open(&path).map_err(|e| SafeTensorsError::Io {
            path: path.clone(),
            source: e,
        })?;
        // SAFETY: `Mmap::map` is unsafe because the OS-level mapping
        // becomes UB if the underlying file is truncated or mutated
        // concurrently. We do not write to or truncate the file
        // ourselves; concurrent external mutation is a caller-side
        // contract for any mmap-based reader. (The `File` handle is
        // dropped after this call; the kernel keeps the inode alive
        // for the mmap.)
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| SafeTensorsError::Io {
            path: path.clone(),
            source: e,
        })?;

        if mmap.len() < 8 {
            return Err(SafeTensorsError::TooSmall { path });
        }
        let mut len_bytes = [0u8; 8];
        len_bytes.copy_from_slice(&mmap[..8]);
        let header_len = u64::from_le_bytes(len_bytes);

        // Cap check first so a malicious/garbled header_len of e.g.
        // u64::MAX in a tiny file fails with a meaningful error
        // before we look at remaining file size.
        if header_len > HEADER_LENGTH_CAP_BYTES {
            return Err(SafeTensorsError::HeaderLengthOverCap {
                path,
                header_len,
                cap: HEADER_LENGTH_CAP_BYTES,
            });
        }
        let remaining = (mmap.len() - 8) as u64;
        if header_len > remaining {
            return Err(SafeTensorsError::BadHeaderLength {
                path,
                header_len,
                remaining,
            });
        }
        let header_len_usize =
            usize::try_from(header_len).map_err(|_| SafeTensorsError::BadHeaderLength {
                path: path.clone(),
                header_len,
                remaining,
            })?;

        let json_bytes = &mmap[8..8 + header_len_usize];
        let data_region_start = 8 + header_len_usize;
        let data_region_size = mmap.len() - data_region_start;

        // Parse the JSON header into an ordered list of (name, value)
        // pairs preserving duplicates — `serde_json::Value::Object`
        // silently collapses duplicate keys, which would mask the
        // safetensors-spec violation of repeated tensor names.
        let entries: OrderedEntries =
            serde_json::from_slice(json_bytes).map_err(|e| SafeTensorsError::BadJson {
                path: path.clone(),
                source: e,
            })?;

        // First pass: detect duplicates with a typed error.
        let mut seen_names: hashbrown::HashSet<&str> = hashbrown::HashSet::new();
        for (name, _) in &entries.0 {
            if !seen_names.insert(name.as_str()) {
                return Err(SafeTensorsError::DuplicateTensorName {
                    path,
                    name: name.clone(),
                });
            }
        }

        // Second pass: build the tensors map.
        let mut tensors: HashMap<String, TensorEntry> = HashMap::new();
        for (name, value) in &entries.0 {
            // `__metadata__` is a reserved key for optional metadata.
            if name == "__metadata__" {
                continue;
            }
            let entry = parse_tensor_entry(&path, name, value, data_region_size)?;
            tensors.insert(name.clone(), entry);
        }

        validate_contiguous_coverage(&path, &tensors, data_region_size)?;

        Ok(Self {
            path,
            mmap,
            data_region_start,
            tensors,
            pinned: PinnedSpans::default(),
        })
    }

    /// All parsed tensor entries by name.
    #[must_use]
    pub fn tensors(&self) -> &HashMap<String, TensorEntry> {
        &self.tensors
    }

    /// Raw byte slice for a tensor, or `None` if the name is absent.
    /// The returned slice borrows from the mmap.
    #[must_use]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensors.get(name)?;
        let start = self.data_region_start + entry.data_offset;
        let end = start + entry.byte_size;
        Some(&self.mmap[start..end])
    }

    /// Offset of `bytes` in this mapping, if it lies wholly inside it.
    fn offset_of(&self, bytes: &[u8]) -> Option<usize> {
        let offset = (bytes.as_ptr() as usize).checked_sub(self.mmap.as_ptr() as usize)?;
        (offset.checked_add(bytes.len())? <= self.mmap.len()).then_some(offset)
    }

    /// Rounds `bytes`, a slice of this mapping, out to whole pages, hands the
    /// span's base and length to `register` (the driver registration) and, if
    /// that succeeds, excludes the span from [`Self::release_all_pages`] from
    /// then on. `None` if `bytes` is empty or not inside the mapping.
    ///
    /// The span may cover the ends of neighbouring tensors, which stay
    /// resident with it.
    pub fn pin_span<T, E>(
        &self,
        bytes: &[u8],
        register: impl FnOnce(*const u8, usize) -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        let span = page_span(self.offset_of(bytes)?, bytes.len(), host_page_size())?;
        let pinned = register(self.mmap[span.start..].as_ptr(), span.len());
        if pinned.is_ok() {
            self.pinned.add(span);
        }
        Some(pinned)
    }

    /// Drops this process's resident pages of the whole file except spans from
    /// [`Self::pin_span`], then evicts its clean pages from the page cache so
    /// they stop counting against host memory at all (the driver's pins keep
    /// the registered ones). Returns the bytes released.
    ///
    /// The mapping is read-only and file-backed, so a later read faults the
    /// same bytes back in from the file: borrowed slices stay valid.
    #[must_use]
    pub fn release_all_pages(&self) -> usize {
        let released = self.release_mapped_pages();
        // The cache is per inode, so a fresh descriptor evicts the same
        // pages; a failure only leaves reclaimable cache, so it is ignored.
        if let Ok(file) = File::open(&self.path) {
            #[cfg(target_os = "linux")]
            let _ = nix::fcntl::posix_fadvise(
                &file,
                0,
                0,
                nix::fcntl::PosixFadviseAdvice::POSIX_FADV_DONTNEED,
            );
            // macOS has no posix_fadvise.
            #[cfg(not(target_os = "linux"))]
            let _ = file;
        }
        released
    }

    /// Drops this process's resident pages of the whole file except spans from
    /// [`Self::pin_span`], leaving the page cache alone: the bytes stop
    /// counting against this process, and a later read refaults them from the
    /// cache rather than the disk. Returns the bytes released.
    #[must_use]
    pub fn release_mapped_pages(&self) -> usize {
        let mut released = 0;
        for range in self.pinned.complement(self.mmap.len()) {
            // SAFETY: MADV_DONTNEED on a read-only file-backed mapping only
            // drops page-table entries; the content is refetched unchanged on
            // access, since nothing writes the file (see `open`).
            let advised = unsafe {
                self.mmap.unchecked_advise_range(
                    memmap2::UncheckedAdvice::DontNeed,
                    range.start,
                    range.len(),
                )
            };
            if advised.is_ok() {
                released += range.len();
            }
        }
        released
    }

    /// Path the file was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[allow(clippy::too_many_lines)] // dominated by repeated typed-error construction; refactor would obscure the per-field validation flow
fn parse_tensor_entry(
    file_path: &Path,
    name: &str,
    value: &Value,
    data_region_size: usize,
) -> Result<TensorEntry, SafeTensorsError> {
    let obj = value
        .as_object()
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "entry is not a JSON object".into(),
        })?;

    let dtype = obj
        .get("dtype")
        .and_then(Value::as_str)
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "missing or non-string `dtype`".into(),
        })?
        .to_string();

    let shape_value = obj
        .get("shape")
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "missing `shape`".into(),
        })?;
    let shape_arr = shape_value
        .as_array()
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "`shape` is not an array".into(),
        })?;
    let mut shape: SmallVec<[usize; 6]> = SmallVec::with_capacity(shape_arr.len());
    for dim in shape_arr {
        let n = dim
            .as_u64()
            .ok_or_else(|| SafeTensorsError::BadTensorEntry {
                path: file_path.to_path_buf(),
                name: name.to_string(),
                reason: "non-integer shape entry".into(),
            })?;
        shape.push(
            usize::try_from(n).map_err(|_| SafeTensorsError::BadTensorEntry {
                path: file_path.to_path_buf(),
                name: name.to_string(),
                reason: "shape entry too large for usize".into(),
            })?,
        );
    }

    let offsets = obj
        .get("data_offsets")
        .and_then(Value::as_array)
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "missing or non-array `data_offsets`".into(),
        })?;
    if offsets.len() != 2 {
        return Err(SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: format!("`data_offsets` has {} entries, expected 2", offsets.len()),
        });
    }
    let start = offsets[0]
        .as_u64()
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "`data_offsets[0]` not a non-negative integer".into(),
        })?;
    let end = offsets[1]
        .as_u64()
        .ok_or_else(|| SafeTensorsError::BadTensorEntry {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            reason: "`data_offsets[1]` not a non-negative integer".into(),
        })?;
    let data_region_size_u64 = data_region_size as u64;
    if end < start || end > data_region_size_u64 {
        return Err(SafeTensorsError::OffsetsOutOfBounds {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            start,
            end,
            size: data_region_size_u64,
        });
    }

    // Cast safe: bounds-checked above against `data_region_size: usize`.
    let data_offset = usize::try_from(start).expect("data_offset fits in usize (bounds-checked)");
    let byte_size = usize::try_from(end - start).expect("byte_size fits in usize (bounds-checked)");

    // Validate byte_size against ceil(num_elements * bits / 8).
    // The safetensors spec defines a closed set of dtypes; anything
    // else is malformed. Sub-byte dtypes (F4 = 4 bits, F6_E2M3 /
    // F6_E3M2 = 6 bits) are packed: the ceil formula gives the
    // correct expected byte count.
    let bits = dtype_bits(&dtype).ok_or_else(|| SafeTensorsError::UnknownDtype {
        path: file_path.to_path_buf(),
        name: name.to_string(),
        dtype: dtype.clone(),
    })?;
    // Scalar (empty shape) is one element. Product of dims otherwise.
    let mut num_elements: usize = 1;
    for &dim in &shape {
        num_elements =
            num_elements
                .checked_mul(dim)
                .ok_or_else(|| SafeTensorsError::BadTensorEntry {
                    path: file_path.to_path_buf(),
                    name: name.to_string(),
                    reason: "shape product overflowed usize".into(),
                })?;
    }
    let total_bits =
        num_elements
            .checked_mul(bits)
            .ok_or_else(|| SafeTensorsError::BadTensorEntry {
                path: file_path.to_path_buf(),
                name: name.to_string(),
                reason: "total bit count overflowed usize".into(),
            })?;
    let expected = total_bits.div_ceil(8);
    if expected != byte_size {
        return Err(SafeTensorsError::ByteSizeMismatch {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            dtype,
            shape: shape.to_vec(),
            expected,
            actual: byte_size,
        });
    }

    Ok(TensorEntry {
        dtype,
        shape,
        data_offset,
        byte_size,
    })
}

/// Validate that the parsed tensor ranges fully cover the data
/// region with no overlap and no holes — the safetensors format
/// invariant. Zero-sized entries are allowed anywhere; the
/// non-zero entries must tile `[0, data_region_size)`.
fn validate_contiguous_coverage(
    file_path: &Path,
    tensors: &HashMap<String, TensorEntry>,
    data_region_size: usize,
) -> Result<(), SafeTensorsError> {
    // Collect non-zero ranges with names (for diagnostics).
    let mut ranges: Vec<(usize, usize, &str)> = tensors
        .iter()
        .filter_map(|(name, entry)| {
            if entry.byte_size == 0 {
                None
            } else {
                Some((entry.data_offset, entry.byte_size, name.as_str()))
            }
        })
        .collect();
    ranges.sort_by_key(|&(off, _, _)| off);

    if ranges.is_empty() {
        // No non-zero tensors. The data region must itself be empty
        // for this to be well-formed; otherwise there are unindexed
        // bytes.
        if data_region_size != 0 {
            return Err(SafeTensorsError::NonContiguousRanges {
                path: file_path.to_path_buf(),
                data_region_size,
                reason: format!(
                    "no non-zero tensor entries but data region has {data_region_size} bytes"
                ),
            });
        }
        return Ok(());
    }

    let mut cursor: usize = 0;
    for (off, size, name) in &ranges {
        if *off < cursor {
            return Err(SafeTensorsError::NonContiguousRanges {
                path: file_path.to_path_buf(),
                data_region_size,
                reason: format!(
                    "tensor {name:?} at offset {off} overlaps with prior range ending at {cursor}"
                ),
            });
        }
        if *off > cursor {
            return Err(SafeTensorsError::NonContiguousRanges {
                path: file_path.to_path_buf(),
                data_region_size,
                reason: format!(
                    "hole of {hole} byte(s) before tensor {name:?} (expected offset {cursor}, found {off})",
                    hole = *off - cursor,
                ),
            });
        }
        cursor = off + size;
    }

    if cursor != data_region_size {
        return Err(SafeTensorsError::NonContiguousRanges {
            path: file_path.to_path_buf(),
            data_region_size,
            reason: format!(
                "trailing {trailing} unindexed byte(s) after last tensor (covered {cursor} of {data_region_size})",
                trailing = data_region_size - cursor,
            ),
        });
    }

    Ok(())
}

/// Opens every `.safetensors` file in a directory (in name-sorted
/// order) and exposes their tensors as a single flat iterator with
/// optional name remapping.
pub struct WeightLoader {
    files: Vec<SafeTensorsFile>,
    /// One entry per kept tensor across all files, in file order and
    /// `HashMap` order within a file.
    entries: Vec<LoadedTensor>,
    /// Weights the transform dropped, by the reason their `Ignore` rule gives.
    ignored: Vec<IgnoredWeights>,
}

struct LoadedTensor {
    renamed: String,
    file_index: usize,
    original: String,
    /// The dtype a `Bitcast` relabeled the tensor as, if one did.
    dtype: Option<&'static str>,
}

/// The checkpoint weights one `Ignore` reason covers, which
/// [`WeightLoader::load_with_transform`] left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IgnoredWeights {
    pub reason: String,
    pub count: usize,
}

/// Opens `directory` if it is a file, else every `.safetensors` file in it, in
/// lexicographic order.
fn open_files(directory: &Path) -> Result<Vec<SafeTensorsFile>, SafeTensorsError> {
    let directory = directory.to_path_buf();

    let mut file_paths: Vec<PathBuf> = Vec::new();
    if directory.is_file() {
        file_paths.push(directory.clone());
    } else {
        let read_dir = std::fs::read_dir(&directory).map_err(|e| SafeTensorsError::Io {
            path: directory.clone(),
            source: e,
        })?;
        for entry in read_dir {
            let entry = entry.map_err(|e| SafeTensorsError::Io {
                path: directory.clone(),
                source: e,
            })?;
            let path = entry.path();
            if path.extension().is_some_and(|ext| ext == "safetensors") {
                file_paths.push(path);
            }
        }
    }
    if file_paths.is_empty() {
        return Err(SafeTensorsError::EmptyDirectory { directory });
    }
    file_paths.sort();

    file_paths.into_iter().map(SafeTensorsFile::open).collect()
}

impl WeightLoader {
    /// Loads a selected file or every `.safetensors` file in `directory`, applying
    /// `name_transform` to each tensor's name. Files are processed
    /// in lexicographic order; tensor order *within* a file is
    /// `HashMap` order (consistent within a run, not reproducible
    /// across runs). Callers needing a total order across all
    /// tensors should sort the iteration themselves.
    pub fn load(
        directory: impl AsRef<Path>,
        name_transform: impl Fn(&str) -> String,
    ) -> Result<Self, SafeTensorsError> {
        let files = open_files(directory.as_ref())?;
        let mut entries: Vec<LoadedTensor> = Vec::new();
        for (file_index, file) in files.iter().enumerate() {
            for original in file.tensors().keys() {
                entries.push(LoadedTensor {
                    renamed: name_transform(original),
                    file_index,
                    original: original.clone(),
                    dtype: None,
                });
            }
        }

        Ok(Self {
            files,
            entries,
            ignored: Vec::new(),
        })
    }

    /// [`Self::load`], naming tensors by a pipeline artifact's weight transform
    /// rather than a rename closure. A tensor the transform ignores is left out,
    /// and one it bitcasts reports its new dtype.
    ///
    /// # Errors
    /// As [`Self::load`], and when the transform maps two tensors to one name.
    pub fn load_with_transform(
        directory: impl AsRef<Path>,
        transform: &WeightTransform,
    ) -> Result<Self, SafeTensorsError> {
        let files = open_files(directory.as_ref())?;
        let mut entries: Vec<LoadedTensor> = Vec::new();
        let mut sources: HashMap<String, String> = HashMap::new();
        let mut ignored: Vec<IgnoredWeights> = Vec::new();
        for (file_index, file) in files.iter().enumerate() {
            for (original, meta) in file.tensors() {
                match transform.adapt(original, &meta.dtype) {
                    Adapted::Ignored { reason } => {
                        match ignored.iter_mut().find(|i| i.reason == reason) {
                            Some(seen) => seen.count += 1,
                            None => ignored.push(IgnoredWeights {
                                reason: reason.to_owned(),
                                count: 1,
                            }),
                        }
                    }
                    Adapted::Weight { name, dtype } => {
                        if let Some(first) = sources.insert(name.clone(), original.clone()) {
                            return Err(SafeTensorsError::WeightTransformCollision {
                                name,
                                first,
                                second: original.clone(),
                            });
                        }
                        entries.push(LoadedTensor {
                            renamed: name,
                            file_index,
                            original: original.clone(),
                            dtype,
                        });
                    }
                }
            }
        }

        Ok(Self {
            files,
            entries,
            ignored,
        })
    }

    /// The weights [`Self::load_with_transform`] left out, by reason. Empty for
    /// a [`Self::load`].
    #[must_use]
    pub fn ignored(&self) -> &[IgnoredWeights] {
        &self.ignored
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// [`SafeTensorsFile::pin_span`] on whichever file's mapping holds `bytes`
    /// (a slice a borrowed [`AdaptedWeight`] carries).
    pub fn pin_span<T, E>(
        &self,
        bytes: &[u8],
        register: impl FnOnce(*const u8, usize) -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        let file = self.files.iter().find(|f| f.offset_of(bytes).is_some())?;
        file.pin_span(bytes, register)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Number of underlying files opened.
    #[must_use]
    pub fn file_count(&self) -> usize {
        self.files.len()
    }

    /// The opened files' paths, in load order.
    pub fn paths(&self) -> impl Iterator<Item = &Path> + '_ {
        self.files.iter().map(SafeTensorsFile::path)
    }

    /// Iterate `(renamed_name, raw_bytes)` pairs across every tensor in
    /// every loaded file. Files come in load order; within a file the
    /// order matches `HashMap` iteration (unstable but consistent
    /// within a single run).
    pub fn iter(&self) -> impl Iterator<Item = (&str, &[u8])> + '_ {
        self.entries.iter().map(move |entry| {
            let file = &self.files[entry.file_index];
            let bytes = file
                .tensor_bytes(&entry.original)
                .expect("loader entry references a tensor that no longer exists");
            (entry.renamed.as_str(), bytes)
        })
    }

    /// Iterate `(renamed_name, original_name, TensorEntry)` triples.
    /// Useful when callers need dtype/shape metadata, not just bytes.
    pub fn iter_with_metadata(&self) -> impl Iterator<Item = (&str, &str, &TensorEntry)> + '_ {
        self.entries.iter().map(move |entry| {
            let file = &self.files[entry.file_index];
            let meta = file
                .tensors()
                .get(&entry.original)
                .expect("loader entry references a tensor that no longer exists");
            (entry.renamed.as_str(), entry.original.as_str(), meta)
        })
    }

    /// Iterate `(renamed_name, dtype, shape, bytes)` for every tensor: the
    /// per-tensor view the weight adaptations read. The dtype is the one a
    /// weight transform's `Bitcast` relabeled the tensor as, if one did.
    fn iter_tensors(&self) -> impl Iterator<Item = (&str, &str, &[usize], &[u8])> + '_ {
        self.entries.iter().map(move |entry| {
            let file = &self.files[entry.file_index];
            let meta = file
                .tensors()
                .get(&entry.original)
                .expect("loader entry references a tensor that no longer exists");
            let bytes = file
                .tensor_bytes(&entry.original)
                .expect("loader entry references a tensor that no longer exists");
            (
                entry.renamed.as_str(),
                entry.dtype.unwrap_or(meta.dtype.as_str()),
                meta.shape.as_slice(),
                bytes,
            )
        })
    }

    /// The `(name, dtype, shape, byte_len)` view the MEF weight-registry
    /// cross-check needs, for a rename-only load (no adaptation). The
    /// `(name, pointer)` table Mach hands MAX drops all three of the trailing
    /// fields; see [`contract`].
    #[must_use]
    pub fn supplied_weights(&self) -> Vec<contract::SuppliedWeight<'_>> {
        self.entries
            .iter()
            .map(|entry| {
                let meta = self.files[entry.file_index]
                    .tensors()
                    .get(&entry.original)
                    .expect("loader entry references a tensor that no longer exists");
                contract::SuppliedWeight {
                    name: entry.renamed.as_str(),
                    dtype: entry.dtype.unwrap_or(meta.dtype.as_str()),
                    shape: meta.shape.as_slice(),
                    byte_len: meta.byte_size,
                }
            })
            .collect()
    }

    /// Produce the logical adapted weight set for `adaptation`.
    /// [`WeightAdaptation::Standard`] is byte-identical to [`Self::iter`].
    #[must_use]
    pub fn adapt(&self, adaptation: &WeightAdaptation) -> Vec<AdaptedWeight<'_>> {
        match adaptation {
            WeightAdaptation::Standard => self
                .iter_tensors()
                .map(|(renamed, dtype, shape, bytes)| AdaptedWeight {
                    name: renamed.to_owned(),
                    dtype: dtype.to_owned(),
                    shape: shape.into(),
                    bytes: Cow::Borrowed(bytes),
                })
                .collect(),
            WeightAdaptation::MiniMaxM3 { num_hidden_layers } => {
                let mut out = Vec::new();
                adapt_minimax_m3(&self.raw_weights(), *num_hidden_layers, &mut |w| {
                    out.push(w);
                });
                out
            }
        }
    }

    /// The MiniMax-M3.1 `DSpark` drafter's weights under the names MAX's draft
    /// module declares (see `adapt_minimax_m3_dspark_draft`), every one
    /// borrowed from the mmap. A drafter has its own entry point because it is
    /// never a model's base adaptation.
    ///
    /// # Panics
    /// When the checkpoint holds a tensor outside the drafter module.
    #[must_use]
    pub fn adapt_minimax_m3_dspark_draft(&self, num_draft_layers: usize) -> Vec<AdaptedWeight<'_>> {
        let mut out = Vec::new();
        adapt_minimax_m3_dspark_draft(&self.raw_weights(), num_draft_layers, &mut |w| {
            out.push(w);
        });
        out
    }

    /// [`SafeTensorsFile::release_mapped_pages`] for every file, returning the
    /// bytes covered.
    #[must_use]
    pub fn release_mapped_pages(&self) -> usize {
        self.files
            .iter()
            .map(SafeTensorsFile::release_mapped_pages)
            .sum()
    }

    /// [`SafeTensorsFile::release_all_pages`] for every file, returning the
    /// bytes covered.
    #[must_use]
    pub fn release_all_pages(&self) -> usize {
        self.files
            .iter()
            .map(SafeTensorsFile::release_all_pages)
            .sum()
    }

    /// The MiniMax-M3 vision-tower weights the vision MEF binds, sorted by
    /// name: MAX's names, every tensor as stored and borrowed from the mmap.
    /// The loader's renames do not apply.
    ///
    /// # Errors
    ///
    /// A checkpoint without the tower, or two tensors mapping to one vision
    /// name.
    pub fn adapt_minimax_m3_vision(&self) -> Result<Vec<AdaptedWeight<'_>>, String> {
        minimax_m3_vision::adapt_minimax_m3_vision(&self.raw_weights())
    }

    /// Every tensor as a [`RawWeight`] carrying its ORIGINAL checkpoint name
    /// (adaptations own their renames; the loader's `name_transform` does not
    /// apply on this path).
    fn raw_weights(&self) -> Vec<RawWeight<'_>> {
        self.entries
            .iter()
            .map(|entry| {
                let file = &self.files[entry.file_index];
                let meta = file
                    .tensors()
                    .get(&entry.original)
                    .expect("loader entry references a tensor that no longer exists");
                let bytes = file
                    .tensor_bytes(&entry.original)
                    .expect("loader entry references a tensor that no longer exists");
                RawWeight {
                    name: entry.original.as_str(),
                    dtype: meta.dtype.as_str(),
                    shape: meta.shape.as_slice(),
                    bytes,
                }
            })
            .collect()
    }
}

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
//! Two public types:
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
    ffi::{CStr, CString},
    fs::File,
    path::{Path, PathBuf},
};

use hashbrown::HashMap;
use max_sys::{
    M_Device, M_DeviceType, M_Safetensors, M_Status, M_freeSafetensors, M_freeStatus, M_getError,
    M_getSafetensorCount, M_getSafetensorData, M_getSafetensorDataOffset,
    M_getSafetensorDataRegion, M_getSafetensorDataRegionSize, M_getSafetensorDtypeName,
    M_getSafetensorMappingBase, M_getSafetensorMappingSize, M_getSafetensorName,
    M_getSafetensorNumBytes, M_getSafetensorRank, M_getSafetensorShape, M_isError,
    M_loadSafetensors, M_newDevice, M_newStatus,
};
use memmap2::Mmap;
use smallvec::SmallVec;
use thiserror::Error;

use crate::pipeline_artifact::{Adapted, WeightTransform};

pub mod synthetic;
pub use synthetic::SyntheticWeight;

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
/// relative to byte `8 + header_length`), not a pointer, so the entry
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
    /// The C++ reader's handle. It owns the file mapping its entries borrow.
    /// Null for a synthetic file, whose mapping `mmap` keeps alive instead.
    handle: *mut M_Safetensors,
    /// The mapping a synthetic file owns, since it has no file to open.
    #[allow(dead_code)]
    mmap: Option<Mmap>,
    /// The file mapping, header included: the range a caller registers or
    /// releases pages over.
    mapping: *const u8,
    mapping_size: usize,
    /// Start of the raw-tensor-data region every entry's `data_offset`
    /// indexes into.
    data_region: *const u8,
    /// Size of that region.
    #[allow(dead_code)]
    data_region_size: usize,
    tensors: HashMap<String, TensorEntry>,
}

impl SafeTensorsFile {
    /// Open a `.safetensors` file through MAX's C++ reader.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SafeTensorsError> {
        let path = path.as_ref().to_path_buf();
        let native = CString::new(path.as_os_str().to_string_lossy().as_bytes()).map_err(|e| {
            SafeTensorsError::Io {
                path: path.clone(),
                source: std::io::Error::other(e),
            }
        })?;

        // SAFETY: every pointer handed to the C API outlives its call, and
        // each handle is freed on the path that created it.
        let loaded = unsafe {
            let status = M_newStatus();
            // One host device for the process: the runtime copies weights to
            // an accelerator at model init, and creating and freeing a device
            // per load races when loads overlap.
            let device = host_device();
            let mut paths: [*const std::ffi::c_char; 1] = [native.as_ptr()];
            let handle = M_loadSafetensors(paths.as_mut_ptr(), 1, device, status);

            let failure = if M_isError(status) != 0 {
                Some(status_message(status))
            } else {
                None
            };
            M_freeStatus(status);
            if handle.is_null() || failure.is_some() {
                return Err(classify_load_failure(
                    &path,
                    failure.unwrap_or_else(|| "load failed".to_string()),
                ));
            }

            // The entries answer their own metadata; the region base turns
            // their addresses into the offsets `TensorEntry` stores.
            let count = M_getSafetensorCount(handle);
            let mapping = M_getSafetensorMappingBase(handle).cast::<u8>();
            let mapping_size = M_getSafetensorMappingSize(handle);
            let data_region = M_getSafetensorDataRegion(handle).cast::<u8>();
            let data_region_size = M_getSafetensorDataRegionSize(handle);
            let status = M_newStatus();

            let mut tensors: HashMap<String, TensorEntry> = HashMap::new();
            for index in 0..count {
                let name = M_getSafetensorName(handle, index);
                if name.is_null() {
                    M_freeStatus(status);
                    M_freeSafetensors(handle);
                    return Err(SafeTensorsError::TooSmall { path: path.clone() });
                }
                let name_str = CStr::from_ptr(name).to_string_lossy().into_owned();

                let dtype = M_getSafetensorDtypeName(handle, name, status);
                let data = M_getSafetensorData(handle, name, status);
                let byte_size = M_getSafetensorNumBytes(handle, name, status);
                // A zero-length tensor may have no address at all.
                if dtype.is_null() || (data.is_null() && byte_size != 0) || M_isError(status) != 0 {
                    let message = status_message(status);
                    M_freeStatus(status);
                    M_freeSafetensors(handle);
                    return Err(SafeTensorsError::Io {
                        path: path.clone(),
                        source: std::io::Error::other(message),
                    });
                }

                let rank = M_getSafetensorRank(handle, name, status);
                let mut shape: Vec<i64> = vec![0; rank];
                M_getSafetensorShape(handle, name, shape.as_mut_ptr(), status);
                // The reader rejects a negative dimension, so this cannot fail
                // for a header it accepted.
                let shape: SmallVec<[usize; 6]> = shape
                    .iter()
                    .map(|dim| usize::try_from(*dim).unwrap_or_default())
                    .collect();

                tensors.insert(
                    name_str,
                    TensorEntry {
                        dtype: CStr::from_ptr(dtype).to_string_lossy().into_owned(),
                        shape,
                        // The header's offset, not the address: a
                        // zero-length tensor has no address.
                        data_offset: M_getSafetensorDataOffset(handle, name, status),
                        byte_size,
                    },
                );
            }
            M_freeStatus(status);

            (
                handle,
                mapping,
                mapping_size,
                data_region,
                data_region_size,
                tensors,
            )
        };

        let (handle, mapping, mapping_size, data_region, data_region_size, tensors) = loaded;
        // The checks the header format implies but the reader does not make:
        // dtype spelling, byte size against shape, and full coverage.
        for (name, entry) in &tensors {
            if let Err(e) = validate_tensor_entry(&path, name.as_str(), entry, data_region_size) {
                unsafe { M_freeSafetensors(handle) };
                return Err(e);
            }
        }
        if let Err(e) = validate_contiguous_coverage(&path, &tensors, data_region_size) {
            unsafe { M_freeSafetensors(handle) };
            return Err(e);
        }

        Ok(Self {
            path,
            handle,
            mmap: None,
            mapping,
            mapping_size,
            data_region,
            data_region_size,
            tensors,
        })
    }

    /// All parsed tensor entries by name.
    #[must_use]
    pub fn tensors(&self) -> &HashMap<String, TensorEntry> {
        &self.tensors
    }

    /// Raw byte slice for a tensor, or `None` if the name is absent.
    /// The returned slice borrows from the reader's mapping.
    #[must_use]
    pub fn tensor_bytes(&self, name: &str) -> Option<&[u8]> {
        let entry = self.tensors.get(name)?;
        Some(self.slice_at(entry.data_offset, entry.byte_size))
    }

    /// The bytes `[offset, offset + byte_size)` of the data region.
    fn slice_at(&self, offset: usize, byte_size: usize) -> &[u8] {
        // SAFETY: every offset came from the reader's own data region, and the
        // handle that owns it lives as long as `self`.
        unsafe { std::slice::from_raw_parts(self.data_region.add(offset), byte_size) }
    }

    /// Drops this process's resident pages of the whole file, then evicts its
    /// clean pages from the page cache so they stop counting against host
    /// memory at all. Returns the bytes released.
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

    /// Drops this process's resident pages of the whole file, leaving the page
    /// cache alone: the bytes stop counting against this process, and a later
    /// read refaults them from the cache rather than the disk. Returns the
    /// bytes released.
    #[must_use]
    pub fn release_mapped_pages(&self) -> usize {
        // SAFETY: MADV_DONTNEED on a read-only file-backed mapping only drops
        // page-table entries; the content is refetched unchanged on access,
        // since nothing writes the file.
        let advised = unsafe {
            nix::libc::madvise(
                self.mapping.cast_mut().cast(),
                self.mapping_size,
                nix::libc::MADV_DONTNEED,
            )
        };
        if advised == 0 { self.mapping_size } else { 0 }
    }

    /// Path the file was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }
}

// SAFETY: a `SafeTensorsFile` crosses a thread boundary only to be read from
// that thread: the C++ reader's mapping is read-only, and no two threads read
// one handle at the same time. The raw handle is moved, never shared.
unsafe impl Send for SafeTensorsFile {}

impl Drop for SafeTensorsFile {
    fn drop(&mut self) {
        // The reader unmaps the file here, so no `tensor_bytes` slice may
        // outlive the handle.
        if !self.handle.is_null() {
            // SAFETY: the handle came from `M_loadSafetensors` and is freed
            // exactly once, here.
            unsafe { M_freeSafetensors(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

/// The typed error a reader failure stands for.
///
/// The C++ reader reports a message rather than a variant of this crate's
/// enum, so the message decides which variant a caller sees.
fn classify_load_failure(path: &Path, message: String) -> SafeTensorsError {
    let name = after(&message, "duplicate tensor name: ")
        .or_else(|| tensor_name_in(&message))
        .unwrap_or_default();
    if message.contains("duplicate tensor name") {
        return SafeTensorsError::DuplicateTensorName {
            path: path.to_path_buf(),
            name,
        };
    }
    if message.contains("too small to be a safetensor") {
        return SafeTensorsError::TooSmall {
            path: path.to_path_buf(),
        };
    }
    if message.contains("max header size") {
        return SafeTensorsError::HeaderLengthOverCap {
            path: path.to_path_buf(),
            header_len: 0,
            cap: 0,
        };
    }
    if message.contains("header length is greater than the file size") {
        return SafeTensorsError::BadHeaderLength {
            path: path.to_path_buf(),
            header_len: 0,
            remaining: 0,
        };
    }
    if message.contains("json") || message.contains("deserialize safetensor") {
        return SafeTensorsError::BadJson {
            path: path.to_path_buf(),
            source: serde_json::Error::io(std::io::Error::other(message.clone())),
        };
    }
    if let Some(dtype) = after(&message, "unknown dtype: ") {
        return SafeTensorsError::UnknownDtype {
            path: path.to_path_buf(),
            name,
            dtype,
        };
    }
    if message.contains("outside the data region") {
        return SafeTensorsError::OffsetsOutOfBounds {
            path: path.to_path_buf(),
            name,
            start: 0,
            end: 0,
            size: 0,
        };
    }
    SafeTensorsError::Io {
        path: path.to_path_buf(),
        source: std::io::Error::other(message),
    }
}

/// What follows `prefix` in `message`, trimmed of quotes and padding.
fn after(message: &str, prefix: &str) -> Option<String> {
    let rest = message.split_once(prefix)?.1.trim();
    if rest.is_empty() {
        return None;
    }
    Some(rest.trim_matches(['\'', '"']).to_string())
}

/// The tensor a reader message names, when it quotes one.
fn tensor_name_in(message: &str) -> Option<String> {
    let start = message.find('\'').map(|i| i + 1)?;
    let rest = &message[start..];
    let end = rest.find('\'')?;
    Some(rest[..end].to_string())
}

/// The host device every load shares, created once.
fn host_device() -> *mut M_Device {
    // Held as bits: a raw device pointer is neither `Sync` nor `Send`, and the
    // C API is what guarantees a shared device may be reused across loads.
    static DEVICE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    let raw = *DEVICE.get_or_init(|| {
        let status = unsafe { M_newStatus() };
        let device = unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status) };
        unsafe { M_freeStatus(status) };
        device as usize
    });
    raw as *mut M_Device
}

/// The C API's message for a failed call.
fn status_message(status: *mut M_Status) -> String {
    // SAFETY: `status` came from `M_newStatus` and is still live.
    let message = unsafe { M_getError(status) };
    if message.is_null() {
        return "MAX C API call failed".to_string();
    }
    unsafe { CStr::from_ptr(message) }
        .to_string_lossy()
        .into_owned()
}

/// The checks the header format implies that the reader leaves to its caller:
/// a spec dtype spelling, and a byte size that matches the dtype and shape.
///
/// Bytes rather than elements, so sub-byte dtypes (`F4`, `F6`) round up to
/// whole bytes the way the format packs them.
fn validate_tensor_entry(
    file_path: &Path,
    name: &str,
    entry: &TensorEntry,
    data_region_size: usize,
) -> Result<(), SafeTensorsError> {
    let bits = dtype_bits(&entry.dtype).ok_or_else(|| SafeTensorsError::UnknownDtype {
        path: file_path.to_path_buf(),
        name: name.to_string(),
        dtype: entry.dtype.clone(),
    })?;
    let elements = entry.shape.iter().product::<usize>();
    let expected = (elements * bits).div_ceil(8);
    if entry.byte_size != expected {
        return Err(SafeTensorsError::ByteSizeMismatch {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            dtype: entry.dtype.clone(),
            shape: entry.shape.to_vec(),
            expected,
            actual: entry.byte_size,
        });
    }
    if entry.data_offset.saturating_add(entry.byte_size) > data_region_size {
        return Err(SafeTensorsError::OffsetsOutOfBounds {
            path: file_path.to_path_buf(),
            name: name.to_string(),
            start: entry.data_offset as u64,
            end: (entry.data_offset + entry.byte_size) as u64,
            size: data_region_size as u64,
        });
    }
    Ok(())
}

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
    /// Anonymous random weights ([`Self::synthetic`]): a page release would
    /// zero them, so it releases nothing.
    synthetic: bool,
}

/// The checkpoint weights one `Ignore` reason covers, which
/// [`WeightLoader::load_with_transform`] left out.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IgnoredWeights {
    pub reason: String,
    pub count: usize,
}

struct LoadedTensor {
    renamed: String,
    file_index: usize,
    original: String,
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
                });
            }
        }

        Ok(Self {
            files,
            entries,
            ignored: Vec::new(),
            synthetic: false,
        })
    }

    /// [`Self::load`], naming tensors by a pipeline artifact's weight transform
    /// rather than a rename closure. A tensor the transform ignores is left out.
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
                    Adapted::Weight { name, .. } => {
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
                        });
                    }
                }
            }
        }

        Ok(Self {
            files,
            entries,
            ignored,
            synthetic: false,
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

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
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

    /// [`SafeTensorsFile::release_mapped_pages`] for every file, returning the
    /// bytes covered.
    #[must_use]
    pub fn release_mapped_pages(&self) -> usize {
        if self.synthetic {
            return 0;
        }
        self.files
            .iter()
            .map(SafeTensorsFile::release_mapped_pages)
            .sum()
    }

    /// [`SafeTensorsFile::release_all_pages`] for every file, returning the
    /// bytes covered.
    #[must_use]
    pub fn release_all_pages(&self) -> usize {
        if self.synthetic {
            return 0;
        }
        self.files
            .iter()
            .map(SafeTensorsFile::release_all_pages)
            .sum()
    }
}

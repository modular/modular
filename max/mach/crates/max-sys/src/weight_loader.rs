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
//! Weight-loading methods over the safetensors C API.
//!
//! `M_loadSafetensors` parses and maps a checkpoint in C++; the methods here
//! are what a loader asks of the result: the tensor names, each one's dtype
//! and shape, its bytes, the mapping its bytes lie in, and the weights
//! registry a model initialises from. This is the one place in `max-sys` that
//! wraps the raw bindings, because every Rust loader would otherwise repeat
//! this bookkeeping.

use std::{
    ffi::{CStr, CString},
    path::Path,
};

use crate::{
    M_DeviceType, M_Safetensors, M_WeightsRegistry, M_freeSafetensors, M_freeStatus,
    M_freeWeightsRegistry, M_getError, M_getSafetensorCount, M_getSafetensorData,
    M_getSafetensorDataOffset, M_getSafetensorDataRegion, M_getSafetensorDataRegionSize,
    M_getSafetensorDtypeName, M_getSafetensorMappingBase, M_getSafetensorMappingSize,
    M_getSafetensorName, M_getSafetensorNumBytes, M_getSafetensorRank, M_getSafetensorShape,
    M_isError, M_loadSafetensors, M_newDevice, M_newStatus, M_newWeightsRegistryFromSafetensors,
};

/// The host device every load shares, created once.
///
/// Held as bits: a raw device pointer is neither `Sync` nor `Send`, and the C
/// API is what guarantees a shared device may be reused across loads.
static HOST_DEVICE: std::sync::LazyLock<usize> = std::sync::LazyLock::new(|| {
    let status = unsafe { M_newStatus() };
    let device = unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status) };
    unsafe { M_freeStatus(status) };
    device as usize
});

fn host_device() -> *mut crate::M_Device {
    *HOST_DEVICE as *mut crate::M_Device
}

/// The C API's message for a failed call, or empty for a success.
fn message(status: *mut crate::M_Status) -> String {
    if unsafe { M_isError(status) } == 0 {
        return String::new();
    }
    // SAFETY: the message belongs to a live status object.
    let error = unsafe { M_getError(status) };
    if error.is_null() {
        return "MAX C API call failed".to_string();
    }
    unsafe { CStr::from_ptr(error) }
        .to_string_lossy()
        .into_owned()
}

/// One loaded `.safetensors` file.
pub struct SafetensorsFile {
    handle: *mut M_Safetensors,
}

impl SafetensorsFile {
    /// Loads `path` on the host, where a model's compile-time copy reads it.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let native =
            CString::new(path.as_ref().to_string_lossy().as_bytes()).map_err(|e| e.to_string())?;
        let mut paths: [*const std::ffi::c_char; 1] = [native.as_ptr()];
        let status = unsafe { M_newStatus() };
        // SAFETY: the path outlives the call, and the handle either comes back
        // live (freed in `drop`) or is null with an error in `status`.
        let handle = unsafe { M_loadSafetensors(paths.as_mut_ptr(), 1, host_device(), status) };
        let failure = message(status);
        unsafe { M_freeStatus(status) };
        if handle.is_null() {
            return Err(if failure.is_empty() {
                "M_loadSafetensors failed".to_string()
            } else {
                failure
            });
        }
        Ok(Self { handle })
    }

    /// The tensor names, in load order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        let count = unsafe { M_getSafetensorCount(self.handle) };
        (0..count)
            .map(|index| unsafe { M_getSafetensorName(self.handle, index) })
            .map(|name| {
                unsafe { CStr::from_ptr(name) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect()
    }

    /// The spelling the header uses for `name`'s dtype.
    pub fn dtype(&self, name: &str) -> Result<String, String> {
        let status = unsafe { M_newStatus() };
        let native = CString::new(name).map_err(|e| e.to_string())?;
        let dtype = unsafe { M_getSafetensorDtypeName(self.handle, native.as_ptr(), status) };
        let failure = message(status);
        unsafe { M_freeStatus(status) };
        if dtype.is_null() {
            return Err(failure);
        }
        Ok(unsafe { CStr::from_ptr(dtype) }
            .to_string_lossy()
            .into_owned())
    }

    /// `name`'s shape.
    pub fn shape(&self, name: &str) -> Result<Vec<usize>, String> {
        let status = unsafe { M_newStatus() };
        let native = CString::new(name).map_err(|e| e.to_string())?;
        let rank = unsafe { M_getSafetensorRank(self.handle, native.as_ptr(), status) };
        let mut shape: Vec<i64> = vec![0; rank];
        unsafe { M_getSafetensorShape(self.handle, native.as_ptr(), shape.as_mut_ptr(), status) };
        let failure = message(status);
        unsafe { M_freeStatus(status) };
        if !failure.is_empty() {
            return Err(failure);
        }
        Ok(shape
            .into_iter()
            .map(|dim| usize::try_from(dim).unwrap_or_default())
            .collect())
    }

    /// `name`'s byte count.
    #[must_use]
    pub fn num_bytes(&self, name: &str) -> usize {
        let status = unsafe { M_newStatus() };
        // A tensor name from a header never holds a NUL byte.
        let native = CString::new(name).unwrap_or_default();
        let bytes = unsafe { M_getSafetensorNumBytes(self.handle, native.as_ptr(), status) };
        unsafe { M_freeStatus(status) };
        bytes
    }

    /// The offset the header records for `name` in the data region, which is
    /// meaningful for a zero-length tensor that has no address.
    #[must_use]
    pub fn data_offset(&self, name: &str) -> usize {
        let status = unsafe { M_newStatus() };
        // A tensor name from a header never holds a NUL byte.
        let native = CString::new(name).unwrap_or_default();
        let offset = unsafe { M_getSafetensorDataOffset(self.handle, native.as_ptr(), status) };
        unsafe { M_freeStatus(status) };
        offset
    }

    /// `name`'s bytes, borrowed from the reader's mapping.
    #[must_use]
    pub fn bytes(&self, name: &str) -> Option<&[u8]> {
        let status = unsafe { M_newStatus() };
        // A tensor name from a header never holds a NUL byte.
        let native = CString::new(name).unwrap_or_default();
        let data = unsafe { M_getSafetensorData(self.handle, native.as_ptr(), status) };
        let failure = message(status);
        unsafe { M_freeStatus(status) };
        let bytes = self.num_bytes(name);
        if data.is_null() && bytes != 0 || !failure.is_empty() {
            return None;
        }
        if bytes == 0 {
            return Some(&[]);
        }
        // SAFETY: the reader's mapping owns these bytes for the handle's life,
        // and nothing writes it.
        Some(unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes) })
    }

    /// The file's raw-tensor-data region: `(start, size)`.
    #[must_use]
    pub fn data_region(&self) -> (*const u8, usize) {
        (
            unsafe { M_getSafetensorDataRegion(self.handle) }.cast::<u8>(),
            unsafe { M_getSafetensorDataRegionSize(self.handle) },
        )
    }

    /// The whole file mapping, header included: the range a caller registers
    /// or releases pages over.
    #[must_use]
    pub fn mapping(&self) -> (*const u8, usize) {
        (
            unsafe { M_getSafetensorMappingBase(self.handle) }.cast::<u8>(),
            unsafe { M_getSafetensorMappingSize(self.handle) },
        )
    }

    /// A weights registry over every tensor, borrowed from this file.
    pub fn registry(&self) -> Result<WeightsRegistry, String> {
        let status = unsafe { M_newStatus() };
        let registry = unsafe { M_newWeightsRegistryFromSafetensors(self.handle, status) };
        let failure = message(status);
        unsafe { M_freeStatus(status) };
        if registry.is_null() {
            return Err(failure);
        }
        Ok(WeightsRegistry { handle: registry })
    }
}

impl Drop for SafetensorsFile {
    fn drop(&mut self) {
        // The reader unmaps the file here, so no `bytes` slice may outlive it.
        unsafe { M_freeSafetensors(self.handle) };
        self.handle = std::ptr::null_mut();
    }
}

/// A weights registry over one file's tensors.
pub struct WeightsRegistry {
    handle: *mut M_WeightsRegistry,
}

impl WeightsRegistry {
    /// The C API's handle, for `M_initModel`.
    #[must_use]
    pub fn as_ptr(&self) -> *mut M_WeightsRegistry {
        self.handle
    }
}

impl Drop for WeightsRegistry {
    fn drop(&mut self) {
        unsafe { M_freeWeightsRegistry(self.handle) };
        self.handle = std::ptr::null_mut();
    }
}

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
//! A MAX tensor as the driver C interface sees it. Ordering after MAX's writes
//! is tested only for `M_executeModelSync`; graph replay and the async and
//! chained execute paths are not.

use engine_core::{DeviceHandle, TensorHandle};
use max_sys::{
    M_DeviceType, M_Dtype, M_getDeviceId, M_getDeviceType, M_getTensorDevice,
    M_getTensorNumElements, M_getTensorType, M_isHostDevice,
};

use super::{Buffer, BufferView, Device, DriverDevices, DriverError, Stream};

/// A device tensor's storage and the queue its copies go on. The buffer holds
/// the tensor's memory only until it drops, so a copy through it must
/// complete before both the view and the tensor are gone.
#[derive(Debug)]
pub struct DriverView<'a> {
    /// Position of the tensor's device in the runtime's device list.
    pub index: usize,
    pub device: &'a Device,
    /// MAX's queue for the tensor's device.
    pub stream: &'a Stream,
    /// `None` only for an empty tensor, which has no memory to name.
    buffer: Option<Buffer>,
    pub bytes: usize,
}

impl DriverView<'_> {
    /// `[offset, offset + len)` of the tensor, or `None` when the range does
    /// not fit it.
    pub fn range(&self, offset: usize, len: usize) -> Option<BufferView<'_>> {
        let buffer = self.buffer.as_ref()?;
        (offset <= self.bytes && len <= self.bytes - offset)
            .then(|| buffer.view(offset as u64, len as u64))
    }
}

/// Bytes per element of every whole-byte MAX dtype; sub-byte ones are `None`.
fn element_bytes(dtype: M_Dtype) -> Option<usize> {
    use M_Dtype as D;
    Some(match dtype {
        D::M_BOOL
        | D::M_INT8
        | D::M_UINT8
        | D::M_FLOAT8_E8M0FNU
        | D::M_FLOAT8_E3M4
        | D::M_FLOAT8_E4M3FN
        | D::M_FLOAT8_E4M3FNUZ
        | D::M_FLOAT8_E5M2
        | D::M_FLOAT8_E5M2FNUZ => 1,
        D::M_INT16 | D::M_UINT16 | D::M_FLOAT16 | D::M_BFLOAT16 => 2,
        D::M_INT32 | D::M_UINT32 | D::M_FLOAT32 => 4,
        D::M_INT64 | D::M_UINT64 | D::M_FLOAT64 => 8,
        D::M_INT128 | D::M_UINT128 => 16,
        _ => return None,
    })
}

fn refuse<T>(reason: impl Into<String>) -> Result<T, DriverError> {
    Err(DriverError::View {
        reason: reason.into(),
    })
}

/// Views `tensor` through `driver`, whose entries follow `ordinals`.
///
/// The caller must not pass a tensor on a private context: the MAX C API
/// cannot tell one from the shared context, so this cannot refuse it.
pub(crate) fn tensor_view<'a>(
    driver: Option<&'a DriverDevices>,
    ordinals: &[usize],
    runtime_on_host: bool,
    tensor: &TensorHandle,
) -> Result<DriverView<'a>, DriverError> {
    let Some(driver) = driver else {
        return refuse("the runtime has no driver C API handles before it is initialized");
    };
    if tensor.is_null() {
        return refuse("the tensor handle is null");
    }
    // SAFETY: `tensor` is a live, non-null handle; the returned device is
    // owned, and freed, by the wrapper.
    let device = DeviceHandle::new(unsafe { M_getTensorDevice(tensor.as_ptr()) });
    if device.is_null() {
        return refuse("the tensor has no storage");
    }
    // SAFETY: `device` is live for these reads.
    let (kind, host, id) = unsafe {
        (
            M_getDeviceType(device.as_ptr()),
            M_isHostDevice(device.as_ptr()),
            M_getDeviceId(device.as_ptr()),
        )
    };
    let on_host = kind != M_DeviceType::M_ACCELERATOR || host != 0;
    if on_host != runtime_on_host {
        return refuse(if on_host {
            "the tensor is on the host; the C API views device tensors only"
        } else {
            "the tensor is on a GPU, which a host runtime did not open"
        });
    }
    // `driver` was opened from `ordinals` in order, so the position indexes
    // both; a host runtime's one device is the CPU.
    let index = if runtime_on_host {
        Some(0)
    } else {
        usize::try_from(id)
            .ok()
            .and_then(|id| ordinals.iter().position(|&ordinal| ordinal == id))
    };
    let Some(index) = index else {
        return refuse(format!(
            "the tensor is on GPU {id}, which this runtime did not open ({ordinals:?})"
        ));
    };
    // SAFETY: `tensor` is live and non-null.
    let (raw_dtype, elements) = unsafe {
        (
            M_getTensorType(tensor.as_ptr()),
            M_getTensorNumElements(tensor.as_ptr()),
        )
    };
    let Some(element) = element_bytes(raw_dtype) else {
        return refuse(format!(
            "the tensor's dtype {raw_dtype:?} is not a whole number of bytes"
        ));
    };
    let Some(bytes) = elements.checked_mul(element) else {
        return refuse(format!(
            "{elements} elements of {raw_dtype:?} overflow usize"
        ));
    };
    let buffer = if bytes == 0 {
        None
    } else {
        Some(Buffer::from_tensor(tensor)?)
    };
    Ok(DriverView {
        index,
        device: driver.device(index),
        stream: driver.stream(index),
        buffer,
        bytes,
    })
}

#[cfg(test)]
mod tests {
    use engine_core::TensorHandle;

    use super::tensor_view;
    use crate::driver::DriverError;

    #[test]
    fn no_driver_handles_is_an_error_not_a_panic() {
        let err = tensor_view(None, &[0], false, &TensorHandle::null()).expect_err("no handles");
        assert!(
            matches!(&err, DriverError::View { reason } if reason.contains("before it is initialized")),
            "{err}"
        );
    }
}

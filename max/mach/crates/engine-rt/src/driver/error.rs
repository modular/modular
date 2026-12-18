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
//! Errors from the driver C interface and the status check every call uses.

use std::{ffi::CStr, fmt, ptr};

use max_sys::{
    M_DRIVER_CAPI_VERSION_MAJOR, M_DRIVER_CAPI_VERSION_MINOR, M_DriverLastErrorMessage,
    M_DriverStatus,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DriverError {
    /// `status` stays raw: a newer libmax may return one this build does not
    /// name.
    Call {
        call: &'static str,
        status: i32,
        message: String,
    },
    /// libmax has another major, or an older minor, than this build's header.
    Incompatible { major: u32, minor: u32 },
    /// The tensor is unreachable from the C interface, or none is open.
    View { reason: String },
    /// A completion flag or gated host task the bridge cannot serve.
    Flag { reason: String },
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Call {
                call,
                status,
                message,
            } => write!(f, "{call} failed with status {status} ({message})"),
            Self::Incompatible { major, minor } => write!(
                f,
                "libmax implements driver C API {major}.{minor}, but Mach needs \
                 {M_DRIVER_CAPI_VERSION_MAJOR}.{M_DRIVER_CAPI_VERSION_MINOR} or a later \
                 minor of that major",
            ),
            Self::View { reason } => {
                write!(f, "no driver C API view of the tensor: {reason}")
            }
            Self::Flag { reason } => write!(f, "completion flag: {reason}"),
        }
    }
}

impl std::error::Error for DriverError {}

/// Converts a status into a result, reading the per-thread failure message
/// before another driver call can replace it.
pub(crate) fn check(call: &'static str, status: M_DriverStatus) -> Result<(), DriverError> {
    if status == M_DriverStatus::M_DRIVER_OK {
        return Ok(());
    }
    Err(DriverError::Call {
        call,
        status: status.0.cast_signed(),
        message: last_error_message(),
    })
}

fn last_error_message() -> String {
    // SAFETY: a null buffer with zero capacity only asks for the size.
    let needed = unsafe { M_DriverLastErrorMessage(ptr::null_mut(), 0) };
    if needed == 0 {
        return "the driver recorded no message".to_owned();
    }
    let mut buffer = vec![0_u8; needed];
    // SAFETY: `buffer` is writable for `buffer.len()` bytes, and no driver
    // call since the size query could have grown the message.
    unsafe { M_DriverLastErrorMessage(buffer.as_mut_ptr().cast(), buffer.len()) };
    CStr::from_bytes_until_nul(&buffer).map_or_else(
        |_| String::from_utf8_lossy(&buffer).into_owned(),
        |text| text.to_string_lossy().into_owned(),
    )
}

/// Logs a refused destroy; `Drop` can neither return it nor panic.
pub(crate) fn report_release(call: &'static str, status: M_DriverStatus) {
    if let Err(err) = check(call, status) {
        tracing::error!(%err, "could not release a driver handle");
    }
}

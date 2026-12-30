//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Errors from loading and calling the MAX driver C API.

use std::ffi::c_int;

use super::{
    loader::{LIBRARY_ENV, REQUIRED_MAJOR, REQUIRED_MINOR},
    sys,
};

pub type Result<T> = std::result::Result<T, DriverError>;

/// The failure class a driver call reported, decoded from its status.
///
/// The kind does not settle whether a retry could succeed, because the driver
/// also reports a backend that lacks a capability as a runtime error, the same
/// kind a transient failure produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatusKind {
    InvalidArgument,
    NotSupported,
    RuntimeError,
    OutOfMemory,

    /// A status this build does not know, which a newer driver could return
    /// without changing the ABI.
    Unknown(c_int),
}

impl StatusKind {
    /// Decodes a status, returning `None` for success.
    pub fn from_status(status: sys::M_DriverStatus) -> Option<Self> {
        match status {
            sys::M_DRIVER_OK => None,
            sys::M_DRIVER_INVALID_ARGUMENT => Some(Self::InvalidArgument),
            sys::M_DRIVER_NOT_SUPPORTED => Some(Self::NotSupported),
            sys::M_DRIVER_RUNTIME_ERROR => Some(Self::RuntimeError),
            sys::M_DRIVER_OUT_OF_MEMORY => Some(Self::OutOfMemory),
            other => Some(Self::Unknown(other)),
        }
    }
}

/// One library the loader tried and the reason it passed it over.
#[derive(Debug, Clone)]
pub struct Attempt {
    pub candidate: String,
    pub reason: String,
}

/// Errors from loading the MAX driver C API or from a call into it.
#[derive(Debug, Clone, thiserror::Error)]
pub enum DriverError {
    /// No candidate library could be opened and validated, so this process
    /// has no MAX driver to copy through.
    #[error("no MAX driver C API library could be loaded after trying {}", render(.tried))]
    NotFound { tried: Vec<Attempt> },

    /// The libmax this process already loaded cannot serve the C API. It is the
    /// process's driver, so the loader stops here rather than loading the shim,
    /// which would start a second driver beside it.
    #[error(
        "{library} is loaded in this process but cannot serve the MAX driver C API \
         ({reason}), so no other driver library is loaded beside it"
    )]
    InProcessUnusable { library: String, reason: String },

    /// `MAX_DRIVER_LIB` names a library other than the libmax this process
    /// already loaded. Loading it would start a second driver beside MAX's,
    /// with a device context cache of its own, so it is never loaded.
    #[error(
        "{env} names {named}, but this process already loaded {in_process}, so {named} is not \
         loaded beside it as a second driver. Unset {env} or point it at {in_process}",
        env = LIBRARY_ENV
    )]
    BesideInProcess { named: String, in_process: String },

    /// The library implements a C API version this build cannot use.
    #[error(
        "{library} implements MAX driver C API {major}.{minor}.{patch}, but max-driver needs \
         {required_major}.{required_minor}.0 or a later minor or patch of the same major. A \
         library built before 1.0.0 packed its version differently and reads as 0.x here",
        required_major = REQUIRED_MAJOR,
        required_minor = REQUIRED_MINOR
    )]
    Incompatible {
        library: String,
        major: u32,
        minor: u32,
        patch: u32,
    },

    /// The library lacks an entry point. Past the version check this means a
    /// broken build, so the loader fails closed instead of trying another
    /// library.
    #[error("{library} does not export {symbol} ({detail})")]
    MissingSymbol {
        library: String,
        symbol: &'static str,
        detail: String,
    },

    /// A driver call returned a failing status.
    #[error("{call} failed with {kind:?} ({message})")]
    Call {
        call: &'static str,
        kind: StatusKind,
        message: String,
    },

    /// A query that reports its value with the size then copy convention gave
    /// none, which is how such a query fails.
    #[error("{call} gave no answer ({reason})")]
    NoAnswer { call: &'static str, reason: String },

    /// A create call reported success but handed back a null handle.
    #[error("{call} reported success but returned no handle")]
    NullHandle { call: &'static str },

    /// The arguments could not be passed to the driver at all, so the call was
    /// never made.
    #[error("{call} was not called because {reason}")]
    Rejected { call: &'static str, reason: String },
}

fn render(tried: &[Attempt]) -> String {
    tried
        .iter()
        .map(|attempt| format!("{} ({})", attempt.candidate, attempt.reason))
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_decode_to_their_kinds() {
        assert_eq!(StatusKind::from_status(sys::M_DRIVER_OK), None);
        assert_eq!(
            StatusKind::from_status(sys::M_DRIVER_INVALID_ARGUMENT),
            Some(StatusKind::InvalidArgument)
        );
        assert_eq!(
            StatusKind::from_status(sys::M_DRIVER_NOT_SUPPORTED),
            Some(StatusKind::NotSupported)
        );
        assert_eq!(
            StatusKind::from_status(sys::M_DRIVER_RUNTIME_ERROR),
            Some(StatusKind::RuntimeError)
        );
        assert_eq!(
            StatusKind::from_status(sys::M_DRIVER_OUT_OF_MEMORY),
            Some(StatusKind::OutOfMemory)
        );

        // a status added by a newer driver keeps its raw value instead of
        // collapsing into one of the known kinds
        assert_eq!(StatusKind::from_status(42), Some(StatusKind::Unknown(42)));
    }

    #[test]
    fn not_found_names_every_candidate_and_its_reason() {
        let err = DriverError::NotFound {
            tried: vec![
                Attempt {
                    candidate: String::from("libmax.so"),
                    reason: String::from("not loaded"),
                },
                Attempt {
                    candidate: String::from("libmax_driver_capi.so"),
                    reason: String::from("no such file"),
                },
            ],
        };

        assert_eq!(
            err.to_string(),
            "no MAX driver C API library could be loaded after trying libmax.so (not loaded), \
             libmax_driver_capi.so (no such file)"
        );
    }
}

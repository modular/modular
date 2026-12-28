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
//! Finds the MAX driver C API library and resolves its entry points.
//!
//! The loader tries, in order, the library `MAX_DRIVER_LIB` names, the
//! `libmax.so` a MAX process has already loaded, and the standalone shim that
//! `./bazelw build //MLRT:Driver/CAPIShim` builds for driver work outside MAX.
//! Reusing MAX's own libmax keeps the connector on the same driver instance
//! that owns MAX's buffers and streams, so the process keeps one device context
//! cache. Once libmax is found loaded it is the process's driver, so a libmax
//! that cannot serve the C API ends the search rather than letting the shim
//! start a second driver beside it. An explicit `MAX_DRIVER_LIB` never falls
//! through to the others either, because an operator who names a library wants
//! that one or a clear error. While libmax is loaded, the named library has to
//! be that same libmax, because any other would start the second driver the
//! default search refuses to.
//!
//! A library is accepted only when it reports a compatible C API version, and
//! then only when it exports every entry point the backend calls, so a
//! mismatched build fails at load time instead of on the first copy.
//!
//! The library is opened through the dynamic loader's own `dlopen`, declared
//! below, rather than through a loading crate or the libc crate, because
//! adding any dependency to dkv-device edits mach's lockfile, which lives
//! outside dKV, even when no new package comes in.

use std::{
    ffi::{CStr, CString, OsStr, OsString, c_char, c_int, c_void},
    os::unix::ffi::OsStrExt,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::OnceLock,
};

use super::{
    error::{Attempt, DriverError, Result},
    sys,
};

#[expect(unsafe_code, reason = "declares the dynamic loader's C entry points")]
// SAFETY: these are the POSIX dynamic loader functions with their exact C
// signatures, which the standard library already links into every unix
// binary, so declaring them adds no library and no symbol of its own
unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *mut c_char;
    fn dlclose(handle: *mut c_void) -> c_int;
}

/// Resolves every symbol before `dlopen` returns, so a library with an
/// unresolvable reference fails to open instead of failing on first use.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const RTLD_NOW: c_int = 0x2;

/// Resolves each function reference on its first call instead, which is how
/// cudarc opens the CUDA driver.
#[cfg(any(target_os = "linux", target_os = "macos"))]
const RTLD_LAZY: c_int = 0x1;

/// Keeps the library's symbols out of the global namespace other libraries
/// resolve against.
#[cfg(target_os = "linux")]
const RTLD_LOCAL: c_int = 0;
#[cfg(target_os = "macos")]
const RTLD_LOCAL: c_int = 0x4;

/// Opens the library only when the process already has it loaded.
#[cfg(target_os = "linux")]
const RTLD_NOLOAD: c_int = 0x4;
#[cfg(target_os = "macos")]
const RTLD_NOLOAD: c_int = 0x10;

/// Keeps the library mapped after its last handle closes.
#[cfg(target_os = "linux")]
const RTLD_NODELETE: c_int = 0x1000;
#[cfg(target_os = "macos")]
const RTLD_NODELETE: c_int = 0x80;

/// The environment variable that names the driver library explicitly.
pub const LIBRARY_ENV: &str = "MAX_DRIVER_LIB";

/// The library a MAX process loads, which exports the C API once it links the
/// driver's C interface.
const LIBMAX: &str = "libmax.so";

/// The standalone shim around the driver's C interface.
const SHIM: &str = "libmax_driver_capi.so";

/// How every library is opened. `RTLD_NODELETE` keeps a rejected candidate
/// mapped after its handle closes, because its C++ initializers have already
/// run and unloading it would run its destructors in the middle of a search.
const OPEN_FLAGS: c_int = RTLD_NOW | RTLD_LOCAL | RTLD_NODELETE;

/// How [`library_loads`] opens a library. It binds lazily as cudarc does, so a
/// library the CUDA backend could open is never refused here over a reference
/// it would resolve later, and it keeps the library mapped once the probe's
/// handle closes, as a CUDA driver stays mapped for the rest of the process
/// once the CUDA backend loads it.
const PROBE_FLAGS: c_int = RTLD_LAZY | RTLD_LOCAL | RTLD_NODELETE;

/// The C API major version this build speaks, the header's
/// `M_DRIVER_CAPI_VERSION_MAJOR`.
pub const REQUIRED_MAJOR: u32 = 2;

/// The C API minor version this build needs, the header's
/// `M_DRIVER_CAPI_VERSION_MINOR` at version 2.0.0, the first without the
/// device address copies. The check takes it as a floor, so a library
/// reporting a later minor of the same major loads too, and it ignores the
/// patch, which changes no declaration.
pub const REQUIRED_MINOR: u32 = 0;

/// Where the major sits in the packed version, which the header packs as
/// `(major << 24) | (minor << 16) | patch`.
const MAJOR_SHIFT: u32 = 24;

/// Where the minor sits in the packed version.
const MINOR_SHIFT: u32 = 16;

/// The minor's eight bits between the major and the patch.
const MINOR_MASK: u32 = 0xff;

/// The patch's sixteen low bits.
const PATCH_MASK: u32 = 0xffff;

/// A C API version as its major, minor and patch.
pub type Version = (u32, u32, u32);

/// Looks up one symbol in an open library, returning its address or the reason
/// it is missing. Production code asks the dynamic loader, and tests pass a
/// fake table.
type Lookup<'a> = &'a dyn Fn(&CStr) -> std::result::Result<*mut c_void, String>;

/// A library opened with `dlopen`, closed again when dropped.
struct Library {
    handle: NonNull<c_void>,
}

#[expect(unsafe_code, reason = "a dlopen handle is valid on every thread")]
// SAFETY: a dlopen handle is a process wide token that the dynamic loader
// accepts from any thread, so one may move to another thread
unsafe impl Send for Library {}

#[expect(unsafe_code, reason = "a dlopen handle is valid on every thread")]
// SAFETY: dlsym takes the handle by value and the loader serializes its own
// bookkeeping, so threads may share one handle
unsafe impl Sync for Library {}

impl Drop for Library {
    #[expect(unsafe_code, reason = "dlclose of a handle from a successful dlopen")]
    fn drop(&mut self) {
        // SAFETY: the handle came from a successful dlopen and is closed only
        // here, after every pointer resolved from it was dropped with its Api
        unsafe { dlclose(self.handle.as_ptr()) };
    }
}

/// The dynamic loader's message for this thread's last failed call.
#[expect(unsafe_code, reason = "dlerror and reading the string it returns")]
fn loader_message() -> String {
    // SAFETY: dlerror reports this thread's last loader failure, or null when
    // there is none, and its message stays valid until the next loader call
    let message = unsafe { dlerror() };

    if message.is_null() {
        return String::from("the dynamic loader gave no reason");
    }

    // SAFETY: a non null dlerror result is a NUL terminated string that no
    // loader call replaces before this copy finishes
    let message = unsafe { CStr::from_ptr(message) };

    message.to_string_lossy().into_owned()
}

/// Looks `name` up in the library behind `handle` through the dynamic loader.
#[expect(unsafe_code, reason = "dlsym on a live dlopen handle")]
fn dynamic_lookup(
    handle: NonNull<c_void>,
    name: &CStr,
) -> std::result::Result<*mut c_void, String> {
    // SAFETY: the caller keeps the library behind `handle` open and the name
    // is NUL terminated
    let address = unsafe { dlsym(handle.as_ptr(), name.as_ptr()) };

    if address.is_null() {
        return Err(loader_message());
    }

    Ok(address)
}

/// Splits the raw value `M_DriverCApiVersion` reports and rejects a version
/// this build cannot use.
///
/// The header's version comment asks a runtime loader to require the major it
/// was built against and a minor at least as large as the one it was built
/// against, because the major changes when a declaration is removed or
/// changes shape or meaning, the minor grows only when something is added, and the patch only
/// marks a fix that changes no declaration.
///
/// A library from before 1.0.0 packed its version as `(major << 16) | minor`,
/// so its 1.0 and 1.1 read here as 0.1.0 and 0.1.1 and are refused, which is
/// right because their destroy calls and address parameters have the old
/// shape.
#[allow(
    clippy::absurd_extreme_comparisons,
    reason = "the minor floor is 0 at the first minor of a major"
)]
fn check_version(raw: u32, library: &str) -> Result<Version> {
    let major = raw >> MAJOR_SHIFT;
    let minor = (raw >> MINOR_SHIFT) & MINOR_MASK;
    let patch = raw & PATCH_MASK;

    if major != REQUIRED_MAJOR || minor < REQUIRED_MINOR {
        return Err(DriverError::Incompatible {
            library: library.to_owned(),
            major,
            minor,
            patch,
        });
    }

    Ok((major, minor, patch))
}

/// Resolves `name` through `lookup` as a `T`, which the caller declares from
/// the C header.
#[expect(
    unsafe_code,
    reason = "reads a function pointer out of the address the lookup returns"
)]
fn symbol<T: Copy>(lookup: Lookup<'_>, library: &str, name: &'static str) -> Result<T> {
    // a function pointer is read out of the data pointer the lookup returns,
    // which is only sound while the two share a size
    const { assert!(size_of::<T>() == size_of::<*mut c_void>()) };

    let missing = |detail: String| DriverError::MissingSymbol {
        library: library.to_owned(),
        symbol: name,
        detail,
    };

    let c_name = CString::new(name)
        .map_err(|_| missing(String::from("the symbol name contains a NUL byte")))?;

    let address = lookup(&c_name).map_err(missing)?;

    // SAFETY: every T used here is the function pointer type sys declares for
    // `name`, copied from the C header, the const assertion above pins its size
    // to a data pointer's, and the pointer is only called while the Api that
    // owns the library keeps it loaded
    let resolved = unsafe { std::mem::transmute_copy::<*mut c_void, T>(&address) };

    Ok(resolved)
}

/// Reads the library's C API version and rejects one this build cannot use.
#[expect(unsafe_code, reason = "calls the resolved version query")]
fn read_version(lookup: Lookup<'_>, library: &str) -> Result<Version> {
    let version_of = symbol::<sys::M_DriverCApiVersion>(lookup, library, "M_DriverCApiVersion")?;

    // SAFETY: the symbol has the declared signature, takes no arguments, and
    // only reports a constant, and the library stays loaded during the call
    let raw = unsafe { version_of() };

    check_version(raw, library)
}

macro_rules! driver_api {
    ($($(#[$meta:meta])* $field:ident = $symbol:ident,)+) => {
        /// The MAX driver C API resolved from one library, which stays loaded
        /// for as long as this value lives.
        pub struct Api {
            $($(#[$meta])* pub(super) $field: sys::$symbol,)+
            /// Optional entry point added in C API 2.4; `None` on older 2.x libraries.
            pub(super) stream_create_with_priority: Option<sys::M_DriverStreamCreateWithPriority>,
            library: String,
            version: Version,
            /// The library the entry points live in. It is `None` only when a
            /// test resolved them from a fake table.
            _library: Option<Library>,
        }

        impl Api {
            /// Resolves every entry point the backend calls, failing on the
            /// first one the library lacks.
            fn resolve(
                lookup: Lookup<'_>,
                library: String,
                version: Version,
                keep: Option<Library>,
            ) -> Result<Self> {
                $(
                    $(#[$meta])*
                    let $field = symbol::<sys::$symbol>(lookup, &library, stringify!($symbol))?;
                )+
                let stream_create_with_priority = symbol::<sys::M_DriverStreamCreateWithPriority>(
                    lookup,
                    &library,
                    "M_DriverStreamCreateWithPriority",
                )
                .ok();

                Ok(Self {
                    $($(#[$meta])* $field,)+
                    stream_create_with_priority,
                    library,
                    version,
                    _library: keep,
                })
            }
        }
    };
}

driver_api! {
    last_error_message = M_DriverLastErrorMessage,
    accelerator_count = M_DriverAcceleratorCount,
    accelerator_device_create = M_DriverAcceleratorDeviceCreate,
    device_destroy = M_DriverDeviceDestroy,
    device_api = M_DriverDeviceApi,
    device_pci_bus_id = M_DriverDevicePciBusId,
    device_uuid = M_DriverDeviceUuid,
    device_can_access = M_DriverDeviceCanAccess,
    device_enable_peer_access = M_DriverDeviceEnablePeerAccess,
    device_bind_to_current_thread = M_DriverDeviceBindToCurrentThread,
    device_stream = M_DriverDeviceStream,
    stream_create = M_DriverStreamCreate,
    stream_from_native_handle = M_DriverStreamFromNativeHandle,
    stream_destroy = M_DriverStreamDestroy,
    stream_synchronize = M_DriverStreamSynchronize,
    stream_wait_for_event = M_DriverStreamWaitForEvent,
    stream_wait_for_device = M_DriverStreamWaitForDevice,
    stream_record_event = M_DriverStreamRecordEvent,
    event_create = M_DriverEventCreate,
    event_destroy = M_DriverEventDestroy,
    event_synchronize = M_DriverEventSynchronize,
    event_elapsed_time_ms = M_DriverEventElapsedTimeMs,
    memory_register = M_DriverMemoryRegister,
    mapping_destroy = M_DriverMappingDestroy,
    mapping_destroy_sync = M_DriverMappingDestroySync,
    mapping_pointer = M_DriverMappingPointer,
    copy_buffer_peer_unordered = M_DriverCopyBufferPeerUnordered,
    copy_host_to_buffer_batch = M_DriverCopyHostToBufferBatch,
    copy_buffer_to_host_batch = M_DriverCopyBufferToHostBatch,
    buffer_allocate = M_DriverBufferAllocate,
    buffer_from_pointer = M_DriverBufferFromPointer,
    buffer_destroy = M_DriverBufferDestroy,
    buffer_pointer = M_DriverBufferPointer,
    buffer_byte_size = M_DriverBufferByteSize,
    buffer_bytes_to_allocation_end = M_DriverBufferBytesToAllocationEnd,
    // the entry point below stands in for the engine in tests, so only a
    // build with test-util requires it
    #[cfg(feature = "test-util")]
    stream_native_handle = M_DriverStreamNativeHandle,
}

impl Api {
    /// The library the entry points were resolved from.
    pub fn library(&self) -> &str {
        &self.library
    }

    /// The C API version the library reported, as major, minor and patch.
    pub fn version(&self) -> Version {
        self.version
    }

    /// Whether the library exports `M_DriverStreamCreateWithPriority`, which
    /// C API 2.4 added. Without it,
    /// [`Stream::create_with_priority`](crate::handles::Stream::create_with_priority)
    /// creates a default priority stream. A backend without stream priorities
    /// ignores the hint even when this is true, as the header documents.
    pub fn supports_stream_priority(&self) -> bool {
        self.stream_create_with_priority.is_some()
    }
}

/// What finding a default candidate open means for the search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    /// MAX already loaded it, so it is the process's driver and any failure
    /// ends the search.
    InProcess,

    /// A library loaded only for the connector, which is passed over when it
    /// does not carry a compatible C API.
    Fallback,
}

/// A library the loader tries when no explicit library is named.
struct Candidate {
    name: &'static str,
    flags: c_int,
    role: Role,
}

/// The libraries tried when `MAX_DRIVER_LIB` is unset, in order.
fn default_candidates() -> [Candidate; 2] {
    [
        // only a libmax this process already loaded counts, because loading a
        // fresh copy would start a second driver beside the one MAX runs
        Candidate {
            name: LIBMAX,
            flags: OPEN_FLAGS | RTLD_NOLOAD,
            role: Role::InProcess,
        },
        Candidate {
            name: SHIM,
            flags: OPEN_FLAGS,
            role: Role::Fallback,
        },
    ]
}

/// Why an opened candidate was not used.
enum Rejection {
    /// The candidate cannot serve the C API, and the search moves on.
    Skip(String),

    /// The candidate cannot serve the C API, and no other library may be
    /// tried in its place.
    Fatal(DriverError),
}

/// Validates an opened candidate and resolves its entry points, deciding by
/// its role whether a failure ends the search.
fn adopt(
    role: Role,
    library: &str,
    lookup: Lookup<'_>,
    keep: Option<Library>,
) -> std::result::Result<Api, Rejection> {
    let version = match read_version(lookup, library) {
        Ok(version) => version,
        Err(e) => {
            return Err(match role {
                Role::InProcess => Rejection::Fatal(DriverError::InProcessUnusable {
                    library: library.to_owned(),
                    reason: e.to_string(),
                }),
                Role::Fallback => Rejection::Skip(e.to_string()),
            });
        }
    };

    // past the version check the library claims the whole API, so a missing
    // entry point is a broken build whatever the role
    Api::resolve(lookup, library.to_owned(), version, keep).map_err(Rejection::Fatal)
}

/// The library `MAX_DRIVER_LIB` names, where an empty value counts as unset so
/// a cleared variable does not read as a request for a library with no name.
fn explicit_library(value: Option<OsString>) -> Option<PathBuf> {
    value.filter(|value| !value.is_empty()).map(PathBuf::from)
}

/// The process wide C API, loaded on first use.
///
/// The driver keeps one device context cache per process, so the library is
/// loaded once and never unloaded, and a failure is remembered rather than
/// retried on every call. The first call caches its outcome for the whole
/// process, so it has to run after the engine has loaded libmax, which MAX's
/// Python import and Mach's link both guarantee.
pub fn api() -> Result<&'static Api> {
    static API: OnceLock<Result<Api>> = OnceLock::new();

    API.get_or_init(|| {
        let explicit = explicit_library(std::env::var_os(LIBRARY_ENV));

        load(explicit.as_deref())
    })
    .as_ref()
    .map_err(Clone::clone)
}

/// Resolves a table from fake entry points, for tests that drive the handles
/// and the backend without a driver library. The table is leaked so it lives
/// as long as a loaded library would.
///
/// # Safety
///
/// Every address `lookup` returns must be non null. Each one the caller goes
/// on to call, directly or through the handles, must be a function with the C
/// signature [`sys`] declares for that name and must stay callable for the rest
/// of the process. A stub at an entry point that is never called only has to
/// be non null.
#[cfg(any(test, feature = "test-util", feature = "stand-in"))]
#[expect(unsafe_code, reason = "callers vouch for the fake entry points")]
pub unsafe fn fake_api(
    lookup: &dyn Fn(&CStr) -> std::result::Result<*mut c_void, String>,
) -> &'static Api {
    let api = Api::resolve(
        lookup,
        String::from("fake"),
        (REQUIRED_MAJOR, REQUIRED_MINOR, 0),
        None,
    )
    .expect("the fake table exports every entry point");

    Box::leak(Box::new(api))
}

/// A table that releases a buffer as a no op and aborts on any other call.
#[cfg(feature = "stand-in")]
#[expect(unsafe_code, reason = "builds the table from its own two entry points")]
pub fn stand_in_api() -> &'static Api {
    extern "C" fn release(_buffer: *mut sys::M_DriverBuffer) -> sys::M_DriverStatus {
        sys::M_DRIVER_OK
    }

    extern "C" fn no_driver() {
        std::process::abort()
    }

    static API: OnceLock<&'static Api> = OnceLock::new();

    API.get_or_init(|| {
        // SAFETY: every address is non null, and the only entry point a
        // stand-in buffer calls is its release, which has the C signature
        // `sys` declares; any other entry point aborts if reached.
        unsafe {
            fake_api(&|name| {
                Ok(if name == c"M_DriverBufferDestroy" {
                    release as *mut c_void
                } else {
                    no_driver as *mut c_void
                })
            })
        }
    })
}

/// Loads the C API from `explicit` when given, otherwise from the default
/// candidates in order.
fn load(explicit: Option<&Path>) -> Result<Api> {
    match explicit {
        Some(path) => load_explicit(path, OsStr::new(LIBMAX)),
        None => load_first(&default_candidates()),
    }
}

/// Loads the library at `path`, unless this process already loaded
/// `in_process` and `path` names some other library.
///
/// The default search takes only a libmax the process already loaded, so the
/// connector shares MAX's driver. A library named in `MAX_DRIVER_LIB` skips
/// that search, so without this check a MAX or Mach process whose environment
/// pointed it at the shim would start a second driver beside libmax. While
/// `in_process` is loaded the named library is only probed, never loaded, so
/// a second driver's initializers never run, and the same library under
/// another path or a symlink is the same handle, so it passes. A path that
/// names no file is reported as missing rather than as a second driver.
fn load_explicit(path: &Path, in_process: &OsStr) -> Result<Api> {
    let library = path.display().to_string();

    if let Ok(loaded) = open(in_process, OPEN_FLAGS | RTLD_NOLOAD) {
        // only a path with a directory can be checked here, because a bare
        // name is searched for by the dynamic loader
        if path.components().count() > 1 && !path.exists() {
            return Err(DriverError::NotFound {
                tried: vec![Attempt {
                    candidate: library,
                    reason: String::from("no such file"),
                }],
            });
        }

        let same = open(path.as_os_str(), OPEN_FLAGS | RTLD_NOLOAD)
            .is_ok_and(|named| named.handle == loaded.handle);

        if !same {
            return Err(DriverError::BesideInProcess {
                named: library,
                in_process: in_process.to_string_lossy().into_owned(),
            });
        }
    }

    let opened = open(path.as_os_str(), OPEN_FLAGS).map_err(|reason| DriverError::NotFound {
        tried: vec![Attempt {
            candidate: library.clone(),
            reason,
        }],
    })?;

    let handle = opened.handle;
    let lookup = move |name: &CStr| dynamic_lookup(handle, name);

    let version = read_version(&lookup, &library)?;

    Api::resolve(&lookup, library, version, Some(opened))
}

fn load_first(candidates: &[Candidate]) -> Result<Api> {
    let mut tried = Vec::with_capacity(candidates.len());

    for candidate in candidates {
        let opened = match open(OsStr::new(candidate.name), candidate.flags) {
            Ok(opened) => opened,
            Err(reason) => {
                // glibc reports a NOLOAD miss as a missing file even when the
                // file exists, so the reason names what the probe really asked
                let reason = if candidate.flags & RTLD_NOLOAD != 0 {
                    String::from("not loaded in this process")
                } else {
                    reason
                };

                tried.push(Attempt {
                    candidate: candidate.name.to_owned(),
                    reason,
                });
                continue;
            }
        };

        let handle = opened.handle;
        let lookup = move |name: &CStr| dynamic_lookup(handle, name);

        match adopt(candidate.role, candidate.name, &lookup, Some(opened)) {
            Ok(api) => return Ok(api),
            Err(Rejection::Fatal(e)) => return Err(e),
            Err(Rejection::Skip(reason)) => tried.push(Attempt {
                candidate: candidate.name.to_owned(),
                reason,
            }),
        }
    }

    Err(DriverError::NotFound { tried })
}

/// Whether the library `name` opens in this process, closing its handle again
/// at once.
///
/// Opening a library runs its initializers and calls nothing else in it, so a
/// probe of the CUDA driver makes no CUDA call and leaves `cuInit` to the CUDA
/// backend, which runs it on its first call as it always has.
pub fn library_loads(name: &OsStr) -> bool {
    open(name, PROBE_FLAGS).is_ok()
}

/// Opens a library, reporting the loader's own message when it cannot.
#[expect(unsafe_code, reason = "dlopen of the MAX driver library")]
fn open(name: &OsStr, flags: c_int) -> std::result::Result<Library, String> {
    let name = CString::new(name.as_bytes())
        .map_err(|_| String::from("the library name contains a NUL byte"))?;

    // SAFETY: opening runs the library's initializers, and the only libraries
    // opened here are MAX's driver library, its shim, one an operator named
    // through MAX_DRIVER_LIB for this purpose, or the CUDA driver that the
    // default backend probes for, which the CUDA backend would open anyway
    let handle = unsafe { dlopen(name.as_ptr(), flags) };

    NonNull::new(handle)
        .map(|handle| Library { handle })
        .ok_or_else(loader_message)
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    /// Packs a version the way the header's `M_DriverCApiVersion` does.
    const fn packed(major: u32, minor: u32, patch: u32) -> u32 {
        (major << MAJOR_SHIFT) | (minor << MINOR_SHIFT) | patch
    }

    extern "C" fn version_1_8_0() -> u32 {
        packed(1, 8, 0)
    }

    extern "C" fn version_2_0_0() -> u32 {
        packed(2, 0, 0)
    }

    extern "C" fn version_2_1_0() -> u32 {
        packed(2, 1, 0)
    }

    /// A fake library that exports `version` as its version query and every
    /// other entry point except the ones named in `missing`. Only the version
    /// query is ever called, so the other addresses only need to be non null.
    fn fake_library(
        version: Option<extern "C" fn() -> u32>,
        missing: &[&str],
    ) -> impl Fn(&CStr) -> std::result::Result<*mut c_void, String> {
        let missing: HashSet<String> = missing.iter().map(|name| (*name).to_owned()).collect();

        move |name: &CStr| {
            let name = name.to_string_lossy();

            if name == "M_DriverCApiVersion" {
                return version
                    .map(|query| query as *mut c_void)
                    .ok_or_else(|| String::from("absent from the fake table"));
            }

            if missing.contains(name.as_ref()) {
                return Err(String::from("absent from the fake table"));
            }

            Ok(version_2_1_0 as *mut c_void)
        }
    }

    /// The loader writes the dynamic loader's flag values out itself rather
    /// than taking them from the libc crate, so each one is checked against
    /// libc's value on the platform under test.
    #[test]
    fn the_written_out_loader_flags_match_libc() {
        assert_eq!(RTLD_LAZY, libc::RTLD_LAZY);
        assert_eq!(RTLD_NOW, libc::RTLD_NOW);
        assert_eq!(RTLD_LOCAL, libc::RTLD_LOCAL);
        assert_eq!(RTLD_NOLOAD, libc::RTLD_NOLOAD);
        assert_eq!(RTLD_NODELETE, libc::RTLD_NODELETE);
    }

    /// The probe reports a library the process can open, here the libc it
    /// already runs on, and refuses one that names no file.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_probe_reports_only_a_library_that_opens() {
        assert!(library_loads(OsStr::new("libc.so.6")));
        assert!(!library_loads(OsStr::new(
            "libdkv-device-names-no-library.so"
        )));
    }

    /// Takes two values of one type, so a call only compiles when both
    /// arguments share it.
    fn same_type<T>(_: T, _: T) {}

    /// The loader declares the dynamic loader's functions itself, so each
    /// declaration has to coerce to the same function pointer type as libc's,
    /// which fails to compile when an argument or return type drifts.
    #[test]
    fn the_declared_loader_functions_match_libc() {
        same_type(
            dlopen as unsafe extern "C" fn(_, _) -> _,
            libc::dlopen as unsafe extern "C" fn(_, _) -> _,
        );
        same_type(
            dlsym as unsafe extern "C" fn(_, _) -> _,
            libc::dlsym as unsafe extern "C" fn(_, _) -> _,
        );
        same_type(
            dlerror as unsafe extern "C" fn() -> _,
            libc::dlerror as unsafe extern "C" fn() -> _,
        );
        same_type(
            dlclose as unsafe extern "C" fn(_) -> _,
            libc::dlclose as unsafe extern "C" fn(_) -> _,
        );
    }

    /// 2.0.0 is the floor, and a later patch or minor of major 2 is accepted
    /// with each part read back as the library packed it.
    #[test]
    fn version_check_accepts_the_floor_and_every_later_minor_and_patch() {
        assert_eq!(check_version(packed(2, 0, 0), "lib").ok(), Some((2, 0, 0)));
        assert_eq!(check_version(packed(2, 0, 5), "lib").ok(), Some((2, 0, 5)));
        assert_eq!(check_version(packed(2, 1, 0), "lib").ok(), Some((2, 1, 0)));

        // the widest minor and patch prove each part keeps to its own bits
        assert_eq!(
            check_version(packed(2, 0xff, 0xffff), "lib").ok(),
            Some((2, 0xff, 0xffff))
        );
    }

    /// A 1.x library still exports the device address copies and is refused
    /// by its version, so dKV never runs against an interface of the old
    /// shape.
    #[test]
    fn version_check_refuses_every_other_major() {
        for (raw, shown) in [
            (packed(0, 9, 0), (0, 9, 0)),
            (packed(1, 8, 0), (1, 8, 0)),
            (packed(1, 0xff, 0xffff), (1, 0xff, 0xffff)),
            (packed(3, 0, 0), (3, 0, 0)),
            (0, (0, 0, 0)),
        ] {
            let err = check_version(raw, "lib").expect_err("only major 2 is accepted");

            assert!(
                matches!(
                    &err,
                    DriverError::Incompatible { major, minor, patch, .. }
                        if (*major, *minor, *patch) == shown
                ),
                "{raw:#x} gave {err}"
            );
        }
    }

    /// A library from before 1.0.0 packed its version as `(major << 16) |
    /// minor`, so a 1.1 shim reports `0x10001`, which reads as 0.1.1 and is
    /// refused before the loader looks for an entry point of the new shape.
    #[test]
    fn a_library_packed_before_1_0_0_is_refused_as_major_0() {
        for (raw, shown) in [(0x1_0000, (0, 1, 0)), (0x1_0001, (0, 1, 1))] {
            let err = check_version(raw, "libmax_driver_capi.so")
                .expect_err("the packing from before 1.0.0 is refused");

            assert!(
                matches!(
                    &err,
                    DriverError::Incompatible { major, minor, patch, .. }
                        if (*major, *minor, *patch) == shown
                ),
                "{raw:#x} gave {err}"
            );
        }
    }

    #[test]
    fn version_check_names_the_library_and_its_version() {
        let err = check_version(packed(1, 3, 4), "libmax.so").expect_err("major 1 is rejected");

        assert!(
            matches!(
                &err,
                DriverError::Incompatible { library, major: 1, minor: 3, patch: 4 }
                    if library == "libmax.so"
            ),
            "{err}"
        );
        assert!(err.to_string().contains("C API 1.3.4"), "{err}");
    }

    #[test]
    fn shim_without_the_version_symbol_is_skipped() {
        let lookup = fake_library(None, &[]);

        let outcome = adopt(Role::Fallback, SHIM, &lookup, None);

        assert!(
            matches!(&outcome, Err(Rejection::Skip(reason)) if reason.contains("M_DriverCApiVersion"))
        );
    }

    #[test]
    fn loaded_libmax_without_the_version_symbol_ends_the_search() {
        let lookup = fake_library(None, &[]);

        let outcome = adopt(Role::InProcess, LIBMAX, &lookup, None);

        assert!(matches!(
            &outcome,
            Err(Rejection::Fatal(DriverError::InProcessUnusable { library, reason }))
                if library == LIBMAX && reason.contains("M_DriverCApiVersion")
        ));
    }

    #[test]
    fn compatible_library_missing_an_entry_point_fails_closed() {
        let lookup = fake_library(Some(version_2_1_0), &["M_DriverCopyHostToBufferBatch"]);

        let outcome = adopt(Role::Fallback, SHIM, &lookup, None);

        assert!(matches!(
            &outcome,
            Err(Rejection::Fatal(DriverError::MissingSymbol {
                symbol: "M_DriverCopyHostToBufferBatch",
                ..
            }))
        ));
    }

    #[test]
    fn incompatible_library_is_rejected() {
        let lookup = fake_library(Some(version_1_8_0), &[]);

        let skipped = adopt(Role::Fallback, SHIM, &lookup, None);
        let fatal = adopt(Role::InProcess, LIBMAX, &lookup, None);

        assert!(matches!(&skipped, Err(Rejection::Skip(reason)) if reason.contains("1.8.0")));
        assert!(matches!(
            &fatal,
            Err(Rejection::Fatal(DriverError::InProcessUnusable { .. }))
        ));
    }

    #[test]
    fn compatible_library_with_every_entry_point_loads() {
        let lookup = fake_library(Some(version_2_0_0), &[]);

        let api = adopt(Role::Fallback, SHIM, &lookup, None)
            .ok()
            .expect("a complete table at 2.0.0 loads");

        assert_eq!(api.library(), SHIM);
        assert_eq!(api.version(), (2, 0, 0));
    }

    /// A library at a later minor of major 2 carries every entry point 2.0.0
    /// does, so it loads too.
    #[test]
    fn a_library_at_a_later_minor_loads() {
        let lookup = fake_library(Some(version_2_1_0), &[]);

        let api = adopt(Role::Fallback, SHIM, &lookup, None)
            .ok()
            .expect("a complete table at 2.1.0 loads");

        assert_eq!(api.version(), (2, 1, 0));
    }

    #[test]
    fn empty_max_driver_lib_counts_as_unset() {
        assert_eq!(explicit_library(None), None);
        assert_eq!(explicit_library(Some(OsString::new())), None);
        assert_eq!(
            explicit_library(Some(OsString::from("/opt/max/lib/libmax.so"))),
            Some(PathBuf::from("/opt/max/lib/libmax.so"))
        );
    }

    #[test]
    fn explicit_library_that_does_not_exist_is_not_found_by_name() {
        let path = Path::new("/nonexistent/dkv-driver-test/libmax_driver_capi.so");

        let err = load(Some(path))
            .err()
            .expect("a missing explicit library fails to load");

        assert!(
            matches!(
                &err,
                DriverError::NotFound { tried }
                    if tried.len() == 1 && tried[0].candidate == path.display().to_string()
            ),
            "{err}"
        );
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn explicit_library_without_the_c_api_reports_the_version_symbol() {
        let err = load(Some(Path::new("libc.so.6")))
            .err()
            .expect("libc does not implement the driver C API");

        assert!(
            matches!(
                &err,
                DriverError::MissingSymbol {
                    symbol: "M_DriverCApiVersion",
                    ..
                }
            ),
            "{err}"
        );
    }

    /// The file the process loaded the library `stem` from, read from its own
    /// memory map. A glibc older than 2.34 names libc's file `libc-2.xx.so`
    /// rather than `libc.so.6`, so both shapes match.
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn loaded_file(stem: &str) -> PathBuf {
        let soname = format!("{stem}.so");
        let versioned = format!("{stem}-");

        std::fs::read_to_string("/proc/self/maps")
            .expect("the memory map is readable")
            .lines()
            .filter_map(|line| line.split_whitespace().nth(5))
            .find(|path| {
                let name = Path::new(path)
                    .file_name()
                    .and_then(OsStr::to_str)
                    .unwrap_or_default();

                name.starts_with(&soname) || (name.starts_with(&versioned) && name.ends_with(".so"))
            })
            .map(PathBuf::from)
            .expect("the library is mapped")
    }

    /// While the in process library is loaded, a named library that is some
    /// other library is refused by name without being loaded, whether it is
    /// named by path or by a name the dynamic loader searches for.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn a_named_library_beside_the_loaded_libmax_is_refused() {
        // libc is always loaded, so it stands in for the libmax MAX loaded,
        // and the unwinder is loaded too but is another library
        let unwinder = loaded_file("libgcc_s").display().to_string();

        for named in [unwinder.as_str(), "libgcc_s.so.1"] {
            let refused = load_explicit(Path::new(named), OsStr::new("libc.so.6"));

            assert!(
                matches!(
                    &refused,
                    Err(DriverError::BesideInProcess { named: shown, in_process })
                        if shown == named && in_process == "libc.so.6"
                ),
                "{named} gave {:?}",
                refused.as_ref().err()
            );
        }
    }

    /// While the in process library is loaded, a path that names no file is
    /// reported as missing, so a typo is not blamed on a second driver.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn a_missing_path_beside_the_loaded_libmax_is_not_found() {
        let path = Path::new("/nonexistent/dkv-driver-test/libmax_driver_capi.so");

        let missing = load_explicit(path, OsStr::new("libc.so.6"));

        assert!(
            matches!(
                &missing,
                Err(DriverError::NotFound { tried })
                    if tried.len() == 1 && tried[0].candidate == path.display().to_string()
            ),
            "{:?}",
            missing.as_ref().err()
        );
    }

    /// The loaded library named explicitly passes the check under its own
    /// name and through a symlink to its file, and then loads as before.
    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn the_loaded_libmax_named_explicitly_passes_the_check() {
        let link =
            std::env::temp_dir().join(format!("dkv-driver-test-libc-{}.so", std::process::id()));

        std::fs::remove_file(&link).ok();
        std::os::unix::fs::symlink(loaded_file("libc"), &link).expect("the symlink is created");

        let by_name = load_explicit(Path::new("libc.so.6"), OsStr::new("libc.so.6"));
        let by_link = load_explicit(&link, OsStr::new("libc.so.6"));

        std::fs::remove_file(&link).ok();

        // libc does not implement the C API, so reaching its version symbol
        // proves the check let the library through
        for outcome in [by_name, by_link] {
            assert!(
                matches!(
                    &outcome,
                    Err(DriverError::MissingSymbol {
                        symbol: "M_DriverCApiVersion",
                        ..
                    })
                ),
                "{:?}",
                outcome.as_ref().err()
            );
        }
    }

    #[test]
    fn default_candidates_try_the_loaded_libmax_before_the_shim() {
        let candidates = default_candidates();

        assert_eq!(candidates.each_ref().map(|c| c.name), [LIBMAX, SHIM]);
        assert_eq!(
            candidates.each_ref().map(|c| c.role),
            [Role::InProcess, Role::Fallback]
        );

        // libmax counts only when MAX already loaded it, while the shim is
        // loaded from the search path, and neither is ever unloaded
        assert_ne!(candidates[0].flags & RTLD_NOLOAD, 0);
        assert_eq!(candidates[1].flags & RTLD_NOLOAD, 0);
        assert!(candidates.iter().all(|c| c.flags & RTLD_NODELETE != 0));
    }

    #[test]
    fn every_candidate_that_fails_to_open_is_listed() {
        let candidates = [
            Candidate {
                name: "libdkv-driver-test-absent-libmax.so",
                flags: OPEN_FLAGS | RTLD_NOLOAD,
                role: Role::InProcess,
            },
            Candidate {
                name: "libdkv-driver-test-absent-shim.so",
                flags: OPEN_FLAGS,
                role: Role::Fallback,
            },
        ];

        let err = load_first(&candidates)
            .err()
            .expect("absent libraries fail to load");
        let rendered = err.to_string();

        assert!(
            matches!(&err, DriverError::NotFound { tried } if tried.len() == 2),
            "{rendered}"
        );
        assert!(
            rendered.contains("libdkv-driver-test-absent-libmax.so (not loaded in this process)"),
            "{rendered}"
        );
        assert!(
            rendered.contains("libdkv-driver-test-absent-shim.so"),
            "{rendered}"
        );
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn fallback_without_the_c_api_is_passed_over_for_the_next() {
        let candidates = [
            Candidate {
                name: "libc.so.6",
                flags: OPEN_FLAGS,
                role: Role::Fallback,
            },
            Candidate {
                name: "libdkv-driver-test-absent-shim.so",
                flags: OPEN_FLAGS,
                role: Role::Fallback,
            },
        ];

        let err = load_first(&candidates)
            .err()
            .expect("neither candidate implements the C API");

        // libc opens but lacks the version symbol, so the loader records why
        // and still tries the next library instead of stopping at the first
        assert!(
            matches!(
                &err,
                DriverError::NotFound { tried }
                    if tried.len() == 2 && tried[0].reason.contains("M_DriverCApiVersion")
            ),
            "{err}"
        );
    }

    #[test]
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    fn in_process_library_without_the_c_api_stops_before_the_shim() {
        // libc is always loaded, so it stands in for a libmax that MAX loaded
        // before the C API existed
        let candidates = [
            Candidate {
                name: "libc.so.6",
                flags: OPEN_FLAGS | RTLD_NOLOAD,
                role: Role::InProcess,
            },
            Candidate {
                name: "libdkv-driver-test-absent-shim.so",
                flags: OPEN_FLAGS,
                role: Role::Fallback,
            },
        ];

        let err = load_first(&candidates)
            .err()
            .expect("an unusable in process library ends the search");

        assert!(
            matches!(&err, DriverError::InProcessUnusable { library, .. } if library == "libc.so.6"),
            "{err}"
        );
    }
}

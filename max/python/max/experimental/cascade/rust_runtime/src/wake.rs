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
//! Per-object eventfd (or pipe on macOS) used to wake a single Python waiter.

use std::os::unix::io::RawFd;

use pyo3::prelude::*;

/// Watch/signal fd pair. On Linux both ends are the same `eventfd`.
pub(crate) struct WakeFd {
    watch: RawFd,
    signal: RawFd,
}

impl WakeFd {
    pub(crate) fn new() -> PyResult<Self> {
        Self::open().map_err(wake_fd_error)
    }

    /// [`WakeFd::new`] with the OS error, for a caller with no Python to raise to.
    pub(crate) fn open() -> std::io::Result<Self> {
        let (watch, signal) = new_wake_fds()?;
        Ok(Self { watch, signal })
    }

    pub(crate) fn watch(&self) -> RawFd {
        self.watch
    }

    pub(crate) fn signal(&self) {
        signal(self.signal);
    }
}

/// Raise as `OSError(errno, message)`, so Python sees both `e.errno` and a
/// message naming the runtime's wake fd allocation as what failed.
fn wake_fd_error(err: std::io::Error) -> PyErr {
    match err.raw_os_error() {
        Some(errno) => pyo3::exceptions::PyOSError::new_err((
            errno,
            format!("wake fd allocation failed: {err}"),
        )),
        None => err.into(),
    }
}

impl Drop for WakeFd {
    fn drop(&mut self) {
        unsafe {
            libc::close(self.watch);
            if self.signal != self.watch {
                libc::close(self.signal);
            }
        }
    }
}

/// Write a value to the wake fd.
pub(crate) fn signal(fd: RawFd) {
    let one: u64 = 1;
    unsafe {
        libc::write(
            fd,
            &one as *const u64 as *const libc::c_void,
            std::mem::size_of::<u64>(),
        );
    }
}

/// Creates the wake fd(s) as `(watch_fd, signal_fd)`.
///
/// On Linux one `EFD_NONBLOCK` `eventfd` serves as both ends. Writes to it are
/// single u64 increments from whichever worker thread just finished a call,
/// never large enough to block; reads happen from Python only after the loop
/// reports it readable.
#[cfg(target_os = "linux")]
fn new_wake_fds() -> std::io::Result<(RawFd, RawFd)> {
    let fd = unsafe { libc::eventfd(0, libc::EFD_NONBLOCK) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok((fd, fd))
}

/// macOS/BSD have no `eventfd` (and no `pipe2`), so build a self-pipe and set
/// the flags with `fcntl`: non-blocking (a signal never blocks a worker
/// thread; reads happen from Python only once the loop reports readable) and
/// close-on-exec. Python watches the read end; workers signal the write end.
#[cfg(not(target_os = "linux"))]
fn new_wake_fds() -> std::io::Result<(RawFd, RawFd)> {
    let mut fds = [0 as libc::c_int; 2];
    if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
        return Err(std::io::Error::last_os_error());
    }
    for &fd in &fds {
        unsafe {
            let flags = libc::fcntl(fd, libc::F_GETFL);
            libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
            let fd_flags = libc::fcntl(fd, libc::F_GETFD);
            libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
        }
    }
    let [read_fd, write_fd] = fds;
    Ok((read_fd, write_fd))
}

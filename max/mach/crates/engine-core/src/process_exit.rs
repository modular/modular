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
//! Process exit that skips exit handlers.

/// Ends the process with `code` without running `atexit` handlers or C++
/// static destructors.
///
/// `std::process::exit` runs both while other threads still hold the GPU and
/// NCCL, and MLRT's handlers (for example `CUFile`'s driver close) can then
/// hang the process instead of ending it. `_exit` ends every thread at once,
/// so concurrent calls from several replica threads are safe. It waits up
/// to 2 s for the log sinks to write the lines logged so far. Other buffered
/// output and telemetry are not flushed: flush first if they matter.
pub fn exit_now(code: i32) -> ! {
    engine_telemetry::flush_logs(std::time::Duration::from_secs(2));
    // SAFETY: `_exit` takes no pointers and does not return.
    unsafe { libc::_exit(code) }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::*;

    const CHILD_VAR: &str = "MACH_EXIT_NOW_TEST_CHILD";

    #[test]
    fn exit_now_skips_atexit_handlers_and_keeps_the_code() {
        let mut child =
            std::process::Command::new(std::env::current_exe().expect("the test binary"))
                .args([
                    "--exact",
                    "process_exit::tests::exit_now_child",
                    "--ignored",
                    "--test-threads",
                    "1",
                ])
                .env(CHILD_VAR, "1")
                .stdout(std::process::Stdio::piped())
                .spawn()
                .expect("re-exec the test binary");
        let started = Instant::now();
        let status = loop {
            if let Some(status) = child.try_wait().expect("poll the child") {
                break status;
            }
            if started.elapsed() > Duration::from_secs(10) {
                let _ = child.kill();
                panic!("the child did not exit within 10 s");
            }
            std::thread::sleep(Duration::from_millis(50));
        };
        let mut stdout = String::new();
        std::io::Read::read_to_string(&mut child.stdout.take().expect("piped"), &mut stdout)
            .expect("read the child stdout");
        assert_eq!(status.code(), Some(3));
        assert!(
            !stdout.contains("ATEXIT_RAN"),
            "the atexit handler ran anyway: {stdout}"
        );
    }

    /// The child half of the test above.
    #[test]
    #[ignore = "re-executed by exit_now_skips_atexit_handlers_and_keeps_the_code"]
    fn exit_now_child() {
        extern "C" fn mark_atexit_ran() {
            // Raw `write`: the test harness captures `println!`, and the parent
            // reads the process stdout.
            unsafe {
                libc::write(
                    1,
                    b"ATEXIT_RAN\n".as_ptr().cast::<libc::c_void>(),
                    b"ATEXIT_RAN\n".len(),
                );
            }
        }
        assert!(std::env::var_os(CHILD_VAR).is_some(), "run by the parent");
        // SAFETY: registers a handler that only writes a static buffer.
        unsafe { libc::atexit(mark_atexit_ran) };
        exit_now(3);
    }
}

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
//! Log capture for tests that assert what a component logged.

use std::sync::{Arc, Mutex, OnceLock};

#[derive(Clone, Default)]
struct Buf(Arc<Mutex<Vec<u8>>>);

impl std::io::Write for Buf {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.lock().expect("log buffer").extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

impl tracing_subscriber::fmt::MakeWriter<'_> for Buf {
    type Writer = Self;
    fn make_writer(&self) -> Self {
        self.clone()
    }
}

/// Runs `f` with a capturing subscriber at `level` and above installed, and
/// returns what it logged.
///
/// # Panics
///
/// Panics if `f` logged invalid UTF-8.
pub fn captured_logs(level: tracing::Level, f: impl FnOnce()) -> String {
    // With one dispatcher registered, a callsite that another test thread hits
    // first takes that thread's empty default as its interest, `never` for
    // every thread. A second, idle dispatcher makes tracing ask all of them.
    static IDLE: OnceLock<tracing::Dispatch> = OnceLock::new();
    IDLE.get_or_init(|| tracing::Dispatch::new(tracing::subscriber::NoSubscriber::default()));
    let buf = Buf::default();
    let subscriber = tracing_subscriber::fmt()
        .with_writer(buf.clone())
        .with_ansi(false)
        .with_max_level(level)
        .finish();
    tracing::subscriber::with_default(subscriber, f);
    let bytes = buf.0.lock().expect("log buffer").clone();
    String::from_utf8(bytes).expect("utf8 log")
}

#[cfg(test)]
mod tests {
    use super::captured_logs;

    fn emit() {
        tracing::info!("emitted");
    }

    /// A callsite that a thread without a subscriber hits first still logs to
    /// the capture.
    #[test]
    fn a_callsite_another_thread_hits_first_still_logs_to_the_capture() {
        let logs = captured_logs(tracing::Level::INFO, || {
            std::thread::spawn(emit).join().expect("emitting thread");
            emit();
        });
        assert_eq!(logs.matches("emitted").count(), 1, "{logs:?}");
    }
}

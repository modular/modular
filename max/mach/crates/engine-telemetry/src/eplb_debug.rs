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
//! `/debug/eplb/stats` on the metrics port: the EPLB load window as JSON, and
//! a host-only reset of it. The engine registers the window's owner while it
//! counts; with nothing registered the routes answer 404.

use std::sync::{Arc, Mutex};

/// What the routes read and reset. Implemented by the engine's EPLB load
/// collector, which owns the window.
pub trait EplbDebugSource: Send + Sync {
    /// The window as a JSON document.
    fn stats_json(&self) -> String;
    /// Asks for the window's rows to be dropped; the device tally is left
    /// alone, so the next row counts from the latest reading. Returns false
    /// when the request could not be queued.
    fn reset(&self) -> bool;
}

static SOURCE: Mutex<Option<Arc<dyn EplbDebugSource>>> = Mutex::new(None);

/// Serves `source` until [`unregister`] removes it.
pub fn register(source: Arc<dyn EplbDebugSource>) {
    *SOURCE.lock().expect("eplb debug source") = Some(source);
}

/// Removes `source`, if it is still the one registered.
pub fn unregister(source: &Arc<dyn EplbDebugSource>) {
    let mut current = SOURCE.lock().expect("eplb debug source");
    if current.as_ref().is_some_and(|s| Arc::ptr_eq(s, source)) {
        *current = None;
    }
}

fn source() -> Option<Arc<dyn EplbDebugSource>> {
    SOURCE.lock().expect("eplb debug source").clone()
}

/// A route's answer: status, content type, body.
pub(crate) type Answer = (u16, &'static str, String);

/// Answers `/debug/eplb/stats` (GET) and `/debug/eplb/stats/reset` (POST);
/// `None` for any other path.
pub(crate) fn route(method: &str, path: &str) -> Option<Answer> {
    let text = |status, body: &str| (status, "text/plain", format!("{body}\n"));
    let wants = match path {
        "/debug/eplb/stats" => "GET",
        "/debug/eplb/stats/reset" => "POST",
        _ => return None,
    };
    if method != wants {
        return Some(text(405, &format!("use {wants}")));
    }
    let Some(source) = source() else {
        return Some(text(404, "EPLB is not counting expert load"));
    };
    Some(if wants == "GET" {
        (200, "application/json", source.stats_json())
    } else if source.reset() {
        text(202, "EPLB load window reset requested")
    } else {
        text(503, "EPLB load thread is busy; retry")
    })
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    struct Fake {
        resets: AtomicUsize,
        accept: bool,
    }

    impl EplbDebugSource for Fake {
        fn stats_json(&self) -> String {
            format!("{{\"resets\":{}}}", self.resets.load(Ordering::SeqCst))
        }

        fn reset(&self) -> bool {
            self.resets.fetch_add(1, Ordering::SeqCst);
            self.accept
        }
    }

    /// One test: the source is process-global.
    #[test]
    fn routes_answer_only_while_a_source_is_registered() {
        assert_eq!(route("GET", "/metrics"), None);
        assert_eq!(route("GET", "/debug/eplb/stats").unwrap().0, 404);

        let fake = Arc::new(Fake {
            resets: AtomicUsize::new(0),
            accept: true,
        });
        let source: Arc<dyn EplbDebugSource> = fake.clone();
        register(Arc::clone(&source));
        assert_eq!(
            route("GET", "/debug/eplb/stats"),
            Some((200, "application/json", "{\"resets\":0}".into()))
        );
        assert_eq!(route("POST", "/debug/eplb/stats").unwrap().0, 405);
        assert_eq!(route("GET", "/debug/eplb/stats/reset").unwrap().0, 405);
        assert_eq!(route("POST", "/debug/eplb/stats/reset").unwrap().0, 202);
        assert_eq!(fake.resets.load(Ordering::SeqCst), 1);

        let busy: Arc<dyn EplbDebugSource> = Arc::new(Fake {
            resets: AtomicUsize::new(0),
            accept: false,
        });
        register(Arc::clone(&busy));
        assert_eq!(route("POST", "/debug/eplb/stats/reset").unwrap().0, 503);
        // A stale owner cannot unregister its successor.
        unregister(&source);
        assert_eq!(route("GET", "/debug/eplb/stats").unwrap().0, 200);
        unregister(&busy);
        assert_eq!(route("GET", "/debug/eplb/stats").unwrap().0, 404);
    }
}

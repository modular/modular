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
//! Log sinks written by a thread of their own.
//!
//! A thread that logs formats its line and queues it, and the sink's thread
//! writes it out. A sink that blocks (a full stderr pipe, a stalled disk)
//! then stalls only that thread, never the scheduler loop or a request task.
//! A full queue drops the line and counts it, and the sink's thread writes
//! the count once it has caught up. Lines still queued when the process
//! exits are lost unless the exit path calls [`flush_logs`] first.

use std::{
    io::{self, Write},
    sync::{
        Arc, Mutex, PoisonError,
        atomic::{AtomicU64, Ordering},
        mpsc::{self, Receiver, SyncSender, TryRecvError, TrySendError},
    },
    thread,
    time::{Duration, Instant},
};

use tracing_subscriber::fmt::{
    MakeWriter,
    format::Writer,
    time::{FormatTime, SystemTime},
};

use crate::PP_STAGE_KEY;

/// Lines a sink's queue holds before it drops.
const QUEUE_LINES: usize = 16_384;

/// The sinks [`flush_logs`] waits for.
static SINKS: Mutex<Vec<AsyncSink>> = Mutex::new(Vec::new());

enum Msg {
    Line(Vec<u8>),
    Flush(SyncSender<()>),
}

/// The format of a sink's lines, which its dropped-lines notice follows.
#[derive(Clone, Copy)]
pub(crate) struct Notice {
    pub(crate) json: bool,
    pub(crate) stage: Option<usize>,
}

impl Notice {
    fn line(self, dropped: u64) -> String {
        let message = format!("dropped {dropped} log lines while the log sink was blocked");
        if self.json {
            let mut timestamp = String::new();
            let _ = SystemTime.format_time(&mut Writer::new(&mut timestamp));
            let mut line = serde_json::json!({
                "timestamp": timestamp,
                "level": "WARN",
                "message": message,
                "target": "engine_telemetry",
            });
            if let Some(stage) = self.stage {
                line[PP_STAGE_KEY] = stage.into();
            }
            format!("{line}\n")
        } else {
            match self.stage {
                Some(stage) => format!("{PP_STAGE_KEY}={stage} engine-telemetry: {message}\n"),
                None => format!("engine-telemetry: {message}\n"),
            }
        }
    }
}

/// A `MakeWriter` whose lines queue for the sink's own thread.
#[derive(Clone)]
pub(crate) struct AsyncSink {
    tx: SyncSender<Msg>,
    dropped: Arc<AtomicU64>,
}

impl AsyncSink {
    /// Starts the thread `name` that writes to `sink`.
    pub(crate) fn spawn(
        name: &str,
        sink: impl Write + Send + 'static,
        notice: Notice,
    ) -> io::Result<Self> {
        let this = Self::with_capacity(name, sink, QUEUE_LINES, notice)?;
        SINKS
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(this.clone());
        Ok(this)
    }

    fn with_capacity(
        name: &str,
        mut sink: impl Write + Send + 'static,
        lines: usize,
        notice: Notice,
    ) -> io::Result<Self> {
        let (tx, rx) = mpsc::sync_channel(lines);
        let dropped = Arc::new(AtomicU64::new(0));
        let counted = Arc::clone(&dropped);
        thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || drain(&rx, &mut sink, &counted, notice))?;
        Ok(Self { tx, dropped })
    }

    fn send(&self, line: Vec<u8>) {
        if let Err(TrySendError::Full(_)) = self.tx.try_send(Msg::Line(line)) {
            self.dropped.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Waits until the sink has written every line queued before the call.
    /// Returns false if `deadline` passed first.
    fn flush_until(&self, deadline: Instant) -> bool {
        let (ack_tx, ack_rx) = mpsc::sync_channel(1);
        let mut msg = Msg::Flush(ack_tx);
        loop {
            match self.tx.try_send(msg) {
                Ok(()) => break,
                Err(TrySendError::Full(back)) if Instant::now() < deadline => {
                    msg = back;
                    thread::sleep(Duration::from_millis(1));
                }
                Err(_) => return false,
            }
        }
        ack_rx
            .recv_timeout(deadline.saturating_duration_since(Instant::now()))
            .is_ok()
    }
}

fn drain(rx: &Receiver<Msg>, sink: &mut impl Write, dropped: &AtomicU64, notice: Notice) {
    loop {
        let msg = match rx.try_recv() {
            Ok(msg) => msg,
            Err(TryRecvError::Empty) => {
                report_dropped(sink, dropped, notice);
                match rx.recv() {
                    Ok(msg) => msg,
                    Err(_) => break,
                }
            }
            Err(TryRecvError::Disconnected) => break,
        };
        match msg {
            Msg::Line(line) => {
                let _ = sink.write_all(&line);
            }
            Msg::Flush(ack) => {
                report_dropped(sink, dropped, notice);
                let _ = sink.flush();
                let _ = ack.send(());
            }
        }
    }
    report_dropped(sink, dropped, notice);
    let _ = sink.flush();
}

fn report_dropped(sink: &mut impl Write, dropped: &AtomicU64, notice: Notice) {
    let n = dropped.swap(0, Ordering::Relaxed);
    if n > 0 {
        let _ = sink.write_all(notice.line(n).as_bytes());
    }
}

/// One event's line, queued when the layer drops it.
pub(crate) struct LineWriter<'a> {
    sink: &'a AsyncSink,
    buf: Vec<u8>,
}

impl Write for LineWriter<'_> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        self.buf.extend_from_slice(data);
        Ok(data.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl Drop for LineWriter<'_> {
    fn drop(&mut self) {
        if !self.buf.is_empty() {
            self.sink.send(std::mem::take(&mut self.buf));
        }
    }
}

impl<'a> MakeWriter<'a> for AsyncSink {
    type Writer = LineWriter<'a>;

    fn make_writer(&'a self) -> Self::Writer {
        LineWriter {
            sink: self,
            buf: Vec::new(),
        }
    }
}

/// Waits up to `timeout` for every log sink to write the lines logged so far.
pub fn flush_logs(timeout: Duration) {
    let deadline = Instant::now() + timeout;
    let sinks = SINKS.lock().unwrap_or_else(PoisonError::into_inner).clone();
    for sink in &sinks {
        sink.flush_until(deadline);
    }
}

#[cfg(test)]
mod tests {
    use tracing::{error, info};

    use super::*;

    const TEXT: Notice = Notice {
        json: false,
        stage: None,
    };

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);

    impl Shared {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    impl Write for Shared {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(data);
            Ok(data.len())
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Blocks in its first write until released, like a full pipe.
    struct Gate {
        entered: Option<mpsc::Sender<()>>,
        release: Receiver<()>,
        out: Shared,
    }

    impl Write for Gate {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            if let Some(entered) = self.entered.take() {
                entered.send(()).unwrap();
                self.release.recv().unwrap();
            }
            self.out.write(data)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    /// Takes a while over every write, like a slow disk.
    struct Slow(Shared);

    impl Write for Slow {
        fn write(&mut self, data: &[u8]) -> io::Result<usize> {
            thread::sleep(Duration::from_millis(100));
            self.0.write(data)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn log_line(sink: &AsyncSink, text: &str) {
        let mut writer = sink.make_writer();
        writer.write_all(text.as_bytes()).unwrap();
    }

    /// A sink whose thread is blocked in its first write ("first"), with
    /// `queued` lines queued behind it and `dropped` more dropped.
    fn blocked_sink(queued: usize, dropped: usize) -> (AsyncSink, mpsc::Sender<()>, Shared) {
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let out = Shared::default();
        let gate = Gate {
            entered: Some(entered_tx),
            release: release_rx,
            out: out.clone(),
        };
        let sink = AsyncSink::with_capacity("test:log", gate, queued, TEXT).unwrap();
        log_line(&sink, "first\n");
        entered_rx.recv_timeout(Duration::from_secs(10)).unwrap();
        let start = Instant::now();
        for i in 0..queued + dropped {
            log_line(&sink, &format!("{i}\n"));
        }
        assert!(start.elapsed() < Duration::from_secs(1));
        (sink, release_tx, out)
    }

    #[test]
    fn a_blocked_sink_never_blocks_the_logging_thread() {
        let (sink, release, out) = blocked_sink(4, 6);
        release.send(()).unwrap();
        assert!(sink.flush_until(Instant::now() + Duration::from_secs(10)));
        assert_eq!(
            out.text(),
            "first\n0\n1\n2\n3\n\
             engine-telemetry: dropped 6 log lines while the log sink was blocked\n"
        );
    }

    #[test]
    fn the_drop_notice_follows_once_the_queue_drains() {
        let (_sink, release, out) = blocked_sink(2, 3);
        release.send(()).unwrap();
        let deadline = Instant::now() + Duration::from_secs(10);
        while !out.text().contains("dropped") && Instant::now() < deadline {
            thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(
            out.text(),
            "first\n0\n1\n\
             engine-telemetry: dropped 3 log lines while the log sink was blocked\n"
        );
    }

    #[test]
    fn flush_logs_waits_for_every_registered_sink() {
        let out = Shared::default();
        let sink = AsyncSink::spawn("test:log", Slow(out.clone()), TEXT).unwrap();
        let subscriber = tracing_subscriber::fmt()
            .with_ansi(false)
            .with_writer(sink)
            .finish();
        tracing::subscriber::with_default(subscriber, || {
            info!("first");
            info!("second");
            error!("third");
        });
        flush_logs(Duration::from_secs(10));
        let text = out.text();
        let lines: Vec<_> = text.lines().collect();
        assert_eq!(lines.len(), 3, "{text}");
        for (line, word) in lines.iter().zip(["first", "second", "third"]) {
            assert!(line.ends_with(word), "{text}");
        }
    }

    #[test]
    fn the_drop_notice_matches_its_sink_format() {
        let text = Notice {
            json: false,
            stage: Some(3),
        }
        .line(7);
        assert_eq!(
            text,
            "pp_stage=3 engine-telemetry: dropped 7 log lines while the log sink was blocked\n"
        );
        let json = Notice {
            json: true,
            stage: Some(3),
        }
        .line(7);
        let value: serde_json::Value = serde_json::from_str(json.trim_end()).unwrap();
        assert_eq!(value["level"], "WARN");
        assert_eq!(value[PP_STAGE_KEY], 3);
        assert_eq!(
            value["message"],
            "dropped 7 log lines while the log sink was blocked"
        );
        assert!(value["timestamp"].as_str().is_some_and(|t| !t.is_empty()));
        let unstaged: serde_json::Value = serde_json::from_str(
            Notice {
                json: true,
                stage: None,
            }
            .line(1)
            .trim_end(),
        )
        .unwrap();
        assert!(unstaged.get(PP_STAGE_KEY).is_none());
    }
}

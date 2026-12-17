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
//! Tags every line a pipeline stage process logs through `tracing` with its
//! stage.
//!
//! A replica's processes share the pod's stderr and run the same code, so
//! without the tag a later stage's warning reads as the coordinator's.

use std::fmt;

use tracing::{Event, Subscriber};
use tracing_subscriber::{
    fmt::{FmtContext, FormatEvent, FormatFields, format::Writer},
    registry::LookupSpan,
};

/// The JSON key, and the human-format prefix, of a stage process's lines.
/// Not `stage`: flattened event fields already use that name for a peer stage.
pub const PP_STAGE_KEY: &str = "pp_stage";

/// A human-format event formatter whose lines start with `pp_stage=N`, when
/// there is a stage.
pub(crate) struct StagePrefix<F> {
    pub(crate) stage: Option<usize>,
    pub(crate) inner: F,
}

impl<S, N, F> FormatEvent<S, N> for StagePrefix<F>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
    F: FormatEvent<S, N>,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        if let Some(stage) = self.stage {
            write!(writer, "{PP_STAGE_KEY}={stage} ")?;
        }
        self.inner.format_event(ctx, writer, event)
    }
}

/// A JSON event formatter whose objects start with `"pp_stage":N`, when there
/// is a stage.
pub(crate) struct StageJsonKey<F> {
    pub(crate) stage: Option<usize>,
    pub(crate) inner: F,
}

impl<S, N, F> FormatEvent<S, N> for StageJsonKey<F>
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
    F: FormatEvent<S, N>,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let Some(stage) = self.stage else {
            return self.inner.format_event(ctx, writer, event);
        };
        let mut line = String::with_capacity(512);
        self.inner
            .format_event(ctx, Writer::new(&mut line), event)?;
        // The JSON formatter writes one object per line, so the key goes in
        // right after its opening brace.
        let Some(rest) = line.strip_prefix('{') else {
            return writer.write_str(&line);
        };
        let comma = if rest.starts_with('}') { "" } else { "," };
        write!(writer, "{{\"{PP_STAGE_KEY}\":{stage}{comma}{rest}")
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex, PoisonError};

    use tracing_subscriber::{fmt::MakeWriter, layer::SubscriberExt};

    use super::*;

    #[derive(Clone, Default)]
    struct Buffer(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for Buffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> MakeWriter<'a> for Buffer {
        type Writer = Self;

        fn make_writer(&'a self) -> Self {
            self.clone()
        }
    }

    impl Buffer {
        fn text(&self) -> String {
            let bytes = self.0.lock().unwrap_or_else(PoisonError::into_inner);
            String::from_utf8(bytes.clone()).unwrap()
        }
    }

    /// A warning inside a span whose fields hold a brace, formatted the way
    /// `init` formats stderr.
    fn logged(json: bool, stage: Option<usize>) -> String {
        let buffer = Buffer::default();
        let layer = tracing_subscriber::fmt::layer()
            .with_ansi(false)
            .with_writer(buffer.clone());
        let warn = || {
            let _span = tracing::info_span!("max.pp.work", stage = 5u64, req = "a}b").entered();
            tracing::warn!(
                kind = "load_timed_out",
                detail = "x}\ny",
                "dKV load timed out"
            );
        };
        if json {
            let layer = layer
                .json()
                .flatten_event(true)
                .with_current_span(true)
                .with_span_list(true)
                .map_event_format(|inner| StageJsonKey { stage, inner });
            tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), warn);
        } else {
            let layer = layer.map_event_format(|inner| StagePrefix { stage, inner });
            tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), warn);
        }
        buffer.text()
    }

    #[test]
    fn a_json_line_carries_its_stage_past_nested_spans() {
        let line = logged(true, Some(3));
        let fields: serde_json::Value = serde_json::from_str(&line).unwrap();
        assert_eq!(fields["pp_stage"], 3, "{line}");
        assert_eq!(fields["kind"], "load_timed_out", "{line}");
        assert_eq!(fields["detail"], "x}\ny", "{line}");
        assert_eq!(fields["span"]["stage"], 5, "the span's peer stage: {line}");
        assert_eq!(fields["spans"][0]["req"], "a}b", "{line}");
        assert!(line.starts_with("{\"pp_stage\":3,"), "{line}");
        assert!(line.ends_with("}\n"), "{line:?}");
    }

    #[test]
    fn a_human_line_starts_with_its_stage() {
        let line = logged(false, Some(3));
        assert!(line.starts_with("pp_stage=3 "), "{line}");
        assert!(line.contains("dKV load timed out"), "{line}");
    }

    #[test]
    fn a_line_with_no_stage_is_left_alone() {
        let fields: serde_json::Value = serde_json::from_str(&logged(true, None)).unwrap();
        assert!(fields.get("pp_stage").is_none(), "{fields}");
        assert!(!logged(false, None).contains("pp_stage"));
    }

    /// An inner formatter that writes a fixed line.
    struct Fixed(&'static str);

    impl<S, N> FormatEvent<S, N> for Fixed
    where
        S: Subscriber + for<'a> LookupSpan<'a>,
        N: for<'a> FormatFields<'a> + 'static,
    {
        fn format_event(
            &self,
            _: &FmtContext<'_, S, N>,
            mut writer: Writer<'_>,
            _: &Event<'_>,
        ) -> fmt::Result {
            writer.write_str(self.0)
        }
    }

    #[test]
    fn an_empty_object_stays_valid_json() {
        let buffer = Buffer::default();
        let layer = tracing_subscriber::fmt::layer()
            .with_writer(buffer.clone())
            .event_format(StageJsonKey {
                stage: Some(2),
                inner: Fixed("{}\n"),
            });
        tracing::subscriber::with_default(tracing_subscriber::registry().with(layer), || {
            tracing::warn!("ignored");
        });
        assert_eq!(buffer.text(), "{\"pp_stage\":2}\n");
    }
}

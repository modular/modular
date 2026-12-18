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
//! Turning one response's token ids into deltas through its output parser.

use std::fmt;

use crate::format::{Delta, DeltaAccumulator, OutputParser};

/// One response stream read by the spec's output parser, its events folded
/// into deltas.
///
/// **One per request, dropped at end of stream**, like the parser it drives.
pub struct ParsedDecoder {
    /// The parser, and the detokenizer it drives.
    parser: OutputParser,
    /// Go's `callAccumulator`, which is what turns events into deltas.
    accumulator: DeltaAccumulator,
    /// Whether a call the parser finds is reported to the client.
    /// Under `tool_choice: "none"` only a Harmony surface sends a
    /// grammar, so elsewhere the parser is the only thing that can keep a
    /// call frame out of the content — and then its findings must be
    /// dropped rather than reported.
    report_tool_calls: bool,
}

impl ParsedDecoder {
    /// The decoder for a request that planned `parser`, reporting the calls
    /// it finds only when `report_tool_calls`.
    #[must_use]
    pub fn new(parser: OutputParser, report_tool_calls: bool) -> Self {
        ParsedDecoder {
            accumulator: DeltaAccumulator::starting(
                parser.starts_in_reasoning(),
                parser.streams_tool_arguments(),
            ),
            parser,
            report_tool_calls,
        }
    }

    /// Feeds one generated token id and reports what it added.
    pub fn feed(&mut self, token_id: u32) -> Delta {
        let delta = self.accumulator.fold(self.parser.feed(token_id));
        reported(delta, self.report_tool_calls)
    }

    /// Flushes whatever is still held back at end of stream.
    ///
    /// Consumes the decoder, as the parser's own flush does: there is nothing
    /// meaningful to feed a stream whose tail is already out.
    #[must_use]
    pub fn finish(mut self) -> Delta {
        let delta = self.accumulator.fold(self.parser.finish());
        reported(delta, self.report_tool_calls)
    }

    /// Whether the client gets its calls as
    /// [`ToolCallEvent`](crate::ToolCallEvent)s while they generate: the
    /// parser streams its arguments and its calls are reported.
    #[must_use]
    pub fn streams_tool_calls(&self) -> bool {
        self.report_tool_calls && self.parser.streams_tool_arguments()
    }
}

impl fmt::Debug for ParsedDecoder {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ParsedDecoder")
            .field("report_tool_calls", &self.report_tool_calls)
            .finish_non_exhaustive()
    }
}

/// `delta`, with the calls it found dropped unless they are reported.
fn reported(mut delta: Delta, report_tool_calls: bool) -> Delta {
    if !report_tool_calls {
        delta.tool_calls.clear();
        delta.tool_call_events.clear();
    }
    delta
}

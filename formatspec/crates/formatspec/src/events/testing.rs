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

//! Test scaffolding shared by the integration suites. Not a host API; nothing
//! here crosses an FFI and there is no stability promise.

use super::{Event, Piece, StreamingParser};

/// Drive `parser` through the piece stream and collect every event.
#[must_use]
pub fn run(mut parser: Box<dyn StreamingParser>, pieces: &[Piece]) -> Vec<Event> {
    let mut out = Vec::new();
    for p in pieces {
        out.extend(parser.push(p));
    }
    out.extend(parser.finish());
    out
}

/// Concatenate the text of every [`Event::ToolCallArgsDelta`] (across all call
/// indices), in order.
#[must_use]
pub fn args_of(events: &[Event]) -> String {
    events
        .iter()
        .filter_map(|e| match e {
            Event::ToolCallArgsDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

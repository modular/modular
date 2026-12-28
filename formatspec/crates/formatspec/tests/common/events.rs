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

//! Events folded into what a host renders.

use std::collections::BTreeMap;

use formatspec::events::Event;

#[derive(Debug, Default)]
pub struct Folded {
    pub content: String,
    pub reasoning: String,
    pub calls: Vec<Call>,
}

#[derive(Debug, Default)]
pub struct Call {
    pub name: String,
    /// The argument deltas joined, which a caller parses as it needs.
    pub arguments: String,
    pub partial: bool,
}

/// Coalesces the text deltas and each call's name, arguments and close, in
/// call order. Panics on a call that never closes.
pub fn fold(events: &[Event]) -> Folded {
    let mut out = Folded::default();
    let mut calls: BTreeMap<u32, (String, String, Option<bool>)> = BTreeMap::new();
    for event in events {
        match event {
            Event::ContentDelta { text } => out.content.push_str(text),
            Event::ReasoningDelta { text } => out.reasoning.push_str(text),
            Event::ToolCallStart { index } => {
                assert!(
                    calls.insert(index.0, Default::default()).is_none(),
                    "{events:?}"
                );
            }
            Event::ToolCallName { index, name } => {
                calls.get_mut(&index.0).unwrap().0 = name.clone()
            }
            Event::ToolCallArgsDelta { index, text } => {
                calls.get_mut(&index.0).unwrap().1.push_str(text);
            }
            Event::ToolCallEnd { index, partial } => {
                calls.get_mut(&index.0).unwrap().2 = Some(*partial);
            }
            _ => {}
        }
    }
    out.calls = calls
        .into_values()
        .map(|(name, arguments, end)| Call {
            name,
            arguments,
            partial: end.expect("every opened call closes"),
        })
        .collect();
    out
}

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
//! Tokenizer-independent chat workloads and quantity accounting shared by benches.

/// Owned chat message used by the native comparison benchmark.
pub struct BenchmarkTurn {
    pub role: String,
    pub content: String,
    pub reasoning: Option<String>,
    pub call: Option<(String, String, String)>,
    pub tool_call_id: Option<String>,
}

impl BenchmarkTurn {
    fn new(role: &str, content: String) -> Self {
        Self {
            role: role.to_string(),
            content,
            reasoning: None,
            call: None,
            tool_call_id: None,
        }
    }
}

/// Builds the deterministic chat workload shared with the Python producer.
pub fn conversation(turns: usize, nonce: usize, vary_all: bool, shape: &str) -> Vec<BenchmarkTurn> {
    let mut messages = vec![BenchmarkTurn::new(
        "system",
        "You are a coding agent. Read before you edit, and keep diffs minimal.".to_string(),
    )];
    for index in 0..turns {
        let tag = if vary_all {
            format!(" (run {nonce})")
        } else {
            String::new()
        };
        messages.push(BenchmarkTurn::new(
            "user",
            format!("Turn {index}: find every call site of `encode_text_only`.{tag}"),
        ));
        let mut assistant = BenchmarkTurn::new(
            "assistant",
            format!("Turn {index}: four sites, three in tests and one on the serving path.{tag}"),
        );
        if shape == "reasoning" {
            assistant.reasoning = Some(format!(
                "Turn {index}: grep the crate, then judge whether the test sites matter.{tag}"
            ));
        }
        messages.push(assistant);
    }
    if shape == "toolcalls" {
        let mut call = BenchmarkTurn::new("assistant", String::new());
        call.call = Some((
            format!("call_{nonce}"),
            "tool_0".to_string(),
            serde_json::json!({
                "path": "crates/tokenizer-core/src/lib.rs",
                "pattern": "encode_text_only",
            })
            .to_string(),
        ));
        messages.push(call);
        let mut response = BenchmarkTurn::new("tool", "4 matches across 2 files.".to_string());
        response.tool_call_id = Some(format!("call_{nonce}"));
        messages.push(response);
    }
    if let Some(last) = messages.last_mut() {
        last.content = format!("{} Request {nonce}.", last.content);
    }
    messages
}

/// Counts chat input bytes identically to the Python comparison producer.
pub fn chat_bytes(turns: &[BenchmarkTurn]) -> usize {
    turns
        .iter()
        .map(|turn| {
            turn.role.len()
                + turn.content.len()
                + turn.reasoning.as_ref().map_or(0, String::len)
                + turn.tool_call_id.as_ref().map_or(0, String::len)
                + turn.call.as_ref().map_or(0, |(id, name, arguments)| {
                    id.len() + name.len() + arguments.len()
                })
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nonce_expanded_chat_matches_cross_producer_fixture() {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(
            "../../../testdata/bench/chat_quantity_fixture.json"
        ))
        .expect("valid chat quantity fixture");
        let turns = fixture["turns"].as_u64().expect("turns") as usize;
        let nonce = fixture["nonce"].as_u64().expect("nonce") as usize;
        let vary_all = fixture["vary_all"].as_bool().expect("vary_all");
        let shape = fixture["shape"].as_str().expect("shape");
        let kind = fixture["quantity"]["kind"].as_str().expect("kind");
        let expected_units = fixture["quantity"]["units"].as_u64().expect("units") as usize;

        assert!(vary_all, "fixture must exercise nonce-expanded messages");
        assert_eq!(kind, "bytes");
        let expanded = conversation(turns, nonce, vary_all, shape);
        let source = conversation(turns, nonce, false, shape);

        assert_eq!(chat_bytes(&expanded), expected_units);
        assert!(
            chat_bytes(&expanded) > chat_bytes(&source),
            "nonce-expanded messages must exceed the source-pool quantity"
        );
    }
}

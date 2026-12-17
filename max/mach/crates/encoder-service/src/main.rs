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
//! CLI front for the multimodal encoder: take a model name and encode either a
//! `--prompt` or an `OpenAI` chat request piped in on stdin, using that model's
//! chat template and tokenizer.
//!
//! ```text
//! encoder-service --model <NAME> --prompt <TEXT>
//! encoder-service --model <NAME> < request.json
//! ```

use std::{io::Read, process::ExitCode};

use encoder_request::ChatCompletionRequest;

const USAGE: &str = "usage: encoder-service --model <NAME> [--prompt <TEXT>]\n       (with no --prompt, reads an `OpenAI` chat request JSON from stdin)";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut model: Option<String> = None;
    let mut prompt: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model = args.get(i).cloned();
            }
            "--prompt" => {
                i += 1;
                prompt = args.get(i).cloned();
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}");
                eprintln!("{USAGE}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(model) = model else {
        eprintln!("error: --model is required");
        eprintln!("{USAGE}");
        return ExitCode::FAILURE;
    };

    // The model binds its vision config (if any) at startup, alongside the
    // tokenizer — one model per deployment.
    match encoder_service::vision_config(&model) {
        Some(cfg) => eprintln!("vision config for {model}: {cfg:?}"),
        None => eprintln!("no vision config registered for {model} (text-only)"),
    }

    // A `--prompt` is a single user message; with no `--prompt`, read a full
    // OpenAI chat request from stdin.
    let result = match prompt {
        Some(text) => encoder_service::encode_prompt(&model, &text),
        None => encode_from_stdin(&model),
    };

    match result {
        Ok(tokens) => {
            println!("model={model} tokens={}", tokens.len());
            println!("{tokens:?}");
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}

/// Reads an `OpenAI` chat request from stdin and encodes it. The parsed request
/// borrows from the input buffer, so it is parsed and encoded within one scope.
fn encode_from_stdin(model: &str) -> Result<Vec<u32>, String> {
    let mut input = String::new();
    std::io::stdin()
        .read_to_string(&mut input)
        .map_err(|e| format!("failed to read stdin: {e}"))?;
    let request: ChatCompletionRequest =
        serde_json::from_str(&input).map_err(|e| format!("failed to parse request JSON: {e}"))?;
    encoder_service::encode_request(model, &request)
}

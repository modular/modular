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
//! The encoder HTTP server binary (cargo feature `serve`): binds one model and
//! serves `POST /v1/encode` — media in, substitution tokens out.
//!
//! ```text
//! encoder-serve --model <NAME> [--addr <IP:PORT>] [--max-bytes <N>]
//! ```

use std::{process::ExitCode, sync::Arc};

use encoder_fetch::{DEFAULT_FETCH_TIMEOUT, DEFAULT_MAX_IMAGE_BYTES, Fetcher, HttpFetcher};
use encoder_service::serve::{AppState, router};
use tokio::net::TcpListener;

const USAGE: &str = "usage: encoder-serve --model <NAME> [--addr <IP:PORT>] [--max-bytes <N>]\n         --max-bytes 0 means unbounded (per-model caps still apply)";

#[tokio::main]
async fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().collect();
    let mut model: Option<String> = None;
    let mut addr = "127.0.0.1:8080".to_owned();
    let mut max_bytes: u64 = DEFAULT_MAX_IMAGE_BYTES;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --model needs a value\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                model = Some(v.clone());
            }
            "--addr" => {
                i += 1;
                let Some(v) = args.get(i) else {
                    eprintln!("error: --addr needs a value\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                addr = v.clone();
            }
            "--max-bytes" => {
                i += 1;
                let Some(Ok(v)) = args.get(i).map(|v| v.parse::<u64>()) else {
                    eprintln!("error: --max-bytes needs a non-negative integer\n{USAGE}");
                    return ExitCode::FAILURE;
                };
                max_bytes = v;
            }
            "-h" | "--help" => {
                println!("{USAGE}");
                return ExitCode::SUCCESS;
            }
            other => {
                eprintln!("unknown argument: {other}\n{USAGE}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    let Some(model) = model else {
        eprintln!("error: --model is required\n{USAGE}");
        return ExitCode::FAILURE;
    };

    // Validate the model at startup (fail fast, not on the first request) and
    // resolve its effective per-image cap — the model's own cap tightened by any
    // --max-bytes override. Binding the fetcher to this makes an http(s) fetch
    // enforce the same per-model cap an inline/data: payload gets, which
    // `encoder_fetch::resolve` does not apply to http(s) on its own.
    let Some(fetch_cap) = encoder_service::effective_image_cap(&model, max_bytes) else {
        eprintln!("error: unknown model `{model}`\n{USAGE}");
        return ExitCode::FAILURE;
    };

    // The SSRF-guarded http(s) fetcher, capped at the effective per-model size.
    let fetcher: Arc<dyn Fetcher + Send + Sync> =
        Arc::new(HttpFetcher::new(fetch_cap, DEFAULT_FETCH_TIMEOUT));
    let state = AppState::new(model.clone(), max_bytes, Some(fetcher));

    let listener = match TcpListener::bind(&addr).await {
        Ok(l) => l,
        Err(e) => {
            eprintln!("error: failed to bind {addr}: {e}");
            return ExitCode::FAILURE;
        }
    };
    eprintln!("encoder-serve: model={model} listening on http://{addr} (POST /v1/encode)");

    if let Err(e) = axum::serve(listener, router(state)).await {
        eprintln!("server error: {e}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}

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
//! Time to a family's first use in a fresh process, which no criterion bench can
//! see: criterion times a warm closure in a long-lived process, and this cost is
//! paid exactly once, before that.
//!
//! One family per run, so the timed section is cold: it maps the family's tables
//! file, verifies and installs it, and builds the tokenizer from it, as serving
//! does with an artifact's tables. The file comes from `FAST_TOKENIZER_TABLES_DIR`.
//! `make bench-startup` compiles the tables, drives the repeats and takes the
//! median.
//!
//! Run: make -C tokenizer tables, then
//! cargo run --release -p tokenizer-core --example startup -- <family>

use std::time::Instant;

use tokenizer_core::families::{
    deepseek_v3::deepseek_base, gemma4::gemma4, glm5::glm5, kimi_k2::kimi_k2, kimi_k3::kimi_k3,
    kimi_k25::kimi_k25, llama3::llama3, mimo_v2::mimo_v2, qwen35::qwen35,
};

fn main() {
    let family = std::env::args().nth(1).unwrap_or_else(|| {
        eprintln!("usage: startup <family>");
        std::process::exit(2);
    });
    let started = Instant::now();
    let tokens = match family.as_str() {
        "deepseek-v3" => deepseek_base().num_tokens(),
        "gemma4" => gemma4().num_tokens(),
        "glm5" => glm5().num_tokens(),
        "kimi-k2" => kimi_k2().num_tokens(),
        "kimi-k2.5" => kimi_k25().num_tokens(),
        "kimi-k3" => kimi_k3().num_tokens(),
        "llama3" => llama3().num_tokens(),
        "mimo-v2" => mimo_v2().num_tokens(),
        "qwen3.5" => qwen35().num_tokens(),
        other => {
            eprintln!("unknown family {other}");
            std::process::exit(2);
        }
    };
    let ms = started.elapsed().as_secs_f64() * 1e3;
    println!(
        "BENCHJSON {}",
        serde_json::json!({
            "model": family, "impl": "native", "workload": "startup",
            "ms": ms, "tokens": tokens,
        })
    );
}

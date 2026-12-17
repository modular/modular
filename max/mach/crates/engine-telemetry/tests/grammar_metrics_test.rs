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
//! Grammar (`FormatSpec`) counters, scraped from a real registry.
//!
//! One test per binary, for the reason `graph_capture_test.rs` documents:
//! `install_meter_provider` is process-global and the registry is a `OnceLock`,
//! so a second test here would bind to the first test's provider.

use engine_telemetry::metrics::{
    GrammarCompileFailureClass, GrammarFailurePosition, GrammarFailureStage, GrammarRequestOutcome,
    record_grammar_compile_failure, record_grammar_enforcement_failure, record_grammar_masked_rows,
    record_grammar_request_outcome,
};

/// `max/mach/docs/instrumentation.md` documents these names and label values as a
/// contract, so this asserts exact exported names and tags rather than
/// substrings: a sibling counter once shipped under a wrong exported name that a
/// substring check would have missed (see `batch_throughput_test.rs`).
#[tokio::test]
async fn grammar_counters_export_exact_names_and_tags() {
    let registry = engine_telemetry::prometheus::install_meter_provider().unwrap();

    let sample = |name: &str, tags: &[(&str, &str)]| -> Option<f64> {
        let mut buf = String::new();
        prometheus::TextEncoder::new()
            .encode_utf8(&registry.gather(), &mut buf)
            .unwrap();
        buf.lines()
            .filter(|line| !line.starts_with('#'))
            .find(|line| {
                line.split(['{', ' ']).next() == Some(name)
                    && tags
                        .iter()
                        .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
            })
            .and_then(|line| line.rsplit_once(' '))
            .and_then(|(_, value)| value.parse::<f64>().ok())
    };

    record_grammar_request_outcome(GrammarRequestOutcome::Satisfied);
    record_grammar_request_outcome(GrammarRequestOutcome::Satisfied);
    record_grammar_request_outcome(GrammarRequestOutcome::NeverEnforced);
    record_grammar_masked_rows(9);
    record_grammar_enforcement_failure(
        GrammarFailureStage::TokenRejected,
        GrammarFailurePosition::Speculative,
    );
    record_grammar_enforcement_failure(
        GrammarFailureStage::MaskCompute,
        GrammarFailurePosition::Eager,
    );
    record_grammar_compile_failure(GrammarCompileFailureClass::Uncompilable);

    assert_eq!(
        sample(
            "max_grammar_request_count_total",
            &[("outcome", "satisfied")]
        ),
        Some(2.0),
    );
    assert_eq!(
        sample(
            "max_grammar_request_count_total",
            &[("outcome", "never_enforced")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample("max_grammar_masked_rows_count_total", &[]),
        Some(9.0)
    );
    // The label that separates "the grammar is wrong" from "the speculative
    // path broke masking" -- the one thing MAX structurally cannot report.
    assert_eq!(
        sample(
            "max_grammar_enforcement_failure_count_total",
            &[("stage", "token_rejected"), ("position", "speculative")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample(
            "max_grammar_enforcement_failure_count_total",
            &[("stage", "token_rejected"), ("position", "eager")]
        ),
        None,
        "the two positions of one stage are independent series",
    );
    assert_eq!(
        sample(
            "max_grammar_enforcement_failure_count_total",
            &[("stage", "mask_compute"), ("position", "eager")]
        ),
        Some(1.0),
    );
    assert_eq!(
        sample(
            "max_grammar_compile_failure_count_total",
            &[("class", "uncompilable")]
        ),
        Some(1.0),
    );
}

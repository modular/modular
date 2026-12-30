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
//! The vocabulary-proven cut of `bpe::row_spans` against encoding the piece
//! whole: the argument is about merges, so running both arms is the only
//! evidence. Sized by `TOKENIZER_DIFF_SCALE`, which the pre-release sweep
//! runs at 4.

use bpe::{Workspace, workspace::CUT_ABOVE};
use tokenizer_core::{Tokenizer, deepseek_base, kimi_k2, llama3, muse_spark, qwen35::qwen35};
use tokenizer_testdata::adversarial::{Rng, scale};

fn both_arms(tok: &Tokenizer, text: &str) -> (Vec<u32>, Vec<u32>) {
    let arm = |above: usize| {
        Workspace::with(|ws| {
            ws.set_cut_above(above);
            ws.clear_cache();
        });
        let ids = tok.encode(text, None);
        Workspace::with(|ws| ws.set_cut_above(CUT_ABOVE));
        ids
    };
    (arm(CUT_ABOVE), arm(usize::MAX))
}

fn assert_same(tok: &Tokenizer, family: &str, label: &str, text: &str) {
    let (cut, uncut) = both_arms(tok, text);
    assert_eq!(cut, uncut, "{family}/{label} differs once cut");
}

/// Han from the vocabulary's own rows: one pre-token of a hundred bytes to a
/// regex whose letter arm does not isolate Han.
fn han_workload(tok: &Tokenizer, bytes: usize) -> String {
    let rows: Vec<&str> = (0..tok.num_tokens() as u32)
        .filter_map(|id| std::str::from_utf8(tok.token_bytes(id)).ok())
        .filter(|row| {
            !row.is_empty() && row.chars().all(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
        })
        .collect();
    assert!(rows.len() > 1000, "expected a Han-rich vocabulary");
    let mut rng = Rng::new(0x4f60_597d_4e16_754c);
    let mut out = String::with_capacity(bytes + 64);
    let mut since_punct = 0;
    while out.len() < bytes {
        out.push_str(rows[rng.below(rows.len())]);
        since_punct += 1;
        if since_punct == 12 {
            out.push('\u{3002}');
            since_punct = 0;
        }
    }
    out
}

/// Every family whose engine can answer, so both engines are covered.
fn families() -> [(&'static str, &'static Tokenizer); 5] {
    [
        ("qwen35", qwen35()),
        ("kimi_k2", kimi_k2()),
        ("llama3", llama3()),
        ("deepseek_base", deepseek_base()),
        ("muse_spark", muse_spark()),
    ]
}

#[test]
fn a_cut_han_document_encodes_to_what_an_uncut_one_does() {
    for (family, tok) in families() {
        assert_same(tok, family, "han", &han_workload(tok, 12 * 1024 * scale()));
    }
}

#[test]
fn a_cut_adversarial_corpus_encodes_to_what_an_uncut_one_does() {
    let mut rng = Rng::new(0xa5a5_5a5a_1234_5678);
    let mut corpus = String::new();
    // A cut only happens past the dense key, so short pre-tokens prove nothing.
    for _ in 0..500 * scale() {
        rng.adversarial_string(160, &mut corpus);
        corpus.push('\n');
    }
    for (family, tok) in families() {
        assert_same(tok, family, "adversarial", &corpus);
    }
}

#[test]
fn a_cut_short_string_encodes_to_what_an_uncut_one_does() {
    for (family, tok) in [("qwen35", qwen35()), ("kimi_k2", kimi_k2())] {
        tokenizer_testdata::adversarial::for_each_short_string(|text| {
            let (cut, uncut) = both_arms(tok, text);
            assert_eq!(cut, uncut, "{family} differs once cut on {text:?}");
        });
    }
}

/// Where the cut must cost nothing: 0.09% of pre-tokens reach it at all.
#[test]
fn a_cut_english_document_encodes_to_what_an_uncut_one_does() {
    let text = std::fs::read_to_string(tokenizer_testdata::agentic_dir().join("agentic_15k.txt"))
        .expect("the agentic corpus is checked in");
    for (family, tok) in families() {
        assert_same(tok, family, "agentic", &text);
    }
}

/// A metaspace family's `<0xHH>` rows are literal text, so it must decline.
#[test]
fn a_character_path_family_declines_to_cut() {
    use bpe::Engine;
    let gemma = tokenizer_core::gemma4::gemma4();
    assert!(
        gemma
            .applicative()
            .expect("gemma is on the applicative engine")
            .row_spans()
            .is_none(),
        "a character-path vocabulary must not claim a spanning test"
    );
    let text = han_workload(qwen35(), 4 * 1024);
    let (cut, uncut) = both_arms(gemma, &text);
    assert_eq!(cut, uncut, "gemma4 differs once cut");
}

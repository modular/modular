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

//! The next-token fill right after a MiniMax-M3 string value's open tag.
//!
//! The grammar allows one optional whitespace byte before a value, so after the
//! open tag xgrammar holds two live states: the whitespace rule, which leaves
//! every whitespace-led token uncertain, and the free-text value, whose cached
//! mask accepts all but a few tokens. The checkpoint vocabulary has about 89K
//! space-led tokens, and re-walking each one through the parser made this fill
//! take 35-75 ms although the value accepts every one of them. The vocabulary
//! here fills the rows between the bytes and the added tokens with
//! whitespace-led words to the same effect.

#![cfg(feature = "xgrammar-e2e")]

use std::{
    collections::HashSet,
    time::{Duration, Instant},
};

use formatspec::{InitialReasoningState, ReasoningIntent};
use formatspec_engine::{
    Accepted, GrammarBackend, Matcher, TokenId, TokenMask, VocabInfo, VocabSize,
};
use formatspec_xgrammar::XgrammarBackend;

mod common;
use common::{Turn, shipped};

const VOCAB_SIZE: u32 = 200_064;
const EOS: TokenId = TokenId(200_020);
const TOOL_CALL: TokenId = TokenId(200_052);
const NS: TokenId = TokenId(200_058);
const NS_TEXT: &str = "]<]minimax[>[";

const SPECIAL_ADDED: [(u32, &str); 3] = [(200_019, "]~b]"), (200_020, "[e~["), (200_034, "]~!b[")];
const PLAIN_ADDED: [(u32, &str); 5] = [
    (200_052, "<tool_call>"),
    (200_053, "</tool_call>"),
    (200_058, NS_TEXT),
    (200_059, "<mm:think>"),
    (200_060, "</mm:think>"),
];

const WRITE_FILE: &str = r#"{"type":"function","function":{"name":"write_file",
    "parameters":{"type":"object","properties":{"path":{"type":"string"},
    "content":{"type":"string"}},"required":["path","content"]}}}"#;

/// Byte `b` is token `b`, the checkpoint's added tokens keep their ids, and
/// every row between holds a distinct lowercase word led by a space, a newline
/// or a tab.
fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new(); VOCAB_SIZE as usize];
    for byte in 0u16..256 {
        encoded[usize::from(byte)] = vec![byte as u8];
    }
    let mut state = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut seen = HashSet::new();
    let mut row = 256;
    while row < SPECIAL_ADDED[0].0 as usize {
        let lead = match next() % 16 {
            0 => b'\n',
            1 => b'\t',
            _ => b' ',
        };
        let len = 2 + (next() % 9) as usize;
        let mut word = vec![lead];
        word.extend((0..len).map(|_| b'a' + (next() % 26) as u8));
        if seen.insert(word.clone()) {
            encoded[row] = word;
            row += 1;
        }
    }
    for (id, text) in SPECIAL_ADDED.into_iter().chain(PLAIN_ADDED) {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    VocabInfo {
        vocab_size: VocabSize(VOCAB_SIZE),
        encoded_vocab: encoded,
        eos_token_ids: vec![EOS],
        specials: SPECIAL_ADDED
            .iter()
            .map(|&(id, text)| (TokenId(id), text.as_bytes().to_vec()))
            .collect(),
    }
}

/// The tokens the model writes for `text`: the namespace and the section
/// opener as their single tokens, everything else byte by byte.
fn tokens_of(text: &str) -> Vec<TokenId> {
    let whole = [(NS_TEXT, NS), ("<tool_call>", TOOL_CALL)];
    let mut out = Vec::new();
    let mut rest = text;
    'outer: while !rest.is_empty() {
        for (spelling, id) in whole {
            if let Some(after) = rest.strip_prefix(spelling) {
                out.push(id);
                rest = after;
                continue 'outer;
            }
        }
        out.push(TokenId(u32::from(rest.as_bytes()[0])));
        rest = &rest[1..];
    }
    out
}

/// A matcher for a turn that may call [`WRITE_FILE`], advanced through `text`.
fn matcher_after(vocab: &VocabInfo, text: &str) -> Box<dyn Matcher> {
    let turn = Turn {
        tools_json: format!("[{WRITE_FILE}]"),
        intent: ReasoningIntent::Adaptive,
        state: Some(InitialReasoningState::ModelDecides),
        ..Turn::default()
    };
    let constraints = turn.plan(&shipped());
    let payload = constraints
        .payload
        .as_ref()
        .expect("a tools request carries a grammar");
    let backend = XgrammarBackend::try_new(vocab).expect("the vocab builds a backend");
    let mut matcher = backend.compile(payload).expect("the grammar compiles");
    for (step, token) in tokens_of(text).into_iter().enumerate() {
        assert!(
            matches!(matcher.accept_token(token), Ok(Accepted::Advanced(_))),
            "step {step}: the grammar refuses token {token}"
        );
    }
    matcher
}

const INVOKE: &str = "]<]minimax[>[<tool_call>\n]<]minimax[>[<invoke name=\"write_file\">";

fn content_open() -> String {
    format!("{INVOKE}{NS_TEXT}<path>a.txt{NS_TEXT}</path>{NS_TEXT}<content>")
}

/// The fill at each point around a value's optional blank allows exactly the
/// tokens the matcher accepts one at a time.
#[test]
fn masks_around_a_value_open_tag_are_every_token_the_matcher_accepts() {
    let vocab = vocab();
    let positions = [
        format!("{INVOKE}{NS_TEXT}<path>"),
        content_open(),
        content_open() + " ",
        content_open() + "hi",
    ];
    let mut mask = TokenMask::new_disallow_all(vocab.vocab_size);
    for text in &positions {
        let mut matcher = matcher_after(&vocab, text);
        matcher.fill_mask(&mut mask);
        assert!(matcher.take_fill_error().is_none(), "{text:?}");
        let mut allowed = 0usize;
        for id in 0..VOCAB_SIZE {
            let token = TokenId(id);
            let accepts = matcher.accepted_prefix_len(&[token]) == 1;
            assert!(matcher.take_fill_error().is_none(), "{text:?}: token {id}");
            assert_eq!(
                mask.is_allowed(token),
                accepts,
                "{text:?}: token {id} {:?}",
                String::from_utf8_lossy(&vocab.encoded_vocab[id as usize])
            );
            allowed += usize::from(accepts);
        }
        // Every word can start or continue a free-text value.
        assert!(allowed > 199_000, "{text:?}: {allowed} allowed");
    }
}

/// xgrammar exposes no count of the tokens a fill walks, so this asks by time.
/// The fill a few bytes into the value walks none of the words and is the
/// baseline. Re-walking them after the open tag took about 230 ms, over 500
/// times the baseline; accepting them from the value's cached mask takes about
/// 1.5 times it.
#[test]
fn the_fill_after_a_value_open_tag_costs_about_one_inside_the_value() {
    let vocab = vocab();
    let mut mask = TokenMask::new_disallow_all(vocab.vocab_size);
    let mut fastest_fill = |text: &str| {
        let mut matcher = matcher_after(&vocab, text);
        (0..5)
            .map(|_| {
                let started = Instant::now();
                matcher.fill_mask(&mut mask);
                started.elapsed()
            })
            .min()
            .expect("five fills")
    };
    let open = fastest_fill(&content_open());
    let inside = fastest_fill(&(content_open() + "hi"));
    assert!(
        open < inside * 10 + Duration::from_millis(10),
        "the fill after the open tag took {open:?}, one inside the value {inside:?}"
    );
}

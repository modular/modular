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
//! Masks the permissive-state fill fast path leaves untouched.
//!
//! Six agent-style tool sets, planned through the shipped `qwen3_5` spec, have
//! their long outputs walked over the real Qwen3.8 vocabulary, one fill per
//! position, folding every position's mask words into one recorded FNV-1a
//! digest per tool set: one changed bit fails here.

use std::{collections::HashMap, sync::Arc};

use engine_sched::formatspec_vocab::load_vocab;
use formatspec::{
    ConstraintRequest, PromptContext, PromptOrigin, ReasoningIntent, ToolChoice, spec_from_json,
    specs::QWEN3_5, testing::plan_holding_schemas,
};
use formatspec_engine::{GrammarPayload, GrammarRuntime, TokenId, TokenMask, VocabInfo};
use formatspec_xgrammar::XgrammarBackend;
use tokenizer_models::dispatch::special_token_id;

const MODEL: &str = "RadixArk/Qwen3.8-27B-NVFP4";
/// The call's opening literal is one special token; the marker swaps for it.
const CALL_BEGIN_ID: u32 = 248_058;
const CALL_MARKER: char = '\u{1}';
const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

fn setup() -> (VocabInfo, GrammarRuntime) {
    let stop = special_token_id(MODEL, "<|im_end|>").expect("a stop token");
    let vocab =
        load_vocab(MODEL, None, &[stop]).expect("a qwen3.8 vocabulary from the test tables");
    let backend = XgrammarBackend::try_new(&vocab).expect("the vocab builds a backend");
    (vocab, GrammarRuntime::new(Arc::new(backend)))
}

fn plan_for(tools_json: &str) -> GrammarPayload {
    let spec = spec_from_json(QWEN3_5).expect("the shipped qwen3_5 spec is valid");
    let request = ConstraintRequest {
        tools_json,
        tool_choice: ToolChoice::Required,
        response_schema: None,
        parallel_tool_calls: true,
        reasoning_intent: ReasoningIntent::Off,
    };
    let prompt = PromptContext {
        token_ids: &[],
        origin: PromptOrigin::CertifiedTemplate,
        explicit_initial_state: None,
    };
    let planned = plan_holding_schemas(&spec, &request, &prompt).expect("the tool set plans");
    planned
        .payload
        .expect("a required tool call plans a payload")
}

/// The six tool sets, one per shape production serves; each target text below
/// spends most of its positions inside permissive string-value states.
const EDIT_FILE_TOOLS: &str = r#"[{"type":"function","function":{"name":"edit_file","description":"Edit a file: replace old_string with new_string.","parameters":{"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},"required":["path","old_string","new_string"]}}}]"#;
const EDIT_SHELL_TOOLS: &str = r#"[{"type":"function","function":{"name":"edit_file","description":"Edit a file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"old_string":{"type":"string"},"new_string":{"type":"string"}},"required":["path","old_string","new_string"]}}},{"type":"function","function":{"name":"run_shell","description":"Run a shell command.","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}},"required":["command","timeout"]}}}]"#;
const SEARCH_WRITE_TOOLS: &str = r#"[{"type":"function","function":{"name":"find","description":"Search the codebase.","parameters":{"type":"object","properties":{"query":{"type":"string"},"filters":{"type":"object","properties":{"glob":{"type":"string"},"langs":{"type":"array","items":{"type":"string"}},"range":{"type":"object","properties":{"from":{"type":"string"},"to":{"type":"string"}},"required":["from","to"]}},"required":["glob","langs","range"]}},"required":["query","filters"]}}},{"type":"function","function":{"name":"write_file","description":"Write a file.","parameters":{"type":"object","properties":{"path":{"type":"string"},"content":{"type":"string"}},"required":["path","content"]}}}]"#;
const ANYOF_UNION_TOOLS: &str = r#"[{"type":"function","function":{"name":"apply","description":"Apply a change of one of several kinds.","parameters":{"type":"object","properties":{"path":{"type":"string"},"change":{"anyOf":[{"type":"object","properties":{"kind":{"const":"edit"},"find":{"type":"string"},"replace":{"type":"string"}},"required":["kind","find","replace"]},{"type":"object","properties":{"kind":{"const":"rename"},"new_path":{"type":"string"}},"required":["kind","new_path"]}]}},"required":["path","change"]}}}]"#;
const WIDE_UNION_TOOLS: &str = r#"[{"type":"function","function":{"name":"read_file","description":"Read a file.","parameters":{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}}},{"type":"function","function":{"name":"list_dir","description":"List a directory.","parameters":{"type":"object","properties":{"pattern":{"type":"string"}},"required":["pattern"]}}},{"type":"function","function":{"name":"grep","description":"Grep for a pattern.","parameters":{"type":"object","properties":{"pattern":{"type":"string"},"path":{"type":"string"}},"required":["pattern","path"]}}},{"type":"function","function":{"name":"apply_patch","description":"Apply a patch.","parameters":{"type":"object","properties":{"patch":{"type":"string"}},"required":["patch"]}}},{"type":"function","function":{"name":"run_tests","description":"Run the tests.","parameters":{"type":"object","properties":{"filter":{"type":"string"}},"required":["filter"]}}}]"#;
const DEEP_NESTED_TOOLS: &str = r#"[{"type":"function","function":{"name":"plan","description":"Plan a multi-step refactor.","parameters":{"type":"object","properties":{"goal":{"type":"string"},"steps":{"type":"array","items":{"type":"object","properties":{"title":{"type":"string"},"files":{"type":"array","items":{"type":"object","properties":{"path":{"type":"string"},"diff":{"type":"string"}},"required":["path","diff"]}},"checks":{"type":"object","properties":{"commands":{"type":"array","items":{"type":"string"}},"expect":{"type":"string"}},"required":["commands","expect"]}},"required":["title","files","checks"]}}},"required":["goal","steps"]}}}]"#;

/// The steps-array JSON the `plan` calls embed; the placeholder is the diff.
const PLAN_STEPS_JSON: &str = "[{\"title\": \"t\", \"files\": [{\"path\": \"p\", \"diff\": {}}], \"checks\": {\"commands\": [\"c\"], \"expect\": \"e\"}}]";

/// Long-string-argument filler: everything a string-value state finds costly.
fn code_filler(len: usize, salt: usize) -> String {
    let mut s = String::new();
    while s.len() < len {
        s.push_str(match (salt + s.len() / 80) % 4 {
            0 => "let x = \"quote \\\" inside\"; // escaped \\n newline\n",
            1 => "fn main() {\n    assert!(a[0] == 'c');\n} // trail\n",
            2 => "// caf\u{e9} \u{4e2d}\u{6587} \u{1f600} unicode run\n",
            _ => "if (p && q) { return \\0; } /* block */\n",
        });
    }
    s
}

fn tool_call_text(name: &str, args: &[(&str, String)]) -> String {
    let mut t = format!("<function={name}>");
    for (key, value) in args {
        t = format!("{t}<parameter={key}>{value}</parameter>");
    }
    t.push_str("</function>");
    t
}

/// The filler's specials escaped, as a model embeds code in a JSON argument.
fn json_string(value: &str) -> String {
    let escaped = value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n");
    format!("\"{escaped}\"")
}

fn edit_call(path: &str, old: String, new: String) -> String {
    let args = [
        ("path", path.into()),
        ("old_string", old),
        ("new_string", new),
    ];
    tool_call_text("edit_file", &args)
}

/// `<function=NAME><parameter=KEY>VALUE</parameter>...</function>` turns per
/// tool set, long code as the arguments, the marker between turns.
fn target_text(label: &str) -> String {
    let short = code_filler(500, 0);
    let mid = code_filler(2000, 1);
    let long = code_filler(8000, 2);
    let edit_json = |f: &str, r: &str| {
        let (f, r) = (json_string(f), json_string(r));
        format!("{{\"kind\": \"edit\", \"find\": {f}, \"replace\": {r}}}")
    };
    let rename_json = "{\"kind\": \"rename\", \"new_path\": \"b.rs\"}";
    let filters_json = "{\"glob\": \"*.rs\", \"langs\": [\"rust\"], \"range\": {\"from\": \"main\", \"to\": \"dev\"}}";
    let steps_json = |d: &str| PLAN_STEPS_JSON.replace("{}", &json_string(d));
    let calls = match label {
        "edit_file" => vec![
            edit_call("src/main.rs", mid.clone(), long.clone()),
            edit_call("src/lib.rs", short.clone(), mid.clone()),
        ],
        "edit+shell" => vec![
            edit_call("src/app.py", mid.clone(), long.clone()),
            tool_call_text(
                "run_shell",
                &[
                    ("command", format!("cargo test {short}")),
                    ("timeout", "1".into()),
                ],
            ),
            edit_call("src/app.py", short.clone(), mid.clone()),
        ],
        "search+write" => vec![
            tool_call_text(
                "find",
                &[("query", "fill".into()), ("filters", filters_json.into())],
            ),
            tool_call_text(
                "write_file",
                &[("path", "a.rs".into()), ("content", long.clone())],
            ),
            tool_call_text(
                "write_file",
                &[("path", "b.md".into()), ("content", mid.clone())],
            ),
        ],
        "anyof-union" => vec![
            tool_call_text(
                "apply",
                &[("path", "a.rs".into()), ("change", edit_json("old", "new"))],
            ),
            tool_call_text(
                "apply",
                &[("path", "b.rs".into()), ("change", edit_json(&short, &mid))],
            ),
            tool_call_text(
                "apply",
                &[("path", "c.rs".into()), ("change", rename_json.into())],
            ),
        ],
        "wide-union" => vec![
            tool_call_text("read_file", &[("path", "src/main.rs".into())]),
            tool_call_text(
                "grep",
                &[("pattern", "fill".into()), ("path", "src/".into())],
            ),
            tool_call_text("apply_patch", &[("patch", long.clone())]),
        ],
        "deep-nested" => vec![
            tool_call_text(
                "plan",
                &[("goal", "split".into()), ("steps", steps_json(&long))],
            ),
            tool_call_text(
                "plan",
                &[("goal", "redo".into()), ("steps", steps_json(&short))],
            ),
        ],
        other => panic!("no target text for tool set {other}"),
    };
    let mut t = String::new();
    t.push(CALL_MARKER);
    t.push_str(&calls.join(&format!("\n{CALL_MARKER}")));
    t
}

/// The vocabulary's token ids keyed by their bytes, so a walk looks up the few
/// prefixes of the next text instead of scanning every allowed token, which
/// unoptimized took minutes over a mostly permissive mask.
struct TokensByBytes<'a> {
    /// Ascending ids per byte string, so the first allowed one is the lowest.
    ids: HashMap<&'a [u8], Vec<TokenId>>,
    longest: usize,
}

impl<'a> TokensByBytes<'a> {
    fn new(vocab: &'a VocabInfo) -> Self {
        let mut ids: HashMap<&[u8], Vec<TokenId>> = HashMap::new();
        for (index, bytes) in vocab.encoded_vocab.iter().enumerate() {
            if !bytes.is_empty() {
                let id = u32::try_from(index).expect("a vocabulary index fits a token id");
                ids.entry(bytes.as_slice()).or_default().push(TokenId(id));
            }
        }
        let longest = ids.keys().map(|bytes| bytes.len()).max().unwrap_or(0);
        Self { ids, longest }
    }

    /// The longest allowed token prefixing `bytes` (lowest id on a tie): the
    /// only token a constrained sampler can emit for that text.
    fn longest_allowed_prefix(&self, mask: &TokenMask, bytes: &[u8]) -> Option<(TokenId, usize)> {
        // Reads the mask's bits directly, as `is_allowed` would also bound
        // them by the mask's own vocabulary size.
        let allowed = |id: TokenId| {
            mask.words()
                .get(id.index() / 32)
                .is_some_and(|&word| word >> (id.get() % 32) & 1 == 1)
        };
        (1..=bytes.len().min(self.longest)).rev().find_map(|len| {
            let id = *self
                .ids
                .get(&bytes[..len])?
                .iter()
                .find(|&&id| allowed(id))?;
            Some((id, len))
        })
    }
}

fn walk(case: (&str, &str, u64), vocab: &VocabInfo, rt: &mut GrammarRuntime) -> (u64, usize) {
    let (label, tools_json, _) = case;
    let tokens = TokensByBytes::new(vocab);
    let payload = plan_for(tools_json);
    let mut session = rt.admit(&payload).expect("the tool set compiles");
    let target = target_text(label);
    // FNV-1a over the mask words, continued across positions.
    let fold = |digest: u64, mask: &TokenMask| {
        mask.words()
            .iter()
            .fold(digest, |h, &w| (h ^ u64::from(w)).wrapping_mul(FNV_PRIME))
    };
    let mut digest = FNV_OFFSET;
    let mut positions = 0;
    for (i, piece) in target.split(CALL_MARKER).enumerate() {
        if i > 0 {
            if session.fill() {
                return (digest, positions);
            }
            if !session.mask().is_allowed(TokenId(CALL_BEGIN_ID)) {
                // The engine plans each call as its own grammar; open a fresh one.
                session = rt.admit(&payload).expect("a fresh call admits");
                session.fill();
            }
            digest = fold(digest, session.mask());
            positions += 1;
            assert_eq!(session.try_consume_tokens(&[TokenId(CALL_BEGIN_ID)]), 1);
        }
        // Consume with the longest allowed token matching the next bytes: the
        // only drive a constrained sampler can emit.
        let mut bytes: &[u8] = piece.as_bytes();
        while !bytes.is_empty() {
            if session.fill() {
                return (digest, positions);
            }
            digest = fold(digest, session.mask());
            positions += 1;
            let Some((id, len)) = tokens.longest_allowed_prefix(session.mask(), bytes) else {
                panic!("{label}: no allowed token continues {bytes:?} at position {positions}");
            };
            assert_eq!(session.try_consume_tokens(&[id]), 1);
            bytes = &bytes[len..];
        }
    }
    (digest, positions)
}

/// Every position's mask must stay what the fill produced before the fast path.
fn assert_masks_untouched(label: &str, tools: &str, expected: u64) {
    let (vocab, mut runtime) = setup();
    let (digest, positions) = walk((label, tools, expected), &vocab, &mut runtime);
    println!("{label}: {positions} positions, digest {digest:#018x}");
    assert_eq!(
        digest, expected,
        "{label}: a mask at one of {positions} positions changed"
    );
}

#[test]
fn edit_file_masks_are_untouched() {
    assert_masks_untouched("edit_file", EDIT_FILE_TOOLS, 0x78c6_72a6_2a5c_daec);
}

#[test]
fn edit_shell_masks_are_untouched() {
    assert_masks_untouched("edit+shell", EDIT_SHELL_TOOLS, 0xf2ed_6284_ae20_840a);
}

#[test]
fn search_write_masks_are_untouched() {
    assert_masks_untouched("search+write", SEARCH_WRITE_TOOLS, 0xfc20_b490_56a4_ed19);
}

#[test]
fn anyof_union_masks_are_untouched() {
    assert_masks_untouched("anyof-union", ANYOF_UNION_TOOLS, 0x1f82_477f_37f3_1218);
}

#[test]
fn wide_union_masks_are_untouched() {
    assert_masks_untouched("wide-union", WIDE_UNION_TOOLS, 0xf51c_e186_a56f_88d5);
}

#[test]
fn deep_nested_masks_are_untouched() {
    assert_masks_untouched("deep-nested", DEEP_NESTED_TOOLS, 0x8030_4d1e_e274_c45a);
}

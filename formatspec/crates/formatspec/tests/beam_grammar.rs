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

//! The Beam grammar against the real engine: what the chat template writes is
//! admitted, and the malformed calls Beam writes unconstrained are masked.
//!
//! The vocabulary carries Beam's Harmony markers at their checkpoint ids as
//! ordinary tokens, as the checkpoint declares them (`special: false`), and
//! `<|return|>` and `<|call|>` as its stop ids. Every other byte is a token of
//! its own. The malformed calls are the ones raw Mach output showed failing
//! the beam-verifier harness: a missing parameter open tag, an omitted
//! required parameter, an object where an array is declared, and a
//! `to_terminal` header.

#![cfg(feature = "xgrammar-e2e")]

use std::sync::Arc;

use formatspec::{
    ConstraintRequest, Constraints, PlanOptions, PromptContext, PromptOrigin, ReasoningIntent,
    ToolChoice,
    events::{Event, Piece, testing::run},
    parser_for, plan_constraints_with, spec_from_json,
    specs::BEAM,
    testing::holding_schemas,
};
use formatspec_engine::{GrammarRuntime, MatcherSession, TokenId, VocabInfo, VocabSize};
use formatspec_xgrammar::XgrammarBackend;
use serde_json::{Value, json};

const RETURN: (u32, &str) = (151_674, "<|return|>");
const CALL: (u32, &str) = (151_675, "<|call|>");
const MARKERS: [(u32, &str); 9] = [
    (151_669, "<|start|>"),
    (151_670, "<|end|>"),
    (151_671, "<|message|>"),
    (151_672, "<|channel|>"),
    (151_673, "<|constrain|>"),
    RETURN,
    CALL,
    (151_679, "<rfl:parameter name=\""),
    (151_680, "\n</rfl:parameter>"),
];
const VOCAB: u32 = 151_936;

fn vocab() -> VocabInfo {
    let mut encoded: Vec<Vec<u8>> = vec![Vec::new(); VOCAB as usize];
    for byte in 0u16..256 {
        encoded[usize::from(byte)] = vec![byte as u8];
    }
    for (id, text) in MARKERS {
        encoded[id as usize] = text.as_bytes().to_vec();
    }
    VocabInfo {
        vocab_size: VocabSize(VOCAB),
        encoded_vocab: encoded,
        eos_token_ids: vec![TokenId(RETURN.0), TokenId(CALL.0)],
        specials: Vec::new(),
    }
}

fn tool(name: &str, properties: &Value, required: &[&str]) -> Value {
    json!({"type": "function", "function": {"name": name, "parameters":
        {"type": "object", "properties": properties, "required": required}}})
}

fn weather() -> Value {
    tool(
        "get_weather",
        &json!({"city": {"type": "string"}, "days": {"type": "integer"},
            "units": {"type": "string", "enum": ["c", "f"]}}),
        &["city"],
    )
}

/// Declared out of name order, as `write_py_lru`'s harness tool is.
fn write_file() -> Value {
    tool(
        "write_file",
        &json!({"path": {"type": "string"}, "content": {"type": "string"}}),
        &["path", "content"],
    )
}

fn create_order() -> Value {
    tool(
        "create_order",
        &json!({"user_id": {"type": "integer"},
            "items": {"type": "array", "items": {"type": "object",
                "properties": {"sku": {"type": "string"}, "qty": {"type": "integer"}}}},
            "urgent": {"type": "boolean"}}),
        &["user_id", "items"],
    )
}

fn tools() -> Vec<Value> {
    vec![weather(), write_file(), create_order()]
}

struct Request<'a> {
    choice: ToolChoice,
    schema: Option<&'a str>,
    parallel: bool,
    reasoning: ReasoningIntent,
}

impl Default for Request<'_> {
    fn default() -> Self {
        Request {
            choice: ToolChoice::Auto,
            schema: None,
            parallel: true,
            reasoning: ReasoningIntent::Unspecified,
        }
    }
}

fn plan(tools: &[Value], request: &Request<'_>) -> Constraints {
    plan_with(tools, request, &holding_schemas(PlanOptions::strict()))
}

fn plan_with(tools: &[Value], request: &Request<'_>, options: &PlanOptions) -> Constraints {
    let spec = spec_from_json(BEAM).expect("the shipped Beam spec is valid");
    plan_constraints_with(
        &spec,
        &ConstraintRequest {
            tools_json: &Value::Array(tools.to_vec()).to_string(),
            tool_choice: request.choice.clone(),
            response_schema: request.schema,
            parallel_tool_calls: request.parallel,
            reasoning_intent: request.reasoning,
        },
        &PromptContext {
            token_ids: &[],
            origin: PromptOrigin::CertifiedTemplate,
            explicit_initial_state: None,
        },
        options,
    )
    .expect("the front door plans this request")
}

/// A matcher session over the turn after the generation prompt's
/// `<|start|>assistant`.
struct Turn(MatcherSession);

impl Turn {
    fn new(tools: &[Value], request: &Request<'_>) -> Self {
        Self::of(&plan(tools, request))
    }

    fn of(constraints: &Constraints) -> Self {
        let payload = constraints
            .payload
            .as_ref()
            .expect("a rendered turn plans a grammar");
        assert!(payload.gate().is_immediate(), "nothing gates the grammar");
        let backend = XgrammarBackend::try_new(&vocab()).expect("the vocab builds a backend");
        Turn(
            GrammarRuntime::new(Arc::new(backend))
                .admit(payload)
                .expect("the fold's grammar is admitted"),
        )
    }

    fn auto() -> Self {
        Self::new(&tools(), &Request::default())
    }

    fn allows(&mut self, id: u32) -> bool {
        self.0.fill();
        self.0.error().is_none() && self.0.mask().is_allowed(TokenId(id))
    }

    /// Feeds `text`, each marker as its token and every other byte as one.
    /// Returns where the first masked token starts, if one is.
    fn feed(&mut self, text: &str) -> Result<(), usize> {
        let mut at = 0;
        while at < text.len() {
            let rest = &text[at..];
            let (id, len) = MARKERS
                .iter()
                .find(|(_, spelling)| rest.starts_with(spelling))
                .map_or((u32::from(rest.as_bytes()[0]), 1), |&(id, spelling)| {
                    (id, spelling.len())
                });
            if !self.allows(id) {
                return Err(at);
            }
            assert_eq!(self.0.try_consume_tokens(&[TokenId(id)]), 1);
            at += len;
        }
        Ok(())
    }

    /// Feeds `text` whole, then reports whether `stop` may end the turn.
    fn ends_with(&mut self, text: &str, stop: (u32, &str)) -> bool {
        if let Err(at) = self.feed(text) {
            panic!("masked at {at}: {:?} in {text:?}", &text[at..]);
        }
        self.allows(stop.0)
    }

    /// The text `text` is masked at, which must be the start of `bad`.
    fn masks_at(&mut self, text: &str, bad: &str) {
        let at = text.find(bad).expect("the bad part is in the text");
        assert_eq!(self.feed(text), Err(at), "{text:?}");
    }
}

/// The calls the parser reads from `text`, an output the grammar admitted.
fn calls_read(tools: &[Value], request: &Request<'_>, text: &str) -> Vec<(String, Value)> {
    let spec = spec_from_json(BEAM).expect("the shipped Beam spec is valid");
    let parser = parser_for(&spec, &plan(tools, request).seed).expect("Beam has a parser");
    let mut calls: Vec<(String, String)> = Vec::new();
    for event in run(parser, &[Piece::Text { text: text.into() }]) {
        match event {
            Event::ToolCallName { name, .. } => calls.push((name, String::new())),
            Event::ToolCallArgsDelta { text, .. } => {
                calls.last_mut().expect("a call is open").1.push_str(&text);
            }
            _ => {}
        }
    }
    calls
        .into_iter()
        .map(|(name, arguments)| (name, serde_json::from_str(&arguments).expect("JSON")))
        .collect()
}

const THOUGHT: &str = "<|channel|>analysis<|message|>Let me check.<|end|><|start|>assistant";

fn call(name: &str, parameters: &[(&str, &str)]) -> String {
    let body: Vec<String> = parameters
        .iter()
        .map(|(key, value)| format!("<rfl:parameter name=\"{key}\">\n{value}\n</rfl:parameter>"))
        .collect();
    format!(
        " to={name}<|channel|>analysis <|constrain|>xml<|message|>{}",
        body.join("\n")
    )
}

#[test]
fn an_auto_turn_reasons_then_calls_or_answers() {
    let called = format!(
        "{THOUGHT}{}",
        call("get_weather", &[("city", "Paris"), ("days", "3")])
    );
    assert!(Turn::auto().ends_with(&called, CALL));
    let answered = format!("{THOUGHT}<|channel|>final<|message|>It is sunny.");
    assert!(Turn::auto().ends_with(&answered, RETURN));
    // Nothing ends the turn inside the reasoning.
    let mut turn = Turn::auto();
    turn.feed("<|channel|>analysis<|message|>Let me")
        .expect("reasoning is free text");
    assert!(!turn.allows(RETURN.0) && !turn.allows(CALL.0));
}

#[test]
fn a_turn_without_tools_reasons_then_answers() {
    let plain = || Turn::new(&[], &Request::default());
    let answered =
        "<|channel|>analysis<|message|><|end|><|start|>assistant<|channel|>final<|message|>Hi.";
    assert!(plain().ends_with(answered, RETURN));
    // Free, Beam sometimes closes an empty reasoning message with a stop id,
    // which returns a turn with no text.
    let mut turn = plain();
    turn.feed("<|channel|>analysis<|message|>")
        .expect("an empty reasoning message opens");
    assert!(!turn.allows(CALL.0) && !turn.allows(RETURN.0));
    assert!(turn.allows(151_670), "<|end|> closes the reasoning");
    plain().masks_at(
        "<|channel|>analysis<|message|><|end|><|start|>assistant to=f<|channel|>",
        " to=f",
    );
}

/// A value the grammar holds to JSON through a `$ref`, an untyped `enum` or
/// `additionalProperties` reads back as that JSON, not as its text.
#[test]
fn a_json_value_reads_back_typed() {
    let ship = json!({"type": "function", "function": {"name": "ship", "parameters": {
        "type": "object",
        "properties": {
            "to": {"anyOf": [{"$ref": "#/$defs/Address"}, {"type": "null"}]},
            "speed": {"enum": [1, 2]}
        },
        "required": ["to", "speed"],
        "additionalProperties": {"type": "integer"},
        "$defs": {"Address": {"type": "object",
            "properties": {"street": {"type": "string"}}, "required": ["street"]}}
    }}});
    let request = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    let text = format!(
        "{THOUGHT}{}",
        call(
            "ship",
            &[("to", r#"{"street": "x"}"#), ("speed", "2"), ("boxes", "3")]
        )
    );
    assert!(Turn::new(std::slice::from_ref(&ship), &request).ends_with(&text, CALL));
    assert_eq!(
        calls_read(&[ship], &request, &text),
        [(
            "ship".to_string(),
            json!({"to": {"street": "x"}, "speed": 2, "boxes": 3})
        )]
    );
}

/// A value reads back as the grammar wrote it: text a branch takes bare is
/// that string though it also reads as JSON, and JSON is the value it spells.
#[test]
fn a_mixed_value_reads_back_as_written() {
    let request = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    for (schema, written, read) in [
        (json!({"enum": ["1", 2]}), "1", json!("1")),
        (json!({"enum": ["1", 2]}), "2", json!(2)),
        (json!({"enum": ["0", false]}), "0", json!("0")),
        (json!({"enum": ["0", false]}), "false", json!(false)),
        (json!({"enum": ["None", null]}), "None", json!("None")),
        (json!({"enum": ["None", null]}), "null", json!(null)),
        (
            json!({"anyOf": [{"type": "string", "enum": ["1"]},
                {"type": "integer", "minimum": 2}]}),
            "1",
            json!("1"),
        ),
        (
            json!({"anyOf": [{"type": "string", "enum": ["1"]},
                {"type": "integer", "minimum": 2}]}),
            "3",
            json!(3),
        ),
    ] {
        let pick = tool("pick", &json!({"choice": schema}), &["choice"]);
        let text = format!("{THOUGHT}{}", call("pick", &[("choice", written)]));
        assert!(
            Turn::new(std::slice::from_ref(&pick), &request).ends_with(&text, CALL),
            "{schema} {written}"
        );
        assert_eq!(
            calls_read(std::slice::from_ref(&pick), &request, &text),
            [("pick".to_string(), json!({"choice": read}))],
            "{schema} {written}"
        );
    }
}

/// A root `$ref` names the object whose properties the tags spell, so its
/// required parameter is required and reads back typed.
#[test]
fn a_root_reference_is_the_object_its_tags_spell() {
    let referenced = json!({"type": "function", "function": {"name": "f", "parameters": {
        "$ref": "#/$defs/Args",
        "$defs": {"Args": {"type": "object", "properties": {"x": {"type": "integer"}},
            "required": ["x"]}}
    }}});
    let request = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    let tools = std::slice::from_ref(&referenced);
    let empty = format!("{THOUGHT}{}", call("f", &[]));
    assert!(!Turn::new(tools, &request).ends_with(&empty, CALL));
    let text = format!("{THOUGHT}{}", call("f", &[("x", "5")]));
    assert!(Turn::new(tools, &request).ends_with(&text, CALL));
    assert_eq!(
        calls_read(tools, &request, &text),
        [("f".to_string(), json!({"x": 5}))]
    );
}

/// A value whose items refer to the root, as a tree schema does, takes the
/// objects the model writes: its JSON part is a document of its own, where `#`
/// would name the value itself.
#[test]
fn a_root_reference_inside_a_value_admits_its_objects() {
    let tree = tool(
        "plant",
        &json!({"tree": {"type": "object", "properties": {
            "name": {"type": "string"},
            "children": {"type": "array", "items": {"$ref": "#"}}}}}),
        &["tree"],
    );
    let request = Request::default();
    let written = r#"{"name": "a", "children": [{"name": "b"}]}"#;
    let text = format!("{THOUGHT}{}", call("plant", &[("tree", written)]));
    assert!(Turn::new(std::slice::from_ref(&tree), &request).ends_with(&text, CALL));
    assert_eq!(
        calls_read(std::slice::from_ref(&tree), &request, &text),
        [(
            "plant".to_string(),
            json!({"tree": {"name": "a", "children": [{"name": "b"}]}})
        )]
    );
}

/// The JSON part a split leaves without a value, an enum it emptied of its
/// strings, is left out rather than handed to the compiler, which refuses
/// it, so the value's bare literals still compile and read back.
#[test]
fn a_value_the_split_leaves_no_json_for_compiles() {
    let pick = tool(
        "pick",
        &json!({"choice": {"type": ["string", "null"], "enum": ["a", "b"]}}),
        &["choice"],
    );
    let request = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    let text = format!("{THOUGHT}{}", call("pick", &[("choice", "a")]));
    assert!(Turn::new(std::slice::from_ref(&pick), &request).ends_with(&text, CALL));
    assert_eq!(
        calls_read(std::slice::from_ref(&pick), &request, &text),
        [("pick".to_string(), json!({"choice": "a"}))]
    );
}

/// An object typed beside an "either of these fields" union keeps its type in
/// each branch, so the grammar holds it to JSON and it reads back an object.
#[test]
fn an_object_beside_a_union_reads_back_an_object() {
    let find = tool(
        "find",
        &json!({"who": {"type": "object",
            "anyOf": [{"required": ["id"]}, {"required": ["email"]}]}}),
        &["who"],
    );
    let request = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    let text = format!("{THOUGHT}{}", call("find", &[("who", r#"{"id": 5}"#)]));
    assert!(Turn::new(std::slice::from_ref(&find), &request).ends_with(&text, CALL));
    assert_eq!(
        calls_read(std::slice::from_ref(&find), &request, &text),
        [("find".to_string(), json!({"who": {"id": 5}}))]
    );
}

/// Beam writes arguments in declared order or sorted by name.
#[test]
fn parameters_come_in_declared_or_sorted_order() {
    for parameters in [
        [("path", "lru.py"), ("content", "class LRU:\n    pass")],
        [("content", "class LRU:\n    pass"), ("path", "lru.py")],
    ] {
        let text = format!("{THOUGHT}{}", call("write_file", &parameters));
        assert!(Turn::auto().ends_with(&text, CALL), "{text:?}");
        assert_eq!(
            calls_read(&tools(), &Request::default(), &text),
            [(
                "write_file".to_string(),
                json!({"path": "lru.py", "content": "class LRU:\n    pass"})
            )]
        );
    }
}

#[test]
fn values_are_held_to_their_schemas() {
    let order = format!(
        "{THOUGHT}{}",
        call(
            "create_order",
            &[
                ("user_id", "7"),
                ("items", r#"[{"sku": "a1", "qty": 2}]"#),
                ("urgent", "true"),
            ]
        )
    );
    assert!(Turn::auto().ends_with(&order, CALL));
    assert_eq!(
        calls_read(&tools(), &Request::default(), &order),
        [(
            "create_order".to_string(),
            json!({"user_id": 7, "items": [{"sku": "a1", "qty": 2}], "urgent": true})
        )]
    );
    let words = format!(
        "{THOUGHT}{}",
        call("get_weather", &[("city", "Paris"), ("days", "three")])
    );
    Turn::auto().masks_at(&words, "three");
    let unit = format!(
        "{THOUGHT}{}",
        call("get_weather", &[("city", "Paris"), ("units", "k")])
    );
    Turn::auto().masks_at(&unit, "k\n");
}

/// The malformed calls raw Mach output showed failing the harness.
#[test]
fn the_calls_beam_mangles_unconstrained_are_masked() {
    // The `content` parameter's open tag is missing.
    let untagged = format!(
        "{THOUGHT} to=write_file<|channel|>analysis <|constrain|>xml<|message|>\
         <rfl:parameter name=\"path\">\nlru.py\n</rfl:parameter>\nclass LRU:"
    );
    Turn::auto().masks_at(&untagged, "class");
    // A required parameter is omitted.
    let omitted = format!("{THOUGHT}{}", call("write_file", &[("path", "lru.py")]));
    assert!(!Turn::auto().ends_with(&omitted, CALL));
    // An object where an array is declared.
    let object = format!(
        "{THOUGHT}{}",
        call(
            "create_order",
            &[("user_id", "7"), ("items", r#"{"sku": "a1"}"#)]
        )
    );
    Turn::auto().masks_at(&object, r#"{"sku""#);
    // A header that runs the recipient into the prefix.
    let header = format!("{THOUGHT} to_terminal<|channel|>analysis");
    Turn::auto().masks_at(&header, "_terminal");
    // A parameter folded into the previous value, by either tag, with or
    // without the newline the walker reads it after.
    for folded in [
        "lru.py<rfl:parameter name=\"content\">",
        "lru.py\n<rfl:parameter name=\"content\">",
        "lru.py</rfl:parameter>",
    ] {
        let text = format!(
            "{THOUGHT} to=write_file<|channel|>analysis <|constrain|>xml<|message|>\
             <rfl:parameter name=\"path\">\n{folded}"
        );
        // The newline may still start the close, so the tag after it is what
        // is masked, at the latest by its last byte.
        let tag = text.rfind('<').expect("a tag");
        let masked = Turn::auto().feed(&text).expect_err("the tag is masked");
        assert!((tag..text.len()).contains(&masked), "{folded:?}: {masked}");
    }
}

/// As vLLM's `beam` grammar does wherever the turn may answer instead, an
/// automatic call may name a tool the request did not offer, with any
/// parameters, so a harness can tell the model it does not exist. An offered
/// name still holds its own schema, and a forced call names an offered tool.
#[test]
fn an_automatic_call_may_name_a_tool_it_was_not_offered() {
    let undeclared = format!(
        "{THOUGHT} to=run_shell<|channel|>analysis <|constrain|>xml<|message|>\
         <rfl:parameter name=\"cmd\">\nls -la\n</rfl:parameter>"
    );
    assert!(Turn::auto().ends_with(&undeclared, CALL));
    assert_eq!(
        calls_read(&tools(), &Request::default(), &undeclared),
        [("run_shell".to_string(), json!({"cmd": "ls -la"}))]
    );
    // A name that runs past an offered one is another tool.
    let longer =
        format!("{THOUGHT} to=get_weathers<|channel|>analysis <|constrain|>xml<|message|>");
    assert!(Turn::auto().ends_with(&longer, CALL));
    let offered = format!(
        "{THOUGHT}{}\n<rfl:parameter name=\"cmd\">",
        call("get_weather", &[("city", "Paris")])
    );
    Turn::auto().masks_at(&offered, "cmd");
    let required = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    Turn::new(&tools(), &required).masks_at(&undeclared, "run_shell");
}

/// The walker reads a recipient of up to 512 bytes, so an unoffered name
/// stops by 128 characters, which take at most that many: the longest one
/// runs past the longest offered name, and one that leaves the offered
/// names at its first character stops at 128 less that name's length.
#[test]
fn an_unoffered_name_stays_one_the_walker_reads() {
    let header =
        |name: &str| format!("{THOUGHT} to={name}<|channel|>analysis <|constrain|>xml<|message|>");
    // A strict prefix of an offered name is another tool too.
    assert!(Turn::auto().ends_with(&header("get_weath"), CALL));
    let longest = format!("create_order{}", "a".repeat(116));
    assert!(Turn::auto().ends_with(&header(&longest), CALL));
    assert_eq!(
        calls_read(&tools(), &Request::default(), &header(&longest)),
        [(longest.clone(), json!({}))]
    );
    for name in [longest, "a".repeat(116)] {
        let past = format!("{THOUGHT} to={name}x");
        assert_eq!(Turn::auto().feed(&past), Err(past.len() - 1), "{name}");
    }
    // Nor does it hold the U+0085 the walker ends a name at.
    let mut turn = Turn::auto();
    turn.feed(&format!("{THOUGHT} to=run"))
        .expect("an unoffered name");
    assert!(turn.allows(0xC2));
    assert_eq!(turn.0.try_consume_tokens(&[TokenId(0xC2)]), 1);
    assert!(turn.allows(0x80) && !turn.allows(0x85));
}

/// Offered names too many to exclude within the compiler's expression limit
/// leave out only the call to a tool the request did not offer: the grammar
/// still compiles and holds every offered call.
#[test]
fn many_offered_names_leave_out_only_the_unoffered_call() {
    let names: Vec<String> = (0..128usize)
        .map(|i| {
            let rest: String = (3..64usize)
                .map(|j| char::from(b'a' + ((i * 7 + j * 13 + i * j) % 26) as u8))
                .collect();
            format!("{i:03}{rest}")
        })
        .collect();
    let tools: Vec<Value> = names
        .iter()
        .map(|name| tool(name, &json!({"a": {"type": "string"}}), &["a"]))
        .collect();
    let offered = format!("{THOUGHT}{}", call(&names[5], &[("a", "x")]));
    assert!(Turn::new(&tools, &Request::default()).ends_with(&offered, CALL));
    let undeclared = format!("{THOUGHT} to=run_shell<|channel|>");
    Turn::new(&tools, &Request::default()).masks_at(&undeclared, "run_shell");
}

/// As vLLM's `beam` grammar holds a call, a tool that declares its
/// parameters takes no other unless `additionalProperties` leaves it open,
/// whose extra names may hold `<` and `>` as vLLM's do, and a tool with no
/// parameters object, or an empty one, takes none.
#[test]
fn a_call_takes_only_the_declared_parameters() {
    let invented = format!(
        "{THOUGHT}{}\n<rfl:parameter name=\"query\">",
        call("get_weather", &[("city", "Paris")])
    );
    Turn::auto().masks_at(&invented, "query");

    let open = json!({"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"], "additionalProperties": true}}});
    let extra = format!(
        "{THOUGHT}{}",
        call(
            "get_weather",
            &[("city", "Paris"), ("query", "x"), ("<b>", "y")]
        )
    );
    let tools = std::slice::from_ref(&open);
    assert!(Turn::new(tools, &Request::default()).ends_with(&extra, CALL));
    // An extra name holds no `|`, so it spells no call close.
    let piped = format!(
        "{THOUGHT}{}\n<rfl:parameter name=\"a|b",
        call("get_weather", &[("city", "Paris")])
    );
    let pipe = piped.rfind('|').expect("the pipe");
    assert_eq!(
        Turn::new(tools, &Request::default()).feed(&piped),
        Err(pipe)
    );
    // Nor does one that runs past a declared name holding most of a close.
    let near = json!({"type": "function", "function": {"name": "probe",
        "parameters": {"type": "object", "properties": {"x<|call|": {"type": "string"}},
            "additionalProperties": true}}});
    let mut turn = Turn::new(std::slice::from_ref(&near), &Request::default());
    turn.feed(&format!(
        "{THOUGHT}{}<rfl:parameter name=\"x<|call|",
        call("probe", &[])
    ))
    .expect("the declared name is spelled");
    assert!(turn.allows(u32::from(b'"')));
    assert!(!turn.allows(u32::from(b'>')));

    for bare in [
        json!({"type": "function", "function": {"name": "now"}}),
        json!({"type": "function", "function": {"name": "now", "parameters": {}}}),
    ] {
        let tools = std::slice::from_ref(&bare);
        let none = format!("{THOUGHT}{}", call("now", &[]));
        assert!(Turn::new(tools, &Request::default()).ends_with(&none, CALL));
        let one = format!("{THOUGHT}{}", call("now", &[("tz", "UTC")]));
        Turn::new(tools, &Request::default()).masks_at(&one, "<rfl:parameter");
    }
}

/// Whether a root is closed reads it as the request declared it, so a root
/// with a keyword vLLM does not close under stays open when relaxed
/// planning drops that keyword first.
#[test]
fn a_relaxed_plan_closes_the_roots_a_strict_one_does() {
    let dependent = json!({"type": "function", "function": {"name": "get_weather",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
            "dependentRequired": {"city": []}}}});
    let tools = std::slice::from_ref(&dependent);
    let extra = format!("{THOUGHT}{}", call("get_weather", &[("query", "x")]));
    for options in [
        holding_schemas(PlanOptions::strict()),
        holding_schemas(PlanOptions::relaxed()),
    ] {
        let planned = plan_with(tools, &Request::default(), &options);
        assert!(Turn::of(&planned).ends_with(&extra, CALL), "{options:?}");
    }
}

/// The open-tools re-plan after an engine failure has nothing to open in a
/// tool with no parameters, so it reports nothing and keeps the tool to
/// none rather than opening it to any.
#[test]
fn an_engine_retry_keeps_a_tool_without_parameters_closed() {
    let tools = [
        weather(),
        json!({"type": "function", "function": {"name": "now"}}),
    ];
    let required = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    let planned = plan_with(
        &tools,
        &required,
        &holding_schemas(PlanOptions::relaxed().with_open_tools()),
    );
    assert!(
        planned.relaxed.iter().all(|relaxed| relaxed.tool != "now"),
        "{:?}",
        planned.relaxed
    );
    let one = format!("{THOUGHT}{}", call("now", &[("tz", "UTC")]));
    Turn::of(&planned).masks_at(&one, "<rfl:parameter");
}

/// The open-tools re-plan types only the names an open grammar can declare,
/// so a tool keeps taking the others it declared as extra names, and one
/// that declares only such names opens rather than keep its schema. A name
/// an extra name cannot spell either leaves the root closed, as does a
/// request's own `additionalProperties: false`.
#[test]
fn an_engine_retry_keeps_every_declared_name() {
    let required = Request {
        choice: ToolChoice::Required,
        ..Request::default()
    };
    let options = holding_schemas(PlanOptions::relaxed().with_open_tools());
    let arrow = json!({"type": "function", "function": {"name": "route", "parameters":
        {"type": "object", "properties": {"a->b": {"type": "string"},
            "city": {"type": "string"}}}}});
    let planned = plan_with(std::slice::from_ref(&arrow), &required, &options);
    let both = format!(
        "{THOUGHT}{}",
        call("route", &[("city", "Paris"), ("a->b", "x")])
    );
    assert!(Turn::of(&planned).ends_with(&both, CALL));

    let slash = json!({"type": "function", "function": {"name": "path", "parameters":
        {"type": "object", "properties": {"x\\y": {"type": "string"}}}}});
    let planned = plan_with(std::slice::from_ref(&slash), &required, &options);
    assert!(
        planned.relaxed.iter().any(|relaxed| relaxed.tool == "path"),
        "{:?}",
        planned.relaxed
    );
    let one = format!("{THOUGHT}{}", call("path", &[("x\\y", "x")]));
    assert!(Turn::of(&planned).ends_with(&one, CALL));

    // A declared name no extra name spells is no reason to open the root,
    // and a root the request closed stays closed.
    let invented = format!(
        "{THOUGHT}{}\n<rfl:parameter name=\"query\">",
        call("route", &[("city", "Paris")])
    );
    for (name, closed) in [("a|>", None), ("a->b", Some(false))] {
        let mut parameters = json!({"type": "object", "properties": {
            name: {"type": "string"}, "city": {"type": "string"},
            "days": {"type": "integer"}}});
        if let Some(closed) = closed {
            parameters["additionalProperties"] = json!(closed);
        }
        let route = json!({"type": "function", "function": {"name": "route",
            "parameters": parameters}});
        let planned = plan_with(std::slice::from_ref(&route), &required, &options);
        Turn::of(&planned).masks_at(&invented, "query");
    }
}

/// The template lists the declared tools under `none` too, so the grammar
/// keeps the turn from calling one.
#[test]
fn tool_choice_none_answers() {
    let request = Request {
        choice: ToolChoice::None,
        ..Request::default()
    };
    let answered = format!("{THOUGHT}<|channel|>final<|message|>Sunny.");
    assert!(Turn::new(&tools(), &request).ends_with(&answered, RETURN));
    let called = format!("{THOUGHT}{}", call("get_weather", &[("city", "Paris")]));
    Turn::new(&tools(), &request).masks_at(&called, " to=");
}

#[test]
fn parallel_calls_follow_a_message_close() {
    let first = call("get_weather", &[("city", "Paris")]);
    let second = call("get_weather", &[("city", "Rome"), ("units", "c")]);
    let both = format!("{THOUGHT}{first}<|end|><|start|>assistant{second}");
    assert!(Turn::auto().ends_with(&both, CALL));
    assert_eq!(
        calls_read(&tools(), &Request::default(), &both),
        [
            ("get_weather".to_string(), json!({"city": "Paris"})),
            (
                "get_weather".to_string(),
                json!({"city": "Rome", "units": "c"})
            ),
        ]
    );
    let serial = Request {
        parallel: false,
        ..Request::default()
    };
    assert_eq!(
        Turn::new(&tools(), &serial).feed(&both),
        Err(THOUGHT.len() + first.len())
    );
}

#[test]
fn a_forced_call_has_no_answer() {
    for choice in [
        ToolChoice::Required,
        ToolChoice::Named("get_weather".to_string()),
    ] {
        let request = Request {
            choice: choice.clone(),
            ..Request::default()
        };
        let answered = format!("{THOUGHT}<|channel|>final<|message|>Sunny.");
        Turn::new(&tools(), &request).masks_at(&answered, "<|channel|>final");
        let called = format!("{THOUGHT}{}", call("get_weather", &[("city", "Paris")]));
        assert!(
            Turn::new(&tools(), &request).ends_with(&called, CALL),
            "{choice:?}"
        );
    }
    let named = Request {
        choice: ToolChoice::Named("get_weather".to_string()),
        ..Request::default()
    };
    let other = format!(
        "{THOUGHT}{}",
        call("write_file", &[("path", "a"), ("content", "b")])
    );
    Turn::new(&tools(), &named).masks_at(&other, "write_file");
}

#[test]
fn a_response_format_is_the_final_message() {
    let schema =
        r#"{"type":"object","properties":{"answer":{"type":"string"}},"required":["answer"]}"#;
    let request = Request {
        schema: Some(schema),
        ..Request::default()
    };
    let answered = format!("{THOUGHT}<|channel|>final<|message|>{{\"answer\": \"42\"}}");
    assert!(Turn::new(&[], &request).ends_with(&answered, RETURN));
    let prose = format!("{THOUGHT}<|channel|>final<|message|>The answer is 42.");
    Turn::new(&[], &request).masks_at(&prose, "The");
    // Beside tools under `auto`, strict or not, the turn either calls or
    // answers in JSON.
    let called = format!("{THOUGHT}{}", call("get_weather", &[("city", "Paris")]));
    let mut strict = weather();
    strict["function"]["strict"] = json!(true);
    for offered in [vec![strict], tools()] {
        assert!(Turn::new(&offered, &request).ends_with(&called, CALL));
        assert!(Turn::new(&offered, &request).ends_with(&answered, RETURN));
    }
}

/// The template opens every assistant turn with an analysis message. With
/// reasoning off it may be left out; on, it may not.
#[test]
fn the_reasoning_message_is_required_only_while_reasoning_is_on() {
    // `<|channel|>` also starts the analysis header.
    let answered = "<|channel|>final<|message|>Hi.";
    Turn::auto().masks_at(answered, "final");
    let off = Request {
        reasoning: ReasoningIntent::Off,
        ..Request::default()
    };
    assert!(Turn::new(&tools(), &off).ends_with(answered, RETURN));
    let thought = format!("{THOUGHT}<|channel|>final<|message|>Hi.");
    assert!(Turn::new(&tools(), &off).ends_with(&thought, RETURN));
}

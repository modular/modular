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
// The Jinja excerpts in this file (QUADRATIC_TOOL_RESULT_BLOCK,
// SORTED_ID_TOOL_RESULT_BLOCK and IN_ORDER_TOOL_RESULT_BLOCK) are copied from
// GLM-5.3's chat_template.jinja
// and are distributed under the GLM-5.3 License:
//
// Copyright (c) 2026 Z.AI
//
// Permission is hereby granted, free of charge, to any person or entity (the
// "Licensee") obtaining a copy of this software — including the model weights,
// parameters, configuration files, inference and training code, and associated
// documentation (collectively, the "Software") — to deal in the Software
// without restriction, including without limitation the rights to use, copy,
// modify, merge, publish, distribute, sublicense, and/or sell copies of the
// Software; to run, deploy, fine-tune, or otherwise modify the Software and
// create derivative works from it; and to permit persons to whom the Software
// is furnished to do so, subject to the following conditions:
//
// 1. The above copyright notice and this permission notice shall be included
// in all copies or substantial portions of the Software. The Licensee's use of
// the Software must comply with applicable laws and regulations.
//
// 2. "Model as a Service" means giving a third party access to language model
// inference or fine-tuning (e.g., via API) in a manner that allows such third
// party to exercise meaningful control over the inputs, parameters, or
// training data. This does not include (a) end-user products with model
// capabilities solely embedded within specific features or harnesses, or (b)
// mere relaying of requests to models hosted by others.
// If the Licensee or any of its affiliates operates a Model as a Service
// business, and the aggregate revenue of the Licensee and its affiliates
// exceeds 10 billion US dollars (or the equivalent in other currencies) in
// total over any consecutive 12 months, the Licensee must pass Z.AI's security
// review before using the Software or its derivative works for any commercial
// purpose. The scope and method of the security review shall be reasonably
// determined by Z.AI.
//
// 3. THE SOFTWARE AND ANY OUTPUT AND RESULTS THEREFROM ARE PROVIDED ON AN "AS
// IS" BASIS, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT
// NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR
// PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL Z.AI OR ITS AFFILIATES OR
// COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
// WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR
// IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
//
// For any questions regarding this license, please contact glmlicense@z.ai.
//! Linear-time rendering of tool results for the GLM-5.3 chat template.
//!
//! GLM-5.3's template renders a run of `tool` messages in the order of the
//! preceding assistant turn's `tool_calls` when every result id is present,
//! unique, and matches a call. The checkpoint's original template decides this
//! with nested loops of Jinja macros, which costs O(n^2) in the number of tool
//! calls in one turn: through minijinja, 1,000 calls take about 3 s to render
//! and 2,000 about 12 s. The current upstream revision swapped those loops for
//! a sorted-id pass with the same semantics, so both forms are recognized here.
//!
//! [`linearize_tool_results`] replaces either block with the template's own
//! in-order fallback loop, and [`order_tool_results`] reorders the messages
//! beforehand, applying the same rules in O(n). The two together render the same
//! prompt as the unmodified template, old or new. Mirrors MAX's Python
//! `max.pipelines.architectures.glm5_1_modulev3.chat_template`.

use std::collections::HashMap;

use crate::{chat_message, universal};

/// The fields of a chat message GLM-5.3's tool-result ordering reads, so the
/// glm5 and Universal encoders' message types share one implementation.
pub(crate) trait ToolTurn {
    fn role(&self) -> &str;
    /// The id a `tool` message answers.
    fn tool_call_id(&self) -> Option<&str>;
    /// The ids of this turn's tool calls, or `None` when it carries none.
    fn call_ids(&self) -> Option<impl ExactSizeIterator<Item = Option<&str>>>;
}

impl ToolTurn for chat_message::Message {
    fn role(&self) -> &str {
        &self.role
    }

    fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }

    fn call_ids(&self) -> Option<impl ExactSizeIterator<Item = Option<&str>>> {
        let calls = self.tool_calls.as_deref()?;
        Some(calls.iter().map(|call| call.id.as_deref()))
    }
}

impl ToolTurn for universal::Message {
    fn role(&self) -> &str {
        &self.role
    }

    fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }

    fn call_ids(&self) -> Option<impl ExactSizeIterator<Item = Option<&str>>> {
        let calls = self.tool_calls.as_deref()?;
        Some(calls.iter().map(|call| call.id.as_deref()))
    }
}

/// The structured-content cases carry raw JSON, which the borrowed API never produces
/// but the template handles; this lets [`order_tool_results`] order them too.
#[cfg(test)]
impl ToolTurn for serde_json::Value {
    fn role(&self) -> &str {
        self.get("role")
            .and_then(serde_json::Value::as_str)
            .unwrap_or_default()
    }

    fn tool_call_id(&self) -> Option<&str> {
        self.get("tool_call_id").and_then(serde_json::Value::as_str)
    }

    fn call_ids(&self) -> Option<impl ExactSizeIterator<Item = Option<&str>>> {
        let calls = self.get("tool_calls")?.as_array()?;
        Some(
            calls
                .iter()
                .map(|call| call.get("id").and_then(serde_json::Value::as_str)),
        )
    }
}

/// Verbatim from GLM-5.3's chat_template.jinja as earlier revisions shipped
/// it. Matched exactly, so a template that differs here in any way is left
/// alone. Kept because quants and older checkpoints still carry this form.
const QUADRATIC_TOOL_RESULT_BLOCK: &str = r#"    {%- set ns_chk = namespace(can_sort=true) -%}
    {%- if not ns_a.tool_calls -%}
        {%- set ns_chk.can_sort = false -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {%- if not ns_chk.can_sort -%}{%- break -%}{%- endif -%}
            {%- set m = messages[k] -%}
            {%- if is_list_of_outputs(m) -%}
                {%- for entry in m.content -%}
                    {%- if not ns_chk.can_sort -%}{%- break -%}{%- endif -%}
                    {%- set eid = id_of(entry) -%}
                    {%- if not eid -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- elif has_dup_tool_result_id(block_start, ns_blk.end, eid) -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- elif not tc_id_exists(ns_a.tool_calls, eid) -%}
                        {%- set ns_chk.can_sort = false -%}
                    {%- endif -%}
                {%- endfor -%}
            {%- else -%}
                {%- set tk_id = id_of(m) -%}
                {%- if not tk_id -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- elif has_dup_tool_result_id(block_start, ns_blk.end, tk_id) -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- elif not tc_id_exists(ns_a.tool_calls, tk_id) -%}
                    {%- set ns_chk.can_sort = false -%}
                {%- endif -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for i in range(ns_a.tool_calls | length) -%}
            {%- if not ns_chk.can_sort -%}{%- break -%}{%- endif -%}
            {%- set tc_id = id_of(ns_a.tool_calls[i]) -%}
            {%- if not tc_id -%}
                {%- set ns_chk.can_sort = false -%}
            {%- endif -%}
            {%- for j in range(i + 1, ns_a.tool_calls | length) -%}
                {%- if id_of(ns_a.tool_calls[j]) == tc_id -%}
                    {%- set ns_chk.can_sort = false -%}
                    {%- break -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
    {%- endif -%}
    {%- if ns_chk.can_sort -%}
        {%- for tc in ns_a.tool_calls -%}
            {%- set tc_id = id_of(tc) -%}
            {%- for k in range(block_start, ns_blk.end + 1) -%}
                {%- set m = messages[k] -%}
                {%- if is_list_of_outputs(m) -%}
                    {%- for entry in m.content -%}
                        {%- set eid = id_of(entry) -%}
                        {%- if eid == tc_id -%}
                            {%- if entry.output is iterable and entry.output is not string and entry.output is not mapping and entry.output and entry.output.0.type == "tool_reference" -%}
                                {{- tool_references_to_response(entry.output) -}}
                            {%- else -%}
                                {{- tool_response(visible_text(entry.output)) -}}
                            {%- endif -%}
                        {%- endif -%}
                    {%- endfor -%}
                {%- else -%}
                    {%- set tk_id = id_of(m) -%}
                    {%- if tk_id == tc_id -%}
                        {{- render_tool_response(m) -}}
                    {%- endif -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endfor -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {{- render_tool_response(messages[k]) -}}
        {%- endfor -%}
    {%- endif -%}"#;

/// Verbatim from the current GLM-5.3 chat_template.jinja: the same ordering
/// decision as [`QUADRATIC_TOOL_RESULT_BLOCK`], with the loop nest swapped for a
/// sorted-id pass. Matched exactly, so a template that differs here in any way
/// is left alone.
const SORTED_ID_TOOL_RESULT_BLOCK: &str = r#"    {%- set ns_chk = namespace(can_sort=true, res=[], mk=[], ek=[], tcs=[]) -%}
    {%- for k in range(block_start, ns_blk.end + 1) -%}
        {%- set m = messages[k] -%}
        {%- if is_list_of_outputs(m) -%}
            {%- for entry in m.content -%}
                {%- set ns_chk.res = ns_chk.res + [id_of(entry)] -%}
                {%- set ns_chk.mk = ns_chk.mk + [k] -%}
                {%- set ns_chk.ek = ns_chk.ek + [loop.index0] -%}
            {%- endfor -%}
        {%- else -%}
            {%- set ns_chk.res = ns_chk.res + [id_of(m)] -%}
            {%- set ns_chk.mk = ns_chk.mk + [k] -%}
            {%- set ns_chk.ek = ns_chk.ek + [-1] -%}
        {%- endif -%}
    {%- endfor -%}
    {%- if not ns_a.tool_calls -%}
        {%- set ns_chk.can_sort = false -%}
    {%- else -%}
        {%- for tc in ns_a.tool_calls -%}
            {%- set ns_chk.tcs = ns_chk.tcs + [id_of(tc)] -%}
        {%- endfor -%}
        {%- if '' in ns_chk.res or '' in ns_chk.tcs -%}
            {%- set ns_chk.can_sort = false -%}
        {%- elif ns_chk.res | unique(case_sensitive=true) | list | length != ns_chk.res | length -%}
            {%- set ns_chk.can_sort = false -%}
        {%- elif ns_chk.tcs | unique(case_sensitive=true) | list | length != ns_chk.tcs | length -%}
            {%- set ns_chk.can_sort = false -%}
        {%- else -%}
            {%- for eid in ns_chk.res -%}
                {%- if eid not in ns_chk.tcs -%}
                    {%- set ns_chk.can_sort = false -%}
                    {%- break -%}
                {%- endif -%}
            {%- endfor -%}
        {%- endif -%}
    {%- endif -%}
    {%- if ns_chk.can_sort -%}
        {%- set ns_ord = namespace(res=[], tcs=[], j=0, pairs=[]) -%}
        {%- for eid in ns_chk.res -%}
            {%- set ns_ord.res = ns_ord.res + [{'id': eid, 'p': loop.index0}] -%}
        {%- endfor -%}
        {%- for tc_id in ns_chk.tcs -%}
            {%- set ns_ord.tcs = ns_ord.tcs + [{'id': tc_id, 'i': loop.index0}] -%}
        {%- endfor -%}
        {%- set ns_ord.res = ns_ord.res | sort(attribute='id', case_sensitive=true) -%}
        {%- for tc in ns_ord.tcs | sort(attribute='id', case_sensitive=true) -%}
            {%- if ns_ord.j < ns_ord.res | length and ns_ord.res[ns_ord.j].id == tc.id -%}
                {%- set ns_ord.pairs = ns_ord.pairs + [{'i': tc.i, 'p': ns_ord.res[ns_ord.j].p}] -%}
                {%- set ns_ord.j = ns_ord.j + 1 -%}
            {%- endif -%}
        {%- endfor -%}
        {%- for pair in ns_ord.pairs | sort(attribute='i') -%}
            {%- set m = messages[ns_chk.mk[pair.p]] -%}
            {%- if ns_chk.ek[pair.p] >= 0 -%}
                {%- set entry = m.content[ns_chk.ek[pair.p]] -%}
                {%- if entry.output is iterable and entry.output is not string and entry.output is not mapping and entry.output and entry.output.0.type == "tool_reference" -%}
                    {{- tool_references_to_response(entry.output) -}}
                {%- else -%}
                    {{- tool_response(visible_text(entry.output)) -}}
                {%- endif -%}
            {%- else -%}
                {{- render_tool_response(m) -}}
            {%- endif -%}
        {%- endfor -%}
    {%- else -%}
        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {{- render_tool_response(messages[k]) -}}
        {%- endfor -%}
    {%- endif -%}"#;

/// The template's own fallback branch: render the block's results in order.
const IN_ORDER_TOOL_RESULT_BLOCK: &str = r#"        {%- for k in range(block_start, ns_blk.end + 1) -%}
            {{- render_tool_response(messages[k]) -}}
        {%- endfor -%}"#;

/// Replaces GLM-5.3's tool-result ordering with an in-order loop, so callers must render
/// through [`order_tool_results`]; an already linearized template is returned unchanged.
pub(crate) fn linearize_tool_results(template: &str) -> Option<String> {
    let [quadratic, sorted_id] = [QUADRATIC_TOOL_RESULT_BLOCK, SORTED_ID_TOOL_RESULT_BLOCK];
    // Each block carries the in-order loop as its fallback branch, so a
    // template holding one shows it once; more means a passage MAX never writes.
    let block = match (
        template.matches(quadratic).count(),
        template.matches(sorted_id).count(),
        template.matches(IN_ORDER_TOOL_RESULT_BLOCK).count(),
    ) {
        (1, 0, 1) => quadratic,
        (0, 1, 1) => sorted_id,
        (0, 0, 1) if !has_ordering_decision(template) => {
            return Some(template.to_owned());
        }
        _ => return None,
    };
    Some(template.replacen(block, IN_ORDER_TOOL_RESULT_BLOCK, 1))
}

/// Whether GLM's ordering decision survives in the template — its namespaces
/// or its flag, edited or not — so the template still orders results itself.
fn has_ordering_decision(template: &str) -> bool {
    ["ns_chk", "ns_ord", "can_sort"]
        .iter()
        .any(|m| template.contains(m))
}

/// The pre-change chat_template.jinja, reconstructed from the current one:
/// identical except for the tool-result block. Tests use it to hold the
/// ordering support for the older checkpoints and quants that still ship it.
#[cfg(test)]
pub(crate) fn legacy_template(current: &str) -> String {
    assert_eq!(current.matches(SORTED_ID_TOOL_RESULT_BLOCK).count(), 1);
    current.replacen(SORTED_ID_TOOL_RESULT_BLOCK, QUADRATIC_TOOL_RESULT_BLOCK, 1)
}

/// The template's `id_of`: a falsy id is no id.
fn non_empty(id: Option<&str>) -> Option<&str> {
    id.filter(|id| !id.is_empty())
}

/// Orders one run of tool results by the calls they answer, or `None` where the
/// template keeps the received order: a result or call without an id, a
/// duplicated id, or a result whose id matches no call.
fn sorted_block<'a, 'c, M: ToolTurn>(
    results: &'a [M],
    calls: impl ExactSizeIterator<Item = Option<&'c str>>,
) -> Option<Vec<&'a M>> {
    let mut position = HashMap::with_capacity(calls.len());
    let mut slots = vec![None; calls.len()];
    for (index, id) in calls.enumerate() {
        let id = non_empty(id)?;
        if position.insert(id, index).is_some() {
            return None;
        }
    }
    for result in results {
        let id = non_empty(result.tool_call_id())?;
        // A second result for one call is a duplicated id.
        if slots[*position.get(id)?].replace(result).is_some() {
            return None;
        }
    }
    Some(slots.into_iter().flatten().collect())
}

/// Applies GLM-5.3's tool-result ordering in O(n).
///
/// Each maximal run of `tool` messages that directly follows an assistant turn
/// with `tool_calls` is sorted into the order of those calls, under the same
/// conditions as the template (see [`sorted_block`]). Every other message keeps
/// its position. Returns `None` when no run moves, so the caller can render the
/// messages as given.
pub(crate) fn order_tool_results<M: ToolTurn>(messages: &[M]) -> Option<Vec<&M>> {
    let mut ordered: Option<Vec<&M>> = None;
    let mut i = 0;
    while i < messages.len() {
        if messages[i].role() != "tool" {
            if let Some(out) = ordered.as_mut() {
                out.push(&messages[i]);
            }
            i += 1;
            continue;
        }
        let end = i + messages[i..]
            .iter()
            .take_while(|m| m.role() == "tool")
            .count();
        let block = &messages[i..end];
        let sorted = i
            .checked_sub(1)
            .map(|p| &messages[p])
            .filter(|p| p.role() == "assistant")
            .and_then(|p| p.call_ids())
            .filter(|calls| calls.len() != 0)
            .and_then(|calls| sorted_block(block, calls))
            .filter(|sorted| sorted.iter().zip(block).any(|(a, b)| !std::ptr::eq(*a, b)));
        match (sorted, ordered.as_mut()) {
            (Some(sorted), Some(out)) => out.extend(sorted),
            (Some(sorted), None) => {
                let mut out: Vec<&M> = messages[..i].iter().collect();
                out.extend(sorted);
                ordered = Some(out);
            }
            (None, Some(out)) => out.extend(block),
            (None, None) => {}
        }
        i = end;
    }
    ordered
}

/// GLM-5.3's tool-result ordering cases as chat-message JSON, so each encoder's
/// tests can deserialize them into its own message type.
#[cfg(test)]
pub(crate) fn tool_result_cases() -> Vec<(&'static str, Vec<serde_json::Value>)> {
    use serde_json::{Value, json};

    fn user(text: &str) -> Value {
        json!({"role": "user", "content": text})
    }
    fn assistant(ids: &[Option<&str>]) -> Value {
        let calls: Vec<Value> = ids
            .iter()
            .map(|id| {
                let mut call = json!({"type": "function",
                    "function": {"name": "read", "arguments": {"path": "read.py"}}});
                if let Some(id) = id {
                    call["id"] = json!(id);
                }
                call
            })
            .collect();
        json!({"role": "assistant", "content": "Let me look.",
               "reasoning_content": "thinking", "tool_calls": calls})
    }
    fn result(id: Option<&str>) -> Value {
        let mut m = json!({"role": "tool", "content": format!("result of {id:?}")});
        if let Some(id) = id {
            m["tool_call_id"] = json!(id);
        }
        m
    }
    fn turn(calls: &[Option<&str>], results: &[Option<&str>]) -> Vec<Value> {
        let mut m = vec![user("Fix the bug."), assistant(calls)];
        m.extend(results.iter().map(|id| result(*id)));
        m
    }
    let (a, b, c, d, e, f) = (
        Some("a"),
        Some("b"),
        Some("c"),
        Some("d"),
        Some("e"),
        Some("f"),
    );
    vec![
        ("in_order", turn(&[a, b, c], &[a, b, c])),
        ("reversed", turn(&[a, b, c], &[c, b, a])),
        ("shuffled", turn(&[a, b, c, d, e], &[d, a, e, c, b])),
        ("subset_of_calls", turn(&[a, b, c, d], &[d, b])),
        ("duplicate_result_id", turn(&[a, b, c], &[c, a, c])),
        ("result_without_id", turn(&[a, b, c], &[c, None, a])),
        ("result_id_matches_no_call", turn(&[a, b], &[b, Some("z")])),
        ("call_without_id", turn(&[a, None, c], &[c, a])),
        ("empty_call_id", turn(&[a, Some(""), c], &[c, a])),
        ("duplicate_call_id", turn(&[a, b, a], &[a, b])),
        ("results_after_user", vec![user("hi"), result(b), result(a)]),
        ("results_after_user_with_calls", {
            let mut m = vec![user("hi"), result(b), result(a)];
            m[0]["tool_calls"] = assistant(&[a, b])["tool_calls"].clone();
            m
        }),
        ("results_first", vec![result(b), result(a), user("hi")]),
        (
            "assistant_without_calls",
            vec![
                user("hi"),
                json!({"role": "assistant", "content": "Done."}),
                result(b),
                result(a),
            ],
        ),
        ("assistant_with_empty_calls", {
            let mut m = turn(&[], &[b, a]);
            m[1]["tool_calls"] = json!([]);
            m
        }),
        ("multi_turn", {
            let mut m = vec![json!({"role": "system", "content": "Be careful."})];
            m.extend(turn(&[a, b], &[b, a]));
            m.push(assistant(&[c, d]));
            m.extend([result(d), result(c)]);
            m.extend(turn(&[e, f], &[f, f]));
            m.push(user("Now run the tests."));
            m
        }),
        // Call ids whose sorted order differs from their call order, so an
        // ordering that sorted them lexicographically would diverge; and a
        // subset whose missing ids sit before and between the matches.
        ("non_lexicographic_call_order", turn(&[c, a], &[a, c])),
        ("subset_skipping_ids", turn(&[d, b, c, a], &[c, a])),
        // Ids that differ only by case are distinct under the template's
        // case-sensitive `unique` and `sort`.
        ("case_distinct_ids", turn(&[a, Some("A")], &[Some("A"), a])),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn template_with(blocks: &[&str]) -> String {
        format!("head\n{}\ntail", blocks.join("\n"))
    }

    #[test]
    fn each_template_generation_is_linearized() {
        for block in [QUADRATIC_TOOL_RESULT_BLOCK, SORTED_ID_TOOL_RESULT_BLOCK] {
            assert!(linearize_tool_results(&template_with(&[block])).is_some());
        }
    }

    #[test]
    fn a_block_repeated_is_refused() {
        let twice = template_with(&[QUADRATIC_TOOL_RESULT_BLOCK, QUADRATIC_TOOL_RESULT_BLOCK]);
        assert!(linearize_tool_results(&twice).is_none());
    }

    #[test]
    fn both_generations_together_are_refused() {
        let both = template_with(&[QUADRATIC_TOOL_RESULT_BLOCK, SORTED_ID_TOOL_RESULT_BLOCK]);
        assert!(linearize_tool_results(&both).is_none());
    }

    #[test]
    fn an_edited_block_is_refused() {
        let edited = SORTED_ID_TOOL_RESULT_BLOCK.replace("ns_chk.can_sort = false", "x");
        assert!(linearize_tool_results(&template_with(&[&edited])).is_none());
        assert!(linearize_tool_results("{{ messages }}").is_none());
    }

    #[test]
    fn the_legacy_template_still_linearizes() {
        let legacy = legacy_template(crate::testing::vendored_template(
            &tokenizer_core::families::glm5::GLM5,
            "glm-5.3",
        ));
        assert!(linearize_tool_results(&legacy).is_some());
    }

    #[test]
    fn an_already_linear_template_is_accepted_unchanged() {
        let linear = linearize_tool_results(&template_with(&[SORTED_ID_TOOL_RESULT_BLOCK]))
            .expect("the checkpoint template linearizes");
        assert_eq!(linearize_tool_results(&linear), Some(linear.clone()));
    }

    /// A template already carrying the in-order loop beside one of the
    /// original blocks, or twice over, is refused rather than patched.
    #[test]
    fn a_template_already_holding_the_in_order_loop_is_not_patched_again() {
        for blocks in [
            [IN_ORDER_TOOL_RESULT_BLOCK, SORTED_ID_TOOL_RESULT_BLOCK],
            [IN_ORDER_TOOL_RESULT_BLOCK, IN_ORDER_TOOL_RESULT_BLOCK],
        ] {
            assert!(linearize_tool_results(&template_with(&blocks)).is_none());
        }
    }
}

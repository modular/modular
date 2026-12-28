# Qwen tokenizer parity

Parity target and added-token decision for Qwen 3.5 / 3.6 / 3.8. Referenced from
`universal.rs`'s `class_split_regex` and `qwen38_flash_goldens.rs`.

## Parity target: the shipped regex, not the declared class

Qwen 3.5+ ships a `tokenizer.json` whose pre-tokenizer regex keeps combining
marks on their letter (`[\p{L}\p{M}]+`) while declaring
`tokenizer_class: Qwen2Tokenizer`, whose own regex (`\p{L}+`) splits them off.

- #96881 rebuilt the pre-tokenizer from the declared class. Right for Qwen2,
  Qwen2.5 and Qwen3; wrong for `Qwen/Qwen3.8-27B` and
  `RadixArk/Qwen3.8-27B-NVFP4`, whose `model_type` (`qwen3_5`) registers
  `Qwen3_5Tokenizer`. AutoTokenizer loads `tokenizer.json` verbatim there, so
  the rebuild over-split combining marks and failed the HF parity corpus.
- #97651 dropped `Qwen2Tokenizer` from `class_split_regex`'s allow-list, a
  no-op for genuine Qwen2Tokenizer checkpoints.

AutoTokenizer is the parity target: it is what MAX, vLLM and evals run.

Caveat: the oracle pins `transformers>=5.0.0,<5.3.0` (`testdata/README.md`),
where the mismatch resolves to `TokenizersBackend` (verbatim `tokenizer.json`).
From 5.3 the *hub* class wins and `Qwen2Tokenizer.__init__` does run, so MAX
Serve's pin (`>=5.12.0,<5.13.0`) disagrees with this crate on combining-mark
text for the 3.8 checkpoints. Re-verify against that range before trusting a
parity claim past 5.3, and do not "fix" the allow-list without reading this.

## The one rule we relax: a system turn's position

`AutoTokenizer` is the parity target everywhere except one rule. All three
templates refuse a `system` turn that is not the first message:

```jinja
{%- if message.role == "system" %}
    {%- if not loop.first %}
        {{- raise_exception('System message must be at the beginning.') }}
```

The Chat Completions schema does not pin `system` to index 0, and clients send a
system turn mid-conversation to scope an instruction from that point on.
OpenRouter's provider suite does exactly that, and its `multi-system-prompt`
case is what surfaced this. Keeping the guard means answering 400 to a request
every other OpenAI-compatible surface accepts, so
`qwen35::relax_system_position` rewrites that hunk at template-compile time and
the turn renders where the caller put it. Rendering in place rather than
hoisting into the leading block is the point: a mid-conversation instruction is
scoped from its turn forward, and moving it to the head widens that scope to
turns it was never meant to govern.

The vendored `.jinja` test files stay byte-identical to the checkpoints, so
`tokenizer_core`'s `every_built_in_template_hash_names_a_vendored_template` and
`hf_differential`'s `vendored_qwen_chat_templates_match_their_checkpoints` still
catch an upstream change. The substitution executes only where the pristine
template raised, so no accepted conversation can move, and the edge goldens
confirm it empirically: they encode through the relaxed template and compare
against `ref_ids` the oracle derived from the pristine one. Two more tests keep
the divergence deliberate and one-directional:

- `hf_differential`'s `check_chat` pins the *reference* to still refusing. The
  day Qwen drops the guard, that comparison diverges and the patch can go.
- The `relaxed_system_not_first_refused_by_reference_only` golden carries
  `expect_local_render`, the marker the `mmgap_` cases use: excluded from the
  "refused here too" sweeps, asserted to render by its own test.

The relaxation reaches a request only on the fast path. A consumer that builds
with `BuildMode::ForceUniversal` renders the checkpoint's template through
`Universal` instead and still answers 400: that is mammoth's default when
`ORCHESTRATOR_TOKENIZER_CONFIG` sets no mode (`tokenizer/config.go`'s
`Options`), and the Rust orchestrator's default for an empty
`--tokenizer-config` mode. A deployment that needs the relaxation sets
`{"mode":"optimized"}`, which requires the fast path, or `{"mode":"auto"}`,
which takes it when the checkpoint's tables are available.

A `developer` or `function` role is *not* handled here, and should not be
handled at a frontend either. Qwen's template refuses both
(`Unexpected message role.`), but Kimi K2/K2.5 and DeepSeek V3 accept
`developer` natively and encode the role name into the prompt as text
(`kimi_k2.rs:160`), so a frontend that rewrites `developer` to `system` silently
changes their prompts and moves them off `AutoTokenizer` parity. Normalizing
these belongs per-family in the crate. MAX serve maps `developer` only
(`_normalize_openai_role`), so `function` still reaches the template there.

## Added tokens: union, not either file alone

`tokenizer.json`'s `added_tokens` and `tokenizer_config.json`'s
`added_tokens_decoder` disagree on 7 audio/TTS tokens (`<|audio_start|>`,
`<|audio_end|>`, `<|audio_pad|>`, `<tts_pad>`, `<tts_text_bos>`,
`<tts_text_eod>`, `<tts_text_bos_single>`, ids 248070–248076):

| repo                         | tokenizer.json `added_tokens` | config `added_tokens_decoder` | `Tokenizer.from_file` | `AutoTokenizer` |
|------------------------------|------------------------------:|------------------------------:|----------------------:|----------------:|
| `Qwen/Qwen3.5-9B`            |                            26 |                            33 |                248070 |          248077 |
| `Qwen/Qwen3.6-27B`           |                            26 |                            33 |                248070 |          248077 |
| `Qwen/Qwen3.8-27B`           |                            33 |                            33 |                248077 |          248077 |
| `RadixArk/Qwen3.8-27B-NVFP4` |                            33 |                             0 |                248077 |          248077 |

3.5/3.6 need the config decoder for the 7; the NVFP4 quant ships no decoder.
Decided: follow AutoTokenizer, union both — 33 atomic added tokens, 248,077
addressable ids on all three. The files never disagree on a shared id (26, 26,
33 and 0 shared, 0 conflicts), so merge order is unobservable;
`checkpoint_added_tokens` reads the decoder second, matching transformers.
`encode('<|audio_start|>')`: `Tokenizer.from_file` on 3.5/3.6 gives six content
tokens (`[27, 91, 16245, 4747, 91, 29]`), AutoTokenizer and this crate
`[248070]`.

The `Family::Qwen` fast path carries the union table, held by
`qwen35_36_decoder_only_added_tokens_reach_the_union_table`, ahead of
`Universal`, which embeds `tokenizers` and splits the 7 into content on 3.5/3.6,
so `hf_differential.rs` steps over those ids;
`the_only_gap_against_the_reference_is_a_decoder_only_added_token` fails if any
other subject gains a gap, or these two gain a different one.

## The vocabulary a grammar masks over

`Family::Qwen35` carries a compiled-in `Vocabulary`
(`qwen35::qwen35_vocabulary`), 248,077 rows: the encoder's byte rows for ids
0-248,043 then the 33 added-token contents, so mask and encoder agree by
construction. The 21 `special: true` entries are the ids no byte-level grammar
may match; the 12 `special: false` ones stay content.

A `Some` from `Family::vocabulary` shadows a consumer's own reader
(`max/mach/crates/engine-sched/src/formatspec_vocab.rs`): a short table is never
corrected downstream. Two tests hold it:
`the_vocabulary_is_the_encoder_s_rows_plus_the_union_s_added_tokens` digests
every row, and `an_independent_reader_of_the_artifact_agrees_row_for_row` walks
the same artifact through `byte_level`'s decoder. The second shows the reader's
gap offline: over the embedded `Qwen/Qwen3.5-9B` artifact
`vocabulary_from_tokenizer_json` returns 248,070 rows and
`vocabulary_from_checkpoint`, which also reads `tokenizer_config.json`, 248,077.

## Measured agreement

10,937 adversarial cases encoded with AutoTokenizer against `Qwen/Qwen3.5-9B`,
`Qwen/Qwen3.6-27B` and `Qwen/Qwen3.8-27B`: the 201
merge-unreachable rows, the 27 rank-priority-vs-backtracking-encoder violations,
33 specials crossed with 11 combining marks, 8,000 random vocabulary
concatenations, 10 long documents, and whitespace, script, emoji and
normalization cases. 3.5 == 3.6 == 3.8 on all 10,937, zero differing; the only
per-generation surface is `chat_template.jinja`.

Re-verify under the pinned `transformers` — the version selects the tokenizer:

```bash
python3 -c "import transformers; print(transformers.__version__)"   # must be <5.3.0
```

Outside that pin transformers rebuilds the pre-tokenizer from
`vocab.json`+`merges.txt` through the Qwen2 converter, serving `\p{L}+` not the
shipped `[\p{L}\p{M}]+` — a silent id change on combining-mark text.

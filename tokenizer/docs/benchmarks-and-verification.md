# Benchmarks and verification

How to measure a tokenizer's speed and prove its token ids, locally, without
guessing. Every command runs from `tokenizer/`.

Two questions, two harnesses, and they are not interchangeable:

- **Is it correct?** The verification layers below compare our ids against a
  reference. Run these before claiming parity.
- **Is it fast?** `make bench-native-vs-reference`. Run this before quoting a
  speedup.

## Prerequisites

Both harnesses read reference artifacts from the local HuggingFace cache and
never download:

```bash
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
make tables        # compile the test tables from the vendored vocabularies
```

A model whose checkpoint is not cached is **skipped, not failed** unless a
filter leaves the harness with no subjects. A model that ships no
`tokenizer.json` loses only the arms that need it. Every harness prints what it
skipped, and the bench prints each subject's arms. Read those lines before
trusting a green run. To warm a model:

```bash
python3 -c 'from transformers import AutoTokenizer as A; A.from_pretrained("Qwen/Qwen3.5-9B")'
```

## Verification

### 1. In-process differential — the scale layer

Native fast paths against the real `tokenizers` crate over the checkpoint's own
`tokenizer.json`, in one process, so it reaches a scale no subprocess can.

```bash
make test-tokenizer-differential                    # what CI runs
TOKENIZER_DIFF_SCALE=4 cargo test --release -p tokenizer-models \
  --test hf_differential -- --nocapture             # the full sweep
TOKENIZER_DIFF_MODELS=Qwen3.5 cargo test --release -p tokenizer-models \
  --test hf_differential -- --nocapture             # one family
```

`TOKENIZER_DIFF_SCALE` defaults to **1**, which samples codepoints on a stride
of 97. **CI therefore compares about 1% of the codepoint space.** Any value
above 1 makes the per-codepoint test exhaustive (~15.6M cases per model), and
the random sweeps keep growing linearly past that. A release-grade sweep runs at
4 and takes roughly 8 minutes.

Covered: `encode_text`, `encode_prompt` (the BOS a family's spec declares
against the checkpoint's post-processor), `decode` up to the model's own
`vocab_size`, encode/decode/encode stability, special-token contexts, whitespace
runs around every added token, random added-token soup, every vocabulary row's
own text, random vocabulary words side by side, runs past the longest whitespace
row, streaming decode over random id streams (against the reference and against
HF's `DecodeStream`), canonical compositions, combining-mark order, vendored
chat templates against their checkpoints, added-token tables against their
checkpoints, and — for models opted in via `chat_differential` in
`testdata/models.json` — generated chat requests.

Two known divergences are skipped rather than compared. Llama 3 emits 540 rows
its merges never make inside longer pieces, where HF's `ignore_merges` reaches
them only whole, so it sits out the random vocabulary words. Gemma 4 spells an
invalid byte run with fewer U+FFFD than HF's `ByteFallback`, so it sits out the
random-id stream.

**Pinned revisions.** `crates/tokenizer-core/data/pinned_revisions.json` names
the commit a repo's tokenizer artifacts are loaded at; every other repo loads
`main`, and the weekly cache rollover keeps re-validating those against the
Hub. A pin says the checkpoint's tip is not the reference. Two cases:

- A weights-only release has no tokenizer files of its own and inherits a
  sibling repo's byte-identical ones, so it must load the sibling at the commit
  those files are at.
- A family whose native path compiles a snapshot of the checkpoint's
  `tokenizer.json` (`google/gemma-4-E2B-it`, from the hosted
  `gemma4_tokenizer.json.gz`) is pinned to the commit that snapshot was cut
  from. The compiled data cannot follow the tip on its own: once upstream edits
  the file, an unpinned repo has the reference — and the `Universal` fallback —
  disagreeing with the tokenizer we ship, and the differential reads that as
  our bug. Refreshing the artifact and dropping the pin happen together, and
  `make data`'s blob URL and `MODULE.bazel`'s `http_archive` move with it.

The workflow pre-warms a pinned repo twice, at its tip (which the Python oracle
in the next layer reads) and at its pin, and the pin file is in the HF cache
key, so the offline run finds both.

### 2. Chat differential — the shape layer

Generated chat requests (roles, empty and null content, tool calls with missing
or malformed arguments, orphaned tool turns, unknown roles, reasoning options,
tool-schema sizes, `add_generation_prompt` both ways) plus 2000 random requests
per model. Whole `Result`s are compared, so a request one side renders and the
other refuses is a divergence, not a skip.

```bash
cargo test --release -p tokenizer-models --test hf_differential -- --nocapture chat
```

**Opt-in per model.** Set `"chat_differential": true` on a
`testdata/models.json` entry. Every chat sweep prints who is still opted out;
today that is everything but the five Kimi generations, the three Llama 3
entries, the six Qwen 3.5+ entries, the two MiMo-V2.6-Flash entries and the
three GLM-5.3 entries, because the other
families' native framings disagree with their checkpoint templates.
Those are real gaps, not reasons to relax the sweep. The Mistral Large 4
repos stay opted out for a different reason: the framing follows
`mistral_common` where the checkpoint template disagrees with it on
tool-call arguments, so the template alone is not the id oracle for tool
conversations; the family's parity is pinned by the committed goldens in
`tokenizer-models`, rendered against both references. The Kimi generations
are swept by `kimi_differential` against the Python oracle, since no Kimi
checkpoint ships a `tokenizer.json`. Measured so far:

| model        | shapes            | divergence                                                                     |
|--------------|-------------------|--------------------------------------------------------------------------------|
| `deepseek-*` | `developer-first` | we render `developer` as a system turn; the template drops the message         |
| `deepseek-*` | `unknown-role`    | we refuse a role the template does not name; the template drops the message    |
| `deepseek-*` | `null-content`    | we render null content as empty, as vLLM and SGLang do; the template raises    |
| `deepseek-*` | tool-call turns   | the Universal reference decodes arguments the template concatenates as strings |
| `kimi-k3`    | `developer-first` | we render `developer` as a system turn; the reference raises                   |

The tool-call turns row is the reference's, not ours: the per-message
families receive tool-call arguments as the wire string, which is what
`deepseek_edge_goldens.json` pins against Python `transformers`.

**What a raw template render cannot judge.** A family may normalize
`thinking` / `enable_thinking` into its own template's vocabulary before
rendering (M3 does, per `_normalize_reasoning_options` in its serving
reference). For those spellings the sweep compares acceptance only; the ids are
pinned by the per-model golden set. `template_is_id_oracle` on a case carries
that distinction.

### 3. Live Python oracle — the transformers layer

The only layer that compares against Python `transformers` rather than the Rust
crate. It is what catches divergences the Rust crate shares with us — the
CPython float-spelling bug lived here.

The reference is the tokenizer class the checkpoint names. Declining a repo's
own code does not fail the load; transformers substitutes a renumbered vocab.
`load_tokenizer` in `hf_oracle.py` asks for the named class first and logs to
stderr when it falls back.

```bash
make test-tokenizer-parity
TOKENIZER_PARITY_MAX_CASES=1000 make test-tokenizer-parity   # deeper
```

`TOKENIZER_PARITY_MAX_CASES` defaults to **80** text cases (all chat cases
always run). Each text case is also compared as a completion prompt:
`encode_prompt` against `encode(text)`, whose `add_special_tokens=True` default
adds what the checkpoint's post-processor adds. 80 is thin for the layer with
the most independent reference; raise it when touching normalization, rendering,
or float handling.

**How a checkpoint gets asked.** A tokenizer that overrides `encode` (the Kimi
families' `TikTokenTokenizer`) is called with no kwargs. Any kwarg makes it
defer to `super().encode`, which ignores its tiktoken table.

### 4. Per-model goldens

Offline reference ids for cases the shared corpus cannot carry, such as K3's
XTML framing, its tool-result re-sort, and the request shapes its reference
encoder refuses; or the JSON Schema features K2.5's TypeScript tool declaration
renders and `corpus.jsonl` never uses:

```bash
cargo test --release -p tokenizer-models kimi_k3
cargo test --release -p tokenizer-models k25_tool
```

V4.1 uses `encoding/encoding.py` as its chat reference rather than the shipped
Jinja template. Its live matrix checks text and decode, and its offline goldens
check prompt bytes and ids, including the five official vectors. Regenerate the
Engram golden with the same script: it asserts the pinned SHA-256 before writing
the full int32 little-endian map.

### 5. Kimi differential — the families with no `tokenizer.json`

Layer 1's reference is the checkpoint's own `tokenizer.json`, and no Kimi
checkpoint ships one, so all four families sit outside it. Two sweeps put them
back in range. `make test-tokenizer-differential` runs the first and
`make test-tokenizer-parity` the second, so both ride the same CI jobs as the
layers above:

```bash
cargo test --release -p tokenizer-models --test kimi_differential -- --nocapture
TOKENIZER_DIFF_SCALE=2 cargo test --release -p tokenizer-models \
  --test kimi_differential -- --nocapture         # exhaustive per codepoint
TOKENIZER_RUN_LIVE_PARITY=1 cargo test --release -p tokenizer-models \
  --test kimi_differential -- --nocapture         # adds the chat sweep
```

- **K3 against K2**, in process, over layer 1's whole adversarial suite. K3
  re-spells eighteen special ids on top of K2's compiled merge table and changes
  nothing else, so with specials disallowed the two agree on every input.
  `TOKENIZER_DIFF_SCALE` scales it exactly as it scales layer 1: 270,804 inputs
  by default, 15,699,190 at 2, and 20,000 more for every step past that.
- **The generated chat shapes** of layer 2, against the Python oracle rather
  than the `tokenizers` crate, since only the oracle can load a checkpoint with
  no `tokenizer.json`. Same `chat_differential` opt-in, same reasons to opt out.

### 6. `repr` differential — CPython's own spelling

K2.5's tool declaration spells a non-string enum member and a container
constraint value with `str()`, which for a container is `repr()`, so a schema
can put any codepoint through `python_repr`. The reference here is a bare
`python3`, with no checkpoint involved. `make test-tokenizer-differential` runs
it:

```bash
cargo test --release -p tokenizer-models --test python_repr -- --nocapture
```

Every scalar value is compared, not a stride, because the rule turns on the
character's general category.

`str.isprintable()` reads the running interpreter's own Unicode table, so a
codepoint assigned after its version reprs as an escape there and bare here. The
sweep asks the interpreter which codepoints it has no assignment for, holds each
of those to either spelling, and prints the count. On Python 3.10 (Unicode
13.0.0) that is 15,942 of 1,112,064. The opposite direction fails: a codepoint
*our* table calls unassigned and the interpreter does not means `icu_properties`
is behind the reference and needs a bump.

### 7. In-crate property tests — the layers with no external reference

The six layers above compare ids against someone else's. These compare a fast
path against the slow one it refines, or an invariant against a brute-force
search, and they run in a plain `cargo test --workspace` with no checkpoint,
no network and no HF cache. They are what makes the shared components safe to
share.

```bash
cargo test --workspace                                # all of them
TOKENIZER_DIFF_SCALE=4 cargo test --release \
  -p tokenizer-core --test row_spans -- --nocapture   # the cut, at depth
```

| test                                                                     | crate::module                         | what it proves                                                                                                     |
|--------------------------------------------------------------------------|---------------------------------------|--------------------------------------------------------------------------------------------------------------------|
| `every_family_spec_matches_its_artifact`                                 | `tokenizer_core::families`            | every declared axis matches the compiled artifact, for the whole registry                                          |
| `a_mis_declared_scheme_names_the_field_and_the_arm`                      | `tokenizer_core::families`            | a near-miss declaration fails by *field and arm*, not as a wrong id                                                |
| `scheme_matches_regex_for_every_codepoint`                               | `tokenizer_core::segment::scheme`     | the per-codepoint scanner yields the regex's pieces (plus short-string, random-string and full-vocabulary sweeps)  |
| `classifiers_agree_with_the_scalar_reference`                            | `tokenizer_core::segment::bitmap`     | every SWAR, SSE2, AVX2 and NEON path answers what a byte loop over the rules does                                  |
| `nfc_quick_check_matches_unconditional`                                  | `tokenizer_core::normalizer`          | the ASCII-run-skipping quick check agrees with normalizing unconditionally                                         |
| `may_cut_matches_the_normalized_text_search`                             | `tokenizer_core::segment::word_split` | a raw-text cut candidate is a normalized-text one                                                                  |
| `a_safe_split_never_changes_the_ids`                                     | `tokenizer`                           | a chunk boundary the segmenter promises is safe leaves the ids alone                                               |
| `chunked_encoding_matches_serial_at_every_chunk_count`                   | `tokenizer`                           | ditto at every chunk count, on a 706 KB document                                                                   |
| `encode_text_only_agrees_with_itself_across_the_parallel_threshold`      | `tokenizer`                           | the fan-out decision is not observable in the output                                                               |
| `adaptive_parallel_encode_matches_serial_across_sizes`                   | `tokenizer`                           | ditto across the derived threshold, per family                                                                     |
| `count_agrees_with_encode_len_for_every_family`                          | `tokenizer`                           | `count` is `encode` with the ids dropped, not a second implementation                                              |
| `count_till_limit_agrees_with_count_around_the_limit_for_every_family`   | `tokenizer`                           | the early-exit count agrees with the full one on both sides of its limit                                           |
| `the_threshold_is_fan_out_over_chunk_many_chunks`                        | `tokenizer_core::parallel`            | the two derived constants are consistent with each other                                                           |
| `the_sweep_matches_a_brute_force_search`                                 | `bpe::row_spans`                      | the cut positions are exactly those no vocabulary row occurrence spans                                             |
| `a_cut_never_lands_inside_a_character`                                   | `bpe::row_spans`                      | a cut is a UTF-8 boundary                                                                                          |
| `a_cut_*_encodes_to_what_an_uncut_one_does`                              | `tokenizer` (`tests/row_spans.rs`)    | the cut and uncut arms agree on Han, on an adversarial corpus, on English and on short strings, over both engines  |
| `a_second_vocabulary_is_never_served_the_first_s_ids`                    | `bpe::piece_cache`                    | the vocabulary tag isolates two tokenizers sharing a thread                                                        |
| `eviction_never_mixes_two_pieces_up`                                     | `bpe::piece_cache`                    | a full set evicts rather than returning a neighbour's ids                                                          |
| `the_digest_sees_content_and_position`, `the_digest_sees_a_flipped_byte` | `bpe::blob`                           | the blob digest is not a length check                                                                              |
| `an_independent_reader_of_the_artifact_agrees_row_for_row`               | `tokenizer_core::families::qwen35`    | the compiled tables are evidence, not self-agreement: a second reader of the same `tokenizer.json` reproduces them |

The last one is the pattern worth copying when adding a family: a table
compiled at build time is only as good as the thing that is not the compiler.

## Benchmarks

```bash
make bench-native-vs-reference                       # everything, one table
BENCH_MODELS=Qwen3.5 make bench-native-vs-reference
BENCH_QUICK=1 BENCH_MODELS=Qwen3.5 make bench-native-vs-reference      # smoke
```

Runs up to three implementations on one corpus — `native`, `universal` (the
`tokenizers` crate plus minijinja), and `hf-python` (AutoTokenizer) — then
merges them. Raw JSON lands in `$BENCH_OUT` (default `/tmp/tokenizer-bench`).
For a PR table:

```bash
python3 testdata/bench/merge_bench.py \
  /tmp/tokenizer-bench/rust.log /tmp/tokenizer-bench/python.log --markdown
```

Subjects are the enrolled models with a fast path and a cached checkpoint, so a
new model needs no bench change. Not every subject gets every arm: Universal
needs a `tokenizer.json`, which no Kimi checkpoint ships, so the Kimi families
run `native` against `hf-python` alone. Tables have model-specific columns and
never use a missing-value placeholder.

DeepSeek-V4.1 is the exception: its framing lives in the checkpoint's
`encoding/encoding.py`, so `AutoTokenizer` has no chat template to time. The
Python arm emits text and decode rows and skips chat, and the merger then
refuses V4.1 for its chat cells. Read V4.1's raw `rust.log` chat rows directly,
or leave it out of the merge with `BENCH_MODELS`.

The merger treats `native` and `hf-python` as required for every workload.
When another implementation appears for a model, that implementation must emit
the model's entire workload matrix. Each row has one typed throughput quantity:
bytes for encode and chat, tokens for decode. It separately records the number
of requests, documents, or decodes timed. Duplicate rows, mismatched operation
counts, mismatched quantity kinds or units, and partial comparisons fail with
the model, workload, and implementation named. Use `--expect-impl` to require
another implementation even if it emitted no rows.

### Reading the numbers

Cache state is in every workload name and decides what the number means:

| suffix            | what it measures                                      | quote it?                               |
|-------------------|-------------------------------------------------------|-----------------------------------------|
| `first-seen`      | a request never encoded before: full render + encode  | **yes**                                 |
| `no-prefix-reuse` | every message differs, so no per-segment reuse either | yes, as the floor                       |
| `repeat`          | same request each round: a whole-prompt cache hit     | never against a no-cache implementation |
| `growth`          | one conversation grown a turn at a time               | yes, for multi-turn                     |

`repeat` against `hf-python` reads as thousands of x because HF has no
whole-prompt cache. That is a hash lookup against a full render. Quote
`first-seen`.

### Host noise

This class of host shows **±5% run-to-run variation on identical binaries**
(measured: 632µs then 602µs for the same 128 KB workload, with criterion
reporting "improved" at p=0.00). Re-measure the baseline twice before believing
any delta under ~5%, and never trust a single significance verdict.

±5% is this laptop's floor, not a constant. Measure the host you are on:

```bash
make bench-noise-floor     # same binary twice; prints the max delta
```

Take the floor as the **largest** delta over the cells, not the quietest: a
quiet pair understates it by an order of magnitude. The floor tracks what else
the host is doing, so measure it in the same session as the numbers it
qualifies: on a 384-thread build box the same five cells spread 18% under a
concurrent build and 1.36% once that build finished, and `taskset` pinning did
not help under load because the contending job spanned the pinned cores. Do not
adjudicate a difference smaller than the floor you measured, and quote the floor
next to any delta.

A laptop is worse than that when something else is awake: a background scan
moving three rows by 5-15% is enough to swamp an A/B and not enough to look
wrong. Check what is running (`ps -Ao pcpu,comm -r | head`) and record it
beside the numbers; compare arms inside one criterion group rather than across
two runs.

### Kimi K3 against AutoTokenizer

Measured 2026-08-11 on an AWS `p6-b200.48xlarge` (two Xeon Platinum 8559C, 192
threads), `moonshotai/Kimi-K3` at snapshot `9f62e4e`, transformers 5.14.1, over
the shared corpus of 1310 documents / 2.35 MB. K3 ships no `tokenizer.json`, so
there is no `universal` arm; the reference is Python `AutoTokenizer` running the
checkpoint's own `TikTokenTokenizer`.

This historical table predates typed quantities and therefore retains its
original operation counts and operation rates. A current run reports byte
throughput for text/chat and token throughput for decode; ratios are unchanged.

| workload                                  | operations | native ops/s | hf-python ops/s | vs hf-python |
|-------------------------------------------|-----------:|-------------:|----------------:|-------------:|
| `text/len/tiny`                           |        847 |        1.08M |          32.42k |        33.2x |
| `text/len/short`                          |        346 |       52.91k |          10.21k |         5.2x |
| `text/len/medium`                         |        106 |        6.30k |           461.1 |        13.7x |
| `text/len/large`                          |          7 |        4.77k |             4.6 |        1038x |
| `text/len/huge`                           |          4 |        258.4 |            14.0 |        18.5x |
| `text/all`                                |       1310 |       29.71k |           618.6 |        48.0x |
| `decode/all`                              |       1310 |       98.94k |          75.59k |         1.3x |
| `chat/turns1/plain/tools0/first-seen`     |          1 |      289.52k |           914.5 |         317x |
| `chat/turns8/plain/tools0/first-seen`     |          1 |       62.80k |           197.6 |         318x |
| `chat/turns32/plain/tools0/first-seen`    |          1 |       16.85k |            52.6 |         321x |
| `chat/turns8/plain/tools8/first-seen`     |          1 |       54.07k |           171.2 |         316x |
| `chat/turns8/toolcalls/tools8/first-seen` |          1 |       46.99k |           141.8 |         331x |
| `chat/growth/to32`                        |         32 |       28.71k |            99.8 |         288x |

Chat is the number to quote: roughly **300x on `first-seen`**, flat across
depth, tool count and message shape. The reference encodes XTML per segment from
Python, one `model.encode` call per tag, attribute key and attribute value, so a
32-turn request pays hundreds of interpreter round trips where the fast path
pays one.

Two rows are not what they look like:

- `text/len/large` at 1038x measures three adversarial documents rather than
  tokenization. The reference's BPE is quadratic on a long run of one character
  class: 824 ms for 24 KB of repeated `你好`, 661 ms for 20 KB of `a`, 162 ms
  for 12 KB of one repeated emoji. Those three cost 1646 ms of the 2118 ms the
  reference spends on the whole 1310-document corpus, which inflates `text/all`
  to 48x as well. The buckets they do not dominate (5.2x, 13.7x, 18.5x, 33.2x)
  are the honest range for text.
- `decode/all` at 1.3x is the true decode margin. Called without kwargs, the
  checkpoint's `decode` is `tiktoken`'s, so this row is Rust against Rust, and
  that is how `hf-python` asks it. Any kwarg makes it defer to
  `PreTrainedTokenizerBase`, which returns identical text for all 1305 corpus
  documents 14.7x slower; benchmarking that path would have reported ~19x for a
  decoder that is 1.3x.

Every ratio reproduced within 5% on an independent run, except
`chat/turns32/toolcalls/tools8` at 10%.

### Llama 3 against Universal and AutoTokenizer

Measured 2026-08-24 on an AWS instance (Intel Xeon Platinum 8559C, 192
threads — the same CPU model as the K3 measurement above),
`meta-llama/Llama-3.1-8B-Instruct` at snapshot `0e9e39f`, transformers
5.15.1, over the shared corpus of 1310 documents / 2.35 MB. Unlike the Kimi
families, Llama 3 ships a real `tokenizer.json`, so all three arms apply:
`native`, `universal` (the `tokenizers` crate plus minijinja), and
`hf-python` (`AutoTokenizer.apply_chat_template`).

This historical table likewise retains operation counts and operation rates.

| workload                                   | operations | native ops/s | hf-python ops/s | universal ops/s | vs hf-python | vs universal |
|--------------------------------------------|-----------:|-------------:|----------------:|----------------:|-------------:|-------------:|
| `text/len/tiny`                            |        847 |      980.53k |          42.80k |         142.22k |        22.9x |         6.9x |
| `text/len/medium`                          |        106 |        6.09k |           663.9 |           1.14k |         9.2x |         5.3x |
| `text/all`                                 |       1310 |       23.42k |           1.53k |           2.72k |        15.3x |         8.6x |
| `decode/all`                               |       1310 |      100.09k |           8.02k |          16.49k |        12.5x |         6.1x |
| `chat/turns1/plain/tools0/first-seen`      |          1 |       86.99k |           6.17k |          15.47k |        14.1x |         5.6x |
| `chat/turns1/plain/tools8/first-seen`      |          1 |        6.96k |           498.1 |           966.1 |        14.0x |         7.2x |
| `chat/turns8/plain/tools0/first-seen`      |          1 |       18.73k |           1.90k |           4.01k |         9.8x |         4.7x |
| `chat/turns8/toolcalls/tools8/first-seen`  |          1 |        5.47k |           385.1 |           734.6 |        14.2x |         7.4x |
| `chat/turns32/plain/tools0/first-seen`     |          1 |        7.76k |           530.5 |           1.00k |        14.6x |         7.7x |
| `chat/turns32/toolcalls/tools8/first-seen` |          1 |        3.59k |           259.5 |           455.3 |        13.8x |         7.9x |
| `chat/growth/to32`                         |         32 |       14.15k |           1.00k |           2.26k |        14.1x |         6.3x |

Chat is the number to quote: roughly **10–15x both references**, flat across
depth, tool count and message shape — Llama's whole-prompt cache plus the
compiled-in vocab beat both `AutoTokenizer` (which recompiles/reinterprets the
Jinja template per call) and `Universal` (real vocab, but no per-family
caching) by a similar margin regardless of conversation shape. Text and decode
sit in the same 5–23x range; the wider spread there (`text/len/tiny` at 22.9x
vs `text/len/medium` at 9.2x) is per-call overhead amortizing differently at
tiny sizes, not a real regression at larger ones.

`meta-llama/Llama-3.2-3B-Instruct` (Lite flavor, snapshot `0cb88a4`) and
`meta-llama/Llama-3.3-70B-Instruct` (Standard flavor, snapshot `6f6073b`)
track the 3.1 numbers above within a few percent on every row measured — same
vocab and encoder, and neither flavor's template complexity is large enough
to show up at this level. Not re-tabulated separately; re-run with
`BENCH_MODELS=Llama-3.2` or `Llama-3.3` if a flavor-specific difference ever
needs isolating.

### The one run the tables below quote

Five sections come from a single `optimization_audit` run on 2026-09-12, at
`37cc1d74726`, rustc 1.95.0, on an Apple M5 Pro laptop (12 performance + 6
efficiency cores, 128-byte cache lines, 2.7 MB of L2 per core) with nothing
else building: [serial encode](#serial-encode), [what each optimization is
worth](#what-each-optimization-is-worth), [the pretokenizer
alone](#the-pretokenizer-alone), [where fan-out starts to
pay](#where-fan-out-starts-to-pay), and [intra-text parallel
encode](#intra-text-parallel-encode).

Every other table in this file carries its own date, and says so where it was
not re-run at this head. Criterion's **mid-estimate** is quoted throughout;
the `*_table.txt` files a `paste` pipeline produced alongside the run carry
the *upper* bound and are not what these tables say.

A second pass over the serial rows was taken afterwards, because a macOS
XProtect scan held about 37% of one core for the first minutes of the run.
The two passes agree within 2% on Gemma, Qwen, MiniMax and Llama. They differ
on the three rows the scan overlapped, in each case with the second pass
*higher*: Kimi 619 then 652, DeepSeek 575 then 621, Qwen Han 37.0 then 42.5.
So the first-pass figure is quoted throughout and those three rows are floors
rather than estimates. (The second pass survives only as upper bounds, hence
no table for it.)

The workload labels are token counts, not byte counts:
`15K` is 60 KB of agentic English, `75K` is 300 KB and `175K` is 706 KB. Only
`15K` is below every family's fan-out threshold, so it is the only serial row.

### Serial encode

`encode/<family>/all_on/15K`, plus `segment_encode/gemma4/15K` for Gemma,
whose `Words` segmenter has no `encode/` group. MiB/s, one core.

Regenerate the after column, rather than transcribing it:

```bash
make bench-encode  # all six family rows plus Qwen Han
```

The default filter includes `encode/<family>/all_on/15K`,
`segment_encode/gemma4/15K`, and `encode/qwen3.5/all_on/han60K`: exactly the
seven rows in the after column. The command clears its selected `current`
baseline before running, so rows left by an older or broader filter cannot
enter the table. Criterion comparisons likewise require identical benchmark
IDs, throughput quantities, and corpus byte counts before computing ratios.

The before column came from a local sweep over each family at the commit this
program started from. It is **not** reproducible from that commit: the
`optimization_audit` bench there builds all five arms from `kimi_k2` alone and
has no family dimension, so only the Kimi row has a same-bench predecessor.
Treat the other before figures as recorded history, not as something a reader
can re-run, and do not extend the table without re-measuring both sides.

| family                | before | after | change |
|-----------------------|-------:|------:|-------:|
| `kimi-k3`             |  385.0 | 618.6 |  1.61x |
| `deepseek-v3`         |  116.3 | 575.3 |  4.95x |
| `qwen3.5`             |  249.1 | 570.8 |  2.29x |
| `minimax-m3`          |      — | 552.0 |      — |
| `llama3`              |  272.1 | 538.5 |  1.98x |
| `gemma4`              |  136.8 | 414.3 |  3.03x |
| `qwen3.5`, Han 60 KB  |   24.1 |  37.0 |  1.54x |

MiniMax-M3 has no before row: it was not in the baseline sweep.

DeepSeek moved furthest because it was the family the old ASCII lane refused —
it ran the per-codepoint scanner on every byte — and the bitmap lane derives
its tables from the scheme's fields, so there is no longer a family it can
decline. On this host the five byte-level families sit within 15% of each
other, which says the cost is the shared machinery rather than the family. That
spread is host-dependent: on an x86 build box the same five spread 48%
(258.8 down to 174.5 MiB/s) against a 1.36% floor, so the convergence is a
property of the measured machine and not a claim about the design.

### What each optimization is worth

The `encode/` group's five arms differ in exactly one thing each, on one
tokenizer with one vocabulary and one engine, so nothing is confounded. At
60 KB, serial (MiB/s):

| family        | `all_on` | `no_fast_path` | `no_cache` | `baseline` |
|---------------|---------:|---------------:|-----------:|-----------:|
| `kimi-k3`     |    618.6 |          142.4 |      295.5 |      115.4 |
| `deepseek-v3` |    575.3 |          136.5 |      260.3 |      101.5 |
| `qwen3.5`     |    570.8 |          135.2 |          — |       68.8 |
| `minimax-m3`  |    552.0 |          140.4 |      300.5 |      113.2 |
| `llama3`      |    538.5 |          139.3 |      265.3 |      110.9 |

- `no_fast_path` drops the family's `Scheme` entirely and runs the
  checkpoint's regex, so `all_on` over it is what the scanner and its bitmap
  lane are worth end to end: **3.9-4.3x** on the whole encode.
- `no_cache` drops the piece cache: **1.8-2.2x**.
- `baseline` is all three toggles off and is *not* the "before" column above,
  which had a scheme and a cache of its own. It is the floor the shared
  machinery is measured from.
- Qwen has no `no_cache` or `no_parallel` arm. The applicative engine keeps no
  cache of its own for `disable_caching` to drop, so those arms would measure
  the same thing twice.

On Han the picture inverts: `all_on` 37.0 against `no_fast_path` 37.0. The
pretokenizer is not where that workload's time goes, and a scanner cannot help
a merge loop.

### The pretokenizer alone

`pretokenize/<family>/{scheme,regex}` isolates the stage, same tokenizer, same
vocabulary, only the pretokenizer differing (MiB/s):

| family        | 60 KB scheme | 60 KB regex | 706 KB scheme | 706 KB regex |
|---------------|-------------:|------------:|--------------:|-------------:|
| `kimi-k3`     |       1272.4 |       152.8 |         850.0 |        144.8 |
| `deepseek-v3` |       1299.5 |       146.0 |         934.8 |        128.9 |
| `qwen3.5`     |       1269.0 |       153.9 |         818.8 |        140.2 |
| `minimax-m3`  |       1286.9 |       154.1 |         865.4 |        147.3 |
| `llama3`      |       1300.5 |       157.1 |         884.4 |        146.0 |

**8.3-8.9x at 60 KB, 5.8-7.3x at 706 KB.** The regex arm is flat across
families and sizes at 129-157 MiB/s, which is the useful control: it is the
same crate doing the same work, so the spread in the scheme column is the
scanner and not the corpus.

This supersedes the pre-rebuild A/B, which put Llama 3 at 3x and Qwen at 1.3x.
Both moved, for different reasons. The lane now covers DeepSeek's shape and
runs a block classifier rather than a SWAR lane with a non-ASCII fallback; and
Qwen's share moved because its *engine* got faster, so the same scanner is now
a larger fraction of what is left. A stage's speedup is never a property of
the stage alone.

### Where fan-out starts to pay

Above the threshold, `all_on` against `no_parallel` on the same input
(MiB/s; Qwen has no `no_parallel` arm, so its `all_on` is shown alone):

| family        | 300 KB `all_on` | `no_parallel` | 706 KB `all_on` | `no_parallel` |
|---------------|----------------:|--------------:|----------------:|--------------:|
| `kimi-k3`     |          1353.6 |         510.7 |          1762.4 |         430.0 |
| `deepseek-v3` |          1343.0 |         481.3 |          1774.0 |         417.0 |
| `llama3`      |          1249.4 |         452.6 |          1735.9 |         382.6 |
| `minimax-m3`  |          1158.8 |         450.7 |          1530.4 |         374.4 |
| `qwen3.5`     |          1191.6 |             — |          1548.3 |             — |

2.6-2.8x at 300 KB and 4.1-4.5x at 706 KB, on a pool of 18. The serial arm
*falls* as the input grows (511 to 430 MiB/s for Kimi) while the parallel arm
rises: a single core loses the vocabulary out of L2 as the piece stream
lengthens, and splitting the input is also splitting the working set.

Gemma is absent because `segment_encode/gemma4` drives `Tokenizer::encode`,
the public entry point that scans for specials first, and that path encodes
each text segment serially — only `encode_text_only` fans out. Gemma's row
therefore runs serially at every size and *declines* with length (414.3 at
60 KB, 254.5 at 300 KB, 205.0 at 706 KB), which is the same working-set effect
with nothing to hide it.

### The long-piece cut, measured on Han

Qwen's letter arm does not isolate Han, so a Chinese document arrives as
~93-byte pre-tokens: past every cache key, and a merge pass quadratic in their
thirty symbols. `bpe::row_spans` cuts such a piece wherever no vocabulary row
spans, because a merge can only cross a position some row occurrence covers,
and each sub-piece then goes back through the piece cache as a word.

`optimization_audit`'s `row_spans` group drives both arms in one process with
the cache cleared between them (MiB/s, 60 KB workloads). Measured when the cut
landed, under the pre-registry family spellings, and **not re-run at
`37cc1d74726`** — the two arms sit either side of one branch, so the ratio is
what this table claims, not the absolute rates:

| workload            |   cut | uncut | ratio |
|---------------------|------:|------:|------:|
| `qwen35/han60K`     |  52.4 |  23.8 | 2.20x |
| `qwen35/agentic15K` | 649.0 | 644.5 | 1.01x |
| `kimi_k2/agentic15K`| 661.8 | 687.8 |  noise|

English is unmoved either way, which is the point: 0.09% of an agentic
pre-token stream is long enough to reach the cut at all.

The 2.20x above is the ratio of two arms in one process. Do not divide the cut
arm by a rate from another run -- an earlier revision of this section quoted
**2.09x** that way, against `encode/qwen35/all_on/han60K` from the serial
sweep, which is the cross-run comparison [host noise](#host-noise) warns about
and disagrees with the 1.54x the serial table reports for the same change.

Re-measuring on an x86 build box did not reproduce 2.20x, and did not refute it
either: over five paired runs the cut arm's own same-binary spread was 1.17x on
`han60K` and 1.37x on `han60Kzipf`, against effects of 0.96x and 1.06x. The cut
arm is memory-bound on a 10-24 MB automaton and picks up far more contention
than the uncut arm (1.03-1.07x), so this comparison needs a quiet host to be
worth anything. Run it on one before quoting a number:

```bash
make bench-encode BENCH_FILTER='row_spans/'
```

`han60Kzipf` draws rows by rank rather than uniformly (43% distinct against
93%, top-10 share 22% against 0.4%), which is the repetition this section
predicts prose would supply. It trended the cut's way -- faster in 3 of 5 runs
against 1 of 5 uniform -- but well inside the floor, so it is a direction to
confirm, not a result.

What is left is split about evenly between the automaton walk over the piece
(0.62 ms of a 1.21 ms pass) and the merge passes over the sub-pieces (0.59 ms).
The walk is ~9 ns a byte because the all-rows automaton is 10 MB and every
transition misses; the sub-pieces are ~82 ns each because this workload draws
uniformly from 53,426 Han rows, so 86% of them are distinct and the piece cache
cannot help. Real prose is Zipf and would do better on the second half.

### Levers measured and not kept

- **An L1-sized tier in front of the piece cache.** Sixteen sets, 2 KB, filled
  from dense-tier hits, on the theory that the Zipf head would then be answered
  out of L1. -36% Kimi, -37% Qwen, -37% Llama, -15% Gemma over the agentic
  corpus, and -30% at four times the size. A dense hit is already the fast path;
  writing a slot on every one costs more than the level it saves.
- **Huge pages.** Not obtainable on Apple silicon: the base page is already
  16 KiB, `MADV_HUGEPAGE` does not exist in the macOS headers, and
  `mach_vm_allocate` with `VM_FLAGS_SUPERPAGE_SIZE_2MB` or `..._ANY` returns
  `KERN_INVALID_ARGUMENT` (measured). The Linux path was not landed blind:
  the tables it would target — the pair table, the token table, the byte index
  — are borrowed from the compiled blob, so they are pages of the executable
  rather than of the heap, which is not where `madvise(MADV_HUGEPAGE)` applies
  by default.

### Profile-guided optimization

Worth **11-12%** on English and **5%** on Han, measured, and not landed: the
gain is in the build system rather than in the source, and the Bazel change is
not small. Reproduce it with cargo:

```bash
export CARGO_TARGET_DIR=/tmp/pgo-target
PROFDATA=$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/host: //p')/bin/llvm-profdata
# (rustup component add llvm-tools-preview, once)

rm -rf /tmp/pgo-data /tmp/pgo.profdata
RUSTFLAGS="-Cprofile-generate=/tmp/pgo-data" cargo bench --no-run --bench optimization_audit
DEPS=$CARGO_TARGET_DIR/release/deps
INSTR=$(ls -t $DEPS/optimization_audit-* | grep -v '\.d$' | head -1)
# Train on what production encodes: agentic English and a chat-shaped render.
"$INSTR" --bench --sample-size 10 --measurement-time 1 \
  'encode/(kimi-k3|qwen3.5)/all_on'
"$INSTR" --bench --sample-size 10 --measurement-time 1 'segment_encode/gemma4'
"$PROFDATA" merge -o /tmp/pgo.profdata /tmp/pgo-data

RUSTFLAGS="-Cprofile-use=/tmp/pgo.profdata" cargo bench --no-run --bench optimization_audit
```

Three alternating rounds of control and PGO on the M5 Pro, medians of the
per-round point estimates:

| workload                     | control |     PGO | change |
|------------------------------|--------:|--------:|-------:|
| `encode/kimi_k2/all_on/15K`  | 86.4 µs | 76.9 µs | -11.0% |
| `encode/qwen35/all_on/15K`   | 94.1 µs | 83.2 µs | -11.5% |
| `encode/qwen35/all_on/han60K`| 1.32 ms | 1.25 ms |  -5.1% |

PGO was below control in every one of the three rounds on every row, while the
control arm itself drifted 2-3% across rounds as the machine warmed — which is
what makes the alternation, not the significance verdict, the evidence.

Those row labels are the pre-registry family spellings, and the measurement
predates the shared components below it; the *percentages* are what this
section claims, and they were never re-run at this head.

**Why it is not landed.** The shipped artifact is built by Bazel `rules_rust`,
so landing this means checking in a `.profdata`, wiring `-Cprofile-use` into
the crate's `rustc_flags`, and owning a regeneration step. A profile that goes
stale against a changed source degrades quietly rather than failing, and 11% is
not worth a silent-decay dependency in the build graph without someone owning
it. The recipe above is what whoever does own it should start from.

### Intra-text parallel encode

`encode_text_only` fans out over chunks once an input's **serial time** reaches
twelve times what a fan-out costs on this host, and the family's segmenter can
promise a safe cut. Neither quantity is a constant: `tokenizer_core::parallel`
measures the fan-out once at pool creation and each family's serial rate once
on a compiled-in 8 KB sample, and derives both the threshold and the chunk size
from their product. A family whose serial path is slower gets a lower
threshold.

`bench_parallel_crossover` pins the fan-out **on** at every size, because the
half of the curve the constants are fitted to is the half where fanning out
loses and the shipped model never goes there. Parallel over serial, by input
size:

|     KB | `kimi-k3` | `deepseek-v3` | `qwen3.5` | `gemma4` | `minimax-m3` | `llama3` |
|-------:|----------:|--------------:|----------:|---------:|-------------:|---------:|
|      8 |      1.00 |          1.00 |      1.00 |     1.01 |         1.00 |     0.99 |
|     16 |      1.00 |          0.38 |      0.41 |     0.44 |         0.40 |     0.42 |
|     32 |      0.60 |          0.52 |      0.51 |     0.66 |         0.53 |     0.56 |
|     48 |      0.65 |          0.63 |      0.71 |     0.92 |         0.65 |     0.68 |
|     64 |      0.75 |          0.86 |      0.87 |     1.35 |         0.84 |     0.88 |
|     96 |      1.09 |          1.21 |      1.52 |     2.00 |         1.26 |     1.35 |
|    128 |      1.40 |          1.61 |      1.62 |     2.51 |         1.54 |     1.65 |
|    256 |      2.46 |          2.58 |      2.51 |     3.66 |         2.41 |     2.71 |
|    512 |      3.49 |          3.63 |      3.59 |     5.30 |         3.37 |     3.94 |
| chosen |    139 KB |         86 KB |     68 KB |    52 KB |        78 KB |    77 KB |

The last row is what the model derived in that same process, and it lands in
or just below each family's own crossing band — between 64 and 96 KB for the
five byte-level families, between 48 and 64 for Gemma, whose slower serial
path reaches twelve fan-out costs sooner. One shared constant cannot do that:
the old 128 KB sat above every family's crossing.

Two rows need reading carefully. At 8 KB every family makes one chunk, so both
arms do the same work and the row is a null control — it should be 1.00, and
it is. At 16 KB Kimi is still one chunk (its 11.6 KB chunk size), while the
slower families are two, which is why only Kimi holds 1.00 there and everyone
else pays a full fan-out for a split that buys nothing.

**The fan-out cost is not stable across processes, and the derived threshold
inherits that.** The two processes of this one quiet-machine run measured it at
14.50 µs and 32.50 µs, and their calibrated serial rates differ with it (Kimi
781.2 against 578.7 MiB/s), so the same family's threshold came out 139 KB in
one and 231 KB in the other. The model is re-derived per process by design and
the ids are identical either way, so this is a tuning spread rather than a
correctness question — but it is the reason no single threshold figure should
be quoted as a property of the host.

It does **not** reach the 16-32 KB where a serving prompt lives, and no choice
of the ratio would: at 16 KB a byte-level family has two fan-out costs of work
in hand and measures 0.38-0.44. Lowering the threshold into that region would
turn chat-shaped traffic from 1.0x into 0.4x. What stands in the way is the
rayon fan-out itself, not where the line is drawn.
`TOKENIZER_PARALLEL_THRESHOLD_BYTES`, `TOKENIZER_PARALLEL_CHUNK_BYTES` and
`TOKENIZER_PARALLEL_DISPATCH_NANOS` pin the model for a benchmark; production
sets none of them and `RAYON_NUM_THREADS` keeps its meaning.

What the fan-out is worth above the threshold is in [Where fan-out starts to
pay](#where-fan-out-starts-to-pay). A 32-turn tool-calling prompt is tens of
KB, so serving sees the serial number: this is a bulk-text win and does
nothing for chat-shaped traffic.

What the slice is really for is the differential underneath it.
`a_safe_split_never_changes_the_ids`,
`chunked_encoding_matches_serial_at_every_chunk_count` and
`encode_text_only_agrees_with_itself_across_the_parallel_threshold` run in
`lib.rs` over every scheme family on a 706 KB document, and none of them
existed for any family before. The
pre-existing test checks that a split reproduces the same *pieces* on short
strings, where the pretokenizer's end-of-input rules (`\s+$`, the `\s+\s`
lookahead) behave differently than they do mid-text and where the threshold is
never crossed. So Kimi and MiniMax-M3 had been running the parallel path in
production with no direct check that a chunk boundary preserves ids. They have
one now.

### Startup

Time to the first `<family>()` call in a fresh process, median of seven, on
the same M5 Pro. Criterion cannot see this: it times a warm closure in a
long-lived process, and this cost is paid once, before that.

```bash
make bench-startup                        # every family, median of seven
BENCH_FAMILIES=qwen3.5 make bench-startup  # one of them
```

The command requires exactly `BENCH_REPEATS` successful `BENCHJSON` rows for
each family. A failed, malformed, missing, or extra repetition aborts the
summary.

Before is a MessagePack decode for the four
tiktoken families and a gunzip plus a `tokenizer.json` parse with a re-derived
merge list for the other two. Embedded, at `5a99044cccd`, is the blob built
into the library: a header check, a bounds check per section, and a cast. From
a file, at `6edca8967e3` plus the change that removed the embedded blobs, the
process maps the file from `FAST_TOKENIZER_TABLES_DIR`, verifies it with
`FamilySpec::verify` (which hashes every byte), and installs it before that
same cast. Serving from an artifact skips the hash when the reader already
checked the file's sha256.

| family         | before (ms) | embedded (ms) | from a file (ms) |
|----------------|------------:|--------------:|-----------------:|
| Kimi K3        |        22.4 |           6.6 |             13.5 |
| Kimi K2 / K2.5 |        22.4 |           5.6 |             13.4 |
| Llama 3        |        14.1 |           3.7 |              8.6 |
| DeepSeek       |        15.7 |           4.8 |             10.1 |
| MiniMax-M3     |        24.8 |           6.3 |             15.4 |
| Qwen 3.5+      |       132.2 |           2.6 |              8.0 |
| Gemma 4        |       229.2 |           2.1 |              8.0 |

Qwen measured 0.69 ms when the blob format landed; its blob now also carries
the all-rows automaton the long-piece cut walks (14 to 24 MB), which is what
the extra two milliseconds load. The residue in the tiktoken column is the
three daachorse automata, whose state type is private and so have no borrowed
form to cast to — the one thing the blob still copies.

### Against both reference implementations

`make bench-native-vs-reference` runs three arms over the same workloads:
ours, `Universal` (the HF `tokenizers` Rust crate plus minijinja templating),
and Python `AutoTokenizer`. Measured 2026-09-12 at `5a99044cccd` on the Apple
M5 Pro with transformers 5.14.1, nothing else running.

The table is the median speedup per workload group, with the `repeat` cells
left out: a `repeat` is a whole-prompt cache hit on both sides and lands at
1.0x by construction, so including it says nothing about either
implementation.

| family            | text, vs Rust | text, vs Python | decode, vs Rust / Python | chat, vs Rust / Python |
|-------------------|--------------:|----------------:|-------------------------:|-----------------------:|
| DeepSeek V3.2-Exp |           48x |             32x |                10x / 18x |            238x / 379x |
| MiniMax-M3        |           39x |             28x |                 9x / 18x |              11x / 17x |
| Qwen 3.5-9B       |           28x |             18x |                10x / 18x |              14x / 21x |
| Qwen 3.8-27B      |           27x |             17x |                 9x / 19x |              16x / 23x |
| Gemma 4 31B       |           13x |             18x |                12x / 18x |            2.0x / 7.8x |

Quote the text column when the question is "is this a good tokenizer": it is
the encoder alone over documents. The Python column includes PyO3 binding
overhead on every call, which is real for a Python caller and says nothing
about the algorithm.

The chat column measures template rendering plus tokenization, and rendering
is most of it. DeepSeek's native framing is per-message and never renders
Jinja, which is the 238x; the whole-prompt families render the same Jinja on
both sides, so their chat ratios sit far below their text ratios — Gemma's
chat ratio barely moved between the two runs while its text ratio went from
1.8x to 13x. Under the earlier method (median over every workload, `repeat`
included) the medians are DeepSeek 89x / 380x, MiniMax 7x / 47x, Qwen 3.8
12.5x / 25x, Gemma 1.8x / 8.9x, against 55x / 325x, 6.7x / 42x, 12x / 24x and
1.8x / 8.3x on 2026-09-11.

The Python arm needs `transformers` and `jinja2`, which are not repository
dependencies. The command fails instead of printing a partial table when those
packages are absent or an expected arm emits no data. Kimi has no `universal`
arm because its checkpoints ship no `tokenizer.json`, but `hf-python` loads
the checkpoint's tokenizer with `trust_remote_code`. `BENCH_MODELS` substrings
are case-sensitive and match either the model name or repository ID.

## Adding a model

1. Add it to `testdata/models.json` (`name` drives dispatch, `repo` is the HF
   repo the references load from).
2. Warm its HF cache, or every harness will skip it.
3. Set `"chat_differential": true` once its native chat path agrees with its
   checkpoint template.

No harness code changes: the differential, the bench and the Python script all
read that file.

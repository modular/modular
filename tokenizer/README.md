# tokenizer

Rust workspace for Modular's fast LLM tokenizers. These families ship a fast
path — Kimi K2/K2.5/K2.7/K3, DeepSeek V3/V3.2/V4.1, Qwen 3.5+, Gemma 4,
Llama 3.1/3.2/3.3, MiMo-V2.6-Flash/Pro, Nemotron 3.5 Lightning, GLM-5.3,
Hy4-preview, Hy4 VL and Muse Spark — with the HuggingFace `tokenizers` crate
(`Universal`) as the fallback for everything else. The workspace ships two
consumable shapes:

- **Bazel-built Python module** `max.serve.fast_tokenizer` — for in-monorepo
  consumers (e.g. MAX). Built from `tokenizer-pyo3` via
  `//max/python/max/serve/fast_tokenizer`.
- **Cargo workspace** for local Rust development. See `Makefile` for entry
  points (`make tables`, `cargo test`, etc.), and `make help` for the list.

How a family is declared and what it inherits:
[docs/architecture.md](docs/architecture.md).

A family can also be registered at run time from a JSON descriptor, the serde
form of `FamilySpec`, so a model whose vocabulary or templates must not ship
with the library still gets a fast path. Python registers one with
`register_family` or `register_family_file`, a reader registers an export
artifact's `tokenizer/family.json`, and `FAST_TOKENIZER_FAMILIES_DIR` names a
directory of descriptors to register on first lookup.

## Quick start

Run the Bazel test suite from the repository root:

```bash
./bazelw test //tokenizer/...
```

The library carries no tables: serving reads them from the pipeline artifact or
compiles them from the checkpoint (see
[where a family's tables come from](docs/architecture.md#where-a-familys-tables-come-from)).
Tests read tables compiled from the vendored vocabularies in
`crates/tokenizer-core/data` via the
`//tokenizer/crates/tokenizer-core:test_tables` genrule. The
[benchmarks and verification guide](docs/benchmarks-and-verification.md) records
startup measurements.

## Benchmarks and verification

Running either locally, and what each layer does and does not prove:
[docs/benchmarks-and-verification.md](docs/benchmarks-and-verification.md).
`make help` lists the targets.

## Golden parity tests

`.github/workflows/tokenizerGoldenParity.yaml` runs on every PR touching
`tokenizer/**` (plus a daily cron). It shards the model matrix from
`tokenizer/testdata/models.json` via `.github/scripts/shard_parity_models.py`
into 5 parallel jobs; each shard pre-warms its HuggingFace tokenizer cache
(weekly rotation) and then runs `make -C tokenizer test-tokenizer-parity`,
which drives the live-HF parity test at
`tokenizer/crates/tokenizer-models/tests/live_hf_parity.rs` (gated by
`TOKENIZER_RUN_LIVE_PARITY=1`) through a Python `transformers` oracle
subprocess and compares token IDs against the corpus at
`tokenizer/testdata/corpus.jsonl`. A trailing `hf-parity` job aggregates
the shard results into a single status check for branch protection.

## Offline edge-case goldens

The live parity harness above needs network and a warm HF cache, so behavior
specific to one model's chat format is *also* guarded offline by committed
goldens under `tokenizer/crates/tokenizer-models/testdata/`. They are
`include_str!`'d by in-crate tests, so presubmit checks them without touching
the network.

| Family        | Goldens                          | Generator                                 | In-crate tests        |
|---------------|----------------------------------|-------------------------------------------|-----------------------|
| Kimi K3       | `kimi_k3_edge_goldens.json`      | `oracle/gen_kimi_k3_edge_goldens.py`      | `src/kimi_k3.rs`      |
| DeepSeek V4.1 | `deepseek_v41_edge_goldens.json` | `oracle/gen_deepseek_v41_edge_goldens.py` | `src/deepseek_v41.rs` |
| Llama 3       | `llama3_edge_goldens.json`       | `oracle/gen_llama3_edge_goldens.py`       | `src/llama3.rs`       |
| MiMo-V2       | `mimo_v2_edge_goldens.json`      | `oracle/gen_mimo_v2_edge_goldens.py`      | `src/mimo_v2.rs`      |
| GLM-5         | `glm5_edge_goldens.json`         | `oracle/gen_glm5_edge_goldens.py`         | `src/glm5.rs`         |
| Hy4-preview   | `hy4_edge_goldens.json`          | `oracle/gen_hy4_edge_goldens.py`          | `src/hy4.rs`          |
| Hy4 VL        | `hy4_vl_edge_goldens.json`       | `oracle/gen_hy4_vl_edge_goldens.py`       | `src/hy4.rs`          |
| Muse Spark    | `muse_spark_edge_goldens.json`   | `oracle/gen_muse_spark_edge_goldens.py`   | `src/muse_spark.rs`   |
| Qwen 3.8      | `qwen38_edge_goldens.json`       | `oracle/gen_qwen38_edge_goldens.py`       | `src/universal.rs`    |

Each case carries either the reference token ids (`hf_ids` for HF-referenced
families, `ref_ids` for K3) or the exception the reference raised (`hf_error` /
`ref_error`), and an `err_*` case means the latter: a request the reference
refuses, which we must refuse too rather than render something plausible.

The reference differs per family: most use HF's `apply_chat_template`, while K3
ships no Jinja template, so its reference is the checkpoint's own
`encoding_k3.py`. The K3 generator cross-checks every case against
`apply_chat_template` before it writes, so a golden is never confirmed by the
path it pins.
Hy4 VL's is HF's `apply_chat_template` on the request as vLLM serves it:
each tool's keys in `FunctionDefinition` order, and list content as parts,
which the template writes in order with nothing between them.

Qwen 3.8 is the one split entry, because it has no fast path and Universal's
vocab is the repo's 11 MB `tokenizer.json`: the in-crate tests read only the
goldens' `reference` block (the pre-tokenizer regexes and the stop-token ids),
which needs no vocab, and `tests/qwen38_goldens.rs` replays the `cases` through
a real `Universal`, skipping when the checkpoint is not in the HF cache.

Regenerate after changing the reference, the encoder, or the case list:

```bash
python testdata/oracle/gen_kimi_k3_edge_goldens.py
python testdata/oracle/gen_llama3_edge_goldens.py
python testdata/oracle/gen_mimo_v2_edge_goldens.py
python testdata/oracle/gen_glm5_edge_goldens.py
python testdata/oracle/gen_hy4_edge_goldens.py
python testdata/oracle/gen_hy4_vl_edge_goldens.py
python testdata/oracle/gen_muse_spark_edge_goldens.py
python testdata/oracle/gen_qwen38_edge_goldens.py
```

Add cases by editing the generator, never the JSON — it is the only record of
what each case is for.

## Vocab data provenance

The compiled-in vocab (`<family>.tiktoken.gz`) and special-token table
(`<family>_special.json`) for each tiktoken-family fast path (Kimi K2, DeepSeek
base, Llama 3, MiMo-V2, GLM-5, Muse Spark), plus the vendored `.jinja` chat
templates for Llama 3, MiMo-V2, GLM-5.3 and Muse Spark, are checked into
`tokenizer/crates/tokenizer-core/data/` rather than fetched at build time, as
are Hy4-preview's gzipped `tokenizer.json` and its template, and Hy4 VL's
template. `oracle/gen_tokenizer_data.py` reproduces all of it from the same
public checkpoint each family's `build.rs` comment names, so the committed
content can be verified independently rather than trusted as an opaque blob:

```bash
GEN=testdata/oracle/gen_tokenizer_data.py
python $GEN                      # verify every family
python $GEN --family llama3      # verify one: its vocab and its templates
python $GEN --write              # regenerate
```

Gemma 4's two templates are not checked here — a live diff shows their
`raise_exception(...)` wording no longer matches Google's current template,
which would always read as a mismatch.
TODO(sealphie): reconcile with upstream. `git blame` traces the whole guard to
commit `90100d197ab3` (PR #91688), which vendored a "2026-07-09 canonical"
Google template as an incidental part of an unrelated multimodal PR — the
guard didn't exist before that commit at all. Confirm whether Google's
template read this way then and has since changed, or the wording was
paraphrased while vendoring, then decide whether to update the committed
templates or add Gemma 4 here.

Fetching from `meta-llama/*` and `meta-models/*` repos needs an `HF_TOKEN`
with the license accepted; the other repos are ungated. Re-vendoring a vocab
needs nothing else of you: `build.rs` recompiles the blob, and
`FamilySpec::verify` re-checks the family's declared axes against it.

## DeepSeek V4.1

`deepseek-v4.1` selects DeepSeek V4.1 checkpoints, including the NVIDIA NVFP4
checkpoint. V4-Flash keeps the Universal route because nine added-token rows
differ. V4.1 shares the V3 BPE ranks and uses its own added-token flags.

The chat reference is `encoding/encoding.py`. Native `deepseek_v41::Message`,
`DeepSeekV41ChatEncoder`, and `Tokenizer.encode_chat()` retain structured
content, join blocks with two newlines, and replace image blocks with
`<｜deepseek_image｜>`. A typed image placeholder is refused on every path,
including flattened borrowed request text, so images reach the renderer only as
image blocks through the native and Python entry points. Multipart orchestrator
ingress and image patch expansion are separate integrations.

Request controls are MAX Serve's, from
`max/python/max/pipelines/architectures/deepseekV41/reasoning_effort.py`.
Thinking mode defaults to a numeric reasoning effort of 75. The renderer accepts
integers 1–100 and the names `minimal` and `low` (50), `medium`, `high` and
`xhigh` (75), and `max` and `ultra` (100), mapped as DeepSeek's API maps them;
`none` selects chat mode. Other values, including booleans and floats, return
invalid-request code 5 with a message that names `reasoning_effort` and lists
the accepted values. Every other refusal also records a message for the
client's 400. When `thinking` or `enable_thinking` is
present, thinking is on if either is truthy; with neither, it is on. A request's
`thinking_mode` is ignored, as in MAX, which is what lets the orchestrator's
`thinking_mode: enabled | disabled` ride along with a flag. Tools and
`response_format` attach to the first message, which becomes an empty system
message when the conversation does not open with one.
`add_generation_prompt=False` omits the final generation transition; transitions
before assistant history remain. The shipped Jinja template differs from this
Python encoder, so the live HF parity matrix tests V4.1 text and decode; chat is
checked against the Python encoder goldens.

`DeepSeekV41Encoder` encodes rendered text and reports the pinned
`tokenizer.json` SHA-256 for MAX's digest gate.
`engram::deepseek_v41_token_map()` returns the 129,280-row map into 99,092
compressed ids once per process. The Python generator checks its int32
little-endian digest, and Rust compares every byte against that golden.

Regenerate V4.1 goldens with the checkpoint's reference source and official
tests:

```bash
python testdata/oracle/gen_deepseek_v41_edge_goldens.py \
  --encoding /path/to/encoding/encoding.py \
  --official /path/to/encoding/tests
```

`deepseek_v41_image_part_goldens.json` holds chat messages with image parts and
the ids MAX Serve's V4.1 tokenizer gives them, which `src/deepseek_v41.rs`
checks the wire path against. It takes the same reference source:

```bash
python testdata/oracle/gen_deepseek_v41_image_part_goldens.py \
  --encoding /path/to/encoding/encoding.py
```

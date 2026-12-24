# Tokenizer parity harness (live HF oracle)

Validates our chat encoders/decoders against the authoritative reference:
HuggingFace `transformers` `apply_chat_template(..., tokenize=True)`,
`tokenizer.encode(...)`, and `tokenizer.decode(...)`. A tokenizer that overrides
`encode` is called with no kwargs; the rest take `add_special_tokens=False`.

Runs in CI via the `tokenizer-golden-parity` workflow (on `tokenizer/**` PRs, a
daily cron, and manual dispatch). It needs `transformers` plus network; the
enumerated models are all non-gated, so no HF auth token is required. Pin
`transformers` to MAX Serve's range (`>=5.0.0,<5.3.0`); `apply_chat_template`
and `decode` behavior varies across major versions, so an unpinned install
reports spurious divergences. `jinja2` is an optional `transformers` extra but
required here — `apply_chat_template` needs it, and without it every chat case
silently skips (the harness now fails loudly if it is missing). Install the
rest of the list too — it mirrors what CI installs, and several checkpoints'
own tokenizer classes import from it (Kimi's `tokenization_kimi.py` imports
`tiktoken` and `tokenizers`). Leave one out and `AutoTokenizer` cannot
construct those models, so they skip locally while CI still runs them. Run it
locally on demand with:

```bash
pip install 'transformers>=5.0.0,<5.3.0' jinja2 tokenizers sentencepiece \
  protobuf tiktoken blobfile
make test-tokenizer-parity
```

Restrict to specific models by setting `TOKENIZER_PARITY_MODELS` to `name`
values from `models.json`:

```bash
TOKENIZER_PARITY_MODELS='kimi-k2.5,deepseek-v3,Qwen/Qwen3-8B' make test-tokenizer-parity
```

## Layout

This is the shared fixtures home for the tokenizer crates. The
`tokenizer-testdata` crate resolves these paths so the parity harness and the
`tokenizer` benches read the same files:

- `corpus.jsonl` — curated input-only text plus OpenAI-shaped chat/tool-call
  cases.
- `models.json` — the parity model matrix (`name`, HF `repo`, dispatch `modes`).
- `agentic/*.txt` — real agentic-coding sessions; bench workloads, also replayed
  as text-parity cases.
- `chat/*.json` — conversation/tool fixtures; bench workloads, also adapted into
  chat-parity cases.
- `oracle/hf_oracle.py` — the HF reference oracle. `oracle/gen_corpus.py`
  regenerates `corpus.jsonl`; each `oracle/gen_*_edge_goldens.py` regenerates
  one family's offline goldens under `crates/tokenizer-models/testdata/`.

## How it works

- `oracle/hf_oracle.py` loads each model's `AutoTokenizer` once and serves
  encode/decode requests over a JSON-line protocol.
- `tokenizer/crates/tokenizer-models/tests/live_hf_parity.rs` is an opt-in Rust
  test that sends every fixture to the oracle and asserts the native Rust API's
  text encode, chat encode, and streaming decode match HF exactly. Fast families
  are tested through normal dispatch; selected fast-family repos are also tested
  through forced Universal fallback.
- Every selected model and mode must construct and compare real text/decode
  references. Missing artifacts or oracle failures fail the selected run.

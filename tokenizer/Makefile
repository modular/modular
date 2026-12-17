# Blobs too large for git. Same URLs and SHAs as `//MODULE.bazel`'s `http_archive`s.
DATA_DIR        := crates/tokenizer-core/data
GEMMA4_SHA      := 1d63b46f96a91f190dd86d633791016f5168b59abcea324b0bbeb2776cb446f3
GEMMA4_URL      := https://modular-bazel-artifacts-public.s3.amazonaws.com/artifacts/gemma4-tokenizer/2/$(GEMMA4_SHA)/gemma4-tokenizer.tar.gz
QWEN35_SHA      := cbeb10a1d2f0a873a47e137c0a3d4bf95d2308b8621b57480814f2f81bf10d2e
NEMOTRON35L_SHA := 9649a6d383b5c2ea07257f83e954485d04b4e677455037acbe1ae4ce41cf0d9d
NEMOTRON35L_URL := https://modular-bazel-artifacts-public.s3.amazonaws.com/artifacts/nemotron-35-lightning-tokenizer/1/$(NEMOTRON35L_SHA)/nemotron-35-lightning-tokenizer.tar.gz
QWEN35_URL      := https://modular-bazel-artifacts-public.s3.amazonaws.com/artifacts/qwen35-tokenizer/1/$(QWEN35_SHA)/qwen35-tokenizer.tar.gz

# The tokenizer crates in the repo's Cargo workspace, which cargo builds from
# the repo root; a bare `cargo test` here would test every member.
PACKAGES := -p bpe -p mo-tokenizer -p tokenizer-core -p tokenizer-models -p tokenizer-pyo3 -p tokenizer-testdata

.PHONY: help test test-tokenizer-parity data tables check-tokenizer-data \
	bench-native-vs-reference bench-startup bench-encode bench-noise-floor

help: ## List targets; see docs/benchmarks-and-verification.md for the full guide
	@grep -hE '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
	  | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-32s\033[0m %s\n", $$1, $$2}'
	@echo ""
	@echo "  Full guide (env vars, what each layer proves): docs/benchmarks-and-verification.md"

data: $(DATA_DIR)/gemma4_tokenizer.json.gz $(DATA_DIR)/qwen35_tokenizer.json.gz $(DATA_DIR)/nemotron_35_lightning_tokenizer.json.gz  ## Fetch the externally hosted vocabularies `make tables` compiles

# MiniMax-M3 registers from a descriptor in max_private, with its vocabulary.
MINIMAX_M3_DIR := ../max_private/minimax_m3/tokenizer_family/testdata

tables: data  ## Compile every family's tables from the vendored vocabularies into test-tables/, for tests
	cargo run --release -p tokenizer-testdata --bin compile_test_tables -- test-tables $(DATA_DIR)
	if [ -d $(MINIMAX_M3_DIR) ]; then \
	  cargo run --release -p tokenizer-testdata --bin compile_test_tables -- --tiktoken minimax_m3 \
	    $(MINIMAX_M3_DIR)/minimax_m3.tiktoken.gz $(MINIMAX_M3_DIR)/minimax_m3_special.json test-tables; \
	fi

# $(1) url, $(2) sha256. Verified before extracting, so no half-written blob.
define fetch_blob
	@mkdir -p $(DATA_DIR)
	tarball=$$(mktemp) \
	  && curl -fsSL -o "$$tarball" $(1) \
	  && echo "$(2)  $$tarball" | shasum -a 256 -c - \
	  && tar -xzf "$$tarball" -C $(DATA_DIR) \
	  && rm -f "$$tarball"
endef

$(DATA_DIR)/gemma4_tokenizer.json.gz:
	$(call fetch_blob,$(GEMMA4_URL),$(GEMMA4_SHA))

$(DATA_DIR)/qwen35_tokenizer.json.gz:
	$(call fetch_blob,$(QWEN35_URL),$(QWEN35_SHA))

$(DATA_DIR)/nemotron_35_lightning_tokenizer.json.gz:
	$(call fetch_blob,$(NEMOTRON35L_URL),$(NEMOTRON35L_SHA))

# Separate from `data`: re-verifies the in-git tiktoken-family blobs
# (kimi_k2/deepseek_base/llama3) against their live HF source via
# `gen_tokenizer_data.py`. Needs network and an `HF_TOKEN` with the Llama license
# accepted, so it's not a prerequisite of `data`/`test` -- those must stay
# usable offline.
check-tokenizer-data: ## Verify the vendored vocab/special-token data against its live HF source
	python3 testdata/oracle/gen_tokenizer_data.py

test: tables
	cargo test $(PACKAGES)

test-tokenizer-differential: tables ## Native fast paths vs HF, in process
	@echo "🧪 Running the in-process HF differential..."
	cargo test --release -p tokenizer-models --test hf_differential -- --nocapture
	cargo test --release -p tokenizer-models --test kimi_differential -- --nocapture
	cargo test --release -p tokenizer-models --test python_repr -- --nocapture
	cargo test --release -p tokenizer-core --lib scheme::tests -- --nocapture
	@echo "✅ Differential completed"

# Live HF parity: drives the native Rust API through a Python HF oracle
# subprocess and compares token IDs. Drives the `cargo test` inside
# tokenizer-models/tests/live_hf_parity.rs (gated by TOKENIZER_RUN_LIVE_PARITY=1).
# The workflow at //.github/workflows/tokenizerGoldenParity.yaml runs this
# per-shard after pre-warming HF for the shard's models.
test-tokenizer-parity: tables ## Run live tokenizer parity (corpus vs HF oracle)
	@echo "🧪 Running live tokenizer parity (corpus vs HF oracle)..."
	TOKENIZER_RUN_LIVE_PARITY=1 \
	TOKENIZER_PARITY_PYTHON=$${TOKENIZER_PARITY_PYTHON:-python3} \
	cargo test -p tokenizer-models --test live_hf_parity test_live_hf_parity -- --nocapture
	TOKENIZER_RUN_LIVE_PARITY=1 \
	TOKENIZER_PARITY_PYTHON=$${TOKENIZER_PARITY_PYTHON:-python3} \
	cargo test -p tokenizer-models --test kimi_differential -- --nocapture
	@echo "✅ Differential parity completed"

# Native fast paths vs the references they replace (Universal + Python HF), across
# text, decode and chat shapes, for every enrolled model with cached artifacts.
# BENCH_MODELS=<substr,...> narrows the sweep; BENCH_QUICK=1 trims it to a smoke check.
BENCH_OUT ?= /tmp/tokenizer-bench
BENCH_FILTER ?= ^(encode/.*/all_on/15K|encode/qwen3[.]5/all_on/han60K|segment_encode/gemma4/15K)$$
BENCH_BASELINE ?= current
BENCH_FAMILIES ?= deepseek-v3 gemma4 glm5 kimi-k2 kimi-k2.5 kimi-k3 llama3 mimo-v2 qwen3.5
BENCH_REPEATS  ?= 7

bench-startup: tables ## Time each family's first use in a fresh process (median of BENCH_REPEATS)
	@cargo build --release -q -p tokenizer-core --example startup
	@case "$(BENCH_REPEATS)" in *[!0-9]*|0|"") \
	  echo "BENCH_REPEATS must be a positive integer" >&2; exit 2;; esac; \
	tmp=$$(mktemp); trap 'rm -f "$$tmp"' EXIT HUP INT TERM; \
	for fam in $(BENCH_FAMILIES); do \
	  : > "$$tmp"; repetition=0; \
	  while [ $$repetition -lt $(BENCH_REPEATS) ]; do \
	    FAST_TOKENIZER_TABLES_DIR=$(CURDIR)/test-tables \
	      ../target/release/examples/startup "$$fam" >> "$$tmp" || exit; \
	    repetition=$$((repetition + 1)); \
	  done; \
	  python3 testdata/bench/startup_summary.py \
	    --family "$$fam" --repetitions $(BENCH_REPEATS) "$$tmp" || exit; \
	done; \
	rm -f "$$tmp"; trap - EXIT HUP INT TERM

bench-encode: tables ## Serial encode table, rendered from criterion's own estimates
	python3 testdata/bench/criterion_report.py --clear-run '$(BENCH_BASELINE)'
	cargo bench -q -p tokenizer-core --bench optimization_audit -- \
	  '$(BENCH_FILTER)' --save-baseline '$(BENCH_BASELINE)'
	python3 testdata/bench/criterion_report.py --run '$(BENCH_BASELINE)' \
	  --filter '$(BENCH_FILTER)' --markdown

bench-noise-floor: tables ## Same binary twice; prints the floor below which nothing is adjudicable
	@echo "Run this on a quiet host -- a busy one reports its own contention."
	python3 testdata/bench/criterion_report.py --clear-run floorA
	cargo bench -q -p tokenizer-core --bench optimization_audit -- \
	  '$(BENCH_FILTER)' --save-baseline floorA
	python3 testdata/bench/criterion_report.py --clear-run floorB
	cargo bench -q -p tokenizer-core --bench optimization_audit -- \
	  '$(BENCH_FILTER)' --save-baseline floorB
	python3 testdata/bench/criterion_report.py --filter '$(BENCH_FILTER)' \
	  --run floorB --compare floorA --noise-floor

bench-native-vs-reference: tables ## Benchmark every native fast path against Universal + Python HF
	@mkdir -p "$(BENCH_OUT)"
	@echo "🏁 Rust: native vs Universal..."
	@HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
	  cargo bench -p tokenizer-models --bench native_vs_reference \
	  > "$(BENCH_OUT)/rust.log"
	@cat "$(BENCH_OUT)/rust.log"
	@echo "🏁 Python: HF AutoTokenizer..."
	@python3 testdata/bench/hf_autotokenizer_bench.py \
	  $${BENCH_QUICK:+--quick} $${BENCH_MODELS:+--models $$BENCH_MODELS} \
	  > "$(BENCH_OUT)/python.log"
	@cat "$(BENCH_OUT)/python.log"
	python3 testdata/bench/merge_bench.py \
	  --expect-impl native --expect-impl hf-python \
	  "$(BENCH_OUT)/rust.log" "$(BENCH_OUT)/python.log"
	@echo "✅ Raw JSON in $(BENCH_OUT); add --markdown to merge_bench.py for a PR table"

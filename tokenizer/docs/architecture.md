# Tokenizer architecture

Every fast-path family in the `tokenizer` crate is one type, `Tokenizer`,
configured along five axes and declared as one `FamilySpec` const in one file
under `src/families/`. Nothing else about a family is special-cased:
`Tokenizer::from_spec` is the only constructor production uses, and it reads
the axes rather than knowing any family's name.

Bringing up a checkpoint therefore means naming five choices and letting the
build check them against the artifact. An optimization landed on a shared
component reaches every family that shares it, which is most of what the
rebuild below was.

## Why the rebuild

The five axes existed before; the machinery *under* them did not. Each engine
owned its own vocabulary layout, hash, cache and thread-locals, so a lever
pulled for one family was invisible to the other, and a pre-token cost a
per-byte FNV chain, a linked-list LRU probe and a thread-local fetch before
any merge happened. The numbers below measure pulling those out into shared
components: one hash, one row table, one pair table, one memo, one workspace.

Serial throughput on one core, 15 KB of the agentic corpus, Apple M5 Pro
(criterion mid-estimates; method and caveats in
[benchmarks and verification](benchmarks-and-verification.md#serial-encode)):

| family        | before | after | change |
|---------------|-------:|------:|-------:|
| `kimi-k3`     |    385 |   619 |  1.61x |
| `deepseek-v3` |    116 |   575 |  4.95x |
| `qwen3.5`     |    249 |   571 |  2.29x |
| `llama3`      |    272 |   539 |  1.98x |
| `gemma4`      |    137 |   414 |  3.03x |
| `qwen3.5` Han |   24.1 |  37.0 |  1.54x |

Time to first constructor call fell with it, because every table an engine
indexes is now compiled at build time rather than parsed at first use: 51x for
Qwen, 109x for Gemma, 3.3-4.0x for the four tiktoken families. The figures are
in [startup](benchmarks-and-verification.md#startup).

## The five axes

They mirror the five components of a HuggingFace `tokenizer.json`, so an
artifact maps onto them one-to-one, and a checkpoint that declares something
we do not implement is a build error naming the field rather than a silent
approximation.

| axis       | artifact component | what it decides                              | values today                                             |
|------------|--------------------|----------------------------------------------|----------------------------------------------------------|
| Normalizer | `normalizer`       | what a text segment becomes before it is cut | `None`, `Nfc`, `Metaspace`                               |
| Segmenter  | `pre_tokenizer`    | where the text is cut into pieces            | `Scheme` (a pattern plus the scanner for it), `Words`    |
| Engine     | `model`            | how a piece becomes ids                      | `Backtracking`, `Applicative` (`Bytes` or `Chars` path)  |
| Decoder    | `decoder`          | what turns an id back into bytes             | `RAW`, `SENTENCEPIECE` (`ByteFallback` then `Metaspace`) |
| Specials   | `added_tokens`     | which literals bypass all of the above       | the artifact's table, plus this family's re-spellings    |

`Tokenizer` holds those five plus two things that are no family's business:
whether pieces may be memoized (it changes no id either way), and the parallel
plan derived from this family's measured serial rate.

### The registry

`src/families/mod.rs` lists every spec once, in `FAMILIES`. Dispatch, the
scheme differentials and `optimization_audit` all read that list, so a family
registered there reaches them without an edit anywhere else. Order is dispatch
precedence, which is what resolves the Kimi generations — `k2.5` and `k2.7`
both contain `k2`, so two rules match and the list decides — and Hy4, where
`hy4-fp8` also starts with Hy4-preview's `hy4-`.

Each family is a point in that space, and this table is the registry:

| spec (`name`)                    | normalizer  | segmenter             | engine                  | decoder         |
|----------------------------------|-------------|-----------------------|-------------------------|-----------------|
| `KIMI_K3` (`kimi-k3`)            | `None`      | `Scheme::KIMI`        | `Backtracking`          | `RAW`           |
| `KIMI_K25` (`kimi-k2.5`)         | `None`      | `Scheme::KIMI`        | `Backtracking`          | `RAW`           |
| `KIMI_K2` (`kimi-k2`)            | `None`      | `Scheme::KIMI`        | `Backtracking`          | `RAW`           |
| `DEEPSEEK_V41` (`deepseek-v4.1`) | `None`      | `Scheme::DEEPSEEK_V3` | `Backtracking`          | `RAW`           |
| `DEEPSEEK_V3` (`deepseek-v3`)    | `None`      | `Scheme::DEEPSEEK_V3` | `Backtracking`          | `RAW`           |
| `DEEPSEEK_V32` (`deepseek-v3`)   | `None`      | `Scheme::DEEPSEEK_V3` | `Backtracking`          | `RAW`           |
| `DEEPSEEK_R1` (`deepseek-v3`)    | `None`      | `Scheme::DEEPSEEK_V3` | `Backtracking`          | `RAW`           |
| `QWEN35` (`qwen3.5`)             | `Nfc`       | `Scheme::QWEN35`      | `Applicative` (`Bytes`) | `RAW`           |
| `GEMMA4` (`gemma4`)              | `Metaspace` | `Words`               | `Applicative` (`Chars`) | `SENTENCEPIECE` |
| `LLAMA3` (`llama3`)              | `None`      | `Scheme::LLAMA3`      | `Backtracking`          | `RAW`           |
| `MIMO_V2` (`mimo-v2`)            | `Nfc`       | `Scheme::QWEN2`       | `Backtracking`          | `RAW`           |
| `GLM5` (`glm5`)                  | `None`      | `Scheme::LLAMA3`      | `Applicative` (`Bytes`) | `RAW`           |
| `HY4_VL` (`hy4-vl`)              | `None`      | `Scheme::DEEPSEEK_V3` | `Applicative` (`Bytes`) | `RAW`           |
| `HY4` (`hy4`)                    | `None`      | `Scheme::DEEPSEEK_V3` | `Applicative` (`Bytes`) | `RAW`           |
| `MUSE_SPARK` (`muse-spark`)      | `None`      | `Scheme::O200K`       | `Applicative` (`Bytes`) | `RAW`           |

Fifteen specs over ten compiled blobs. The three Kimi generations share one
blob and differ only in `SpecialsSpec::overrides` — K3 re-spells eighteen ids on
K2's merge table. DeepSeek's three entries share a blob and carry the same
`name`; only `DEEPSEEK_V3` has a dispatch rule, which admits V3-line names
alone, because such a name may mean any of the three and it is the chat
framing's flavor that decides. Hy4 VL shares Hy4-preview's blob and overrides
21 ids: image and video markers where the preview has placeholders, and the
preview's grounding markers respelled as special placeholders. A generation is
a const, not a vocabulary.

### Registered families

A family whose vocabulary, templates or name must not ship with the library is
a JSON descriptor instead of a const: the serde form of `FamilySpec`.
`tokenizer_core::families::descriptor` registers one with `register_json` or
`register_file`, which resolves template files beside the descriptor. On the
first lookup of any family it also registers every `*.json` in the directory
`FAST_TOKENIZER_FAMILIES_DIR` names. A registered spec detects, loads and
renders as a built-in one, because every reader reads only the spec. A
descriptor can name only a `Scheme` and the chat transforms this crate ships.

In `tokenizer-models`, `Family::detect` falls back to `Family::Registered`
for a registered spec with a chat spec. One generic encoder,
`template::TemplateEncoder` (`src/template.rs`), serves every template-framed
family: Gemma 4, Qwen 3.5+, GLM-5, Hy4 and the registered ones. The built-in
modules keep their message types, flavor detection and tests.

### Chat templates

A built-in family ships no chat template, only each template's SHA-256 in its
`TemplateSpec`, because some vendors' licenses make redistributing their
templates awkward. The template comes from the checkpoint: `max export` copies
it into the artifact, and without an artifact `dispatch` reads it from `model`
as a local directory or from the HF cache, as it finds tables. A checkpoint
template whose hash matches renders on the fast path. One that differs renders
too, unless the family cannot take another template or its encoder does not
build with it (a patch anchor is gone or the template does not compile), and
then Auto routes to Universal and `Route::template_divergence` says why. No
template at all routes to Universal under Auto, and `Route::without_template`
says why. Under `RequireOptimized` the same cases are errors, except a
differing template that the family can render, which keeps the fast path. A
registered family's descriptor carries its own template source, so it behaves
as before.

The vendored copies in `crates/tokenizer-core/data/` are test data.
`FAST_TOKENIZER_TEMPLATES_DIR` names them for tests, which stand them in for a
checkpoint that ships none, matched by hash.

`max export` writes a registered family's descriptor, every template inlined,
to `tokenizer/family.json`, beside the chat templates with the family's
patches applied. MAX, the cascade worker, the orchestrator and Mach register
that descriptor before they build the tokenizer, so a reader serves the family
without the package that registered it at export time.

### Normalizer

A sequence of steps rather than a monolith, so a checkpoint declaring a
sequence we have not shipped is a new slice rather than a new arm everywhere.
Every step checks whether it has anything to do before copying anything,
because the common prompt gives all of them nothing to do: text is already NFC
and a word is already a word.

`Nfc` reads the text and borrows it when it is already normalized.
`Metaspace`, the SentencePiece convention of writing a word start as U+2581,
maps characters to characters, so it moves no piece boundary and is applied
per piece, on a cache miss, instead of once per byte of input.

### Segmenter

A `Scheme` carries the checkpoint's own pattern *and* the scanner that stands
in for it. It describes the pattern's shape — where the contraction
alternative sits, how the letter run and punctuation class are spelled,
whether a leading alternative is hoisted — and *emits* the pattern it claims
to implement. A new pretokenizer shape adds a field naming the difference
rather than a branch on a family, and the scanner's tables are derived from
the fields by `const fn`, so a new field is a new table entry rather than new
scanner code.

`Words` is for a checkpoint whose declared pretokenizer its own normalizer
defeats. Gemma 4 declares `Split(" ")`, but its normalizer has already turned
every space into U+2581, so the split never matches and the engine would be
handed whole segments. `word_split` reads the boundaries back out of the
vocabulary.

### Engine

`Backtracking` is length-optimal and requires an id-topological vocabulary:
every merge's operands must have lower ids than its result. A vocabulary that
breaks that must use `Applicative`, which follows the checkpoint's own merge
ranks. Qwen 3.5+ has 27 violations, so this is a correctness choice and not a
speed one.

`Applicative` also implements HF's `ignore_merges`: a whole pre-token that is a
row encodes to that row before any merge runs. Only a whole pre-token: a piece
the cut makes out of a longer one still merges, so the check runs ahead of the
piece cache, which holds both. GLM-5 needs it for 893 rows its merges never
make. Its `tokenizer.json` is transformers' conversion of a tiktoken rank
table, so the build re-derives the converter's merge list from the in-git rank
file (`ConvertedTiktoken`) rather than vendoring the 20 MB file.

`Applicative` carries a `PiecePath` because the two decompositions give
different ids: `Bytes` for a vocabulary with a row for all 256 bytes, `Chars`
for one whose rows are whole multi-byte characters.

### Decoder

The steps a stored row goes through on the way back to bytes, named after the
HuggingFace decoder steps they stand for. `ByteFallback` resolves a `<0xHH>`
row to the byte it names; `Metaspace` substitutes a space for U+2581. Declared
rather than inferred, because neither fact is visible in an id, and checked:
the byte-fallback step against the compiled artifact's own flag, the metaspace
step against the normalizer that writes the marker.

The same steps drive `FamilySpec::vocabulary`, the flat byte table a grammar
backend masks over, so the table and the decoder cannot disagree.

### Specials

The checkpoint's added tokens, compiled into the blob — a tiktoken rank file
has nowhere to declare them, so the recipe reads them from `tokenizer.json` or
`tokenizer_config.json` — with this family's `overrides` layered on by id.

`Preserve` says which of them survive a `skip_special_tokens` decode. HF keeps
the ones a checkpoint marks `special: false`; the families whose vocabularies
carry no flags reach the same set by a name test, a name list, or the ids
outright.

## The shared components

These live in the `bpe` crate, under all five axes. Both engines are built on
the same ones, and a third would inherit them by implementing one trait.

**`Engine`** is the contract, and deliberately not a BPE one: it names a
vocabulary, a piece, a workspace and an output buffer, and says nothing about
merges, ranks or split tables. Callers hold a closed enum that implements it
by delegation rather than a `dyn Engine`, because the per-piece call is a
handful of nanoseconds and must inline.

**`hash`** is built for what a tokenizer actually hashes. A pre-token averages
4.1-4.7 bytes and is 16 bytes or shorter 99.9% of the time, so `Key` packs one
into two words that a 128-bit product folded to 64 bits mixes: two loads, a
multiply and an xor, against FNV's per-byte chain, which stood at 15-18% of
encode self time. It beats `foldhash` on this stream by 10% (13.47 µs against
14.84 over the same pieces), because `Hasher::write` takes a slice of unknown
length while this reads a piece already known to be short.

**`TokenTable`** is id to bytes, flat: one byte array and one start array, so
a row lookup is two loads and a slice and a decode walks memory in order. The
consumer-facing `Vocabulary` is a view over the same bytes the encoder emits
ids from rather than a second copy. Holes are allowed and a zero-length row
*is* the hole marker: a rank-priority vocabulary need not be dense, and an id
no row describes must decode to nothing rather than to another token's bytes.

**`TokenIndex`** is the reverse, bytes to id. The structure it replaces stored
hash to id and so needed a collision-free hash over the whole vocabulary:
three random 64-bit factors searched at build time, pinned, asserted at load,
carried in the serialized dictionary, and a re-vendored vocabulary that could
fail the build with "pick another hash factor". A hit is now verified against
the row it names, so a collision costs a probe rather than a wrong id, and
none of that machinery survives.

**`PairTable`** answers the one question both engines ask of their merge data:
given these two adjacent ids, is there a rule, and what does it produce? What
a *miss* touches is the shape that matters, because most of what a merge loop
asks is "no" and a merge table dwarfs any cache — Qwen's 247,587 merges fill
8 MB and Gemma's 514,906 fill 33, against a 2.7 MB per-core L2 share. So it is
two arrays, one byte of hash tag per slot and the entries. A miss reads only
tags, a sixteenth of the size, which stays in cache where the entries cannot.
This is `hashbrown`'s control-byte idea without the SIMD group scan, whose
width buys little at a load factor that keeps probe chains near one. A first
cut *without* the tag array — a flat array of entries, one cold line per probe
— came out slower than the `HashMap` it replaced, on exactly the workloads
where the table is biggest.

**`PieceCache`** is a memo in front of the merge loop, and the dominant lever,
because pre-tokens are Zipf-distributed: a 700 KB agentic corpus holds 2,108
distinct pieces, and its 1,024 most common cover 94-98% of all occurrences.
The two caches it replaces stood at 40-55% of encode self time, most of that
in the hash, the linked-list bookkeeping and the per-entry allocations. This
one is sized and shaped from the machine:

- A slot is an inline record (two key words, a packed header, the ids), so a
  hit is a compare and a copy, with nothing to allocate or free.
- A set is exactly one cache line's worth of slots, so a probe touches one
  line whatever the host's line size (4 ways at 128-byte lines, 2 at 64).
- The slot count comes from the per-core L2 share. An eighth of this host's
  2.7 MB is 341 KB, which at 32-byte slots is 8,192 — and 8,192 is the knee of
  the A/B curve (2,048 slots 914/783 MiB/s Kimi/Qwen, 4,096 1094/1067, 8,192
  1177/1149, 16,384 1222/1191). The last doubling buys 4% for twice the
  memory, which at one cache per thread is 9 MB across 18 workers. Floor 1,024
  slots, where the Zipf head still fits; ceiling 16,384, one doubling past the
  knee.

**`Workspace`** is the per-thread session an encode borrows: the piece cache
plus the scratch an engine fills and empties per piece. Each of those used to
live in a thread-local fetched *per piece*, a TLS lookup and a borrow flag per
four bytes of input. Now one fetch happens per top-level call and a
`&mut Workspace` is threaded down, which also makes the cache the caller's
rather than something an engine hides. The scratch is named for what it holds
(a symbol list, a candidate queue, a bit per byte position, an id buffer), not
for who holds it.

**`Host`** is what this machine is, read once per process, so sizes are
derived rather than written down. The staticlib ships without
`target-cpu=native` and runs on unmeasured machines: from one binary, a host
with 64-byte lines and 512 KB of L2 per core gets a different geometry from
one with 128-byte lines and 2.7 MB. Every field has a documented fallback and
a clamp, so a probe that cannot answer neither panics nor breaks the cache.

**`blob` and `artifact`** move every table an engine indexes out of process
start and into the build. `artifact` reads a checkpoint — a tiktoken rank file
or a `tokenizer.json` today — into one `Source`; `blob::compile` consumes only
`Source` and writes one versioned little-endian container per family, its
sections 64-byte aligned and `#[repr(C)]` with zerocopy derives. Loading is a
header check, a bounds check per section, and a cast, leaving the engine
pointing *into* the binary's read-only data. Sections are looked up by kind,
so one blob carries both engines' tables without either knowing the other's.
The one thing still copied is the three daachorse automata, whose state type
is private and so has no borrowed form to cast to.

**`bitmap` and `ascii`** are the segmenter's fast lane. Every arm of a
pretokenizer pattern is a run over byte classes plus a handful of context
rules, so over ASCII the run structure collapses to one question per adjacent
pair — do these two bytes belong to the same piece? — which is an 8x8 table
`AsciiRules` derives from the `Scheme` fields alone. The classifier answers it
for 64 bytes at once and leaves a `u64` whose set bits are the piece starts;
the loop walks the bits and applies per piece the four rules that need more
than a pair (the one-character prefix, the contraction, the `[\r\n]*` tail of
a punctuation run, and the whitespace arms that cut inside a run). The shape
is simdjson's, applied to a much smaller grammar. There is a portable SWAR
floor, an SSE2/AVX2 path on x86_64, and on aarch64 a path that skips the class
bitmaps entirely because NEON has no `movemask` and extracting eight of them
would cost eight reductions a block. Any piece that reaches a byte `>= 0x80`
goes to the per-codepoint scanner, the reference for everything this lane does
not decide.

**`word_split`** cuts on RAW text, before the metaspace rewrite, because that
rewrite maps one character to one character and so moves no boundary: raw cut
positions correspond one-to-one to normalized ones. Cutting first is what lets
the search for candidates be a two-byte `memchr` rather than a three-byte
compare at every position, and what lets the rewrite be paid per distinct word
rather than per byte of input.

**`row_spans`** proves the cuts a family's segmenter does not. A run of Han
under a regex with no CJK arm arrives as ninety bytes of one pre-token, past
every cache key and with a merge pass quadratic in its thirty symbols. Cut it
where the vocabulary says no merge can reach and each sub-piece is a word that
hits the cache. The argument is in the module docs and holds for both engines,
because *which* rank order the engine uses never enters it. An engine opts in
by answering `Engine::row_spans`, and may only do so when its symbols are the
piece's own bytes: a `Chars`-path vocabulary spells an out-of-alphabet byte as
the literal text `<0xHH>`, so it declines and keeps cutting with the segmenter
that knows its marker.

**`specials`** is a trie plus a first-byte prefilter. Text with no special in
it — the common case — is one `memchr`-class scan and no automaton work, and
the prefilter is exact because a match's first byte is always the first byte
of the special it spells.

## Where a family's tables come from

A family's blob is the same container whatever produced it, and
`tokenizer_core::tables` holds the one recipe per family that compiles it
from checkpoint files. A process installs a blob once per family through
`FamilySpec::install`, before the family first loads. The install maps the
file and checks it with `FamilySpec::verify`. A second install is accepted
only when it carries the same vocabulary and effective added tokens. Callers
find tables in this order:

1. The artifact. `max export` compiles `tokenizer/tables.blob` and binds its
   sha256 in `metadata.json`. MAX, the cascade worker, the orchestrator and
   Mach install it with `ArtifactTokenizer::with_tables` or
   `dispatch::install_tables`. A reader that already hashed the file skips
   the install's own pass over every byte.
2. The compile cache, for a caller with no artifact, such as `max serve
   --cascade` on a bare checkpoint, or Mach's grammar vocabulary.
   `dispatch::resolve_tables` compiles from the checkpoint's tokenizer files
   into `$MAX_SERVE_ARTIFACT_CACHE_DIR/tokenizer`. The file name holds the
   family, the sha256 of the files the recipe read, and the blob format
   version, so a changed checkpoint or format compiles anew. A cache miss
   costs about half a second, and a hit a few milliseconds.
3. `<name>.blob` in the first directory of `$FAST_TOKENIZER_TABLES_DIR` that has
   it, for tests. The variable is a path list, as `PATH` is, so a registered
   family's tables can sit outside the shared directory. The library carries no
   tables, so tests compile them from the vendored vocabularies in
   `tokenizer-core/data`: `make tables` writes `tokenizer/test-tables`, which
   the repo's `.cargo/config.toml` names, and Bazel tests read
   `//tokenizer/crates/tokenizer-core:test_tables` through `TEST_TABLES` in
   `//tokenizer:build_defs.bzl`. A family installs the file on first use.

A family with none of these has no tables. `FamilySpec::has_tables` says so,
and building its tokenizer panics. `dispatch::route` compiles them from the
checkpoint directory when it can find one, and otherwise routes the model to
Universal and says why in `Route::without_tables`. The pyo3 encoders raise
`RuntimeError` instead.

An artifact also carries `LICENSE`, the MAX License that covers the blob and
the other generated files, and `README.md`, which lists each file with its
license. Both are reserved names. `metadata.json` binds `LICENSE` by sha256,
so a changed, removed or moved `LICENSE` makes MAX, Mach and the orchestrator
refuse the artifact. The tables bump the artifact format to 4. A reader of
another format refuses the artifact and names the format changes since its
version.

## What every family inherits

Each item is correct by construction rather than by testing, which is what
makes it safe to share.

- **The piece caches and the whole-prompt cache.** The memo is of a pure
  function, (piece bytes, vocabulary) to ids. A `Key` is a *lossless* packing
  of a piece of at most 16 bytes, so equal key words and equal length mean
  equal bytes exactly, not probably; and every slot records the vocabulary it
  was written for, so two tokenizers sharing a thread cannot serve each
  other's ids. Pieces past either bound bypass the cache — 0.1% of an agentic
  stream.
- **Parallel encode.** `encode_text_only` fans out once an input's serial time
  reaches a measured multiple of what a fan-out costs. Chunking can never
  change an id, because every boundary is one the segmenter has *proven* safe;
  a segmenter that cannot promise one returns `None` and the encode stays
  serial. That is why the thresholds can be tuned freely, and why teaching
  `Words` one method gave Gemma 4 parallel encode with no new machinery.
- **The vocabulary-proven cut**, for any engine whose symbols are the piece's
  own bytes: a piece past the dense cache key is offered to `row_spans` before
  its merge pass.
- **The bitmap ASCII lane**, for every `Scheme`. Its tables are derived from
  the scheme's fields, so no family opts in or out.
- **The special-token scan, decode, counting and the differentials.**
  `count` is the same walk as `encode` with the ids dropped, and a test holds
  the two to the same number for every family.

The verification chain that makes the declarations trustworthy runs in four
links, each checked by a named test:

1. The spec matches the artifact. `FamilySpec::verify` compares the declared
   scheme's *emitted* pattern against the checkpoint's own by `regex_syntax`
   HIR, arm by arm, plus the normalizer, the engine and piece path, and the
   decoder steps. `every_family_spec_matches_its_artifact` runs it over the
   registry; `a_mis_declared_scheme_names_the_field_and_the_arm` pins that a
   near miss fails *by field*. Llama 3's scheme is Qwen's shape with marks
   left out of the letter arm, so declaring one for the other compiles, splits
   most English identically, and diverges only on a combining mark.
2. The scanner matches the pattern. `scheme_matches_regex_for_every_codepoint`
   and its short-string, random-string and full-vocabulary siblings compare
   *pieces*, for every distinct scheme.
3. The fast lane matches the scanner.
   `classifiers_agree_with_the_scalar_reference` holds every SIMD and SWAR
   path to the same answer as a byte loop over the rules.
4. The ids match HuggingFace. `hf_differential` runs the real `tokenizers`
   crate over the checkpoint's own `tokenizer.json`, in process, at a scale no
   subprocess oracle can reach.

## Bringing up a new family

1. Drop the artifact in `crates/tokenizer-core/data/` and compile it in
   `build.rs` (or add the `http_archive` plus the `genrule` that stages it, as
   Gemma 4 and Qwen 3.5+ do).
2. Write `src/families/<name>.rs`: one `FamilySpec` const — the five axes,
   the model-name spellings that select it, and the SHA-256 of each chat
   template it serves. Vendor the templates in `data/` as test data.
   If the checkpoint's pattern matches an existing `Scheme`, reuse it; if it
   differs, add a `Scheme` field naming the difference rather than a branch on
   the family.
3. Add the const to `FAMILIES` in `src/families/mod.rs`, and the model to
   `testdata/models.json` — see
   [adding a model](benchmarks-and-verification.md#adding-a-model).
4. `cargo test` verifies the declaration against the artifact and runs every
   differential over it; `cargo bench --bench optimization_audit` benchmarks
   it. Neither needs an edit of its own.

There is no step for parallel encode, the piece caches, the special-token
scan, decode, counting or the chunked-encoding differentials. A spec inherits
all of them.

### Correct first, fast second

Each axis has a faithful, slower tier and one or more fast tiers, and a fast
tier is a *refinement whose declaration the build checks*. A new family runs
on the faithful tier and is correct on day one; the fast tier is added later,
against a reference that already exists.

For the segmenter: the checkpoint's regex is the faithful tier, `Scheme` plus
the per-codepoint scanner is the first refinement, and the bitmap lane is the
second. Each is verified against the one above it by the tests in the chain
above, so "the scanner implements the regex" and "the regex is the
checkpoint's" compose into one checked claim.

### Adding an engine or an artifact format

Both are deliberately one-file changes.

- **An engine** implements `Engine` and gains a `compile` arm and an
  `AnyEngine` variant. It touches no reader, no segmenter, no cache and no
  parallel code. Unigram (Viterbi over a lattice) and WordPiece
  (longest-match-first) are the intended next implementors.
- **A format** implements `ArtifactReader`, producing the same `Source` that
  `blob::compile` already consumes; SentencePiece's protobuf and Mistral's
  tekken are the intended next readers. Nothing downstream moves, and nothing
  is guessed: a flag the engines do not implement — `dropout`, a
  continuing-subword prefix, an unknown token byte fallback
  cannot cover — is a build-time error naming the flag, because each silently
  changes which ids the reference emits and a vocabulary wrong on 2% of its
  rows passes an English corpus green.

## What is deliberately not shared, and known limits

- **Chat framing.** `tokenizer-models` keeps a module per family, because
  framing is logic and not data: role rendering, tool-call spelling and
  template flavors genuinely differ. Dispatch is not duplicated with it:
  `Family::detect` is the registry's `FamilySpec::detect` over the registry's
  own match rules, and each framing holds the `&'static FamilySpec` whose
  tokenizer it encodes with, so the vocabulary, the special ids and what a
  decode keeps are one field access.
- **`mo-tokenizer`'s model list.** The debugging CLI keeps its own five-entry
  table, with snake_case and legacy alias spellings dispatch does not accept.
  It is a stdin/stdout shim for reproducing a stream by hand, not a production
  surface, and its list is deliberately a subset.
- **Counting on the applicative engine.** `count_piece` there is `O(encode)`
  rather than a merge-counting walk, so no count can make a byte-versus-char
  decision that encode did not.
- **The Han regime stays merge-bound.** Qwen's `[\p{L}\p{M}]+` arm does not
  isolate Han the way o200k and Kimi do, so Chinese arrives as very long
  pre-tokens. `row_spans` roughly doubles it, and the rest is the automaton
  walk over the piece plus the merge passes over sub-pieces the cache cannot
  help with — see [the long-piece
  cut](benchmarks-and-verification.md#the-long-piece-cut-measured-on-han). A
  pattern with a CJK arm would do better, and that is not ours to change.
- **The Bazel runfiles gap.** `tokenizer-testdata` resolves fixture paths
  through `env!("CARGO_MANIFEST_DIR")` and `../../testdata`, which finds the
  corpus under cargo but not in the Bazel runfiles layout. The tests that need
  the agentic corpus therefore run under `cargo test`, not `bazel test`. A
  runfiles-aware path resolver is the fix and is still open.

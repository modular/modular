# Design principles

Mach's crate boundaries and architectural invariants are real design decisions,
not organizational accidents. Code that crosses a boundary (puts scheduling
policy in the executor, re-derives a cache hash instead of reusing the shared
one, assumes a GPU handle can be dropped on any thread) is a design violation
even if it compiles and passes tests, and this applies as much to a one-line
change in an existing function (a cache-key derivation, an arithmetic bound, a
resource-release order) as to a new module: size is a poor predictor of design
risk here. Read this document before writing or modifying code in `max/mach/`,
before reviewing a `max/mach/` PR, and before deciding which crate a behavior
belongs in, except for changes the
[trivial-change exemption](#trivial-change-exemption) below covers.

This document is an authoritative navigation checklist, not a replacement for
its sources: [`max/mach/AGENTS.md`](../AGENTS.md) (crate map, hard constraints,
documentation rule) and [`max/mach/docs/architecture.md`](architecture.md)
(component ownership, system map, startup/request lifecycle) remain the
tracked contracts. Some ownership boundaries here are explicitly provisional:
`architecture.md` itself describes staging boundaries whose responsibilities
may move into shared MAX APIs over time, so treat a specific claim as a
pointer to re-verify against current source, not a permanent fact.

## Crate ownership boundaries

One cargo workspace under `max/mach/crates/`. Putting a behavior in the wrong
crate is the most common boundary violation, not just picking a plausible
crate name, but naming the actual trait/data contract crossed and which
component/thread mutates the resulting state.

| Crate                | Owns                                                                                                                                                                                                                                                                                      | Does not own                                                                                                                                                                                                                                                |
|----------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| `engine-core`        | Shared contracts/value types (incl. GPU-facing traits and MAX RAII handle types), the model registry, reusable host helpers (media ingestion/validation) and test fakes                                                                                                                   | Concrete scheduling policy or model-executor implementations: it defines the executor trait seam and the policy's state and decision types, not their logic                                                                                                 |
| `engine-kv`          | KV cache: the pure `pool` bookkeeping module (huge-page geometry, leaves, prefix index, eviction, recurrent rungs), the device adapter over one arena (leaf views, a zero-leaf cache for diffusion), per-step metadata, and the external-tier (dKV) seam                                  | Request-selection policy (that's `engine-sched`, which shares one `Arc<UnifiedKvCache>` with the executor; only the executor touches leaf views)                                                                                                            |
| `engine-sched`       | Request lifecycle/result advancement (`RequestManager`, `Requests`), logical scheduling policy, physical batch construction (`Scheduler` materializing `ReadyBatch`), grammar and speculative state                                                                                       | Running the model forward pass (`engine-rt`): policy decisions and batch materialization are distinct boundaries even within this one crate                                                                                                                 |
| `engine-rt`          | MAX `RuntimeBridge`, executor, sampler, graph capture, overlap, spec adapters, vision, diffusion, EP executors                                                                                                                                                                            | Request admission/selection as a policy (`engine-sched` decides what runs; the executor consumes completed batches without consulting the queue), though runtime capability reporting/validation does affect which requests *can* run                       |
| `engine-driver`      | `Engine`: owns the runtime bridge, cache, executor and scheduler objects plus the loop/lifecycle/shutdown: composition and coordination, not just "the loop"                                                                                                                              | Implementing the underlying scheduling policy, KV allocation, or execution mechanisms it coordinates                                                                                                                                                        |
| `engine-server`      | gRPC ingress: validates requests, submits via `EngineHandle`, streams tokens back, detects client disconnect and triggers cancellation to free KV slots promptly; also the bounded async wrapper around CPU media preprocessing (including overload admission before scheduler admission) | Scheduler-state mutation, scheduling policy, or GPU execution: it's a thin transport layer around those, not a place to add business logic, but request-handling mechanics (validation, streaming, cancellation) are explicitly its job, not a misplacement |
| `engine-cli`         | Flag parsing, model registry/configuration resolution, building an `Engine`, serving through signals                                                                                                                                                                                      | Reusable engine algorithms: "process composition," not logic that belongs in a library crate                                                                                                                                                                |
| `multimodal`         | Pure, model-shaped layout/prefix-cache functions; header-only image-dimension reads and format validation (`decode.rs`); MP4 metadata and video sampling/timestamp math                                                                                                                   | Pixel decoding/resampling, GPU work, transport, FFI: parsing encoded-media *metadata* is in scope, decoding *pixels* is not                                                                                                                                 |
| `vision-preprocess`  | CPU image **and sampled-video** decode/preprocessing (MP4/H.264 demux included), deliberately GPU-free and libmax-free                                                                                                                                                                    | GPU work of any kind                                                                                                                                                                                                                                        |
| `engine-safetensors` | Loading (mmap), per-tensor adaptation (rename/drop/reinterpret dtype), and weight-contract validation against the MEF's declared weights                                                                                                                                                  | Model graph computation/export (MAX's job): Mach currently owns real weight-handling logic here, this is not a thin pass-through                                                                                                                            |
| `engine-spec-step`   | The logical Mach↔MAX speculative-decoding data contract and its validation                                                                                                                                                                                                                | Draft generation, verification, or acceptance sampling (MAX's job)                                                                                                                                                                                          |
| `engine-telemetry`   | Observes request behavior: timing (`RequestTracker` derives timings independently of emission), metrics, tracing, the Prometheus endpoint                                                                                                                                                 | Deciding scheduling, admission, or model results: it watches, it doesn't decide                                                                                                                                                                             |

This table is a subset, not the full crate map (see `max/mach/AGENTS.md` for
that): an omitted crate isn't automatically fine to guess about, check the
real one.

## "Mach" is not one monolith

Scope the boundary to the right layer. The common mistake isn't picking the
wrong crate from the table above; it's assuming "Mach doesn't own X" when X
is actually owned by a *different* crate under `max/mach/` than the one you're
editing.

- Front-end request parsing already exists in `max/mach/`, just not in
  `engine-*`. `encoder-request` turns raw OpenAI chat-completion bytes into a
  parsed request plus its referenced media (pure, I/O-free). `encoder-service`
  is the composition root that binds a model to its tokenizer/chat-template
  and vision config. If you're adding OpenAI-shape parsing or chat-template
  logic, check whether it belongs in one of these crates before assuming it
  must go in `orchestrator/`.
- The serving engine core (`engine-core`/`engine-sched`/`engine-rt`/
  `engine-driver`/`engine-server`) still should not reimplement front-end
  tokenization or chat rendering, but it legitimately *consumes* tokenizer
  vocabulary where needed (for example, grammar masks ask the tokenizer for
  token bytes rather than recreating an incompatible mapping). "Don't
  reimplement the front end" is the rule; "anything tokenizer-related is
  misplaced" is not.
- Mach does own weight loading, adaptation, and validation (see
  `engine-safetensors` above): this is current, real responsibility, not
  something to list as "not owned." The documented *direction* is that some
  of this may migrate toward shared MAX APIs over time, which is a reason to
  reuse shared contracts rather than grow a parallel stack, not a reason to
  treat it as already someone else's job.
- Artifact generation vs. consumption: the engine consumes and validates
  supplied artifacts (MEFs, weight registries); generation tooling lives
  under `max/mach/tools/` (`gen-mef`). Artifact storage/rollout by Mammoth is
  documented *expected direction*, not a completed architecture: don't cite
  it as already true.
- One engine is one replica. TP/EP within the registered device set is
  Mach's job; data-parallel replication across engines is the orchestrator's.
- All GPU cache memory is one fungible arena per device; every cache state is
  a leaf in it. See [Jenga KV principles](jenga-kv-principles.md).
- External KV storage belongs to dKV, and Mach owns the connector integration
  to it, not a second in-process host/disk cache tier.
- The model's actual math is MAX's, via `libmax` + the `max-sys-internal`
  shim across a C ABI: Mach does not reimplement forward passes.

If a change starts adding business logic to a thin layer (scheduling
decisions in `engine-server`, policy in `engine-rt`), or duplicating logic
that already exists in a sibling crate (re-parsing OpenAI requests inside
`engine-core` when `encoder-request` already does it), that's the boundary
violation to watch for, not necessarily "this belongs outside `max/mach/`
entirely."

## Architectural invariants beyond crate boundaries

These cut across crates and are easy to violate without realizing it, even
while respecting the ownership table above.

1. Program against the narrow shared trait, not the concrete type.
   `engine-core`'s traits are deliberate substitution/test seams:
   `EngineHandle` lets server tests use a fake instead of the concrete
   driver. This is a swappability/testability seam, not a promise of a
   version-stable ABI: don't treat it as public API stability it isn't. A
   component with one implementation is a concrete type instead: the
   scheduling policy is `DefaultSchedulingPolicy`, which still sees a
   read-only state and returns a decision without touching execution, and
   tests rewrite its decisions through a test-only `edit` hook.
2. Thread ownership is a correctness contract, even when types are
   `Send + Sync`. Some state is safe to touch from any thread (request
   submission/polling/cancellation queues); other state is
   scheduler-thread-only *by contract* despite having an internal mutex that
   would let you call it from anywhere without a compile error. The engine
   runs one loop thread (plain or overlap mode: overlap does not mean two
   host threads). CPU media work must not block Tokio and needs its own
   bounded admission ahead of scheduler admission. Check which regime new
   code's call site actually runs in before assuming a mutex makes it safe.
3. GPU handle lifetime and lock ordering must survive success, cancellation,
   rollback, and errors, not just the happy path. MAX handles are move-only
   RAII wrappers, `Send` but not `Sync`; a container needs to justify any
   stronger concurrency claim. Lock order matters (the executor lock is
   taken before the runtime lock, both released before advancement takes KV
   locks). In overlap mode, a failed launch is fatal, and a failed retire
   may leave its forward running, so the driver synchronizes the devices
   before it abandons the batch; an executor must not fail with a KV reader
   still queued off a stream. KV leases must preserve pages still read by
   in-flight work. New code that adds a lock or a cancellation path
   needs to answer: what happens to in-flight GPU state if this is
   interrupted here?
4. Reject unsupported request semantics explicitly; don't silently downgrade
   or drop them. `EngineError` is deliberately exhaustive so a new rejection
   mode forces a transport-mapping decision; unsupported sampling must not
   silently become greedy output. Invalid media rejects the whole request
   rather than dropping part of it; media overload has a typed
   resource-exhausted path rather than silently queueing forever. This is a
   *request-boundary* error-handling principle, not a "Mach never panics"
   rule: runtime trait defaults do panic for unimplemented capabilities, and
   a broken startup weight contract can terminate the process. Know which
   regime the code you're adding is in.
5. Cross-component identities and layouts must match exactly; reuse the
   shared definition, never recompute your own. Cache hashes must agree with
   MAX/router semantics; some hash or page-size mismatches cost
   *correctness*, not just hit rate. Multimodal layout math intentionally
   matches MAX's own. Slot-map ABI drift can produce a fluently-wrong answer
   rather than a crash, and dtype checks can't distinguish every same-typed
   slot. If new code needs a hash, a layout computation, or a metadata
   contract that's shared across components, find the existing shared
   definition before writing a new one: independently re-deriving one that
   happens to agree today is a latent bug, not a simplification.

For specialized areas, the existing concise invariant list in
`architecture.md` covers more ground than is useful to duplicate here (no
duplicate in-flight scheduling outside the explicit depth-1 overlap path,
grammar masks apply to the next sampled token, vision encode is
prefill-only, diffusion is KV-less, spec step count/K/K+1 reservation are
distinct): read it directly for a change in those areas.

## Required constraints

These are required, but enforced through different mechanisms: some by CI,
some by runtime behavior with known detection limits, some by review/doc
policy.

- **Zero warnings, CI-enforced**: `cargo clippy --locked --workspace
  --all-targets -- -D warnings`, `clippy::pedantic` at warn-level
  workspace-wide. An intentional lint gets a scoped `#[allow(...)]` at its
  source, never a widened workspace allow-list. (This is about the lint gate
  specifically: some build scripts deliberately emit their own Cargo
  warnings in degraded-tooling cases, which is expected, not a violation.)
- **A green crate is not a green workspace, CI-enforced**: never push on
  `cargo test -p <crate>` alone. `-D warnings` and struct-literal breakage
  are workspace-wide, and CI tests the whole locked workspace.
- **Generated proto stays in sync, CI-enforced, with a breaking-change check
  too**: `crates/engine-proto/src/gen/` is checked in; CI regenerates and
  diffs it, then separately checks for a breaking change against BSR main
  (with `proto-breaking-ok` as a documented, explicit exception path). A
  `.proto` edit needs both the regenerated-and-committed `gen/` *and* to
  clear or justify the breaking-change check.
- **`//:lint` owns formatting, not `cargo fmt`, CI-enforced**: the hermetic
  rustfmt behind `//:lint` is the authority; `//:format` is for making a
  change, `//:lint` is for checking it.
- **`Cargo.lock` is committed, CI builds `--locked`**: check `git status
  --short Cargo.lock` before committing. Every CI cargo invocation
  (normal and feature builds) runs `--locked`.
- **Ship what CI ships**: the `dkv` and `otel` feature configurations are
  specifically built/linted/tested by CI. This names the configurations CI
  actually exercises, not a guarantee every feature combination in the
  workspace is covered.
- **Keep runtime geometry and artifact ABI compatible, but don't assume
  every mismatch is caught early**: `--max-batch-size`, `--max-length`, KV
  page size, device ordering, weight mode, and sampler/spec contracts are
  compiled into the MEF and must match at runtime. Many mismatches are a
  startup failure, but not a guarantee: some checks are sidecar-dependent, a
  missing weight-contract sidecar can permit an explicitly-logged unchecked
  load, and some default capture configurations relax with a log instead of
  refusing. Validate what you can; don't claim a mismatch "can't happen"
  because it would be nice if it didn't.
- **Update `docs/` in the same change, review-enforced, not CI-checked**:
  triggers include engine startup/lifecycle/scheduling/batching/KV behavior,
  runtime flags, artifact requirements, graph capture, speculative decoding,
  overlap, sampler behavior, metrics, and operational readiness. This list
  is representative, not exhaustive; when genuinely nothing applies, say so
  explicitly ("docs: N/A, no reader-visible behavior changed"). Silence is
  not the check.

## Trivial-change exemption

Skip the checklist below for a change that is demonstrably mechanical and
meaning-preserving, not for a change that merely looks small, touches few
lines, or sits in a comment/doc file. The test is what the diff establishes,
never line count, an "NFC" label, or author confidence: if showing the edit
is mechanical requires any architectural reasoning, it has already left the
exemption.

Qualifies: ordinary comment/doc copyedits that preserve technical meaning
(fixing a misspelling, reflowing prose, punctuation), and a local
spelling/formatting correction that preserves executable semantics and
cannot affect a generated name, serialization, macro, or other consumer.

Does not qualify, even confined to one line, a comment, or a private
function: changing "may" to "must" or any other change to documented
behavior, a changed default, a changed shell/CLI command, an edit to a
doctest, lint directive, config, generated-code input, test assertion, or
fixture, or any change to an integer width, cache-identity calculation,
layout, resource-release order, or error path. Those require the invariant
reasoning this document exists to prompt, regardless of size.

This is a different axis from `mach-quality-loop`'s `--quick`/`--full`
split: that gate scopes *verification effort* (can this reach another
crate, is there an API change), this exemption scopes *design-reasoning
effort*. A change can be `--quick`-verifiable and still carry real design
risk: a private, single-crate change to cache-key derivation is exactly that
case, and still needs this checklist even though `mach-quality-loop` would
call it quick. Eligibility for one does not imply eligibility for the other.

## Before writing or modifying code in mach, in order

Applies to a substantive change to existing code (new arithmetic, a changed
cache path, altered cleanup/rollback behavior) exactly as much as to new
code: size and "existing vs. new" are both poor predictors of design risk
here.

1. Name the owner, not just a plausible crate. Which crate's job does this
   match (table above)? Name the actual trait/data contract it would cross
   and which component/thread would mutate the resulting state: "it sounds
   like it belongs in `engine-sched`" isn't enough; "it extends
   `SchedulingDecision`, computed on the scheduler thread" is.
2. Check whether it's already owned by a sibling crate under `max/mach/` before
   assuming it belongs in `orchestrator/` or doesn't belong in `max/mach/` at
   all (see ["Mach" is not one monolith](#mach-is-not-one-monolith) above):
   `encoder-request`/`encoder-service` already own OpenAI parsing and chat
   templates; `engine-safetensors` already owns weight adaptation.
3. Answer the failure/lifetime question, scoped to what the change actually
   touches. What happens on invalid input, disconnect, overload, a failed
   GPU launch, or shutdown, and who releases what resource? If the answer is
   "it can't happen," re-read "Architectural invariants" above before
   trusting that. A pure layout/arithmetic helper needs its bounds and
   agreement with callers checked; it doesn't need an investigation into
   disconnect handling or GPU rollback it can't reach: a justified "not
   applicable" for an invariant the change can't touch is a complete answer,
   not a shortcut.
4. Read the relevant topic doc (`max/mach/AGENTS.md`'s "Topic docs" table:
   scheduling, KV cache, speculative decoding, overlap, expert parallelism,
   multimodal, and so on) before writing, not after a reviewer asks why the
   new code disagrees with it.
5. Decide the `docs/` update now, not after. Will this need one in the same
   PR? One explicit decision satisfies `max/mach/AGENTS.md`'s documentation
   requirement, this step, and the `mach-quality-loop` gate together: don't
   restate it three times.

Then, as a separate exit gate before committing, not a step in this list,
run the `mach-quality-loop` checks to prove the result is actually green.
This document is about *where* code belongs and what it must respect; that
gate is about verification.

## Related docs

- [Documentation index](README.md) — the full list of topic docs.
- [Architecture](architecture.md) — component ownership, the system map, and
  the startup and request lifecycle.
- [Jenga KV principles](jenga-kv-principles.md) — the one-arena, one-leaf
  invariants the KV boundary rests on.
- [engine-proto BSR](engine-proto-bsr.md) — the generated-proto sync check and
  the breaking-change gate.
- [Glossary](glossary.md) — the vocabulary the boundaries are named in.

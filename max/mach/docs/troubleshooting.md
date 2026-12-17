# Troubleshooting

## Rule: keep mach and MAX in sync

The mach engine links MAX (`libmax` + the max-sys shim) and runs MEFs produced
by MAX's graph build. All of them must match the engine binary on two axes, or
it crashes at load:

- **Same commit**: the fused-spec submodel name/ABI is commit-coupled, so a MEF
  built at a different commit fails to load.
- **Same build configuration**: `libmax` and every shim must come from one
  Bazel configuration. Any one works, debug included; mixing two does not.

The crash below is a symptom of violating this rule.

## Weight-upload crash: `getStateSlot` / state slot never emplaced

`engine-cli` aborts at model load, right after `uploading weights to GPU`, in a
Mojo kernel (`mgp.generic.execute`) reading a `KernelExecutionState` slot that
was never emplaced.

Debug builds used to hit this, which led to a release-only rule. The cause was
two bugs, not assertions, and both were fixed on 2026-07-15:

- GEX-3966 (`703faa50a7e`): kernels in a model's init block could run before
  their runtime setup in `[CPU, GPU]` contexts, a timing-dependent race.
- `8d373db15215`: a cargo-built engine did not find the Mojo JIT libraries that
  a host-JIT init block needs.

Assertions are the same in the default, `--config=ci-build` and
`--config=release` builds (`-UNDEBUG`). Only `--config=production` defines
`NDEBUG`. A debug `libmax` serves correctly; `--config=release` is still the
right choice for performance numbers.

If the crash comes back on a current checkout, look for a mixed or stale build:

- Only the shim was rebuilt, so it links a `libmax` from another configuration.
  Rebuild all the native libs in one configuration:

  ```bash
  ./bazelw build \
    //max/lib/max_license:max \
    //max/mach/crates/max-sys-internal:max_sys_internal_shim \
    //formatspec/crates/formatspec-xgrammar:formatspec_xgrammar_shim
  cd max/mach && touch crates/max-sys{,-internal}/build.rs crates/engine-{rt,driver,benchmark}/build.rs
  cargo build -p engine-cli
  ```

- A stale `_solib` symlink shadows the fresh lib by SONAME (common after a
  namespace-changing merge). Fix with `bazel clean`; confirm with
  `nm -DC <lib> | grep <symbol>` (old namespace shown = stale).
- `cargo` reports "up to date": the skew is in the dynamic dep, not the Rust.
  `touch` the `build.rs` files above to force a relink.
- The MEF was built at another commit. Rebuild it at the engine's commit.

Check which output tree the engine resolves. Each configuration has its own,
such as `k8-dbg` (debug), `k8-opt-ci-build` or `k8-opt-release`, and both libs
must resolve into the same one:

```bash
ldd target/debug/engine-cli | grep -E 'libmax|libMGPRT'
```

## Boot refusal: `the weights on disk do not match the contract the MEF was compiled against`

`engine-cli` exits 1 at weight load, naming one or more tensors with an expected
and an actual byte count, or naming weights the MEF resolves that the checkpoint
does not supply.

The engine hands MAX a bare `(name, pointer)` per weight, and MAX reads each one
at the width its `constant_external` declares. The safetensors data region is
contiguous, so a mis-sized read lands inside a neighbouring tensor instead of
faulting: the model then generates fluent, wrong output. The refusal exists
because nothing downstream can detect that.

It compares the loader's post-adaptation weight names and byte extents against
`<mef>.weight-registry.json`, written by `gen_mef --weight-registry` and bound
to the MEF by `mef_sha256`. Byte extent, not dtype and shape separately: it is
the width of the read that corrupts, so a same-width dtype relabel (`U8` to
`F8_E8M0`) passes deliberately, and so would a reshape that preserves the
element count. So the usual causes are:

- **The MEF and the weights are from different revisions.** Re-export, or point
  `--weights` at the checkpoint the MEF was built from.
- **The registry entry's `weight_name_prefixes` / `weight_name_replacements` do
  not produce the names the graph resolves.** The message names the missing
  weights; compare them against the checkpoint's index.
- **The model needs a `WeightAdaptation` it is not configured with.** An
  adaptation renames the checkpoint's tensors into the names the MEF
  resolves; a boot without it supplies the raw names.

FP8 weights named `<stem>.weight` also require a scale declared in the
contract as `<stem>.weight_scale`, `<stem>.weight_scale_2`, or `<stem>.scale`
(for MXFP8 block scales). The scale must be supplied with its declared byte
extent; an unrelated scale does not satisfy this check.

A stale sidecar left beside a re-exported MEF is refused separately, with
`describes a different MEF`: re-run `gen_mef --weight-registry` alongside the
export rather than deleting the sidecar, since a load with no contract is
unchecked (logged as `MEF declares no weight-registry contract`).

A vision MEF's sidecar is checked exactly instead, and its refusal reads
`vision weights do not match <sidecar>`: every weight it declares must be
supplied at the same dtype and shape, with no relabel, and for MiniMax-M3,
whose adaptation supplies only the tower, no undeclared tensor either.

## First-forward crash: segfault inside JIT frames after init

Model init succeeds, then the first forward segfaults inside host-JIT frames.
The MEF's host-JIT launch code reads host-resident constants through their
registry pointers on every step, so init does not copy every host-origin
weight. Freeing a checkpoint mapping or an adapted buffer after init leaves
those pointers dangling. Keep every host weight owner alive until after the
initialized model is destroyed, including the models of speculative decoding,
vision encoders, and diffusion stages.

## Init error: `unable to locate compiler_rt /lib/libKGENCompilerRTShared.so`

Model init fails with `setup for model <name> returned error: unable to
locate compiler_rt ...` for a MEF with a host-JIT init block (the first was
Qwen3.8's `qwen3_5` graph). The Mojo JIT needs `libKGENCompilerRTShared.so`
and `libMGPRT.so`; on a release image they sit beside the loaded `libmax.so`
and resolve automatically, but on a dev checkout they live elsewhere in the
bazel output tree, so set the pair explicitly (both or neither — a partial
override is rejected):

```bash
MODULAR_MOJO_MAX_COMPILERRT_PATH=$REPO/bazel-bin/Mojo/libKGENCompilerRTShared.so \
MODULAR_MOJO_MAX_MGPRT_PATH=$REPO/bazel-bin/GraphCompiler/libMGPRT.so \
cargo run --release -p engine-cli -- …
```

This is not a MEF problem — regenerating MEFs won't help.

## Startup crash: `undefined symbol: ...tc_new`

`engine-cli` exits immediately at startup — before it loads any MEF — with a
dynamic-linker error like:

```text
engine-cli: symbol lookup error: .../libAsyncRTMojoBindings.so: undefined
symbol: ...TCMallocGlobals...tc_new
```

Cause: library load order, not build configuration.
`libAsyncRTMojoBindings.so` and `libKGENCompilerRTShared.so` need `tc_new` when
they load, and only `libAsyncRTRuntimeGlobals.so` defines it. A cargo-built
engine that does not load that library first fails this way. Debug native
libraries are not the cause: any one Bazel configuration serves correctly (see
[the sync rule](#rule-keep-mach-and-max-in-sync)).

Fix: preload `libAsyncRTRuntimeGlobals.so`, as the `cargo test` recipe in the
next section does, and check that every native lib resolves into one
configuration's tree:

```bash
readlink -f bazel-bin/max/lib/max_license/libmax.so   # same tree as the shims
```

`./bazelw run --config=release //max/mach:run -- release <engine flags>` builds
the native libs and `engine-cli` in release. Use it for a fast engine, not as
the fix for this crash.

This is not a MEF problem — regenerating MEFs won't help.

## `cargo test` crash: the same `tc_new` symbol

Every `engine-rt`, `engine-driver`, `engine-cli` and `engine-benchmark` **test
binary** can exit 127 at startup with the same symbol:

```text
symbol lookup error: .../libKGENCompilerRTShared.so: undefined symbol:
  _ZN1M7AsyncRT15TCMallocGlobals6tc_newEmm
```

These are debug test binaries by design. As above, the cause is load order,
not build configuration:
`libKGENCompilerRTShared.so` needs the symbol at load time and nothing in the
process supplies it. `libAsyncRTRuntimeGlobals.so` defines it, so preloading
that library resolves it:

```bash
./bazelw build //max/lib/max_license:max \
  //max/mach/crates/max-sys-internal:max_sys_internal_shim \
  //formatspec/crates/formatspec-xgrammar:formatspec_xgrammar_shim

ROOT=$(git rev-parse --show-toplevel)
RF=$ROOT/bazel-bin/max/lib/max_license/libmax.so.runfiles/_main
(cd max/mach && \
LD_PRELOAD="$RF/AsyncRT/libAsyncRTRuntimeGlobals.so" \
cargo test -p engine-rt -p engine-driver -p engine-cli -p engine-benchmark)
```

Note the subshell: the follow-up advice below sends you back to `bazelw`, which
must run from the repo root. Note also that this `bazelw build` has no
`--config=release`, so it re-points `bazel-bin/max/lib/max_license/libmax.so` at
the fastbuild tree — if you serve from release libraries, re-verify that
symlink before serving again.

Worth knowing because the failure is easy to misread as environmental and
unfixable, which leaves those crates' tests unrun locally — including
`crates/engine-rt/src/persistent_input_map_wiring_tests.rs`, the cheapest
place to prove a new model's input-slot layout without a GPU, and
`crates/engine-rt/src/graph_input_stager_tests.rs`, which pins the input
arenas' layout, copy counts and pinned-pad lifetime on the fake bridge.

Two follow-on traps once the preload works:

- **The preloaded library is itself transient.** A concurrent `bazel` build
  from another worktree or agent can delete it mid-session, and every test
  binary reverts to the symbol-lookup failure. Re-run the `bazelw build` above;
  the recipe is a pair, not a one-off.
- **A different error, same cause.** While another `bazel` invocation is
  running, a long `cargo test --workspace` can instead fail with
  `libAsyncRTMojoBindings.so: cannot open shared object file` — the build swaps
  the `bazel-out` tree the rpath points into, mid-run. The distinguishing sign
  is that every affected binary passes when run individually, so prefer
  per-crate runs while other lanes are building.

## Load crash: `no submodel named "gemma4_with_mtp_graph"`

`engine-cli` panics at spec-MEF load (`init_mef_with_weights_named`): the fused
spec MEF has no submodel named `gemma4_with_mtp_graph`, which the engine looks
up by name. That name is a commit-coupled ABI contract, so this means the MEF
was built at a different engine commit than the binary — an artifact mismatch,
not a code bug.

The Qwen3.8 spec executors look up `"qwen3_5_with_mtp_graph"` (MTP) and
`"qwen3_5_with_dflash2_graph"` (`--spec-algorithm dflash2`) the same way, so
the same panic names one of those for a Qwen spec MEF. The cause and the fix
below are identical.

Fix — build the engine (or image) and all MEFs from ONE commit:

- Pick one commit; build the engine/image at it.
- Regenerate the MEFs at the SAME commit, and pin them together (image tag ==
  MEF dir).
- A stochastic spec MEF must declare `per_row_sampling_acceptance`, as an
  export from the same commit does; an older one is refused at startup. A spec
  MEF replaced on disk after its manifest was read fails at load (the load
  reads through a pinned hardlink, so a replacement cannot slip in between the
  hash check and the load); see the
  [capture and MEF behavior matrix](speculative-decoding.md#capture-and-mef-behavior-matrix)
  for the full picture.

## Startup refused by the KV pool: `boot check failed`, `huge page ... above the cap`

The unified KV pool plans an exact geometry (no leaf is padded) and stops
startup, with the geometry in the message, when it cannot serve the model:

- `the null huge page and one open huge page per leaf strand over 5% of the
  pool` (a warning, not a refusal): the leaves' page sizes share few factors, so
  the huge page is large and memory moves between leaves in coarse steps. The
  message names the leaf that contributes the largest prime power.
  `--kv-jenga-max-padding-fraction 0.1` shrinks `H` for the paged leaves (not
  for recurrent ones).
- `boot check failed: one maximum-length request needs N huge pages`: the pool
  cannot hold one request at `--max-length` (every leaf at full context, a
  recurrent live plus successor page, its scratch pages). Raise the pool or
  lower `--max-length`. A pipeline artifact boot does not refuse here: it
  logs `Clamping max_length from X to Y` and serves the shorter length.
- `device D offers X ... but the memory ledger claims Y before the KV pool`:
  the utilization leaves nothing after the weights and the claims, which the
  table under it lists. Raise `--device-memory-utilization`, lower
  `--max-batch-input-tokens` or `--max-batch-size`, or add memory; on
  artifact serving over a runtime without allocation statistics the refusal
  also names `--fallback-eager-peak-bytes`, the claim the batch flags do not
  change. On artifact serving, an offer of zero with the device reporting no
  free memory names `--device-resident-bytes`: the driver's free reading
  counted the whole device as resident, and the flag holds an explicit
  resident figure instead (temporary; removed under HWB-1202). With the flag
  at or above the device's total, the refusal says it leaves no free memory;
  lower it. The registry boot and pipeline-parallel stages never name it.
- `the runtime reports no allocation statistics`: either MLRT's device
  memory manager is off (`MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE` or
  `MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT` is `0`), or libmax was
  built with the HAL device context, which keeps no allocation statistics.
  Either way the boot cannot measure what to leave beside the KV pool.
  Artifact serving warns and sizes the pool from the fixed
  `--fallback-eager-peak-bytes` reserve instead; the registry boot and
  pipeline-parallel stages refuse to start. Unset whichever variable is `0`
  to get measurement back.
- `--fallback-eager-peak-bytes applies to artifact serving only`, or the same
  for `--device-resident-bytes`: the flag sizes only a pipeline artifact's KV
  pool, so the registry boot, a diffusion bundle and pipeline-parallel stages
  refuse it. Drop it.

Other refusals name their cause and are listed in
[KV cache: current refusals](kv-cache.md#current-refusals). See also
[GPU memory](gpu-memory.md#kv-sizing-one-knob).

## Boot refusal: `the graph's input order does not match this engine's slot map`

`engine-cli` exits 1 before boot, naming each disagreeing slot:
`slot 12: engine wires cache_lengths (DType.uint32), graph declares
DType.bfloat16`.

Before boot the engine builds the input slot map the executor will wire — the
registry template, widened by the sidecar's KV split record and laid out for
the module API the MEF records — and, for a model with split state dtypes (a
state pool whose recurrent state runs in its own dtype), compares it against
the MEF's `gen_mef --input-spec` sidecar. Sidecars that declare the split
record, and v3 (ModuleV3) exports, are accepted; a sidecar without the record
widens nothing and keeps its map. A disagreement means a step would hand the
graph the wrong buffer, which is not a crash: attention reads a row-id table
as a pool and the model answers fluently and wrongly. The refusal names the
field, not just the index, so the reorder can be found.

The usual causes:

- **The MEF is from another commit or export geometry.** Re-export the MEF at
  this commit, or serve it with the engine it was exported from.
- **A stale sidecar beside a re-exported MEF.** Re-run `gen_mef --input-spec`
  alongside the export; the sidecar and the MEF must describe the same graph.
- **The sidecar's `module_api` names a layout this engine does not know.**
  The boot refuses it before wiring rather than guessing the layout.
- **A KV split record of another length.** The engine stages the record at a
  fixed size; a sidecar declaring another length is refused, not truncated.
- **The engine's own slot map is wrong** (an engine bug, not an artifact
  problem). The message names the field; check the model's registry entry.

## Boot abort: `async launch failed`

An async launch the shim refuses ends the process rather than skipping the
work, and logs the input and the check that rejected it:

```text
execute_model_async_with: async launch failed reason=input 'input9': Buffer of type [(3), si64] does not match expected type [(6), si64]
```

`execute_model_async`, the overlap loop's forward launch, logs the same field,
as do `execute_chained_async_keep` and `execute_chained_async_multi`. The
reason is per thread, and empty when that thread's last launch succeeded.

- `null context, model or input map` — an engine bug: a launch ran before the
  bridge was initialized.
- `the model is in an error state: ...` — MAX's own diagnostic follows. The MEF
  failed to compile or initialize; fix or re-export it.
- `the executable model is not ready` — the model never finished loading.
- `Required input named 'X' not provided.`, `Input named 'X' has no backing
  storage.`, `input 'X' has no declared spec`, `input 'X': <driver text>`,
  `input 'X' indexes past the map`, `input 'X' on incorrect device` — the
  input map disagrees with the MEF's declared input, so the executor is wiring
  the graph for another geometry. The launch cannot proceed: fix the map or the
  artifact.

The single-prior chained launch (`execute_chained_async_keep`) refuses for
reasons of its own, in the same field. Most say what to check as they stand:
`null args`, `forward await error`, `forward exec null`, `logits output name not
found in forward results`, `sampler model await error`, `sampler exec null`, and
`chained output->input name never matched` (the forward produced an output the
sampler does not read). The rest name the input at fault or carry the driver's
text, using the same strings as the model launch: `Required input named 'X' not
provided.`, `input 'X' indexes past the map`, `Input named 'X' has no backing
storage.`, `input 'X' has no declared spec`, `input 'X': <driver text>`, and
`input 'X' on incorrect device`.

The multi-input chained launch prefixes its own reasons with `thread N` for the
prior in question, or with nothing for the target model: `null context, model,
inputs, priors or names`, `thread N: null prior, output name or input name`,
`thread N: prior model await error`, `thread N: prior executable model is not
ready`, `thread N: no prior output named 'X'`, `the model is in an error
state: ...`, `the executable model is not ready`, every input string listed
above, and `input 'X' has no model input slot to feed` (a prior feeds a slot
the model does not declare).

## Requests wait or are preempted under a burst: `claim_recycle` and `extend_oom_*`

Under a large concurrent burst the scheduler logs `reason = "claim_recycle"` (a
new request waits because the pool cannot satisfy its next chunk plus the decode
reserve of running rows) and `extend_oom_victim` (a running request could not
grow, so the youngest seated request was preempted and will resume from the
prefix cache).

These are the pool admitting and preempting against its real capacity, not
spinning: the head-of-line barrier admits nothing newer while the oldest request
is blocked, so the oldest always finishes. Watch
`max.kv.events{event="refusals"}` and `max.cache.extend_oom_count`. A request
that can never fit the pool fails with `FAILED_PRECONDITION`
(`KvFootprintUnservable`), and a lone request that stays stuck fails with
`RESOURCE_EXHAUSTED` (`KvAdmissionExhausted`) after the pins drain.

Fix: there is no seat count to tune. Give the pool more memory
(`--device-memory-utilization`, more devices), lower `--max-length` or
`--max-batch-size`, or accept the preemption rate. See
[KV cache: admission and growth](kv-scheduling.md#admission-and-growth).

## Requests fail with `INTERNAL: numerical failure in sampling`

The engine refused to stream a token nothing chose, and failed the request
instead. Each occurrence increments
`max.stream.termination_count{reason="numerical"}` (see
[instrumentation](instrumentation.md)) and logs a `terminating sequence:` warn
line naming the cause.

Two causes, distinguished by the message:

- `sampler reported no usable token for this row`: all-`NaN` logits, a grammar
  mask that allowed nothing, or a logits/token tensor that was missing,
  uncopyable, shorter than the batch, or of an unreadable dtype.
- `sampled token N outside vocabulary 0..V`: the sampler returned a number that
  is not a token id. `V` is the model's *sampleable* vocabulary
  (`ModelParams::sampleable_vocab`), which is smaller than the logit width for
  models whose `lm_head` is padded past the tokenizer's id range (Qwen3.8-27B:
  248,077 ids over 248,320 rows).

Neither is a client error, so retrying the request will not help. Look
upstream:

- All-`NaN` logits point at the forward pass (bad weights, a dtype or scale
  mismatch, an out-of-range KV read), not at the sampler.
- A mask that allows nothing points at an over-constrained grammar. Check the
  request's schema against `constrained-decoding.md`.
- A short or wrong-dtype token tensor points at a sampler-MEF/engine mismatch.
  Rebuild the MEFs at the engine's commit.
- An id in `sampleable..vocab_size` means a token-picking path scanned the
  `lm_head` padding tail. Every sampler path excludes it (the CPU argmax stops
  at the bound; the GPU and fused-spec samplers deny the tail through their
  bitmask baseline), except a *plain* (9-input, non-grammar) sampler MEF,
  which cannot express the bound — serve a padded model with a
  grammar-capable sampler MEF (the load log warns otherwise).

Both dtypes apply the same rule, whether the logits arrived as `f32` or
`bf16`: a `NaN` among the tokens the grammar allows fails the row, which is
the whole row when there is no grammar. `-inf` is not corruption; within the
sampleable range it is how a model retires an entry. Do not assume padding
rows are `-inf`, though — checkpoints ship live values there (Qwen3.8-27B,
Qwen3-30B-A3B), which is why the bound exists.

## Requests fail with `INTERNAL: generate completed with no tokens`

The engine closed the generate stream without emitting a token, and the
client had asked for at least one (`max_new_tokens > 0`). The gRPC
boundary fails that RPC with `INTERNAL` instead of a `done=true` STOP
message. A STOP with zero token messages looks like a clean EOS to the
orchestrator, which then returns HTTP 200 with empty `content` /
`reasoning_content`.

Spans carry `error_kind="empty_generate"`. This is an engine-side fault,
not a client error, so retrying the same request will not help unless the
cause was transient.

Look upstream:

- The scheduler finished the sequence without streaming a sampled token.
  Sampler rows that produce nothing streamable already fail as
  `INTERNAL: numerical failure in sampling`; a zero-token STOP that
  reaches this path skipped that check.
- Immediate EOS consumed without streaming a token. The service still
  treats that as empty generate when the output budget was positive.

## Requests fail with `INTERNAL: forward pass could not be collected`

A batch launched, but retiring it returned an error, so the engine cannot know
which tokens its rows produced or how far their KV got. Every row of that batch
fails with this message instead of being re-queued: replaying a step whose GPU
effects are unknown would corrupt the sequence. A whole batch fails at once, not
one request, and clients may retry unless the cause persists.

Spans carry `error_kind="execution_failed"`. Terminations land in
`max.stream.termination_count{reason="closed"}` alongside cancels, so count
them from the `overlap retire error (<site>)` log line instead.

The site in that line says how the engine was scheduling, not what broke.
`pipelined` is the steady-state retire, `tail drain`,
`before prefill drain` and `before eager decode drain` are serialized ones,
and `shutdown drain` is the final retire.

Look upstream, at the runtime or the MEF:

- A CUDA error surfacing at the retire's sync. The failing kernel belongs to the
  forward this retire waited on, not to the retire itself.
- A MEF/engine mismatch. That usually crashes at load (see above), but a
  submodel first reached at run time can surface here.

`overlap launch error` is the neighboring case, and it is fatal: the engine
logs it and exits, as it does for any CUDA or runtime failure. CUDA and MLRT
failures exit before they reach this line, so it names a broken internal
invariant in the executor (a missing sampler output or token view, say), and
retrying the same rows would hit it again. Report it with the log line.

## Every sampled request refused with `INVALID_ARGUMENT`

Requests that ask to sample (`temperature > 0`) come back as
`INVALID_ARGUMENT: this replica cannot honor sampling parameters: it is
running the host argmax fallback, which reads none, ...`, while
greedy requests (`temperature 0`) are served normally.

Cause: the engine is on the host argmax fallback, which reads no per-request
sampling parameter. Rather than answer a sampled request greedily — to a client,
a silently ignored temperature is indistinguishable from the model preferring
that token, it is refused. The boot log says `sampler: host argmax`.

Fix: serve with a sampler MEF: pass `--sampler` the
`<model-leaf>-sampler-bs<batch>-<length>.mef` that `gen_mef` writes beside the
model MEF. `--no-sampler` keeps the fallback, in which case send
`temperature 0`.

A non-zero engine *default* temperature against the fallback is rejected at
startup instead of per request, since it would otherwise refuse every request
that does not override temperature.

## `no sampler selected` at startup

The engine exits before loading anything, with `no sampler selected: pass
--sampler <mef> ... or --no-sampler ...`.

Cause: neither flag was given. The sampler MEF path is never inferred from the
model MEF's name, because a sampler built at a different batch size or length
loads and runs undetected. A sampler MEF's shapes are not introspectable
through the bridge, so a wrong one is silently wrong rather than a load error.

Fix: pass `--sampler <mef>` for the sampler `gen_mef` wrote beside the model, or
`--no-sampler` to choose the host argmax fallback deliberately. `--spec` also
satisfies this: the fused spec MEF samples internally, so `gen_mef` exports no
standalone sampler for a `--draft-model` build.

A `.m` pipeline artifact takes neither flag (passing either is refused). If you
meant to serve one, this error means `--model` names a file rather than a
directory ending in `.m`. A `--model` path that does not exist fails earlier,
with `--model <path>: No such file or directory (os error 2)`.

## Engine boot spends ~0.4s in `sampler warmup complete`

Expected. A sampler MEF's first execute pays a one-time device init; the engine
runs one synthetic decode at boot so the first request does not.
`--no-sampler` skips it.

## `ncu` crashes the engine during startup

As of 2026-08-20 (ncu 2025.4.1, CUDA 13.1), Nsight Compute's injection library
did not survive the MLRT direct-launch path, so there was no roofline pass on
this engine. Re-check with a current ncu before relying on this. All three
tries died in engine init, before any decode step:

| Configuration                  | Failure                                                                                                     |
|--------------------------------|-------------------------------------------------------------------------------------------------------------|
| kernel replay (default)        | SIGSEGV in `libcuda-injection.so`, under `AsyncRT_DeviceContext_enqueueFunctionDirect` → `cuLaunchKernelEx` |
| `--replay-mode application`    | SIGABRT, `malloc(): unaligned tcache chunk detected`, during sampler load                                   |
| kernel replay, no `LD_PRELOAD` | same tcache abort, so the AsyncRT allocator preload is not the cause                                        |

While that holds, rank kernels with `nsys --cuda-graph-trace=node` and NVTX
filtering on the `batch id=N type=decode n=M` markers, and say plainly that no
kernel has been shown to have roofline headroom — ranking alone does not justify
optimizing one.

## Load crash: `no submodel named "gemma4_vision"`

`engine-cli` panics loading the vision MEF (`--vision-mef-path`): the MEF has
no submodel named `gemma4_vision`, which the vision executor looks up by name
(`"minimax_m3_vision"` for MiniMax-M3). Three causes:

- The path points at the wrong artifact — most commonly the base language MEF
  instead of the one exported by `gen_mef --vision-output`.
- The MEF and the registry entry disagree about which pipeline built it: a
  `gen_mef --prefer-module-v3` export of Gemma 4 names the submodel
  `Gemma4VisionModel`, not `gemma4_vision`. Gemma 4 has no registry entry; it
  serves its vision graph from its pipeline artifact.
- The vision MEF was built at a different commit than the engine binary. The
  submodel name and graph ABI are commit-coupled contracts, exactly like the
  spec MEF — regenerate base, sampler, spec, and vision MEFs together at the
  engine's commit and pin them as one set.

## Boot refusal: `refusing the vision MEF`

A MiniMax-M3 boot exits 1 after initializing the vision MEF when the
`minimax_m3_vision` submodel's declared ABI is not the one its encoder wires.
The error names the disagreement:

- `declares 2 outputs`: the vision MEF was exported at two devices. It takes
  the same inputs as the single-device export but copies its output to every
  device. Re-export it with `gen_mef --vision-only --device-ids 0`; the
  engine copies the rows to every rank itself.
- `graph ABI drift` or `declares its output as ...`: the MEF and the engine
  are from different commits. Re-export at the engine's commit.

## Boot refusal: an artifact's vision graph cannot be served

`engine-cli` exits at startup on an artifact whose vision graph names its
inputs but cannot be planned or bound:

- `the engine runs the vision encoder on device 0` or `returns 2 outputs`:
  the vision graph was exported at more than one device. The engine runs the
  encoder on device 0 and copies its rows to every rank itself.
- `the artifact's vision tree does not match its compiled graph`: a file in
  the artifact was replaced after export. Re-export it.
- `vision_config.json: ...` at boot: the artifact's layout config is
  malformed or names a rule or mode this engine does not know. Re-export at
  the engine's commit.
- `the preprocessing graph returned N patches, but vision_config.json lays the
  item out as ...`: one request fails because the artifact's preprocessing
  graph and its layout config disagree, so the artifact was assembled from two
  exports. Re-export it.

## Boot refusal: `... is held free for the vision encoder`

The KV pool is too small to seat one `max_seq_len` sequence once the vision
encoder's reserve (`--vision-encoder-reserve-bytes`) is held free on device 0.
The message names the reserve. Raise `--device-memory-utilization`, lower
`--max-length`, or lower `--vision-encoder-reserve-bytes`. See
[GPU memory](gpu-memory.md#vision-encoder-memory).

## Warning: `device 0 ended initialization with less free memory than the vision encoder's reserve`

Sizing left the reserve free, but the forward's own transients spent into it
before serving began (the `measured the forward's transient footprint` line
reports how much). The largest image can then fail with `Memory manager cannot
satisfy allocation (out of memory)` in the encoder's forward, or spill past
the memory manager's budget. Lower `--device-memory-utilization` by the
shortfall the warning reports (`encoder_reserve_gib - free_gib`).

## Media rejected: `FAILED_PRECONDITION: engine cannot embed media`

A media-bearing `Generate` request is rejected up front (and `GetModelInfo`
reports `supports_multimodal: false`). The engine has no vision path: it was
started without `--vision-mef-path`, or the served model's registry entry has
no vision token metadata. This rejection is deliberate — an engine that
accepted the request would prefill placeholder tokens with no embeddings and
generate as if the image were not there. Route multimodal traffic to a
replica started with `--vision-mef-path` (and check the startup log's
`engine-cli: multimodal capability` line, plus the two vision-gated startup
errors: a model with no vision metadata, or a missing/unreadable
`processor_config.json` beside the weights).

## Media rejected: `INVALID_ARGUMENT: declared token_count ... computes N soft tokens`

The engine decoded the image and computed a different soft-token count than
the request's `MediaItem.token_count` (`TokenCountMismatch`). The sibling
`RunLengthMismatch` reads `prompt placeholder run has R token(s) but the
decoded image computes N soft tokens`: the placeholder run in `token_ids` is
the wrong length for the image. The declared count is a
cross-check, not an input: this rejection means the router and the engine
disagree on preprocessing math — mismatched image-processor configs
(`processor_config.json`) or a router/engine version skew. Align both sides
on the same processor config and release; the request payload itself is
usually fine.

## Related docs

- [Diagnostics](diagnostics.md) — the opt-in diagnostic env vars.
- [Instrumentation](instrumentation.md) — the metrics behind a live symptom.
- [Multimodal serving](multimodal.md) — the media path.

#!/usr/bin/env bash
##===----------------------------------------------------------------------===##
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
##===----------------------------------------------------------------------===##
# ===----------------------------------------------------------------------=== #
# Local driver: run Mojo GPU kernel tests under NVIDIA Compute Sanitizer or the
# built-in MAX redzone debug allocator, then summarize findings.
#
#   run_sanitizer.sh <tool> <bazel target>...
#
# <tool> is one of:
#   memcheck   - out-of-bounds / misaligned global access (exact kernel line).
#                NOTE: small OOBs are masked by the device caching allocator;
#                use `redzone` to catch realistic off-by-one global overflows.
#   racecheck  - intra-block shared-memory data races (pool-independent).
#   initcheck  - uninitialized global-memory reads.
#   synccheck  - divergent / mismatched __syncthreads / named-barrier. This
#                lane reports "Divergent thread(s) in block" for every
#                `named_barrier` in the warp-specialized SM100 attention/MLA
#                family. PTX permits warps to arrive at different `bar.sync`
#                instructions sharing a barrier name -- exactly what those
#                partial-CTA rendezvous do -- but synccheck accepts arrivals
#                from only one instruction address, and NVIDIA supports
#                `--suppressions` for memcheck/initcheck/racecheck but NOT for
#                synccheck. `classify_synccheck.py` filters that one class out
#                by resolving each report to its source line, so the lane gates
#                on the rest. `negative_control_synccheck_named_barrier.mojo`
#                is the proof the class is tool noise and the calibration for
#                the rule.
#   redzone    - MAX's own guard-region allocator (no compute-sanitizer): fast,
#                catches small global OOB at free time (host alloc/free trace).
#
# Env knobs: CS_JOBS (local test parallelism, default 6), COMPUTE_SANITIZER
# (path to the binary), CS_RESULTS_DIR (output dir, default
# .derived/cs-findings), CS_SHARD (k/n: sweep only slice k of n).
#
# compute-sanitizer is compiled with `--mojocopt=--debug-level
# --mojocopt=line-tables` (line-tables, NOT full: keeps ptxas -O optimizations
# so racecheck sees the real schedule), except NO_LINE_TABLES_TARGETS below.
# ===----------------------------------------------------------------------=== #
set -uo pipefail

usage() {
  echo "usage: $0 <memcheck|racecheck|initcheck|synccheck|redzone> <target>..." >&2
  exit 2
}
TOOL="${1:-}"
[ -n "$TOOL" ] || usage
shift
[ "$#" -gt 0 ] || usage

WORKDIR="$(git rev-parse --show-toplevel)"
cd "$WORKDIR" || exit 1
CS="${COMPUTE_SANITIZER:-/usr/local/cuda/bin/compute-sanitizer}"
RESULTS="${CS_RESULTS_DIR:-$WORKDIR/.derived/cs-findings}/$TOOL"
mkdir -p "$RESULTS"
CLASSIFY="$WORKDIR/max/kernels/test/gpu/compute_sanitizer/classify_synccheck.py"
CLASSIFY_INITCHECK="$WORKDIR/max/kernels/test/gpu/compute_sanitizer/classify_initcheck.py"

COMMON=(
  # Build the test binaries under the shared CI GPU config (same as the
  # Nightly Kernel Allocator Sweep). This routes the heavy Mojo compiles to
  # the remote/cached builders and builds in `opt` rather than the default
  # `dbg`, so the `--debug-level line-tables` compile of large kernels (e.g.
  # test_flash_attention) no longer balloons to ~200GB RSS and OOMs the
  # runner ("lost communication"). `opt` also matches the "keep ptxas -O
  # optimizations" intent noted above.
  --config=ci-local-gpu
  # ci-local-gpu sets ROLE=CI, so BuildBuddy counts tests failed by sanitizer
  # findings as flakes on main. The last --build_metadata for a key wins.
  --build_metadata=ROLE=COMPUTE_SANITIZER
  --test_output=errors --curses=no --noshow_progress
  --nocache_test_results --keep_going
  "--test_timeout=900,2400,5400,10800"
  "--local_test_jobs=${CS_JOBS:-6}"
  # GPU tests declare a `gpu-memory` resource that only the remote executor
  # tracks; declare it locally so tests are schedulable on this box.
  --local_resources=gpu-memory=1000
  # Pin the sweep to one physical GPU (CS_GPU) so independent sweeps can run
  # concurrently on different B200s without contention.
  "--test_env=CUDA_VISIBLE_DEVICES=${CS_GPU:-0}"
)

# POOL: for the allocator-sensitive tools (memcheck/initcheck) we disable MAX's
# device caching allocator so each buffer is a 1:1 device allocation and the
# sanitizer sees true per-buffer bounds (small OOBs / OOB reads are otherwise
# masked inside the shared ~205MB pool). racecheck/synccheck are pool-
# independent; redzone validates *within* the pool, so neither gets the flag.
#
# MOJOCOPTS: extra `-D` defines a lane needs on top of the shared line-tables
# build.
POOL=""
MOJOCOPTS=()
case "$TOOL" in
  memcheck)  EXTRA="--leak-check no --report-api-errors no"; POOL="--//:gpu_disable_memory_manager" ;;
  # Tracking data grows with the launches a stream runs between host syncs.
  # Timing loops of hundreds of launches took racecheck to the runner's
  # 246 GB limit, so force a sync every 8 launches. 1 would be blocking
  # mode, which reports fewer and less precise errors.
  racecheck) EXTRA="--racecheck-report all --force-synchronization-limit 8" ;;
  # `--track-unused-memory` takes NO argument in compute-sanitizer 2025.4.1 and
  # defaults to OFF (the noisy unused-memory check we want disabled anyway), so
  # we omit it. (The design doc's `--track-unused-memory no` is wrong: it makes
  # `no` the target application -> "Target application doesn't exist".)
  #
  # FA4_WS_POISON: `launch_workspace` (sm100/dispatch.mojo) deliberately leaves
  # the split-K `o_partial`/`lse_partial` workspace unfilled -- an empty
  # partition skips its O store while still writing `lse_p = -inf`, and
  # `fa4_splitk_combine`'s `scale != 0` select is what substitutes a literal 0
  # instead of evaluating `0 * garbage`. initcheck sees only the load, so
  # without this every empty partition reads as an uninitialized-memory
  # finding. NaN-filling the workspace both silences that (the memory IS
  # initialized) and GRADES the no-initialization contract: a dropped select or
  # a missing `-inf` LSE write now propagates NaN into the output and trips the
  # test's own assert. See KERN-3535. The same flag NaN-fills `raw_output` in
  # `mla_graph.mojo`, which the SM100 MLA decode writes with TMA stores that
  # initcheck does not track. See KERN-4148.
  # `VENDOR_BLAS_ZERO_WORKSPACE` hands cuBLAS a zeroed workspace: its split-K
  # reduction reads workspace bytes it never wrote. Other builds skip the
  # zeroing, which costs a 32 MiB memset a call.
  # `VENDOR_BLAS_ZERO_OUTPUT` and `VENDOR_CUDNN_ZERO_OUTPUT` likewise zero what
  # a vendor GEMM or conv is about to write: compute-sanitizer does not
  # instrument cuBLAS's and cuDNN's Blackwell kernels, so their writes leave no
  # shadow and the epilogue or reference kernel that reads the result reports
  # every byte of it as uninitialized. The zeroing starts the shadow
  # initialized; the lane still gates on the reads MAX performs.
  #
  # The PDL tests below need a dependent kernel to start before its
  # producer ends. The sanitizer serializes launches, so they raise under every
  # tool, and initcheck is the lane that gates on a raise (see below).
  initcheck) EXTRA=""; POOL="--//:gpu_disable_memory_manager"
             MOJOCOPTS=(--mojocopt=-D --mojocopt=FA4_WS_POISON=1
                        --mojocopt=-D --mojocopt=VENDOR_BLAS_ZERO_WORKSPACE=true
                        --mojocopt=-D --mojocopt=VENDOR_BLAS_ZERO_OUTPUT=true
                        --mojocopt=-D --mojocopt=VENDOR_CUDNN_ZERO_OUTPUT=true)
             set -- "$@" \
               -//max/kernels/test/gpu/nn:attention/test_fa4_splitk_combine_pdl.mojo.test \
               -//max/kernels/test/gpu/nn:attention/test_mha_sm100_pdl_row_offsets.mojo.test \
               -//max/kernels/test/gpu/nn:test_mha_fallback_pdl_wait.mojo.test \
               -//max/kernels/test/gpu/nn:test_mla_decode_combine_pdl.mojo.test \
               -//max/kernels/test/gpu/nn:test_moe_routing_pdl.mojo.test ;;
  synccheck) EXTRA="" ;;
  redzone)   EXTRA="" ;;
  *) usage ;;
esac

# The line-tables compile of these targets exceeds the remote executor's
# memory (test_mha_causal_mask_depth_64 peaks at ~290 GiB RSS), and one
# OOM-killed remote action (Exit 34) aborts the whole bazel invocation despite
# --keep_going. They are therefore tested in a separate invocation without line
# tables: their findings still gate, but reports lack source lines.
#
# The two fp8 QKV prefill targets are here for the same reason: the 2026-10-23
# sweep lost both to the OOM killer ("Exit 34: Unavailable: task process or
# child process killed by oom killer") on the line-tables build only, which
# cost the whole invocation its results (KERN-3802's sibling failure mode).
NO_LINE_TABLES_TARGETS=(
  //max/kernels/test/gpu/nn:attention/test_mha_sm100_qkv_fp8_d64_prefill.mojo.test
  //max/kernels/test/gpu/nn:attention/test_mha_sm100_qkv_fp8_d128_prefill.mojo.test
  //max/kernels/test/gpu/nn:attention/test_mha_sm100_ws_bm32.mojo.test
  //max/kernels/test/gpu/nn:attention/test_mha_sm100_ws_bm32_splitk.mojo.test
  //max/kernels/test/gpu/nn:test_flash_attention.mojo.test
  //max/kernels/test/gpu/nn:test_mha_causal_mask_depth_64.mojo.test
  //max/kernels/test/gpu/nn:test_mha_causal_mask_depth_128.mojo.test
  # Same OOM (Exit 34): it aborted the line-tables invocation on 2026-11-14
  # and 2026-11-15, so those nights swept about half of the targets.
  //max/kernels/test/gpu/nn:attention/test_mha_sm100_ws_bm32_fuse_gqa_tail_rows.mojo.test
)

# Graph capture records the conv routes' scratch buffers as graph memory
# nodes, which needs the allocator's stream-ordered path. With the pool
# disabled (memcheck and initcheck) each scratch is a 1:1 allocation made
# outside the graph, so a replay writes into memory the record-time free
# already returned -- which is what these tests record and replay, not a
# kernel bug. They run in a second invocation with the memory manager on;
# their own output comparisons still gate, and the sanitizer still sees
# violations outside the pool.
POOL_ON_TARGETS=(
  //max/kernels/test/gpu/nn:test_conv2d_im2col_graph_capture.mojo.test
  //max/kernels/test/gpu/nn:test_conv3d_qslice_sm100_graph_replay.mojo.test
)

# Expand the caller's patterns (honoring `-//...` excludes) to concrete test
# targets, for splitting off NO_LINE_TABLES_TARGETS and for the findings scan.
POS=""
NEG=""
for a in "$@"; do
  case "$a" in
    -*) NEG="$NEG - ${a#-}" ;;
    *) POS="${POS:+$POS + }$a" ;;
  esac
done
EXPANDED=()
if [ -n "$POS" ]; then
  while IFS= read -r t; do [ -n "$t" ] && EXPANDED+=("$t"); done \
    < <(./bazelw query "tests($POS)$NEG" 2>/dev/null)
fi
# CS_SHARD=k/n keeps slice k (1-based) of n, so one lane can run on several
# runners. A label hashes to the same slice every night, which keeps each
# target's history in one job. The other slices become negative patterns, so
# bazel still skips manual and incompatible targets as the caller's patterns do.
queried="${#EXPANDED[@]}"
SHARD_EXCLUDES=()
if [ -n "${CS_SHARD:-}" ] && [ "$queried" -eq 0 ]; then
  # Without the target list every shard would sweep the whole suite.
  echo "::error::bazel query matched no tests, so shard $CS_SHARD cannot be selected"
  exit 2
fi
if [ -n "${CS_SHARD:-}" ]; then
  k="${CS_SHARD%/*}"
  n="${CS_SHARD#*/}"
  mine=()
  for t in "${EXPANDED[@]}"; do
    if [ $(($(printf %s "$t" | cksum | cut -d' ' -f1) % n + 1)) -eq "$k" ]; then
      mine+=("$t")
    else
      SHARD_EXCLUDES+=("-$t")
    fi
  done
  EXPANDED=(${mine[@]+"${mine[@]}"})
  echo ">>> shard $CS_SHARD: ${#EXPANDED[@]} of $queried targets"
  if [ "${#EXPANDED[@]}" -eq 0 ]; then
    echo ">>> nothing to sweep in this shard; the other shards cover the rest"
    exit 0
  fi
fi
NO_LT_SELECTED=()
NO_LT_EXCLUDES=()
for h in "${NO_LINE_TABLES_TARGETS[@]}"; do
  NO_LT_EXCLUDES+=("-$h")
  for t in ${EXPANDED[@]+"${EXPANDED[@]}"}; do
    [ "$t" = "$h" ] && NO_LT_SELECTED+=("$h")
  done
done
POOL_ON_SELECTED=()
POOL_ON_EXCLUDES=()
if [ -n "$POOL" ]; then
  for h in "${POOL_ON_TARGETS[@]}"; do
    POOL_ON_EXCLUDES+=("-$h")
    for t in ${EXPANDED[@]+"${EXPANDED[@]}"}; do
      [ "$t" = "$h" ] && POOL_ON_SELECTED+=("$h")
    done
  done
fi
if [ "$queried" -eq 0 ]; then
  # The query failed or matched nothing: one run over the caller's patterns.
  EXPANDED=("$@")
  NO_LT_EXCLUDES=()
fi

LOG="$RESULTS/run.log"
echo ">>> tool=$TOOL targets=$# results=$RESULTS" | tee "$LOG"

# Every bazel invocation goes through `run_bazel` so its exit status is
# *captured* rather than discarded by the `tee` pipe: there is no `-e` under
# `set -uo pipefail`, and the pipeline's own status is `tee`'s.
#
# The status is NOT itself a gate -- under `--error-exitcode 1` a lane's benign
# findings turn PASSING targets into bazel FAILs, which is why the gate below
# keys off violation markers. It is recorded because "bazel never reached the
# test phase" and "every target failed to build" must not read as "clean";
# `report_execution` below turns that into a hard failure (KERN-3802).
bazel_status=0
run_bazel() {
  ./bazelw "$@" 2>&1 | tee -a "$LOG"
  local status="${PIPESTATUS[0]}"
  [ "$status" -ne 0 ] && bazel_status="$status"
  return 0
}

# Targets go after a `--` separator so negative patterns (e.g. `-//pkg:target`)
# passed by the caller are parsed as target patterns, not flags.
if [ "$TOOL" = "redzone" ]; then
  # No compute-sanitizer; the allocator validates guard patterns at free time.
  run_bazel test "${COMMON[@]}" \
    --test_env=MODULAR_DEBUG_DEVICE_ALLOCATOR=out-of-bounds \
    -- "$@"
else
  # --require-cuda-init no: tests that only print generated assembly never
  # initialize CUDA, which the tool otherwise reports as an error.
  RUNUNDER="$CS --tool $TOOL --target-processes all --launch-timeout 0 --error-exitcode 1 --require-cuda-init no $EXTRA"
  # Exclude filecheck tests under the compute-sanitizer lanes: they can't run
  # under `--run_under`, and one (test_gather_nd_oob) is a deliberate
  # expect_crash OOB that would surface a spurious memcheck "out of bounds"
  # finding. Restrict to `gpu`-tagged tests while we're at it.
  CS_FLAGS=("${COMMON[@]}" "--test_tag_filters=gpu,-filecheck" --run_under="$RUNUNDER")
  [ -n "$POOL" ] && CS_FLAGS+=("$POOL")
  if [ "${#NO_LT_SELECTED[@]}" -lt "${#EXPANDED[@]}" ] \
     && [ "${#POOL_ON_SELECTED[@]}" -lt "${#EXPANDED[@]}" ]; then
    run_bazel test "${CS_FLAGS[@]}" \
      --mojocopt=--debug-level --mojocopt=line-tables \
      ${MOJOCOPTS[@]+"${MOJOCOPTS[@]}"} \
      -- "$@" ${NO_LT_EXCLUDES[@]+"${NO_LT_EXCLUDES[@]}"} \
      ${POOL_ON_EXCLUDES[@]+"${POOL_ON_EXCLUDES[@]}"} \
      ${SHARD_EXCLUDES[@]+"${SHARD_EXCLUDES[@]}"}
  fi
  if [ "${#NO_LT_SELECTED[@]}" -gt 0 ]; then
    echo ">>> ${#NO_LT_SELECTED[@]} target(s) without line tables" | tee -a "$LOG"
    run_bazel test "${CS_FLAGS[@]}" \
      ${MOJOCOPTS[@]+"${MOJOCOPTS[@]}"} \
      -- "${NO_LT_SELECTED[@]}"
  fi
  if [ "${#POOL_ON_SELECTED[@]}" -gt 0 ]; then
    echo ">>> ${#POOL_ON_SELECTED[@]} target(s) with the memory manager on" | tee -a "$LOG"
    run_bazel test "${COMMON[@]}" "--test_tag_filters=gpu,-filecheck" \
      --run_under="$RUNUNDER" \
      --mojocopt=--debug-level --mojocopt=line-tables \
      ${MOJOCOPTS[@]+"${MOJOCOPTS[@]}"} \
      -- "${POOL_ON_SELECTED[@]}"
  fi
fi

# --- Extract findings from each target's test.log -----------------------------
# Markers that indicate a *real* finding. Deliberately precise: we key off
# specific violation phrases ONLY, never the bare "ERROR SUMMARY: N" count --
# that count also tallies "Internal Sanitizer Error" (the SM100 nvjet/cuBLAS
# instrumentation gap), which would false-positive on every GEMM test that uses
# a vendor reference. Those are reported separately as coverage gaps below.
#
# NOTE: we deliberately gate on the *device-side* initcheck marker
# ("Uninitialized __global__ memory read" -- a real in-kernel read of
# uninitialized global memory) and NOT on the *host-side* "Host API memory
# access error / Uninitialized access ... on access by cudaMemcpy source".
# The latter is dominated by benign noise: kernels legitimately leave masked
# or padded output positions unwritten and the tests copy the whole buffer
# back to host, which trips initcheck on ~30 nn tests. Gating on it would make
# the lane permanently red on non-bugs; the device-side marker is the
# high-signal one (it already catches e.g. the qslice_conv3d uninit read).
MARKERS='Invalid __(global|shared|local|device)__|Race reported|Barrier error|Uninitialized __global__|misaligned address|is out of bounds|MemoryManager detected a device buffer (under|over)flow|CUDA_EXCEPTION|illegal memory access'
echo "" | tee -a "$LOG"
echo "==================== FINDINGS SUMMARY ($TOOL) ====================" | tee -a "$LOG"
found_any=0
for tgt in "${EXPANDED[@]}"; do
  # //pkg:name -> bazel-testlogs/pkg/name/test.log
  rel="${tgt#//}"; rel="${rel/://}"
  tl="bazel-testlogs/$rel/test.log"
  [ -f "$tl" ] || continue
  if [ "$TOOL" = synccheck ]; then
    # Same marker set, minus the one class we can prove is the tool's own gap:
    # a divergence attributed to a `named_barrier` call site. PTX permits one
    # barrier name to be reached from several instruction addresses (that IS a
    # partial-CTA rendezvous); synccheck models a barrier as one address and
    # reports every SM100 attention/MLA rendezvous as divergent. NVIDIA has no
    # `--suppressions` for synccheck, so the filter lives here. It removes
    # nothing else -- a plain `barrier()` divergence, which is what a real
    # desynchronized block looks like, still reports.
    hits="$("$CLASSIFY" --markers "$MARKERS" "$tl" 2>>"$LOG" | head -40)"
  elif [ "$TOOL" = initcheck ]; then
    # Same marker set, minus the one class we can prove is the tool's own gap:
    # an uninitialized read whose whole device stack is a vendor library's,
    # which compute-sanitizer does not instrument (cuDNN's padded staging
    # buffers). NVIDIA's `--suppressions` cannot express "no Mojo frame", so
    # the filter lives here. It removes nothing else: a report carrying any
    # `.mojo` frame still gates, which is what every finding in the four conv
    # targets looked like before the lane zeroed what the vendor writes.
    hits="$("$CLASSIFY_INITCHECK" --markers "$MARKERS" "$tl" 2>>"$LOG" | head -40)"
  else
    hits="$(grep -nE "$MARKERS" "$tl" 2>/dev/null | grep -vE 'ERROR SUMMARY: 0 errors' | head -40)"
  fi
  if [ -n "$hits" ]; then
    found_any=1
    echo "" | tee -a "$LOG"
    echo "### $tgt" | tee -a "$LOG"
    echo "$hits" | tee -a "$LOG"
    cp "$tl" "$RESULTS/$(echo "$rel" | tr '/:' '__').log"
  fi
done
[ "$found_any" = 0 ] && echo "(no findings markers in scanned test logs)" | tee -a "$LOG"

# Bazel test failures stay ungated in general -- under `--error-exitcode 1` a
# lane's benign findings turn ~33 PASSING initcheck targets into bazel FAILs,
# which is exactly why the gate keys off violation markers instead.
#
# The initcheck lane needs one addition. `-D FA4_WS_POISON=1` makes a broken
# split-K no-initialization contract surface as the test's own AssertionError
# rather than as a sanitizer marker, so the marker grep alone would report
# green over it. `_startup.mojo` prints "Unhandled exception caught during
# execution" whenever `main` raises, which distinguishes a test that actually
# raised from one that merely inherited compute-sanitizer's exit code.
#
# A raise is NOT sufficient on its own, though. `test_mla_index_kpool` raises
# `CUDA call failed: CUDA_ERROR_INVALID_VALUE` on a device-to-device copy
# under this lane on PLAIN MAIN, with no poison and no local changes -- it is
# the pool being disabled (`--//:gpu_disable_memory_manager`), not the
# workspace fill. Gating on any raise therefore reports an unrelated
# pre-existing failure as a poison finding. Driver/API errors are excluded:
# a violated no-initialization contract propagates NaN and fails the test's
# own numerical comparison, it does not make a CUDA call reject its arguments.
#
# Scoped to initcheck deliberately: memcheck, racecheck and synccheck each
# have pre-existing raisers (test_toppminp_gpu's AssertionError under warp
# serialization, test_topk_topp_sampling_with_dist's CUDA_ERROR_LAUNCH_FAILED),
# so gating them here would just trade one red lane for another. Those want
# their own tickets, not a gate flip.
if [ "$TOOL" = "initcheck" ]; then
  for tgt in "${EXPANDED[@]}"; do
    rel="${tgt#//}"; rel="${rel/://}"
    tl="bazel-testlogs/$rel/test.log"
    raise="$(grep -m1 -A1 'Unhandled exception caught during execution' "$tl" \
      2>/dev/null)"
    [ -n "$raise" ] || continue
    # Driver/API failure, not a numerical contract violation -- see above.
    case "$raise" in *"CUDA call failed"*) continue ;; esac
    found_any=1
    echo "" | tee -a "$LOG"
    echo "### $tgt raised while -D FA4_WS_POISON=1 was set" | tee -a "$LOG"
    echo "$raise" | tee -a "$LOG"
    cp "$tl" "$RESULTS/$(echo "$rel" | tr '/:' '__').log"
  done
fi
echo "==================================================================" | tee -a "$LOG"
echo ">>> full logs under $RESULTS" | tee -a "$LOG"

# --- Report how much the lane actually measured -------------------------------
# The marker scan above answers "did a test report a violation?". It cannot
# answer "did any test run?", and the two must not collapse into the same
# answer: on 2026-10-09 every target failed to build, no test.log held a
# marker, and the sweep exited 0 -- a green check over an empty measurement
# that the nightly-SHA train then recorded as a healthy run (KERN-3802).
#
# So bazel's own executed-test tally, which is the only trustworthy evidence
# that tests ran, is the gate here. Zero executed tests is a hard failure
# whatever the markers say. It is deliberately NOT a floor on the count: the
# sweep is also dispatchable over a single target, so "at least one" is all
# that can be asserted from the caller's patterns.
#
# Nothing else about bazel's status is gated -- see the `run_bazel` note above
# and the findings gate below: partial coverage gaps (Internal Sanitizer
# Errors, the odd FAILED TO BUILD) stay triage-from-logs, not regressions.
executed_total="$(
  # bazel says "1 out of 1 test" -- singular -- for a one-test invocation and
  # "1 out of 2 tests" otherwise, so the noun is optional.
  grep -oE 'Executed [0-9]+ out of [0-9]+ tests?' "$LOG" \
    | awk '{ total += $2 } END { print total + 0 }'
)"
echo ">>> RESULT tool=$TOOL executed=$executed_total findings=$found_any bazel_status=$bazel_status" \
  | tee -a "$LOG"

if [ "$executed_total" -eq 0 ]; then
  echo "::error::compute-sanitizer sweep ($TOOL) executed 0 tests (bazel exit $bazel_status): the lane measured nothing, so its findings are not evidence. Check the build failures above." \
    | tee -a "$LOG"
  exit 2
fi

# Exit non-zero when a real violation marker was found, so this doubles as a CI
# gate (and gives local callers a meaningful exit status). Internal Sanitizer
# Errors and other bazel failures are intentionally NOT gated here -- they are
# coverage gaps (e.g. SM100 cuBLAS) to triage from the logs, not regressions.
#
# 0 = ran and clean, 1 = ran and a marker was found, 2 = did not run.
exit "$found_any"

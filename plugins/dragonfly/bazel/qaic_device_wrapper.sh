#!/bin/bash
##===----------------------------------------------------------------------===##
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the MAX License:
# https://modular.com/legal/max-license
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
##===----------------------------------------------------------------------===##

# Wrapper that acquires exclusive access to QAIC device(s) via flock before
# running a test.  Each device gets its own lock file; the wrapper claims
# QAIC_DEVICE_COUNT locks (default 1) and exports QAIC_VISIBLE_DEVICES with
# the claimed indices, ordered card by card.
#
# Usage:
#   QAIC_DEVICE_COUNT=2 ./qaic_device_wrapper.sh <test_command> [args...]
#
# Or via Bazel:
#   bazel test --run_under=//plugins/dragonfly:qaic_device_wrapper ...
#
# QAIC_DEVICE_LOCK_NOWAIT=1 fails instead of waiting for a claimed device.
#
# A leading --tests-only runs anything but a Bazel test as is, for a
# `--run_under` that `bazel run` also applies.

set -euo pipefail

if [ "${1:-}" = "--tests-only" ]; then
    shift
    if [ -z "${TEST_TMPDIR:-}" ]; then
        exec "$@"
    fi
fi

# If the caller already set QAIC_VISIBLE_DEVICES, don't override it.
if [ -n "${QAIC_VISIBLE_DEVICES+x}" ]; then
    exec "$@"
fi

# Allow callers to redirect lock files off /tmp when root overlay is full.
LOCK_DIR="${QAIC_DEVICE_LOCK_DIR:-${TMPDIR:-/tmp}/qaic_device_locks}"
mkdir -p "$LOCK_DIR"

NEEDED="${QAIC_DEVICE_COUNT:-1}"

# A test that runs entirely on virtual devices opens no accelerator, so it
# takes no lock and needs no device present. `--run_under` is set by the dragonfly
# configs for every test, with or without the `qaic` tag, so this is where
# such a test opts out.
if [ "$NEEDED" -eq 0 ]; then
    exec "$@"
fi

# Count available devices. `nullglob` is load-bearing: without it a glob that
# matches nothing yields the pattern itself, so a host with no devices counted
# one and went on to claim a lock named after it.
shopt -s nullglob
NUM_DEVICES=0
for _ in /dev/accel/accel*; do
    NUM_DEVICES=$((NUM_DEVICES + 1))
done
shopt -u nullglob

# A host without /dev/accel has no QAIC driver at all, so the test never
# asked for a device (for example a clang-tidy check).
if [ ! -d /dev/accel ]; then
    exec "$@"
fi

if [ "$NUM_DEVICES" -eq 0 ]; then
    echo "qaic_device_wrapper: no QAIC devices found in /dev/accel/" >&2
    exit 1
fi

# Health-filter the QID pool. A kernel timeout poisons a device into an
# error state; until it recovers, every open() on it fails with ENODEV,
# so handing it out fails the test regardless of the lock. qaic-util's
# QID order matches the SDK enumeration QAIC_VISIBLE_DEVICES filters.
#
# The pool is also ordered by card, because multi-card tests number their
# ranks card by card and QID order need not follow the cards. A card is the
# devices that share a board serial; cards sort by their lowest PCI address,
# and devices within a card by PCI address. Every process computes the same
# order, so claiming in it keeps the lock order consistent.
QAIC_UTIL=/opt/qti-aic/tools/qaic-util
READY=()
READY_CARD=()
NOT_READY=()
if [ -x "$QAIC_UTIL" ]; then
    while read -r qid card status; do
        [ "$qid" -lt "$NUM_DEVICES" ] || continue
        if [ "$status" = "Ready" ]; then
            READY+=("$qid")
            READY_CARD+=("$card")
        else
            NOT_READY+=("$qid:$status")
        fi
    done < <("$QAIC_UTIL" -q 2>/dev/null |
        awk '
            /^QID /{qid = $2; qids[++n] = qid}
            /Status:/{s = $0; sub(/.*Status:/, "", s); status[qid] = s}
            /PCI Address:/{p = $0; sub(/.*PCI Address:/, "", p); pci[qid] = tolower(p)}
            /Board serial:/{b = $0; sub(/.*Board serial:/, "", b); serial[qid] = b}
            END {
                for (i = 1; i <= n; i++) {
                    q = qids[i]
                    card[q] = (serial[q] != "") ? serial[q] : "unknown"
                    if (!(card[q] in first) || pci[q] < first[card[q]])
                        first[card[q]] = pci[q]
                }
                for (i = 1; i <= n; i++) {
                    q = qids[i]
                    printf "%s %s %08d %s %s %s\n", first[card[q]], pci[q], q, q, card[q], status[q]
                }
            }' |
        sort -k1,1 -k2,2 -k3,3 | cut -d' ' -f4-)
fi
if [ "${#NOT_READY[@]}" -gt 0 ]; then
    echo "qaic_device_wrapper: skipping devices not Ready: ${NOT_READY[*]}" >&2
fi
if [ "${#READY[@]}" -eq 0 ]; then
    # qaic-util missing or unparseable: assume the whole pool is healthy, and
    # one card, since nothing says where the cards split.
    for ((i = 0; i < NUM_DEVICES; i++)); do
        READY+=("$i")
        READY_CARD+=("unknown")
    done
fi

if [ "$NEEDED" -gt "${#READY[@]}" ]; then
    echo "qaic_device_wrapper: need $NEEDED devices but only ${#READY[@]} ready (of $NUM_DEVICES present)" >&2
    exit 1
fi

CLAIMED=()
CLAIMED_FDS=()

try_claim() {
    local fd
    exec {fd}>"$LOCK_DIR/device_$1.lock"
    if flock -n "$fd"; then
        CLAIMED+=("$1")
        CLAIMED_FDS+=("$fd")
        return 0
    fi
    exec {fd}>&-
    return 1
}

release_claimed() {
    local fd
    for fd in "${CLAIMED_FDS[@]}"; do
        exec {fd}>&-
    done
    CLAIMED=()
    CLAIMED_FDS=()
}

# First pass, without blocking. Traffic between devices on one card stays on
# the card, so take the first card that has enough free devices. Only when no
# card has enough does the test spread across cards, taking any free devices in
# pool order.
for card in $(printf '%s\n' "${READY_CARD[@]}" | uniq); do
    for idx in "${!READY[@]}"; do
        [ "${#CLAIMED[@]}" -ge "$NEEDED" ] && break
        [ "${READY_CARD[$idx]}" = "$card" ] || continue
        try_claim "${READY[$idx]}" || true
    done
    [ "${#CLAIMED[@]}" -ge "$NEEDED" ] && break
    release_claimed
done
if [ "${#CLAIMED[@]}" -lt "$NEEDED" ]; then
    for i in "${READY[@]}"; do
        [ "${#CLAIMED[@]}" -ge "$NEEDED" ] && break
        try_claim "$i" || true
    done
fi

# With QAIC_DEVICE_LOCK_NOWAIT set, a busy device fails the test rather than
# queueing inside its timeout.
if [ "${#CLAIMED[@]}" -lt "$NEEDED" ] && [ -n "${QAIC_DEVICE_LOCK_NOWAIT:-}" ]; then
    echo "qaic_device_wrapper: only ${#CLAIMED[@]} of $NEEDED devices free and QAIC_DEVICE_LOCK_NOWAIT is set" >&2
    exit 1
fi

# Second pass: block on remaining devices if we still need more.
# Iterating in index order avoids circular-wait deadlocks.
if [ "${#CLAIMED[@]}" -lt "$NEEDED" ]; then
    for i in "${READY[@]}"; do
        [ "${#CLAIMED[@]}" -ge "$NEEDED" ] && break
        # Skip devices we already claimed.
        for c in "${CLAIMED[@]}"; do
            [ "$i" -eq "$c" ] && continue 2
        done
        exec {fd}>"$LOCK_DIR/device_$i.lock"
        flock "$fd"
        CLAIMED+=("$i")
    done
fi

# The second pass appends after the first, so restore the pool's card order.
ORDERED=()
for i in "${READY[@]}"; do
    for c in "${CLAIMED[@]}"; do
        [ "$i" -eq "$c" ] && ORDERED+=("$i")
    done
done

VISIBLE=$(IFS=,; echo "${ORDERED[*]}")
export QAIC_VISIBLE_DEVICES="$VISIBLE"

exec "$@"

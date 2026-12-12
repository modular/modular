#!/bin/bash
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

# Detects number and memory amounts of local GPUs.
# Outputs relevant bazelrc lines, stamped with the host fingerprint unless a
# probe failed.
# With --fingerprint, prints only the fingerprint.

set -euo pipefail

# Changes only across a reboot or a container restart. Containers on one node
# share the kernel's boot_id, hence PID 1's start time as well.
host_fingerprint() {
    if [[ "$(uname)" == "Linux" ]]; then
        local boot_id pid1_start
        boot_id=$(cat /proc/sys/kernel/random/boot_id 2>/dev/null || echo unknown)
        # Field 22, counted from after the comm field, which may contain spaces.
        pid1_start=$(sed 's/.*) //' /proc/1/stat 2>/dev/null | awk '{print $20}')
        echo "${boot_id}-${pid1_start:-unknown}"
    else
        sysctl -n kern.boottime | sed -E 's/^\{ sec = ([0-9]+).*/\1/'
    fi
}

if [[ "${1:-}" == "--fingerprint" ]]; then
    host_fingerprint
    exit 0
fi

# A failed probe may be transient (driver still loading, device permissions
# not yet granted). Its fallback has no fingerprint stamp, so the bazel
# wrappers do not cache it and probe again on the next run.
probe_failed() {
    echo "warning: GPU probe failed, assuming no local GPUs for this run: $1" >&2
    echo "# local-resources: probe failed, not cached"
    echo "build --local_resources=gpu-memory=0"
    exit 0
}

if [[ "$(uname)" == "Linux" ]]; then
    if command -v nvidia-smi > /dev/null; then
        # One line per GPU, in MiB. GPU-less images can still ship nvidia-smi,
        # which then fails to reach the driver.
        if ! output=$(nvidia-smi --query-gpu=memory.total --format=noheader,nounits); then
            probe_failed "nvidia-smi: $output"
        fi
        # We assume all GPUs are the same, so just grab the first
        mem_mib="$(echo "$output" | head -n 1)"
        if [[ ! "$mem_mib" =~ ^[0-9]+$ ]]; then
            # Unified-memory parts (GB10 / DGX Spark, Jetson) have no dedicated
            # GPU memory: nvidia-smi answers [N/A] and the pool is system RAM,
            # so use MemTotal.
            mem_gib=$(awk '/^MemTotal:/ {printf "%d", $2 / 1048576}' /proc/meminfo)
            echo "warning: nvidia-smi reported '$mem_mib' as total GPU memory;" \
                "assuming unified memory and using ${mem_gib} GiB of system" \
                "RAM" >&2
        else
            # We specify GiB for local memory
            mem_gib=$(( mem_mib / 1024 ))
        fi

        gpu_count=$(echo "$output" | wc -l)
    elif command -v amd-smi > /dev/null; then
        if ! command -v jq > /dev/null; then
            echo "error: jq not found, necessary for gpu memory detection with amd-smi. please install jq." >&2
            exit 1
        fi
        # As with nvidia-smi, GPU-less images can ship amd-smi without the
        # amdgpu driver loaded.
        if ! output=$(amd-smi static --vram --json 2>/dev/null); then
            probe_failed "'amd-smi static --vram' exited non-zero"
        fi
        # For simplicity, we're assuming that this is output in MB
        unit=$(echo "$output" | jq -r '.gpu_data[0].vram.size.unit')
        if [[ "$unit" != "MB" ]]; then
            echo "error: assumed ami-smi output outputs MB, got $unit" >&2
            exit 1
        fi
        # We assume all GPUs are the same, so just grab the first
        mem_mb=$(echo "$output" | jq -r '.gpu_data[0].vram.size.value')
        mem_gib=$(( mem_mb * 1000000 / 1073741824 ))

        gpu_count=$(echo "$output" | jq '.gpu_data | length')
    elif command -v rocm-smi > /dev/null; then
        # This is the older alternative to amd-smi.
        # The output is more confusing to parse, it doesn't seem worth it to support.
        echo "error: local resource detection for AMD GPUs only supported with amd-smi, which was not found." >&2
        exit 1
    else
        # No GPUs
        echo "# host-fingerprint: $(host_fingerprint)"
        echo "build --local_resources=gpu-memory=0"
        exit 0
    fi
else # We assume Mac is the only other case
    if ! command -v jq > /dev/null; then
        echo "error: jq not found, necessary for gpu memory detection on macos. please install jq." >&2
        exit 1
    fi
    mem_gb=$(system_profiler SPHardwareDataType -json | jq --raw-output '.SPHardwareDataType[0].physical_memory' | cut -d ' ' -f 1)
    mem_gib=$(( mem_gb * 1000000000 / 1073741824 ))

    gpu_count=1
fi

echo "# host-fingerprint: $(host_fingerprint)"
echo "build --local_resources=gpu-memory=$mem_gib"
# At this point, we assume we have at least 1 GPU
echo "build --local_resources=gpu-1=1"
if (( gpu_count >= 2 )); then
    echo "build --local_resources=gpu-2=1"
fi
if (( gpu_count >= 4 )); then
    echo "build --local_resources=gpu-4=1"
fi
if (( gpu_count >= 8 )); then
    echo "build --local_resources=gpu-8=1"
fi

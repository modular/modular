# ===----------------------------------------------------------------------=== #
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
# ===----------------------------------------------------------------------=== #
"""Exports the tiny audio-video bundle for a GPU on a CPU-only build action.

Runs :func:`diffusion_bundle.export_tiny_av_bundle` under MAX's virtual-device
mode, so a build worker with no accelerator compiles the five stub stages for
``--target`` and writes the whole bundle (MEFs, weights, ``bundle.json``) to
``--out``. ``precompiled_pipeline_mefs`` runs it as a cacheable build action
and engine-rt's ``h3_stub_av_gpu_test`` serves the result on the GPU.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from diffusion_bundle import export_tiny_av_bundle
from max.driver import (
    Accelerator,
    set_virtual_cpu_target,
    set_virtual_device_api,
    set_virtual_device_count,
    set_virtual_device_target_arch,
)
from max.engine import InferenceSession

# Mojo's --target-accelerator vendor names, as device APIs.
_APIS = {"nvidia": "cuda", "amdgpu": "hip", "amd": "hip"}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--target", required=True, help="GPU target 'vendor:arch'."
    )
    parser.add_argument(
        "--cpu-target", required=True, help="Host-CPU codegen descriptor."
    )
    args = parser.parse_args(argv)
    vendor, _, arch = args.target.partition(":")
    api = _APIS.get(vendor, vendor)
    # Host code must run on the consuming GPU host, not on this worker's CPU.
    set_virtual_cpu_target(args.cpu_target)
    set_virtual_device_api(api)
    set_virtual_device_target_arch(arch)
    set_virtual_device_count(1)
    session = InferenceSession(devices=[Accelerator(0)])
    export_tiny_av_bundle(args.out, session, device_api=api, device_ordinal=0)


if __name__ == "__main__":
    main()

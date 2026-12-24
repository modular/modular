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
"""Dragonfly fp16 matmul package.

Production dispatch runs through `DragonflyMatmulUniversal` (defined in
`matmul_universal` in this package):

- `adapter` — host-side `matmul` entry point (routes to DragonflyMatmulUniversal)
  and `matmul_device`, the device body that `mo.matmul` runs (`MatmulOp` in
  `declarative.mojo`).
- `device_adapter` — device-callable `matmul_impl` / `matmul_kernel` for
  inline use from other NSP kernels (also routes to DragonflyMatmulUniversal).
- `registrations` — the MXFP6, MXFP8 and fused-GEMV matmul op registrations.

Supporting modules:

- `matmul_universal` / `matmul_universal_impl` — the `DragonflyMatmulUniversal`
  generic per-NSP tile backend and its device implementation.
- `matmul_smem_alloc` — VTCM buffer layout shared by host and device.
- `epilogue` — matmul epilogue helpers (`matmul_no_epilogue`, etc.).
- `matmul_hmx` — VTCM-budget tile-sizing for the generic backend
  (`get_matmul_params_generic`).

Re-exports the host `matmul` and the registrations so package consumers
(`from .matmul import matmul` / `from .matmul import *`) keep working.
"""

from .adapter import matmul
from .registrations import *

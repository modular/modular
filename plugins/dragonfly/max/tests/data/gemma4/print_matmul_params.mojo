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
"""Batch (K, N, M) -> (MC, KC, NC) tile-size lookup for the offline MXFP6
weight converter (`convert_fp16_to_crouton_to_mxfp6.py`, same directory).

Host-only (no `DeviceContext`), built for one chip with
`--target-accelerator`, whose VTCM size the tile sizes depend on: calls the real
`get_matmul_params_generic[.float16]` (`matmul_hmx.mojo`) -- the same
tile-sizing the fp16 generic-batch matmul backend uses in production -- to
report the (MC, KC, NC) the crouton layout must match. Mirrors
`max/kernels/benchmarks/qaic/linalg/_print_params_msweep.mojo`'s padding and
call pattern, but batches many shapes through ONE process (Mojo process
startup is not free, and the converter queries this for every distinct
tensor shape at two M values each) and emits machine-parseable output instead
of a human-readable dump.

Input: one `K,N,M` triple per line, either via stdin or `--shapes-file
<path>`. Output: one `K,N,M,MC,KC,NC` line per input triple, in input order.

Run (ai100 shown; `qaic:aic200` for ai200):

```bash
printf '5376,16384,2\n5376,16384,1024\n' | \
  mojo --target-accelerator=qaic:aic100 \
  -I plugins/dragonfly/max/kernels/src \
  plugins/dragonfly/max/tests/data/gemma4/print_matmul_params.mojo
# 5376,16384,2,32,1792,256
# 5376,16384,1024,512,896,256
```
"""

from std.collections.string import atol
from std.io.io import _FDOpen
from std.math import ceildiv
from std.sys import argv, stdin

from builtin_kernels.qaic.matmul.matmul_hmx import get_matmul_params_generic


def _emit_params(K: Int, N: Int, M: Int) raises:
    comptime HMX_M: Int = 32
    var M_pad = ceildiv(M, HMX_M) * HMX_M
    var K_pad = ceildiv(K, HMX_M) * HMX_M
    var N_pad = ceildiv(N, HMX_M) * HMX_M
    var p = get_matmul_params_generic[.float16](M_pad, N_pad, K_pad)
    print(K, N, M, p.MC, p.KC, p.NC, sep=",")


def _process_line(line: StringSpan) raises:
    var stripped = line.strip()
    if not stripped:
        return
    var parts = List(stripped.split(","))
    if len(parts) != 3:
        raise Error("expected 'K,N,M', got: " + String(stripped))
    _emit_params(atol(parts[0]), atol(parts[1]), atol(parts[2]))


def main() raises:
    var args = argv()
    var shapes_file = ""
    var i = 1
    while i < len(args):
        if args[i] == "--shapes-file" and i + 1 < len(args):
            shapes_file = String(args[i + 1])
            i += 2
        else:
            i += 1

    if shapes_file:
        var content = open(shapes_file, "r").read()
        for line in content.split_lines():
            _process_line(line)
        return

    # A single, reused `_FDOpen` handle: `input()` opens a fresh `FILE*` on a
    # `dup`'d fd per call, which loses libc's internal read-ahead buffer
    # between calls and truncates input after the first line on a pipe.
    with _FDOpen["r"](stdin) as f:
        while True:
            var line: String
            try:
                line = f.readline()
            except:
                break  # EOF
            _process_line(line)

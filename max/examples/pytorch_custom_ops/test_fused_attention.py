# ===----------------------------------------------------------------------=== #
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
# ===----------------------------------------------------------------------=== #

"""Checks the fused attention custom op that `whisper.py` uses.

`whisper.py` downloads a model and a dataset, so it doesn't run as a test.
This runs the same op on random inputs and compares it with PyTorch.
"""

from pathlib import Path

import torch
from max.experimental.torch import CustomOpLibrary

op_library = CustomOpLibrary(Path(__file__).parent / "operations")
fused_attention_custom = op_library.fused_attention_custom[{"BN": 16, "BD": 8}]


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    query, key, value = (torch.randn(32, 32, device=device) for _ in range(3))

    result = torch.empty_like(query)
    fused_attention_custom(result, query, key, value)

    expected = torch.softmax(query @ key.T, dim=1) @ value
    # The GPU kernel multiplies float32 on tensor cores, which round the
    # inputs to TF32, so allow about 1e-2 of error.
    torch.testing.assert_close(result, expected, atol=1e-2, rtol=0)
    print("Fused attention matches PyTorch on", device)

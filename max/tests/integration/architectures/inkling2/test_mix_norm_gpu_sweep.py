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
"""The full shape sweep of the fused attn_res mixture + sublayer norm.

Postsubmit only. The session fixture compiles every unique key with symbolic
token count up front so ``precompile_mefs`` records them on a CPU worker.
test_mix_norm_gpu runs the two presubmit cases.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping

import pytest
from _mix_norm_check import MixNormKey, compile_cases, run_case
from max.dtype import DType
from max.tensor import Tensor

_CASES: list[tuple[int, int, int, DType]] = [
    (4608, 5, 4, DType.float32),
    (4608, 1, 1, DType.bfloat16),
    (4608, 1, 4, DType.float32),
    (100, 5, 4, DType.bfloat16),
    # 2-3 blocks at >= 256 tokens take the native-staging, two-CTA fast path
    # when hidden is not a multiple of 8; 255 tokens and a hidden past the
    # narrow CTA fall back.
    (100, 256, 2, DType.bfloat16),
    (100, 256, 3, DType.float32),
    (4608, 255, 3, DType.bfloat16),
    (6000, 256, 3, DType.bfloat16),
    # The shared-memory path: a persistent grid (more tokens than two CTAs
    # per SM, with a ragged last round), one CTA per token, a hidden short of
    # the CTA's 4608, and each partial dtype.
    (4608, 256, 2, DType.float32),
    (4608, 256, 3, DType.bfloat16),
    (4608, 700, 1, DType.float32),
    (4608, 1024, 1, DType.bfloat16),
    (4608, 700, 4, DType.bfloat16),
    (4608, 301, 2, DType.float32),
    (4608, 301, 6, DType.float32),
    (4608, 301, 8, DType.float32),
    (4608, 5, 8, DType.bfloat16),
    (4600, 700, 3, DType.float32),
    (1000, 700, 5, DType.bfloat16),
]

_KEYS: tuple[MixNormKey, ...] = (
    *(
        (hidden, num_blocks, partial_dtype, 0)
        for hidden, _, num_blocks, partial_dtype in _CASES
    ),
    *((4608, 3, DType.bfloat16, row) for row in range(3)),
)


@pytest.fixture(scope="session")
def compiled() -> Mapping[MixNormKey, Callable[..., Tensor]]:
    return compile_cases(_KEYS)


@pytest.mark.parametrize(
    ("hidden", "tokens", "num_blocks", "partial_dtype"),
    _CASES,
)
def test_mix_norm_matches_unfused(
    compiled: Mapping[MixNormKey, Callable[..., Tensor]],
    hidden: int,
    tokens: int,
    num_blocks: int,
    partial_dtype: DType,
) -> None:
    run_case(compiled, hidden, tokens, num_blocks, partial_dtype, num_queries=1)


def test_mix_norm_global_layer_rows(
    compiled: Mapping[MixNormKey, Callable[..., Tensor]],
) -> None:
    """Each of a global layer's three query rows matches its own mixture."""
    run_case(compiled, 4608, 3, 3, DType.bfloat16, num_queries=3)

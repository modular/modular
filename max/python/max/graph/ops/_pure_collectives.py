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
"""Runtime switch between the two forms of the collective ops."""

import os

# TODO(GEX-4624): Remove the switch and the old form once the pure ops have
# run on shadow traffic and been on by default.
PURE_COLLECTIVES_ENV_VAR = "MODULAR_MAX_ENABLE_PURE_DISTRIBUTED_OPS"


def use_pure_collectives() -> bool:
    """Returns whether collective ops stage their pure form.

    The pure form takes only tensors; the graph compiler allocates the signal
    buffers and orders the collectives. Read when each op is staged, so the
    switch applies without a rebuild. Only the literal ``"1"`` enables it.
    """
    return os.environ.get(PURE_COLLECTIVES_ENV_VAR, "0") == "1"

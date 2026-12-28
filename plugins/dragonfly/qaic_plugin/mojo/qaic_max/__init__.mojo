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
"""The dragonfly-specific MAX APIs that live outside the `max` package.

Dragonfly code imports these from `qaic_max` instead of from the `max` overlay
paths, so those paths can move here without touching every call site.
"""

from qaic_max.hal.execution_config import (
    AI100ExecutionConfiguration,
    AI200ExecutionConfiguration,
    NPUExecutionConfiguration,
)

from .device_context_extension import *

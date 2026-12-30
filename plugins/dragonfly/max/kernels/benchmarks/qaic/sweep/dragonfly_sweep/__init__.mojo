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

# The dragonfly backend of the benchmark-sweep library: implements the
# `SweepBackend` interface (`bench_sweep.backend`) for the dragonfly target, so the
# open-source sweep library holds nothing target-specific. This is where the
# target's answers live and where they change.

from .backend import dragonfly_sweep_backend

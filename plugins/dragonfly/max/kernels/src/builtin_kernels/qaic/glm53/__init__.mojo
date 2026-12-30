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
"""GLM-5.3-Flash kernels for dragonfly (AI100): KDA's short causal conv and
gated delta-rule recurrence, and mHC's mapping and write-back.

Correctness-first ports of the torch oracles on `main`
(`max/tests/integration/architectures/glm5_next/{kda,mhc}/torch_reference.py`):
scalar fp32 arithmetic in VTCM, operands moved by UDMA, no tuning.
"""

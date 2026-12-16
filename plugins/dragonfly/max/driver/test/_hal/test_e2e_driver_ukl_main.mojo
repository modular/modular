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

from qaic_max._qaic_target_info import default_qaic_accelerator
from test_e2e_driver_ukl import run_e2e_driver_ukl_tests


def main() raises:
    run_e2e_driver_ukl_tests[default_qaic_accelerator()]()

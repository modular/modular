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

from max.gpu.primitives.grid_controls import (
    PDL,
    launch_dependent_grids,
    wait_on_dependent_grids,
)
from max.gpu.host import get_gpu_target
from max.gpu.host.compile import _compile_code


def control_dep_grids_kernel():
    wait_on_dependent_grids()
    launch_dependent_grids()


# CHECK-LABEL: test_grid_control_primitives
# CHECK: griddepcontrol.wait
# CHECK: call.uni max__plugin_cuda___init____w
# CHECK: griddepcontrol.launch_dependents
# CHECK: griddepcontrol.wait
# CHECK: call.uni max__plugin_cuda___init____w
# CHECK: griddepcontrol.launch_dependents
def test_grid_control_primitives() raises:
    print("== test_grid_control_primitives")
    print(
        _compile_code[
            control_dep_grids_kernel,
            emission_kind="asm",
            target=get_gpu_target["sm_90"](),
        ]()
    )
    print(
        _compile_code[
            control_dep_grids_kernel,
            emission_kind="asm",
            target=get_gpu_target["sm_90a"](),
        ]()
    )


def control_dep_grids_kernel_context():
    with PDL():
        pass


# CHECK-LABEL: test_grid_control_primitives_context
# CHECK: griddepcontrol.wait
# CHECK: call.uni max__plugin_cuda___init____w
# CHECK: griddepcontrol.launch_dependents
def test_grid_control_primitives_context() raises:
    print("== test_grid_control_primitives_context")
    print(
        _compile_code[
            control_dep_grids_kernel_context,
            emission_kind="asm",
            target=get_gpu_target["sm_90a"](),
        ]()
    )


# The decision follows the target the kernel compiles for, not the host's
# accelerator: sm_80 has no PDL.
# CHECK-LABEL: test_grid_control_primitives_sm80
# CHECK-NOT: griddepcontrol
# CHECK-LABEL: == done
def test_grid_control_primitives_sm80() raises:
    print("== test_grid_control_primitives_sm80")
    print(
        _compile_code[
            control_dep_grids_kernel,
            emission_kind="asm",
            target=get_gpu_target["sm_80"](),
        ]()
    )


def main() raises:
    test_grid_control_primitives()
    test_grid_control_primitives_context()
    test_grid_control_primitives_sm80()
    print("== done")

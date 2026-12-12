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

from std.sys.info import (
    CompilationTarget,
    _TargetType,
    _accelerator_arch,
    _current_target,
)
from std.testing import assert_true, TestSuite

from max.gpu.host import DefaultDeviceTypeEncoder, default_accelerator
from max.gpu.host.info import _encoder_target_for


def _same_target[a: _TargetType, b: _TargetType]() -> Bool:
    return __mlir_attr[
        `#kgen.param.identical<`, a, `, `, b, `> : !kgen.scalar<bool>`
    ]


def test_host_target_encodes_as_itself() raises:
    comptime host = CompilationTarget.current()
    assert_true(_same_target[_encoder_target_for[host](), _current_target()]())


def test_accelerator_encodes_as_itself_unless_its_plugin_asks_for_host() raises:
    comptime if _accelerator_arch() != "":
        comptime accelerator = default_accelerator()
        comptime if accelerator.stdlib_plugin.encode_device_types_with_host_layout:
            assert_true(
                _same_target[
                    _encoder_target_for[accelerator](), _current_target()
                ]()
            )
        else:
            assert_true(
                _same_target[
                    _encoder_target_for[accelerator](), accelerator._mlir_value
                ]()
            )


def test_encoder_reports_the_resolved_target() raises:
    comptime if _accelerator_arch() != "":
        comptime accelerator = default_accelerator()
        comptime Encoder = DefaultDeviceTypeEncoder[accelerator]
        assert_true(
            _same_target[
                Encoder.target()._mlir_value, _encoder_target_for[accelerator]()
            ]()
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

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
# start-stacktrace-capture
def func2() raises -> None:
    raise Error("Intentional error")


def func1() raises -> None:
    func2()


def main():
    try:
        func1()
    except as e:
        print(e)
        print("-" * 20)
        var stack_trace = e.get_stack_trace()
        if case .some(trace) = stack_trace:
            print(trace)
        else:
            print("No stack trace available")
            # end-stacktrace-capture

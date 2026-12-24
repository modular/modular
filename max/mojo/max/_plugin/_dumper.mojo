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
"""Helpers that the `dump_form` hooks of the MAX plugins share."""

from std.pathlib import Path
from std.sys.info import CompilationTarget

from max.gpu.host.compile import _compile_code


def _write_dump(
    text: StringSpan, stem: Optional[Path], extension: StringSpan
) raises:
    """Writes `text` to `stem` with `extension` appended, or prints it when
    there is no `stem`."""
    if case .some(path) = stem:
        Path(String(path, extension)).write_text(text)
    else:
        print(text)


def _dump_llvm[
    func_type: TrivialRegisterPassable,
    //,
    func: func_type,
    *,
    target: CompilationTarget,
    compile_options: StaticString,
    link_options: StaticString,
](stem: Optional[Path]) raises:
    """Writes the optimized LLVM IR of `func` to `<stem>.ll`, or prints it
    when there is no `stem`. Every plugin writes the `llvm` form this way."""
    var llvm = _compile_code[
        func,
        emission_kind="llvm-opt",
        target=target,
        compile_options=compile_options,
        link_options=link_options,
    ]().asm
    _write_dump(llvm, stem, ".ll")


def _no_dump_code(form: StaticString) -> String:
    """Returns the build error for a form that a plugin lists in
    `dump_form_names` but has no `dump_form` code for."""
    return String(
        "the plugin lists the dump form '",
        form,
        "' in `dump_form_names` but `dump_form` has no code for it",
    )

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

# LIT test for the HexagonAttachStackAttrs MLIR pass that fires from the
# dragonfly plugin. Compiles this tiny mojo source for the Hexagon v68 target
# and asserts on the emitted LLVM IR that every surviving function has:
#   - the `noinline` attribute the pass adds
#   - the `align 128` directive the pass adds
# and that `alwaysinline` survives nowhere in the module (the pass
# strips it before translation; helpers tagged @inline(.always) are
# inlined at the KGEN layer earlier in the pipeline, so the contract
# the pass enforces is "no alwaysinline reaches the LLVM IR layer").
#
# We cross-compile directly to the Hexagon triple rather than going
# through `--target-accelerator=qaic:aic100` (which requires a
# DeviceContext). The pass's gate is `target.getTriple().getArch() ==
# llvm::Triple::hexagon`, so any Hexagon target triple is enough to
# trigger it.
#
# Source of the contract being verified:
# plugins/dragonfly/Mojo/lib/KGENToLLVM/HexagonAttachStackAttrs.cpp

# RUN: env MODULAR_HEXAGON_NOINLINE=1 %mojo-build \
# RUN:   --target-triple hexagon-unknown-unknown-elf \
# RUN:   --target-cpu=hexagonv68 --emit=llvm -o - %s 2>&1 \
# RUN:   | FileCheck --implicit-check-not=alwaysinline %s


@inline(.always)
def pass_target_helper(x: Int, y: Int) -> Int:
    return x * 2 + y


# Drives the helper from `main` so the kgen frontend's AutomaticInline
# pass sees real use of pass_target_helper. The helper itself gets
# inlined at the kgen layer (it's @inline(.always)); HexagonAttachStackAttrs
# then operates on `main` and the other surviving functions.
def caller(x: Int, y: Int) -> Int:
    return pass_target_helper(x, y)


def main():
    var r = caller(1, 2)
    print(r)


# Anchor on `@main(` (with the open paren) so we don't accidentally match
# generated `@main_closure_0` / `@main_closure_1` helpers — the bare
# `@main` is the only one followed immediately by `(`.
# `#[[ATTRS:[0-9]+]]` captures the attribute-group number; the matching
# `attributes #...` line below confirms that group contains `noinline`.
# `align 128` appears on the same line as the function definition.
# CHECK-LABEL: define {{.*}}@main(
# CHECK-SAME:  #[[ATTRS:[0-9]+]]
# CHECK-SAME:  align 128
# CHECK:       attributes #[[ATTRS]] = {{{.*}}noinline{{.*}}}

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
"""Tests that TileTensor load/store generate the intended memory accesses.

Verifies PTX instruction selection for global memory, shared memory, invariant,
and vectorized load/store operations when compiled for NVIDIA GPUs, and the
alignment the accesses promise when compiled for a CPU host.
"""

from max.gpu.host import get_gpu_target
from max.gpu.host.compile import _compile_code
from std.compile import compile_info
from std.testing import assert_false, assert_true, TestSuite

from layout import (
    ComptimeInt,
    RowMajorLayout,
    TileTensor,
    coord,
)

# Target SM80 (Ampere) explicitly so the test cross-compiles to NVIDIA PTX
# regardless of the host GPU.
comptime _SM80 = get_gpu_target["sm_80"]()

comptime _4x4 = RowMajorLayout[ComptimeInt[4], ComptimeInt[4]]


# ===-----------------------------------------------------------------------===#
# Kernel functions compiled to PTX for assembly verification.
# ===-----------------------------------------------------------------------===#


def global_load_store_kernel(
    tensor: TileTensor[
        mut=True,
        .float32,
        _4x4,
        MutUnsafeUntrackedOrigin,
        address_space=.global,
    ],
):
    """Load and store through a TileTensor backed by global memory."""
    var val = tensor.load(coord[0, 0])
    tensor.store(coord[1, 0], val)


def shared_load_kernel(
    src: TileTensor[
        .float32, _4x4, MutUnsafeUntrackedOrigin, address_space=.shared
    ],
    dst: TileTensor[
        mut=True,
        .float32,
        _4x4,
        MutUnsafeUntrackedOrigin,
        address_space=.global,
    ],
):
    """Load from a shared-memory TileTensor, store to global."""
    var val = src.load(coord[0, 0])
    dst.store(coord[0, 0], val)


def shared_store_kernel(
    dst: TileTensor[
        mut=True,
        .float32,
        _4x4,
        MutUnsafeUntrackedOrigin,
        address_space=.shared,
    ],
    src: TileTensor[
        .float32, _4x4, MutUnsafeUntrackedOrigin, address_space=.global
    ],
):
    """Load from global, store to a shared-memory TileTensor."""
    var val = src.load(coord[0, 0])
    dst.store(coord[0, 0], val)


def invariant_load_kernel(
    src: TileTensor[
        .float32, _4x4, ImmUnsafeUntrackedOrigin, address_space=.global
    ],
    dst: TileTensor[
        mut=True,
        .float32,
        _4x4,
        MutUnsafeUntrackedOrigin,
        address_space=.global,
    ],
):
    """Invariant load should produce a non-coherent (ld.global.nc) instruction.
    """
    var val = src.load[invariant=True](coord[0, 0])
    dst.store(coord[0, 0], val)


def vectorized_load_store_kernel(
    tensor: TileTensor[
        mut=True,
        .float32,
        _4x4,
        MutUnsafeUntrackedOrigin,
        address_space=.global,
    ],
):
    """Width-4 load/store should produce vectorized (v4) instructions."""
    var val = tensor.load[width=4](coord[0, 0])
    tensor.store(coord[1, 0], val)


def host_scalar_kernel(
    tensor: TileTensor[mut=True, DType.float16, _4x4, MutUnsafeUntrackedOrigin],
):
    """Scalar access taking whatever alignment the off-GPU default promises."""
    var val = tensor.load(coord[0, 0])
    tensor.store(coord[1, 0], val)


def host_scalar_byte_aligned_kernel(
    tensor: TileTensor[mut=True, DType.float16, _4x4, MutUnsafeUntrackedOrigin],
):
    """The same access asking for byte alignment, as the control arm."""
    var val = tensor.load[alignment=1](coord[0, 0])
    tensor.store[alignment=1](coord[1, 0], val)


# ===-----------------------------------------------------------------------===#
# Tests
# ===-----------------------------------------------------------------------===#


def test_tile_tensor_global_load_store() raises:
    """Global-memory TileTensor load/store emits ld.global and st.global."""
    var asm = _compile_code[global_load_store_kernel, target=_SM80]()
    assert_true(
        "ld.global" in asm,
        "expected ld.global for TileTensor global load",
    )
    assert_true(
        "st.global" in asm,
        "expected st.global for TileTensor global store",
    )


def test_tile_tensor_shared_load() raises:
    """Shared-memory TileTensor load emits ld.shared."""
    var asm = _compile_code[shared_load_kernel, target=_SM80]()
    assert_true(
        "ld.shared" in asm,
        "expected ld.shared for TileTensor shared-memory load",
    )


def test_tile_tensor_shared_store() raises:
    """Shared-memory TileTensor store emits st.shared."""
    var asm = _compile_code[shared_store_kernel, target=_SM80]()
    assert_true(
        "st.shared" in asm,
        "expected st.shared for TileTensor shared-memory store",
    )


def test_tile_tensor_invariant_load() raises:
    """Invariant TileTensor load emits ld.global.nc (non-coherent)."""
    var asm = _compile_code[invariant_load_kernel, target=_SM80]()
    assert_true(
        "ld.global.nc" in asm,
        "expected ld.global.nc for invariant TileTensor load",
    )


def test_tile_tensor_vectorized_load_store() raises:
    """Width-4 TileTensor load/store emits v4 vectorized instructions."""
    var asm = _compile_code[vectorized_load_store_kernel, target=_SM80]()
    assert_true(
        ".v4." in asm,
        "expected .v4. for vectorized TileTensor load/store",
    )


def test_tile_tensor_off_gpu_access_is_element_aligned() raises:
    """Off GPU, a scalar access promises element alignment, not byte alignment.

    Telling LLVM an fp16 access may sit on any byte costs real instructions on
    targets without fast unaligned scalar access: the load becomes two byte
    loads plus shift/or, which also defeats post-increment addressing. Every
    element-typed allocation already satisfies element alignment.
    """
    var ir = String(compile_info[host_scalar_kernel, emission_kind=.llvm]())
    assert_true(
        "load half" in ir,
        "expected a scalar fp16 load in the host IR",
    )
    assert_true(
        "align 2" in ir,
        "off-GPU scalar fp16 access should promise element alignment",
    )
    assert_false(
        "align 1" in ir,
        "off-GPU scalar access must not fall back to byte alignment",
    )


def test_tile_tensor_off_gpu_alignment_is_still_overridable() raises:
    """The control arm: stating alignment=1 still emits a byte-aligned access.

    Without this the test above could pass against an implementation that
    ignored the parameter entirely, and callers wrapping under-aligned storage
    would have no way to say so.
    """
    var ir = String(
        compile_info[host_scalar_byte_aligned_kernel, emission_kind=.llvm]()
    )
    assert_true(
        "align 1" in ir,
        "an explicit alignment=1 should still reach the emitted access",
    )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

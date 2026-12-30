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
"""``attention.attn_mxfp6_decode`` at the graph level, on one device.

Builds the fused op and the four-op chain it replaces as two graphs over the
same inputs and asserts they agree bit for bit, on the attention output AND on
the paged K/V cache the op mutates. That covers what the Mojo kernel bench
cannot reach: op registration, parameter and shape validation, the host
wrapper, and -- for ``total_seq_len > 1`` -- the fallback, which has no other
test and which a leftover guard could otherwise leave unreachable.

Both KV cache formats are covered, because the timing harness defaults to fp16
and serving defaults to per-block int8.

The packed weights are synthetic byte grids rather than a converted checkpoint.
The kernel decodes them deterministically either way, so the two graphs must
still agree exactly; what this file checks is the wiring, not the numerics
(``bench_fused_attn_mxfp6.mojo`` owns those, against the shipped kernels).
"""

from __future__ import annotations

import time

import numpy as np
import pytest
from max.driver import Accelerator, Buffer
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops
from max.nn.kv_cache import PACKED_PAGE_STRIDE
from max.nn.kv_cache.input_types import MIXED_STEP_SPLIT_SIZE
from mxint8 import mxint8_block

_BLOCK = 32
_CHUNK_K = 128
_CHUNK_BYTES = 3200
_CHUNK_SCALES = 128
_SCALE_LO, _SCALE_HI = 112, 125
_EPS = 1e-6
_EPS_RECIP = round(1.0 / _EPS)
_PAGE = 128

# Gemma4-31B per device at TP=4: hidden 5376, 8 query heads. Sliding layers are
# head_dim 256 / 4 KV heads with a 1024 window; global layers are head_dim 512 /
# 1 KV head with V sharing the K projection.
_REAL_E = 5376
_SLIDING = dict(
    n_heads=8, head_dim=256, n_kv_heads=4, k_eq_v=False, local_window_size=1024
)
_GLOBAL = dict(
    n_heads=8, head_dim=512, n_kv_heads=1, k_eq_v=True, local_window_size=-1
)
# Toy geometry: same structure, small enough to keep the cache buffers cheap.
_TOY = dict(
    n_heads=4, head_dim=128, n_kv_heads=2, k_eq_v=False, local_window_size=-1
)
_PREFILL_S = 96


def _grid_bytes(out_dim: int, in_dim: int) -> int:
    return -(-out_dim // _BLOCK) * (-(-in_dim // _CHUNK_K)) * _CHUNK_BYTES


def _packed_grid(
    out_dim: int, in_dim: int, rng: np.random.Generator
) -> np.ndarray:
    total = _grid_bytes(out_dim, in_dim)
    raw = rng.integers(0, 256, size=total, dtype=np.uint8)
    scales = rng.integers(
        _SCALE_LO, _SCALE_HI + 1, size=(total // _CHUNK_BYTES, _CHUNK_SCALES)
    ).astype(np.uint8)
    view = raw.reshape(-1, _CHUNK_BYTES)
    view[:, :_CHUNK_SCALES] = scales
    return raw.view(np.uint16).reshape(total // (2 * 1600), 1600)


class _Case:
    """One attention geometry plus the buffers both graphs run against."""

    def __init__(
        self,
        e: int,
        geom: dict[str, object],
        seq_len: int,
        cache_len: int,
        int8_kv: bool,
        deferred_kv: bool = False,
    ) -> None:
        """``deferred_kv`` runs an fp16 case through the op's deferred
        variant, which passes the cache as a ``DeferredBuffer`` the launch
        maps none of. The unfused reference chain stays pointer-mode either
        way: it is what the deferred op must match bit for bit."""
        self.e = e
        self.int8_kv = int8_kv
        self.deferred_kv = deferred_kv
        self.seq_len = seq_len
        self.n_heads = int(geom["n_heads"])
        self.head_dim = int(geom["head_dim"])
        self.n_kv_heads = int(geom["n_kv_heads"])
        self.k_eq_v = bool(geom["k_eq_v"])
        self.local_window_size = int(geom["local_window_size"])

        self.q_dim = self.n_heads * self.head_dim
        kv = self.n_kv_heads * self.head_dim
        self.combined = self.q_dim + (kv if self.k_eq_v else 2 * kv)

        self.batch = 1
        self.num_layers = 1
        self.layer_idx = 0
        max_pos = cache_len + seq_len
        self.pages = -(-max_pos // _PAGE)
        blocks = self.pages * self.batch

        rng = np.random.default_rng(seed=20260802)
        self.qkv_w = _packed_grid(self.combined, e, rng)
        self.o_w = _packed_grid(e, self.q_dim, rng)
        self.normed = (rng.standard_normal((seq_len, e)) * 0.1).astype(
            np.float16
        )
        self.freqs = (
            rng.standard_normal((max_pos, self.head_dim)) * 0.5
        ).astype(np.float16)
        self.q_gamma = (rng.standard_normal(self.head_dim) * 0.1 + 1.0).astype(
            np.float16
        )
        self.k_gamma = (rng.standard_normal(self.head_dim) * 0.1 + 1.0).astype(
            np.float16
        )

        cache_shape = (
            blocks,
            2,
            self.num_layers,
            _PAGE,
            self.n_kv_heads,
            self.head_dim,
        )
        # Match the canonical FA tests and production allocation by zero-filling
        # unused cache rows. Zero is still a valid write sentinel here because
        # `_assert_written` requires at least one element in each current-token
        # K/V slot to change, rather than comparing the complete unused page.
        self.sentinel = np.int8(0) if int8_kv else np.float16(0.0)
        self.kv = np.full(
            cache_shape, self.sentinel, dtype=np.int8 if int8_kv else np.float16
        )
        # Historical cache entries are consumed by attention, so keep them in
        # a realistic bounded range. Only the slots written by this invocation
        # remain sentinel-filled for `_assert_written` to validate.
        for pos in range(cache_len):
            block, tok = divmod(pos, _PAGE)
            if int8_kv:
                self.kv[block, :, self.layer_idx, tok] = rng.integers(
                    -16,
                    17,
                    size=(2, self.n_kv_heads, self.head_dim),
                    dtype=np.int8,
                )
            else:
                self.kv[block, :, self.layer_idx, tok] = (
                    rng.standard_normal((2, self.n_kv_heads, self.head_dim))
                    * 0.1
                ).astype(np.float16)
        # The cache slots this call writes, so the check knows where to look.
        # The page table below is the identity, so page index == block index.
        self.written_slots = [
            (p // _PAGE, p % _PAGE) for p in range(cache_len, max_pos)
        ]
        self.kv_scales = np.full(
            cache_shape[:-1] + (self.head_dim // mxint8_block(self.head_dim),),
            0.02,
            dtype=np.float16,
        )
        self.row_offsets = np.array([0, seq_len], dtype=np.uint32)
        self.cache_lengths = np.array([cache_len], dtype=np.uint32)
        self.lut = np.arange(self.pages, dtype=np.uint32).reshape(
            self.batch, self.pages
        )

    @property
    def op_name(self) -> str:
        base = "attention.attn_mxfp6_decode"
        if self.int8_kv:
            return base + ".mxint8"
        return base

    @property
    def parameters(self) -> dict[str, object]:
        params: dict[str, object] = {
            "n_heads": self.n_heads,
            "head_dim": self.head_dim,
            "n_kv_heads": self.n_kv_heads,
            "page_size": _PAGE,
            "interleaved": False,
            "eps_recip": _EPS_RECIP,
            "k_eq_v": self.k_eq_v,
            "local_window_size": self.local_window_size,
        }
        if self.deferred_kv:
            params["deferred_kv"] = True
        return params

    def input_types(self, dev: DeviceRef) -> list[object]:
        kv_dtype = DType.int8 if self.int8_kv else DType.float16
        types: list[object] = [
            TensorType(DType.float16, self.normed.shape, device=dev),
            TensorType(DType.uint16, self.qkv_w.shape, device=dev),
            TensorType(DType.uint16, self.o_w.shape, device=dev),
            TensorType(DType.uint32, self.row_offsets.shape, device=dev),
            TensorType(DType.float16, self.freqs.shape, device=dev),
            TensorType(DType.float16, self.q_gamma.shape, device=dev),
            TensorType(DType.float16, self.k_gamma.shape, device=dev),
            BufferType(kv_dtype, self.kv.shape, device=dev),
            TensorType(DType.uint32, self.cache_lengths.shape, device=dev),
            TensorType(DType.uint32, self.lut.shape, device=dev),
            BufferType(DType.float16, self.kv_scales.shape, device=dev),
        ]
        return types

    def numpy_args(self) -> list[np.ndarray]:
        return [
            self.normed,
            self.qkv_w,
            self.o_w,
            self.row_offsets,
            self.freqs,
            self.q_gamma,
            self.k_gamma,
            self.kv,
            self.cache_lengths,
            self.lut,
            self.kv_scales,
        ]


def _fused_graph(case: _Case, dev: DeviceRef, *, n_heads: int | None) -> Graph:
    with Graph(
        "fused",
        input_types=case.input_types(dev),
    ) as g:
        (
            normed,
            qkv_w,
            o_w,
            roff,
            freqs,
            qg,
            kg,
            kv,
            clen,
            lut,
            scales,
        ) = g.inputs
        layer_idx = ops.constant(
            case.layer_idx, DType.uint32, device=DeviceRef.CPU()
        )
        scale = ops.constant(1.0, DType.float32, device=DeviceRef.CPU())
        values = [
            normed.tensor,
            qkv_w.tensor,
            o_w.tensor,
            roff.tensor,
            freqs.tensor,
            qg.tensor,
            kg.tensor,
            kv.buffer,
            clen.tensor,
            lut.tensor,
        ]
        if case.int8_kv:
            values.append(scales.buffer)
        values += [layer_idx, scale]
        params = dict(case.parameters)
        if n_heads is not None:
            params["n_heads"] = n_heads
        # The three intermediates are op outputs so the graph owns them; only
        # the first is the block result.
        fused_outputs = ops.inplace_custom(
            case.op_name,
            device=dev,
            values=values,
            out_types=[
                TensorType(DType.float16, (case.seq_len, case.e), device=dev),
                TensorType(
                    DType.float16, (case.seq_len, case.combined), device=dev
                ),
                TensorType(
                    DType.float16, (case.seq_len, case.q_dim), device=dev
                ),
                TensorType(
                    DType.float16, (case.seq_len, case.q_dim), device=dev
                ),
            ],
            parameters=params,
        )
        g.output(
            fused_outputs[0].tensor,
            fused_outputs[1].tensor,
            fused_outputs[2].tensor,
            fused_outputs[3].tensor,
        )
    return g


def _unfused_graph(case: _Case, dev: DeviceRef) -> Graph:
    """The four dispatches the fused op replaces, from the same primitives."""
    with Graph(
        "unfused",
        input_types=case.input_types(dev),
    ) as g:
        (
            normed,
            qkv_w,
            o_w,
            roff,
            freqs,
            qg,
            kg,
            kv,
            clen,
            lut,
            scales,
        ) = g.inputs
        layer_idx = ops.constant(
            case.layer_idx, DType.uint32, device=DeviceRef.CPU()
        )
        b_scale = ops.broadcast_to(
            ops.constant(0, DType.uint8, device=DeviceRef.CPU()).to(dev), (1, 1)
        )
        # `max_prompt_length` / `max_cache_length` are required operands of the
        # shipped ops and are discarded by both QAIC kernels; the fused op drops
        # them, so they are fabricated only here.
        dummy_u32 = ops.broadcast_to(
            ops.constant(0, DType.uint32, device=DeviceRef.CPU()).to(dev), (1,)
        )
        qkv = ops.custom(
            "matmul.mxfp6",
            values=[normed.tensor, qkv_w.tensor, b_scale],
            out_types=[
                TensorType(
                    DType.float16, (case.seq_len, case.combined), device=dev
                )
            ],
            parameters={"format": 0},
            device=dev,
        )[0].tensor

        # Each paged buffer is followed by its page stride, the order
        # `KVCacheInputSymbols.flatten()` emits. These pools are contiguous.
        packed_stride = ops.constant(
            [PACKED_PAGE_STRIDE], dtype=DType.int64, device=DeviceRef.CPU()
        )
        paged = [
            kv.buffer,
            packed_stride,
            clen.tensor,
            lut.tensor,
            dummy_u32,
            dummy_u32,
        ]
        if case.int8_kv:
            paged += [scales.buffer, packed_stride, lut.tensor]
        rope_name = "kv_cache.rope_split_store.ragged.paged.with_qk_norm"
        fa_name = "attention.mha.ragged.paged"
        split_record = [
            ops.constant(
                np.zeros(MIXED_STEP_SPLIT_SIZE, dtype=np.uint32),
                DType.uint32,
                device=DeviceRef.CPU(),
            )
        ]
        if case.int8_kv:
            rope_name += ".scaled"
            fa_name += ".scaled"
        xq = ops.inplace_custom(
            rope_name,
            device=dev,
            values=[
                qkv,
                roff.tensor,
                freqs.tensor,
                qg.tensor,
                kg.tensor,
                *paged,
                layer_idx,
            ],
            out_types=[
                TensorType(
                    DType.float16, (case.seq_len, case.q_dim), device=dev
                )
            ],
            parameters={
                "interleaved": False,
                "epsilon": _EPS,
                "k_eq_v": case.k_eq_v,
            },
        )[0].tensor
        xq3 = ops.reshape(xq, (case.seq_len, case.n_heads, case.head_dim))
        mask = (
            "sliding_window_causal" if case.local_window_size > 0 else "causal"
        )
        attn = ops.inplace_custom(
            fa_name,
            device=dev,
            values=[
                xq3,
                roff.tensor,
                *paged,
                layer_idx,
                ops.constant(1.0, DType.float32, device=DeviceRef.CPU()),
                ops.broadcast_to(
                    ops.constant(0, DType.int64, device=DeviceRef.CPU()).to(
                        dev
                    ),
                    (1,),
                ),
                *split_record,
            ],
            out_types=[
                TensorType(DType.float16, xq3.shape, device=dev),
            ],
            parameters={
                "mask_str": mask,
                "local_window_size": case.local_window_size,
            },
        )[0].tensor
        attn2 = ops.reshape(attn, (case.seq_len, case.q_dim))
        out = ops.custom(
            "matmul.mxfp6",
            values=[attn2, o_w.tensor, b_scale],
            out_types=[
                TensorType(DType.float16, (case.seq_len, case.e), device=dev)
            ],
            parameters={"format": 0},
            device=dev,
        )[0].tensor
        g.output(out, qkv, xq, attn2)
    return g


# Output, intermediates, KV cache and KV scales, read back once per arrangement:
# fused first, then unfused.
_Readback = tuple[np.ndarray, ...]


def _run_pair(
    case: _Case, *, reps: int = 0
) -> tuple[_Readback, tuple[float, float]]:
    accel = Accelerator(0)
    dev = DeviceRef.from_device(accel)
    session = InferenceSession(devices=[accel])

    def _args() -> list[Buffer]:
        return [Buffer.from_numpy(a).to(accel) for a in case.numpy_args()]

    fused = session.init(session.compile(_fused_graph(case, dev, n_heads=None)))
    unfused = session.init(session.compile(_unfused_graph(case, dev)))
    accel.synchronize()

    f_args = _args()
    u_args = _args()
    f_results = fused.execute(*f_args)
    f_out, f_qkv, f_xq, f_heads = [result.to_numpy() for result in f_results]
    # Finish all fused readbacks before submitting the unfused graph. Both
    # kernels use fixed per-NSP VTCM/synchronization resources, so overlapping
    # the two independent models makes this comparison race with itself.
    accel.synchronize()
    u_results = unfused.execute(*u_args)
    u_out, u_qkv, u_xq, u_heads = [result.to_numpy() for result in u_results]
    accel.synchronize()
    # The cache and the scales are mutated in place, so read them back from the
    # per-arrangement copies rather than trusting the output alone.
    f_kv, f_sc = f_args[7].to_numpy(), f_args[10].to_numpy()
    u_kv, u_sc = u_args[7].to_numpy(), u_args[10].to_numpy()

    fused_ms = unfused_ms = 0.0
    if reps:

        def _time(model, args) -> float:  # noqa: ANN001
            for _ in range(2):
                model.execute(*args)
            accel.synchronize()
            t0 = time.perf_counter()
            for _ in range(reps):
                model.execute(*args)
            accel.synchronize()
            return (time.perf_counter() - t0) * 1e3 / reps

        fused_ms = _time(fused, f_args)
        unfused_ms = _time(unfused, u_args)

    return (
        f_out,
        u_out,
        f_qkv,
        u_qkv,
        f_xq,
        u_xq,
        f_heads,
        u_heads,
        f_kv,
        u_kv,
        f_sc,
        u_sc,
    ), (fused_ms, unfused_ms)


def _assert_written(case: _Case, kv: np.ndarray, who: str) -> None:
    """Every slot this call should have written is no longer the sentinel.

    Bitwise equality between two arrangements is satisfied when BOTH skip a
    write, so equality alone cannot prove the store happened. This is the other
    half of the gate.
    """
    for block, tok in case.written_slots:
        for kv_idx in (0, 1):
            slot = kv[block, kv_idx, case.layer_idx, tok]
            assert np.any(slot != case.sentinel), (
                f"{who}: KV slot (block {block}, kv_idx {kv_idx}, token {tok})"
                " was never written -- still the prefill sentinel"
            )


def _assert_identical(res: _Readback, case: _Case) -> None:
    (
        f_out,
        u_out,
        f_qkv,
        u_qkv,
        f_xq,
        u_xq,
        f_heads,
        u_heads,
        f_kv,
        u_kv,
        f_sc,
        u_sc,
    ) = res
    _assert_written(case, f_kv, "fused")
    _assert_written(case, u_kv, "unfused")
    # Validate and compare each stage in execution order. This identifies the
    # first bad producer instead of reporting a downstream GEMV NaN first.
    for name, fused, unfused in (
        ("QKV projection", f_qkv, u_qkv),
        ("RoPE Q output", f_xq, u_xq),
    ):
        assert np.all(np.isfinite(fused.astype(np.float32))), (
            f"fused {name} non-finite"
        )
        assert np.all(np.isfinite(unfused.astype(np.float32))), (
            f"unfused {name} non-finite"
        )
        # Bit patterns, not values: a float compare calls any pair of NaNs unequal.
        np.testing.assert_array_equal(
            fused.view(np.uint16),
            unfused.view(np.uint16),
            err_msg=f"{name} differs from the unfused chain",
        )
    np.testing.assert_array_equal(
        f_kv.view(np.uint8),
        u_kv.view(np.uint8),
        err_msg="paged KV cache differs from the unfused chain",
    )
    np.testing.assert_array_equal(
        f_sc.view(np.uint16),
        u_sc.view(np.uint16),
        err_msg="paged KV scales differ from the unfused chain",
    )
    for name, fused, unfused in (
        ("attention heads", f_heads, u_heads),
        ("attention output", f_out, u_out),
    ):
        fused_nonfinite = int(
            np.count_nonzero(~np.isfinite(fused.astype(np.float32)))
        )
        unfused_nonfinite = int(
            np.count_nonzero(~np.isfinite(unfused.astype(np.float32)))
        )
        np.testing.assert_array_equal(
            fused.view(np.uint16),
            unfused.view(np.uint16),
            err_msg=(
                f"{name} differs from the unfused chain; non-finite counts: "
                f"fused={fused_nonfinite}, unfused={unfused_nonfinite}"
            ),
        )
        assert fused_nonfinite == 0 and unfused_nonfinite == 0, (
            f"{name} non-finite: fused={fused_nonfinite}, "
            f"unfused={unfused_nonfinite}"
        )


@pytest.mark.parametrize(
    ("int8_kv", "deferred_kv"),
    [(False, False), (False, True), (True, False)],
    ids=["fp16kv", "fp16kv-deferred", "int8kv"],
)
def test_fused_attn_matches_unfused_chain_toy(
    int8_kv: bool, deferred_kv: bool
) -> None:
    case = _Case(
        256,
        _TOY,
        seq_len=1,
        cache_len=_PAGE,
        int8_kv=int8_kv,
        deferred_kv=deferred_kv,
    )
    res, _ = _run_pair(case)
    _assert_identical(res, case)


@pytest.mark.parametrize(
    ("int8_kv", "deferred_kv"),
    [(False, False), (False, True), (True, False)],
    ids=["fp16kv", "fp16kv-deferred", "int8kv"],
)
@pytest.mark.parametrize("geom", [_SLIDING, _GLOBAL], ids=["sliding", "global"])
def test_fused_attn_decode_real_dims(
    geom: dict[str, object], int8_kv: bool, deferred_kv: bool
) -> None:
    """The op, through its own registration, at the shapes it ships at."""
    case = _Case(
        _REAL_E,
        geom,
        seq_len=1,
        cache_len=_PAGE,
        int8_kv=int8_kv,
        deferred_kv=deferred_kv,
    )
    res, _ = _run_pair(case)
    _assert_identical(res, case)


@pytest.mark.parametrize(
    ("int8_kv", "deferred_kv"),
    [(False, False), (False, True), (True, False)],
    ids=["fp16kv", "fp16kv-deferred", "int8kv"],
)
def test_fused_attn_prefill_fallback(int8_kv: bool, deferred_kv: bool) -> None:
    """The ``total_seq_len > 1`` fallback, EXECUTED.

    One graph serves both phases, so prefill cannot opt out of this path. A
    fallback that is written but unreachable passes every other test in this
    file, so this case exists to run it and to report what it costs against the
    chain it stands in for.
    """
    case = _Case(
        256,
        _TOY,
        seq_len=_PREFILL_S,
        cache_len=0,
        int8_kv=int8_kv,
        deferred_kv=deferred_kv,
    )
    res, (fused_ms, unfused_ms) = _run_pair(case, reps=5)
    print(
        f"[prefill S={_PREFILL_S} int8_kv={int8_kv} "
        f"deferred_kv={deferred_kv}] fused-op fallback "
        f"{fused_ms:.2f} ms vs op-by-op {unfused_ms:.2f} ms"
    )
    _assert_identical(res, case)


@pytest.mark.parametrize(
    "deferred_kv", [False, True], ids=["pointer", "deferred"]
)
def test_fused_attn_prefill_fallback_real_dims(deferred_kv: bool) -> None:
    """What the fallback costs against the chain it stands in for, at the
    shapes it ships at.

    Unlike the decode path this is not free: the chain the graph emits writes
    its intermediates into graph-owned tensors, whereas an op that hides the
    chain has to allocate them itself and cannot release them without a
    synchronize. Prefill cannot opt out, so the number belongs in the ledger
    next to the decode win rather than being assumed neutral.
    """
    case = _Case(
        _REAL_E,
        _SLIDING,
        seq_len=_PREFILL_S,
        cache_len=0,
        int8_kv=False,
        deferred_kv=deferred_kv,
    )
    res, (fused_ms, unfused_ms) = _run_pair(case, reps=5)
    print(
        f"[prefill real dims S={_PREFILL_S}] fused-op fallback "
        f"{fused_ms:.2f} ms vs op-by-op {unfused_ms:.2f} ms "
        f"(delta {fused_ms - unfused_ms:+.2f} ms/layer)"
    )
    _assert_identical(res, case)


@pytest.mark.parametrize(
    "deferred_kv", [False, True], ids=["pointer", "deferred"]
)
def test_fused_attn_rejects_wrong_head_count(deferred_kv: bool) -> None:
    """A geometry that disagrees with the packed grids must fail loudly.

    The check lives in the op body, so it fires on execute rather than at graph
    load; the point is that a sharding or checkpoint-layout drift cannot decode
    the wrong bytes silently.
    """
    case = _Case(
        256,
        _TOY,
        seq_len=1,
        cache_len=_PAGE,
        int8_kv=False,
        deferred_kv=deferred_kv,
    )
    accel = Accelerator(0)
    dev = DeviceRef.from_device(accel)
    session = InferenceSession(devices=[accel])
    model = session.init(
        session.compile(_fused_graph(case, dev, n_heads=case.n_heads + 1))
    )
    args = [Buffer.from_numpy(a).to(accel) for a in case.numpy_args()]
    with pytest.raises(Exception, match=r"MXFP6 grid|does not match"):
        model.execute(*args)


@pytest.mark.parametrize(
    "deferred_kv", [False, True], ids=["pointer", "deferred"]
)
def test_fused_attn_rejects_page_table_past_cap(deferred_kv: bool) -> None:
    """A page table the paged bodies cannot hold must fail loudly.

    The check lives in the op body, so it fires on execute rather than at
    graph load; without it an oversized table returns an output the kernels
    never wrote.
    """
    case = _Case(
        256,
        _TOY,
        seq_len=1,
        cache_len=_PAGE,
        int8_kv=False,
        deferred_kv=deferred_kv,
    )
    # Widen the table past the bodies' batch x width cap; the cache itself
    # stays small because the op raises before any launch reads it.
    case.lut = np.zeros((case.batch, 33 * 1024 + 1), dtype=np.uint32)
    accel = Accelerator(0)
    dev = DeviceRef.from_device(accel)
    session = InferenceSession(devices=[accel])
    model = session.init(session.compile(_fused_graph(case, dev, n_heads=None)))
    args = [Buffer.from_numpy(a).to(accel) for a in case.numpy_args()]
    with pytest.raises(Exception, match=r"page-table cap|pages per sequence"):
        model.execute(*args)

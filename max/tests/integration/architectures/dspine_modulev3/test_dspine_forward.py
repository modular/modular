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
"""Ragged context, block and bridge-write parity against the captured
per-block reference outputs."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from fixture import (
    TAPS,
    H,
    S,
    T,
    V,
    bf16,
    bridge_state_dict,
    config,
    golden,
    state_dict,
)
from max import functional as F
from max import tree
from max.driver import CPU, Accelerator, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, TensorType
from max.nn import Module
from max.nn.common_layers.kv_cache import PagedCacheValues, per_device_caches
from max.pipelines.architectures.dspine_modulev3.dspine import (
    DSpineBridge,
    DSpineDraft,
)
from max.tensor import Tensor, default_device
from max.tensor.sharding import DeviceMapping
from module_fixture import bridge_module, draft_module, module_config
from test_common.simple_kv_cache import paged_kv_cache_inputs

RTOL = 1.6e-2
ATOL = 1.6e-2
# The write matmul stores in bf16 and the fixtures scale the writes (0.32
# in the block fixture, 4x in the bridge fixture), so the comparison
# against the captured reference carries both roundings.
CTX_LENS = (S, S - 2)


class _ContextAndBlock(Module[..., tuple[Tensor, Tensor, Tensor, Tensor]]):
    def __init__(self, draft: DSpineDraft) -> None:
        self.draft = draft

    def forward(
        self,
        taps: Tensor,
        anchor_ids: Tensor,
        block_ids: Tensor,
        ctx_offsets: Tensor,
        block_offsets: Tensor,
        *kv: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        block_cache = PagedCacheValues.from_upstream(
            per_device_caches(self.draft.config.kv_params, kv),
            DeviceMapping.replicated(self.draft.mesh),
        )
        ctx_cache = replace(
            block_cache, cache_lengths=F.zeros_like(block_cache.cache_lengths)
        )
        self.draft.materialize(taps, ctx_offsets, ctx_cache)
        rows = self.draft.embed_tokens(block_ids)
        hidden, stash = self.draft.forward_block_with_stash(
            anchor_ids, rows, block_cache, block_offsets
        )
        return hidden, stash.raw, stash.rms, stash.packed


class _WindowAndBlock(Module[..., tuple[Tensor, Tensor, Tensor, Tensor]]):
    def __init__(self, draft: DSpineDraft) -> None:
        self.draft = draft

    def forward(
        self,
        ctx_taps: Tensor,
        window_taps: Tensor,
        anchor_ids: Tensor,
        block_ids: Tensor,
        ctx_offsets: Tensor,
        window_offsets: Tensor,
        block_offsets: Tensor,
        *kv: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        block_cache = PagedCacheValues.from_upstream(
            per_device_caches(self.draft.config.kv_params, kv),
            DeviceMapping.replicated(self.draft.mesh),
        )
        prefill_cache = replace(
            block_cache,
            cache_lengths=F.zeros_like(block_cache.cache_lengths),
        )
        self.draft.materialize(ctx_taps, ctx_offsets, prefill_cache)
        # The verify window lands one row before the block: a zero-accept
        # step commits one token, so the block overwrites the window's tail.
        window_cache = replace(
            block_cache,
            cache_lengths=block_cache.cache_lengths - 1,
        )
        self.draft.materialize(window_taps, window_offsets, window_cache)
        rows = self.draft.embed_tokens(block_ids)
        hidden, stash = self.draft.forward_block_with_stash(
            anchor_ids, rows, block_cache, block_offsets
        )
        return hidden, stash.raw, stash.rms, stash.packed


def test_forward_block_overwrites_the_verify_window() -> None:
    """The block's own store wins over the materialized verify window.

    A zero-accept step materializes ``1 + WIDTH`` window rows at the
    pre-step length, then writes its block one row in, so the block's
    rows overlap the window's tail and must overwrite it.
    """
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)
    cfg = module_config(device=device_ref)
    weights_rng = torch.Generator().manual_seed(21)
    sd = state_dict(weights_rng)
    embedding = torch.randn(V, H, generator=weights_rng).bfloat16()
    host = draft_module(
        {**sd, "embed_tokens.weight": embedding, "lm_head.weight": embedding},
        cfg,
    )
    with F.lazy(), default_device(device):
        probe = _WindowAndBlock(DSpineDraft(cfg))
    offsets_type = TensorType(DType.uint32, ["offsets"], device_ref)
    run = probe.compile(
        TensorType(DType.bfloat16, ["context_rows", TAPS * H], device_ref),
        TensorType(DType.bfloat16, ["window_rows", TAPS * H], device_ref),
        TensorType(DType.int64, ["blocks"], device_ref),
        TensorType(DType.int64, ["block_rows"], device_ref),
        offsets_type,
        offsets_type,
        offsets_type,
        *cfg.kv_params.flattened_kv_inputs(),
        weights={f"draft.{name}": value for name, value in host.parameters},
        session=InferenceSession(devices=[device]),
    )

    width = T - 1
    g = torch.Generator().manual_seed(22)
    ctx_taps = torch.randn(S, TAPS * H, generator=g).bfloat16()
    window_taps = torch.randn(1 + width, TAPS * H, generator=g).bfloat16()
    anchor = int(torch.randint(0, V, (1,), generator=g))
    block_ids = torch.cat(
        (torch.tensor([anchor]), torch.full((T - 1,), config().mask_token_id))
    )
    cache = paged_kv_cache_inputs(cfg.kv_params, [T], cache_lengths=[S + 1])
    outputs = run(
        Tensor.from_dlpack(ctx_taps).to(device),
        Tensor.from_dlpack(window_taps).to(device),
        Tensor.from_dlpack(block_ids[:1].contiguous()).to(device),
        Tensor.from_dlpack(block_ids).to(device),
        Tensor.from_dlpack(np.cumsum([0, S], dtype=np.uint32)).to(device),
        Tensor.from_dlpack(np.cumsum([0, 1 + width], dtype=np.uint32)).to(
            device
        ),
        Tensor.from_dlpack(np.cumsum([0, T], dtype=np.uint32)).to(device),
        *(Tensor.from_dlpack(buf) for buf in tree.leaves(cache)),
    )
    hidden, raw, rms, packed = (
        torch.from_dlpack(out.to(CPU())) for out in outputs
    )
    # The golden commits only the window's first row: the one-token
    # commit keeps it, and the block's store overwrites the rest before
    # attention reads them.
    case = golden("forward/window_overwrite")
    torch.testing.assert_close(
        hidden.float(), case["expected"], rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(raw.float(), case["raw"], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(
        rms, case["rms"].unsqueeze(-1), rtol=RTOL, atol=ATOL
    )
    torch.testing.assert_close(packed, case["packed"], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("window", [None, S], ids=["full", "sliding"])
def test_forward_block_matches_reference(window: int | None) -> None:
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)
    cfg = module_config(
        replace(module_config().dspine, sliding_window=window),
        device=device_ref,
    )
    weights_rng = torch.Generator().manual_seed(21)
    sd = state_dict(weights_rng)
    embedding = torch.randn(V, H, generator=weights_rng).bfloat16()
    host = draft_module(
        {**sd, "embed_tokens.weight": embedding, "lm_head.weight": embedding},
        cfg,
    )
    # Host weights let the GPU record the graph before the first transfer.
    with F.lazy(), default_device(device):
        probe = _ContextAndBlock(DSpineDraft(cfg))
    offsets_type = TensorType(DType.uint32, ["offsets"], device_ref)
    run = probe.compile(
        TensorType(DType.bfloat16, ["context_rows", TAPS * H], device_ref),
        TensorType(DType.int64, ["blocks"], device_ref),
        TensorType(DType.int64, ["block_rows"], device_ref),
        offsets_type,
        offsets_type,
        *cfg.kv_params.flattened_kv_inputs(),
        weights={f"draft.{name}": value for name, value in host.parameters},
        session=InferenceSession(devices=[device]),
    )

    g = torch.Generator().manual_seed(22)
    taps = [torch.randn(s, TAPS * H, generator=g).bfloat16() for s in CTX_LENS]
    block_ids = torch.randint(0, V, (len(CTX_LENS) * T,), generator=g)
    block_lens = [T] * len(CTX_LENS)
    cache = paged_kv_cache_inputs(
        cfg.kv_params, block_lens, cache_lengths=CTX_LENS
    )
    outputs = run(
        Tensor.from_dlpack(torch.cat(taps)).to(device),
        Tensor.from_dlpack(block_ids[::T].contiguous()).to(device),
        Tensor.from_dlpack(block_ids).to(device),
        Tensor.from_dlpack(np.cumsum([0, *CTX_LENS], dtype=np.uint32)).to(
            device
        ),
        Tensor.from_dlpack(np.cumsum([0, *block_lens], dtype=np.uint32)).to(
            device
        ),
        *(Tensor.from_dlpack(buf) for buf in tree.leaves(cache)),
    )
    hidden, raw, rms, packed = (
        torch.from_dlpack(out.to(CPU())) for out in outputs
    )
    assert hidden.dtype == raw.dtype == torch.bfloat16
    for seq in range(len(taps)):
        rows = slice(seq * T, (seq + 1) * T)
        case = golden(
            f"forward/matches/{'full' if window is None else 'sliding'}/{seq}"
        )
        torch.testing.assert_close(
            hidden[rows].float(), case["expected"], rtol=RTOL, atol=ATOL
        )
        torch.testing.assert_close(
            raw[rows].float(), case["raw"], rtol=RTOL, atol=ATOL
        )
        torch.testing.assert_close(
            rms[rows], case["rms"].unsqueeze(-1), rtol=RTOL, atol=ATOL
        )
        torch.testing.assert_close(
            packed[rows], case["packed"], rtol=RTOL, atol=ATOL
        )


# The bridge cases drive a smaller standalone grid than the block cases, so
# their constants carry the BRIDGE_ prefix.
BRIDGE_H = 16
BRIDGE_C = 8
BRIDGE_R = 4
BRIDGE_V = 32
BRIDGE_L = 3
BRIDGE_T = 4
BRIDGE_BLOCKS = 3
BRIDGE_EPS = 1e-6
BRIDGE_H_SERVED = 5120
BRIDGE_BLOCKS_SERVED = 64


def _bridge_state_dict(g: torch.Generator) -> dict[str, torch.Tensor]:
    return bridge_state_dict(
        g,
        hidden=BRIDGE_H,
        code=BRIDGE_C,
        rank=BRIDGE_R,
        vocab=BRIDGE_V,
        layers=BRIDGE_L,
        write_scale=4.0,
    )


class _BridgeWrites(Module[..., list[Tensor]]):
    def __init__(self, bridge: DSpineBridge) -> None:
        self.bridge = bridge

    def forward(self, u: Tensor, anchor_ids: Tensor) -> list[Tensor]:
        outputs: list[Tensor] = []
        for layer in range(self.bridge.num_layers):
            h, packed, rms = self.bridge.write(
                u, anchor_ids, layer, fused=False
            )
            outputs.extend((h, packed, rms))
        return outputs


def test_write_matches_reference_at_every_layer() -> None:
    sd = _bridge_state_dict(torch.Generator().manual_seed(1))
    cfg = replace(
        module_config().dspine,
        hidden_size=BRIDGE_H,
        num_hidden_layers=BRIDGE_L,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=BRIDGE_V,
        block_size=BRIDGE_T,
        code_size=BRIDGE_C,
        rank=BRIDGE_R,
        bridge_eps=BRIDGE_EPS,
        feature_layers=tuple(range(BRIDGE_L)),
    )
    run = _BridgeWrites(bridge_module(sd, module_config(cfg))).compile(
        TensorType(DType.bfloat16, ["rows", BRIDGE_H], DeviceRef.CPU()),
        TensorType(DType.int64, ["blocks"], DeviceRef.CPU()),
    )
    rng = np.random.default_rng(2)
    u = torch.from_numpy(
        bf16(rng, BRIDGE_BLOCKS * BRIDGE_T, BRIDGE_H, scale=1.0)
    ).view(torch.bfloat16)
    anchor_ids = rng.integers(BRIDGE_V, size=(BRIDGE_BLOCKS,), dtype=np.int64)
    outputs = run(Tensor.from_dlpack(u), Tensor.from_dlpack(anchor_ids))
    for layer in range(BRIDGE_L):
        written = outputs[3 * layer]
        assert written.dtype == DType.bfloat16
        h = torch.from_dlpack(written).float()
        packed = torch.from_dlpack(outputs[3 * layer + 1])
        for b in range(BRIDGE_BLOCKS):
            rows = slice(b * BRIDGE_T, (b + 1) * BRIDGE_T)
            block = u[rows]
            case = golden(f"bridge/grid/{layer}/{b}")
            assert torch.equal(h[rows][0], block[0].float())
            torch.testing.assert_close(h[rows], case["h"], rtol=RTOL, atol=ATOL)
            torch.testing.assert_close(
                packed[rows], case["packed"], rtol=RTOL, atol=ATOL
            )


def test_delta_is_visible_against_u() -> None:
    """Fixture guard: the captured write must move the state, so the
    parity test above cannot pass on a dropped write."""
    rng = np.random.default_rng(2)
    u = bf16(rng, BRIDGE_T, BRIDGE_H, scale=1.0)
    u_t = torch.from_numpy(u.copy()).view(torch.bfloat16)
    h = golden("bridge/delta")["h"]
    delta = (h.float() - u_t.float()).abs().max().item()
    scale = u_t.float().abs().max().item()
    assert delta / scale > 0.01, (
        f"delta/u ratio {delta / scale:.4f} too small to test the write"
    )


class _FusedBridgeWrites(Module[..., list[Tensor]]):
    def __init__(self, bridge: DSpineBridge) -> None:
        self.bridge = bridge

    def forward(self, u: Tensor, anchor_ids: Tensor) -> list[Tensor]:
        outputs: list[Tensor] = []
        for layer in range(self.bridge.num_layers):
            h, packed, rms = self.bridge.write(u, anchor_ids, layer)
            outputs.extend((h, packed, rms))
        return outputs


def _bridge_types(
    device: DeviceRef, hidden: int
) -> tuple[TensorType, TensorType]:
    return (
        TensorType(DType.bfloat16, ["rows", hidden], device),
        TensorType(DType.int64, ["blocks"], device),
    )


def test_fused_write_cpu_arm_matches_the_staged_expressions() -> None:
    """On CPU the fused write's arms are the same staged expressions.

    Both methods evaluate the staged chain there, so this pins the CPU
    fallback of the fused write to the staged one; the fused kernels
    are GPU-only and are pinned by the GPU test below.
    """
    sd = _bridge_state_dict(torch.Generator().manual_seed(8))
    cfg = replace(
        module_config().dspine,
        hidden_size=BRIDGE_H,
        num_hidden_layers=BRIDGE_L,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=BRIDGE_V,
        block_size=BRIDGE_T,
        code_size=BRIDGE_C,
        rank=BRIDGE_R,
        bridge_eps=BRIDGE_EPS,
        feature_layers=tuple(range(BRIDGE_L)),
    )
    bridge = bridge_module(sd, module_config(cfg))
    rng = np.random.default_rng(9)
    u = torch.from_numpy(
        bf16(rng, BRIDGE_BLOCKS * BRIDGE_T, BRIDGE_H, scale=1.0)
    ).view(torch.bfloat16)
    anchor_ids = rng.integers(BRIDGE_V, size=(BRIDGE_BLOCKS,), dtype=np.int64)
    types = _bridge_types(DeviceRef.CPU(), BRIDGE_H)
    staged = _BridgeWrites(bridge).compile(*types)
    u_t = Tensor.from_dlpack(u)
    a_t = Tensor.from_dlpack(anchor_ids)
    staged_out = staged(u_t, a_t)
    fused = _FusedBridgeWrites(bridge).compile(*types)
    fused_out = fused(u_t, a_t)
    for layer in range(BRIDGE_L):
        for staged_v, fused_v in zip(
            staged_out[3 * layer : 3 * layer + 3],
            fused_out[3 * layer : 3 * layer + 3],
            strict=True,
        ):
            torch.testing.assert_close(
                torch.from_dlpack(staged_v),
                torch.from_dlpack(fused_v),
                rtol=0,
                atol=0,
            )


@pytest.mark.skipif(accelerator_count() == 0, reason="needs a GPU")
def test_fused_write_is_bit_identical_on_gpu() -> None:
    """The fused kernels produce the staged write's exact bits on GPU.

    Both arms compile for the GPU at the served hidden width over 256
    rows, so the fused arm takes the fused kernels. The served write
    covers 1024 rows at concurrency 64 (64 blocks of 16 slots); both
    row counts saturate the SMs and exceed the one-pass block tiers at
    hidden 5120, so both resolve to the default multi-pass tier with
    full SIMD, the tier the compiler's ``mo.reduce.add`` body takes.
    All three outputs, rms included, must agree bit for bit.
    """
    sd = bridge_state_dict(
        torch.Generator().manual_seed(8),
        hidden=BRIDGE_H_SERVED,
        code=BRIDGE_C,
        rank=BRIDGE_R,
        vocab=BRIDGE_V,
        layers=BRIDGE_L,
        write_scale=4.0,
    )
    cfg = replace(
        module_config().dspine,
        hidden_size=BRIDGE_H_SERVED,
        num_hidden_layers=BRIDGE_L,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=BRIDGE_V,
        block_size=BRIDGE_T,
        code_size=BRIDGE_C,
        rank=BRIDGE_R,
        bridge_eps=BRIDGE_EPS,
        feature_layers=tuple(range(BRIDGE_L)),
    )
    device = Accelerator()
    device_ref = DeviceRef.from_device(device)
    with F.lazy(), default_device(device):
        bridge = DSpineBridge(module_config(cfg))
        bridge.load_state_dict(
            {
                name.removeprefix(
                    "selected_prefix_bridge."
                ): Tensor.from_dlpack(value)
                for name, value in sd.items()
                if name.startswith("selected_prefix_bridge.")
            }
        )
    rng = np.random.default_rng(9)
    u = torch.from_numpy(
        bf16(rng, BRIDGE_BLOCKS_SERVED * BRIDGE_T, BRIDGE_H_SERVED, scale=1.0)
    ).view(torch.bfloat16)
    anchor_ids = rng.integers(
        BRIDGE_V, size=(BRIDGE_BLOCKS_SERVED,), dtype=np.int64
    )
    types = _bridge_types(device_ref, BRIDGE_H_SERVED)
    staged = _BridgeWrites(bridge).compile(*types)
    u_t = Tensor.from_dlpack(u).to(device)
    a_t = Tensor.from_dlpack(anchor_ids).to(device)
    staged_out = staged(u_t, a_t)
    fused = _FusedBridgeWrites(bridge).compile(*types)
    fused_out = fused(u_t, a_t)
    for layer in range(BRIDGE_L):
        for staged_v, fused_v in zip(
            staged_out[3 * layer : 3 * layer + 3],
            fused_out[3 * layer : 3 * layer + 3],
            strict=True,
        ):
            torch.testing.assert_close(
                torch.from_dlpack(staged_v.to(CPU())),
                torch.from_dlpack(fused_v.to(CPU())),
                rtol=0,
                atol=0,
            )

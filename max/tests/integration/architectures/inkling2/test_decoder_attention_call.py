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
"""How the decoder calls its attention site, tracing nothing.

A local layer whose three streams are one tensor (the unlooped case) passes it
once, under its own subgraph name, so the graph compiler sees one value behind
its three projections; a global layer's streams, and a looped local layer's,
differ and keep three inputs.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, TypedDict

import pytest
from max import functional as F
from max.driver import CPU
from max.dtype import DType
from max.graph import DeviceRef
from max.nn.kv_cache import MHAKVCacheParams
from max.pipelines.architectures.inkling2.layers import decoder_layer
from max.pipelines.architectures.inkling2.layers.decoder_layer import (
    Inkling2DecoderLayer,
)
from max.pipelines.architectures.inkling2.model_config import (
    ExpertFormat,
    Inkling2TextConfig,
)
from max.tensor import Tensor, default_device, default_dtype

HIDDEN = 256
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 128

_TEXT = Inkling2TextConfig(
    hidden_size=HIDDEN,
    num_hidden_layers=2,
    rms_norm_eps=1e-6,
    vocab_size=512,
    unpadded_vocab_size=512,
    num_attention_heads=HEADS,
    head_dim=HEAD_DIM,
    num_key_value_heads=KV_HEADS,
    swa_num_attention_heads=HEADS,
    swa_head_dim=HEAD_DIM,
    swa_num_key_value_heads=KV_HEADS,
    sliding_window_size=64,
    d_rel=16,
    rel_extent=64,
    log_scaling_alpha=0.1,
    log_scaling_n_floor=128,
    qk_l2_clip_threshold=22.627416997969522,
    rel_l2_clip_threshold=8.0,
    sconv_kernel_size=4,
    local_layer_ids=(0,),
    n_layers_per_attn_res_block=2,
    attn_res_normalize_values=True,
    n_routed_experts=8,
    num_experts_per_tok=2,
    intermediate_size=128,
    route_scale=1.0,
    mlp_gate_softcap=4.0,
    mlp_up_softcap=25.0,
    final_logit_softcapping=30.0,
    model_max_length=4096,
)


class _SiteCall(TypedDict):
    """The attention site's subgraph name and call arguments."""

    name: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


class _Called(Exception):
    """Ends the forward once the attention site's call is recorded."""


LOOP_RANK = 8


def _call(
    monkeypatch: pytest.MonkeyPatch, layer_idx: int, *, looped: bool = False
) -> _SiteCall:
    calls: list[_SiteCall] = []

    def as_subgraph(site: Any, *, name: str) -> Any:
        def call(*args: Any, **kwargs: Any) -> None:
            calls.append(_SiteCall(name=name, args=args, kwargs=kwargs))
            raise _Called

        return call

    monkeypatch.setattr(decoder_layer, "as_subgraph", as_subgraph)
    with F.lazy(), default_device(CPU()), default_dtype(DType.bfloat16):
        layer = Inkling2DecoderLayer(
            text_config=_TEXT,
            layer_idx=layer_idx,
            kv_params=MHAKVCacheParams(
                dtype=DType.bfloat16,
                n_kv_heads=KV_HEADS,
                head_dim=HEAD_DIM,
                num_layers=1,
                page_size=128,
                devices=[DeviceRef.CPU()],
            ),
            num_devices=1,
            device=DeviceRef.CPU(),
            expert_format=ExpertFormat.BF16,
            use_subgraphs=True,
            loop_rank=LOOP_RANK if looped else None,
        )
        h = Tensor.zeros([4, HIDDEN])
        messages = (
            [Tensor.zeros([4, HIDDEN]) for _ in range(4)] if looped else None
        )
        unused: Any = SimpleNamespace()
        with pytest.raises(_Called):
            layer(
                h,
                [],
                None,
                h,
                unused,
                unused,
                unused,
                unused,
                unused,
                unused,
                loop_messages=messages,
            )
    return calls[0]


def test_an_unlooped_local_layer_passes_its_input_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _call(monkeypatch, 0)
    assert seen["name"] == "inkling2_local_block_start_attention_one_input"
    assert len(seen["args"]) == 2
    assert "x_k" not in seen["kwargs"] and "x_v" not in seen["kwargs"]


def test_a_global_layer_keeps_its_three_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _call(monkeypatch, 1)
    assert seen["name"] == "inkling2_global_attention"
    assert len(seen["args"]) == 2
    assert {"x_k", "x_v"} <= set(seen["kwargs"])


def test_a_looped_local_layer_keeps_its_three_inputs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _call(monkeypatch, 0, looped=True)
    assert seen["name"] == "inkling2_local_block_start_attention"
    assert len(seen["args"]) == 2
    x_q = seen["args"][0]
    assert seen["kwargs"]["x_k"] is not x_q
    assert seen["kwargs"]["x_v"] is not x_q

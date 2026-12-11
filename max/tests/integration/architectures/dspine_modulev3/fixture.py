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
"""The tiny DSpine draft fixture the parity and module tests share."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass(frozen=True)
class DraftConfigRef:
    """The draft-backbone fields of the checkpoint ``config.json``."""

    hidden_size: int
    """The draft hidden width ``H``."""
    num_hidden_layers: int
    """The number of draft layers ``L``."""
    intermediate_size: int
    """The MLP intermediate width."""
    num_attention_heads: int
    """The query head count."""
    num_key_value_heads: int
    """The K/V head count."""
    head_dim: int
    """The per-head width."""
    vocab_size: int
    """The draft vocabulary size."""
    rms_norm_eps: float
    """The epsilon of every draft RMSNorm."""
    rope_theta: float
    """The RoPE base."""
    max_position_embeddings: int
    """The RoPE table length."""
    block_size: int
    """The trained draft block size."""
    mask_token_id: int
    """The block mask token id."""
    target_layer_ids: tuple[int, ...]
    """The 0-based target layers the taps read."""
    num_target_layers: int
    """The target model's layer count."""
    bridge_code_size: int
    """The bridge code width ``C``."""
    bridge_rank: int
    """The bridge rank ``R``."""
    bridge_eps: float
    """The bridge epsilon."""
    feature_layers: tuple[int, ...]
    """The 0-based draft layers that carry a write."""
    head_topk: int
    """The refinement width."""
    sliding_window: int | None = None
    """The shared sliding window, or ``None`` for full attention."""

    @property
    def concat_size(self) -> int:
        """Returns the tap-concatenation width ``len(target_layer_ids) * H``."""
        return len(self.target_layer_ids) * self.hidden_size


_GOLDENS: dict[str, dict[str, torch.Tensor]] | None = None


def golden(key: str) -> dict[str, torch.Tensor]:
    """Returns the captured per-block CPU oracle outputs for ``key``.

    The goldens were captured once, on the green tree whose oracle
    self-tests still validated the reference, and are checked in as
    data. The parity tests keep driving the MAX side and compare
    against these captured outputs. The ``ids`` and ``chain`` fields
    are integer id tables, so the checked-in file stores them as JSON
    ints and torch restores int64; every other field loads as float32,
    which is exact for the oracle's bf16 and float32 outputs.
    """
    global _GOLDENS
    if _GOLDENS is None:
        path = Path(__file__).parent / "testdata" / "dspine_oracle_goldens.json"
        raw = json.loads(path.read_text())["cases"]
        _GOLDENS = {
            case: {name: torch.tensor(value) for name, value in fields.items()}
            for case, fields in raw.items()
        }
    return _GOLDENS[key]


H = 64
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
L = 3
TAPS = 3
T = 16
S = 7
V = 97
I = 32
C = 32
R = 16
EPS = 1e-6
THETA = 10000.0
MAX_POS = 64


def bf16(rng: np.random.Generator, *shape: int, scale: float) -> np.ndarray:
    """Returns bf16 weights as the float16 bits numpy can carry."""
    x = torch.from_numpy(rng.standard_normal(shape).astype(np.float32) * scale)
    return x.to(torch.bfloat16).view(torch.float16).numpy()


def bridge_state_dict(
    g: torch.Generator,
    *,
    hidden: int,
    code: int,
    rank: int,
    vocab: int,
    layers: int,
    write_scale: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Returns a checkpoint-shaped state dict of random bf16 bridge weights.

    Args:
        g: The generator the weights draw from.
        hidden: The draft hidden width ``H``.
        code: The bridge code width ``C``.
        rank: The bridge rank ``R``.
        vocab: The draft vocabulary size.
        layers: The number of draft layers ``L``.
        write_scale: The write matrices' scale; above one keeps the
            write's delta visible against the state it edits.
    """

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g).bfloat16()

    b = "selected_prefix_bridge."
    return {
        b + "gate.weight": randn(rank, code),
        b + "predecessor_gate.weight": randn(rank, code),
        b + "prev.weight": randn(rank, code),
        b + "gate.bias": randn(rank),
        b + "feature_write_weights": randn(layers, hidden, rank) * write_scale,
        b + "read_weight": randn(code, hidden),
        b + "early_read_weights": randn(layers - 1, code, hidden),
        b + "codebook": randn(vocab, code),
    }


def config() -> DraftConfigRef:
    """Returns the small-width draft config the tests use."""
    return DraftConfigRef(
        hidden_size=H,
        num_hidden_layers=L,
        intermediate_size=I,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=V,
        rms_norm_eps=EPS,
        rope_theta=THETA,
        max_position_embeddings=MAX_POS,
        block_size=T,
        mask_token_id=1,
        target_layer_ids=(1, 2, 3),
        num_target_layers=4,
        bridge_code_size=C,
        bridge_rank=R,
        bridge_eps=EPS,
        feature_layers=tuple(range(L)),
        head_topk=4,
    )


def state_dict(g: torch.Generator) -> dict[str, torch.Tensor]:
    """Returns a checkpoint-shaped state dict of random bf16 weights."""

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, generator=g).bfloat16()

    # Checkpoint-like init for projections; unit-scale weights would blow
    # the block state past bf16's usable range and drown the comparison.
    def proj(*shape: int) -> torch.Tensor:
        return (torch.randn(*shape, generator=g) * 0.02).bfloat16()

    sd: dict[str, torch.Tensor] = {}
    sd["fc.weight"] = proj(H, TAPS * H)
    sd["hidden_norm.weight"] = randn(H)
    sd["norm.weight"] = randn(H)
    for i in range(L):
        p = f"layers.{i}."
        sd[p + "self_attn.q_proj.weight"] = proj(HEADS * HEAD_DIM, H)
        sd[p + "self_attn.k_proj.weight"] = proj(KV_HEADS * HEAD_DIM, H)
        sd[p + "self_attn.v_proj.weight"] = proj(KV_HEADS * HEAD_DIM, H)
        sd[p + "self_attn.o_proj.weight"] = proj(H, HEADS * HEAD_DIM)
        sd[p + "self_attn.q_norm.weight"] = randn(HEAD_DIM)
        sd[p + "self_attn.k_norm.weight"] = randn(HEAD_DIM)
        sd[p + "mlp.gate_proj.weight"] = proj(I, H)
        sd[p + "mlp.up_proj.weight"] = proj(I, H)
        sd[p + "mlp.down_proj.weight"] = proj(H, I)
        sd[p + "input_layernorm.weight"] = randn(H)
        sd[p + "post_attention_layernorm.weight"] = randn(H)
    b = "selected_prefix_bridge."
    sd[b + "gate.weight"] = proj(R, C)
    sd[b + "gate.bias"] = proj(R)
    sd[b + "predecessor_gate.weight"] = proj(R, C)
    sd[b + "prev.weight"] = proj(R, C)
    sd[b + "read_weight"] = proj(C, H)
    sd[b + "early_read_weights"] = proj(L - 1, C, H)
    # Large enough that the write's effect is well above the forward
    # test's bf16 tolerance, so a dropped write fails that test.
    sd[b + "feature_write_weights"] = (
        torch.randn(L, H, R, generator=g) * 0.32
    ).bfloat16()
    sd[b + "codebook"] = proj(V, C)
    return sd

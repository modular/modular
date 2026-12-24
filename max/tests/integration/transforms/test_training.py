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
"""Tests a training step of a small transformer.

The step runs on one device and on a mesh, both against torch.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

import numpy as np
import numpy.typing as npt
import pytest
import torch
from max import functional as F
from max.driver import CPU
from max.tensor import Tensor
from max.tensor.compilation import compile, stage
from max.tensor.sharding import (
    DeviceMapping,
    DeviceMesh,
    Partial,
    Replicated,
    Sharded,
    auto_reshard,
)
from max.transforms import grad, remat, value_and_grad
from transform_cases import RANDOM, assert_matches, subgraph_calls, uniform

_VOCAB, _WIDTH, _BATCH, _LENGTH = 11, 8, 2, 4


_SHAPES = {
    "embed": (_VOCAB, _WIDTH),
    "norm": (_WIDTH,),
    "q": (_WIDTH, _WIDTH),
    "k": (_WIDTH, _WIDTH),
    "v": (_WIDTH, _WIDTH),
    "o": (_WIDTH, _WIDTH),
    "up": (_WIDTH, 2 * _WIDTH),
    "down": (2 * _WIDTH, _WIDTH),
    "unembed": (_WIDTH, _VOCAB),
}


_NAMES = list(_SHAPES)


_WEIGHTS = [uniform(*s) * 0.3 for s in _SHAPES.values()]


_TOKENS = RANDOM.integers(0, _VOCAB, (_BATCH, _LENGTH))


_TARGETS = np.eye(_VOCAB, dtype=np.float32)[
    RANDOM.integers(0, _VOCAB, (_BATCH, _LENGTH))
]


_MASK = np.triu(np.full((_LENGTH, _LENGTH), -1e9, np.float32), 1)


def _rms_norm(x: Tensor, weight: Tensor) -> Tensor:
    return x * F.rsqrt(F.mean(x * x, axis=-1) + 1e-6) * weight


def _block(x: Tensor, mask: Tensor, *w: Tensor) -> Tensor:
    norm, q, k, v, o, up, down = w
    h = _rms_norm(x, norm)
    scores = F.matmul(F.matmul(h, q), F.transpose(F.matmul(h, k), -1, -2))
    attention = F.softmax(scores * (_WIDTH**-0.5) + mask, -1)
    x = x + F.matmul(F.matmul(attention, F.matmul(h, v)), o)
    h = _rms_norm(x, norm)
    return x + F.matmul(F.silu(F.matmul(h, up)), down)


_LAYER = remat(_block)


def _transformer_loss(
    tokens: Tensor, targets: Tensor, mask: Tensor, *weights: Tensor
) -> Tensor:
    embed, *layer, unembed = weights
    x = F.reshape(
        F.gather(embed, F.reshape(tokens, [-1]), axis=0),
        [_BATCH, _LENGTH, _WIDTH],
    )
    logits = F.matmul(_LAYER(x, mask, *layer), unembed)
    return F.sum(targets * F.logsoftmax(logits, -1), axis=None) * (
        -1.0 / (_BATCH * _LENGTH)
    )


def _torch_transformer_loss(*weights: torch.Tensor) -> torch.Tensor:
    embed, norm, q, k, v, o, up, down, unembed = weights

    def rms(x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + 1e-6) * norm

    x = embed[torch.from_numpy(_TOKENS)]
    h = rms(x)
    scores = (h @ q) @ (h @ k).transpose(-1, -2) * _WIDTH**-0.5
    attention = torch.softmax(scores + torch.from_numpy(_MASK), -1)
    x = x + (attention @ (h @ v)) @ o
    x = x + torch.nn.functional.silu(rms(x) @ up) @ down
    log_probs = torch.log_softmax(x @ unembed, -1)
    return -(torch.from_numpy(_TARGETS) * log_probs).sum() / (_BATCH * _LENGTH)


_EAGER_AND_COMPILED = [
    pytest.param(False, id="eager"),
    pytest.param(
        True,
        id="compiled",
        marks=pytest.mark.needs_compile("compiles the whole step"),
    ),
]


def _training_step(
    place: Callable[[npt.NDArray[Any], str], Tensor], compiled: bool
) -> tuple[Any, Any]:
    weights = [place(w, name) for w, name in zip(_WEIGHTS, _NAMES, strict=True)]
    data = [
        place(_TOKENS, "tokens"),
        place(_TARGETS, "targets"),
        place(_MASK, "mask"),
    ]
    step = value_and_grad(
        _transformer_loss, argnums=tuple(range(3, 3 + len(weights)))
    )
    if compiled:
        step = compile(step)(*(t.layout for t in [*data, *weights]))
    return step(*data, *weights)


def _torch_step() -> tuple[Any, Any]:
    weights = [torch.from_numpy(w) for w in _WEIGHTS]
    gradients = torch.func.grad(
        _torch_transformer_loss, argnums=tuple(range(len(weights)))
    )(*weights)
    return _torch_transformer_loss(*weights), gradients


@pytest.mark.parametrize("compiled", _EAGER_AND_COMPILED)
def test_a_transformer_training_step_matches_torch(compiled: bool) -> None:
    ours = _training_step(lambda a, name: Tensor(a), compiled)
    assert_matches(ours, _torch_step())


_GRID = DeviceMesh((CPU(), CPU(), CPU(), CPU()), (2, 2), ("dp", "tp"))


_PLACEMENTS = {
    "tokens": (Sharded(0), Replicated()),
    "targets": (Sharded(0), Replicated()),
    "q": (Replicated(), Sharded(1)),
    "k": (Replicated(), Sharded(1)),
    "v": (Replicated(), Sharded(1)),
    "up": (Replicated(), Sharded(1)),
    "o": (Replicated(), Sharded(0)),
    "down": (Replicated(), Sharded(0)),
}


def _on_grid(array: npt.NDArray[Any], name: str) -> Tensor:
    placements = _PLACEMENTS.get(name, (Replicated(), Replicated()))
    return F.transfer_to(Tensor(array), DeviceMapping(_GRID, placements))


@pytest.mark.parametrize("compiled", _EAGER_AND_COMPILED)
def test_a_distributed_training_step_matches_torch(compiled: bool) -> None:
    value, gradients = _training_step(_on_grid, compiled)
    assert_matches((value, gradients), _torch_step())
    for gradient, name in zip(gradients, _NAMES, strict=True):
        placements = _PLACEMENTS.get(name, (Replicated(), Replicated()))
        assert gradient.mapping == DeviceMapping(_GRID, placements), name


def test_the_backward_pass_of_a_split_batch_gathers_no_activation() -> None:
    xs, w = uniform(4, 3), uniform(3, 2)
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))

    def loss(x: Tensor, w: Tensor) -> Tensor:
        return F.sum(F.tanh(F.matmul(x, w)), axis=None)

    # The loss is a Partial sum, and its cotangent is one on every device.
    # Without (Sharded, Replicated), an op that gathered a split tensor
    # would raise.
    with auto_reshard({(Replicated, Sharded), (Partial, Replicated)}):
        gradient = grad(loss, argnums=1)(
            F.transfer_to(Tensor(xs), DeviceMapping(mesh, (Sharded(0),))),
            F.transfer_to(Tensor(w), DeviceMapping(mesh, (Replicated(),))),
        )
    assert_matches(gradient, grad(loss, argnums=1)(Tensor(xs), Tensor(w)))


def test_fsdp_keeps_or_gathers_again_each_weight() -> None:
    mesh = DeviceMesh((CPU(), CPU()), (2,), ("dp",))
    rows = DeviceMapping(mesh, (Sharded(0),))
    whole = DeviceMapping(mesh, (Replicated(),))
    x, w1, w2 = (
        F.transfer_to(Tensor(uniform(*shape)), rows)
        for shape in ((4, 6), (6, 6), (6, 2))
    )

    def gathered_layer(x: Tensor, w: Tensor) -> Tensor:
        return F.tanh(F.matmul(x, F.transfer_to(w, whole)))

    def loss_of(layer: Callable[..., Tensor]) -> Callable[..., Tensor]:
        return lambda x, w1, w2: F.sum(layer(layer(x, w1), w2), axis=None)

    def gathers_run(staged: object) -> int:
        # A gather of a split weight across CPU devices is a concat. Count
        # those the step runs: in the main graph, and in each subgraph once
        # per call of it.
        parts = re.split(r"mo\.graph @(\w+)", str(staged))
        bodies = dict(zip(parts[1::2], parts[2::2], strict=True))
        main = bodies.pop(parts[1])
        return main.count("rmo.concat") + sum(
            subgraph_calls(main, name) * body.count("rmo.concat")
            for name, body in bodies.items()
        )

    plain = grad(loss_of(gathered_layer), argnums=(1, 2))(x, w1, w2)
    # Only free local slices are implicit: every collective is written out.
    with auto_reshard({(Replicated, Sharded)}):
        for layer, gathers in ((gathered_layer, 2), (remat(gathered_layer), 4)):
            step = grad(loss_of(layer), argnums=(1, 2))
            gradients = step(x, w1, w2)
            assert_matches(gradients, plain)
            assert all(g.mapping == rows for g in gradients)
            staged = stage(step)(x.layout, w1.layout, w2.layout)
            assert gathers_run(staged) == gathers

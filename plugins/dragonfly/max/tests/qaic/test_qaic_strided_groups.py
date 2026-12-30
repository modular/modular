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
"""Collectives over groups whose devices are evenly spaced but not adjacent.

A hierarchical collective runs an outer level over the devices at one position
in each inner group, so on 4 SoCs split 2x2 the outer groups are {0, 2} and
{1, 3}. Every SoC is then in a contiguous group and a spaced one. All of a
SoC's communicators share its one SIGNAL slot, so the two levels use disjoint
halves of it; interleaving both levels checks that they stay apart. Each
group's values differ from every other group's, so a stale buffer from the
other level cannot pass for the right sum.
"""

import os
from pathlib import Path

import numpy as np
import pytest
from max.driver import Accelerator, Buffer, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import BufferType, DeviceRef, Graph, TensorType, ops

_SHAPE = (64, 128)
# Sets live for the process, so the whole-group case runs in its own target.
_WHOLE = os.environ.get("STRIDED_GROUPS_WHOLE") == "1"
# Over the 1-stage cap, so the 2-stage path runs too.
_LARGE_SHAPE = (512, 1024)


def _build(
    devs: list[Accelerator], tag: str, shape: tuple[int, int] = _SHAPE
) -> Model:
    refs = [DeviceRef.from_device(d) for d in devs]
    n = len(devs)
    in_types = [TensorType(DType.float16, shape, device=r) for r in refs]
    sig_types = [BufferType(DType.uint8, (1024,), device=r) for r in refs]
    with Graph(f"strided_{tag}", input_types=[*in_types, *sig_types]) as g:
        xs = [g.inputs[i].tensor for i in range(n)]
        sigs = [g.inputs[n + i].buffer for i in range(n)]
        g.output(*ops.allreduce.sum(xs, sigs))
    return InferenceSession(devices=devs).load(g)


def _run(
    model: Model,
    devs: list[Accelerator],
    sigs: list[Buffer],
    vals: list[float],
    shape: tuple[int, int] = _SHAPE,
) -> list[np.ndarray]:
    ins = [
        Buffer.from_numpy(np.full(shape, v, dtype=np.float16)).to(d)
        for v, d in zip(vals, devs, strict=True)
    ]
    outs = model.execute(*ins, *sigs)
    res = []
    for o in outs:
        assert isinstance(o, Buffer)
        res.append(o.to_numpy())
    return res


@pytest.mark.parametrize("shape", [_SHAPE, _LARGE_SHAPE])
def test_two_levels_interleaved(shape: tuple[int, int]) -> None:
    if _WHOLE:
        pytest.skip("runs in test_qaic_strided_groups")
    if accelerator_count() < 4:
        pytest.skip("requires 4 devices")
    all_devs = [Accelerator(i) for i in range(4)]
    groups = {
        "pair01": [0, 1],
        "pair23": [2, 3],
        "even": [0, 2],
        "odd": [1, 3],
    }
    models = {
        k: _build([all_devs[i] for i in ids], k, shape)
        for k, ids in groups.items()
    }
    sigs = {
        k: [
            Buffer.zeros((1024,), dtype=DType.uint8).to(all_devs[i])
            for i in ids
        ]
        for k, ids in groups.items()
    }
    rounds = int(os.environ.get("STRIDED_GROUPS_ROUNDS", "20"))
    for r in range(rounds):
        for g, (k, ids) in enumerate(groups.items()):
            # Each group's values differ from every other group's, so a slot
            # left over from another communicator cannot hold the right one.
            vals = [float((r * 7 + i) % 13 + 1 + 16 * g) for i in ids]
            devs = [all_devs[i] for i in ids]
            outs = _run(models[k], devs, sigs[k], vals, shape)
            want = np.full(shape, sum(vals), dtype=np.float16)
            for o in outs:
                np.testing.assert_array_equal(
                    o, want, err_msg=f"round {r} group {k}"
                )


def test_uneven_group_raises() -> None:
    if _WHOLE:
        pytest.skip("runs in test_qaic_strided_groups")
    if accelerator_count() < 4:
        pytest.skip("requires 4 devices")
    ids = [0, 1, 3]
    devs = [Accelerator(i) for i in ids]
    model = _build(devs, "uneven")
    sigs = [Buffer.zeros((1024,), dtype=DType.uint8).to(d) for d in devs]
    with pytest.raises(Exception, match="must be evenly spaced"):
        _run(model, devs, sigs, [1.0, 2.0, 3.0])


_NORM_SHAPE = (8, 5376)
_EPS1, _EPS2 = 1.0, 0.125


def _build_sandwich_norm(devs: list[Accelerator], tag: str) -> Graph:
    refs = [DeviceRef.from_device(d) for d in devs]
    n = len(devs)

    def per_device(dims: tuple[int, ...]) -> list[TensorType]:
        return [TensorType(DType.float16, dims, device=r) for r in refs]

    sig_types = [BufferType(DType.uint8, (1024,), device=r) for r in refs]
    with Graph(
        f"strided_sandwich_norm_{tag}",
        input_types=[
            *per_device(_NORM_SHAPE),
            *sig_types,
            *per_device(_NORM_SHAPE),
            *per_device((_NORM_SHAPE[1],)),
        ],
    ) as g:
        summed = ops.allreduce.sum(
            [g.inputs[i].tensor for i in range(n)],
            [g.inputs[n + i].buffer for i in range(n)],
        )
        outputs = []
        for i in range(n):
            gamma = g.inputs[3 * n + i].tensor
            normed = ops.rms_norm(
                summed[i], gamma, _EPS1, multiply_before_cast=True
            )
            h = g.inputs[2 * n + i].tensor + normed
            outputs.append(
                ops.rms_norm(h, gamma, _EPS2, multiply_before_cast=True)
            )
        g.output(*outputs)
    return g


def test_sandwich_norm_spaced_group(tmp_path: Path) -> None:
    """The fused allreduce and norms over the spaced group {0, 2},
    interleaved with the contiguous group {0, 1} on the shared SoC.
    """
    if _WHOLE:
        pytest.skip("runs in test_qaic_strided_groups")
    if accelerator_count() < 4:
        pytest.skip("requires 4 devices")
    all_devs = [Accelerator(i) for i in range(4)]
    groups = {"even": [0, 2], "pair01": [0, 1]}

    ir_output_dir = InferenceSession.debug.ir_output_dir
    InferenceSession.debug.ir_output_dir = str(tmp_path)
    try:
        models = {}
        for k, ids in groups.items():
            devs = [all_devs[i] for i in ids]
            models[k] = InferenceSession(devices=devs).load(
                _build_sandwich_norm(devs, k)
            )
    finally:
        InferenceSession.debug.ir_output_dir = ir_output_dir
    for k in groups:
        emitted = "\n".join(
            p.read_text()
            for p in tmp_path.rglob(f"strided_sandwich_norm_{k}.mojo")
        )
        assert "DistributedAllReduceRMSNormFusedResidualAdd" in emitted, k

    sigs = {
        k: [
            Buffer.zeros((1024,), dtype=DType.uint8).to(all_devs[i])
            for i in ids
        ]
        for k, ids in groups.items()
    }
    rng = np.random.default_rng(seed=7)
    gamma_np = rng.uniform(0.5, 1.5, _NORM_SHAPE[1]).astype(np.float16)

    def rms_norm(x: np.ndarray, eps: float) -> np.ndarray:
        rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
        return x / rms * gamma_np.astype(np.float32)

    for r in range(4):
        for k, ids in groups.items():
            devs = [all_devs[i] for i in ids]
            xs_np = [
                rng.standard_normal(_NORM_SHAPE).astype(np.float16)
                for _ in devs
            ]
            residual_np = rng.standard_normal(_NORM_SHAPE).astype(np.float16)
            outs = models[k].execute(
                *[
                    Buffer.from_numpy(x).to(d)
                    for x, d in zip(xs_np, devs, strict=True)
                ],
                *sigs[k],
                *[Buffer.from_numpy(residual_np).to(d) for d in devs],
                *[Buffer.from_numpy(gamma_np).to(d) for d in devs],
            )
            summed_np = np.sum(
                [x.astype(np.float32) for x in xs_np], axis=0
            ).astype(np.float16)
            h_np = residual_np + rms_norm(summed_np.astype(np.float32), _EPS1)
            want = rms_norm(h_np.astype(np.float16).astype(np.float32), _EPS2)
            for o in outs:
                assert isinstance(o, Buffer)
                np.testing.assert_allclose(
                    o.to_numpy(),
                    want,
                    rtol=2e-2,
                    atol=2e-2,
                    err_msg=f"round {r} group {k}",
                )


def test_whole_group_beside_spaced_groups() -> None:
    """One contiguous group over every SoC also pairs with spaced groups. A
    later group at one level on a shared SoC takes over that level: the new
    group runs, the replaced group refuses to run, and the groups at the other
    level are unaffected.
    """
    if not _WHOLE:
        pytest.skip("runs in test_qaic_strided_groups_whole")
    if accelerator_count() < 4:
        pytest.skip("requires 4 devices")
    all_devs = [Accelerator(i) for i in range(4)]
    groups = {
        "all4": [0, 1, 2, 3],
        "even": [0, 2],
        "odd": [1, 3],
        "pair01": [0, 1],
        "ends": [0, 3],
    }
    models = {
        k: _build([all_devs[i] for i in ids], k) for k, ids in groups.items()
    }
    sigs = {
        k: [
            Buffer.zeros((1024,), dtype=DType.uint8).to(all_devs[i])
            for i in ids
        ]
        for k, ids in groups.items()
    }

    def check(names: list[str], rounds: int = 10) -> None:
        for r in range(rounds):
            for k in names:
                ids = groups[k]
                g = list(groups).index(k)
                vals = [float((r * 7 + i) % 13 + 1 + 16 * g) for i in ids]
                devs = [all_devs[i] for i in ids]
                outs = _run(models[k], devs, sigs[k], vals)
                for o in outs:
                    np.testing.assert_array_equal(
                        o,
                        np.full(_SHAPE, sum(vals), dtype=np.float16),
                        err_msg=f"round {r} group {k}",
                    )

    def refuses(k: str, by: str) -> None:
        ids = groups[k]
        with pytest.raises(Exception, match=f"superseded by group {by}"):
            _run(
                models[k],
                [all_devs[i] for i in ids],
                sigs[k],
                [1.0] * len(ids),
            )

    check(["all4", "even", "odd"])

    # The contiguous pair takes the contiguous level on SoCs 0 and 1.
    check(["pair01", "even", "odd"])
    refuses("all4", "QSHMEM_ALLREDUCE_2@0")

    # A spaced pair over SoCs 0 and 3 takes the spaced level from both even
    # and odd, and leaves the contiguous pair alone.
    check(["ends", "pair01"])
    refuses("even", "QSHMEM_ALLREDUCE_2@0/3")
    refuses("odd", "QSHMEM_ALLREDUCE_2@0/3")

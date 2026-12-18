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

import torch
from max.driver import CPU, Accelerator, Buffer, Device
from max.dtype import DType
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType
from max.nn._graph_ops import eagle_prefill_shift_tokens, merge_ragged_tensors

BATCH_SIZE = 5
HIDDEN_DIM = 64


def torch_merge_ragged_tensors(
    a_input: torch.Tensor,
    a_batch_sizes: torch.Tensor,
    a_offsets: torch.Tensor,
    b_input: torch.Tensor,
    b_batch_sizes: torch.Tensor,
    b_offsets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    torch_merged_tensor = torch.zeros(
        (
            int(torch.sum(a_batch_sizes).item())
            + int(torch.sum(b_batch_sizes).item()),
            *a_input.shape[1:],
        ),
        dtype=torch.int32,
        device="cpu",
    )

    row_idx = 0
    for i in range(BATCH_SIZE):
        torch_merged_tensor[row_idx : row_idx + a_batch_sizes[i]] = a_input[
            a_offsets[i] : a_offsets[i + 1]
        ]
        row_idx += a_batch_sizes[i]
        torch_merged_tensor[row_idx : row_idx + b_batch_sizes[i]] = b_input[
            b_offsets[i] : b_offsets[i + 1]
        ]
        row_idx += b_batch_sizes[i]

    torch_merged_row_offsets = torch.zeros(
        (BATCH_SIZE + 1,),
        dtype=torch.uint32,
        device="cpu",
    )
    torch_merged_row_offsets[1:] = torch.cumsum(
        a_batch_sizes + b_batch_sizes, dim=0
    )

    return torch_merged_tensor, torch_merged_row_offsets


def _merge_graph(
    device_ref: DeviceRef, row_dims: list[int], padded_b: bool = False
) -> Graph:
    a_input_type = TensorType(
        DType.int32,
        ["a_seq_len", *row_dims],
        device=device_ref,
    )
    a_offsets_type = TensorType(
        DType.uint32,
        ["offsets_len"],
        device=device_ref,
    )
    b_input_type = TensorType(
        DType.int32,
        ["b_seq_len", *row_dims],
        device=device_ref,
    )
    b_offsets_type = TensorType(
        DType.uint32,
        ["offsets_len"],
        device=device_ref,
    )

    with Graph(
        "merge_ragged_tensors",
        input_types=(
            a_input_type,
            a_offsets_type,
            b_input_type,
            b_offsets_type,
        ),
    ) as graph:
        a_tensor, a_row_offsets, b_tensor, b_row_offsets = graph.inputs
        merged_tensor, merged_row_offsets = merge_ragged_tensors(
            a_tensor.tensor,
            a_row_offsets.tensor,
            b_tensor.tensor,
            b_row_offsets.tensor,
            padded_b=padded_b,
        )

        graph.output(merged_tensor, merged_row_offsets)
    return graph


def _check_merge(
    compiled: Model,
    device: Device,
    row_dims: list[int],
    a_pad_rows: int = 0,
    b_pad_rows: int = 0,
) -> None:
    """Merges random ragged inputs and compares with the torch reference.

    `a_pad_rows` and `b_pad_rows` append rows past each input's last offset,
    as a padded bucket does. The merged offsets cover only the ragged rows,
    and the padding rows copy past them without overwriting any of them.
    """
    a_batch_sizes = torch.randint(1, 20, (BATCH_SIZE,))
    # a_row_offsets = torch.cumsum(a_batch_sizes, dim=0), with the first element being 0
    a_offsets = torch.zeros(BATCH_SIZE + 1, dtype=torch.uint32, device="cpu")
    a_offsets[1:] = torch.cumsum(a_batch_sizes, dim=0)
    a_input = torch.randint(
        0,
        100000,
        (int(torch.sum(a_batch_sizes).item()) + a_pad_rows, *row_dims),
        dtype=torch.int32,
        device="cpu",
    )

    b_batch_sizes = torch.randint(1, 20, (BATCH_SIZE,))
    b_offsets = torch.zeros(BATCH_SIZE + 1, dtype=torch.uint32, device="cpu")
    b_offsets[1:] = torch.cumsum(b_batch_sizes, dim=0)
    b_input = torch.randint(
        0,
        100000,
        (int(torch.sum(b_batch_sizes).item()) + b_pad_rows, *row_dims),
        dtype=torch.int32,
        device="cpu",
    )

    results = compiled.execute(
        Buffer.from_dlpack(a_input).to(device),
        Buffer.from_dlpack(a_offsets).to(device),
        Buffer.from_dlpack(b_input).to(device),
        Buffer.from_dlpack(b_offsets).to(device),
    )

    max_merged_tensor = torch.from_dlpack(results[0]).to("cpu")
    max_merged_row_offsets = torch.from_dlpack(results[1]).to("cpu")

    torch_merged_tensor, torch_merged_row_offsets = torch_merge_ragged_tensors(
        a_input, a_batch_sizes, a_offsets, b_input, b_batch_sizes, b_offsets
    )

    total_rows = int(torch_merged_row_offsets[-1].item())
    assert torch.all(max_merged_tensor[:total_rows] == torch_merged_tensor)
    assert torch.all(max_merged_row_offsets == torch_merged_row_offsets)

    a_live = int(a_offsets[-1].item())
    b_live = int(b_offsets[-1].item())
    b_rows = b_live + b_pad_rows
    # `b`'s padding follows the last batch, and `a`'s follows all of `b`.
    assert torch.all(
        max_merged_tensor[total_rows : a_live + b_rows] == b_input[b_live:]
    )
    assert torch.all(max_merged_tensor[a_live + b_rows :] == a_input[a_live:])


def _check_merge_on_gpu_and_cpu(
    row_dims: list[int],
    a_pad_rows: int = 0,
    b_pad_rows: int = 0,
    padded_b: bool = False,
) -> None:
    devices = [(Accelerator(0), DeviceRef.GPU()), (CPU(0), DeviceRef.CPU())]
    models = [
        InferenceSession(devices=[device]).load(
            _merge_graph(ref, row_dims, padded_b)
        )
        for device, ref in devices
    ]
    for (device, _), model in zip(devices, models, strict=True):
        _check_merge(model, device, row_dims, a_pad_rows, b_pad_rows)


def test_merge_ragged_tensors_1d() -> None:
    _check_merge_on_gpu_and_cpu([])


def test_merge_ragged_tensors_2d() -> None:
    _check_merge_on_gpu_and_cpu([HIDDEN_DIM])


def test_merge_ragged_tensors_padded_a() -> None:
    # Enough padding that the CPU merge runs on several threads too.
    _check_merge_on_gpu_and_cpu([HIDDEN_DIM], a_pad_rows=1024)


def test_merge_ragged_tensors_padded_a_and_b() -> None:
    _check_merge_on_gpu_and_cpu(
        [HIDDEN_DIM], a_pad_rows=1024, b_pad_rows=3, padded_b=True
    )


# ---------------------------------------------------------------------------
# eagle_prefill_shift_tokens tests
# ---------------------------------------------------------------------------


def _build_and_run_shift(
    device: Device,
    device_ref: DeviceRef,
    tokens: torch.Tensor,
    offsets: torch.Tensor,
    shift_next_tokens: torch.Tensor,
) -> torch.Tensor:
    """Builds a graph for eagle_prefill_shift_tokens and executes it."""
    with Graph(
        "eagle_prefill_shift_tokens",
        input_types=(
            TensorType(DType.int64, ["total_seq_len"], device=device_ref),
            TensorType(DType.uint32, ["offsets_len"], device=device_ref),
            TensorType(DType.int64, ["batch_size"], device=device_ref),
        ),
    ) as graph:
        t, o, s = graph.inputs
        result = eagle_prefill_shift_tokens(t.tensor, o.tensor, s.tensor)
        graph.output(result)

    session = InferenceSession(devices=[device])
    compiled = session.load(graph)

    results = compiled.execute(
        Buffer.from_dlpack(tokens).to(device),
        Buffer.from_dlpack(offsets).to(device),
        Buffer.from_dlpack(shift_next_tokens).to(device),
    )
    return torch.from_dlpack(results[0]).to("cpu")


def _torch_reference_prefill_shift(
    tokens: torch.Tensor,
    offsets: torch.Tensor,
    shift_next_tokens: torch.Tensor,
) -> torch.Tensor:
    """Pure-torch reference for the K=0 (prefill) shift behavior."""
    output = torch.empty_like(tokens)
    batch_size = offsets.shape[0] - 1
    for b in range(batch_size):
        start = int(offsets[b])
        end = int(offsets[b + 1])
        output[start : end - 1] = tokens[start + 1 : end]
        output[end - 1] = shift_next_tokens[b]
    return output


def eagle_prefill_shift_single_batch(
    device: Device, device_ref: DeviceRef
) -> None:
    """K=0 with a single request: tokens shift left, bonus appended."""
    tokens = torch.tensor([10, 20, 30, 40], dtype=torch.int64)
    offsets = torch.tensor([0, 4], dtype=torch.uint32)
    shift_next = torch.tensor([99], dtype=torch.int64)

    result = _build_and_run_shift(
        device, device_ref, tokens, offsets, shift_next
    )
    expected = torch.tensor([20, 30, 40, 99], dtype=torch.int64)
    assert torch.equal(result, expected)


def eagle_prefill_shift_multi_batch(
    device: Device, device_ref: DeviceRef
) -> None:
    """K=0 with multiple requests of varying lengths."""
    # Batch 0: [10, 20, 30]       -> [20, 30, 77]
    # Batch 1: [40, 50]           -> [50, 88]
    # Batch 2: [60, 70, 80, 90]   -> [70, 80, 90, 55]
    tokens = torch.tensor(
        [10, 20, 30, 40, 50, 60, 70, 80, 90], dtype=torch.int64
    )
    offsets = torch.tensor([0, 3, 5, 9], dtype=torch.uint32)
    shift_next = torch.tensor([77, 88, 55], dtype=torch.int64)

    result = _build_and_run_shift(
        device, device_ref, tokens, offsets, shift_next
    )
    expected = _torch_reference_prefill_shift(tokens, offsets, shift_next)
    assert torch.equal(result, expected)


def eagle_prefill_shift_single_token_per_request(
    device: Device, device_ref: DeviceRef
) -> None:
    """K=0 where each request has exactly 1 token — entire output is bonus."""
    tokens = torch.tensor([1, 2, 3], dtype=torch.int64)
    offsets = torch.tensor([0, 1, 2, 3], dtype=torch.uint32)
    shift_next = torch.tensor([11, 22, 33], dtype=torch.int64)

    result = _build_and_run_shift(
        device, device_ref, tokens, offsets, shift_next
    )
    expected = torch.tensor([11, 22, 33], dtype=torch.int64)
    assert torch.equal(result, expected)


def test_eagle_prefill_shift_single_batch() -> None:
    eagle_prefill_shift_single_batch(Accelerator(0), DeviceRef.GPU())


def test_eagle_prefill_shift_multi_batch() -> None:
    eagle_prefill_shift_multi_batch(Accelerator(0), DeviceRef.GPU())


def test_eagle_prefill_shift_single_token() -> None:
    eagle_prefill_shift_single_token_per_request(
        Accelerator(0), DeviceRef.GPU()
    )

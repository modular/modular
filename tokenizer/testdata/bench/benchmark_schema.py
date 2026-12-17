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
"""Canonical typed quantity schema for tokenizer comparison benchmarks."""

from __future__ import annotations

import math
from typing import Literal, Mapping, TypedDict


QuantityKind = Literal["bytes", "tokens"]


class BenchmarkQuantity(TypedDict):
    """Measured corpus quantity and its throughput."""

    kind: QuantityKind
    units: int
    units_per_sec: float


def benchmark_quantity(
    workload: str,
    operation_units: int,
    quantity_units: int,
    operations_per_second: float,
) -> BenchmarkQuantity:
    """Converts operation timing to the workload's typed throughput quantity."""
    assert operation_units > 0
    assert quantity_units > 0
    kind: QuantityKind = "tokens" if workload.startswith("decode/") else "bytes"
    return {
        "kind": kind,
        "units": quantity_units,
        "units_per_sec": operations_per_second
        * (quantity_units / operation_units),
    }


def parse_quantity(
    payload: Mapping[str, object], source: str
) -> BenchmarkQuantity:
    """Parses and validates the canonical nested quantity object."""
    quantity_object = payload.get("quantity")
    if not isinstance(quantity_object, dict):
        raise ValueError(f"{source}: BENCHJSON field 'quantity' must be an object")
    kind = quantity_object.get("kind")
    if kind not in ("bytes", "tokens"):
        raise ValueError(
            f"{source}: BENCHJSON field 'quantity.kind' must be 'bytes' or 'tokens'"
        )
    units = quantity_object.get("units")
    if isinstance(units, bool) or not isinstance(units, int) or units <= 0:
        raise ValueError(
            f"{source}: BENCHJSON field 'quantity.units' must be a positive integer"
        )
    rate = quantity_object.get("units_per_sec")
    if (
        isinstance(rate, bool)
        or not isinstance(rate, (int, float))
        or not math.isfinite(rate)
        or rate <= 0
    ):
        raise ValueError(
            f"{source}: BENCHJSON field 'quantity.units_per_sec' "
            "must be a positive finite number"
        )
    return {"kind": kind, "units": units, "units_per_sec": float(rate)}


def parse_operations(payload: Mapping[str, object], source: str) -> int:
    """Parses the number of requests, documents, or decodes timed per sample."""
    operations = payload.get("operations")
    if (
        isinstance(operations, bool)
        or not isinstance(operations, int)
        or operations <= 0
    ):
        raise ValueError(
            f"{source}: BENCHJSON field 'operations' must be a positive integer"
        )
    return operations


def human_rate(quantity: BenchmarkQuantity) -> str:
    """Formats throughput without hiding its dimension."""
    rate = quantity["units_per_sec"]
    for prefix, scale in (("M", 1e6), ("k", 1e3)):
        if rate >= scale:
            return f"{rate / scale:.2f}{prefix} {quantity['kind']}/s"
    return f"{rate:.1f} {quantity['kind']}/s"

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
"""Wall-clock per-step time of one device's GLM-5.3-Flash MoE layer: the
fused op (`moe.glm53.decode`) against the separate ops `layers/moe.py`
builds, as compiled graphs in the same session.

Target: AI100 (aic100), one SoC, the TP8 device shape of
`glm53_moe_golden.py`. The separate path is `glm53_moe_graphs.separate`,
the ops the model emits, so its time includes every launch the graph
compiler leaves. A `floor` graph (one elementwise op) gives the per-execute
cost both share.

Each row is `RUNS` timed windows after one untimed warm-up window; a window
executes `LAUNCHES` times and synchronizes once, and its time is divided by
`LAUNCHES`. Fused and separate windows alternate. Token counts come from
`GLM53_MOE_BENCH_TOKENS` (comma separated), else 1, 8, 20, 32, 64, 128;
`GLM53_MOE_BENCH_PATHS` picks a subset of `fused,separate,floor`.

One line per row:

```text
MOEBENCH,<path>,T<tokens>,mean_us=..,min_us=..,max_us=..,n=..,launches=..
```
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable

import glm53_moe_golden as moe
import numpy as np
from glm53_moe_graphs import NAMES, dtype_of, fused, separate
from max.driver import Accelerator, Buffer
from max.engine import InferenceSession, Model
from max.graph import DeviceRef, Graph, TensorType, TensorValue

RUNS = 10
LAUNCHES = 10


def _report(path: str, tokens: int, times_us: list[float]) -> None:
    print(
        f"MOEBENCH,{path},T{tokens},mean_us={np.mean(times_us):.1f},"
        f"min_us={min(times_us):.1f},max_us={max(times_us):.1f},"
        f"n={len(times_us)},launches={LAUNCHES}",
        flush=True,
    )


def _graph(
    name: str,
    arrays: list[np.ndarray],
    dev: DeviceRef,
    body: Callable[[list[TensorValue], DeviceRef], TensorValue],
) -> Graph:
    with Graph(
        name,
        input_types=[
            TensorType(dtype_of(a), list(a.shape), dev) for a in arrays
        ],
    ) as graph:
        graph.output(body([v.tensor for v in graph.inputs], dev))
    return graph


def _window(
    model: Model, inputs: list[Buffer], accelerator: Accelerator
) -> float:
    start = time.perf_counter_ns()
    for _ in range(LAUNCHES):
        model.execute(*inputs)
    accelerator.synchronize()
    return (time.perf_counter_ns() - start) / (LAUNCHES * 1000.0)


def test_bench_glm53_moe() -> None:
    spec = os.environ.get("GLM53_MOE_BENCH_TOKENS", "1,8,20,32,64,128")
    paths = os.environ.get(
        "GLM53_MOE_BENCH_PATHS", "fused,separate,floor"
    ).split(",")
    bodies = {
        "fused": fused,
        "separate": separate,
        "floor": lambda v, d: v[0] + v[0],
    }
    accelerator = Accelerator(0)
    session = InferenceSession(devices=[accelerator])
    dev = DeviceRef.from_device(accelerator)
    for tokens in [int(t) for t in spec.split(",")]:
        case = moe.make_case(tokens, 901)
        arrays = [case[name] for name in NAMES]
        inputs = [Buffer.from_numpy(a).to(accelerator) for a in arrays]
        models = {
            name: session.load(
                _graph(f"moe_{name}_T{tokens}", arrays, dev, bodies[name])
            )
            for name in paths
        }
        times: dict[str, list[float]] = {name: [] for name in models}
        for run in range(RUNS + 1):
            for name, model in models.items():
                try:
                    t = _window(model, inputs, accelerator)
                except RuntimeError:
                    print(f"MOEBENCH,{name},T{tokens},failed,run={run}")
                    raise
                if run > 0:
                    times[name].append(t)
        for name in models:
            _report(name, tokens, times[name])

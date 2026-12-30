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
"""Names for the platform predicates that kernel registrations use most.

Each alias is a full condition built from the atoms in
`extensibility.platform_predicates`. Pass one to `@extensibility.register` as
`cond`, or combine aliases with `&` and `|`. Name a more specific platform
predicate with `comptime` where it is used:

```mojo
comptime B200 = ACCELERATOR & CUDA & arch("sm_100a") & model("NVIDIA B200")
```
"""

from .platform_predicates import api, arch, type

comptime CPU = type("cpu")

# The runtime gives the label "gpu" to every accelerator, including those that
# are not GPUs.
comptime ACCELERATOR = type("gpu")

comptime CUDA = ACCELERATOR & api("cuda")

# A platform predicate compares device fields with string literals only, so
# the sm_10x family is a list.
# TODO(HWABS-543): Derive it from the sm_10x targets in
# `max/_plugin/cuda/targets.mojo` once a predicate can test an arch family.
comptime SM10X = CUDA & (arch("sm_100a") | arch("sm_103a") | arch("sm_107a"))

# The sm_10x devices without B300, for kernels that change B300 behavior and
# have not run there.
# TODO(HWABS-543): Register these kernels on `SM10X` after a B300 run, then
# delete this predicate.
comptime SM10X_NO_B300 = CUDA & (arch("sm_100a") | arch("sm_107a"))

comptime HIP = ACCELERATOR & api("hip")

comptime METAL = ACCELERATOR & api("metal")

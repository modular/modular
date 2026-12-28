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

"""Provides function transforms for MAX ops.

.. code-block:: python

    from max import functional as F
    from max.transforms import grad

    gradient = grad(lambda x: F.sum(x * x, axis=None))(x)  # 2 * x

The transform is :func:`vjp`, reverse-mode differentiation, and the
derivatives built from it, :func:`grad` and :func:`value_and_grad`.
:func:`remat` recomputes a function in the backward pass instead of storing
its values, and :func:`stop_gradient` blocks differentiation.

Each transform runs a function with its own tensors and gives every op
the function calls to a rule for that op. Register a rule for an op of your
own with :func:`register_vjp`. A rule receives the op's arguments bound to
its signature. ``primals`` holds every positional-or-keyword argument,
tensor or not, with defaults filled in, and the keyword-only arguments
arrive as ``**params``. ``out`` is the op's result: a tensor, or a tuple
for an op with several outputs.

- A vjp rule, ``(primals, out, cotangent, **params)``, receives a
  ``cotangent`` shaped like ``out`` and returns one cotangent per entry of
  ``primals``. The cotangent of an output that nothing uses is zero, or
  ``None`` if the output is not a float tensor.

In what a rule receives and returns, ``None`` is a symbolic zero for a
cotangent, and one value in place of a tuple stands for every entry in it.
A rule's ops run one level below its transform, so an enclosing transform
transforms them too.

An op is a function that :func:`max.functional.functional` returns, or any
function of ``max.functional`` that takes tensors. An op has one rule per
transform: registering a second one raises.

For example, an op ``halves(x, axis=-1, *, scale=1.0)`` that returns both
halves of ``x`` along ``axis``, each times ``scale``, has this vjp rule:

.. code-block:: python

    def halves_vjp(primals, out, cotangent, *, scale):
        x, axis = primals                  # axis: a non-tensor primal
        d_first, d_second = cotangent      # one per output
        return F.concat([d_first, d_second], axis) * scale, None
"""

# Importing a rules module registers its rules.
from . import _vjp_rules
from ._composed import grad, value_and_grad
from ._ops import stop_gradient
from ._remat import remat
from ._vjp import register_vjp, vjp

__all__ = [
    "grad",
    "register_vjp",
    "remat",
    "stop_gradient",
    "value_and_grad",
    "vjp",
]

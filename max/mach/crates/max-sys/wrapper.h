//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the MAX License:
// https://modular.com/legal/max-license
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//

// Bindgen entry point. Pulls in the MAX C API headers (common, context,
// device, gguf, model, tensor, weights) in the order the C++ engine prototype
// uses them: common first so M_Status is defined before any function that
// consumes one. types.h and symbol_export.h are picked up transitively. The
// driver C API depends on none of the six, so its sorted position is fine.
// AttnDispatch.h is the kernels' decode dispatch entry, which libmax carries.
// TensorDriverBuffer.h is internal to libmax: it bridges tensors to the
// driver C API, which the public headers do not ship.

#include "Kernels/AttnDispatch.h"
#include "MLRT/Driver/CAPI/DriverCAPI.h"
#include "max/c/common.h"
#include "max/c/context.h"
#include "max/c/device.h"
#include "max/c/gguf.h"
#include "max/c/model.h"
#include "max/c/safetensors.h"
#include "max/c/tensor.h"
#include "max/c/weights.h"
#include "max/max_license/API/c/TensorDriverBuffer.h"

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

#ifndef KGEN_TARGET_OPENCL_INITGATE_H
#define KGEN_TARGET_OPENCL_INITGATE_H

#include <mutex>

namespace M::KGEN {

/// Decides once whether a one-time initialization succeeded and remembers the
/// answer. `initializeOnce` runs `pin` and, only if it succeeds, `reg`; every
/// later call returns the first result without running either again, so a
/// failure is permanent and nothing registers after it.
class InitGate {
public:
  template <typename PinFn, typename RegisterFn>
  bool initializeOnce(PinFn pin, RegisterFn reg) {
    std::call_once(once, [&] {
      if (!pin())
        return;
      reg();
      ok = true;
    });
    return ok;
  }

private:
  std::once_flag once;
  bool ok = false;
};

} // namespace M::KGEN

#endif // KGEN_TARGET_OPENCL_INITGATE_H

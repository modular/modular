//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//
// Registers the NVPTX target that the compiler links. The NVPTX compiler plugin
// does not link this file, because the plugin loader registers the traits a
// plugin hands back.
//
//===----------------------------------------------------------------------===//

#include "Target/max_license/NVPTX/NVPTXTraits.h"

namespace M::KGEN {
namespace {
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wglobal-constructors"
RegisterTargetTraits<NVPTXTraits> registerNVPTXTraits;
#pragma GCC diagnostic pop
} // namespace
} // namespace M::KGEN

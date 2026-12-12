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
// Entry points of libmojo-compiler-nvptx-plugin. The host's PluginTraits,
// PluginBackend and PluginLowering dispatchers look them up by name.
//
//===----------------------------------------------------------------------===//

#include "KGENToLLVM/Target/max_license/NVPTX/NVPTXLowering.h"
#include "Target/max_license/NVPTX/NVPTXBackend.h"
#include "Target/max_license/NVPTX/NVPTXTraits.h"

#include "Support/SymbolExport.h"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wreturn-type-c-linkage"
MODULAR_EXPORT const M::KGEN::TargetBackend *M_KGEN_getTargetBackend();
MODULAR_EXPORT const M::KGEN::TargetTraits *M_KGEN_getTargetTraits();
MODULAR_EXPORT const M::KGEN::TargetLowering *M_KGEN_getTargetLowering();
#pragma GCC diagnostic pop

const M::KGEN::TargetBackend *M_KGEN_getTargetBackend() {
  return &M::KGEN::getNVPTXBackend();
}

const M::KGEN::TargetTraits *M_KGEN_getTargetTraits() {
  return &M::KGEN::NVPTXTraits::get();
}

const M::KGEN::TargetLowering *M_KGEN_getTargetLowering() {
  return &M::KGEN::getNVPTXLowering();
}

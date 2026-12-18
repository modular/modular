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
// The KGEN pass options. They live apart from the rest of `CLOptions.h` so
// that `//Mojo:KGENPassCLOptions` can carry them in a shared library: their
// `llvm::cl::opt` members register with a process-wide registry in libLLVM, so
// a second copy in a `dlopen`'d compiler plugin aborts the process with
// "registered more than once".
//
//===----------------------------------------------------------------------===//

#ifndef KGEN_TOOLCOMMON_KGENPASSCLOPTIONS_H
#define KGEN_TOOLCOMMON_KGENPASSCLOPTIONS_H

#include "Support/SymbolExport.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/ManagedStatic.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>

namespace M {
namespace KGEN {

//===----------------------------------------------------------------------===//
// Pass options
//===----------------------------------------------------------------------===//

class KGENPassCLOptions {
#ifndef MODULAR_PRODUCTION
#define DEFINE_CL_OPTION_GETTER(TYPE, VAR_NAME)                                \
  static std::optional<TYPE> VAR_NAME() {                                      \
    if (!passOptions->VAR_NAME.getNumOccurrences() &&                          \
        !passOptions->VAR_NAME.getDefault().hasValue())                        \
      return std::nullopt;                                                     \
    return passOptions->VAR_NAME;                                              \
  }

#define DEFINE_CL_OPTION_WITH_DEFAULT(TYPE, VAR_NAME, STR_NAME, DESC,          \
                                      DEFAULT_VALUE)                           \
  llvm::cl::opt<TYPE> VAR_NAME{STR_NAME, llvm::cl::desc(DESC),                 \
                               llvm::cl::init(DEFAULT_VALUE)};

#define DEFINE_CL_OPTION(TYPE, VAR_NAME, STR_NAME, DESC)                       \
  llvm::cl::opt<TYPE> VAR_NAME{STR_NAME, llvm::cl::desc((DESC))};

#else

#define DEFINE_CL_OPTION_GETTER(TYPE, VAR_NAME)                                \
  static std::optional<TYPE> VAR_NAME() { return passOptions->VAR_NAME; }

#define DEFINE_CL_OPTION(TYPE, VAR_NAME, STR_NAME, DESC)                       \
  std::optional<TYPE> VAR_NAME = std::nullopt;

#define DEFINE_CL_OPTION_WITH_DEFAULT(TYPE, VAR_NAME, STR_NAME, DESC,          \
                                      DEFAULT_VALUE)                           \
  TYPE VAR_NAME = DEFAULT_VALUE;
#endif // !MODULAR_PRODUCTION
public:
  /// Register all options
  ///
  /// Defined out of line so the shared library always has code. A production
  /// build has no other code, and stripping a dylib with an empty `__TEXT`
  /// leaves load commands that dyld refuses to load.
  MODULAR_CXX_EXPORT static void registerOptions();

  DEFINE_CL_OPTION_GETTER(uint64_t, automaticInlineThreshold);
  DEFINE_CL_OPTION_GETTER(uint64_t, parametricInlineThreshold);
  DEFINE_CL_OPTION_GETTER(uint64_t, parametricInlineEstimatedLoopTripCount);
  DEFINE_CL_OPTION_GETTER(size_t, stackReusePromoteToGlobalThreshold);
  DEFINE_CL_OPTION_GETTER(size_t, kgenVerifierMaxErrors);
  DEFINE_CL_OPTION_GETTER(size_t, rotateLoopsMaxOps);
  DEFINE_CL_OPTION_GETTER(std::string, filterPrintFuncs);
  DEFINE_CL_OPTION_GETTER(unsigned, minMemcpySize);

private:
  struct PassOptions {
    DEFINE_CL_OPTION(uint64_t, automaticInlineThreshold,
                     "kgen-automatic-inline-threshold",
                     "The threshold to automatically inline functions. "
                     "It has higher priority over pass's heuristic.")

    DEFINE_CL_OPTION(uint64_t, parametricInlineThreshold,
                     "kgen-parametric-inline-threshold",
                     "The threshold to inline parametric functions. "
                     "It has higher priority over pass's heuristic.")

    DEFINE_CL_OPTION_WITH_DEFAULT(uint64_t,
                                  parametricInlineEstimatedLoopTripCount,
                                  "kgen-parametric-inline-avg-loop-trip-count",
                                  "Estimated loop trip count that will be used "
                                  "in InlineParametric pass's heuristic.",
                                  4)

    DEFINE_CL_OPTION_WITH_DEFAULT(
        size_t, stackReusePromoteToGlobalThreshold,
        "kgen-stack-reuse-promote-to-global-threshold",
        "Threshold in byte above which a read-only stack "
        "allocations are promoted to global.",
        1024)

    DEFINE_CL_OPTION_WITH_DEFAULT(size_t, kgenVerifierMaxErrors,
                                  "kgen-verifier-max-errors",
                                  "Specify maximum number of errors "
                                  "KGENVerifier pass can emit at once.",
                                  10)

    DEFINE_CL_OPTION_WITH_DEFAULT(size_t, rotateLoopsMaxOps,
                                  "kgen-rotate-loops-max-ops",
                                  "Maximum number of operations RotateLoops "
                                  "pass duplicates to move a loop's test to "
                                  "the top of its body.",
                                  16)

    DEFINE_CL_OPTION(std::string, filterPrintFuncs, "kgen-filter-print-funcs",
                     "Restrict every --mlir-print-ir-* dump to the symbols "
                     "whose name this regex matches. A pass that reaches no "
                     "matching symbol prints nothing.")

    DEFINE_CL_OPTION(unsigned, minMemcpySize, "kgen-min-memcpy-size",
                     "The minimum number of bytes a copy run must cover for "
                     "MemoryCopyOptimizer to rewrite it as `pop.memcpy`. "
                     "It overrides the pass option.")
  };

  // One copy per process: the host and every `dlopen`'d compiler plugin
  // resolve to the one in `//Mojo:KGENPassCLOptions`.
  MODULAR_CXX_EXPORT static llvm::ManagedStatic<PassOptions> passOptions;

#undef DEFINE_CL_OPTION
#undef DEFINE_CL_OPTION_WITH_DEFAULT
#undef DEFINE_CL_OPTION_GETTER
};

} // namespace KGEN
} // namespace M

#endif // KGEN_TOOLCOMMON_KGENPASSCLOPTIONS_H

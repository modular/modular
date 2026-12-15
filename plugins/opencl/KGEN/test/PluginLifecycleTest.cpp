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
//
// Loads the compiler plugin the way the host does and checks that it registers
// LLVM's SPIR-V targets with this process's TargetRegistry, exactly once, and
// that they stay usable after the host closes the plugin. This test links no
// SPIR-V code itself: every SPIR-V symbol comes from the plugin.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/SmallString.h"
#include "llvm/IR/LLVMContext.h"
#include "llvm/IR/LegacyPassManager.h"
#include "llvm/IR/Module.h"
#include "llvm/IRReader/IRReader.h"
#include "llvm/MC/TargetRegistry.h"
#include "llvm/Support/ManagedStatic.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/raw_ostream.h"
#include "llvm/Target/TargetMachine.h"
#include "llvm/Target/TargetOptions.h"
#include "llvm/TargetParser/Triple.h"

#include "gtest/gtest.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <memory>
#include <optional>
#include <string>

// The entry points' return types, declared but not defined: calling a function
// through a pointer of another type is undefined (UBSan's -fsanitize=function
// rejects it), and the test links no plugin code.
namespace M::KGEN {
class TargetBackend;
class TargetLowering;
class TargetTraits;
} // namespace M::KGEN

namespace {

constexpr const char *kTriple = "spirv64-unknown-unknown";

const llvm::Target *lookupSPIRV() {
  std::string error;
  return llvm::TargetRegistry::lookupTarget(llvm::Triple(kTriple), error);
}

int countSPIRV64() {
  int count = 0;
  for (const llvm::Target &target : llvm::TargetRegistry::targets())
    if (std::strcmp(target.getName(), "spirv64") == 0)
      ++count;
  return count;
}

/// Calls the plugin entry point `name`, which returns `const T *`, twice and
/// checks that both calls return non-null.
template <typename T>
void expectEntryPointNonNull(void *handle, const char *name) {
  using Getter = const T *(*)();
  auto get = reinterpret_cast<Getter>(dlsym(handle, name));
  ASSERT_NE(get, nullptr) << name;
  EXPECT_NE(get(), nullptr) << name;
  EXPECT_NE(get(), nullptr) << name;
}

/// Emits a one-kernel module and returns the object's first word.
uint32_t emitFirstWord(const llvm::Target &target) {
  llvm::LLVMContext context;
  llvm::SMDiagnostic diag;
  std::unique_ptr<llvm::Module> module =
      llvm::parseIR(llvm::MemoryBufferRef(
                        "target triple = \"spirv64-unknown-unknown\"\n"
                        "define spir_kernel void @k(ptr addrspace(1) %p) {\n"
                        "  store i32 1, ptr addrspace(1) %p, align 4\n"
                        "  ret void\n"
                        "}\n",
                        "lifecycle"),
                    diag, context);
  if (!module)
    return 0;
  std::unique_ptr<llvm::TargetMachine> machine(target.createTargetMachine(
      llvm::Triple(kTriple), "", "", llvm::TargetOptions(), std::nullopt));
  if (!machine)
    return 0;
  module->setDataLayout(machine->createDataLayout());
  llvm::SmallString<256> object;
  llvm::raw_svector_ostream os(object);
  llvm::legacy::PassManager passes;
  if (machine->addPassesToEmitFile(passes, os, nullptr,
                                   llvm::CodeGenFileType::ObjectFile))
    return 0;
  passes.run(*module);
  if (object.size() < 4)
    return 0;
  uint32_t word;
  std::memcpy(&word, object.data(), sizeof(word));
  return word;
}

TEST(PluginLifecycleTest, RegistersSPIRVOnceAndSurvivesClose) {
  const char *path = std::getenv("OPENCL_COMPILER_PLUGIN");
  ASSERT_NE(path, nullptr) << "OPENCL_COMPILER_PLUGIN is not set";

  // libLLVM does not carry the optional SPIR-V backend.
  EXPECT_EQ(lookupSPIRV(), nullptr);

  // The host's flags (PluginUtils.cpp).
  void *handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
  ASSERT_NE(handle, nullptr) << dlerror();

  const llvm::Target *target = lookupSPIRV();
  ASSERT_NE(target, nullptr) << "loading the plugin did not register SPIR-V";
  EXPECT_EQ(emitFirstWord(*target), 0x07230203u);

  expectEntryPointNonNull<M::KGEN::TargetTraits>(handle,
                                                 "M_KGEN_getTargetTraits");
  expectEntryPointNonNull<M::KGEN::TargetBackend>(handle,
                                                  "M_KGEN_getTargetBackend");
  expectEntryPointNonNull<M::KGEN::TargetLowering>(handle,
                                                   "M_KGEN_getTargetLowering");
  EXPECT_EQ(countSPIRV64(), 1);

  // The host closes plugins at exit; the registered targets must stay valid.
  EXPECT_EQ(dlclose(handle), 0);
  target = lookupSPIRV();
  ASSERT_NE(target, nullptr);
  EXPECT_EQ(emitFirstWord(*target), 0x07230203u);
  EXPECT_EQ(countSPIRV64(), 1);
}

} // namespace

namespace {

// Runs llvm_shutdown after every test, as mojo's InitLLVM does at exit, so it
// comes after the plugin's registrations, the order the compiler exits in.
class LLVMShutdownEnvironment : public testing::Environment {
public:
  void TearDown() override { shutdown.reset(); }

private:
  std::optional<llvm::llvm_shutdown_obj> shutdown{std::in_place};
};

const testing::Environment *const llvmShutdown =
    testing::AddGlobalTestEnvironment(new LLVMShutdownEnvironment);

} // namespace

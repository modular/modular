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

#include "GraphCompiler/MOGGDialect/Support/DeviceTarget.h"
#include "llvm/ADT/STLExtras.h"
#include "gtest/gtest.h"

#include <string>
#include <tuple>
#include <vector>

using namespace M::MOGG;

namespace {

DeviceTarget key(const std::string &s) {
  auto parsed = DeviceTarget::parse(s);
  EXPECT_FALSE(parsed.isError()) << s;
  return parsed.isError() ? DeviceTarget{} : std::move(*parsed);
}

bool canRun(const std::string &hardware, const std::string &artifact) {
  return targetCanRun(key(hardware), key(artifact));
}

constexpr const char *kT = "x86_64-unknown-linux-gnu";

std::string t(const std::string &arch, const std::string &features,
              const std::string &accel = "") {
  std::string s = std::string(kT) + ";" + arch + ";" + features;
  if (!accel.empty())
    s += ";" + accel;
  return s;
}

TEST(DeviceTargetTest, UnknownX86ArchNameDoesNotCrash) {
  auto target = DeviceTarget::parse("x86_64-unknown-linux-gnu;notacpu;+avx");
  ASSERT_FALSE(target.isError());
  EXPECT_TRUE(target->features.lookup("avx"));
  EXPECT_FALSE(target->print().empty());
}

TEST(DeviceTargetTest, ParsePrintRoundTrip) {
  for (const std::string &s :
       {t("skylake", "+avx,+sse", "sm_80"), t("skylake", "-avx2"),
        t("x86-64", "+b,+a,-c"), t("x86-64", ""), t("znver2", "-xsaves")}) {
    DeviceTarget parsed = key(s);
    EXPECT_EQ(key(parsed.print()), parsed) << s;
    EXPECT_EQ(key(parsed.print()).print(), parsed.print()) << s;
  }
  EXPECT_EQ(key(t("x86-64", "+sse")).accelerator, "");
  EXPECT_TRUE(key(t("x86-64", "+b,+a,-c")).features.lookup("a"));
  EXPECT_FALSE(key(t("x86-64", "+b,+a,-c")).features.lookup("c"));
  EXPECT_TRUE(llvm::is_sorted(key(t("x86-64", "+b,+a")).getEnabledFeatures()));
  // Triples without CPU feature tables keep the spelled `+name` entries only.
  EXPECT_EQ(key("riscv64-unknown-linux-gnu;generic;+v,-c").print(),
            "riscv64-unknown-linux-gnu;generic;+v");
  auto tooFew = DeviceTarget::parse("a;b");
  ASSERT_TRUE(tooFew.isError());
  EXPECT_NE(std::string(tooFew.getError()).find("got 2"), std::string::npos);
  EXPECT_TRUE(DeviceTarget::parse("a;b;c;d;e").isError());
}

TEST(DeviceTargetTest, ExplicitBaselineFeaturesAreNoOps) {
  EXPECT_EQ(key(t("x86-64-v3", "+cmov,+avx2,+sse2")), key(t("x86-64-v3", "")));
  EXPECT_EQ(key(t("x86-64-v3", "+cmov")).print(),
            key(t("x86-64-v3", "")).print());
  EXPECT_EQ(key(t("skylake", "+avx2")), key(t("skylake", "")));
  // Implied features are closed over: avx2 implies avx and sse4.2.
  EXPECT_TRUE(key(t("x86-64", "+avx2")).features.lookup("sse4.2"));
  EXPECT_NE(key(t("x86-64-v3", "")), key(t("x86-64-v2", "")));
}

TEST(DeviceTargetTest, RealZnver2HostRunsGenericV3Artifact) {
  // Captured from an AMD EPYC 7R32 host and an `x86-64-v3` virtual target.
  const std::string host =
      "x86_64-unknown-linux-gnu;znver2;+adx,+aes,+avx,+avx2,+bmi,+bmi2,"
      "+clflushopt,+clwb,+clzero,+crc32,+cx16,+cx8,+f16c,+fma,+fsgsbase,+fxsr,"
      "+lzcnt,+mmx,+movbe,+pclmul,+popcnt,+prfchw,+rdpid,+rdpru,+rdrnd,"
      "+rdseed,+sahf,+sha,+sse,+sse2,+sse3,+sse4.1,+sse4.2,+sse4a,+ssse3,"
      "+wbnoinvd,+x87,+xsave,+xsavec,+xsaveopt,-mwaitx,-xsaves";
  const std::string v3 =
      "x86_64-unknown-linux-gnu;x86-64-v3;+avx,+avx2,+bmi,+bmi2,+cmov,+crc32,"
      "+cx16,+cx8,+f16c,+fma,+fxsr,+lzcnt,+mmx,+movbe,+popcnt,+sahf,+sse,"
      "+sse2,+sse3,+sse4.1,+sse4.2,+ssse3,+x87,+xsave";
  EXPECT_TRUE(canRun(host, v3));
  EXPECT_FALSE(canRun(v3, host));
}

TEST(DeviceTargetTest, GenericV3NeedsAvx2OnHost) {
  EXPECT_FALSE(canRun(t("sandybridge", ""), t("x86-64-v3", "")));
  EXPECT_FALSE(canRun(t("x86-64-v2", "+avx"), t("x86-64-v3", "")));
  EXPECT_TRUE(canRun(t("haswell", ""), t("x86-64-v3", "")));
}

TEST(DeviceTargetTest, SpecificCpuRunsLowerGenericLevels) {
  EXPECT_TRUE(canRun(t("skylake", ""), t("x86-64-v2", "")));
  EXPECT_TRUE(canRun(t("skylake", ""), t("x86-64-v3", "")));
  EXPECT_FALSE(canRun(t("skylake", ""), t("x86-64-v4", "")));
  EXPECT_FALSE(canRun(t("skylake", "-avx2"), t("x86-64-v3", "")));
}

TEST(DeviceTargetTest, TripleMustMatch) {
  EXPECT_TRUE(canRun(t("x86-64", "+sse"), t("x86-64", "+sse")));
  EXPECT_FALSE(
      canRun("aarch64-unknown-linux-gnu;x86-64;+sse", t("x86-64", "+sse")));
}

TEST(DeviceTargetTest, FeaturesMustBeSubset) {
  EXPECT_TRUE(canRun(t("x86-64", "+sse,+avx"), t("x86-64", "+sse")));
  EXPECT_FALSE(canRun(t("x86-64", "+sse"), t("x86-64", "+sse,+avx")));
  // A disabled feature on hardware is not a capability.
  EXPECT_FALSE(canRun(t("x86-64", "+sse,-avx"), t("x86-64", "+sse,+avx")));
  // A disabled feature on the artifact requires nothing.
  EXPECT_TRUE(canRun(t("x86-64", "+sse"), t("x86-64", "+sse,-avx")));
}

TEST(DeviceTargetTest, GenericLadder) {
  const char *ladder[] = {"x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4"};
  for (int h = 0; h < 4; ++h)
    for (int a = 0; a < 4; ++a)
      EXPECT_EQ(canRun(t(ladder[h], ""), t(ladder[a], "")), a <= h)
          << ladder[h] << " vs " << ladder[a];
}

TEST(DeviceTargetTest, SpecificCpuAboveEveryLevel) {
  for (const char *level : {"x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4"}) {
    EXPECT_TRUE(canRun(t("skylake-avx512", "+avx"), t(level, "+avx"))) << level;
    EXPECT_FALSE(canRun(t(level, "+avx"), t("skylake-avx512", "+avx")))
        << level;
  }
  // The feature rule still enforces capability.
  EXPECT_FALSE(canRun(t("skylake", "+sse"), t("x86-64-v4", "+avx512f")));
}

TEST(DeviceTargetTest, DistinctSpecificCpusUnordered) {
  EXPECT_FALSE(canRun(t("skylake", "+avx"), t("znver3", "+avx")));
  EXPECT_FALSE(canRun(t("znver3", "+avx"), t("skylake", "+avx")));
  EXPECT_TRUE(canRun(t("znver3", "+avx"), t("znver3", "+avx")));
}

TEST(DeviceTargetTest, AcceleratorArchEquality) {
  EXPECT_TRUE(canRun(t("x86-64", "", "sm_80"), t("x86-64", "", "sm_80")));
  EXPECT_FALSE(canRun(t("x86-64", "", "sm_90"), t("x86-64", "", "sm_80")));
  EXPECT_FALSE(canRun(t("x86-64", "", "sm_80"), t("x86-64", "")));
  EXPECT_FALSE(canRun(t("x86-64", ""), t("x86-64", "", "sm_80")));
}

TEST(DeviceTargetTest, PartialOrderLaws) {
  std::vector<std::string> table;
  for (const char *arch :
       {"x86-64", "x86-64-v2", "x86-64-v3", "x86-64-v4", "skylake", "znver3"})
    for (const char *features : {"", "+sse", "+sse,+avx", "+sse,+avx,+avx2"})
      for (const char *accel : {"", "sm_80", "sm_90"})
        table.push_back(t(arch, features, accel));
  table.push_back("aarch64-unknown-linux-gnu;generic;+neon");
  table.push_back("aarch64-unknown-linux-gnu;generic;+neon;sm_80");

  for (const auto &a : table) {
    EXPECT_TRUE(canRun(a, a)) << a;
    for (const auto &b : table) {
      bool ab = canRun(a, b), ba = canRun(b, a);
      if (ab && ba)
        EXPECT_EQ(key(a), key(b)) << a << " / " << b;
      if (!ab)
        continue;
      for (const auto &c : table)
        if (canRun(b, c))
          EXPECT_TRUE(canRun(a, c)) << a << " " << b << " " << c;
    }
  }
}

} // namespace

TEST(DeviceTargetTest, ResolvedCpuDeviceHasNoAccelerator) {
  auto target = resolveDeviceTarget("cpu", "");
  ASSERT_FALSE(target.isError()) << target.getError();
  EXPECT_FALSE(target->triple.empty());
  EXPECT_FALSE(target->cpu.empty());
  EXPECT_TRUE(target->accelerator.empty());
}

TEST(DeviceTargetTest, ResolvedGpuDeviceNamesItsOwnArch) {
  auto host = resolveDeviceTarget("cpu", "");
  ASSERT_FALSE(host.isError()) << host.getError();
  for (auto [api, arch, expected] :
       {std::tuple{"cuda", "sm_80", "nvidia:sm_80"},
        std::tuple{"cuda", "sm_90a", "nvidia:sm_90a"},
        std::tuple{"hip", "gfx942", "amdgpu:gfx942"}}) {
    auto target = resolveDeviceTarget(api, arch);
    ASSERT_FALSE(target.isError()) << api << ": " << target.getError();
    EXPECT_EQ(target->accelerator, expected);
    EXPECT_EQ(target->triple, host->triple);
    EXPECT_EQ(target->cpu, host->cpu);
  }
}

TEST(DeviceTargetTest, AArch64CpuDefaultsAreExpanded) {
  const std::string linux = "aarch64-unknown-linux-gnu";
  DeviceTarget v2 = key(linux + ";neoverse-v2;");
  EXPECT_TRUE(v2.features.lookup("neon"));
  EXPECT_TRUE(v2.features.lookup("sve2"));
  // Spelling out a default changes nothing; turning one off is kept.
  EXPECT_EQ(key(linux + ";neoverse-v2;+sve2"), v2);
  DeviceTarget noSve2 = key(linux + ";neoverse-v2;-sve2");
  EXPECT_FALSE(noSve2.features.lookup("sve2"));
  EXPECT_EQ(key(noSve2.print()), noSve2);
}

TEST(DeviceTargetTest, AArch64GenericRunsOnEveryCpu) {
  const std::string linux = "aarch64-unknown-linux-gnu";
  auto canRunOn = [&](const std::string &hw, const std::string &art) {
    return canRun(linux + ";" + hw + ";", linux + ";" + art + ";");
  };
  EXPECT_TRUE(canRunOn("neoverse-v2", "generic"));
  EXPECT_TRUE(canRunOn("neoverse-n1", "generic"));
  EXPECT_FALSE(canRunOn("generic", "neoverse-n1"));
  // Specific CPUs are unordered, even when one's features cover the other's.
  EXPECT_FALSE(canRunOn("neoverse-v2", "neoverse-n1"));
  EXPECT_TRUE(
      canRun("arm64-apple-macosx;apple-m2;", "arm64-apple-macosx;generic;"));
}

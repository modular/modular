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

#include "shim.h"
#include "gtest/gtest.h"
#include <picojson.h>

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace {

using Compiler = std::unique_ptr<fsxg_compiler, decltype(&fsxg_compiler_free)>;
using Compiled = std::unique_ptr<fsxg_compiled_grammar,
                                 decltype(&fsxg_compiled_grammar_free)>;

class ExpressionLimit {
public:
  explicit ExpressionLimit(const std::string &value) {
    if (const auto *old = std::getenv("FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS")) {
      previous = old;
    }
    setenv("FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS", value.c_str(), 1);
  }
  ~ExpressionLimit() {
    if (previous) {
      setenv("FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS", previous->c_str(), 1);
    } else {
      unsetenv("FORMATSPEC_XGRAMMAR_MAX_EXPRESSIONS");
    }
  }

private:
  std::optional<std::string> previous;
};

Compiler makeCompiler() {
  const uint8_t vocab[] = {'a', 'b'};
  const int32_t lengths[] = {1, 1};
  const int32_t unused[] = {0};
  std::unique_ptr<fsxg_tokenizer_info, decltype(&fsxg_tokenizer_info_free)>
      tokenizer(
          fsxg_tokenizer_info_new(vocab, lengths, 2, 2, unused, 0, unused, 0),
          fsxg_tokenizer_info_free);
  EXPECT_NE(tokenizer, nullptr);
  return Compiler(fsxg_compiler_new(tokenizer.get(), 0), fsxg_compiler_free);
}

picojson::array snapshot() {
  const char *json = fsxg_recent_compile_inputs_json();
  EXPECT_NE(json, nullptr);
  if (!json)
    return {};
  picojson::value value;
  EXPECT_TRUE(picojson::parse(value, json).empty());
  return value.get<picojson::array>();
}

TEST(ShimTest, ExpressionLimitRejectsOversizedSchemaAndCompilerRecovers) {
  // The limit is checked after grammar optimization, so a count measured
  // before it (as a standalone Grammar::FromJSONSchema call would give) is
  // not the value actually compared -- use a generous limit for the success
  // case and a clearly-insufficient one for the failure case instead of
  // trying to pin an exact post-optimization boundary from outside.
  const std::string schema = R"({"enum":["a","b"]})";
  {
    ExpressionLimit limit("1000000");
    auto compiler = makeCompiler();
    ASSERT_NE(compiler, nullptr);
    Compiled compiled(fsxg_compile_json_schema(compiler.get(), schema.c_str()),
                      fsxg_compiled_grammar_free);
    ASSERT_NE(compiled, nullptr) << fsxg_last_error();
  }
  Compiler compiler = makeCompiler();
  ASSERT_NE(compiler, nullptr);
  {
    ExpressionLimit limit("1");
    Compiled compiled(fsxg_compile_json_schema(compiler.get(), schema.c_str()),
                      fsxg_compiled_grammar_free);
    EXPECT_EQ(compiled, nullptr);
    EXPECT_NE(std::string(fsxg_last_error()).find("expression count"),
              std::string::npos);
  }
  // Limit is read per compile, not cached on the compiler: once the
  // restrictive override above goes out of scope, the same compiler recovers
  // under the (now-default) limit without needing to be recreated.
  Compiled simple(
      fsxg_compile_grammar(compiler.get(), "root ::= \"a\"", "root"),
      fsxg_compiled_grammar_free);
  EXPECT_NE(simple, nullptr) << fsxg_last_error();
}

TEST(ShimTest, LimitCoversStructuralTagsAndGrammar) {
  ExpressionLimit limit("1");
  auto compiler = makeCompiler();
  ASSERT_NE(compiler, nullptr);
  Compiled tag(
      fsxg_compile_structural_tag(
          compiler.get(),
          R"({"type":"structural_tag","format":{"type":"json_schema","json_schema":{"type":"string"}}})"),
      fsxg_compiled_grammar_free);
  EXPECT_EQ(tag, nullptr);
  EXPECT_NE(std::string(fsxg_last_error()).find("expression count"),
            std::string::npos);
  Compiled grammar(
      fsxg_compile_grammar(compiler.get(), "root ::= \"a\"", "root"),
      fsxg_compiled_grammar_free);
  EXPECT_EQ(grammar, nullptr);
  EXPECT_NE(std::string(fsxg_last_error()).find("expression count"),
            std::string::npos);
}

TEST(ShimTest, InvalidLimitIsAnOrdinaryError) {
  // The limit is read per compile call, not at compiler construction, so an
  // invalid value surfaces as a failed compile rather than a failed
  // fsxg_compiler_new.
  for (const auto *value : {"0", "-1", "junk", "10junk", ""}) {
    ExpressionLimit limit(value);
    auto compiler = makeCompiler();
    ASSERT_NE(compiler, nullptr);
    Compiled compiled(
        fsxg_compile_grammar(compiler.get(), "root ::= \"a\"", "root"),
        fsxg_compiled_grammar_free);
    EXPECT_EQ(compiled, nullptr);
    EXPECT_NE(std::string(fsxg_last_error()).find("positive integer"),
              std::string::npos);
  }
}

TEST(ShimTest, BreadcrumbEvictionAndFailedInputRetention) {
  ExpressionLimit limit("100000");
  auto compiler = makeCompiler();
  ASSERT_NE(compiler, nullptr);
  for (int i = 0; i < 10; ++i) {
    const auto invalid = "invalid grammar " + std::to_string(i);
    Compiled compiled(
        fsxg_compile_grammar(compiler.get(), invalid.c_str(), "root"),
        fsxg_compiled_grammar_free);
    EXPECT_EQ(compiled, nullptr);
  }
  const auto entries = snapshot();
  ASSERT_EQ(entries.size(), 8u);
  for (int i = 0; i < 8; ++i) {
    EXPECT_EQ(entries[i].get("payload").get<std::string>(),
              "invalid grammar " + std::to_string(i + 2));
    EXPECT_EQ(entries[i].get("kind").get<std::string>(), "grammar");
    EXPECT_EQ(entries[i].get("root").get<std::string>(), "root");
    EXPECT_FALSE(entries[i].get("truncated").get<bool>());
  }
  const std::string oversized(4 * 1024 * 1024 + 1, 'x');
  Compiled compiled(fsxg_compile_json_schema(compiler.get(), oversized.c_str()),
                    fsxg_compiled_grammar_free);
  EXPECT_EQ(compiled, nullptr);
  EXPECT_NE(std::string(fsxg_last_error()).find("4 MiB"), std::string::npos);
  const auto entry = snapshot().back();
  EXPECT_EQ(entry.get("payload").get<std::string>().size(), 4u * 1024 * 1024);
  EXPECT_TRUE(entry.get("truncated").get<bool>());
}

TEST(ShimTest, ConcurrentBreadcrumbsRemainComplete) {
  ExpressionLimit limit("100000");
  auto compiler = makeCompiler();
  ASSERT_NE(compiler, nullptr);
  std::vector<std::thread> threads;
  for (int i = 0; i < 8; ++i) {
    threads.emplace_back([&, i] {
      const std::string invalid = "invalid concurrent " + std::to_string(i);
      Compiled compiled(
          fsxg_compile_grammar(compiler.get(), invalid.c_str(), "root"),
          fsxg_compiled_grammar_free);
      EXPECT_EQ(compiled, nullptr);
    });
  }
  for (auto &thread : threads)
    thread.join();
  const auto entries = snapshot();
  ASSERT_EQ(entries.size(), 8u);
  uint64_t previous = 0;
  for (const auto &entry : entries) {
    const auto sequence = std::stoull(entry.get("sequence").get<std::string>());
    EXPECT_GT(sequence, previous);
    previous = sequence;
    EXPECT_EQ(
        entry.get("payload").get<std::string>().find("invalid concurrent "),
        0u);
  }
}

} // namespace

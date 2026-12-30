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

#include "AsyncRT/Support/Semaphore.h"

#include "gtest/gtest.h"

using namespace M::AsyncRT;

namespace {

TEST(SemaphoreTest, TryWaitTakesOnlyAvailablePosts) {
  Semaphore sema;
  EXPECT_FALSE(sema.tryWait());

  sema.post();
  sema.post();
  EXPECT_TRUE(sema.tryWait());
  EXPECT_TRUE(sema.tryWait());
  EXPECT_FALSE(sema.tryWait());

  // A failed tryWait does not consume a later post.
  sema.post();
  EXPECT_FALSE(sema.wait());
}

TEST(SemaphoreTest, TryWaitHonorsInitialValue) {
  Semaphore sema(/*initialValue=*/1);
  EXPECT_TRUE(sema.tryWait());
  EXPECT_FALSE(sema.tryWait());
  // libdispatch aborts if a semaphore is released below its initial value.
  sema.post();
}

} // namespace

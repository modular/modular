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

#include "gtest/gtest.h"

#include <utility>

namespace {
int eventStatus = 600;
int asyncStatus = 0;
int transferStatus = 0;
int eventRecordStatus = 0;
int initCount = 0;
int observedDtype = -1;
size_t observedElements = 0;
int contextStorage;
int streamStorage;
int commStorage;
int eventStorage;

class PPTransportTest : public testing::Test {
protected:
  void SetUp() override {
    auto &s = symbols();
    s.available = true;
    eventStatus = 600;
    asyncStatus = transferStatus = eventRecordStatus = initCount = 0;
    observedDtype = -1;
    observedElements = 0;
    s.ctxGet = [](void **out) {
      *out = &contextStorage;
      return 0;
    };
    s.ctxDevice = [](int *out) {
      *out = 0;
      return 0;
    };
    s.ctxPush = [](void *) { return 0; };
    s.ctxPop = [](void **) { return 0; };
    s.getId = [](UniqueId *out) {
      std::memset(out, 42, sizeof(*out));
      return 0;
    };
    s.init = [](void **out, int, UniqueId, int) {
      ++initCount;
      *out = &commStorage;
      return 0;
    };
    s.streamCreate = [](void **out, unsigned) {
      *out = &streamStorage;
      return 0;
    };
    s.streamDestroy = [](void *) { return 0; };
    s.eventCreate = [](void **out, unsigned) {
      *out = &eventStorage;
      return 0;
    };
    s.eventRecord = [](void *, void *) { return eventRecordStatus; };
    s.eventQuery = [](void *) { return eventStatus; };
    s.eventDestroy = [](void *) { return 0; };
    s.send = [](const void *, size_t count, int dtype, int, void *, void *) {
      observedElements = count;
      observedDtype = dtype;
      return transferStatus;
    };
    s.recv = [](void *, size_t count, int dtype, int, void *, void *) {
      observedElements = count;
      observedDtype = dtype;
      return transferStatus;
    };
    s.asyncError = [](void *, int *out) {
      *out = asyncStatus;
      return 0;
    };
    s.abort = [](void *) { return 0; };
    s.destroy = [](void *) { return 0; };
    s.ncclError = [](int) { return "injected NCCL failure"; };
  }
  MExtPPChannel *create(int rank = 0) {
    unsigned char id[128] = {};
    EXPECT_EQ(m_ext_pp_nccl_unique_id(id, sizeof(id)), 0);
    MExtPPChannel *channel = nullptr;
    EXPECT_EQ(ppNcclCreate(id, sizeof(id), rank, 2, 0, &channel), 0);
    return channel;
  }
};

TEST_F(PPTransportTest, PendingSendRetainsCompletionAndChannel) {
  auto *channel = create();
  uint16_t data[4] = {};
  MExtPPCompletion *completion = nullptr;
  ASSERT_EQ(m_ext_pp_nccl_send_bf16(channel, data, 4, 1, &completion), 0);
  EXPECT_EQ(observedDtype, 9);
  EXPECT_EQ(observedElements, 4u);
  EXPECT_EQ(m_ext_pp_nccl_poll(channel, completion), 0);
  EXPECT_EQ(m_ext_pp_nccl_completion_free(channel, completion), -1);
  EXPECT_EQ(m_ext_pp_nccl_destroy(channel), -1);
  eventStatus = 0;
  EXPECT_EQ(m_ext_pp_nccl_poll(channel, completion), 1);
  EXPECT_EQ(m_ext_pp_nccl_completion_free(channel, completion), 0);
  EXPECT_EQ(m_ext_pp_nccl_destroy(channel), 0);
}

TEST_F(PPTransportTest, AsyncErrorPoisonsReceiveUntilAbort) {
  auto *channel = create(1);
  uint16_t data[4] = {};
  MExtPPCompletion *completion = nullptr;
  ASSERT_EQ(m_ext_pp_nccl_recv_bf16(channel, data, 4, 0, &completion), 0);
  asyncStatus = 2;
  EXPECT_EQ(m_ext_pp_nccl_poll(channel, completion), -1);
  EXPECT_EQ(m_ext_pp_nccl_completion_free(channel, completion), -1);
  EXPECT_EQ(m_ext_pp_nccl_abort(channel), 0);
  EXPECT_EQ(m_ext_pp_nccl_poll(channel, completion), -1);
  EXPECT_EQ(m_ext_pp_nccl_completion_free(channel, completion), 0);
  EXPECT_EQ(m_ext_pp_nccl_destroy(channel), 0);
}

TEST_F(PPTransportTest, ProducerSubmissionFailureRequiresAbort) {
  auto *channel = create();
  uint16_t data[4] = {};
  MExtPPCompletion *completion = nullptr;
  eventRecordStatus = 1;
  EXPECT_EQ(m_ext_pp_nccl_send_bf16(channel, data, 4, 1, &completion), -1);
  EXPECT_EQ(completion, nullptr);
  EXPECT_EQ(m_ext_pp_nccl_destroy(channel), -1);
  EXPECT_EQ(m_ext_pp_nccl_abort(channel), 0);
  EXPECT_EQ(m_ext_pp_nccl_destroy(channel), 0);
}

TEST_F(PPTransportTest, CreateRejectsAnInvalidRankLayout) {
  unsigned char id[128] = {};
  auto *stale = reinterpret_cast<MExtPPChannel *>(&contextStorage);
  for (auto [rank, ranks] : {std::pair{2, 2}, std::pair{0, 1}}) {
    MExtPPChannel *channel = stale;
    EXPECT_EQ(ppNcclCreate(id, sizeof(id), rank, ranks, 0, &channel), -1);
    EXPECT_EQ(channel, nullptr);
    EXPECT_STREQ(m_ext_pp_nccl_last_error(), "invalid PP bootstrap");
  }
  EXPECT_EQ(initCount, 0);
}

TEST_F(PPTransportTest, SeparateChannelsAlwaysInitializeTheirOwnCommunicator) {
  auto *first = create();
  auto *second = create();
  EXPECT_NE(first, second);
  EXPECT_EQ(initCount, 2);
  EXPECT_EQ(m_ext_pp_nccl_destroy(first), 0);
  EXPECT_EQ(m_ext_pp_nccl_destroy(second), 0);
}

TEST_F(PPTransportTest, ForeignCompletionAndInvalidPeerAreRejected) {
  auto *first = create();
  auto *second = create();
  uint16_t data[4] = {};
  MExtPPCompletion *completion = nullptr;
  EXPECT_EQ(m_ext_pp_nccl_send_bf16(first, data, 4, 0, &completion), -1);
  ASSERT_EQ(m_ext_pp_nccl_send_bf16(first, data, 4, 1, &completion), 0);
  EXPECT_EQ(m_ext_pp_nccl_poll(second, completion), -1);
  EXPECT_EQ(m_ext_pp_nccl_completion_free(second, completion), -1);
  eventStatus = 0;
  EXPECT_EQ(m_ext_pp_nccl_poll(first, completion), 1);
  EXPECT_EQ(m_ext_pp_nccl_completion_free(first, completion), 0);
  EXPECT_EQ(m_ext_pp_nccl_destroy(first), 0);
  EXPECT_EQ(m_ext_pp_nccl_destroy(second), 0);
}
} // namespace

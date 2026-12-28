# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #

from std.testing import assert_equal


# start-score-card
struct ScoreCard:
    var name: String
    var scores: List[Float64]

    def __init__(out self, var name: String, var scores: List[Float64]):
        self.name = name^
        self.scores = scores^
        # end-score-card


def score_card_usage() raises:
    # start-score-card-usage
    var scores: List = [4.0, 3.5, 4.0, 4.0]
    var card = ScoreCard("Ada", scores^)
    # end-score-card-usage
    assert_equal(card.name, "Ada")
    assert_equal(len(card.scores), 4)


# start-generate-card
def generate_card() -> ScoreCard:
    var scores: List = [4.0, 3.5, 4.0, 4.0]
    var card = ScoreCard("Ada", scores^)
    return card^
    # end-generate-card


def ref_binding() raises:
    # start-ref-binding
    var list: List = [1, 2, 3]
    ref item = list[0]
    # var item = list[0]  # this would copy the item instead
    item += 1  # updates the original list
    # end-ref-binding
    assert_equal(list, [2, 2, 3])


def check_outputs() raises:
    var card = generate_card()
    assert_equal(card.name, "Ada")
    assert_equal(len(card.scores), 4)


def main() raises:
    score_card_usage()
    ref_binding()
    check_outputs()

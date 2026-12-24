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

from std.io import IOError
from std.io._poll import Event, Interest, PollEvents
from std.testing import (
    TestSuite,
    assert_equal,
    assert_false,
    assert_raises,
    assert_true,
)


struct FixedEvents(PollEvents):
    """Holds the events a test chooses, so iteration runs without a poller."""

    var events: List[Event]

    def __init__(out self, *, capacity: Int = 256) raises IOError:
        self.events = List[Event](capacity=capacity)

    def __len__(self) -> Int:
        return len(self.events)

    def __getitem__(self, index: Int) -> Event:
        return self.events[index]


def three_events() raises -> FixedEvents:
    var events = FixedEvents(capacity=3)
    events.events.append(Event(token=0, readiness=.readable))
    events.events.append(Event(token=1, readiness=.writable))
    events.events.append(Event(token=2, readiness=.read_write))
    return events^


def tokens_of[E: PollEvents](events: E) -> List[UInt64]:
    var tokens = List[UInt64]()
    for event in events:
        tokens.append(event.token)
    return tokens^


def test_interest_union() raises:
    assert_equal(Interest.readable | Interest.readable, Interest.readable)
    assert_equal(Interest.readable | Interest.writable, Interest.read_write)
    assert_equal(Interest.writable | Interest.readable, Interest.read_write)
    assert_equal(Interest.read_write | Interest.writable, Interest.read_write)


def test_interest_contains() raises:
    assert_true(Interest.readable in Interest.readable)
    assert_true(Interest.writable in Interest.read_write)
    assert_true(Interest.read_write in Interest.read_write)
    assert_false(Interest.writable in Interest.readable)
    assert_false(Interest.read_write in Interest.writable)


def test_events_iterate_in_order() raises:
    var events = three_events()
    var next = UInt64(0)
    for event in events:
        assert_equal(event.token, next)
        next += 1
    assert_equal(next, 3)
    assert_equal(events[2].readiness, Interest.read_write)


def test_generic_code_iterates_events() raises:
    var tokens = tokens_of(three_events())
    assert_equal(len(tokens), 3)
    for i in range(3):
        assert_equal(tokens[i], UInt64(i))


def test_empty_events_yield_nothing() raises:
    assert_equal(len(tokens_of(FixedEvents())), 0)


def test_iterator_bounds_count_the_events_left() raises:
    var events = three_events()
    var it = events.__iter__()
    for left in range(3, 0, -1):
        assert_equal(it.bounds()[0], left)
        assert_equal(it.bounds()[1], Optional(left))
        _ = it.__next__()
    assert_equal(it.bounds()[0], 0)
    with assert_raises[StopIteration]():
        _ = it.__next__()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

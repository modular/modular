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

# Declarations in the opted-in test_std_mock package whose stability
# diagnostics errors_stable_in_unstable.mojo checks. They are kept out of
# __init__.mojo because -verify-diagnostics checks the expected-* directives
# of every file a test loads, and other tests load __init__.mojo without
# resolving these declarations.


# ===----------------------------------------------------------------------===
# Alias stability tests for trait conformance
# ===----------------------------------------------------------------------===


@stable
trait TraitWithStableAlias:
    """A stable trait with a stable comptime alias requirement."""

    @stable
    # expected-note-re @below {{trait alias 'Value{{.*}}' in 'TraitWithStableAlias' is marked @stable}}
    comptime Value: Int


# For testing: stable struct implementing stable trait with UNSTABLE alias.
# This SHOULD warn the API author (analogous to StableStructWithUnstableImpl).
@stable
struct StableStructWithUnstableAliasImpl(TraitWithStableAlias, Movable where False):
    # Note: The alias name includes a suffix like `Value`1` due to internal naming.
    # expected-warning-re @below {{stable struct 'StableStructWithUnstableAliasImpl' implements stable trait alias 'Value{{.*}}' with unstable implementation}}
    comptime Value: Int = 42

    def __init__(out self):
        pass


# For comparison: stable struct with stable alias implementation - no warning.
@stable
struct StableStructWithStableAliasImpl(TraitWithStableAlias, Movable where False):
    @stable
    comptime Value: Int = 100

    def __init__(out self):
        pass


# ===----------------------------------------------------------------------===
# Error cases: @stable member in unstable struct/trait
# ===----------------------------------------------------------------------===
# These test that @stable members cannot be declared in unstable types.
# Since this package is opted-in, types without @stable are unstable.


struct UnstableStructWithStableMember(Movable where False):
    """An unstable struct that incorrectly has a @stable member."""

    def __init__(out self):
        pass

    # expected-warning@+1 {{@stable member cannot be declared in an unstable struct}}
    @stable
    def stable_method_in_unstable(self):
        pass


trait UnstableTraitWithStableMember:
    """An unstable trait that incorrectly has a @stable member."""

    # expected-warning@+1 {{@stable member cannot be declared in an unstable trait}}
    @stable
    def stable_method_in_unstable_trait(self):
        ...

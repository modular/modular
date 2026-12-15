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
"""Defines the Hasher trait and default hasher implementations.

This module provides the `Hasher` trait for implementing hash algorithms and
default hasher instances for common use cases. The `DefaultHasher` uses AHash
for runtime hashing, while `DefaultComptimeHasher` uses FNV-1a for
compile-time hashing.
"""

from ._ahash import AHasher
from ._fnv1a import Fnv1a

comptime DefaultHasher = AHasher[SIMD[.uint64, 4](0)]
"""The default hasher for runtime hashing."""

comptime DefaultComptimeHasher = Fnv1a
"""The default hasher for compile-time hashing."""


struct DefaultHashBuilder[H: Hasher & Defaultable & Deinitable](
    Defaultable, HasherBuilder, ImplicitlyCopyable
):
    """HasherBuilder that simply default constructs a hasher.

    Parameters:
        H: The hasher to construct.
    """

    comptime Hasher = Self.H
    """Type of the produced Hasher."""

    def build_hasher(self) -> Self.Hasher:
        """Produces the hasher by default initialization.

        Returns:
            A new defaulted hasher.
        """
        return Self.H()


trait HasherBuilder:
    """Type that can be converted into a hasher.

    Typically used to store initialization state for a hasher.
    """

    comptime Hasher: Hasher & Deinitable
    """Type of the produced hasher."""

    def build_hasher(self) -> Self.Hasher:
        """Constructs the hasher.

        Returns:
            The hasher.
        """
        ...

    def hash[T: Hashable](self, hashable: T) -> UInt64:
        """Hashes a value using a newly constructed hasher.

        Parameters:
            T: Type of hashable.

        Args:
            hashable: The type to hash.

        Returns:
            The hash.
        """
        var hasher = self.build_hasher()
        hashable.__hash__(hasher)
        return hasher.finish()


@doc_hidden
@deprecated(use=DefaultHasher)
comptime default_hasher = DefaultHasher
"""Alias for `DefaultHasher`."""


@doc_hidden
@deprecated(use=DefaultComptimeHasher)
comptime default_comp_time_hasher = DefaultComptimeHasher
"""Alias for `DefaultComptimeHasher`."""


trait Hasher:
    """A trait for types that can incrementally compute hash values.

    The `Hasher` trait defines the interface for hash algorithms that can process
    data in chunks and produce a final hash value.

    Implementers must provide methods to initialize the hasher, update it with
    data, and finalize the hash computation.
    """

    def _update_with_simd(mut self, value: SIMD[_, _]):
        ...

    def update(mut self, value: ImmSpan[Byte, _]):
        """Updates the hash with a value.

        Args:
            value: The value to incorporate into the hash.
        """
        ...

    def finish(self) -> UInt64:
        """Finalize the hash computation and return the hash value.

        Returns:
            The computed hash value as a 64-bit unsigned integer.
        """
        ...

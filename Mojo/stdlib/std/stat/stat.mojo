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
"""Provides constants and functions for interpreting file mode bits.

This module defines file type constants and functions for testing file modes,
similar to Python's `stat` module. It includes bit masks for identifying different
file types (regular files, directories, symbolic links, devices, etc.) and
convenience functions for mode testing.
"""

comptime S_IFMT = 0o0170000
"""Bits that determine the file type."""

comptime S_IFDIR = 0o040000
"""Bits that determine the directory."""

comptime S_IFCHR = 0o020000
"""Bits that determine the char device."""

comptime S_IFBLK = 0o060000
"""Bits that determine the block device."""

comptime S_IFREG = 0o0100000
"""Bits that determine the regular file."""

comptime S_IFIFO = 0o010000
"""Bits that determine the fifo."""

comptime S_IFLNK = 0o0120000
"""Bits that determine the symlink."""

comptime S_IFSOCK = 0o0140000
"""Bits that determine the socket."""


def S_ISLNK[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a symlink.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a symlink and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFLNK


def S_ISREG[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a regular file.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a regular file and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFREG


def S_ISDIR[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a directory.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a directory and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFDIR


def S_ISCHR[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a character device.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a character device and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFCHR


def S_ISBLK[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a block device.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a block device and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFBLK


def S_ISFIFO[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a fifo.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a fifo and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFIFO


def S_ISSOCK[T: Intable](mode: T) -> Bool:
    """
    Returns True if the mode is a socket.

    Parameters:
      T: A type conforming to Intable.

    Args:
      mode: The file mode.

    Returns:
      True if the mode is a socket and False otherwise.
    """
    return (Int(mode) & S_IFMT) == S_IFSOCK

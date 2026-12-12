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

"""Host-memory introspection that respects this process's cgroup limit."""

from __future__ import annotations

import os
from typing import NamedTuple

import psutil

# cgroup v1 reports "unlimited" as a near-2**63 sentinel rather than "max".
_NO_CGROUP_LIMIT = 1 << 62


class _CgroupMemory(NamedTuple):
    """Memory controller file paths and ``memory.stat`` keys for one cgroup."""

    limit: str
    usage: str
    stat: str
    cache_key: str
    shmem_key: str
    # ``memory.use_hierarchy`` of a v1 ancestor of this process's cgroup,
    # whose limit binds the process only when the file does not read 0.
    use_hierarchy: str | None = None


def _v2(directory: str) -> _CgroupMemory:
    return _CgroupMemory(
        limit=f"{directory}/memory.max",
        usage=f"{directory}/memory.current",
        stat=f"{directory}/memory.stat",
        cache_key="file",
        shmem_key="shmem",
    )


def _v1(directory: str, *, ancestor: bool = False) -> _CgroupMemory:
    return _CgroupMemory(
        limit=f"{directory}/memory.limit_in_bytes",
        usage=f"{directory}/memory.usage_in_bytes",
        stat=f"{directory}/memory.stat",
        cache_key="total_cache",
        shmem_key="total_shmem",
        use_hierarchy=f"{directory}/memory.use_hierarchy" if ancestor else None,
    )


def _levels_below(mount_root: str, relative: str) -> list[str]:
    """Returns one directory per level of ``relative`` below ``mount_root``.

    A limit on an ancestor binds the process just as its own cgroup's does:
    Slurm caps the job cgroup while the task runs several levels below it,
    and systemd's ``MemoryMax=`` sits on a slice above the unit's scope.
    """
    levels = []
    directory = mount_root
    for segment in relative.split("/"):
        if not segment:
            continue
        directory = f"{directory}/{segment}"
        levels.append(directory)
    return levels


def _parse_cgroups(proc_self_cgroup: str) -> list[_CgroupMemory]:
    """Returns the memory cgroups bounding the described process.

    ``proc_self_cgroup`` holds ``/proc/self/cgroup`` contents. The result
    spans the mount roots, the process's own cgroup, and each level between
    them. Outside a container the cgroup mount isn't namespaced, so the root
    paths alone miss a unit-level limit such as systemd's ``MemoryMax=``.
    """
    cgroups = [_v2("/sys/fs/cgroup"), _v1("/sys/fs/cgroup/memory")]
    for entry in proc_self_cgroup.splitlines():
        fields = entry.strip().split(":", 2)
        if len(fields) != 3:
            continue
        hierarchy, controllers, relative = fields
        if hierarchy == "0":
            cgroups += map(_v2, _levels_below("/sys/fs/cgroup", relative))
        elif "memory" in controllers.split(","):
            levels = _levels_below("/sys/fs/cgroup/memory", relative)
            cgroups += [
                _v1(directory, ancestor=directory != levels[-1])
                for directory in levels
            ]
    return cgroups


def _cgroups() -> list[_CgroupMemory]:
    """Returns the memory cgroups bounding this process."""
    try:
        with open("/proc/self/cgroup") as cgroup_file:
            proc_self_cgroup = cgroup_file.read()
    except OSError:
        proc_self_cgroup = ""
    return _parse_cgroups(proc_self_cgroup)


def _read_int(path: str) -> int | None:
    try:
        with open(path) as value_file:
            raw = value_file.read().strip()
    except OSError:
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _read_stat(path: str, key: str) -> int | None:
    try:
        with open(path) as stat_file:
            for line in stat_file:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        return None
    return None


def _limit(cgroup: _CgroupMemory) -> int | None:
    # A v1 cgroup with use_hierarchy=0 doesn't charge its children, so its
    # limit doesn't bind a process below it.
    if (
        cgroup.use_hierarchy is not None
        and _read_int(cgroup.use_hierarchy) == 0
    ):
        return None
    limit = _read_int(cgroup.limit)
    if limit is None or not (0 < limit < _NO_CGROUP_LIMIT):
        return None
    return limit


def _headroom(cgroup: _CgroupMemory) -> int | None:
    """Returns what ``cgroup`` may still be charged, or ``None`` if unlimited.

    Reclaimable page cache (``file`` minus ``shmem``) is not counted as used,
    so a server that just read a large checkpoint isn't treated as full.
    """
    limit = _limit(cgroup)
    if limit is None:
        return None
    usage = _read_int(cgroup.usage)
    if usage is None:
        return None

    cache = _read_stat(cgroup.stat, cgroup.cache_key)
    shmem = _read_stat(cgroup.stat, cgroup.shmem_key)
    if cache is not None and shmem is not None:
        usage -= max(0, cache - shmem)

    # Usage can briefly exceed the limit during reclaim.
    return max(0, limit - usage)


def host_memory_limit() -> int | None:
    """Returns the host memory this process may use, or ``None`` if unknown.

    The smallest of every enclosing cgroup limit and physical RAM.
    """
    limits: list[int] = []
    for cgroup in _cgroups():
        limit = _limit(cgroup)
        if limit is not None:
            limits.append(limit)

    try:
        limits.append(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, ValueError):
        pass

    return min(limits) if limits else None


def available_host_memory() -> int | None:
    """Returns the host memory this process may still allocate, or ``None``.

    The smaller of free machine memory and cgroup headroom.
    """
    bounds: list[int] = []
    for cgroup in _cgroups():
        headroom = _headroom(cgroup)
        if headroom is not None:
            bounds.append(headroom)

    try:
        bounds.append(psutil.virtual_memory().available)
    except (OSError, RuntimeError):
        pass

    return min(bounds) if bounds else None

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

use super::*;

const PHYSICAL_8_GIB: &str = "MemTotal: 8388608 kB\n";
const V2_LIMIT: &str = "/sys/fs/cgroup/memory.max";
const V1_LIMIT: &str = "/sys/fs/cgroup/memory/memory.limit_in_bytes";

fn memory(files: &[(&str, &str)]) -> Option<u64> {
    memory_bytes(&|path| {
        files
            .iter()
            .find_map(|(candidate, contents)| (*candidate == path).then_some(*contents))
            .map(str::to_owned)
    })
}

fn common(meminfo: Option<&str>, v2: Option<&str>, v1: Option<&str>) -> Option<u64> {
    let mut files = vec![(SELF_CGROUP, "0::/\n")];
    if let Some(meminfo) = meminfo {
        files.push((MEMINFO, meminfo));
    }
    if let Some(v2) = v2 {
        files.push((V2_LIMIT, v2));
    }
    if let Some(v1) = v1 {
        files.push((V1_LIMIT, v1));
    }
    memory(&files)
}

#[test]
fn v1_v2_and_whitespace_limits_are_supported() {
    assert_eq!(
        common(Some(PHYSICAL_8_GIB), Some("2147483648\n"), None),
        Some(2 << 30)
    );
    assert_eq!(
        common(Some(PHYSICAL_8_GIB), None, Some(" \t3221225472\n")),
        Some(3 << 30)
    );
    assert_eq!(
        common(Some(PHYSICAL_8_GIB), Some("3221225472"), Some("2147483648")),
        Some(2 << 30)
    );
}

#[test]
fn unlimited_malformed_zero_and_sentinel_limits_are_ignored() {
    assert_eq!(
        common(Some(PHYSICAL_8_GIB), Some(" max \n"), None),
        Some(8 << 30)
    );
    assert_eq!(
        common(Some(PHYSICAL_8_GIB), Some("not-a-number"), Some("0")),
        Some(8 << 30)
    );
    assert_eq!(
        common(
            Some(PHYSICAL_8_GIB),
            Some("17179869184"),
            Some("9223372036854771712")
        ),
        Some(8 << 30)
    );
}

#[test]
fn finite_limit_without_meminfo_and_missing_probe_fallback_are_distinct() {
    assert_eq!(common(None, Some("536870912"), None), Some(512 << 20));
    assert_eq!(common(None, None, None), None);
    assert_eq!(common(None, None, Some("9223372036854771712")), None);
}

#[test]
fn alternate_v2_mount_is_used() {
    assert_eq!(
        memory(&[
            (MEMINFO, PHYSICAL_8_GIB),
            (SELF_CGROUP, "0::/workload\n"),
            (
                MOUNTINFO,
                "31 20 0:31 / /run/cgroups/unified rw - cgroup2 cgroup rw\n",
            ),
            ("/run/cgroups/unified/workload/memory.max", "1073741824"),
        ]),
        Some(1 << 30)
    );
}

#[test]
fn non_root_mount_root_is_translated_and_bounds_ancestor_walk() {
    assert_eq!(
        memory(&[
            (MEMINFO, PHYSICAL_8_GIB),
            (SELF_CGROUP, "0::/tenant/team/job\n"),
            (
                MOUNTINFO,
                "31 20 0:31 /tenant /alt/cgroup rw - cgroup2 cgroup rw\n",
            ),
            ("/alt/cgroup/team/job/memory.max", "max"),
            ("/alt/cgroup/team/memory.max", "2147483648"),
            ("/alt/cgroup/memory.max", "4294967296"),
            ("/alt/memory.max", "1"),
        ]),
        Some(2 << 30)
    );
}

#[test]
fn escaped_mountinfo_root_and_point_are_decoded() {
    assert_eq!(
        memory(&[
            (MEMINFO, PHYSICAL_8_GIB),
            (SELF_CGROUP, "0::/tenant one/job\n"),
            (
                MOUNTINFO,
                "31 20 0:31 /tenant\\040one /run/cgroup\\040two rw - cgroup2 cgroup rw\n",
            ),
            ("/run/cgroup two/job/memory.max", "1073741824"),
        ]),
        Some(1 << 30)
    );
}

#[test]
fn v1_memory_controller_is_found_in_a_controller_list() {
    assert_eq!(
        memory(&[
            (MEMINFO, PHYSICAL_8_GIB),
            (
                SELF_CGROUP,
                "7:cpu,cpuacct:/cpu\n5:cpu,memory,blkio:/slice/job\n",
            ),
            (
                MOUNTINFO,
                "40 20 0:40 /slice /run/cgroup/mixed rw - cgroup cgroup rw,cpu,memory,blkio\n",
            ),
            ("/run/cgroup/mixed/job/memory.limit_in_bytes", "1073741824",),
        ]),
        Some(1 << 30)
    );
}

#[test]
fn malformed_mountinfo_uses_the_common_path_fallback() {
    assert_eq!(
        memory(&[
            (MEMINFO, PHYSICAL_8_GIB),
            (SELF_CGROUP, "0::/workload\n"),
            (
                MOUNTINFO,
                "missing fields\n\
                 31 20 0:31 / /bad\\09x rw - cgroup2 cgroup rw\n\
                 32 20 0:32 / /bad\\777 rw - cgroup2 cgroup rw\n",
            ),
            ("/sys/fs/cgroup/workload/memory.max", "1073741824"),
        ]),
        Some(1 << 30)
    );
}

#[test]
fn membership_outside_mount_root_uses_the_common_path_fallback() {
    assert_eq!(
        memory(&[
            (MEMINFO, PHYSICAL_8_GIB),
            (SELF_CGROUP, "0::/other/job\n"),
            (
                MOUNTINFO,
                "31 20 0:31 /tenant /alt/cgroup rw - cgroup2 cgroup rw\n",
            ),
            ("/sys/fs/cgroup/other/job/memory.max", "1073741824"),
        ]),
        Some(1 << 30)
    );
}

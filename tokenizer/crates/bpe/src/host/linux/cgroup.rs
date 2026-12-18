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

use std::path::{Component, Path, PathBuf};

const MEMINFO: &str = "/proc/meminfo";
const SELF_CGROUP: &str = "/proc/self/cgroup";
const MOUNTINFO: &str = "/proc/self/mountinfo";
const CGROUP_V2_ROOT: &str = "/sys/fs/cgroup";
const CGROUP_V1_MEMORY_ROOT: &str = "/sys/fs/cgroup/memory";

// Cgroup v1 represents "unlimited" with LONG_MAX rounded down to a page.
// Anything this large is not a useful process budget on a shipping host.
const CGROUP_UNLIMITED_MIN: u64 = 1 << 60;

#[derive(Clone, Copy)]
enum Hierarchy {
    V1Memory,
    V2,
}

struct CgroupMount {
    root: PathBuf,
    point: PathBuf,
}

pub(super) fn memory_bytes(read: &impl Fn(&str) -> Option<String>) -> Option<u64> {
    let physical = read(MEMINFO).as_deref().and_then(parse_mem_total);
    let membership = read(SELF_CGROUP);
    let mountinfo = read(MOUNTINFO);
    let v2 = hierarchy_memory_limit(
        read,
        membership.as_deref(),
        mountinfo.as_deref(),
        Hierarchy::V2,
        physical,
    );
    let v1 = hierarchy_memory_limit(
        read,
        membership.as_deref(),
        mountinfo.as_deref(),
        Hierarchy::V1Memory,
        physical,
    );
    [physical, v2, v1].into_iter().flatten().min()
}

fn hierarchy_memory_limit(
    read: &impl Fn(&str) -> Option<String>,
    memberships: Option<&str>,
    mountinfo: Option<&str>,
    hierarchy: Hierarchy,
    physical: Option<u64>,
) -> Option<u64> {
    let membership = memberships
        .and_then(|raw| cgroup_membership(raw, hierarchy))
        .unwrap_or("/");
    let fallback = match hierarchy {
        Hierarchy::V1Memory => CgroupMount {
            root: PathBuf::from("/"),
            point: PathBuf::from(CGROUP_V1_MEMORY_ROOT),
        },
        Hierarchy::V2 => CgroupMount {
            root: PathBuf::from("/"),
            point: PathBuf::from(CGROUP_V2_ROOT),
        },
    };
    let mount = mountinfo
        .and_then(|raw| find_mount(raw, membership, hierarchy))
        .unwrap_or(fallback);
    walk_limits(read, &mount, membership, hierarchy, physical)
}

fn find_mount(raw: &str, membership: &str, hierarchy: Hierarchy) -> Option<CgroupMount> {
    raw.lines()
        .filter_map(|line| parse_mount(line, hierarchy))
        .filter(|mount| translate_membership(mount, membership).is_some())
        .max_by_key(|mount| mount.root.components().count())
}

fn parse_mount(line: &str, hierarchy: Hierarchy) -> Option<CgroupMount> {
    let fields: Vec<&str> = line.split_ascii_whitespace().collect();
    let separator = fields.iter().position(|field| *field == "-")?;
    if separator < 6 || separator + 3 >= fields.len() {
        return None;
    }
    let filesystem = fields[separator + 1];
    let super_options = fields[separator + 3];
    let matches = match hierarchy {
        Hierarchy::V2 => filesystem == "cgroup2",
        Hierarchy::V1Memory => {
            filesystem == "cgroup"
                && super_options
                    .split(',')
                    .any(|controller| controller == "memory")
        }
    };
    if !matches {
        return None;
    }
    Some(CgroupMount {
        root: decode_mount_path(fields[3])?,
        point: decode_mount_path(fields[4])?,
    })
}

fn decode_mount_path(raw: &str) -> Option<PathBuf> {
    let raw = raw.as_bytes();
    let mut decoded = Vec::with_capacity(raw.len());
    let mut index = 0;
    while index < raw.len() {
        if raw[index] != b'\\' {
            decoded.push(raw[index]);
            index += 1;
            continue;
        }
        let digits = raw.get(index + 1..index + 4)?;
        if !digits.iter().all(|digit| (b'0'..=b'7').contains(digit)) {
            return None;
        }
        let value = u16::from(digits[0] - b'0') * 64
            + u16::from(digits[1] - b'0') * 8
            + u16::from(digits[2] - b'0');
        decoded.push(u8::try_from(value).ok()?);
        index += 4;
    }
    let path = PathBuf::from(String::from_utf8(decoded).ok()?);
    valid_absolute_path(&path).then_some(path)
}

fn valid_absolute_path(path: &Path) -> bool {
    path.is_absolute()
        && path
            .components()
            .all(|component| matches!(component, Component::RootDir | Component::Normal(_)))
}

fn cgroup_membership(raw: &str, hierarchy: Hierarchy) -> Option<&str> {
    raw.lines().find_map(|line| {
        let mut fields = line.splitn(3, ':');
        let _hierarchy_id = fields.next()?;
        let controllers = fields.next()?;
        let path = fields.next()?;
        let matches = match hierarchy {
            Hierarchy::V2 => controllers.is_empty(),
            Hierarchy::V1Memory => controllers
                .split(',')
                .any(|controller| controller == "memory"),
        };
        (matches && valid_absolute_path(Path::new(path))).then_some(path)
    })
}

fn translate_membership(mount: &CgroupMount, membership: &str) -> Option<PathBuf> {
    let relative = Path::new(membership).strip_prefix(&mount.root).ok()?;
    let mut translated = mount.point.clone();
    translated.push(relative);
    Some(translated)
}

fn walk_limits(
    read: &impl Fn(&str) -> Option<String>,
    mount: &CgroupMount,
    membership: &str,
    hierarchy: Hierarchy,
    physical: Option<u64>,
) -> Option<u64> {
    let file = match hierarchy {
        Hierarchy::V1Memory => "memory.limit_in_bytes",
        Hierarchy::V2 => "memory.max",
    };
    let mut current = translate_membership(mount, membership)?;
    let mut effective = None;
    loop {
        let path = current.join(file);
        if let Some(limit) = path
            .to_str()
            .and_then(read)
            .as_deref()
            .and_then(|raw| parse_cgroup_limit(raw, physical))
        {
            effective = Some(effective.map_or(limit, |current: u64| current.min(limit)));
        }
        if current == mount.point {
            break;
        }
        if !current.pop() || !current.starts_with(&mount.point) {
            return None;
        }
    }
    effective
}

fn parse_mem_total(raw: &str) -> Option<u64> {
    let line = raw.lines().find(|line| line.starts_with("MemTotal:"))?;
    let kibibytes = line
        .strip_prefix("MemTotal:")?
        .split_whitespace()
        .next()?
        .parse::<u64>()
        .ok()?;
    kibibytes.checked_mul(1024)
}

fn parse_cgroup_limit(raw: &str, physical: Option<u64>) -> Option<u64> {
    let raw = raw.trim();
    if raw == "max" {
        return None;
    }
    let limit = raw.parse::<u64>().ok()?;
    if limit == 0
        || limit >= CGROUP_UNLIMITED_MIN
        || physical.is_some_and(|physical| limit > physical)
    {
        return None;
    }
    Some(limit)
}

#[cfg(test)]
mod tests;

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

use super::OsProbe;

mod cgroup;

pub(super) fn probe_os() -> OsProbe {
    probe_os_with(|path| std::fs::read_to_string(path).ok())
}

fn probe_os_with(read: impl Fn(&str) -> Option<String>) -> OsProbe {
    let mut probe = OsProbe {
        memory: cgroup::memory_bytes(&read),
        ..OsProbe::default()
    };
    // cpu0's cache directory names the levels it sits under, each with the
    // list of CPUs sharing it.
    for index in 0..8 {
        let dir = format!("/sys/devices/system/cpu/cpu0/cache/index{index}");
        let Some(level) = read_usize(&read, &format!("{dir}/level")) else {
            break;
        };
        let kind = read(&format!("{dir}/type")).unwrap_or_default();
        let kind = kind.trim();
        let size = read_size(&read, &format!("{dir}/size"));
        if probe.line.is_none() {
            probe.line = read_usize(&read, &format!("{dir}/coherency_line_size"));
        }
        if level == 1 && kind == "Data" {
            probe.l1d = size;
        }
        if level == 2 {
            let shared = read_cpu_count(&read, &format!("{dir}/shared_cpu_list")).max(1);
            probe.l2_per_core = size.map(|bytes| bytes / shared);
        }
    }
    probe
}

fn read_usize(read: &impl Fn(&str) -> Option<String>, path: &str) -> Option<usize> {
    read(path)?.trim().parse().ok()
}

/// A sysfs cache size, written with a `K`/`M` suffix.
fn read_size(read: &impl Fn(&str) -> Option<String>, path: &str) -> Option<usize> {
    let raw = read(path)?;
    let raw = raw.trim();
    let (digits, scale) = match raw.as_bytes().last()? {
        b'K' => (&raw[..raw.len() - 1], 1 << 10),
        b'M' => (&raw[..raw.len() - 1], 1 << 20),
        _ => (raw, 1),
    };
    digits.parse::<usize>().ok()?.checked_mul(scale)
}

/// `shared_cpu_list` is a comma-separated list of ids and `a-b` ranges.
fn read_cpu_count(read: &impl Fn(&str) -> Option<String>, path: &str) -> usize {
    let Some(raw) = read(path) else {
        return 1;
    };
    raw.trim()
        .split(',')
        .filter(|part| !part.is_empty())
        .map(|part| match part.split_once('-') {
            Some((lo, hi)) => match (lo.trim().parse::<usize>(), hi.trim().parse::<usize>()) {
                (Ok(lo), Ok(hi)) if hi >= lo => hi - lo + 1,
                _ => 1,
            },
            None => 1,
        })
        .sum()
}

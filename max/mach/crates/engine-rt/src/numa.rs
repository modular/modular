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
//! Places host memory on the NUMA nodes of the PCI devices that read it.
//!
//! Without a policy the kernel puts each page on the node of the CPU that
//! faults it in, and with the default `vm.zone_reclaim_mode=0` it takes free
//! memory on another node before it evicts local page cache. A bound policy
//! keeps the pages on the chosen nodes and evicts their page cache instead.
//! Set it while page-locked memory is allocated: the driver allocates every
//! page during the call, and locked pages do not migrate.

use std::{fmt, path::Path};

/// Where the kernel lists every PCI device under its address.
const SYSFS_PCI_DEVICES: &str = "/sys/bus/pci/devices";

/// Where the kernel lists each NUMA node's memory counters.
const SYSFS_NODES: &str = "/sys/devices/system/node";

/// The fraction of a node's memory a placement leaves free for other
/// allocations on that node.
const RESERVE_DIVISOR: u64 = 64;

/// Why a placement step does nothing off Linux.
const NEEDS_LINUX: &str = "NUMA placement needs Linux";

/// The most NUMA nodes a Linux kernel supports.
const MAX_NODES: usize = 1024;

const WORD_BITS: usize = u64::BITS as usize;

/// A set of NUMA nodes, in the layout the kernel's memory policy calls take.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub struct NodeMask([u64; MAX_NODES / WORD_BITS]);

impl NodeMask {
    /// Adds `node`; `false` when it is past the kernel's limit.
    pub fn insert(&mut self, node: u32) -> bool {
        let Some(bit) = usize::try_from(node).ok().filter(|&bit| bit < MAX_NODES) else {
            return false;
        };
        self.0[bit / WORD_BITS] |= 1 << (bit % WORD_BITS);
        true
    }

    /// The nodes in ascending order.
    pub fn nodes(&self) -> impl Iterator<Item = u32> + '_ {
        (0..MAX_NODES)
            .filter(|&bit| self.0[bit / WORD_BITS] & (1 << (bit % WORD_BITS)) != 0)
            .filter_map(|bit| u32::try_from(bit).ok())
    }
}

impl fmt::Debug for NodeMask {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.nodes()).finish()
    }
}

/// How a large host allocation is placed across NUMA nodes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Every page on this node.
    Bind(u32),
    /// Pages spread evenly over these nodes.
    Interleave(NodeMask),
}

/// Chooses a placement for `bytes` read by devices on `nodes`: one node
/// binds there, several interleave over them. An interleaved page goes to
/// another node when its own is full, so only a bound placement needs room.
///
/// The room check reads the node once, so processes that allocate on it at
/// the same time must fit there together; sizing the nodes for that is the
/// deployment's job.
///
/// # Errors
/// Why no placement fits: no node was given, or the one node's `usable`
/// failed or cannot hold `bytes`. A bound allocation that does not fit is an
/// OOM kill where one without a policy spills to another node.
pub fn placement_for(
    nodes: &NodeMask,
    bytes: u64,
    usable: impl Fn(u32) -> Result<u64, String>,
) -> Result<Placement, String> {
    let mut each = nodes.nodes();
    match (each.next(), each.next()) {
        (None, _) => Err("no NUMA node was given".into()),
        (Some(node), None) => {
            let usable = usable(node)?;
            if usable < bytes {
                return Err(format!("node {node} has {usable} usable bytes for {bytes}"));
            }
            Ok(Placement::Bind(node))
        }
        _ => Ok(Placement::Interleave(*nodes)),
    }
}

/// Chooses a placement for `bytes` read by the devices whose PCI bus ids
/// `bus_ids` lists, in device order, on the NUMA nodes they sit on
/// ([`placement_for`]). A `None` is a device whose backend reports no bus id.
///
/// # Errors
/// Why no placement fits: a device's bus id or node cannot be read, or
/// [`placement_for`] refuses the nodes. One unreadable device leaves no
/// placement, since its reads would cross the socket boundary unseen.
pub fn placement_for_pci_devices(
    bus_ids: impl IntoIterator<Item = Option<String>>,
    bytes: u64,
) -> Result<Placement, String> {
    let nodes = nodes_of_pci_devices(bus_ids, node_of_pci_device)?;
    placement_for(&nodes, bytes, usable_bytes)
}

fn nodes_of_pci_devices(
    bus_ids: impl IntoIterator<Item = Option<String>>,
    node_of: impl Fn(&str) -> Result<u32, String>,
) -> Result<NodeMask, String> {
    let mut nodes = NodeMask::default();
    for (index, bus_id) in bus_ids.into_iter().enumerate() {
        let bus_id =
            bus_id.ok_or_else(|| format!("device {index}'s backend reports no PCI bus id"))?;
        let address = sysfs_pci_address(&bus_id)
            .ok_or_else(|| format!("device {index}'s PCI bus id {bus_id:?} is malformed"))?;
        let node = node_of(&address).map_err(|err| format!("device {index}: {err}"))?;
        if !nodes.insert(node) {
            return Err(format!(
                "device {index}'s NUMA node {node} is past the kernel's limit"
            ));
        }
    }
    Ok(nodes)
}

/// The kernel's spelling of the PCI address in `bus_id`, `0000:1b:00.0`, which
/// names its sysfs entry. A backend may report a wider domain or uppercase hex.
#[must_use]
pub fn sysfs_pci_address(bus_id: &str) -> Option<String> {
    let hex = |text: &str, max: u32| {
        (!text.is_empty() && text.bytes().all(|b| b.is_ascii_hexdigit()))
            .then(|| u32::from_str_radix(text, 16).ok())
            .flatten()
            .filter(|&value| value <= max)
    };
    let (domain, rest) = bus_id.trim().split_once(':')?;
    let (bus, rest) = rest.split_once(':')?;
    let (device, function) = rest.split_once('.')?;
    Some(format!(
        "{:04x}:{:02x}:{:02x}.{:x}",
        hex(domain, u32::MAX)?,
        hex(bus, 0xff)?,
        hex(device, 0x1f)?,
        hex(function, 0x7)?
    ))
}

/// The NUMA node the kernel reports for the PCI device at `address`.
///
/// # Errors
/// Off Linux; when the device's sysfs entry is unreadable or malformed; or
/// when the kernel reports no node for it (`-1`).
pub fn node_of_pci_device(address: &str) -> Result<u32, String> {
    if cfg!(not(target_os = "linux")) {
        return Err(NEEDS_LINUX.into());
    }
    node_of_pci_device_under(Path::new(SYSFS_PCI_DEVICES), address)
}

fn node_of_pci_device_under(devices: &Path, address: &str) -> Result<u32, String> {
    let path = devices.join(address).join("numa_node");
    let contents =
        std::fs::read_to_string(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    let value = contents.trim();
    match value.parse::<i64>() {
        Ok(-1) => Err(format!("the kernel reports no NUMA node for {address}")),
        Ok(node) => u32::try_from(node)
            .map_err(|_| format!("{} reads {value:?}, not a node", path.display())),
        Err(_) => Err(format!("{} reads {value:?}, not a node", path.display())),
    }
}

/// The bytes `node` can give an allocation without an OOM: its free memory
/// plus its file cache and reclaimable slab, which the kernel evicts for a
/// bound allocation, less the reserve.
///
/// # Errors
/// Off Linux, or when the node's `meminfo` is unreadable or lacks a counter.
pub fn usable_bytes(node: u32) -> Result<u64, String> {
    if cfg!(not(target_os = "linux")) {
        return Err(NEEDS_LINUX.into());
    }
    let path = Path::new(SYSFS_NODES).join(format!("node{node}/meminfo"));
    let meminfo =
        std::fs::read_to_string(&path).map_err(|err| format!("{}: {err}", path.display()))?;
    usable_bytes_in(&meminfo).map_err(|err| format!("{}: {err}", path.display()))
}

fn usable_bytes_in(meminfo: &str) -> Result<u64, String> {
    let field = |key: &str| {
        meminfo.lines().find_map(|line| {
            let (name, value) = line.split_once(':')?;
            (name.split_whitespace().last()? == key)
                .then(|| value.split_whitespace().next()?.parse::<u64>().ok())
                .flatten()
                .and_then(|kib| kib.checked_mul(1024))
        })
    };
    let required = |key: &str| field(key).ok_or_else(|| format!("no {key} counter"));
    let available = required("MemFree")?
        + required("Active(file)")?
        + required("Inactive(file)")?
        + field("SReclaimable").unwrap_or(0);
    Ok(available.saturating_sub(required("MemTotal")? / RESERVE_DIVISOR))
}

/// Runs `f` with `placement` as the calling thread's memory policy, so the
/// pages `f` allocates follow it, and then restores the thread's previous
/// policy.
///
/// # Errors
/// The kernel refused the policy, for example on a node it does not have;
/// `f` did not run.
pub fn with_thread_policy<T>(placement: &Placement, f: impl FnOnce() -> T) -> Result<T, String> {
    let _policy = ThreadPolicyGuard::set(placement)?;
    Ok(f())
}

/// What [`allocate_placed`] allocated, and under which policy.
#[derive(Debug)]
pub struct Placed<T> {
    pub value: T,
    /// The placement the pages follow, or why they follow the thread's
    /// existing policy instead.
    pub placement: Result<Placement, String>,
}

/// Runs `allocate` under `placement` ([`with_thread_policy`]) and, when no
/// placement applies, under the thread's existing policy. No placement
/// applies when `placement` is an error, the kernel refuses it, or `allocate`
/// fails under it; `allocate` then runs again unplaced, so it must release
/// whatever a failed attempt allocated. The caller logs the outcome once.
///
/// Every byte the placement's room check counted must be allocated in this
/// one call, so the check covers every page the policy places.
///
/// # Errors
/// `allocate` failed under the thread's existing policy.
pub fn allocate_placed<T>(
    placement: Result<Placement, String>,
    mut allocate: impl FnMut() -> Result<T, String>,
) -> Result<Placed<T>, String> {
    let reason = match placement {
        Ok(placement) => match with_thread_policy(&placement, &mut allocate) {
            Ok(Ok(value)) => {
                return Ok(Placed {
                    value,
                    placement: Ok(placement),
                });
            }
            Ok(Err(err)) => format!("allocating under {placement:?}: {err}"),
            Err(err) => format!("applying {placement:?}: {err}"),
        },
        Err(reason) => reason,
    };
    Ok(Placed {
        value: allocate()?,
        placement: Err(reason),
    })
}

/// A memory policy on the calling thread, which restores the thread's
/// previous policy on drop, or the default policy when the previous one no
/// longer applies.
///
/// The policy covers the pages the thread allocates while it is set.
struct ThreadPolicyGuard {
    #[cfg(target_os = "linux")]
    previous: linux::Policy,
}

impl ThreadPolicyGuard {
    /// Applies `placement` to the calling thread.
    fn set(placement: &Placement) -> Result<Self, String> {
        #[cfg(target_os = "linux")]
        {
            let (mode, mask) = match placement {
                Placement::Bind(node) => {
                    let mut mask = NodeMask::default();
                    mask.insert(*node);
                    (libc::MPOL_BIND, mask)
                }
                Placement::Interleave(nodes) => (libc::MPOL_INTERLEAVE, *nodes),
            };
            let previous = linux::Policy::current()?;
            linux::set_mempolicy(mode, Some(&mask))?;
            Ok(Self { previous })
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = placement;
            Err(NEEDS_LINUX.into())
        }
    }
}

impl Drop for ThreadPolicyGuard {
    fn drop(&mut self) {
        #[cfg(target_os = "linux")]
        if let Err(err) = self.previous.restore() {
            tracing::error!(%err, "restoring the thread's memory policy failed; resetting it to the default");
            // The default takes no nodes, so a change to the nodes the thread
            // may use cannot refuse it.
            if let Err(err) = linux::set_mempolicy(libc::MPOL_DEFAULT, None) {
                tracing::error!(%err, "resetting the thread's memory policy failed");
            }
        }
    }
}

#[cfg(target_os = "linux")]
mod linux {
    //! `set_mempolicy(2)` and `get_mempolicy(2)` through raw syscalls, which
    //! need no libnuma.

    use super::{MAX_NODES, NodeMask};

    /// The `maxnode` argument for a [`NodeMask`]: the kernel reads one bit
    /// fewer than it says.
    const MASK_ARG: libc::c_ulong = MAX_NODES as libc::c_ulong + 1;

    /// A thread memory policy as `get_mempolicy` reports it.
    #[derive(Debug, PartialEq, Eq)]
    pub(super) struct Policy {
        mode: i32,
        mask: NodeMask,
    }

    impl Policy {
        pub(super) fn current() -> Result<Self, String> {
            let mut mode: libc::c_int = 0;
            let mut mask = NodeMask::default();
            // SAFETY: `mode` and `mask` are writable and `mask` holds
            // `MAX_NODES` bits; no address is passed, so this reads the
            // thread's own policy.
            let status = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    &raw mut mode,
                    mask.0.as_mut_ptr(),
                    MASK_ARG,
                    std::ptr::null_mut::<libc::c_void>(),
                    libc::c_ulong::from(0_u32),
                )
            };
            if status != 0 {
                return Err(format!(
                    "get_mempolicy: {}",
                    std::io::Error::last_os_error()
                ));
            }
            Ok(Self { mode, mask })
        }

        pub(super) fn restore(&self) -> Result<(), String> {
            set_mempolicy(
                self.mode,
                (self.mode != libc::MPOL_DEFAULT).then_some(&self.mask),
            )
        }
    }

    /// Sets the calling thread's policy; no mask for `MPOL_DEFAULT`.
    pub(super) fn set_mempolicy(mode: i32, mask: Option<&NodeMask>) -> Result<(), String> {
        let (pointer, bits) = match mask {
            Some(mask) => (mask.0.as_ptr(), MASK_ARG),
            None => (std::ptr::null(), 0),
        };
        // SAFETY: `pointer` is null with no bits, or a mask the kernel reads
        // `bits - 1` bits of, which outlives the call.
        let status = unsafe { libc::syscall(libc::SYS_set_mempolicy, mode, pointer, bits) };
        if status != 0 {
            return Err(format!(
                "set_mempolicy: {}",
                std::io::Error::last_os_error()
            ));
        }
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::{
            super::{Placement, allocate_placed, with_thread_policy},
            MASK_ARG, NodeMask, Policy,
        };

        const MPOL_F_MEMS_ALLOWED: libc::c_ulong = 4;

        /// The first node the thread may allocate on; `None` where a sandbox
        /// refuses the memory policy calls, as Docker's default seccomp
        /// profile does.
        fn first_allowed_node() -> Option<u32> {
            let mut allowed = NodeMask::default();
            // SAFETY: `allowed` is writable and holds `MAX_NODES` bits; no
            // mode or address is passed.
            let status = unsafe {
                libc::syscall(
                    libc::SYS_get_mempolicy,
                    std::ptr::null_mut::<libc::c_int>(),
                    allowed.0.as_mut_ptr(),
                    MASK_ARG,
                    std::ptr::null_mut::<libc::c_void>(),
                    MPOL_F_MEMS_ALLOWED,
                )
            };
            if status != 0 {
                let err = std::io::Error::last_os_error();
                assert!(
                    matches!(err.raw_os_error(), Some(libc::EPERM | libc::ENOSYS)),
                    "get_mempolicy: {err}"
                );
                return None;
            }
            allowed.nodes().next()
        }

        #[test]
        fn a_thread_policy_binds_the_thread_and_then_restores_it() {
            let Some(node) = first_allowed_node() else {
                return;
            };
            let before = Policy::current().expect("get_mempolicy");
            let during = with_thread_policy(&Placement::Bind(node), Policy::current)
                .expect("bind to an allowed node")
                .expect("get_mempolicy");
            let mut bound = NodeMask::default();
            bound.insert(node);
            assert_eq!(
                during,
                Policy {
                    mode: libc::MPOL_BIND,
                    mask: bound
                }
            );
            assert_eq!(Policy::current().expect("get_mempolicy"), before);
        }

        #[test]
        fn an_allocation_that_fails_under_the_placement_retries_unplaced() {
            let Some(node) = first_allowed_node() else {
                return;
            };
            let before = Policy::current().expect("get_mempolicy");
            let mut policies = Vec::new();
            let placed = allocate_placed(Ok(Placement::Bind(node)), || {
                policies.push(Policy::current().expect("get_mempolicy"));
                if policies.len() == 1 {
                    Err("out of pinned memory".to_owned())
                } else {
                    Ok(policies.len())
                }
            })
            .expect("the unplaced retry");
            assert_eq!(placed.value, 2);
            assert_eq!(
                placed.placement,
                Err(format!(
                    "allocating under Bind({node}): out of pinned memory"
                ))
            );
            assert_eq!(policies[0].mode, libc::MPOL_BIND, "the first try is bound");
            assert_eq!(policies[1], before, "the retry runs under the old policy");
        }

        #[test]
        fn an_allocation_under_the_placement_reports_it() {
            let Some(node) = first_allowed_node() else {
                return;
            };
            let placed =
                allocate_placed(Ok(Placement::Bind(node)), || Ok(())).expect("bound allocation");
            assert_eq!(placed.placement, Ok(Placement::Bind(node)));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::{
        MAX_NODES, NodeMask, Placement, allocate_placed, node_of_pci_device_under,
        nodes_of_pci_devices, placement_for, placement_for_pci_devices, sysfs_pci_address,
        usable_bytes_in,
    };

    const GIB: u64 = 1 << 30;

    fn nodes(ids: &[u32]) -> NodeMask {
        let mut mask = NodeMask::default();
        for &id in ids {
            assert!(mask.insert(id), "{id}");
        }
        mask
    }

    #[test]
    fn a_node_mask_lists_its_nodes_in_order_and_refuses_past_the_limit() {
        let mut mask = nodes(&[65, 1, 0, 1]);
        assert_eq!(mask.0[..2], [0b11, 0b10], "bit n of word n / 64 is node n");
        assert_eq!(mask.nodes().collect::<Vec<_>>(), [0, 1, 65]);
        assert_eq!(format!("{mask:?}"), "{0, 1, 65}");
        let last = u32::try_from(MAX_NODES - 1).expect("fits");
        assert!(mask.insert(last));
        assert!(!mask.insert(last + 1));
        assert_eq!(NodeMask::default().nodes().next(), None);
    }

    #[test]
    fn one_node_with_room_binds_there() {
        let placement = placement_for(&nodes(&[1]), 203 * GIB, |_| Ok(560 * GIB));
        assert_eq!(placement, Ok(Placement::Bind(1)));
    }

    #[test]
    fn spanning_nodes_interleave_whatever_room_they_have() {
        let placement = placement_for(&nodes(&[0, 1]), 200 * GIB, |_| {
            Err("an interleaved placement reads no counters".into())
        });
        assert_eq!(placement, Ok(Placement::Interleave(nodes(&[0, 1]))));
    }

    #[test]
    fn a_node_without_room_falls_back() {
        let bound = placement_for(&nodes(&[0]), 203 * GIB, |_| Ok(150 * GIB));
        assert!(matches!(bound, Err(reason) if reason.contains("node 0")));
    }

    #[test]
    fn unknown_nodes_or_unreadable_counters_fall_back() {
        assert!(placement_for(&NodeMask::default(), GIB, |_| Ok(GIB)).is_err());
        assert_eq!(
            placement_for(&nodes(&[0]), GIB, |_| Err("no MemFree counter".into())),
            Err("no MemFree counter".into())
        );
    }

    #[test]
    fn devices_map_to_the_set_of_nodes_they_sit_on() {
        let node_of = |address: &str| match address {
            "0000:1b:00.0" | "0000:2a:00.0" => Ok(0),
            "0000:9b:00.0" => Ok(1),
            other => Err(format!("no sysfs entry for {other}")),
        };
        let ids = |raw: &[&str]| {
            raw.iter()
                .map(|id| Some((*id).to_owned()))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            nodes_of_pci_devices(ids(&["0000:1B:00.0", "00000000:2a:00.0"]), node_of),
            Ok(nodes(&[0]))
        );
        assert_eq!(
            nodes_of_pci_devices(ids(&["0000:1b:00.0", "0000:9b:00.0"]), node_of),
            Ok(nodes(&[0, 1]))
        );
    }

    #[test]
    fn one_unreadable_device_leaves_no_nodes() {
        let node_of = |address: &str| match address {
            "0000:1b:00.0" => Ok(0),
            "0000:2a:00.0" => Ok(u32::MAX),
            other => Err(format!("no sysfs entry for {other}")),
        };
        let reason = |bus_ids: Vec<Option<&str>>| {
            nodes_of_pci_devices(bus_ids.into_iter().map(|id| id.map(str::to_owned)), node_of)
                .unwrap_err()
        };
        assert_eq!(
            reason(vec![Some("0000:1b:00.0"), None]),
            "device 1's backend reports no PCI bus id"
        );
        assert!(reason(vec![Some("0000:1b:00")]).contains("device 0's PCI bus id"));
        assert_eq!(
            reason(vec![Some("0000:1b:00.0"), Some("0000:3c:00.0")]),
            "device 1: no sysfs entry for 0000:3c:00.0"
        );
        assert!(reason(vec![Some("0000:2a:00.0")]).contains("past the kernel's limit"));
    }

    #[test]
    fn no_devices_place_nothing() {
        assert_eq!(
            placement_for_pci_devices(Vec::new(), GIB),
            Err("no NUMA node was given".into())
        );
    }

    #[cfg(not(target_os = "linux"))]
    #[test]
    fn off_linux_no_device_has_a_node() {
        assert!(
            placement_for_pci_devices([Some("0000:1b:00.0".to_owned())], GIB)
                .unwrap_err()
                .contains("needs Linux")
        );
    }

    #[test]
    fn no_placement_allocates_once_under_the_thread_policy() {
        let calls = Cell::new(0);
        let placed = allocate_placed(Err("node 0 has 1 usable bytes for 2".into()), || {
            calls.set(calls.get() + 1);
            Ok(7)
        })
        .expect("allocate");
        assert_eq!(placed.value, 7);
        assert_eq!(
            placed.placement,
            Err("node 0 has 1 usable bytes for 2".into())
        );
        assert_eq!(calls.get(), 1);
    }

    #[test]
    fn a_refused_policy_allocates_once_under_the_thread_policy() {
        // No host has the kernel's last node, so `set_mempolicy` refuses it
        // (and off Linux no policy applies), before `allocate` runs.
        let last = u32::try_from(MAX_NODES - 1).expect("fits");
        let calls = Cell::new(0);
        let placed = allocate_placed(Ok(Placement::Bind(last)), || {
            calls.set(calls.get() + 1);
            Ok(())
        })
        .expect("allocate");
        assert!(
            placed
                .placement
                .as_ref()
                .is_err_and(|reason| reason.starts_with("applying Bind(1023)")),
            "{:?}",
            placed.placement
        );
        assert_eq!(calls.get(), 1);
        assert_eq!(
            allocate_placed(Err("unplaced".into()), || Err::<(), _>("no memory".into()))
                .unwrap_err(),
            "no memory"
        );
    }

    #[test]
    fn a_wide_uppercase_bus_id_reads_as_the_kernel_names_it() {
        assert_eq!(
            sysfs_pci_address("00000000:1B:00.0").as_deref(),
            Some("0000:1b:00.0")
        );
        assert_eq!(
            sysfs_pci_address("0000:c4:1f.7\n").as_deref(),
            Some("0000:c4:1f.7")
        );
    }

    #[test]
    fn a_malformed_bus_id_is_refused() {
        for raw in [
            "",
            "0000:1b:00",
            "0000:1g:00.0",
            "0000:1b:20.0",
            "0000:1b:00.8",
            "+0:1b:00.0",
        ] {
            assert_eq!(sysfs_pci_address(raw), None, "{raw:?}");
        }
    }

    #[test]
    fn a_pci_devices_node_is_read_from_sysfs() {
        let root = std::env::temp_dir().join(format!("numa-{}", std::process::id()));
        for (address, value) in [
            ("0000:1b:00.0", "1\n"),
            ("0000:2a:00.0", "-1\n"),
            ("0000:3b:00.0", "one\n"),
        ] {
            std::fs::create_dir_all(root.join(address)).expect("mkdir");
            std::fs::write(root.join(address).join("numa_node"), value).expect("write");
        }
        assert_eq!(node_of_pci_device_under(&root, "0000:1b:00.0"), Ok(1));
        let error = |address| node_of_pci_device_under(&root, address).unwrap_err();
        assert!(error("0000:2a:00.0").contains("no NUMA node for 0000:2a:00.0"));
        assert!(error("0000:3b:00.0").contains("reads \"one\", not a node"));
        assert!(error("0000:3c:00.0").contains("0000:3c:00.0/numa_node"));
        std::fs::remove_dir_all(&root).expect("cleanup");
    }

    #[test]
    fn usable_bytes_count_free_file_cache_and_reclaimable_slab_less_the_reserve() {
        // Shmem is not reclaimable, so it stays out of the usable bytes.
        let meminfo = "\
Node 1 MemTotal:       1046536916 kB
Node 1 MemFree:        576212972 kB
Node 1 Active(file):     12000000 kB
Node 1 Inactive(file):   13177672 kB
Node 1 Shmem:          355469180 kB
Node 1 SReclaimable:      2097152 kB
";
        let total = 1_046_536_916 * 1024;
        let expected = (576_212_972 + 12_000_000 + 13_177_672 + 2_097_152) * 1024 - total / 64;
        assert_eq!(usable_bytes_in(meminfo), Ok(expected));
    }

    #[test]
    fn usable_bytes_need_free_memory_and_both_file_lists() {
        assert_eq!(
            usable_bytes_in("Node 0 MemTotal: 100 kB\nNode 0 MemFree: 50 kB\n"),
            Err("no Active(file) counter".into())
        );
    }
}

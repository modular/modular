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
//! Arena-first registration of the unified cache's leaf views on the shared
//! fabric (design 4.3, 8.3): the whole arena registers once per device before
//! anything else, so the overlapping leaf ranges are no-ops, and a leaf range
//! registered before the arena is rejected. Under MLRT's VMM arena each CUDA
//! allocation registers as its own region and reads are cut at both sides'
//! boundaries. Uses the `dkv-fabric` test fakes: no NIXL, no GPU.
#![cfg(feature = "nixl")]

use std::time::{Duration, Instant};

use dkv_fabric::{
    Topology, TransferStatus,
    testing::{self, FakeEvent},
};
use engine_disagg::{
    Desc, KvTransport, LeafLayout, NixlTransport, PeerSpec, ReadPart, handle::DeviceAgent,
};
use engine_kv::{UnifiedKvCache, pool::testing::TestSpec};

const BASES: [usize; 2] = [0x10_0000_0000, 0x20_0000_0000];

fn cache() -> UnifiedKvCache {
    let ts = TestSpec::new()
        .window("win", 32, 1)
        .full("kv", 2)
        .recurrent_pair("conv", 1, "state", 2)
        .max_batch(3);
    UnifiedKvCache::for_test(ts.spec(), ts.pool_bytes(40))
}

fn layout(single: bool) -> LeafLayout {
    LeafLayout::from_fabric(&cache().fabric_layout(), &BASES, 2, single)
}

/// The arena of each device is one CUDA allocation.
fn one_allocation(l: &LeafLayout) -> impl Fn(u32, usize) -> Result<(usize, usize), String> + '_ {
    move |device, _| {
        let arena = l.transfer.arenas[device as usize];
        Ok((arena.ptr, arena.len))
    }
}

/// Allocations of `granule` bytes back to back, as MLRT's VMM arena maps them.
fn granules(granule: usize) -> impl Fn(u32, usize) -> Result<(usize, usize), String> {
    move |_, a| Ok((a / granule * granule, granule))
}

fn registrations(agents: &testing::FakeAgents) -> Vec<(usize, usize, u64)> {
    agents
        .events()
        .into_iter()
        .filter_map(|e| match e {
            FakeEvent::Register {
                addr,
                len,
                device_id,
                ..
            } => Some((addr, len, device_id)),
            _ => None,
        })
        .collect()
}

#[test]
fn the_arena_registers_first_and_leaf_ranges_are_no_ops() {
    let l = layout(true);
    let (fabric, agents) = testing::fabric(&[0, 1], Topology::PerDevice, Some("UCX")).unwrap();
    let transport =
        NixlTransport::with_address_range(fabric.clone(), &l.transfer, &one_allocation(&l))
            .expect("registers");
    let arena_len = l.transfer.arenas[0].len;
    assert_eq!(
        registrations(&agents),
        vec![(BASES[0], arena_len, 0), (BASES[1], arena_len, 1)],
        "exactly the whole arena of each device: the leaf units were no-ops"
    );
    assert!(
        transport
            .local_agents()
            .iter()
            .all(|a| a.region_starts.is_empty())
    );
    // A later registration of any leaf unit (dKV's connectors do exactly this)
    // adds nothing.
    for g in &l.transfer.groups {
        for (d, &base) in g.bases.iter().enumerate() {
            fabric
                .ensure_vram_registered(u32::try_from(d).unwrap(), base, g.tensor_bytes)
                .unwrap();
        }
    }
    assert_eq!(registrations(&agents).len(), 2);
    assert_eq!(l.transfer.groups.len(), 4);
}

#[test]
fn a_leaf_range_registered_before_the_arena_is_rejected() {
    let l = layout(true);
    let (fabric, _agents) = testing::fabric(&[0, 1], Topology::PerDevice, Some("UCX")).unwrap();
    // Every paged leaf's unit spans the whole test arena, so register a range
    // strictly inside it, as a leaf view of a larger arena would be.
    let arena = l.transfer.arenas[0];
    fabric
        .ensure_vram_registered(0, arena.ptr + 4096, 4096)
        .unwrap();
    let err = NixlTransport::with_address_range(fabric, &l.transfer, &one_allocation(&l))
        .err()
        .expect("the arena overlaps a registered range without covering it");
    assert!(err.contains("registering KV on device 0"), "{err}");
}

/// The VMM arena: one region per allocation, listed in the handle, and a read
/// cut wherever either side's region begins.
#[test]
fn a_vmm_arena_registers_each_allocation_and_reads_are_cut_at_both_sides() {
    let l = layout(false);
    let arena_len = l.transfer.arenas[0].len;
    let granule = 4096;
    assert!(
        arena_len > 2 * granule,
        "the test arena spans several granules"
    );
    let (fabric, agents) = testing::fabric(&[0, 1], Topology::PerDevice, Some("UCX")).unwrap();
    let transport =
        NixlTransport::with_address_range(fabric.clone(), &l.transfer, &granules(granule))
            .expect("registers");
    let regs = registrations(&agents);
    let mut at = BASES[0];
    for &(addr, len, device) in regs.iter().filter(|r| r.2 == 0) {
        assert_eq!((addr, device), (at, 0), "contiguous, in order");
        assert_eq!(
            addr / granule,
            (addr + len - 1) / granule,
            "inside one granule"
        );
        at += len;
    }
    assert_eq!(at, BASES[0] + arena_len, "the whole arena");
    let local = transport.local_agents();
    let expected: Vec<u64> = (1..arena_len.div_ceil(granule))
        .map(|i| (BASES[0] + i * granule) as u64)
        .collect();
    assert_eq!(local[0].region_starts, expected);

    // An exporter whose regions begin 0x100 off this engine's.
    let exporter: Vec<DeviceAgent> = (0..2)
        .map(|d| {
            let name = format!("exporter-{d}");
            DeviceAgent {
                metadata: testing::metadata(&name),
                name,
                device_id: d,
                region_starts: vec![0x9000_0000 + 0x100],
            }
        })
        .collect();
    let peer = transport
        .attach(&PeerSpec {
            instance: b"exporter",
            devices: &exporter,
        })
        .unwrap();
    let id = transport
        .post_read(
            peer,
            vec![ReadPart {
                local_device: 0,
                remote_device: 0,
                descs: vec![Desc {
                    local: BASES[0] + granule - 0x80,
                    remote: 0x9000_0000 - 0x80,
                    len: 0x400,
                }],
            }],
            vec![b"n".to_vec()],
            Instant::now() + Duration::from_hours(1),
        )
        .unwrap();
    // The device's worker posts on its own thread.
    let deadline = Instant::now() + Duration::from_secs(5);
    let posted = loop {
        let found = agents.events().into_iter().find_map(|e| match e {
            FakeEvent::Post { local, remote, .. } => Some((local, remote)),
            _ => None,
        });
        if let Some(found) = found {
            break found;
        }
        assert!(Instant::now() < deadline, "the worker never posted");
        std::thread::sleep(Duration::from_millis(1));
    };
    let l0 = BASES[0] + granule - 0x80;
    assert_eq!(
        posted.0,
        vec![(l0, 0x80, 0), (l0 + 0x80, 0x100, 0), (l0 + 0x180, 0x280, 0)]
    );
    assert_eq!(
        posted.1,
        vec![
            (0x9000_0000 - 0x80, 0x80, 0),
            (0x9000_0000, 0x100, 0),
            (0x9000_0100, 0x280, 0)
        ]
    );
    agents.settle_post(0, TransferStatus::Completed);
    transport.forget(id);
}

/// dKV registers the arena whole; over the VMM arena a GPU-to-GPU read of it
/// would move wrong bytes, so the transport refuses and names the remedy.
#[test]
fn a_vmm_arena_dkv_registered_whole_is_refused() {
    let l = layout(false);
    let (fabric, _agents) = testing::fabric(&[0, 1], Topology::PerDevice, Some("UCX")).unwrap();
    let arena = l.transfer.arenas[0];
    fabric
        .ensure_vram_registered(0, arena.ptr, arena.len)
        .unwrap();
    let err = NixlTransport::with_address_range(fabric, &l.transfer, &granules(4096))
        .err()
        .expect("refused");
    assert!(
        err.contains("MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_VMM=0"),
        "{err}"
    );
}

#[test]
fn a_tensor_outside_its_arena_is_refused() {
    let mut l = layout(true);
    l.transfer.groups[0].bases[1] += 1 << 40;
    let (fabric, _agents) = testing::fabric(&[0, 1], Topology::PerDevice, Some("UCX")).unwrap();
    let err = NixlTransport::with_address_range(fabric, &l.transfer, &granules(1 << 20))
        .err()
        .expect("refused");
    assert!(err.contains("not inside the arena"), "{err}");
}

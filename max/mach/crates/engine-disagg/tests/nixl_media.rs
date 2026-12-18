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
//! The NIXL transport reading an encoder's rows: host memory on either side,
//! landings registered after the agents' metadata went out, reads with no
//! notification, and waiting on a read instead of polling it.
#![cfg(feature = "nixl")]

use std::{
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use dkv_fabric::{
    DRAM_DEVICE_ID, MemoryType, Topology, TransferStatus,
    testing::{self, FakeAgents, FakeEvent},
};
use engine_disagg::{
    Desc, KvTransport, LocalRegion, MemKind, NixlTransport, PeerId, PeerSpec, ReadMemory,
    ReadOptions, ReadPart, TrafficClass, TransferId, TransferState, handle::DeviceAgent,
};

const GRANULE: usize = 0x1000;

/// An importer over two fake devices, ordinals 2 and 4, whose CUDA
/// allocations are `GRANULE` bytes back to back, attached to a one-device
/// encoder.
fn importer() -> (NixlTransport, FakeAgents, PeerId) {
    let (fabric, agents) =
        testing::fabric(&[2, 4], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
    let transport = NixlTransport::importer_with_address_range(
        fabric,
        Arc::new(|_, addr| Ok((addr / GRANULE * GRANULE, GRANULE))),
    )
    .unwrap();
    let encoder = [DeviceAgent {
        metadata: testing::metadata("encoder"),
        name: "encoder".to_owned(),
        device_id: 0,
        region_starts: Vec::new(),
    }];
    let peer = transport
        .attach_as(
            &PeerSpec {
                instance: b"encoder-1",
                devices: &encoder,
            },
            TrafficClass::Media,
        )
        .unwrap();
    (transport, agents, peer)
}

fn far_future() -> Instant {
    Instant::now() + Duration::from_secs(30)
}

fn read(
    transport: &NixlTransport,
    peer: PeerId,
    local_device: usize,
    desc: Desc,
    memory: ReadMemory,
    notification: &[u8],
) -> TransferId {
    transport
        .post_read_as(
            peer,
            vec![ReadPart {
                local_device,
                remote_device: 0,
                descs: vec![desc],
            }],
            vec![notification.to_vec()],
            far_future(),
            ReadOptions {
                memory,
                class: TrafficClass::Media,
            },
        )
        .unwrap()
}

fn posts(agents: &FakeAgents) -> Vec<FakeEvent> {
    agents
        .events()
        .into_iter()
        .filter(|e| matches!(e, FakeEvent::Post { .. }))
        .collect()
}

fn eventually_posted(agents: &FakeAgents, n: usize) -> Vec<FakeEvent> {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let found = posts(agents);
        if found.len() >= n {
            return found;
        }
        assert!(Instant::now() < deadline, "timed out waiting for a post");
        std::thread::sleep(Duration::from_millis(1));
    }
}

#[test]
fn an_expired_worker_read_is_known_to_be_unposted() {
    let (transport, agents, peer) = importer();
    let id = transport
        .post_read_as(
            peer,
            vec![ReadPart {
                local_device: 0,
                remote_device: 0,
                descs: vec![Desc {
                    local: 0x1000,
                    remote: 0x2000,
                    len: 8,
                }],
            }],
            vec![Vec::new()],
            Instant::now().checked_sub(Duration::from_secs(1)).unwrap(),
            ReadOptions {
                memory: ReadMemory {
                    local: MemKind::Dram,
                    remote: MemKind::Dram,
                },
                class: TrafficClass::Media,
            },
        )
        .unwrap();
    assert!(matches!(
        transport.wait(id, far_future()),
        TransferState::Failed(_)
    ));
    assert!(transport.cancel_unposted(id));
    assert!(
        !agents
            .events()
            .iter()
            .any(|e| matches!(e, FakeEvent::Post { .. }))
    );
}

#[test]
fn an_importer_comes_up_with_no_kv_and_registers_nothing() {
    let (transport, agents, _) = importer();
    assert_eq!(transport.local_agents().len(), 2);
    assert!(
        transport
            .local_agents()
            .iter()
            .all(|agent| agent.region_starts.is_empty())
    );
    assert!(
        !agents
            .events()
            .iter()
            .any(|e| matches!(e, FakeEvent::Register { .. }))
    );
}

#[test]
fn a_host_to_host_read_posts_dram_on_both_sides_without_a_notification() {
    let (transport, agents, peer) = importer();
    transport
        .register_local(LocalRegion {
            addr: 0x9000,
            len: 0x2000,
            mem: MemKind::Dram,
            device: 1,
        })
        .unwrap();
    let id = read(
        &transport,
        peer,
        1,
        Desc {
            local: 0x9000,
            remote: 0x7_0000,
            len: 0x1800,
        },
        ReadMemory {
            local: MemKind::Dram,
            remote: MemKind::Dram,
        },
        b"",
    );
    let posted = eventually_posted(&agents, 1);
    let FakeEvent::Post {
        local_mem,
        local,
        remote_mem,
        remote,
        ..
    } = &posted[0]
    else {
        unreachable!()
    };
    assert_eq!(
        (*local_mem, *remote_mem),
        (MemoryType::Dram, MemoryType::Dram)
    );
    // Host memory is never cut at a VRAM allocation boundary.
    assert_eq!(local.len(), 1);
    assert_eq!(remote, &vec![(0x7_0000, 0x1800, DRAM_DEVICE_ID)]);
    assert!(
        !agents
            .events()
            .iter()
            .any(|e| matches!(e, FakeEvent::PostNotification { .. })),
        "an empty notification sends none"
    );
    agents.settle(TransferStatus::Completed);
    assert_eq!(transport.wait(id, far_future()), TransferState::Done);
}

#[test]
fn a_device_landing_registers_per_allocation_and_its_reads_are_cut_there() {
    let (transport, agents, peer) = importer();
    // Two granules: two local registrations on ordinal 4, a cut at 0x3000.
    transport
        .register_local(LocalRegion {
            addr: 0x2000,
            len: 2 * GRANULE,
            mem: MemKind::Vram,
            device: 1,
        })
        .unwrap();
    let registered: Vec<_> = agents
        .events()
        .into_iter()
        .filter_map(|e| match e {
            FakeEvent::Register {
                addr,
                len,
                mem: MemoryType::Vram,
                device_id: 4,
                ..
            } => Some((addr, len)),
            _ => None,
        })
        .collect();
    assert_eq!(registered, vec![(0x2000, GRANULE), (0x3000, GRANULE)]);
    let id = read(
        &transport,
        peer,
        1,
        Desc {
            local: 0x2800,
            remote: 0x5_0000,
            len: GRANULE,
        },
        ReadMemory {
            local: MemKind::Vram,
            remote: MemKind::Dram,
        },
        b"mach-epd/1 read 1 0",
    );
    let posted = eventually_posted(&agents, 1);
    let FakeEvent::Post {
        local_mem,
        local,
        remote_mem,
        remote,
        ..
    } = &posted[0]
    else {
        unreachable!()
    };
    assert_eq!(
        (*local_mem, *remote_mem),
        (MemoryType::Vram, MemoryType::Dram)
    );
    assert_eq!(local, &vec![(0x2800, 0x800, 4), (0x3000, 0x800, 4)]);
    assert_eq!(
        remote,
        &vec![
            (0x5_0000, 0x800, DRAM_DEVICE_ID),
            (0x5_0800, 0x800, DRAM_DEVICE_ID)
        ]
    );
    assert!(agents.events().iter().any(|e| matches!(
        e,
        FakeEvent::PostNotification { message, .. } if message == b"mach-epd/1 read 1 0"
    )));
    agents.settle(TransferStatus::Completed);
    assert_eq!(transport.wait(id, far_future()), TransferState::Done);
}

#[test]
fn a_device_read_from_device_memory_names_the_peers_ordinal() {
    let (transport, agents, peer) = importer();
    read(
        &transport,
        peer,
        0,
        Desc {
            local: 0x1_0000,
            remote: 0x6_0000,
            len: 64,
        },
        ReadMemory::default(),
        b"",
    );
    let posted = eventually_posted(&agents, 1);
    let FakeEvent::Post {
        local_mem,
        remote_mem,
        remote,
        ..
    } = &posted[0]
    else {
        unreachable!()
    };
    assert_eq!(
        (*local_mem, *remote_mem),
        (MemoryType::Vram, MemoryType::Vram)
    );
    assert_eq!(remote, &vec![(0x6_0000, 64, 0)]);
}

#[test]
fn a_wait_wakes_when_a_read_fails_or_is_cancelled_and_times_out_otherwise() {
    let (transport, agents, peer) = importer();
    let desc = Desc {
        local: 0x1_0000,
        remote: 0x6_0000,
        len: 64,
    };
    let failed = read(&transport, peer, 0, desc, ReadMemory::default(), b"");
    eventually_posted(&agents, 1);
    let soon = Instant::now() + Duration::from_millis(5);
    assert_eq!(transport.wait(failed, soon), TransferState::Pending);
    std::thread::scope(|scope| {
        let (started, start) = std::sync::mpsc::channel();
        let (done, result) = std::sync::mpsc::channel();
        let transport = &transport;
        scope.spawn(move || {
            started.send(()).unwrap();
            let _ = done.send(transport.wait(failed, far_future()));
        });
        start.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(result.recv_timeout(Duration::from_millis(50)).is_err());
        agents.settle(TransferStatus::Failed);
        assert!(matches!(
            result.recv_timeout(Duration::from_secs(1)).unwrap(),
            TransferState::Failed(_)
        ));
    });

    // A read the worker holds back is cancelled in its queue.
    let gate = agents.hold_next_post(&transport.local_agents()[0].name);
    let held = read(&transport, peer, 0, desc, ReadMemory::default(), b"");
    assert!(gate.wait_entered(Duration::from_secs(5)));
    let queued = read(&transport, peer, 0, desc, ReadMemory::default(), b"");
    std::thread::scope(|scope| {
        let (started, start) = std::sync::mpsc::channel();
        let (done, result) = std::sync::mpsc::channel();
        let transport = &transport;
        scope.spawn(move || {
            started.send(()).unwrap();
            let _ = done.send(transport.wait(queued, far_future()));
        });
        start.recv_timeout(Duration::from_secs(1)).unwrap();
        assert!(result.recv_timeout(Duration::from_millis(50)).is_err());
        transport.cancel(queued);
        assert!(matches!(
            result.recv_timeout(Duration::from_secs(1)).unwrap(),
            TransferState::Failed(_)
        ));
    });
    drop(gate);
    eventually_posted(&agents, 2);
    agents.settle(TransferStatus::Completed);
    assert_eq!(transport.wait(held, far_future()), TransferState::Done);
}

mod importer {
    use engine_disagg::{
        landing::{Arena, CHUNK},
        media_import::{
            Encoder, Fallback, ImportConfig, Importer, Landed, ReadRequest, RemoteRows,
        },
    };

    use super::*;

    /// An importer over a fake fabric whose posts a background thread settles
    /// as completed until `stop`, and the encoder it reads from.
    fn setup() -> (Arc<Importer>, FakeAgents, Encoder, Arc<AtomicBool>) {
        setup_with(|transport| transport)
    }

    fn setup_with(
        tune: impl FnOnce(NixlTransport) -> NixlTransport,
    ) -> (Arc<Importer>, FakeAgents, Encoder, Arc<AtomicBool>) {
        let (fabric, agents) =
            testing::fabric(&[0], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
        let transport = tune(
            NixlTransport::importer_with_address_range(
                fabric,
                Arc::new(|_, addr| Ok((addr, usize::MAX - addr))),
            )
            .unwrap(),
        );
        let stop = Arc::new(AtomicBool::new(false));
        let (settler, done) = (agents.clone(), Arc::clone(&stop));
        std::thread::spawn(move || {
            while !done.load(Ordering::Relaxed) {
                settler.settle(TransferStatus::Completed);
                std::thread::sleep(Duration::from_micros(200));
            }
        });
        let importer = Importer::new(
            Arc::new(transport),
            Arena::unregistered(2 * CHUNK).unwrap(),
            ImportConfig::default(),
        )
        .unwrap();
        let encoder = Encoder {
            instance: b"encoder-1".to_vec(),
            agent: DeviceAgent {
                metadata: testing::metadata("encoder"),
                name: "encoder".to_owned(),
                device_id: 0,
                region_starts: Vec::new(),
            },
        };
        (importer, agents, encoder, stop)
    }

    const ROWS: RemoteRows = RemoteRows {
        addr: 0x7_0000,
        mem: MemKind::Dram,
    };

    fn read(importer: &Importer, encoder: &Encoder) -> Result<Landed, Fallback> {
        let now = Instant::now();
        importer.read(ReadRequest {
            encoder,
            rows: ROWS,
            len: CHUNK,
            notification: None,
            until: now + Duration::from_secs(5),
            landing_by: now + Duration::from_secs(5),
        })
    }

    #[test]
    fn the_host_landing_registers_at_construction_and_reads_land_in_it() {
        let (importer, agents, encoder, stop) = setup();
        assert!(agents.events().iter().any(|e| matches!(
            e,
            FakeEvent::Register {
                mem: MemoryType::Dram,
                len,
                ..
            } if *len == 2 * CHUNK
        )));
        assert!(!importer.ready(&encoder, ROWS));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !importer.is_ready(&encoder.instance) {
            assert!(Instant::now() < deadline, "the encoder never warmed");
            std::thread::sleep(Duration::from_millis(1));
        }
        let landed = read(&importer, &encoder).unwrap();
        assert!(matches!(landed, Landed::Host(_)));
        drop(landed);
        assert_eq!(importer.host_in_use(), 0);
        stop.store(true, Ordering::Relaxed);
    }

    /// A post NIXL refuses ends the read failed, and a failed read keeps its
    /// landing reserved: the importer cannot tell this single-rail refusal
    /// from a failure the NIC may still be writing through.
    #[test]
    fn a_failed_post_keeps_its_landing() {
        let (importer, agents, encoder, stop) = setup();
        assert!(!importer.ready(&encoder, ROWS));
        let deadline = Instant::now() + Duration::from_secs(5);
        while !importer.is_ready(&encoder.instance) {
            assert!(Instant::now() < deadline, "the encoder never warmed");
            std::thread::sleep(Duration::from_millis(1));
        }
        let agent = importer_agent(&agents);
        agents.fail_next_post(&agent);
        assert_eq!(read(&importer, &encoder).unwrap_err(), Fallback::Failed);
        assert_eq!(importer.host_in_use(), CHUNK);
        assert_eq!(importer.stats().kept_failed, 1);
        // The arena's other chunk still takes a read.
        assert!(read(&importer, &encoder).is_ok());
        stop.store(true, Ordering::Relaxed);
    }

    /// A ready encoder whose attachment the transport aged out is not loaded
    /// again on the request path, where a first contact can stall for a
    /// minute; the read falls back and the next `ready` warms it again.
    #[test]
    fn a_read_never_pays_a_first_contact() {
        let (importer, agents, encoder, stop) = setup_with(|t| t.with_idle_peer_cap(0));
        let warmed = |importer: &Importer| {
            let deadline = Instant::now() + Duration::from_secs(5);
            while !importer.is_ready(&encoder.instance) {
                assert!(Instant::now() < deadline, "the encoder never warmed");
                std::thread::sleep(Duration::from_millis(1));
            }
        };
        assert!(!importer.ready(&encoder, ROWS));
        warmed(&importer);
        let posts = |agents: &FakeAgents| {
            agents
                .events()
                .iter()
                .filter(|e| matches!(e, FakeEvent::Post { .. }))
                .count()
        };
        let before = posts(&agents);
        let gate = agents.hold_next_load("encoder");
        let began = Instant::now();
        assert_eq!(read(&importer, &encoder).unwrap_err(), Fallback::NotReady);
        assert!(began.elapsed() < Duration::from_secs(1));
        assert!(!gate.wait_entered(Duration::from_millis(50)));
        drop(gate);
        assert_eq!(posts(&agents), before);
        assert_eq!(importer.host_in_use(), 0);
        assert!(!importer.is_ready(&encoder.instance));
        assert!(!importer.ready(&encoder, ROWS));
        warmed(&importer);
        stop.store(true, Ordering::Relaxed);
    }

    fn importer_agent(agents: &FakeAgents) -> String {
        agents
            .events()
            .into_iter()
            .find_map(|e| match e {
                FakeEvent::Register { agent, .. } => Some(agent),
                _ => None,
            })
            .unwrap()
    }
}

/// A first contact that stalls in its load must not hold the peer table: the
/// engine loop detaches, revives and notifies other peers through it.
#[test]
fn an_attach_stalled_in_its_load_blocks_no_other_peer() {
    let (transport, agents, held) = importer();
    let transport = Arc::new(transport);
    // `warm` was attached and let go, so it waits on the idle list.
    let warm = [DeviceAgent {
        metadata: testing::metadata("warm"),
        name: "warm".to_owned(),
        device_id: 0,
        region_starts: Vec::new(),
    }];
    let warm_spec = PeerSpec {
        instance: b"warm",
        devices: &warm,
    };
    let warm_peer = transport.attach(&warm_spec).unwrap();
    transport.detach(warm_peer);

    let gate = agents.hold_next_load("stalled");
    let stalling = {
        let transport = Arc::clone(&transport);
        std::thread::spawn(move || {
            let stalled = [DeviceAgent {
                metadata: testing::metadata("stalled"),
                name: "stalled".to_owned(),
                device_id: 0,
                region_starts: Vec::new(),
            }];
            transport
                .attach(&PeerSpec {
                    instance: b"stalled",
                    devices: &stalled,
                })
                .unwrap()
        })
    };
    assert!(gate.wait_entered(Duration::from_secs(5)));
    let (done, finished) = std::sync::mpsc::channel();
    {
        let transport = Arc::clone(&transport);
        std::thread::spawn(move || {
            let warm = [DeviceAgent {
                metadata: testing::metadata("warm"),
                name: "warm".to_owned(),
                device_id: 0,
                region_starts: Vec::new(),
            }];
            let revived = transport
                .attach(&PeerSpec {
                    instance: b"warm",
                    devices: &warm,
                })
                .unwrap();
            transport.notify(held, b"still here").unwrap();
            transport.detach(revived);
            transport.detach(held);
            let _ = done.send(());
        });
    }
    finished
        .recv_timeout(Duration::from_secs(5))
        .expect("another peer's attach, notify or detach waited on a stalled load");
    drop(gate);
    let stalled = stalling.join().unwrap();
    transport.detach(stalled);
}

/// KV and media reads share one transport's workers; a media read's host
/// memory and empty notification change nothing about a KV read's cuts or
/// its notification.
#[test]
#[allow(clippy::too_many_lines)] // one scenario, kept in sequence
fn kv_and_media_reads_on_one_transport_keep_their_own_cuts_and_notices() {
    use engine_disagg::{GroupTransferLayout, TransferLayout, nixl::AddressRange};

    let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
    let granules: AddressRange = Arc::new(|_, addr| Ok((addr / GRANULE * GRANULE, GRANULE)));
    let transport = NixlTransport::with_address_lookup(
        fabric,
        &TransferLayout {
            arenas: Vec::new(),
            groups: vec![GroupTransferLayout {
                page_bytes: 0x100,
                data_bytes: 0x100,
                tensor_bytes: 2 * GRANULE,
                bases: vec![0x1000],
            }],
        },
        granules,
    )
    .unwrap();
    assert_eq!(transport.local_agents()[0].region_starts, vec![0x2000]);
    transport
        .register_local(LocalRegion {
            addr: 0x10_0000,
            len: 2 * GRANULE,
            mem: MemKind::Vram,
            device: 0,
        })
        .unwrap();
    let exporter = [DeviceAgent {
        metadata: testing::metadata("exporter"),
        name: "exporter".to_owned(),
        device_id: 3,
        region_starts: Vec::new(),
    }];
    let peer = transport
        .attach(&PeerSpec {
            instance: b"exporter",
            devices: &exporter,
        })
        .unwrap();
    let kv = transport
        .post_read(
            peer,
            vec![ReadPart {
                local_device: 0,
                remote_device: 0,
                descs: vec![Desc {
                    local: 0x1f00,
                    remote: 0x8000,
                    len: 0x200,
                }],
            }],
            vec![b"mach-di/1 read 7 0".to_vec()],
            far_future(),
        )
        .unwrap();
    let media = read(
        &transport,
        peer,
        0,
        Desc {
            local: 0x10_0f00,
            remote: 0x5_0000,
            len: 0x200,
        },
        ReadMemory {
            local: MemKind::Vram,
            remote: MemKind::Dram,
        },
        b"",
    );
    let posted = eventually_posted(&agents, 2);
    let locals: Vec<_> = posted
        .iter()
        .map(|e| match e {
            FakeEvent::Post {
                local,
                remote_mem,
                remote,
                ..
            } => (local.clone(), *remote_mem, remote.clone()),
            _ => unreachable!(),
        })
        .collect();
    // The KV read is cut at the KV region start and reads the exporter's VRAM.
    assert!(locals.contains(&(
        vec![(0x1f00, 0x100, 0), (0x2000, 0x100, 0)],
        MemoryType::Vram,
        vec![(0x8000, 0x100, 3), (0x8100, 0x100, 3)],
    )));
    // The media read is cut at the landing's allocation boundary only.
    assert!(locals.contains(&(
        vec![(0x10_0f00, 0x100, 0), (0x10_1000, 0x100, 0)],
        MemoryType::Dram,
        vec![
            (0x5_0000, 0x100, DRAM_DEVICE_ID),
            (0x5_0100, 0x100, DRAM_DEVICE_ID)
        ],
    )));
    let notices: Vec<_> = agents
        .events()
        .into_iter()
        .filter_map(|e| match e {
            FakeEvent::PostNotification { message, .. } => Some(message),
            _ => None,
        })
        .collect();
    assert_eq!(notices, vec![b"mach-di/1 read 7 0".to_vec()]);
    agents.settle(TransferStatus::Completed);
    assert_eq!(transport.wait(kv, far_future()), TransferState::Done);
    assert_eq!(transport.wait(media, far_future()), TransferState::Done);
}

/// A transport built with a borrowed lookup has none for landings, so a
/// VRAM landing is refused rather than looked up through CUDA.
#[test]
fn a_transport_with_a_borrowed_lookup_refuses_a_device_landing() {
    use engine_disagg::{GroupTransferLayout, TransferLayout};

    let (fabric, _) = testing::fabric(&[0], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
    let transport = NixlTransport::with_address_range(
        fabric,
        &TransferLayout {
            arenas: Vec::new(),
            groups: vec![GroupTransferLayout {
                page_bytes: 0x100,
                data_bytes: 0x100,
                tensor_bytes: GRANULE,
                bases: vec![0x1000],
            }],
        },
        &|_, addr| Ok((addr, GRANULE)),
    )
    .unwrap();
    let err = transport
        .register_local(LocalRegion {
            addr: 0x10_0000,
            len: GRANULE,
            mem: MemKind::Vram,
            device: 0,
        })
        .unwrap_err();
    assert!(err.contains("with_address_lookup"), "{err}");
}

/// Evicting an idle peer releases its holds, which waits on the fabric's
/// remote registry while a load stalls there; the detach that evicts must
/// still return at once.
#[test]
fn a_detach_that_evicts_returns_while_a_load_is_stalled() {
    let (transport, agents, held) = importer();
    let transport = Arc::new(transport.with_idle_peer_cap(0));
    let gate = agents.hold_next_load("stalled");
    let stalling = {
        let transport = Arc::clone(&transport);
        std::thread::spawn(move || {
            let stalled = [DeviceAgent {
                metadata: testing::metadata("stalled"),
                name: "stalled".to_owned(),
                device_id: 0,
                region_starts: Vec::new(),
            }];
            transport
                .attach(&PeerSpec {
                    instance: b"stalled",
                    devices: &stalled,
                })
                .unwrap()
        })
    };
    assert!(gate.wait_entered(Duration::from_secs(5)));
    let (done, finished) = std::sync::mpsc::channel();
    {
        let transport = Arc::clone(&transport);
        std::thread::spawn(move || {
            // The last hold on `held`, past a cap of 0: it is evicted.
            transport.detach(held);
            let _ = done.send(());
        });
    }
    finished
        .recv_timeout(Duration::from_secs(5))
        .expect("a detach that evicts waited on a stalled load");
    drop(gate);
    let stalled = stalling.join().unwrap();
    transport.detach(stalled);
}

#[test]
fn concurrent_attaches_share_one_peer_and_keep_both_holds() {
    let (transport, agents, held) = importer();
    let transport = Arc::new(transport.with_idle_peer_cap(0));
    let gate = agents.hold_next_load("duplicate");
    let (done, result) = std::sync::mpsc::channel();
    let attach = |done: std::sync::mpsc::Sender<PeerId>| {
        let transport = Arc::clone(&transport);
        std::thread::spawn(move || {
            let devices = [DeviceAgent {
                metadata: testing::metadata("duplicate"),
                name: "duplicate".to_owned(),
                device_id: 0,
                region_starts: Vec::new(),
            }];
            let peer = transport
                .attach(&PeerSpec {
                    instance: b"duplicate",
                    devices: &devices,
                })
                .unwrap();
            done.send(peer).unwrap();
        })
    };
    let first = attach(done.clone());
    assert!(gate.wait_entered(Duration::from_secs(5)));
    let second = attach(done);
    assert!(result.recv_timeout(Duration::from_millis(50)).is_err());
    drop(gate);
    let a = result.recv_timeout(Duration::from_secs(5)).unwrap();
    let b = result.recv_timeout(Duration::from_secs(5)).unwrap();
    first.join().unwrap();
    second.join().unwrap();
    assert_eq!(a, b);
    transport.detach(a);
    let id = read(
        &transport,
        b,
        0,
        Desc {
            local: 0x1000,
            remote: 0x2000,
            len: 8,
        },
        ReadMemory::default(),
        b"",
    );
    eventually_posted(&agents, 1);
    agents.settle(TransferStatus::Completed);
    assert_eq!(transport.wait(id, far_future()), TransferState::Done);
    transport.detach(b);
    transport.detach(held);
}

#[test]
fn an_exporter_registers_its_regions_for_peers_before_its_metadata() {
    let (fabric, agents) = testing::fabric(&[0], Topology::Single, Some("LIBFABRIC")).unwrap();
    let host = vec![0u8; 3 * GRANULE];
    let host_addr = host.as_ptr() as usize;
    let vram = 0x10_0000;
    let transport = NixlTransport::over_regions_with_address_range(
        Arc::clone(&fabric),
        &[
            LocalRegion {
                addr: host_addr,
                len: host.len(),
                mem: MemKind::Dram,
                device: 0,
            },
            LocalRegion {
                addr: vram,
                len: 2 * GRANULE,
                mem: MemKind::Vram,
                device: 0,
            },
        ],
        Arc::new(|_, addr| Ok((addr / GRANULE * GRANULE, GRANULE))),
    )
    .unwrap();
    assert!(fabric.is_dram_registered(host_addr, host.len()));
    let registered: Vec<(usize, usize, MemoryType)> = agents
        .events()
        .into_iter()
        .filter_map(|event| match event {
            FakeEvent::Register { addr, len, mem, .. } => Some((addr, len, mem)),
            _ => None,
        })
        .collect();
    assert!(registered.contains(&(host_addr, host.len(), MemoryType::Dram)));
    // One region per CUDA allocation, and the handle names where they start.
    assert!(registered.contains(&(vram, GRANULE, MemoryType::Vram)));
    assert!(registered.contains(&(vram + GRANULE, GRANULE, MemoryType::Vram)));
    let agents = transport.local_agents();
    assert_eq!(agents.len(), 1);
    assert_eq!(agents[0].region_starts, vec![(vram + GRANULE) as u64]);
    assert_eq!(transport.backend(), "LIBFABRIC");

    let (bare, _) = testing::fabric(&[0], Topology::Single, None).unwrap();
    assert!(NixlTransport::over_regions(bare, &[]).is_err());
}

/// A pipeline's stage 0 reads encoder rows through an importer on the fabric
/// its export connector built. Its NIXL notifications are the connector's to
/// drain: the importer's attaches, reads and detaches take none of them.
#[test]
fn an_importer_on_an_exporters_fabric_leaves_it_its_notifications() {
    use engine_disagg::{GroupTransferLayout, TransferLayout, nixl::AddressRange};

    let (fabric, agents) = testing::fabric(&[0], Topology::PerDevice, Some("LIBFABRIC")).unwrap();
    let granules: AddressRange = Arc::new(|_, addr| Ok((addr / GRANULE * GRANULE, GRANULE)));
    let exporter = NixlTransport::with_address_lookup(
        Arc::clone(&fabric),
        &TransferLayout {
            arenas: Vec::new(),
            groups: vec![GroupTransferLayout {
                page_bytes: 0x100,
                data_bytes: 0x100,
                tensor_bytes: 2 * GRANULE,
                bases: vec![0x1000],
            }],
        },
        Arc::clone(&granules),
    )
    .unwrap();
    let agent = exporter.local_agents()[0].name.clone();
    agents.deliver(&agent, "decoder", b"mach-di/1 read 7 0");

    let importer = NixlTransport::importer_with_address_range(fabric, granules).unwrap();
    importer
        .register_local(LocalRegion {
            addr: 0x9000,
            len: 0x2000,
            mem: MemKind::Dram,
            device: 0,
        })
        .unwrap();
    let encoder = [DeviceAgent {
        metadata: testing::metadata("encoder"),
        name: "encoder".to_owned(),
        device_id: 0,
        region_starts: Vec::new(),
    }];
    let peer = importer
        .attach_as(
            &PeerSpec {
                instance: b"encoder-1",
                devices: &encoder,
            },
            TrafficClass::Media,
        )
        .unwrap();
    let id = read(
        &importer,
        peer,
        0,
        Desc {
            local: 0x9000,
            remote: 0x7_0000,
            len: 0x800,
        },
        ReadMemory {
            local: MemKind::Dram,
            remote: MemKind::Dram,
        },
        b"mach-epd/1 read 5 0",
    );
    eventually_posted(&agents, 1);
    agents.deliver(&agent, "decoder", b"mach-di/1 read 8 0");
    agents.settle(TransferStatus::Completed);
    assert_eq!(importer.wait(id, far_future()), TransferState::Done);
    importer.forget(id);
    importer.detach(peer);
    drop(importer);

    assert_eq!(
        exporter.take_notifications(),
        vec![
            b"mach-di/1 read 7 0".to_vec(),
            b"mach-di/1 read 8 0".to_vec()
        ]
    );
}

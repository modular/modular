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
#![cfg(feature = "nixl")]

use std::{
    sync::{Arc, mpsc},
    time::{Duration, Instant},
};

use dkv_fabric::{
    Topology, TransferOp, TransferStatus,
    testing::{self, FakeAgents, FakeEvent},
};
use engine_disagg::{
    Desc, GroupTransferLayout, KvTransport, NixlTransport, PeerId, PeerSpec, ReadPart,
    TransferLayout, TransferState, handle::DeviceAgent,
};

fn responsive<T: Send + 'static>(call: impl FnOnce() -> T + Send + 'static) -> T {
    let (send, recv) = mpsc::channel();
    let thread = std::thread::spawn(move || {
        let _ = send.send(call());
    });
    let result = recv
        .recv_timeout(Duration::from_secs(5))
        .expect("caller blocked on NIXL");
    thread.join().unwrap();
    result
}

fn setup() -> (NixlTransport, FakeAgents, PeerId) {
    let (fabric, agents) = testing::fabric(&[2, 4], Topology::PerDevice, Some("UCX")).unwrap();
    let transport = NixlTransport::with_address_range(
        fabric,
        &TransferLayout {
            arenas: Vec::new(),
            groups: vec![GroupTransferLayout {
                page_bytes: 64,
                data_bytes: 64,
                tensor_bytes: 4096,
                bases: vec![0x1000, 0x2000],
            }],
        },
        &|_, addr| Ok((addr, 4096)),
    )
    .unwrap();
    let devices: Vec<_> = [7, 9]
        .into_iter()
        .map(|device_id| {
            let name = format!("exporter-{device_id}");
            DeviceAgent {
                metadata: testing::metadata(&name),
                name,
                device_id,
                region_starts: Vec::new(),
            }
        })
        .collect();
    let peer = transport
        .attach(&PeerSpec {
            instance: b"exporter",
            devices: &devices,
        })
        .unwrap();
    (transport, agents, peer)
}

/// Poll `check` until it yields, since the post workers run on their own
/// threads.
fn eventually<T>(mut check: impl FnMut() -> Option<T>) -> T {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if let Some(found) = check() {
            return found;
        }
        assert!(Instant::now() < deadline, "timed out waiting for a worker");
        std::thread::sleep(Duration::from_millis(1));
    }
}

fn count(agents: &FakeAgents, pick: fn(&FakeEvent) -> bool) -> usize {
    agents.events().iter().filter(|e| pick(e)).count()
}

fn is_post(event: &FakeEvent) -> bool {
    matches!(event, FakeEvent::Post { .. })
}

/// The events `pick` selects, in agent order, once `n` of them exist.
fn events_of(agents: &FakeAgents, pick: fn(&FakeEvent) -> bool, n: usize) -> Vec<FakeEvent> {
    let mut found = eventually(|| {
        let found: Vec<_> = agents.events().into_iter().filter(&pick).collect();
        (found.len() == n).then_some(found)
    });
    found.sort_by_key(|e| format!("{e:?}"));
    found
}

fn await_state(transport: &NixlTransport, id: engine_disagg::TransferId, want: &TransferState) {
    eventually(|| (transport.state(id) == *want).then_some(()));
}

fn await_failed(transport: &NixlTransport, id: engine_disagg::TransferId) {
    eventually(|| matches!(transport.state(id), TransferState::Failed(_)).then_some(()));
}

fn post(transport: &NixlTransport, peer: PeerId) -> engine_disagg::TransferId {
    transport
        .post_read(
            peer,
            vec![
                ReadPart {
                    local_device: 0,
                    remote_device: 0,
                    descs: vec![Desc {
                        local: 0x1040,
                        remote: 0x3040,
                        len: 64,
                    }],
                },
                ReadPart {
                    local_device: 1,
                    remote_device: 1,
                    descs: vec![Desc {
                        local: 0x2040,
                        remote: 0x4040,
                        len: 64,
                    }],
                },
            ],
            vec![b"read:lease:0".to_vec(), b"read:lease:1".to_vec()],
            far_future(),
        )
        .unwrap()
}

fn far_future() -> Instant {
    Instant::now() + Duration::from_hours(1)
}

#[test]
fn routes_devices_and_distinct_notifications() {
    let (transport, agents, peer) = setup();
    let local = transport.local_agents();
    assert_eq!(
        local.iter().map(|a| a.device_id).collect::<Vec<_>>(),
        [2, 4]
    );
    let id = post(&transport, peer);
    let posts = events_of(&agents, is_post, 2);
    assert_eq!(
        posts,
        vec![
            FakeEvent::Post {
                agent: local[0].name.clone(),
                op: TransferOp::Read,
                peer: "exporter-7".into(),
                local_mem: dkv_fabric::MemoryType::Vram,
                local: vec![(0x1040, 64, 2)],
                remote_mem: dkv_fabric::MemoryType::Vram,
                remote: vec![(0x3040, 64, 7)],
            },
            FakeEvent::Post {
                agent: local[1].name.clone(),
                op: TransferOp::Read,
                peer: "exporter-9".into(),
                local_mem: dkv_fabric::MemoryType::Vram,
                local: vec![(0x2040, 64, 4)],
                remote_mem: dkv_fabric::MemoryType::Vram,
                remote: vec![(0x4040, 64, 9)],
            },
        ]
    );
    let notifications = events_of(
        &agents,
        |e| matches!(e, FakeEvent::PostNotification { .. }),
        2,
    );
    assert_eq!(
        notifications,
        vec![
            FakeEvent::PostNotification {
                agent: local[0].name.clone(),
                peer: "exporter-7".into(),
                message: b"read:lease:0".to_vec()
            },
            FakeEvent::PostNotification {
                agent: local[1].name.clone(),
                peer: "exporter-9".into(),
                message: b"read:lease:1".to_vec()
            },
        ]
    );
    agents.settle_post(0, TransferStatus::Completed);
    assert_eq!(transport.state(id), TransferState::Pending);
    agents.settle_post(1, TransferStatus::Completed);
    await_state(&transport, id, &TransferState::Done);
    transport.forget(id);
    transport.detach(peer);
}

#[test]
fn a_replica_reads_into_its_own_device_from_a_one_device_stage() {
    let (transport, agents, exporter) = setup();
    transport.detach(exporter);
    let stage = DeviceAgent {
        metadata: testing::metadata("stage-3"),
        name: "stage-3".into(),
        device_id: 3,
        region_starts: Vec::new(),
    };
    let peer = transport
        .attach(&PeerSpec {
            instance: b"stage",
            devices: std::slice::from_ref(&stage),
        })
        .unwrap();
    let part = |remote_device| ReadPart {
        local_device: 1,
        remote_device,
        descs: vec![Desc {
            local: 0x2040,
            remote: 0x5040,
            len: 64,
        }],
    };
    assert!(
        transport
            .post_read(
                peer,
                vec![part(1)],
                vec![b"read:lease:0".to_vec()],
                far_future()
            )
            .is_err()
    );
    let id = transport
        .post_read(
            peer,
            vec![part(0)],
            vec![b"read:lease:0".to_vec()],
            far_future(),
        )
        .unwrap();
    let local = transport.local_agents();
    events_of(&agents, is_post, 1);
    let events = agents.events();
    assert!(events.contains(&FakeEvent::Post {
        agent: local[1].name.clone(),
        op: TransferOp::Read,
        peer: "stage-3".into(),
        local_mem: dkv_fabric::MemoryType::Vram,
        local: vec![(0x2040, 64, 4)],
        remote_mem: dkv_fabric::MemoryType::Vram,
        remote: vec![(0x5040, 64, 3)],
    }));
    assert!(events.contains(&FakeEvent::PostNotification {
        agent: local[1].name.clone(),
        peer: "stage-3".into(),
        message: b"read:lease:0".to_vec(),
    }));
    agents.settle_post(0, TransferStatus::Completed);
    await_state(&transport, id, &TransferState::Done);
    transport.forget(id);
    transport.detach(peer);
}

#[test]
fn one_exporter_instance_attaches_each_replica_separately() {
    let (transport, agents, original) = setup();
    transport.detach(original);
    let device = |id| DeviceAgent {
        metadata: testing::metadata(&format!("exporter-{id}")),
        name: format!("exporter-{id}"),
        device_id: id,
        region_starts: Vec::new(),
    };
    let first = device(7);
    let second = device(9);
    let attach = |agent: &DeviceAgent| {
        transport
            .attach(&PeerSpec {
                instance: b"same-exporter",
                devices: std::slice::from_ref(agent),
            })
            .unwrap()
    };
    let a = attach(&first);
    let b = attach(&second);
    assert_ne!(a, b);
    assert_eq!(attach(&first), a);
    transport.detach(a);
    transport.detach(a);
    assert_eq!(attach(&first), a);
    let part = ReadPart {
        local_device: 0,
        remote_device: 0,
        descs: vec![Desc {
            local: 0x1040,
            remote: 0x3040,
            len: 64,
        }],
    };
    let id = transport
        .post_read(b, vec![part], vec![b"read:lease:0".to_vec()], far_future())
        .unwrap();
    let local = transport.local_agents();
    let posts = events_of(&agents, is_post, 1);
    assert_eq!(
        posts[0],
        FakeEvent::Post {
            agent: local[0].name.clone(),
            op: TransferOp::Read,
            peer: "exporter-9".into(),
            local_mem: dkv_fabric::MemoryType::Vram,
            local: vec![(0x1040, 64, 2)],
            remote_mem: dkv_fabric::MemoryType::Vram,
            remote: vec![(0x3040, 64, 9)],
        }
    );
    agents.settle_post(0, TransferStatus::Completed);
    await_state(&transport, id, &TransferState::Done);
    transport.forget(id);
    transport.detach(a);
    transport.detach(b);
}

#[test]
fn later_post_failure_waits_for_earlier_read() {
    let (transport, agents, peer) = setup();
    agents.fail_next_post(&transport.local_agents()[1].name);
    let id = post(&transport, peer);
    // The failing device's worker has finished with its part, and the other's
    // read is still in flight: not quiescent.
    eventually(|| (count(&agents, is_post) == 1).then_some(()));
    assert_eq!(transport.state(id), TransferState::Pending);
    agents.settle_post(0, TransferStatus::Completed);
    await_failed(&transport, id);
    transport.forget(id);
    transport.detach(peer);
}

#[test]
fn failed_read_waits_for_pending_read_in_either_order() {
    for failed in 0..2 {
        let (transport, agents, peer) = setup();
        let id = post(&transport, peer);
        eventually(|| (count(&agents, is_post) == 2).then_some(()));
        agents.settle_post(failed, TransferStatus::Failed);
        assert_eq!(transport.state(id), TransferState::Pending);
        agents.settle_post(1 - failed, TransferStatus::Completed);
        await_failed(&transport, id);
        transport.forget(id);
        transport.detach(peer);
    }
}

fn loads(agents: &FakeAgents) -> usize {
    count(agents, |e| {
        matches!(e, FakeEvent::Load { .. } | FakeEvent::Reload { .. })
    })
}

fn invalidations(agents: &FakeAgents) -> usize {
    count(agents, |e| matches!(e, FakeEvent::Invalidate { .. }))
}

fn exporter_spec(name: &str, device_id: u64) -> DeviceAgent {
    DeviceAgent {
        metadata: testing::metadata(name),
        name: name.to_owned(),
        device_id,
        region_starts: Vec::new(),
    }
}

#[test]
fn a_released_peer_stays_loaded_and_revives_without_a_reload() {
    let (transport, agents, peer) = setup();
    let (loaded, invalidated) = (loads(&agents), invalidations(&agents));
    assert!(loaded > 0, "the first attach loads the exporter");
    transport.detach(peer);
    assert_eq!(
        invalidations(&agents),
        invalidated,
        "kept warm, not dropped"
    );

    let devices = [
        exporter_spec("exporter-7", 7),
        exporter_spec("exporter-9", 9),
    ];
    let again = transport
        .attach(&PeerSpec {
            instance: b"exporter",
            devices: &devices,
        })
        .unwrap();
    assert_eq!(again, peer);
    assert_eq!(loads(&agents), loaded, "revived without touching NIXL");
    let id = post(&transport, again);
    events_of(&agents, is_post, 2);
    agents.settle_post(0, TransferStatus::Completed);
    agents.settle_post(1, TransferStatus::Completed);
    await_state(&transport, id, &TransferState::Done);
    transport.forget(id);
    transport.detach(again);
}

#[test]
fn the_oldest_idle_peer_is_dropped_past_the_cap() {
    let (transport, agents, first) = setup();
    let transport = transport.with_idle_peer_cap(1);
    let spec = |name: &str| [exporter_spec(name, 1)];
    let second_devices = spec("exporter-b");
    let second = transport
        .attach(&PeerSpec {
            instance: b"second",
            devices: &second_devices,
        })
        .unwrap();
    let invalidated = invalidations(&agents);
    transport.detach(first);
    transport.detach(second);
    // Evicted holds are released on the transport's release thread.
    eventually(|| (invalidations(&agents) > invalidated).then_some(()));

    // The newer one is still warm; the older one loads afresh.
    let loaded = loads(&agents);
    let revived = transport
        .attach(&PeerSpec {
            instance: b"second",
            devices: &second_devices,
        })
        .unwrap();
    assert_eq!(revived, second);
    assert_eq!(loads(&agents), loaded);
    transport.detach(revived);
    let devices = [
        exporter_spec("exporter-7", 7),
        exporter_spec("exporter-9", 9),
    ];
    let cold = transport
        .attach(&PeerSpec {
            instance: b"exporter",
            devices: &devices,
        })
        .unwrap();
    assert!(loads(&agents) > loaded, "the evicted peer reloads");
    transport.detach(cold);
}

#[test]
fn a_notice_goes_out_from_device_zero_off_the_calling_thread() {
    let (transport, agents, peer) = setup();
    let transport = Arc::new(transport);
    let gate = agents.hold_next_notification(&transport.local_agents()[0].name);
    let caller = Arc::clone(&transport);
    responsive(move || caller.notify(peer, b"renew")).unwrap();
    assert!(gate.wait_entered(Duration::from_secs(5)));
    assert_eq!(count(&agents, |e| matches!(e, FakeEvent::Notify { .. })), 0);
    drop(gate);
    let sent = events_of(&agents, |e| matches!(e, FakeEvent::Notify { .. }), 1);
    assert_eq!(
        sent,
        vec![FakeEvent::Notify {
            agent: transport.local_agents()[0].name.clone(),
            peer: "exporter-7".into(),
            message: b"renew".to_vec(),
        }]
    );
    transport.detach(peer);
}

fn post_on(transport: &NixlTransport, peer: PeerId, device: usize) -> engine_disagg::TransferId {
    transport
        .post_read(
            peer,
            vec![ReadPart {
                local_device: device,
                remote_device: device,
                descs: vec![Desc {
                    local: 0x1000 + device * 0x1000,
                    remote: 0x3000,
                    len: 64,
                }],
            }],
            vec![b"read:lease:0".to_vec()],
            far_future(),
        )
        .unwrap()
}

#[test]
fn reads_progress_between_blocked_notices() {
    let (transport, agents, peer) = setup();
    let name = transport.local_agents()[0].name.clone();
    let post_gate = agents.hold_next_post(&name);
    let reading = post_on(&transport, peer, 0);
    assert!(post_gate.wait_entered(Duration::from_secs(5)));

    // Both notices must be queued before the worker can send either one.
    let first_notice = agents.hold_next_notification(&name);
    transport.notify(peer, b"drop:first").unwrap();
    transport.notify(peer, b"drop:second").unwrap();
    drop(post_gate);
    assert!(first_notice.wait_entered(Duration::from_secs(5)));

    let queued = post_on(&transport, peer, 0);
    agents.settle_post(0, TransferStatus::Completed);
    let next_post = agents.hold_next_post(&name);
    let second_notice = agents.hold_next_notification(&name);
    assert_eq!(transport.state(reading), TransferState::Pending);
    drop(first_notice);
    assert!(next_post.wait_entered(Duration::from_secs(5)));

    assert_eq!(
        transport.state(reading),
        TransferState::Done,
        "a completed read must be polled before the next post blocks"
    );
    drop(next_post);
    assert!(second_notice.wait_entered(Duration::from_secs(5)));
    assert_eq!(
        count(&agents, is_post),
        2,
        "queued reads must get a turn between notices"
    );
    drop(second_notice);
    agents.settle(TransferStatus::Completed);
    await_state(&transport, queued, &TransferState::Done);
    transport.forget(reading);
    transport.forget(queued);
    transport.detach(peer);
}

#[test]
fn a_blocked_post_preserves_device_progress_and_cancellation() {
    let (transport, agents, peer) = setup();
    let transport = Arc::new(transport);
    let gate = agents.hold_next_post(&transport.local_agents()[0].name);
    let caller = Arc::clone(&transport);
    let posting = responsive(move || post_on(&caller, peer, 0));
    assert!(gate.wait_entered(Duration::from_secs(5)));

    let caller = Arc::clone(&transport);
    responsive(move || {
        assert_eq!(caller.state(posting), TransferState::Pending);
        caller.cancel(posting);
        assert_eq!(caller.state(posting), TransferState::Pending);
    });
    let caller = Arc::clone(&transport);
    let queued = responsive(move || {
        let queued = post_on(&caller, peer, 0);
        caller.cancel(queued);
        assert!(matches!(caller.state(queued), TransferState::Failed(_)));
        caller.notify(peer, b"renew").unwrap();
        queued
    });
    let caller = Arc::clone(&transport);
    let other = responsive(move || post_on(&caller, peer, 1));
    events_of(&agents, is_post, 1);
    eventually(|| {
        agents.settle(TransferStatus::Completed);
        (transport.state(other) == TransferState::Done).then_some(())
    });
    assert_eq!(transport.state(posting), TransferState::Pending);

    drop(gate);
    events_of(&agents, is_post, 2);
    eventually(|| {
        agents.settle(TransferStatus::Completed);
        (transport.state(posting) == TransferState::Done).then_some(())
    });
    events_of(&agents, |e| matches!(e, FakeEvent::Notify { .. }), 1);
    assert_eq!(
        count(&agents, is_post),
        2,
        "cancelled queued read must not post"
    );
    for id in [posting, queued, other] {
        transport.forget(id);
    }
    transport.detach(peer);
}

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

use dkv_fabric::{Topology, TransferStatus, testing};
use engine_disagg::{
    Desc, GroupTransferLayout, KvTransport, NixlTransport, PeerSpec, ReadPart, TransferLayout,
    TransferState, handle::DeviceAgent,
};

#[test]
#[allow(
    clippy::float_cmp,
    reason = "The gauge records small integer queue depths."
)]
fn queue_depth_is_visible_during_a_blocked_post_and_zero_after_draining() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let _runtime = runtime.enter();
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry().clone();
    let depth = || {
        registry
            .gather()
            .iter()
            .find(|family| family.name() == "max_disagg_post_queue_depth")
            .map_or(0.0, |family| family.get_metric()[0].get_gauge().value())
    };
    let (fabric, agents) = testing::fabric(&[2], Topology::PerDevice, Some("UCX")).unwrap();
    let transport = Arc::new(
        NixlTransport::with_address_range(
            fabric,
            &TransferLayout {
                arenas: Vec::new(),
                groups: vec![GroupTransferLayout {
                    page_bytes: 64,
                    data_bytes: 64,
                    tensor_bytes: 4096,
                    bases: vec![0x1000],
                }],
            },
            &|_, addr| Ok((addr, 4096)),
        )
        .unwrap(),
    );
    let peer = transport
        .attach(&PeerSpec {
            instance: b"exporter",
            devices: &[DeviceAgent {
                name: "exporter".into(),
                metadata: testing::metadata("exporter"),
                device_id: 0,
                region_starts: Vec::new(),
            }],
        })
        .unwrap();
    let gate = agents.hold_next_post(&transport.local_agents()[0].name);
    let caller = Arc::clone(&transport);
    let (send, recv) = mpsc::channel();
    let scope = telemetry.handle();
    let thread = std::thread::spawn(move || {
        let _telemetry = scope.enter();
        let post = || {
            caller
                .post_read(
                    peer,
                    vec![ReadPart {
                        local_device: 0,
                        remote_device: 0,
                        descs: vec![Desc {
                            local: 0x1000,
                            remote: 0x2000,
                            len: 64,
                        }],
                    }],
                    vec![b"read:lease:0".to_vec()],
                    Instant::now() + Duration::from_mins(1),
                )
                .unwrap()
        };
        let _ = send.send([post(), post()]);
    });
    let ids = recv
        .recv_timeout(Duration::from_secs(5))
        .expect("post_read blocked");
    thread.join().unwrap();
    assert!(gate.wait_entered(Duration::from_secs(5)));
    assert_eq!(
        depth(),
        2.0,
        "queued and posting reads must be visible during the stall"
    );
    drop(gate);
    let deadline = Instant::now() + Duration::from_secs(5);
    while depth() != 0.0 {
        assert!(Instant::now() < deadline, "queue depth never drained");
        std::thread::sleep(Duration::from_millis(1));
    }
    agents.settle(TransferStatus::Completed);
    for id in ids {
        while transport.state(id) == TransferState::Pending {
            assert!(Instant::now() < deadline, "read never completed");
            std::thread::sleep(Duration::from_millis(1));
        }
        assert_eq!(transport.state(id), TransferState::Done);
        transport.forget(id);
    }
    transport.detach(peer);
}

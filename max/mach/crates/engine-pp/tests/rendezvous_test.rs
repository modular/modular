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
//! Multi-node bring-up over real TCP connections on the loopback interface.

use std::time::{Duration, Instant};

use engine_pp::rendezvous::{
    FollowerEvent, Followers, Leader, LeaderEvent, Liveness, NodeInfo, RENDEZVOUS_PROTOCOL,
    assign_stages,
};
use serde_json::json;
use tokio::{
    io::{AsyncBufReadExt, AsyncWriteExt, BufReader},
    net::{TcpListener, TcpStream},
};

const STEP: Duration = Duration::from_secs(5);

fn node(rank: u32, stages: u32) -> NodeInfo {
    NodeInfo {
        node_rank: rank,
        num_nodes: 3,
        artifact_digest: "ab".repeat(32),
        stages,
    }
}

fn liveness() -> Liveness {
    Liveness {
        heartbeat: Duration::from_millis(50),
        lost_after: Duration::from_secs(5),
    }
}

fn deadline() -> Instant {
    Instant::now() + Duration::from_secs(10)
}

async fn listen() -> (TcpListener, String) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap().to_string();
    (listener, address)
}

async fn join(address: String, node: NodeInfo) -> Leader {
    Leader::join(&address, &node, deadline(), liveness())
        .await
        .unwrap()
}

async fn next(followers: &mut Followers) -> FollowerEvent {
    tokio::time::timeout(STEP, followers.event())
        .await
        .expect("an event in time")
        .expect("the event channel is open")
}

async fn next_from_leader(leader: &mut Leader) -> LeaderEvent {
    tokio::time::timeout(STEP, leader.event())
        .await
        .expect("an event in time")
}

/// Joins ranks 1 and 2 to a leader listening on `listener` and assigns stages
/// for an eight-stage pipeline: the leader runs two, each follower three.
async fn three_nodes(listener: TcpListener, address: &str) -> (Followers, Leader, Leader) {
    // Rank 2 joins first: ranks, not arrival, order the stages.
    let second = tokio::spawn(join(address.to_string(), node(2, 3)));
    tokio::time::sleep(Duration::from_millis(50)).await;
    let first = tokio::spawn(join(address.to_string(), node(1, 3)));
    let mut followers = Followers::accept(listener, node(0, 2), deadline(), liveness())
        .await
        .unwrap();
    assert_eq!(followers.stages_per_node(), vec![2, 3, 3]);
    let ranges = assign_stages(&followers.stages_per_node(), 8).unwrap();
    followers
        .assign(&ranges, &json!({"window": 16}))
        .await
        .unwrap();
    (followers, first.await.unwrap(), second.await.unwrap())
}

#[tokio::test]
async fn a_three_node_bring_up_carries_every_phase_to_shutdown() {
    let (listener, address) = listen().await;
    let (mut followers, mut first, mut second) = three_nodes(listener, &address).await;
    assert_eq!((first.first_stage, second.first_stage), (2, 5));
    assert_eq!(first.bootstrap, json!({"window": 16}));
    assert_eq!(second.bootstrap, first.bootstrap);
    assert!(first.local_address.is_loopback());

    for stage in 2..5 {
        first
            .capacity(stage, json!({"stage": stage}))
            .await
            .unwrap();
    }
    for stage in 5..8 {
        second
            .capacity(stage, json!({"stage": stage}))
            .await
            .unwrap();
    }
    let mut proposals = vec![];
    for _ in 2..8 {
        let FollowerEvent::Capacity { stage, proposal } = next(&mut followers).await else {
            panic!("a proposal");
        };
        assert_eq!(proposal, json!({"stage": stage}));
        proposals.push(stage);
    }
    proposals.sort_unstable();
    assert_eq!(proposals, (2..8).collect::<Vec<_>>());

    followers.agreed(&json!({"huge_pages": 7})).await.unwrap();
    for leader in [&mut first, &mut second] {
        assert_eq!(
            next_from_leader(leader).await,
            LeaderEvent::Agreed(json!({"huge_pages": 7}))
        );
    }

    first
        .ready(
            3,
            "http://[::1]:4100".into(),
            vec!["GPU-3".into(), "GPU-4".into()],
        )
        .await
        .unwrap();
    assert_eq!(
        next(&mut followers).await,
        FollowerEvent::Ready {
            stage: 3,
            endpoint: "http://[::1]:4100".into(),
            device_uuids: vec!["GPU-3".into(), "GPU-4".into()],
        }
    );

    // Heartbeats keep both ends quiet while the replica serves.
    tokio::time::sleep(Duration::from_millis(300)).await;
    assert_eq!(followers.try_event(), None);
    assert_eq!(first.try_event(), None);

    let followers_stop = tokio::spawn(async move {
        for mut leader in [first, second] {
            assert_eq!(next_from_leader(&mut leader).await, LeaderEvent::Shutdown);
        }
    });
    let started = Instant::now();
    followers.shutdown(STEP).await;
    followers_stop.await.unwrap();
    assert!(started.elapsed() < STEP, "followers closed after Shutdown");
}

#[tokio::test]
async fn a_follower_waits_for_a_leader_that_is_not_listening_yet() {
    let (listener, address) = listen().await;
    drop(listener);
    let follower = tokio::spawn({
        let address = address.clone();
        async move {
            let node = NodeInfo {
                num_nodes: 2,
                ..node(1, 4)
            };
            Leader::join(&address, &node, deadline(), liveness()).await
        }
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    let listener = TcpListener::bind(&address).await.unwrap();
    let leader = NodeInfo {
        num_nodes: 2,
        ..node(0, 4)
    };
    let mut followers = Followers::accept(listener, leader, deadline(), liveness())
        .await
        .unwrap();
    let ranges = assign_stages(&followers.stages_per_node(), 8).unwrap();
    followers.assign(&ranges, &json!({})).await.unwrap();
    assert_eq!(follower.await.unwrap().unwrap().first_stage, 4);
}

#[tokio::test]
async fn a_follower_with_another_artifact_is_refused_on_both_ends() {
    let (listener, address) = listen().await;
    let stranger = NodeInfo {
        artifact_digest: "cd".repeat(32),
        ..node(1, 3)
    };
    let follower =
        tokio::spawn(
            async move { Leader::join(&address, &stranger, deadline(), liveness()).await },
        );
    let Err(error) = Followers::accept(listener, node(0, 2), deadline(), liveness()).await else {
        panic!("the leader refuses a node with another artifact");
    };
    assert!(error.contains("artifact"), "{error}");
    let Err(error) = follower.await.unwrap() else {
        panic!("the follower learns it was refused");
    };
    assert!(
        error.contains("refused") && error.contains("artifact"),
        "{error}"
    );
}

#[tokio::test]
async fn a_connection_that_does_not_join_is_ignored() {
    let (listener, address) = listen().await;
    let mut stranger = TcpStream::connect(&address).await.unwrap();
    stranger.write_all(b"GET / HTTP/1.1\r\n\r\n").await.unwrap();
    let joined = tokio::spawn({
        let address = address.clone();
        async move {
            tokio::time::sleep(Duration::from_millis(100)).await;
            let node = NodeInfo {
                num_nodes: 2,
                ..node(1, 1)
            };
            Leader::join(&address, &node, deadline(), liveness())
                .await
                .unwrap()
        }
    });
    let leader = NodeInfo {
        num_nodes: 2,
        ..node(0, 1)
    };
    let mut followers = Followers::accept(listener, leader, deadline(), liveness())
        .await
        .unwrap();
    followers.assign(&[0..1, 1..2], &json!({})).await.unwrap();
    assert_eq!(joined.await.unwrap().first_stage, 1);
}

#[tokio::test]
async fn a_connection_that_stays_silent_holds_up_no_follower() {
    let (listener, address) = listen().await;
    let _silent = TcpStream::connect(&address).await.unwrap();
    let follower = NodeInfo {
        num_nodes: 2,
        ..node(1, 1)
    };
    let joined = tokio::spawn({
        let address = address.clone();
        async move {
            Leader::join(&address, &follower, deadline(), liveness())
                .await
                .unwrap()
        }
    });
    let leader = NodeInfo {
        num_nodes: 2,
        ..node(0, 1)
    };
    let started = Instant::now();
    let mut followers = Followers::accept(listener, leader, deadline(), liveness())
        .await
        .unwrap();
    assert!(
        started.elapsed() < Duration::from_secs(1),
        "the follower joined while the silent connection waited"
    );
    followers.assign(&[0..1, 1..2], &json!({})).await.unwrap();
    assert_eq!(joined.await.unwrap().first_stage, 1);
}

#[tokio::test]
async fn heartbeats_keep_an_idle_replica_past_the_liveness_bound() {
    let quick = Liveness {
        heartbeat: Duration::from_millis(50),
        lost_after: Duration::from_millis(300),
    };
    let (listener, address) = listen().await;
    let follower = NodeInfo {
        num_nodes: 2,
        ..node(1, 1)
    };
    let joining =
        tokio::spawn(async move { Leader::join(&address, &follower, deadline(), quick).await });
    let leader = NodeInfo {
        num_nodes: 2,
        ..node(0, 1)
    };
    let mut followers = Followers::accept(listener, leader, deadline(), quick)
        .await
        .unwrap();
    followers.assign(&[0..1, 1..2], &json!({})).await.unwrap();
    let mut follower = joining.await.unwrap().unwrap();
    // Three liveness bounds with nothing to send but heartbeats.
    tokio::time::sleep(Duration::from_millis(900)).await;
    assert_eq!(followers.try_event(), None);
    assert_eq!(follower.try_event(), None);
}

#[tokio::test]
async fn missing_followers_fail_the_bring_up_at_the_deadline() {
    let (listener, _) = listen().await;
    let soon = Instant::now() + Duration::from_millis(200);
    let Err(error) = Followers::accept(listener, node(0, 2), soon, liveness()).await else {
        panic!("no follower joined");
    };
    assert!(
        error.contains("[1, 2]") && error.contains("deadline"),
        "{error}"
    );
}

#[tokio::test]
async fn the_leader_hears_a_follower_fail_or_vanish() {
    let (listener, address) = listen().await;
    let (mut followers, first, second) = three_nodes(listener, &address).await;
    first.fail("stage 3 worker exited: signal 9".into()).await;
    assert_eq!(
        next(&mut followers).await,
        FollowerEvent::Lost {
            node_rank: 1,
            reason: "stage 3 worker exited: signal 9".into(),
        }
    );
    drop(second);
    let FollowerEvent::Lost { node_rank, reason } = next(&mut followers).await else {
        panic!("a lost follower");
    };
    assert_eq!(node_rank, 2);
    assert!(reason.contains("closed"), "{reason}");
}

#[tokio::test]
async fn a_follower_hears_the_leader_vanish() {
    let (listener, address) = listen().await;
    let (followers, mut first, _second) = three_nodes(listener, &address).await;
    drop(followers);
    let LeaderEvent::Lost(reason) = next_from_leader(&mut first).await else {
        panic!("a lost leader");
    };
    assert!(reason.contains("closed"), "{reason}");
}

#[tokio::test]
async fn a_follower_cannot_report_another_nodes_stage() {
    let (listener, address) = listen().await;
    let (mut followers, first, _second) = three_nodes(listener, &address).await;
    first.capacity(6, json!({})).await.unwrap();
    let FollowerEvent::Lost { node_rank, reason } = next(&mut followers).await else {
        panic!("a protocol violation loses the follower");
    };
    assert_eq!(node_rank, 1);
    assert!(reason.contains("stage 6 outside"), "{reason}");
}

async fn send_line(stream: &mut TcpStream, value: &serde_json::Value) {
    let mut line = serde_json::to_vec(value).unwrap();
    line.push(b'\n');
    stream.write_all(&line).await.unwrap();
}

/// Joins `stream` as `node` and returns once the leader has taken the join,
/// which it shows by sending heartbeats.
async fn join_and_wait(stream: &mut TcpStream, node: NodeInfo) {
    send_line(
        stream,
        &json!({"join": {"protocol": RENDEZVOUS_PROTOCOL, "node": node}}),
    )
    .await;
    let mut heartbeat = String::new();
    tokio::time::timeout(STEP, BufReader::new(stream).read_line(&mut heartbeat))
        .await
        .expect("a heartbeat in time")
        .unwrap();
    assert_eq!(heartbeat, "\"heartbeat\"\n");
}

#[tokio::test]
async fn a_follower_that_restarts_during_bring_up_takes_its_rank_again() {
    let (listener, address) = listen().await;
    let accepting = tokio::spawn(Followers::accept(
        listener,
        node(0, 2),
        deadline(),
        liveness(),
    ));
    // Rank 1's first process joins, then exits before rank 2 joins.
    let mut first_process = TcpStream::connect(&address).await.unwrap();
    join_and_wait(&mut first_process, node(1, 3)).await;
    drop(first_process);
    // The restarted process dials again once it is up, well after its old
    // connection closed.
    tokio::time::sleep(Duration::from_millis(50)).await;
    let first = tokio::spawn(join(address.clone(), node(1, 3)));
    let second = tokio::spawn(join(address, node(2, 3)));
    let mut followers = accepting.await.unwrap().unwrap();
    let ranges = assign_stages(&followers.stages_per_node(), 8).unwrap();
    followers.assign(&ranges, &json!({})).await.unwrap();
    assert_eq!(first.await.unwrap().first_stage, 2);
    assert_eq!(second.await.unwrap().first_stage, 5);
}

#[tokio::test]
async fn a_rank_whose_first_connection_is_open_cannot_join_twice() {
    let (listener, address) = listen().await;
    let accepting = tokio::spawn(Followers::accept(
        listener,
        node(0, 2),
        deadline(),
        liveness(),
    ));
    let mut first = TcpStream::connect(&address).await.unwrap();
    join_and_wait(&mut first, node(1, 3)).await;
    let Err(refusal) = Leader::join(&address, &node(1, 3), deadline(), liveness()).await else {
        panic!("the second connection learns why");
    };
    assert!(refusal.contains("joined twice"), "{refusal}");
    let Err(error) = accepting.await.unwrap() else {
        panic!("two live connections cannot share a rank");
    };
    assert!(error.contains("joined twice"), "{error}");
}

#[tokio::test]
async fn a_silent_follower_is_lost_after_the_liveness_bound() {
    let (listener, address) = listen().await;
    let mut silent = TcpStream::connect(&address).await.unwrap();
    let joined = NodeInfo {
        num_nodes: 2,
        ..node(1, 1)
    };
    send_line(
        &mut silent,
        &json!({"join": {"protocol": RENDEZVOUS_PROTOCOL, "node": joined}}),
    )
    .await;
    let quick = Liveness {
        heartbeat: Duration::from_millis(50),
        lost_after: Duration::from_millis(300),
    };
    let leader = NodeInfo {
        num_nodes: 2,
        ..node(0, 1)
    };
    let mut followers = Followers::accept(listener, leader, deadline(), quick)
        .await
        .unwrap();
    followers.assign(&[0..1, 1..2], &json!({})).await.unwrap();
    let FollowerEvent::Lost { reason, .. } = next(&mut followers).await else {
        panic!("a silent follower is lost");
    };
    assert!(reason.contains("silent"), "{reason}");
    drop(silent);
}

#[tokio::test]
async fn a_silent_leader_is_lost_after_the_liveness_bound() {
    let (listener, address) = listen().await;
    let silent_leader = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut stream = BufReader::new(stream);
        let mut join = String::new();
        stream.read_line(&mut join).await.unwrap();
        send_line(
            stream.get_mut(),
            &json!({"assign": {"first_stage": 1, "bootstrap": {}}}),
        )
        .await;
        // Holds the connection open and says nothing more.
        tokio::time::sleep(STEP).await;
    });
    let quick = Liveness {
        heartbeat: Duration::from_millis(50),
        lost_after: Duration::from_millis(300),
    };
    let follower = NodeInfo {
        num_nodes: 2,
        ..node(1, 1)
    };
    let mut leader = Leader::join(&address, &follower, deadline(), quick)
        .await
        .unwrap();
    let LeaderEvent::Lost(reason) = next_from_leader(&mut leader).await else {
        panic!("a silent leader is lost");
    };
    assert!(reason.contains("silent"), "{reason}");
    silent_leader.abort();
}

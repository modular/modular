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
//! Holds a node of a cross-node expert-parallel group until every node of the
//! group has booted.
//!
//! Every EP step, an idle step included, runs a dispatch and a combine whose
//! kernels spin on the other nodes and abort the process after moccl's 120 s
//! timeout. After the EP init handshake each node boots on its own (warmup,
//! capture, its KV tier), so a node that starts its loop while another still
//! boots can abort. The nodes meet where moccl's bootstrap met them: the node
//! that owns `MOCCL_LEADER` listens at `MOCCL_PORT`, which moccl stops
//! listening on once its bootstrap ends, and every other node connects there,
//! says it is ready and waits until that node releases them all.

use std::{
    io::{self, BufRead, BufReader, ErrorKind, Read, Write},
    net::{SocketAddr, TcpListener, TcpStream, ToSocketAddrs},
    thread,
    time::{Duration, Instant},
};

use tracing::info;

/// How long a node waits for the others. The boots after the handshake can
/// differ by minutes, as when a dKV store refuses a node and it retries; a
/// node still missing after this is taken as down.
const READY_WITHIN: Duration = Duration::from_secs(600);

/// moccl's port when `MOCCL_PORT` is unset.
const DEFAULT_PORT: u16 = 29600;

const RETRY: Duration = Duration::from_millis(50);
const CONNECT_ATTEMPT: Duration = Duration::from_secs(1);

const READY: &str = "mach-ep-ready";
const GO: &str = "mach-ep-go";

/// Waits until each of the group's `nodes` nodes has booted, at the address
/// moccl's bootstrap used.
pub(crate) fn wait_for_ep_nodes(nodes: usize) -> Result<(), String> {
    let leader = std::env::var("MOCCL_LEADER").map_err(|_| {
        format!("its experts span {nodes} nodes, but MOCCL_LEADER, the address of node 0, is unset")
    })?;
    let port = match std::env::var("MOCCL_PORT") {
        Ok(port) => port
            .parse()
            .map_err(|e| format!("MOCCL_PORT {port:?} is not a port: {e}"))?,
        Err(_) => DEFAULT_PORT,
    };
    rendezvous(&leader, port, nodes, READY_WITHIN)
}

/// Meets the other `nodes - 1` nodes at `leader:port` within `within`. As in
/// moccl's bootstrap, the node that can bind the address leads.
fn rendezvous(leader: &str, port: u16, nodes: usize, within: Duration) -> Result<(), String> {
    let start = Instant::now();
    info!(
        nodes,
        leader, port, "waiting for every expert-parallel node to finish boot"
    );
    loop {
        // A DNS record can appear after its host starts, so every attempt
        // resolves the leader again.
        let addr = (leader, port)
            .to_socket_addrs()
            .ok()
            .and_then(|mut addrs| addrs.next());
        if let Some(addr) = addr {
            match TcpListener::bind(addr) {
                Ok(listener) => return lead(&listener, nodes, start, within),
                Err(e)
                    if matches!(e.kind(), ErrorKind::AddrInUse | ErrorKind::AddrNotAvailable) => {}
                Err(e) => return Err(format!("expert-parallel readiness: bind {addr}: {e}")),
            }
            if let Ok(stream) = TcpStream::connect_timeout(&addr, CONNECT_ATTEMPT) {
                return follow(&stream, addr, nodes, start, within);
            }
        }
        if start.elapsed() >= within {
            return Err(format!(
                "expert-parallel readiness: node 0 at {leader} port {port} did not answer \
                 within {:.1?}",
                start.elapsed()
            ));
        }
        thread::sleep(RETRY);
    }
}

fn remaining(start: Instant, within: Duration) -> Duration {
    // A zero read timeout is an error, not an immediate one.
    within
        .saturating_sub(start.elapsed())
        .max(Duration::from_millis(1))
}

fn read_line(stream: &TcpStream, start: Instant, within: Duration) -> io::Result<String> {
    stream.set_read_timeout(Some(remaining(start, within)))?;
    let mut line = String::new();
    BufReader::new(stream.take(64)).read_line(&mut line)?;
    Ok(line.trim_end().to_owned())
}

/// Node 0: admits every other node once it is ready, then releases them
/// together.
fn lead(
    listener: &TcpListener,
    nodes: usize,
    start: Instant,
    within: Duration,
) -> Result<(), String> {
    let others = nodes - 1;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("expert-parallel readiness: {e}"))?;
    let mut ready: Vec<(TcpStream, SocketAddr)> = Vec::with_capacity(others);
    while ready.len() < others {
        let (stream, peer) = match listener.accept() {
            Ok(accepted) => accepted,
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                if start.elapsed() >= within {
                    let peers: Vec<_> = ready.iter().map(|(_, peer)| *peer).collect();
                    return Err(format!(
                        "expert-parallel readiness: {} of the other {others} nodes finished boot \
                         within {:.1?} (ready: {peers:?}); the rest are down or still booting",
                        ready.len(),
                        start.elapsed()
                    ));
                }
                thread::sleep(RETRY);
                continue;
            }
            Err(e) => return Err(format!("expert-parallel readiness: accept: {e}")),
        };
        let said = stream
            .set_nonblocking(false)
            .and_then(|()| read_line(&stream, start, within))
            .map_err(|e| format!("expert-parallel readiness: node at {peer}: {e}"))?;
        if said != READY {
            return Err(format!(
                "expert-parallel readiness: node at {peer} said {said:?}, not {READY:?}: it is not \
                 a Mach engine"
            ));
        }
        ready.push((stream, peer));
    }
    for (stream, peer) in &mut ready {
        writeln!(stream, "{GO}")
            .map_err(|e| format!("expert-parallel readiness: node at {peer}: {e}"))?;
    }
    info!(nodes, elapsed = ?start.elapsed(), "every expert-parallel node finished boot");
    Ok(())
}

/// Every other node: says it is ready, then waits for node 0's release.
fn follow(
    stream: &TcpStream,
    leader: SocketAddr,
    nodes: usize,
    start: Instant,
    within: Duration,
) -> Result<(), String> {
    let mut writer = stream;
    let released = writeln!(writer, "{READY}")
        .and_then(|()| read_line(stream, start, within))
        .map_err(|e| {
            format!(
                "expert-parallel readiness: node 0 at {leader} released no node within {:.1?}: \
                 {e}",
                start.elapsed()
            )
        })?;
    if released != GO {
        return Err(format!(
            "expert-parallel readiness: node 0 at {leader} closed the connection after {:.1?} \
             without releasing the nodes (said {released:?})",
            start.elapsed()
        ));
    }
    info!(nodes, %leader, elapsed = ?start.elapsed(), "every expert-parallel node finished boot");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn free_port() -> u16 {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    #[test]
    fn no_node_returns_before_the_last_one_arrives() {
        let port = free_port();
        let early: Vec<_> = (0..2)
            .map(|_| {
                thread::spawn(move || {
                    rendezvous("127.0.0.1", port, 3, Duration::from_secs(30))
                        .map(|()| Instant::now())
                })
            })
            .collect();
        thread::sleep(Duration::from_millis(500));
        let last_arrives = Instant::now();
        rendezvous("127.0.0.1", port, 3, Duration::from_secs(30)).unwrap();
        for node in early {
            let released = node.join().unwrap().unwrap();
            assert!(
                released >= last_arrives,
                "a node started before the last one booted"
            );
        }
    }

    #[test]
    fn a_lone_node_zero_names_the_missing_nodes_and_its_wait() {
        let err = rendezvous("127.0.0.1", free_port(), 3, Duration::from_millis(200)).unwrap_err();
        assert!(
            err.contains("0 of the other 2 nodes finished boot within"),
            "{err}"
        );
    }

    #[test]
    fn a_node_names_node_zero_when_it_never_releases() {
        // Holds the port, so the node follows, and never answers.
        let silent = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = silent.local_addr().unwrap().port();
        let err = rendezvous("127.0.0.1", port, 2, Duration::from_millis(200)).unwrap_err();
        assert!(
            err.contains(&format!(
                "node 0 at 127.0.0.1:{port} released no node within"
            )),
            "{err}"
        );
    }
}

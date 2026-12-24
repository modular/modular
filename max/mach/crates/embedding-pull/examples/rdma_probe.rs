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

//! Measures a one-sided NIXL READ of host memory between two processes, the
//! transfer an RDMA embedding pull would make.
//!
//! ```text
//! rdma_probe serve <port> <mib>          # registers a buffer, serves its metadata
//! rdma_probe read <host:port> <reps> <mib>...
//! ```
//!
//! Both sides need `MODULAR_NIXL_TRANSFER_BACKEND`, `NIXL_PLUGIN_DIR` and the
//! EFA environment (`FI_EFA_USE_DEVICE_RDMA=1`).

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    thread,
    time::{Duration, Instant},
};

use dkv_fabric::{
    DRAM_DEVICE_ID, Desc, Fabric, FabricConfig, MemoryType, Topology, TransferOp, TransferPart,
    TransferStatus,
};

const MIB: usize = 1 << 20;
const CHUNK: usize = 2 * MIB;

fn fabric(prefix: &str) -> std::sync::Arc<Fabric> {
    Fabric::new(FabricConfig {
        name_prefix: prefix.to_owned(),
        devices: vec![0],
        topology: Topology::Single,
        ..FabricConfig::default()
    })
    .expect("a NIXL fabric")
}

#[allow(clippy::cast_possible_truncation)]
fn pattern(i: usize) -> u8 {
    (i % 251) as u8
}

fn serve(port: u16, mib: usize) {
    let fabric = fabric("probe-serve");
    let len = mib * MIB;
    let buf: Vec<u8> = (0..len).map(pattern).collect();
    let addr = buf.as_ptr() as usize;
    fabric.register_dram(addr, len).expect("register");
    let blob = fabric.local_metadata(0).expect("metadata");
    println!(
        "serving {mib} MiB at {addr:#x}, metadata {} B, plugin {:?}",
        blob.len(),
        fabric.active_plugin()
    );
    let listener = TcpListener::bind(("::", port)).expect("bind");
    for stream in listener.incoming() {
        let mut stream = stream.expect("accept");
        let mut hello = Vec::new();
        hello.extend_from_slice(&(blob.len() as u64).to_le_bytes());
        hello.extend_from_slice(&blob);
        hello.extend_from_slice(&(addr as u64).to_le_bytes());
        hello.extend_from_slice(&(len as u64).to_le_bytes());
        stream.write_all(&hello).expect("hello");
        // Held open until the reader is done, so nothing about the peer
        // changes under it.
        let mut sink = [0u8; 1];
        let _ = stream.read(&mut sink);
    }
    drop(buf);
}

fn read_u64(stream: &mut TcpStream) -> u64 {
    let mut b = [0u8; 8];
    stream.read_exact(&mut b).expect("u64");
    u64::from_le_bytes(b)
}

fn wait(handle: &dkv_fabric::MultiHandle) -> Duration {
    let started = Instant::now();
    loop {
        match handle.status().expect("status") {
            TransferStatus::Completed => return started.elapsed(),
            TransferStatus::Failed => panic!("READ failed"),
            TransferStatus::Pending => std::hint::spin_loop(),
        }
        assert!(started.elapsed() < Duration::from_mins(1), "READ hung");
    }
}

#[allow(clippy::cast_precision_loss)]
fn read(peer: &str, reps: usize, sizes: &[usize]) {
    let mut stream = TcpStream::connect(peer).expect("connect");
    let n = usize::try_from(read_u64(&mut stream)).expect("blob len");
    let mut blob = vec![0u8; n];
    stream.read_exact(&mut blob).expect("blob");
    let remote_addr = usize::try_from(read_u64(&mut stream)).expect("addr");
    let remote_len = usize::try_from(read_u64(&mut stream)).expect("len");

    let fabric = fabric("probe-read");
    let mut landing = vec![0u8; remote_len];
    let local_addr = landing.as_mut_ptr() as usize;
    fabric
        .register_dram(local_addr, remote_len)
        .expect("register landing");

    let t = Instant::now();
    let remote = fabric.load_remote(&blob).expect("load_remote");
    println!("load_remote {:.2} ms", t.elapsed().as_secs_f64() * 1e3);

    let post = |len: usize, chunked: bool| {
        let descs: Vec<Desc> = if chunked {
            (0..len)
                .step_by(CHUNK)
                .map(|off| Desc {
                    local_addr: local_addr + off,
                    remote_addr: remote_addr + off,
                    len: CHUNK.min(len - off),
                })
                .collect()
        } else {
            vec![Desc {
                local_addr,
                remote_addr,
                len,
            }]
        };
        let part = TransferPart {
            local_device: 0,
            local_mem: MemoryType::Dram,
            remote: &remote,
            remote_mem: MemoryType::Dram,
            remote_device_id: DRAM_DEVICE_ID,
            descs: &descs,
        };
        let started = Instant::now();
        let handle = fabric
            .post_split(TransferOp::Read, &[part], None)
            .expect("post");
        let posted = started.elapsed();
        (posted, wait(&handle) + posted)
    };

    let (_, first) = post(MIB, false);
    println!(
        "first READ (1 MiB, first contact) {:.2} ms",
        first.as_secs_f64() * 1e3
    );

    for &mib in sizes {
        let len = (mib * MIB).min(remote_len);
        for chunked in [false, true] {
            let mut times: Vec<Duration> = (0..reps).map(|_| post(len, chunked).1).collect();
            times.sort();
            let p50 = times[times.len() / 2];
            println!(
                "{mib:3} MiB {:8}  p50 {:7.3} ms  min {:7.3} ms  {:6.2} GB/s",
                if chunked { "2MiB x N" } else { "1 desc" },
                p50.as_secs_f64() * 1e3,
                times[0].as_secs_f64() * 1e3,
                len as f64 / p50.as_secs_f64() / 1e9
            );
        }
        let bad = (0..len).filter(|&i| landing[i] != pattern(i)).count();
        assert_eq!(bad, 0, "{bad} bytes differ after the READ");
    }
    landing.fill(0);
    drop(fabric);
    thread::sleep(Duration::from_millis(100));
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("serve") => serve(
            args[2].parse().expect("port"),
            args[3].parse().expect("mib"),
        ),
        Some("read") => read(
            &args[2],
            args[3].parse().expect("reps"),
            &args[4..]
                .iter()
                .map(|s| s.parse().expect("mib"))
                .collect::<Vec<_>>(),
        ),
        _ => {
            eprintln!("usage: rdma_probe serve <port> <mib> | read <host:port> <reps> <mib>...");
            std::process::exit(2);
        }
    }
}

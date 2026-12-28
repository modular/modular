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

//! Measures one-sided NIXL READs of GPU memory between two processes: the
//! transfer a GPU-to-GPU embedding pull would make.
//!
//! ```text
//! gpu_probe serve <port> <mib>                        # GPU 0 buffer, registered
//! gpu_probe read <host:port> <reps> <gpu|host> <mib>...
//! ```
//!
//! Both sides need the NIXL environment, a CUDA-enabled libfabric plugin and
//! the `efa_nv_peermem` module. Every READ's bytes are checked.

use std::{
    io::{Read, Write},
    net::{TcpListener, TcpStream},
    time::{Duration, Instant},
};

use cudarc::driver::{CudaContext, DevicePtr};
use dkv_fabric::{
    Desc, Fabric, FabricConfig, MemoryType, Topology, TransferOp, TransferPart, TransferStatus,
};

const MIB: usize = 1 << 20;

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
    let fabric = fabric("gpu-probe-serve");
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();
    let len = mib * MIB;
    let host: Vec<u8> = (0..len).map(pattern).collect();
    let dev = stream.clone_htod(&host).expect("upload");
    stream.synchronize().expect("sync");
    let (ptr, _sync) = dev.device_ptr(&stream);
    let addr = usize::try_from(ptr).expect("a device address");
    fabric.register_vram(0, addr, len).expect("register VRAM");
    let blob = fabric.local_metadata(0).expect("metadata");
    println!(
        "serving {mib} MiB of GPU 0 at {addr:#x}, plugin {:?}",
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
        let mut sink = [0u8; 1];
        let _ = stream.read(&mut sink);
    }
}

fn read_u64(stream: &mut TcpStream) -> u64 {
    let mut b = [0u8; 8];
    stream.read_exact(&mut b).expect("u64");
    u64::from_le_bytes(b)
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn read(peer: &str, reps: usize, dst: &str, sizes: &[usize]) {
    let mut conn = TcpStream::connect(peer).expect("connect");
    let n = usize::try_from(read_u64(&mut conn)).expect("blob len");
    let mut blob = vec![0u8; n];
    conn.read_exact(&mut blob).expect("blob");
    let remote_addr = usize::try_from(read_u64(&mut conn)).expect("addr");
    let remote_len = usize::try_from(read_u64(&mut conn)).expect("len");

    let fabric = fabric("gpu-probe-read");
    let ctx = CudaContext::new(0).expect("CUDA device 0");
    let stream = ctx.default_stream();
    let on_gpu = dst == "gpu";
    let dev_landing = stream
        .alloc_zeros::<u8>(remote_len)
        .expect("device landing");
    let mut host_landing = vec![0u8; if on_gpu { 0 } else { remote_len }];
    let (local_addr, local_mem) = if on_gpu {
        let (ptr, _sync) = dev_landing.device_ptr(&stream);
        let addr = usize::try_from(ptr).expect("a device address");
        fabric
            .register_vram(0, addr, remote_len)
            .expect("register landing VRAM");
        (addr, MemoryType::Vram)
    } else {
        let addr = host_landing.as_mut_ptr() as usize;
        fabric
            .register_dram(addr, remote_len)
            .expect("register landing DRAM");
        (addr, MemoryType::Dram)
    };
    let remote = fabric.load_remote(&blob).expect("load_remote");
    let post = |len: usize| {
        let descs = [Desc {
            local_addr,
            remote_addr,
            len,
        }];
        let part = TransferPart {
            local_device: 0,
            local_mem,
            remote: &remote,
            remote_mem: MemoryType::Vram,
            remote_device_id: 0,
            descs: &descs,
        };
        let started = Instant::now();
        let handle = fabric
            .post_split(TransferOp::Read, &[part], None)
            .expect("post");
        loop {
            match handle.status().expect("status") {
                TransferStatus::Completed => return started.elapsed(),
                TransferStatus::Failed => panic!("READ failed"),
                TransferStatus::Pending => std::hint::spin_loop(),
            }
            assert!(started.elapsed() < Duration::from_mins(1), "READ hung");
        }
    };
    let first = post(MIB);
    println!(
        "GPU 0 -> {dst}: first READ (1 MiB, first contact) {:.2} ms",
        first.as_secs_f64() * 1e3
    );
    for &mib in sizes {
        let len = (mib * MIB).min(remote_len);
        let mut times: Vec<Duration> = (0..reps).map(|_| post(len)).collect();
        times.sort();
        let p50 = times[times.len() / 2];
        let landed = if on_gpu {
            stream.clone_dtoh(&dev_landing).expect("download")
        } else {
            host_landing.clone()
        };
        let bad = (0..len).filter(|&i| landed[i] != pattern(i)).count();
        assert_eq!(bad, 0, "{bad} bytes differ after the READ");
        println!(
            "GPU 0 -> {dst}: {mib:3} MiB  p50 {:7.3} ms  min {:7.3} ms  {:6.2} GB/s  (bytes verified)",
            p50.as_secs_f64() * 1e3,
            times[0].as_secs_f64() * 1e3,
            len as f64 / p50.as_secs_f64() / 1e9
        );
    }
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
            &args[4],
            &args[5..]
                .iter()
                .map(|s| s.parse().expect("mib"))
                .collect::<Vec<_>>(),
        ),
        _ => {
            eprintln!(
                "usage: gpu_probe serve <port> <mib> | read <host:port> <reps> <gpu|host> <mib>..."
            );
            std::process::exit(2);
        }
    }
}

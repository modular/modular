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

//! Times pulls of blobs a producer already holds: version 1 (one connection
//! per pull) against version 2 striped over pooled connections.
//!
//! ```text
//! pull_bench <host:port> <reps> <conc> <mode,...> <key>...
//! ```
//!
//! Each key must already be encoded (ensure it first). A mode is a stripe
//! count for version 2. Prints one line per key and mode: p50 and min latency
//! of `reps` sequential pulls, and the aggregate rate of `conc` concurrent
//! pulls. It measures TCP only: the version 3 RDMA numbers taken with
//! earlier builds cannot be reproduced, since media handles are read only
//! through an engine's transport.

use std::{sync::Arc, time::Duration};

use embedding_pull::{
    Puller, RANGE_LEN, REPLY_LEN, REQ_LEN, VERSION_2, decode_reply_version, encode_request_v2, pull,
};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpStream,
    task::JoinSet,
    time::Instant,
};

const DEADLINE: Duration = Duration::from_secs(10);

/// The producer's compat digest and the blob's size, from a header-only
/// version 2 request.
async fn probe(addr: &str, key: i64) -> ([u8; 32], u64) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let req = encode_request_v2(key, 5_000, 0, 0);
    debug_assert_eq!(req.len(), REQ_LEN + RANGE_LEN);
    stream.write_all(&req).await.expect("write");
    let mut hdr = [0u8; REPLY_LEN];
    stream.read_exact(&mut hdr).await.expect("header");
    let meta = decode_reply_version(VERSION_2, &hdr).expect("ok reply");
    (meta.compat, meta.byte_len().expect("size"))
}

fn report(label: &str, bytes: u64, mut times: Vec<Duration>, conc: usize, wall: Duration) {
    times.sort();
    let p50 = times[times.len() / 2];
    #[allow(clippy::cast_precision_loss)]
    let gbps = |n: u64, t: Duration| n as f64 / t.as_secs_f64() / 1e9;
    println!(
        "  {label:10} p50 {:7.2} ms  min {:7.2} ms  ({:5.2} GB/s)   {conc}x concurrent {:5.2} GB/s",
        p50.as_secs_f64() * 1e3,
        times[0].as_secs_f64() * 1e3,
        gbps(bytes, p50),
        gbps(bytes * conc as u64, wall),
    );
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 6 {
        eprintln!("usage: pull_bench <host:port> <reps> <conc> <mode,...> <key>...");
        std::process::exit(2);
    }
    let addr = args[1].clone();
    let reps: usize = args[2].parse().expect("reps");
    let conc: usize = args[3].parse().expect("conc");
    let modes: Vec<String> = args[4].split(',').map(str::to_owned).collect();
    for key in args[5..].iter().map(|k| k.parse::<i64>().expect("key")) {
        let (compat, bytes) = probe(&addr, key).await;
        #[allow(clippy::cast_precision_loss)]
        let mib = bytes as f64 / f64::from(1 << 20);
        println!("key {key}: {mib:.1} MiB");

        let mut times = Vec::with_capacity(reps);
        pull(&addr, key, &compat, bytes, DEADLINE)
            .await
            .expect("warm v1");
        for _ in 0..reps {
            let t = Instant::now();
            pull(&addr, key, &compat, bytes, DEADLINE)
                .await
                .expect("v1");
            times.push(t.elapsed());
        }
        let started = Instant::now();
        let mut set = JoinSet::new();
        for _ in 0..conc {
            let addr = addr.clone();
            set.spawn(async move { pull(&addr, key, &compat, bytes, DEADLINE).await });
        }
        while let Some(r) = set.join_next().await {
            r.expect("join").expect("v1 concurrent");
        }
        report("v1", bytes, times, conc, started.elapsed());

        for mode in &modes {
            let puller = Arc::new(Puller::new(mode.parse().expect("a stripe count")));
            puller
                .pull(&addr, key, &compat, bytes, DEADLINE)
                .await
                .expect("warm");
            let mut times = Vec::with_capacity(reps);
            for _ in 0..reps {
                let t = Instant::now();
                puller
                    .pull(&addr, key, &compat, bytes, DEADLINE)
                    .await
                    .expect("v2");
                times.push(t.elapsed());
            }
            let wall = concurrent(&puller, &addr, key, compat, bytes, conc).await;
            report(&format!("v2 x{mode}"), bytes, times, conc, wall);
        }
    }
}

/// `conc` concurrent pulls, twice, timing the second: the first may pay for
/// per-pull setup (connections).
async fn concurrent(
    puller: &Arc<Puller>,
    addr: &str,
    key: i64,
    compat: [u8; 32],
    bytes: u64,
    conc: usize,
) -> Duration {
    let mut wall = Duration::ZERO;
    for _ in 0..2 {
        let started = Instant::now();
        let mut set = JoinSet::new();
        for _ in 0..conc {
            let (addr, puller) = (addr.to_owned(), Arc::clone(puller));
            set.spawn(async move { puller.pull(&addr, key, &compat, bytes, DEADLINE).await });
        }
        while let Some(r) = set.join_next().await {
            r.expect("join").expect("v2 concurrent");
        }
        wall = started.elapsed();
    }
    wall
}

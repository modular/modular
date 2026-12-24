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
//! One test per binary: `init_with_default_directive` is process-global.

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    time::Duration,
};

use engine_telemetry::{OtlpTraces, init_with_default_directive, shutdown};

mod common;

#[test]
fn http_traces_export_spans_to_the_traces_endpoint() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
    let endpoint = format!("http://{}/v1/traces", listener.local_addr().unwrap());
    // SAFETY: no other thread runs yet.
    unsafe { std::env::set_var("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", &endpoint) };
    let collector = std::thread::spawn(move || {
        let stream = common::accept_within(&listener, Duration::from_secs(20));
        let mut reader = BufReader::new(stream);
        let mut request_line = String::new();
        reader
            .read_line(&mut request_line)
            .expect("the request line");
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("a header line");
            if line.trim().is_empty() {
                break;
            }
            if let Some((name, value)) = line.split_once(':')
                && name.eq_ignore_ascii_case("content-length")
            {
                length = value.trim().parse().expect("a length");
            }
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).expect("the body");
        reader
            .get_mut()
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
            .expect("the response");
        (request_line.trim().to_owned(), body)
    });

    init_with_default_directive("info", OtlpTraces::Http);
    tracing::info_span!("max.test.span").in_scope(|| {});
    shutdown();

    let (request_line, body) = collector.join().expect("the collector");
    assert_eq!(request_line, "POST /v1/traces HTTP/1.1");
    assert!(
        body.windows(b"max.test.span".len())
            .any(|w| w == b"max.test.span"),
        "the export carries the span"
    );
}

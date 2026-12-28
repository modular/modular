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
//! One test per binary: `install_meter_provider` is process-global.

use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    time::Duration,
};

use engine_telemetry::{
    metrics::{record_num_requests_queued, record_request_itl_ms},
    prometheus::{
        MeterSetup, OtlpMetrics, encode, install_meter_provider, install_meter_provider_with,
        shutdown,
    },
};

mod common;

#[test]
fn the_provider_drops_the_named_metrics_and_pushes_its_resource_without_the_env_headers() {
    let err = install_meter_provider_with(&MeterSetup {
        drop_metrics: vec!["max.no_such_metric".to_owned()],
        ..MeterSetup::default()
    })
    .expect_err("an undeclared metric");
    assert!(err.to_string().contains("max.no_such_metric"), "{err}");

    // SAFETY: no other thread runs yet.
    unsafe { std::env::set_var("OTEL_EXPORTER_OTLP_HEADERS", "x-operator-key=secret") };
    let listener = TcpListener::bind("127.0.0.1:0").expect("a port");
    let endpoint = format!("http://{}/v1/metrics", listener.local_addr().unwrap());
    let collector = std::thread::spawn(move || {
        let stream = common::accept_within(&listener, Duration::from_secs(20));
        let mut reader = BufReader::new(stream);
        let mut headers = Vec::new();
        let mut length = 0;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).expect("a header line");
            if line.trim().is_empty() {
                break;
            }
            let line = line.trim().to_lowercase();
            if let Some(value) = line.strip_prefix("content-length:") {
                length = value.trim().parse().expect("a length");
            }
            headers.push(line);
        }
        let mut body = vec![0; length];
        reader.read_exact(&mut body).expect("the body");
        reader
            .get_mut()
            .write_all(b"HTTP/1.1 200 OK\r\ncontent-length: 0\r\n\r\n")
            .expect("the response");
        (headers, body)
    });
    let setup = MeterSetup {
        otlp: OtlpMetrics::Http(Some(endpoint)),
        drop_metrics: vec!["max_itl".to_owned()],
        resource: vec![("deployment.id".to_owned(), "deployment-7".to_owned())],
    };

    let registry = install_meter_provider_with(&setup).expect("the first install");
    install_meter_provider().expect("an install that names no setup");
    install_meter_provider_with(&setup).expect("the same setup");
    let err = install_meter_provider_with(&MeterSetup::default()).expect_err("another setup");
    assert!(err.to_string().contains("already installed"), "{err}");

    record_request_itl_ms(5.0);
    record_num_requests_queued(7);
    let text = encode(&registry).expect("the registry encodes");
    assert!(text.contains("max_scheduler_num_requests_queued"), "{text}");
    assert!(!text.contains("max_itl"), "{text}");

    shutdown();
    let (headers, body) = collector.join().expect("the collector");
    assert!(headers[0].starts_with("post /v1/metrics"), "{headers:?}");
    assert!(
        !headers.iter().any(|h| h.contains("x-operator-key")),
        "{headers:?}"
    );
    assert!(
        body.windows(b"deployment-7".len())
            .any(|w| w == b"deployment-7"),
        "the push carries the resource attribute"
    );
}

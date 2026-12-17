//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Sample adder worker

use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::Arc;

use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use futures_util::{FutureExt, StreamExt};
use tokio::sync::Notify;

use crate::{invalid_request, register_worker};
use crate::{CascadeValueType, RustWorker, StreamHandler, StreamMode, WorkerError, WorkerResult};

#[derive(Default)]
pub(crate) struct Adder {
    stop: Arc<Notify>,
}

/// Functions to satisfy the RustWorker trait.
// TODO: Can we autogenerate the trait impls with a macro?
impl RustWorker for Adder {
    fn call(&self, method: &str, args: Vec<CascadeValueType>) -> WorkerResult {
        match method {
            "add" => Self::add(args),
            "divide" => Self::divide(args),
            "panic" => panic!("Adder.panic called"),
            "waiting" => Ok(CascadeValueType::Int(WAITING.load(Ordering::SeqCst))),
            "stop" => {
                self.stop.notify_one();
                Ok(CascadeValueType::None)
            }
            other => Err(format!("Adder has no method {other:?}").into()),
        }
    }

    fn stopped(&self) -> BoxFuture<'static, String> {
        let stop = Arc::clone(&self.stop);
        async move {
            stop.notified().await;
            "Adder.stop called".to_owned()
        }
        .boxed()
    }

    fn stream_mode(&self, method: &str) -> StreamMode {
        match method {
            "count" | "panic_stream" | "wait" => StreamMode::Output,
            "echo_stream" | "sum_stream" => StreamMode::InputOutput,
            _ => StreamMode::None,
        }
    }

    fn open_stream(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> Result<Box<dyn StreamHandler>, WorkerError> {
        if !args.is_empty() {
            return Err(format!("{method} takes only a ResultIter argument").into());
        }
        match method {
            "echo_stream" => Ok(Box::new(EchoStream)),
            "sum_stream" => Ok(Box::new(SumStream { total: 0 })),
            other => Err(format!("Adder has no streaming-input method {other:?}").into()),
        }
    }

    fn call_stream_async(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> BoxStream<'static, WorkerResult> {
        match method {
            // Yields nothing; `waiting` counts the ones not yet dropped.
            "wait" => {
                WAITING.fetch_add(1, Ordering::SeqCst);
                futures_util::stream::unfold(Waiting, |waiting| async move {
                    let _waiting = waiting;
                    std::future::pending().await
                })
                .boxed()
            }
            _ => futures_util::stream::iter(self.call_stream(method, args)).boxed(),
        }
    }

    fn call_stream(
        &self,
        method: &str,
        args: Vec<CascadeValueType>,
    ) -> Box<dyn Iterator<Item = WorkerResult> + Send> {
        match method {
            "count" => Self::count(args),
            // Yields 0, then panics mid-stream.
            "panic_stream" => Box::new((0..2).map(|i| {
                assert!(i == 0, "Adder.panic_stream called");
                Ok(CascadeValueType::Int(i))
            })),
            other => Box::new(std::iter::once(Err(format!(
                "Adder has no streaming method {other:?}"
            )
            .into()))),
        }
    }
}

// Core Adder functionality
impl Adder {
    // Example of a worker method that can throw an error
    fn divide(args: Vec<CascadeValueType>) -> WorkerResult {
        let (a, b) = Self::two_ints(&args)?;
        if b == 0 {
            return Err("divide by zero".into());
        }
        Ok(CascadeValueType::Float((a / b) as f64))
    }

    fn add(args: Vec<CascadeValueType>) -> WorkerResult {
        let (a, b) = Self::two_ints(&args)?;
        Ok(CascadeValueType::Int(a + b))
    }

    // Example of a streaming worker method
    // count(n) -> 0, 1, ..., n-1
    fn count(args: Vec<CascadeValueType>) -> Box<dyn Iterator<Item = WorkerResult> + Send> {
        match Self::one_int(&args) {
            Ok(n) => Box::new((0..n).map(|i| Ok(CascadeValueType::Int(i)))),
            Err(e) => Box::new(std::iter::once(Err(e))),
        }
    }

    // Since CascadeValueType is a dynamic-ish type, and we have dynamic dispatch
    // of worker functions, we will always need some runtime type checking.
    fn two_ints(args: &[CascadeValueType]) -> Result<(i64, i64), WorkerError> {
        match args {
            [CascadeValueType::Int(a), CascadeValueType::Int(b)] => Ok((*a, *b)),
            _ => Err(invalid_request("expected exactly two int args")),
        }
    }

    fn one_int(args: &[CascadeValueType]) -> Result<i64, WorkerError> {
        match args {
            [CascadeValueType::Int(n)] => Ok(*n),
            _ => Err(invalid_request("expected exactly one int arg")),
        }
    }
}

static WAITING: AtomicI64 = AtomicI64::new(0);

/// A live `wait` stream.
struct Waiting;

impl Drop for Waiting {
    fn drop(&mut self) {
        WAITING.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Yields each input chunk unchanged.
struct EchoStream;

impl StreamHandler for EchoStream {
    fn on_next(&mut self, chunk: CascadeValueType) -> Vec<WorkerResult> {
        vec![Ok(chunk)]
    }

    fn finish(&mut self) -> Vec<WorkerResult> {
        Vec::new()
    }
}

/// Accumulates int chunks and yields the total once the input closes.
struct SumStream {
    total: i64,
}

impl StreamHandler for SumStream {
    fn on_next(&mut self, chunk: CascadeValueType) -> Vec<WorkerResult> {
        match chunk {
            CascadeValueType::Int(n) => {
                self.total += n;
                Vec::new()
            }
            other => vec![Err(format!("sum_stream expected int chunks, got {other:?}").into())],
        }
    }

    fn finish(&mut self) -> Vec<WorkerResult> {
        vec![Ok(CascadeValueType::Int(self.total))]
    }
}

register_worker!("Adder", |state| {
    if let Some(CascadeValueType::Dict(fields)) = state {
        if let Some(CascadeValueType::Float(seconds)) = fields.get("construct_delay_s") {
            std::thread::sleep(std::time::Duration::from_secs_f64(*seconds));
        }
    }
    Ok(Adder::default())
});

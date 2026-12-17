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
//! Port of `tests/AsyncTokenStreamTest.cpp` from the C++ prototype, plus
//! one tokio-based test for the new `async fn pop()` consumer API.

use std::{sync::Arc, thread};

use engine_core::{AsyncTokenStream, PushTokenError, RequestId, StreamError};

#[test]
fn empty_pop_returns_none() {
    let stream = AsyncTokenStream::new(RequestId(1));
    assert!(stream.try_pop().is_none());
    assert!(!stream.is_done());
}

#[test]
fn push_and_pop() {
    let stream = AsyncTokenStream::new(RequestId(1));
    assert_eq!(stream.push_token(42), Ok(()));
    assert_eq!(stream.push_token(43), Ok(()));

    assert_eq!(stream.try_pop(), Some(42));
    assert_eq!(stream.try_pop(), Some(43));
    assert_eq!(stream.try_pop(), None);
}

#[test]
fn is_done_semantics() {
    let stream = AsyncTokenStream::new(RequestId(1));
    assert_eq!(stream.push_token(10), Ok(()));
    assert_eq!(stream.push_token(20), Ok(()));
    stream.mark_done();

    // is_done() is true, but tokens are still available.
    assert!(stream.is_done());
    assert_eq!(stream.try_pop(), Some(10));
    assert_eq!(stream.try_pop(), Some(20));

    // Now truly empty and done.
    assert_eq!(stream.try_pop(), None);
    assert!(stream.is_done());
}

#[test]
fn drain_all() {
    let stream = AsyncTokenStream::new(RequestId(1));
    for i in 0..10 {
        assert_eq!(stream.push_token(i * 100), Ok(()));
    }
    stream.mark_done();

    let tokens = stream.drain_all();
    assert_eq!(tokens.len(), 10);
    for (i, tok) in tokens.iter().enumerate() {
        assert_eq!(*tok, (i64::try_from(i).unwrap()) * 100);
    }
}

#[test]
fn id_round_trip() {
    let stream = AsyncTokenStream::new(RequestId(42));
    assert_eq!(stream.id(), RequestId(42));
}

#[test]
fn capacity_respected() {
    let stream = AsyncTokenStream::with_capacity(RequestId(1), 4);
    assert_eq!(stream.push_token(1), Ok(()));
    assert_eq!(stream.push_token(2), Ok(()));
    assert_eq!(stream.push_token(3), Ok(()));
    assert_eq!(stream.push_token(4), Ok(()));
    // Buffer full.
    assert_eq!(stream.push_token(5), Err(PushTokenError::Full));

    // Pop one — room for one more.
    assert_eq!(stream.try_pop(), Some(1));
    assert_eq!(stream.push_token(5), Ok(()));
    assert_eq!(stream.push_token(6), Err(PushTokenError::Full)); // full again
}

#[test]
fn concurrent_produce_consume() {
    const N: usize = 10_000;
    let stream = Arc::new(AsyncTokenStream::with_capacity(RequestId(1), 64));

    let producer_stream = Arc::clone(&stream);
    let producer = thread::spawn(move || {
        for i in 0..N {
            loop {
                match producer_stream.push_token(i64::try_from(i).unwrap()) {
                    Ok(()) => break,
                    Err(PushTokenError::Full) => {
                        // Spin until space available.
                        std::hint::spin_loop();
                    }
                    Err(PushTokenError::Closed) => panic!("stream closed before producer finished"),
                }
            }
        }
        producer_stream.mark_done();
    });

    let mut received: Vec<i64> = Vec::with_capacity(N);
    loop {
        if let Some(tok) = stream.try_pop() {
            received.push(tok);
        } else if stream.is_done() {
            while let Some(tok) = stream.try_pop() {
                received.push(tok);
            }
            break;
        } else {
            std::hint::spin_loop();
        }
    }

    producer.join().unwrap();

    assert_eq!(received.len(), N);
    for (i, tok) in received.iter().enumerate() {
        assert_eq!(*tok, i64::try_from(i).unwrap());
    }
}

#[test]
fn push_rejected_after_mark_done() {
    let stream = AsyncTokenStream::new(RequestId(1));
    assert_eq!(stream.push_token(10), Ok(()));
    stream.mark_done();
    // After mark_done, no further pushes should succeed — even though
    // the ring has plenty of room. (Divergence from C++ AsyncTokenStream.)
    assert_eq!(stream.push_token(20), Err(PushTokenError::Closed));
    // Existing tokens still drain normally.
    assert_eq!(stream.try_pop(), Some(10));
    assert_eq!(stream.try_pop(), None);
}

#[test]
fn fail_sets_error_and_marks_done() {
    let stream = AsyncTokenStream::new(RequestId(1));
    assert_eq!(stream.push_token(10), Ok(()));
    stream.fail(StreamError::InvalidGrammar("bad grammar".into()));

    assert!(stream.is_done());
    // Buffered tokens still drain before the consumer observes the error.
    assert_eq!(stream.try_pop(), Some(10));
    assert_eq!(stream.try_pop(), None);
    assert_eq!(
        stream.error(),
        Some(&StreamError::InvalidGrammar("bad grammar".into()))
    );
}

#[test]
fn first_fail_wins() {
    let stream = AsyncTokenStream::new(RequestId(2));
    stream.fail(StreamError::GrammarEnforcementFailed("dead state".into()));
    stream.fail(StreamError::InvalidGrammar("second".into()));
    assert_eq!(
        stream.error(),
        Some(&StreamError::GrammarEnforcementFailed("dead state".into()))
    );
}

#[test]
fn error_is_none_on_normal_completion() {
    let stream = AsyncTokenStream::new(RequestId(3));
    stream.mark_done();
    assert!(stream.error().is_none());
}

#[tokio::test]
async fn async_pop_resolves_on_push() {
    let stream = Arc::new(AsyncTokenStream::new(RequestId(7)));

    // Spawn the producer to push after a short delay. `pop().await`
    // should wake up via tokio::sync::Notify.
    let producer_stream = Arc::clone(&stream);
    let producer = tokio::spawn(async move {
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        assert_eq!(producer_stream.push_token(123), Ok(()));
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        assert_eq!(producer_stream.push_token(456), Ok(()));
        producer_stream.mark_done();
    });

    assert_eq!(stream.pop().await, Some(123));
    assert_eq!(stream.pop().await, Some(456));
    // After mark_done + drained ring, pop returns None.
    assert_eq!(stream.pop().await, None);

    producer.await.unwrap();
}

/// The error cannot tell the extend bound's failure from a recompute
/// deadline, so its own reason stays `closed`; the failing sites pass theirs.
#[test]
fn kv_admission_exhausted_still_terminates_as_closed() {
    assert_eq!(
        StreamError::KvAdmissionExhausted.termination_reason(),
        engine_telemetry::metrics::StreamTerminationReason::Closed
    );
}

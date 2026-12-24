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
//! Maps `result_id` to its published handle (`Result` or `ResultIter`).
//!
//! `call_method` publishes the handle before it returns the id, so a take
//! never waits. The value or stream items then travel on that handle's own
//! wake fd.

use std::collections::HashMap;
use std::sync::Mutex;

use pyo3::exceptions::PyKeyError;
use pyo3::{PyErr, PyResult};

use crate::result::ResultHandle;
use crate::result_iter::ResultIterHandle;

/// Scalar and streaming handles live in separate maps, so a take of the
/// wrong kind cannot consume the other kind's handle.
pub struct ResultBridge {
    results: Mutex<HashMap<String, ResultHandle>>,
    streams: Mutex<HashMap<String, ResultIterHandle>>,
}

impl ResultBridge {
    pub fn new() -> Self {
        ResultBridge {
            results: Mutex::new(HashMap::new()),
            streams: Mutex::new(HashMap::new()),
        }
    }

    pub fn publish_result(&self, result_id: String, handle: ResultHandle) {
        self.results.lock().unwrap().insert(result_id, handle);
    }

    pub fn publish_stream(&self, result_id: String, handle: ResultIterHandle) {
        self.streams.lock().unwrap().insert(result_id, handle);
    }

    /// Drops the handle of a call nobody took. A stream's receiver goes with
    /// it so the producer stops instead of filling the channel.
    pub fn discard(&self, result_id: &str) {
        self.results.lock().unwrap().remove(result_id);
        if let Some(stream) = self.streams.lock().unwrap().remove(result_id) {
            stream.drop_receiver();
        }
    }

    pub fn take_result(&self, result_id: &str) -> PyResult<ResultHandle> {
        let handle = self.results.lock().unwrap().remove(result_id);
        handle.ok_or_else(|| {
            if self.streams.lock().unwrap().contains_key(result_id) {
                key_error(format!("{result_id:?} is a streaming result; use stream_result"))
            } else {
                not_found(result_id)
            }
        })
    }

    pub fn take_stream(&self, result_id: &str) -> PyResult<ResultIterHandle> {
        let handle = self.streams.lock().unwrap().remove(result_id);
        handle.ok_or_else(|| {
            if self.results.lock().unwrap().contains_key(result_id) {
                key_error(format!("{result_id:?} is a scalar result; use get_result"))
            } else {
                not_found(result_id)
            }
        })
    }
}

fn key_error(message: String) -> PyErr {
    PyKeyError::new_err(message)
}

fn not_found(result_id: &str) -> PyErr {
    key_error(format!("unknown or already taken result id: {result_id:?}"))
}

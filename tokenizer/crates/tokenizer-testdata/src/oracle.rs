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
//! Driver for `testdata/oracle/hf_oracle.py`.
//!
//! A long-lived subprocess answering one JSON request per line, so a differential pays
//! the model load once.
//!
//! An `error` response needs its fault attributed: a per-input refusal is data the caller
//! may assert against, a missing dependency silently disables every case, so it fails.

use std::{
    io::{BufRead, BufReader, Write},
    process::{Child, ChildStdin, ChildStdout, Command, Stdio},
};

use serde_json::Value;

pub struct Oracle {
    child: Child,
    stdin: ChildStdin,
    stdout: BufReader<ChildStdout>,
    next_id: usize,
    ready: Value,
}

impl Oracle {
    /// Waits for the readiness line. `None` when it cannot start or the model fails to load.
    pub fn start(script: &str, repo: &str) -> Option<Self> {
        Self::start_with(script, &["--model", repo])
    }

    /// For an oracle answering a question no checkpoint is involved in, so there is no
    /// model to name.
    pub fn start_with(script: &str, args: &[&str]) -> Option<Self> {
        let python =
            std::env::var("TOKENIZER_PARITY_PYTHON").unwrap_or_else(|_| "python3".to_string());
        let mut child = Command::new(python)
            .arg(crate::oracle_dir().join(script))
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::inherit())
            .spawn()
            .ok()?;
        let stdin = child.stdin.take()?;
        let stdout = child.stdout.take()?;
        let mut oracle = Self {
            child,
            stdin,
            stdout: BufReader::new(stdout),
            next_id: 0,
            ready: Value::Null,
        };
        let mut line = String::new();
        oracle.stdout.read_line(&mut line).ok()?;
        let ready: Value = serde_json::from_str(&line).ok()?;
        ready.get("ready").and_then(Value::as_bool)?;
        oracle.ready = ready;
        Some(oracle)
    }

    /// The readiness line, which carries whatever the script wants to report about the
    /// interpreter it answers from.
    pub fn ready(&self) -> &Value {
        &self.ready
    }

    pub fn encode_maybe(&mut self, mut req: Value) -> Option<Vec<u32>> {
        let resp = self.request(&mut req);
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            self.fail_if_environmental(err);
            return None;
        }
        let ids = resp
            .get("ids")
            .and_then(Value::as_array)
            .unwrap_or_else(|| panic!("oracle response has neither ids nor error: {resp}"));
        Some(
            ids.iter()
                .filter_map(|v| v.as_u64().map(|n| n as u32))
                .collect(),
        )
    }

    /// jinja2 powers `apply_chat_template`, so its absence takes out every chat case.
    fn fail_if_environmental(&self, err: &str) {
        assert!(
            !(err.contains("jinja2")
                || err.contains("to be installed")
                || err.contains("No module named")),
            "oracle environment error: parity cannot run, install the missing dependency \
             (see tokenizer/testdata/README.md): {err}"
        );
    }

    pub fn decode(&mut self, ids: &[u32], skip_special_tokens: bool) -> Option<String> {
        let mut req = serde_json::json!({
            "kind": "decode",
            "ids": ids,
            "skip_special_tokens": skip_special_tokens,
        });
        let resp = self.request(&mut req);
        // A decode has no per-input refusal, and `None` once made one look like a clean
        // sweep.
        if let Some(err) = resp.get("error").and_then(Value::as_str) {
            panic!("oracle decode failed: {err}");
        }
        resp.get("text").and_then(Value::as_str).map(str::to_string)
    }

    /// A broken pipe, dead oracle, or id desync would mispair every later response, so those
    /// panic rather than degrade into uncompared cases.
    pub fn request(&mut self, req: &mut Value) -> Value {
        self.next_id += 1;
        req["id"] = serde_json::json!(self.next_id);
        writeln!(self.stdin, "{req}").expect("write request to oracle stdin");
        self.stdin.flush().expect("flush oracle stdin");
        let mut line = String::new();
        let n = self
            .stdout
            .read_line(&mut line)
            .expect("read oracle response line");
        assert!(
            n > 0,
            "oracle closed stdout before responding to request {}",
            self.next_id
        );
        let resp: Value = serde_json::from_str(&line).expect("oracle response is valid JSON");
        assert_eq!(
            resp.get("id").and_then(Value::as_u64),
            Some(self.next_id as u64),
            "oracle response id desynchronized at request {}",
            self.next_id
        );
        resp
    }
}

impl Drop for Oracle {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

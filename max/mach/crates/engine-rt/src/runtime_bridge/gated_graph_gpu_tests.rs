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
//! A captured graph that waits on a host flag, replayed behind gated host
//! tasks: the spec executors' grammar-bitmask gate. The graph keeps the value
//! its payload held at capture, so only a reset in stream order can close the
//! gate again between replays.
//!
//! Run with `//max/mach/crates/engine-rt:gated_graph_gpu_test`, which builds the
//! test MEF.

use std::{
    path::PathBuf,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::Duration,
};

use engine_core::RuntimeBridge as _;

use super::{gpu_tests::assert_backend_arm, *};

/// Elements in `gated_wait_gpu.mef`'s host buffer and output.
const N: usize = 4096;
const SHAPE: [i64; 1] = [4096];
const KEY: u64 = 7;
const REPLAYS: i32 = 5;
const HELD: Duration = Duration::from_millis(250);

fn gated_wait_mef() -> PathBuf {
    let dir = std::env::var_os("MACH_TEST_MEFS_DIR").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../bazel-bin/max/mach/tools/test-mefs")
        },
        PathBuf::from,
    );
    dir.join("gated_wait_gpu.mef")
}

fn within(timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let until = std::time::Instant::now() + timeout;
    loop {
        if done() {
            return true;
        }
        if std::time::Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}

fn read_output(rt: &mut RuntimeBridge, output: &TensorHandle) -> Vec<i32> {
    let host = rt.copy_tensor_to_host(output);
    // SAFETY: the host copy holds the output's `N` int32 values.
    let bytes = unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), N * 4) };
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| i32::from_ne_bytes(*word))
        .collect()
}

/// Fills the pad's `N` int32 values with `value`.
///
/// # Safety
/// `host` must address at least `N` int32 values no copy is reading.
unsafe fn fill(host: usize, value: i32) {
    // SAFETY: the caller vouches for the range.
    let bytes = unsafe { std::slice::from_raw_parts_mut(host as *mut u8, N * 4) };
    for word in bytes.as_chunks_mut::<4>().0 {
        *word = value.to_ne_bytes();
    }
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:gated_graph_gpu_test"]
#[allow(clippy::too_many_lines)]
fn a_captured_gate_recloses_on_every_replay() {
    crate::ensure_mojo_jit_lib_paths();
    let mef = gated_wait_mef();
    assert!(mef.is_file(), "{} is missing", mef.display());
    let mut rt = RuntimeBridge::open(&[0]).expect("a runtime on GPU 0");
    assert_backend_arm(&rt);
    let compiled = rt.load_mef(mef.to_str().expect("a UTF-8 path"));
    let model = rt.init_mef(&compiled);

    let flag = rt.alloc_completion_flag();
    assert!(!flag.is_null(), "completion flag");
    rt.signal_completion_flag(flag, 1);
    let mut payload = [flag as i64, 1_i64];
    let pad = rt
        .alloc_host_pad(N * size_of::<i32>(), 0)
        .expect("a pinned host pad");
    // SAFETY: the pad holds at least `N` int32 values and no copy reads it yet.
    unsafe { std::ptr::write_bytes(pad.host_ptr(), 0, N * size_of::<i32>()) };
    let scratch = {
        let zeros = vec![0_u8; N * size_of::<i32>()];
        rt.upload_to_gpu("scratch", &zeros, &SHAPE, Dtype::Int32)
    };

    let mut inputs = rt.create_input_map(3);
    // SAFETY: `payload` and the pad outlive the map and every replay of it.
    unsafe {
        rt.wire_scalar_slot(
            &mut inputs,
            0,
            payload.as_mut_ptr().cast(),
            &[2],
            Dtype::Int64,
        );
        rt.wire_scalar_slot(&mut inputs, 1, pad.host_ptr(), &SHAPE, Dtype::Int32);
    }
    rt.wire_slot(&mut inputs, 2, &scratch);
    let mut outputs = rt.capture_graph_with(0, &model, KEY, &mut inputs);
    rt.synchronize_devices();
    let output = rt.get_tensor_from_map(&mut outputs, "output0");
    assert!(!output.is_null(), "the capture has no output0");

    for replay in 1..=REPLAYS {
        let (finish, finish_rx) = mpsc::channel::<()>();
        let started = Arc::new(AtomicBool::new(false));
        let started_in_task = Arc::clone(&started);
        let host = pad.host_ptr() as usize;
        let task: HostTask = Box::new(move || {
            started_in_task.store(true, Ordering::SeqCst);
            let _ = finish_rx.recv();
            // SAFETY: the pad outlives the task, and the graph reads it only
            // after the task signals.
            unsafe { fill(host, replay) };
        });
        assert!(
            rt.enqueue_gated_host_task(flag, 1, task).is_ok(),
            "replay {replay}: the backend refused the host task"
        );
        rt.replay_graph_with(u64::try_from(replay).unwrap(), &model, KEY, &mut inputs);
        let after = rt.event_create();
        rt.event_record(&after);
        assert!(
            within(Duration::from_secs(30), || started.load(Ordering::SeqCst)),
            "replay {replay}: the task never started"
        );
        assert!(
            !within(HELD, || rt.event_is_ready(&after)),
            "replay {replay}: the captured wait passed before the task signalled"
        );
        finish.send(()).expect("the task is waiting");
        assert!(
            within(Duration::from_secs(30), || rt.event_is_ready(&after)),
            "replay {replay}: the captured wait never passed"
        );
        let got = read_output(&mut rt, &output);
        let wrong = got.iter().filter(|&&v| v != replay).count();
        assert_eq!(
            wrong, 0,
            "replay {replay}: {wrong} of {N} elements are not the task's write"
        );
    }

    // The control: with no gated task in between the flag stays signalled, so
    // a replay passes the wait at once and copies whatever the host holds.
    // SAFETY: no copy reads the pad, since the device is idle.
    unsafe { fill(pad.host_ptr() as usize, -1) };
    rt.replay_graph_with(0, &model, KEY, &mut inputs);
    let after = rt.event_create();
    rt.event_record(&after);
    assert!(
        within(HELD, || rt.event_is_ready(&after)),
        "a replay with no gated task held, so the held replays prove nothing"
    );
    assert!(read_output(&mut rt, &output).iter().all(|&v| v == -1));
    rt.synchronize_devices();
    drop(pad);
}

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
//! Run with `//max/mach/crates/engine-rt:driver_gpu_test`, which builds the test
//! MEF.

use std::{ffi::c_void, io::Write as _, path::PathBuf, ptr};

use engine_core::{DeviceHandle, Dtype, RuntimeBridge as _, TensorHandle};
use max_sys::{M_DriverStreamNativeHandle, M_getTensorDevice};
use max_sys_internal::m_ext_device_stream_handle;

use super::{Buffer, Device, DriverError, Stream, check};
use crate::{RuntimeBridge, graph_input_stager::as_bytes};

/// Matrix side of `ordering_matmul_gpu.mef`. With its `CHAIN` of products, a
/// launch runs far longer than the host takes to enqueue the next.
const N: usize = 8192;
const LAUNCHES_AHEAD_OF_COPY: usize = 3;
const REPLAY_KEY: u64 = 1;

#[derive(Clone, Copy, PartialEq, Eq)]
enum CopyQueue {
    Shared,
    Private,
}

/// How the launches the copy must follow reach the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Launch {
    /// `M_executeModelSync`.
    Sync,
    /// The shim's async execute, then its await.
    Async,
    /// Replays of a graph captured on zeros, run on ones.
    Replay,
}

struct ReadBack {
    /// Elements not equal to `N`.
    stale: usize,
    total: usize,
    first_stale: Option<(usize, f32)>,
}

impl ReadBack {
    #[allow(clippy::cast_precision_loss)]
    fn stale_fraction(&self) -> f64 {
        self.stale as f64 / self.total as f64
    }
}

fn ordering_mef() -> PathBuf {
    let dir = std::env::var_os("MACH_TEST_MEFS_DIR").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../../bazel-bin/max/mach/tools/test-mefs")
        },
        PathBuf::from,
    );
    dir.join("ordering_matmul_gpu.mef")
}

/// Also writes to Bazel's undeclared outputs: the per-process runner hides a
/// passing test's log, and the stale fraction is worth keeping.
fn record(line: &str) {
    eprintln!("{line}");
    if let Some(dir) = std::env::var_os("TEST_UNDECLARED_OUTPUTS_DIR") {
        let path = PathBuf::from(dir).join("driver_gpu_tests.txt");
        if let Ok(mut file) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
        {
            let _ = writeln!(file, "{line}");
        }
    }
}

/// On the default driver build, a tensor's context shares `view_stream`'s
/// queue exactly when it is the device's shared context.
fn on_shared_queue(tensor: &TensorHandle, view_stream: &Stream) -> bool {
    // SAFETY: `tensor` is live; the device handle is owned and freed by the
    // wrapper, and the shim only reads it.
    let tensor_queue = unsafe {
        let device = DeviceHandle::new(M_getTensorDevice(tensor.as_ptr()));
        m_ext_device_stream_handle(device.as_ptr())
    };
    let mut native: *mut c_void = ptr::null_mut();
    // SAFETY: `view_stream` is live and `native` is a valid out-pointer.
    let status = unsafe { M_DriverStreamNativeHandle(view_stream.0.as_ptr(), &raw mut native) };
    check("M_DriverStreamNativeHandle", status).expect("native queue handle");
    tensor_queue != 0 && tensor_queue == native as u64
}

/// Launches the MEF repeatedly without host synchronization, then copies the
/// last output on `queue` and synchronizes only that stream.
///
/// The pinned buffer and private stream are created before any launch, so
/// neither creation can wait on the launches.
#[allow(clippy::cast_possible_wrap, clippy::cast_precision_loss)]
fn read_back_after_launches(
    queue: CopyQueue,
    launch: Launch,
    after: impl FnOnce(&mut RuntimeBridge, &TensorHandle, &TensorHandle, &Stream),
) -> ReadBack {
    crate::ensure_mojo_jit_lib_paths();
    let mef = ordering_mef();
    assert!(mef.is_file(), "{} is missing", mef.display());

    let mut bridge = RuntimeBridge::open(&[0]).expect("a runtime on GPU 0");
    let bytes = N * N * size_of::<f32>();
    let (pinned, private) = {
        let device = bridge
            .driver_devices()
            .expect("an initialized runtime opens the C interface")
            .device(0);
        let pinned = Buffer::pinned_host(device, bytes as u64).expect("pinned buffer");
        let private =
            (queue == CopyQueue::Private).then(|| Stream::create(device).expect("private stream"));
        (pinned, private)
    };
    let host = pinned.address().expect("pinned address");
    let compiled = bridge.load_mef(mef.to_str().expect("a UTF-8 path"));
    let model = bridge.init_mef(&compiled);

    let ones = vec![1.0_f32; N * N];
    let input = bridge.upload_to_gpu(
        "input0",
        as_bytes(&ones),
        &[N as i64, N as i64],
        Dtype::Float32,
    );

    // Keeping every output alive stops a finished output's memory, already
    // holding the fill, from being reused for a later one.
    let mut outputs = Vec::with_capacity(LAUNCHES_AHEAD_OF_COPY + 1);
    if launch == Launch::Replay {
        // Captured on zeros, whose output is zeros, so only a replay on ones
        // writes the fill.
        let zeros = vec![0.0_f32; N * N];
        let captured_input = bridge.upload_to_gpu(
            "input0",
            as_bytes(&zeros),
            &[N as i64, N as i64],
            Dtype::Float32,
        );
        let mut inputs = bridge.create_input_map(1);
        bridge.wire_slot(&mut inputs, 0, &captured_input);
        outputs.push(bridge.capture_graph_with(0, &model, REPLAY_KEY, &mut inputs));
        bridge.copy_to_tensor(&captured_input, as_bytes(&ones));
        for batch in 0..=LAUNCHES_AHEAD_OF_COPY {
            bridge.replay_graph_with(batch as u64, &model, REPLAY_KEY, &mut inputs);
        }
    } else {
        for batch in 0..=LAUNCHES_AHEAD_OF_COPY {
            let mut inputs = bridge.create_input_map(1);
            bridge.wire_slot(&mut inputs, 0, &input);
            outputs.push(if launch == Launch::Sync {
                bridge.execute_model_with(batch as u64, &model, &mut inputs)
            } else {
                let pending = bridge.execute_model_async_with(&model, &mut inputs);
                bridge.await_async_results(pending)
            });
        }
    }
    let last = outputs.last_mut().expect("at least one launch");
    let output = bridge.get_tensor_from_map(last, "output0");
    assert!(!output.is_null(), "the launch has no output0");

    let view = bridge
        .driver_view(&output)
        .expect("a view of the launch's output");
    assert_eq!(view.bytes, bytes);
    let copy_stream = private.as_ref().unwrap_or(view.stream);
    let src = view.range(0, view.bytes).expect("the whole output");
    // SAFETY: `host` holds `view.bytes` pinned bytes; the stream is
    // synchronized below, before the output or the pad is released.
    unsafe {
        copy_stream
            .copy_buffer_to_host(host, src)
            .expect("enqueue the copy");
    }
    copy_stream
        .synchronize()
        .expect("synchronize the copy's stream");

    // SAFETY: the copy into `host` completed, and `pinned` keeps it alive.
    let got = unsafe { std::slice::from_raw_parts(host.cast::<f32>(), N * N) };
    // Exact in float32, so compare bits.
    let want = N as f32;
    let is_stale = |v: &f32| v.to_bits() != want.to_bits();
    let read_back = ReadBack {
        stale: got.iter().filter(|v| is_stale(v)).count(),
        total: got.len(),
        first_stale: got.iter().position(is_stale).map(|i| (i, got[i])),
    };

    view.stream.synchronize().expect("drain MAX's queue");
    record(&format!(
        "{queue}, {launch:?}: stale {} of {} ({:.2}%), first {:?}",
        read_back.stale,
        read_back.total,
        read_back.stale_fraction() * 100.0,
        read_back.first_stale,
        queue = match queue {
            CopyQueue::Shared => "shared queue",
            CopyQueue::Private => "private stream (control)",
        },
    ));
    // An owned handle, so `after` can borrow the bridge mutably.
    let device = Device::accelerator(0).expect("device 0");
    let shared = device.stream().expect("the shared queue");
    after(&mut bridge, &input, &output, &shared);
    read_back
}

fn assert_fresh(read_back: &ReadBack) {
    assert_eq!(
        read_back.stale, 0,
        "{} of {} elements are not {N}; first stale {:?}",
        read_back.stale, read_back.total, read_back.first_stale,
    );
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:driver_gpu_test"]
fn capi_copy_orders_after_async_execute() {
    assert_fresh(&read_back_after_launches(
        CopyQueue::Shared,
        Launch::Async,
        |_, _, _, _| {},
    ));
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:driver_gpu_test"]
fn capi_copy_orders_after_graph_replay() {
    assert_fresh(&read_back_after_launches(
        CopyQueue::Shared,
        Launch::Replay,
        |_, _, _, _| {},
    ));
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:driver_gpu_test"]
fn capi_copy_orders_after_graph_write() {
    let read_back = read_back_after_launches(
        CopyQueue::Shared,
        Launch::Sync,
        |bridge, input, output, view_stream| {
            assert!(
                on_shared_queue(output, view_stream),
                "the launch's output lives on a context other than the device's shared one"
            );
            assert!(
                on_shared_queue(input, view_stream),
                "an uploaded tensor lives on a context other than the device's shared one"
            );
            let on_host = bridge.copy_tensor_to_host(output);
            assert!(matches!(
                bridge.driver_view(&on_host),
                Err(DriverError::View { .. })
            ));
        },
    );
    assert_fresh(&read_back);
}

/// Keeps `capi_copy_orders_after_graph_write` meaningful: if an unordered copy
/// stops seeing stale bytes, the launches no longer outrun the host; grow
/// `CHAIN` or `LAUNCHES_AHEAD_OF_COPY`.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:driver_gpu_test"]
fn control_private_stream_copy_sees_stale_bytes() {
    let read_back = read_back_after_launches(CopyQueue::Private, Launch::Sync, |_, _, _, _| {});
    assert!(
        read_back.stale > 0,
        "a copy on a private stream read the finished output, so the ordering \
         test cannot tell ordered from unordered copies"
    );
}

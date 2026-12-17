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
//! Single-GPU `RuntimeBridge` paths no other test reaches on a device. A
//! host-signalled `Gate` makes a wrong order show deterministically, not by
//! timing.

use std::{
    ffi::c_void,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    time::{Duration, Instant},
};

use engine_core::RuntimeBridge as _;

use super::*;

/// How long a test watches for gated work that must not have run.
const HELD: Duration = Duration::from_millis(250);

/// Fails a runtime that did not open the driver C interface.
pub(super) fn assert_backend_arm(rt: &RuntimeBridge) {
    assert!(
        rt.driver_devices().is_some(),
        "the runtime did not open the driver C interface"
    );
}

fn one_gpu_bridge() -> RuntimeBridge {
    let rt = RuntimeBridge::open(&[0]).expect("a runtime on GPU 0");
    assert_backend_arm(&rt);
    rt
}

fn driver(rt: &RuntimeBridge) -> &DriverDevices {
    rt.driver_devices().expect("an initialized runtime")
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn allocator_memory_info_matches_the_driver() {
    let rt = one_gpu_bridge();
    let (total, free) = driver(&rt)
        .device(0)
        .allocator_memory_info()
        .expect("allocator memory figures");
    assert!(total > 0);
    assert_eq!(rt.total_gpu_memory_bytes_on(0) as u64, total);
    assert_eq!(rt.free_gpu_memory_bytes_on(0) as u64, free.unwrap_or(0));
}

/// The memory ledger and the launch gate read these.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn alloc_stats_report_live_bytes_and_reset_peaks() {
    let mut rt = one_gpu_bridge();
    let _held = upload(&mut rt, "alloc_stats", &vec![0; 1 << 20]);
    let stats = rt
        .alloc_stats_on(0)
        .expect("allocation statistics on GPU 0");
    assert!(
        stats.live_bytes > 0,
        "no live bytes with a tensor held: {stats:?}"
    );
    rt.reset_alloc_peaks_on(0);
    let reset = rt
        .alloc_stats_on(0)
        .expect("allocation statistics after a reset");
    assert_eq!(reset.peak_live_bytes, reset.live_bytes, "{reset:?}");
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn max_single_allocation_is_reported() {
    let rt = one_gpu_bridge();
    let cap = rt
        .max_single_allocation_bytes_on(0)
        .expect("a single-allocation cap");
    assert!(cap > 0);
}

/// The boot reads the cap through the trait object, which must forward to the
/// bridge's own query rather than the trait's `None`.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn max_single_allocation_reaches_the_trait_object() {
    let rt = one_gpu_bridge();
    let own = rt.max_single_allocation_bytes_on(0);
    assert!(own.is_some());
    let bridge: &dyn engine_core::RuntimeBridge = &rt;
    assert_eq!(bridge.max_single_allocation_bytes_on(0), own);
}

// TODO(HWB-1202): remove once the runtime's free-memory reading
// reflects its allocations.
/// The boot sets the override through the trait object, which must forward to
/// the bridge's own setter rather than the trait's no-op.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn device_resident_bytes_reaches_the_trait_object() {
    let mut rt = one_gpu_bridge();
    let total = rt.total_gpu_memory_bytes_on(0);
    let resident = total / 4;
    let bridge: &mut dyn engine_core::RuntimeBridge = &mut rt;
    bridge.set_device_resident_bytes(u64::try_from(resident).expect("fits"));
    assert_eq!(bridge.free_gpu_memory_bytes_on(0), total - resident);
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn sm_count_matches_the_driver() {
    let rt = one_gpu_bridge();
    let count = driver(&rt)
        .device(0)
        .multiprocessor_count()
        .expect("a multiprocessor count");
    assert!(count > 0);
    assert_eq!(rt.gpu_sm_count(), usize::try_from(count).expect("positive"));
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn stream_handle_is_reported() {
    let rt = one_gpu_bridge();
    assert_ne!(rt.compute_stream_handle(0), 0);
}

fn pattern(seed: u64, i: u64) -> u8 {
    // Aperiodic, so a range copy at the wrong offset cannot match by chance.
    #[allow(clippy::cast_possible_truncation)]
    let byte = (i
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(seed.wrapping_mul(0x1234_5678_9ABC_DEF1))
        >> 56) as u8;
    byte
}

fn upload(rt: &mut RuntimeBridge, name: &str, bytes: &[u8]) -> TensorHandle {
    let len = i64::try_from(bytes.len()).expect("a small tensor");
    rt.upload_to_gpu(name, bytes, &[len], Dtype::Uint8)
}

fn read_back(rt: &mut RuntimeBridge, tensor: &TensorHandle, len: usize) -> Vec<u8> {
    let host = rt.copy_tensor_to_host(tensor);
    // SAFETY: the host copy holds the tensor's `len` bytes.
    unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), len).to_vec() }
}

/// Returns the mismatch count and the first mismatch index.
fn mismatches(got: &[u8], want: &[u8]) -> (usize, Option<usize>) {
    let mut count = 0;
    let mut first = None;
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        if g != w {
            count += 1;
            first.get_or_insert(i);
        }
    }
    (count, first)
}

/// Holds a device's compute stream until the host signals a C interface flag
/// waited on there.
pub(super) struct Stall(crate::driver::CompletionFlag);

impl Stall {
    pub(super) fn go(&self) {
        self.0.signal(1).expect("signal the stall's flag");
    }
}

impl Drop for Stall {
    /// Opens, so a failed assertion cannot leave the stream stalled; dropping
    /// a C interface flag then waits for the device.
    fn drop(&mut self) {
        self.go();
    }
}

/// Stalls `device`'s compute stream until the returned guard opens.
pub(super) fn stall(rt: &mut RuntimeBridge, device: usize) -> Stall {
    let driver = driver(rt);
    let flag =
        crate::driver::CompletionFlag::new(driver.device(device)).expect("a completion flag");
    driver
        .stream(device)
        .wait_flag(&flag, 1)
        .expect("the stall is enqueued");
    Stall(flag)
}

/// Holds device 0's compute stream until `flag`, from
/// [`RuntimeBridge::alloc_completion_flag`], holds `value`.
fn wait_on_flag(rt: &RuntimeBridge, flag: *mut c_void, value: u64) {
    let flags = rt
        .inner
        .runtime
        .flags
        .as_ref()
        .expect("an initialized runtime");
    flags.wait(flag, value).expect("the wait is enqueued");
}

/// Holds device 0's compute stream until the host opens it. Dropping opens and
/// drains, so a failed assertion cannot leave the stream stalled or free a
/// buffer held work still uses.
struct Gate {
    stall: Stall,
    gpu: *mut max_sys::M_Device,
}

impl Gate {
    fn close(rt: &mut RuntimeBridge) -> Self {
        let gpu = rt.inner.runtime.devices.gpu_at(0).as_ptr();
        Self {
            stall: stall(rt, 0),
            gpu,
        }
    }

    fn open(&self) {
        self.stall.go();
    }
}

impl Drop for Gate {
    fn drop(&mut self) {
        self.open();
        // Errors are ignored: this may run while a failed assertion unwinds.
        // SAFETY: the runtime that owns `gpu` is declared before the gate, so
        // it outlives it.
        unsafe {
            let status = max_sys::M_newStatus();
            max_sys::M_synchronizeDevice(self.gpu, status);
            max_sys::M_freeStatus(status);
        }
    }
}

/// Polls until `done` or `timeout`; returns whether `done` held.
fn within(timeout: Duration, mut done: impl FnMut() -> bool) -> bool {
    let until = Instant::now() + timeout;
    loop {
        if done() {
            return true;
        }
        if Instant::now() >= until {
            return false;
        }
        std::thread::sleep(Duration::from_micros(200));
    }
}

/// Odd offsets and lengths from two sources; the gaps must stay untouched.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn copy_tensor_ranges_lands_every_piece() {
    const LEN: usize = 1 << 20;
    const SENTINEL: u8 = 0xA5;
    // (source, source offset, destination offset, bytes), disjoint with gaps.
    const PIECES: [(usize, usize, usize, usize); 6] = [
        (0, 0, 0, 4096),
        (1, 12_345, 4097, 1),
        (0, 100_003, 20_000, 65_537),
        (1, 500_000, 131_072, 300_000),
        (0, 999_999, 600_000, 40_000),
        (1, LEN - 777, LEN - 777, 777),
    ];
    let mut rt = one_gpu_bridge();
    let hosts: [Vec<u8>; 2] =
        [1, 2].map(|seed| (0..LEN as u64).map(|i| pattern(seed, i)).collect());
    let sources = [
        upload(&mut rt, "src_a", &hosts[0]),
        upload(&mut rt, "src_b", &hosts[1]),
    ];
    let dst = upload(&mut rt, "dst", &vec![SENTINEL; LEN]);

    let copies: Vec<TensorRangeCopy<'_>> = PIECES
        .iter()
        .map(
            |&(source, src_offset, dst_offset, byte_len)| TensorRangeCopy {
                dst: &dst,
                dst_offset,
                src: &sources[source],
                src_offset,
                byte_len,
            },
        )
        .collect();
    rt.copy_tensor_ranges(&copies);
    rt.synchronize_devices();

    let got = read_back(&mut rt, &dst, LEN);
    let mut want = vec![SENTINEL; LEN];
    for (k, &(source, so, d, n)) in PIECES.iter().enumerate() {
        want[d..d + n].copy_from_slice(&hosts[source][so..so + n]);
        let (bad, first) = mismatches(&got[d..d + n], &want[d..d + n]);
        assert_eq!(
            bad, 0,
            "piece {k}: {bad} of {n} bytes from source {source} at {so} did not land at {d}; \
             first at +{first:?}"
        );
    }
    let (stray, first) = mismatches(&got, &want);
    assert_eq!(
        stray, 0,
        "{stray} bytes between the pieces changed; first at {first:?}"
    );
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn event_is_ready_turns_true_after_sync() {
    let mut rt = one_gpu_bridge();
    let event = rt.event_create();
    let gate = Gate::close(&mut rt);
    rt.event_record(&event);

    let until = Instant::now() + HELD;
    let mut polls = 0;
    while Instant::now() < until {
        assert!(
            !rt.event_is_ready(&event),
            "the event fired after {polls} polls while the work before it was held"
        );
        polls += 1;
        std::thread::sleep(Duration::from_millis(5));
    }

    gate.open();
    rt.event_synchronize(&event);
    for _ in 0..10 {
        assert!(
            rt.event_is_ready(&event),
            "the event is not ready after it was synchronized"
        );
    }
    rt.synchronize_devices();
    assert!(
        rt.event_is_ready(&event),
        "the event went back to not ready"
    );
}

/// The task must see both the device copy and the pad copy enqueued before it,
/// and work enqueued after a wait on its flag must wait until it returns.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn gated_task_runs_after_prior_work_and_releases_stream() {
    const LEN: usize = 64 << 20;
    let mut rt = one_gpu_bridge();
    let want: Vec<u8> = (0..LEN as u64).map(|i| pattern(3, i)).collect();
    let src = upload(&mut rt, "src", &want);
    let staged = upload(&mut rt, "staged", &vec![0; LEN]);
    let pad = rt.alloc_host_pad(LEN, 0).expect("a pinned host pad");
    assert!(pad.len() >= LEN);
    // SAFETY: the pad holds `pad.len()` live bytes and no copy writes it yet.
    unsafe { std::ptr::write_bytes(pad.host_ptr(), 0, pad.len()) };
    let task_flag = rt.alloc_completion_flag();
    assert!(!task_flag.is_null(), "completion flag");
    rt.synchronize_devices();

    let gate = Gate::close(&mut rt);
    rt.copy_tensor_range(&staged, 0, &src, 0, LEN);
    assert!(
        rt.copy_tensor_to_host_pad_async(&staged, &pad),
        "the copy to the pad is enqueued"
    );
    let (tx, rx) = mpsc::channel();
    // Dropped on unwind too, so a failed assertion cannot leave the task, and
    // with it the stream, blocked.
    let (finish, finish_rx) = mpsc::channel::<()>();
    let started = Arc::new(AtomicBool::new(false));
    let started_in_task = Arc::clone(&started);
    let returned = Arc::new(AtomicBool::new(false));
    let returned_in_task = Arc::clone(&returned);
    let host = pad.host_ptr() as usize;
    let expected = want.clone();
    let task: HostTask = Box::new(move || {
        // Set before the comparison, which outlasts `HELD` in debug builds.
        started_in_task.store(true, Ordering::SeqCst);
        // SAFETY: the pad outlives the task, which the test waits for, and the
        // stream finished the copy into it before the task was handed over.
        let seen = unsafe { std::slice::from_raw_parts(host as *const u8, LEN) };
        let _ = tx.send(mismatches(seen, &expected));
        let _ = finish_rx.recv();
        returned_in_task.store(true, Ordering::SeqCst);
    });
    assert!(
        rt.enqueue_gated_host_task(task_flag, 1, task).is_ok(),
        "the backend refused the host task"
    );
    wait_on_flag(&rt, task_flag, 1);
    let after = rt.event_create();
    rt.event_record(&after);

    std::thread::sleep(HELD);
    assert!(
        !started.load(Ordering::SeqCst),
        "the task ran while the work enqueued before it was held"
    );
    gate.open();
    let (stale, first) = rx
        .recv_timeout(Duration::from_secs(30))
        .expect("the task never ran");
    assert_eq!(
        stale, 0,
        "the task saw {stale} of {LEN} bytes the copies had not written yet; first at {first:?}"
    );

    assert!(
        !within(HELD, || rt.event_is_ready(&after)),
        "work after the wait ran while the task had not returned"
    );
    finish.send(()).expect("the task is waiting");
    assert!(
        within(Duration::from_secs(30), || rt.event_is_ready(&after)),
        "work after the wait never ran once the task returned"
    );
    assert!(returned.load(Ordering::SeqCst));
    rt.synchronize_devices();
    drop(pad);
}

/// One reset, task and signal cycle on `flag`: work behind a wait for 1 must
/// hold while the task runs and pass once it returns. `hold` is how long the
/// held work is watched.
fn gated_cycle(rt: &mut RuntimeBridge, flag: *mut c_void, cycle: usize, hold: Duration) {
    let (finish, finish_rx) = mpsc::channel::<()>();
    let started = Arc::new(AtomicBool::new(false));
    let started_in_task = Arc::clone(&started);
    let task: HostTask = Box::new(move || {
        started_in_task.store(true, Ordering::SeqCst);
        let _ = finish_rx.recv();
    });
    assert!(
        rt.enqueue_gated_host_task(flag, 1, task).is_ok(),
        "cycle {cycle}: the backend refused the host task"
    );
    wait_on_flag(rt, flag, 1);
    let after = rt.event_create();
    rt.event_record(&after);
    assert!(
        within(Duration::from_secs(30), || started.load(Ordering::SeqCst)),
        "cycle {cycle}: the task never started"
    );
    assert!(
        !within(hold, || rt.event_is_ready(&after)),
        "cycle {cycle}: the wait passed before this cycle's task signalled"
    );
    finish.send(()).expect("the task is waiting");
    assert!(
        within(Duration::from_secs(30), || rt.event_is_ready(&after)),
        "cycle {cycle}: the wait never passed after the task signalled"
    );
}

/// A captured graph waits for a fixed value, so each gated task must close
/// the gate again. Every hundredth cycle watches the held work for longer.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn gated_tasks_reclose_the_gate_every_cycle() {
    const CYCLES: usize = 1000;
    let mut rt = one_gpu_bridge();
    let flag = rt.alloc_completion_flag();
    assert!(!flag.is_null(), "completion flag");
    // Open, as the executors leave a fresh flag, so only a reset can close it.
    rt.signal_completion_flag(flag, 1);
    let started = Instant::now();
    for cycle in 0..CYCLES {
        let hold = if cycle % 100 == 0 {
            Duration::from_millis(50)
        } else {
            Duration::from_millis(1)
        };
        gated_cycle(&mut rt, flag, cycle, hold);
    }
    rt.synchronize_devices();
    eprintln!("{CYCLES} gated cycles in {:?}", started.elapsed());
}

/// The control for `gated_tasks_reclose_the_gate_every_cycle`: with no gated
/// task between them, a wait on the signalled flag passes at once.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn without_a_gated_task_the_wait_passes_at_once() {
    let mut rt = one_gpu_bridge();
    let flag = rt.alloc_completion_flag();
    assert!(!flag.is_null(), "completion flag");
    rt.signal_completion_flag(flag, 1);
    for cycle in 0..10 {
        wait_on_flag(&rt, flag, 1);
        let after = rt.event_create();
        rt.event_record(&after);
        assert!(
            within(Duration::from_millis(50), || rt.event_is_ready(&after)),
            "cycle {cycle}: a wait on an open flag held"
        );
    }
}

/// The free of a pad whose copy is held is deferred rather than blocking the
/// dropping thread, and a pad that reuses the memory must not receive the
/// late copy.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn pad_outlives_drop_until_fence() {
    const LEN: usize = 256 << 20;
    let mut rt = one_gpu_bridge();
    let src = upload(&mut rt, "src", &vec![0xA5; LEN]);
    let pad = rt.alloc_host_pad(LEN, 0).expect("a pinned host pad");
    let gate = Gate::close(&mut rt);
    assert!(
        rt.copy_tensor_to_host_pad_async(&src, &pad),
        "the copy to the pad is enqueued"
    );
    let dropper = std::thread::spawn(move || drop(pad));
    std::thread::sleep(HELD);
    let dropped_while_held = dropper.is_finished();
    gate.open();
    dropper.join().expect("the pad dropped");
    assert!(
        dropped_while_held,
        "dropping the pad blocked on its held copy"
    );

    let fresh = rt.alloc_host_pad(LEN, 0).expect("a second pad");
    // SAFETY: the pad holds `LEN` live bytes and no copy targets it.
    unsafe { std::ptr::write_bytes(fresh.host_ptr(), 0x5A, LEN) };
    rt.synchronize_devices();
    let (late, first) = mismatches(&fresh.bytes()[..LEN], &vec![0x5A; LEN]);
    assert_eq!(
        late, 0,
        "{late} bytes of a fresh pad changed after the device drained; first at {first:?}"
    );
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn host_pad_range_copy_lands_at_offset() {
    const LEN: usize = 1 << 20;
    const DST: usize = 4097;
    const SRC: usize = 513;
    const N: usize = 65_537;
    let mut rt = one_gpu_bridge();
    let before: Vec<u8> = (0..LEN as u64).map(|i| pattern(1, i)).collect();
    let dst = upload(&mut rt, "dst", &before);
    let staged: Vec<u8> = (0..(SRC + N) as u64).map(|i| pattern(2, i)).collect();
    let pad = rt.alloc_host_pad(SRC + N, 0).expect("a pinned host pad");
    // SAFETY: the pad holds `SRC + N` live bytes and no copy reads it yet.
    unsafe { std::ptr::copy_nonoverlapping(staged.as_ptr(), pad.host_ptr(), SRC + N) };
    assert!(rt.copy_host_pad_to_tensor_range(&dst, DST, &pad, SRC, N));
    // The copy may still be reading the pad: dropping it must be safe.
    drop(pad);

    let mut want = before;
    want[DST..DST + N].copy_from_slice(&staged[SRC..]);
    let (bad, first) = mismatches(&read_back(&mut rt, &dst, LEN), &want);
    assert_eq!(bad, 0, "{bad} bytes differ; first at {first:?}");

    let small = rt.alloc_host_pad(16, 0).expect("a pinned host pad");
    assert!(
        !rt.copy_host_pad_to_tensor_range(&dst, LEN - 8, &small, 0, 16),
        "a range past the tensor was accepted"
    );
    assert!(
        !rt.copy_host_pad_to_tensor_range(&dst, 0, &small, 8, 16),
        "a range past the pad was accepted"
    );
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn zero_range_only_touches_range() {
    const LEN: usize = 1 << 20;
    const OFF: usize = 1023;
    const N: usize = 70_001;
    let mut rt = one_gpu_bridge();
    let before: Vec<u8> = (0..LEN as u64).map(|i| pattern(4, i) | 1).collect();
    let tensor = upload(&mut rt, "tensor", &before);
    rt.zero_tensor_range(&tensor, OFF, N);
    let mut want = before;
    want[OFF..OFF + N].fill(0);
    let (bad, first) = mismatches(&read_back(&mut rt, &tensor, LEN), &want);
    assert_eq!(bad, 0, "{bad} bytes differ; first at {first:?}");
}

/// The C interface rejects zero-length pieces, so the
/// bridge must drop them, even at the very end of a tensor.
#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:bridge_gpu_test"]
fn zero_length_pieces_are_skipped() {
    const LEN: usize = 4096;
    let mut rt = one_gpu_bridge();
    let source: Vec<u8> = (0..LEN as u64).map(|i| pattern(5, i)).collect();
    let src = upload(&mut rt, "src", &source);
    let dst = upload(&mut rt, "dst", &[0; LEN]);
    let piece = |dst_offset, src_offset, byte_len| TensorRangeCopy {
        dst: &dst,
        dst_offset,
        src: &src,
        src_offset,
        byte_len,
    };
    rt.copy_tensor_ranges(&[
        piece(0, 0, 0),
        piece(100, 200, 300),
        piece(LEN, LEN, 0),
        piece(1000, 0, 17),
    ]);
    let mut want = vec![0; LEN];
    want[100..400].copy_from_slice(&source[200..500]);
    want[1000..1017].copy_from_slice(&source[..17]);
    let (bad, first) = mismatches(&read_back(&mut rt, &dst, LEN), &want);
    assert_eq!(bad, 0, "{bad} bytes differ; first at {first:?}");
}

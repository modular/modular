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
//! The host tier's staging region through `RuntimeBridge::alloc_host_region`.
//! A module of its own because driver-allocated chunks on AMD need
//! `HSA_USERPTR_FOR_PAGED_MEM=0` at process start, which the other GPU tests
//! must not run under.

use engine_core::{HostStagingAlloc, RuntimeBridge as _};

use super::*;
use crate::driver::{Buffer, DriverDevices, Stream};

const ROW: usize = 3 * 4096;
const ROWS: usize = 5;
const COPIED: usize = 4096;

fn one_gpu_bridge() -> RuntimeBridge {
    let rt = RuntimeBridge::open(&[0]).expect("a runtime on GPU 0");
    super::gpu_tests::assert_backend_arm(&rt);
    rt
}

fn upload(rt: &mut RuntimeBridge, bytes: &[u8]) -> TensorHandle {
    let len = i64::try_from(bytes.len()).expect("a small tensor");
    rt.upload_to_gpu("region", bytes, &[len], Dtype::Uint8)
}

/// Whole-row chunks, then a device-to-host copy into the last chunk and a
/// host-to-device copy back out, both as DMA through the region on a queue of
/// the C interface.
fn region_chunks_whole_rows_and_carries_dma(alloc: HostStagingAlloc, mlock: bool) {
    let mut rt = one_gpu_bridge();
    let (token, chunks) = rt
        .alloc_host_region(ROWS * ROW, ROW, 2 * ROW, 0, alloc, mlock)
        .unwrap_or_else(|err| panic!("{alloc:?} mlock={mlock}: {err}"));
    assert_eq!(token.byte_size(), ROWS * ROW);
    assert_eq!(
        chunks.chunk_bytes % ROW,
        0,
        "no chunk boundary inside a row"
    );
    assert_eq!(
        chunks.bases.len(),
        (ROWS * ROW).div_ceil(chunks.chunk_bytes)
    );
    if alloc == HostStagingAlloc::Registered {
        for (i, &base) in chunks.bases.iter().enumerate() {
            assert_eq!(
                base,
                chunks.bases[0] + i * chunks.chunk_bytes,
                "a registered region is one mapping"
            );
        }
    }

    let want: Vec<u8> = (0..COPIED)
        .map(|i| u8::try_from((i * 7 + 3) & 0xff).expect("a byte"))
        .collect();
    let src = upload(&mut rt, &want);
    let dst = upload(&mut rt, &vec![0; COPIED]);
    let src_buffer = Buffer::from_tensor(&src).expect("the source's buffer");
    let dst_buffer = Buffer::from_tensor(&dst).expect("the destination's buffer");
    let last = *chunks.bases.last().expect("at least one chunk") as *mut c_void;

    let driver = DriverDevices::open(&[0]).expect("C interface handles");
    let stream = Stream::create(driver.device(0)).expect("a created stream");
    stream
        .wait_for_device(driver.device(0))
        .expect("ordered after the uploads");
    // SAFETY: the last chunk holds at least a row, and the stream is
    // synchronized before any of the buffers is released.
    unsafe {
        stream
            .copy_buffer_to_host(last, src_buffer.view(0, COPIED as u64))
            .expect("a copy into the region");
        stream
            .copy_host_to_buffer(dst_buffer.view(0, COPIED as u64), last)
            .expect("a copy out of the region");
    }
    stream.synchronize().expect("the copies landed");
    drop(stream);
    drop(token);

    let host = rt.copy_tensor_to_host(&dst);
    // SAFETY: the host copy holds the tensor's `COPIED` bytes.
    let got = unsafe { std::slice::from_raw_parts(rt.tensor_data(&host), COPIED) };
    assert_eq!(got, want.as_slice(), "{alloc:?} mlock={mlock}");
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:host_region_gpu_test"]
fn registered_region_carries_dma() {
    region_chunks_whole_rows_and_carries_dma(HostStagingAlloc::Registered, false);
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:host_region_gpu_test"]
fn locked_region_carries_dma() {
    region_chunks_whole_rows_and_carries_dma(HostStagingAlloc::Registered, true);
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:host_region_gpu_test"]
fn driver_region_carries_dma() {
    region_chunks_whole_rows_and_carries_dma(HostStagingAlloc::Driver, false);
}

#[test]
#[ignore = "requires an accelerator; run //max/mach/crates/engine-rt:host_region_gpu_test"]
fn partial_row_is_refused_with_a_reason() {
    let mut rt = one_gpu_bridge();
    let Err(reason) = rt.alloc_host_region(ROW + 1, ROW, 0, 0, HostStagingAlloc::Registered, false)
    else {
        panic!("a region that is not whole rows was allocated");
    };
    assert!(reason.contains("row_bytes"), "{reason}");
}

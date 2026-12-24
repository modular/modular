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

use std::{
    ffi::CStr,
    ptr,
    sync::{Arc, Barrier},
    thread,
    time::{Duration, Instant},
};

use max_sys::*;

use crate::*;

fn transport_error() -> String {
    unsafe { CStr::from_ptr(m_ext_pp_nccl_last_error()) }
        .to_string_lossy()
        .into_owned()
}

fn wait_transport(channel: *mut MExtPPChannel, completion: *mut MExtPPCompletion) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        match unsafe { m_ext_pp_nccl_poll(channel, completion) } {
            1 => return,
            0 => {
                assert!(
                    Instant::now() < deadline,
                    "NCCL completion deadline exceeded"
                );
                thread::sleep(Duration::from_millis(1));
            }
            code => panic!("NCCL poll returned {code}: {}", transport_error()),
        }
    }
}

#[allow(clippy::too_many_lines)]
fn run_rank(rank: i32, id: [u8; 128], barrier: &Barrier) {
    unsafe {
        let status = M_newStatus();
        let device = M_newDevice(M_DeviceType::M_ACCELERATOR, rank, status);
        assert_eq!(M_isError(status), 0, "GPU device {rank} creation failed");
        let host = M_newDevice(M_DeviceType::M_HOST, 0, status);
        assert_eq!(M_isError(status), 0, "host device creation failed");
        let config = M_newRuntimeConfig();
        M_runtimeConfigAddDevice(config, host);
        M_runtimeConfigAddDevice(config, device);
        let runtime = M_newRuntimeContext(config, status);
        M_freeRuntimeConfig(config);
        assert_eq!(M_isError(status), 0, "MAX runtime creation failed");
        let mut invalid = ptr::null_mut();
        assert_eq!(
            m_ext_pp_nccl_create_for_device(
                device,
                id.as_ptr(),
                128,
                rank,
                2,
                1 - rank,
                &raw mut invalid
            ),
            -1,
            "a mismatched CUDA device mapping must fail before rendezvous"
        );
        assert!(invalid.is_null());
        let mut channel = ptr::null_mut();
        assert_eq!(
            m_ext_pp_nccl_create_for_device(
                device,
                id.as_ptr(),
                128,
                rank,
                2,
                rank,
                &raw mut channel
            ),
            0,
            "NCCL rank {rank} initialization failed: {}",
            transport_error()
        );
        for (iteration, elements) in [1_usize, 17, 4096].into_iter().enumerate() {
            let expected: Vec<u16> = (0..elements)
                .map(|i| 0x3f00 | u16::try_from((i + iteration * 11) % 128).unwrap())
                .collect();
            let mut initial = if rank == 0 {
                expected.clone()
            } else {
                vec![0xdead; elements]
            };
            let shape = [i64::try_from(elements).unwrap()];
            let map = M_newAsyncTensorMap(runtime);
            let spec = M_newTensorSpec(
                shape.as_ptr(),
                1,
                M_Dtype::M_BFLOAT16,
                c"activation".as_ptr(),
                device,
            );
            M_borrowTensorInto(map, initial.as_mut_ptr().cast(), spec, status);
            assert_eq!(
                M_isError(status),
                0,
                "BF16 device upload failed: {}",
                if M_isError(status) != 0 {
                    CStr::from_ptr(M_getError(status))
                        .to_string_lossy()
                        .into_owned()
                } else {
                    String::new()
                }
            );
            let tensor = M_getTensorByNameFrom(map, c"activation".as_ptr(), status);
            assert!(!tensor.is_null());
            M_synchronizeDevice(device, status);
            assert_eq!(M_isError(status), 0, "the upload did not finish");
            barrier.wait();
            let mut completion = ptr::null_mut();
            let data = M_getTensorData(tensor);
            let code = if rank == 0 {
                m_ext_pp_nccl_send_bf16(channel, data, elements, 1, &raw mut completion)
            } else {
                m_ext_pp_nccl_recv_bf16(channel, data.cast_mut(), elements, 0, &raw mut completion)
            };
            assert_eq!(code, 0, "NCCL enqueue failed: {}", transport_error());
            assert!(!completion.is_null());
            assert_eq!(
                m_ext_pp_nccl_destroy(channel),
                -1,
                "live leases forbid channel destruction"
            );
            wait_transport(channel, completion);
            assert_eq!(m_ext_pp_nccl_completion_free(channel, completion), 0);
            if rank == 1 {
                let readback = M_copyTensorToDevice(tensor, host, status);
                assert_eq!(M_isError(status), 0, "the readback was refused");
                M_synchronizeDevice(host, status);
                assert_eq!(M_isError(status), 0, "the readback did not finish");
                let actual =
                    std::slice::from_raw_parts(M_getTensorData(readback).cast::<u16>(), elements);
                assert_eq!(
                    actual, expected,
                    "BF16 bytes differ at transfer {iteration}"
                );
                M_freeTensor(readback);
            }
            barrier.wait();
            M_freeTensor(tensor);
            M_freeTensorSpec(spec);
            M_freeAsyncTensorMap(map);
        }
        assert_eq!(m_ext_pp_nccl_destroy(channel), 0);
        M_freeRuntimeContext(runtime);
        M_freeDevice(device);
        M_freeDevice(host);
        M_freeStatus(status);
    }
}

#[test]
#[ignore = "requires two CUDA GPUs; run with an external process timeout"]
fn nccl_bf16_two_gpu_exact_bytes_and_completion_leases() {
    let mut id = [0_u8; 128];
    assert_eq!(
        unsafe { m_ext_pp_nccl_unique_id(id.as_mut_ptr(), 128) },
        0,
        "{}",
        transport_error()
    );
    let barrier = Arc::new(Barrier::new(2));
    let workers: Vec<_> = (0..2)
        .map(|rank| {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || run_rank(rank, id, &barrier))
        })
        .collect();
    for worker in workers {
        worker.join().expect("NCCL GPU worker failed");
    }
}

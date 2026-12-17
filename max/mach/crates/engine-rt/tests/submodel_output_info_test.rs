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
//! [`RuntimeBridge::submodel_tensors`] over the shared
//! [`FakeBridge`], and over the real shim on an exported vision MEF.
//!
//! The MiniMax-M3 vision graph takes the same five inputs at every device
//! count and copies its result to each device, so the output count is the
//! only thing that tells a one-device export from a tensor-parallel one.

use std::ffi::CString;

use engine_core::{
    CompileConfigHandle, CompiledModelHandle, DeclaredDevice, DeclaredTensor, DeviceHandle, Dtype,
    RuntimeBridge, RuntimeContextHandle, StatusHandle, TensorSide, test_util::FakeBridge,
};
use max_sys::{
    M_DeviceType, M_compileModelSync, M_isError, M_newCompileConfig, M_newDevice,
    M_newRuntimeConfig, M_newRuntimeContext, M_newStatus, M_runtimeConfigAddDevice, M_setModelPath,
};

const M3_VISION: &str = "minimax_m3_vision";
/// `max_seqlen`, the vision graph's fixed-shape `uint32 [1]` input.
const M3_VISION_SIZE_SLOT: usize = 4;

fn image_embeddings_on(gpu: u64) -> DeclaredTensor {
    DeclaredTensor {
        dtype: Dtype::Bfloat16,
        shape: Some(vec![None, Some(6144)]),
        device: Some(DeclaredDevice::Gpu(gpu)),
    }
}

#[test]
fn the_fake_tells_a_tensor_parallel_export_by_its_outputs() {
    let mut bridge = FakeBridge::new();
    let compiled = bridge.load_mef("m3-vision.mef");
    assert_eq!(
        bridge.submodel_tensors(&compiled, Some(M3_VISION), TensorSide::Outputs),
        None,
        "an unconfigured submodel is not introspectable"
    );

    bridge.set_named_submodel_input_info(M3_VISION, 5, 4);
    bridge.set_submodel_tensors(M3_VISION, TensorSide::Outputs, vec![image_embeddings_on(0)]);
    let rt: &dyn RuntimeBridge = &bridge;
    assert_eq!(
        rt.submodel_tensors(&compiled, Some(M3_VISION), TensorSide::Outputs),
        Some(vec![image_embeddings_on(0)])
    );

    bridge.set_submodel_tensors(
        M3_VISION,
        TensorSide::Outputs,
        vec![image_embeddings_on(0), image_embeddings_on(1)],
    );
    let rt: &dyn RuntimeBridge = &bridge;
    assert_eq!(
        rt.named_submodel_input_info(&compiled, M3_VISION, M3_VISION_SIZE_SLOT),
        Some((5, 4)),
        "the inputs do not change with the device count"
    );
    assert_eq!(
        rt.submodel_tensors(&compiled, Some(M3_VISION), TensorSide::Outputs)
            .map(|outputs| outputs.len()),
        Some(2)
    );
    assert_eq!(
        rt.submodel_tensors(&compiled, Some("gemma4_vision"), TensorSide::Outputs),
        None
    );
}

/// Reads a real one-device MiniMax-M3 vision export through the shim:
///
/// ```text
/// MACH_TEST_M3_VISION_MEF=/path/to/minimax-m3-vision.mef \
///   cargo test -p engine-rt --test submodel_output_info_test -- --ignored
/// ```
#[test]
#[ignore = "requires a CUDA device and a MiniMax-M3 vision MEF in MACH_TEST_M3_VISION_MEF"]
fn a_one_device_m3_vision_export_declares_one_output() {
    let path = std::env::var("MACH_TEST_M3_VISION_MEF")
        .expect("MACH_TEST_M3_VISION_MEF must point at a vision MEF");
    // Declared in drop order's reverse: the compiled model goes before the
    // context, and the context before its devices.
    let status = StatusHandle::new(unsafe { M_newStatus() });
    // SAFETY: freshly created handles, used as `RuntimeBridge::initialize`
    // and `RuntimeBridge::load_mef` use them; `M_newRuntimeContext` takes
    // the runtime config and `M_compileModelSync` the released compile
    // config.
    let (cpu, gpu) = unsafe {
        (
            DeviceHandle::new(M_newDevice(M_DeviceType::M_HOST, 0, status.as_ptr())),
            DeviceHandle::new(M_newDevice(M_DeviceType::M_ACCELERATOR, 0, status.as_ptr())),
        )
    };
    assert_eq!(unsafe { M_isError(status.as_ptr()) }, 0, "devices");
    let ctx = unsafe {
        let runtime_config = M_newRuntimeConfig();
        M_runtimeConfigAddDevice(runtime_config, cpu.as_ptr());
        M_runtimeConfigAddDevice(runtime_config, gpu.as_ptr());
        RuntimeContextHandle::new(M_newRuntimeContext(runtime_config, status.as_ptr()))
    };
    assert_eq!(unsafe { M_isError(status.as_ptr()) }, 0, "runtime context");
    let path = CString::new(path).unwrap();
    let compiled = unsafe {
        let config = CompileConfigHandle::new(M_newCompileConfig());
        M_setModelPath(config.as_ptr(), path.as_ptr());
        let mut raw_config = config.release();
        CompiledModelHandle::new(M_compileModelSync(
            ctx.as_ptr(),
            &raw mut raw_config,
            status.as_ptr(),
        ))
    };
    assert_eq!(
        unsafe { M_isError(status.as_ptr()) },
        0,
        "load the vision MEF"
    );

    let rt = engine_rt::RuntimeBridge::new();
    assert_eq!(
        rt.named_submodel_input_info(&compiled, M3_VISION, M3_VISION_SIZE_SLOT),
        Some((5, 4)),
        "five inputs, the last a uint32 [1]"
    );
    assert_eq!(
        rt.submodel_tensors(&compiled, Some(M3_VISION), TensorSide::Outputs),
        Some(vec![image_embeddings_on(0)])
    );
    assert_eq!(
        rt.submodel_tensors(&compiled, Some("minimax_m3"), TensorSide::Outputs),
        None
    );
}

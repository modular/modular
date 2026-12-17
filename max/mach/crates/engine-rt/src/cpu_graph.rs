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
//! Runs a CPU-only MEF on host tensors, returning every failure as an `Err`.
//!
//! [`RuntimeBridge`](crate::runtime_bridge::RuntimeBridge) exits the process on
//! a failed execute, which is right for the engine loop and wrong for a media
//! item: bad bytes must fail one request, not the engine. A [`CpuGraphRunner`]
//! owns its own CPU-only runtime context and one loaded model, and checks
//! inputs in Rust before MAX sees them.
//!
//! Every MAX CPU context in the process shares one kernel thread pool, sized
//! to the first socket and tunable only globally (`runtime.num_threads`).

use std::{
    ffi::{CString, c_void},
    path::Path,
};

use engine_core::{
    CompileConfigHandle, CompiledModelHandle, DeclaredDevice, DeclaredTensor, DeviceHandle, Dtype,
    ModelHandle, RuntimeConfigHandle, RuntimeContextHandle, StatusHandle, TensorHandle,
    TensorMapHandle, TensorSide, TensorSpecHandle,
    vision_plan::{HostInput, HostTensor},
};
use max_sys::{
    M_DeviceType, M_borrowTensorInto, M_compileModelSync, M_executeModelSync, M_getDimAt,
    M_getDtype, M_getRank, M_getTensorByNameFrom, M_getTensorData, M_getTensorNumElements,
    M_getTensorSpec, M_initModel, M_isError, M_newAsyncTensorMap, M_newCompileConfig, M_newDevice,
    M_newRuntimeConfig, M_newRuntimeContext, M_newStatus, M_newTensorSpec,
    M_runtimeConfigAddDevice, M_setModelPath, M_synchronizeDevice, M_waitForModel,
};

use crate::runtime_bridge::{compiled_tensor_decls, status_error_text};

/// One loaded CPU MEF and the runtime context it runs in.
///
/// `Send` but not `Sync`: MAX does not promise that one loaded model runs
/// safely from two threads at once, so concurrent callers each hold a runner.
pub struct CpuGraphRunner {
    // Dropped in declaration order: the model before the context it was
    // loaded into, the context before its device.
    model: ModelHandle,
    _compiled: CompiledModelHandle,
    ctx: RuntimeContextHandle,
    cpu: DeviceHandle,
    inputs: usize,
    outputs: Vec<DeclaredTensor>,
}

impl CpuGraphRunner {
    /// Loads the MEF at `mef_path` into a new CPU-only runtime context.
    ///
    /// # Errors
    /// When the MEF does not load or initialize, or declares an input or
    /// output that is not a host tensor of a dtype the engine models.
    pub fn load(mef_path: &Path) -> Result<Self, String> {
        Self::load_inner(mef_path).map_err(|e| format!("{}: {e}", mef_path.display()))
    }

    fn load_inner(mef_path: &Path) -> Result<Self, String> {
        let path = mef_path
            .to_str()
            .and_then(|p| CString::new(p).ok())
            .ok_or("the path is not a C string")?;
        // SAFETY (every block below): each handle passed is live and owned by
        // its wrapper, which frees it; the status reports each call's error.
        let status = StatusHandle::new(unsafe { M_newStatus() });
        let cpu =
            DeviceHandle::new(unsafe { M_newDevice(M_DeviceType::M_HOST, 0, status.as_ptr()) });
        check(&status, "create the CPU device")?;
        let config = RuntimeConfigHandle::new(unsafe { M_newRuntimeConfig() });
        unsafe { M_runtimeConfigAddDevice(config.as_ptr(), cpu.as_ptr()) };
        let ctx = RuntimeContextHandle::new(unsafe {
            M_newRuntimeContext(config.as_ptr(), status.as_ptr())
        });
        check(&status, "create the runtime context")?;
        let compile_config = CompileConfigHandle::new(unsafe { M_newCompileConfig() });
        unsafe { M_setModelPath(compile_config.as_ptr(), path.as_ptr()) };
        let mut raw_config = compile_config.release();
        // SAFETY: as above; the call takes ownership of `raw_config`.
        let compiled = CompiledModelHandle::new(unsafe {
            M_compileModelSync(ctx.as_ptr(), &raw mut raw_config, status.as_ptr())
        });
        check(&status, "load")?;
        let decls = |side| {
            compiled_tensor_decls(&compiled, None, side)
                .ok_or_else(|| format!("the runtime cannot report its {side:?}"))
        };
        let inputs = decls(TensorSide::Inputs)?;
        let outputs = decls(TensorSide::Outputs)?;
        check_signature(&inputs, &outputs)?;
        // SAFETY: as above; the graph takes no weights, so the registry is null.
        let model = ModelHandle::new(unsafe {
            M_initModel(
                ctx.as_ptr(),
                compiled.as_ptr(),
                std::ptr::null(),
                status.as_ptr(),
            )
        });
        check(&status, "initialize")?;
        unsafe { M_waitForModel(model.as_ptr(), status.as_ptr()) };
        check(&status, "initialize")?;
        Ok(Self {
            model,
            _compiled: compiled,
            ctx,
            cpu,
            inputs: inputs.len(),
            outputs,
        })
    }

    /// The outputs the MEF declares, in order.
    #[must_use]
    pub fn outputs(&self) -> &[DeclaredTensor] {
        &self.outputs
    }

    /// Runs the graph on `inputs`, borrowing their bytes, and copies every
    /// output out.
    ///
    /// # Errors
    /// When `inputs` are not the graph's count, dtypes, ranks or static dims,
    /// a buffer does not hold its shape, or the run fails (a symbolic dim that
    /// does not bind, say).
    pub fn run(&mut self, inputs: &[HostInput<'_>]) -> Result<Vec<HostTensor>, String> {
        check_inputs(self.inputs, inputs)?;
        // SAFETY (every block below): each handle passed is live for `self` or
        // this call and owned by its wrapper.
        let status = StatusHandle::new(unsafe { M_newStatus() });
        let map = TensorMapHandle::new(unsafe { M_newAsyncTensorMap(self.ctx.as_ptr()) });
        // MAX reads elements at their natural alignment, which a byte slice
        // does not promise; a misaligned input runs from an aligned copy.
        let mut copies: Vec<Vec<u64>> = Vec::new();
        for (i, input) in inputs.iter().enumerate() {
            let dims: Vec<i64> = input
                .shape
                .iter()
                .map(|&d| i64::try_from(d).expect("checked: the byte size fits i64"))
                .collect();
            let rank = i64::try_from(dims.len()).expect("a rank fits i64");
            let name = CString::new(format!("input{i}")).expect("no NUL");
            // SAFETY: as above; MAX copies the shape and name.
            let spec = TensorSpecHandle::new(unsafe {
                M_newTensorSpec(
                    dims.as_ptr(),
                    rank,
                    input.dtype.to_m_dtype(),
                    name.as_ptr(),
                    self.cpu.as_ptr(),
                )
            });
            let data = if input.bytes.as_ptr().align_offset(input.dtype.size_bytes()) == 0 {
                input.bytes.as_ptr()
            } else {
                let mut copy = vec![0_u64; input.bytes.len().div_ceil(8)];
                for (word, chunk) in copy.iter_mut().zip(input.bytes.chunks(8)) {
                    let mut bytes = [0_u8; 8];
                    bytes[..chunk.len()].copy_from_slice(chunk);
                    *word = u64::from_ne_bytes(bytes);
                }
                copies.push(copy);
                copies.last().expect("just pushed").as_ptr().cast()
            };
            // SAFETY: `data` covers the input's checked byte length and lives
            // to the end of this call, past the run that reads it. MAX only
            // reads a graph's tensor inputs, so the shared borrow holds.
            unsafe {
                M_borrowTensorInto(
                    map.as_ptr(),
                    data.cast_mut().cast::<c_void>(),
                    spec.as_ptr(),
                    status.as_ptr(),
                );
            }
            check(&status, &format!("borrow input {i}"))?;
        }
        let results = TensorMapHandle::new(unsafe {
            M_executeModelSync(
                self.ctx.as_ptr(),
                self.model.as_ptr(),
                map.as_ptr(),
                status.as_ptr(),
            )
        });
        check(&status, "run")?;
        // The device is this runner's own, so this waits on its work alone.
        unsafe { M_synchronizeDevice(self.cpu.as_ptr(), status.as_ptr()) };
        check(&status, "run")?;
        (0..self.outputs.len())
            .map(|i| read_output(&results, i))
            .collect()
    }
}

fn check(status: &StatusHandle, what: &str) -> Result<(), String> {
    // SAFETY: `status` is live.
    if unsafe { M_isError(status.as_ptr()) } == 0 {
        Ok(())
    } else {
        Err(format!("{what} failed: {}", status_error_text(status)))
    }
}

/// Refuses a graph this runner cannot feed or read: one with a tensor off the
/// host, or of a dtype the engine does not model.
fn check_signature(inputs: &[DeclaredTensor], outputs: &[DeclaredTensor]) -> Result<(), String> {
    for (side, decls) in [("input", inputs), ("output", outputs)] {
        for (i, decl) in decls.iter().enumerate() {
            if decl.device != Some(DeclaredDevice::Cpu) {
                return Err(format!("{side} {i} is on {:?}, not the CPU", decl.device));
            }
            if decl.dtype == Dtype::Unknown {
                return Err(format!("{side} {i} has a dtype the engine does not model"));
            }
        }
    }
    Ok(())
}

/// Checks what MAX cannot: the input count (it ignores extras), that each dim
/// fits MAX's i64, and that each buffer holds its shape, since MAX reads a
/// borrowed buffer by its spec. MAX itself checks dtype, rank and static dims
/// against the graph.
fn check_inputs(count: usize, inputs: &[HostInput<'_>]) -> Result<(), String> {
    if inputs.len() != count {
        return Err(format!(
            "the graph takes {count} inputs, not {}",
            inputs.len()
        ));
    }
    for (i, input) in inputs.iter().enumerate() {
        if input.dtype == Dtype::Unknown {
            return Err(format!("input {i} has no dtype"));
        }
        // A zero dim keeps the byte count small whatever the other dims are.
        if let Some(d) = input.shape.iter().find(|&&d| i64::try_from(d).is_err()) {
            return Err(format!("input {i} has dim {d}, past i64"));
        }
        let bytes = input
            .shape
            .iter()
            .try_fold(input.dtype.size_bytes(), |n, &d| n.checked_mul(d))
            .filter(|&n| i64::try_from(n).is_ok());
        if bytes != Some(input.bytes.len()) {
            return Err(format!(
                "input {i} carries {} bytes, not a {:?}{:?} tensor",
                input.bytes.len(),
                input.dtype,
                input.shape
            ));
        }
    }
    Ok(())
}

/// Copies output `i` out of `results`, a live output map whose host tensors
/// the device has finished writing.
fn read_output(results: &TensorMapHandle, i: usize) -> Result<HostTensor, String> {
    let name = CString::new(format!("output{i}")).expect("no NUL");
    // SAFETY (every block below): `results` is live; the tensor and spec
    // wrappers own and free what the runtime returns.
    let status = StatusHandle::new(unsafe { M_newStatus() });
    let tensor = TensorHandle::new(unsafe {
        M_getTensorByNameFrom(results.as_ptr(), name.as_ptr(), status.as_ptr())
    });
    check(&status, &format!("read output {i}"))?;
    if tensor.is_null() {
        return Err(format!("output {i} is missing"));
    }
    let spec = TensorSpecHandle::new(unsafe { M_getTensorSpec(tensor.as_ptr()) });
    if spec.is_null() {
        return Err(format!("output {i} has no spec"));
    }
    let dtype = Dtype::try_from_m_dtype(unsafe { M_getDtype(spec.as_ptr()) })
        .ok_or_else(|| format!("output {i} has a dtype the engine does not model"))?;
    let rank = usize::try_from(unsafe { M_getRank(spec.as_ptr()) })
        .map_err(|_| format!("output {i} has no rank"))?;
    let shape = (0..rank)
        .map(|axis| usize::try_from(unsafe { M_getDimAt(spec.as_ptr(), axis) }))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| format!("output {i} has an unbound dim"))?;
    let count = unsafe { M_getTensorNumElements(tensor.as_ptr()) };
    if count != shape.iter().product::<usize>() {
        return Err(format!("output {i} holds {count} elements, not {shape:?}"));
    }
    let data = unsafe { M_getTensorData(tensor.as_ptr()) }.cast::<u8>();
    let bytes = if count == 0 {
        Vec::new()
    } else if data.is_null() {
        return Err(format!("output {i} has no data"));
    } else {
        // SAFETY: a host tensor's data holds `count` elements of `dtype` for
        // as long as `tensor` lives.
        unsafe { std::slice::from_raw_parts(data, count * dtype.size_bytes()) }.to_vec()
    };
    Ok(HostTensor::from_bytes(dtype, shape, bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refuses_a_dim_past_i64_even_when_another_is_zero() {
        let shape = [0, usize::MAX];
        let input = HostInput {
            dtype: Dtype::Uint8,
            shape: &shape,
            bytes: &[],
        };
        assert_eq!(
            check_inputs(1, &[input]),
            Err(format!("input 0 has dim {}, past i64", usize::MAX))
        );
        let shape = [0, 3];
        let empty = HostInput {
            dtype: Dtype::Uint8,
            shape: &shape,
            bytes: &[],
        };
        assert_eq!(check_inputs(1, &[empty]), Ok(()));
    }

    #[test]
    fn refuses_a_graph_with_a_tensor_off_the_host() {
        let decl = |dtype, device| DeclaredTensor {
            dtype,
            shape: Some(vec![Some(2)]),
            device,
        };
        let cpu = [decl(Dtype::Float32, Some(DeclaredDevice::Cpu))];
        assert_eq!(check_signature(&cpu, &cpu), Ok(()));
        let gpu = decl(Dtype::Float32, Some(DeclaredDevice::Gpu(0)));
        assert_eq!(
            check_signature(&cpu, &[gpu]),
            Err("output 0 is on Some(Gpu(0)), not the CPU".into())
        );
        let unplaced = decl(Dtype::Float32, None);
        assert_eq!(
            check_signature(&[unplaced], &cpu),
            Err("input 0 is on None, not the CPU".into())
        );
        let unknown = decl(Dtype::Unknown, Some(DeclaredDevice::Cpu));
        assert_eq!(
            check_signature(&[unknown], &cpu),
            Err("input 0 has a dtype the engine does not model".into())
        );
    }
}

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
//! The attention kernels' decode dispatch (`M_attnDispatchResolve`), behind
//! engine-kv's [`AttnDispatchResolver`].

use std::{
    ffi::{CStr, CString, c_void},
    ptr::{self, NonNull},
};

use engine_kv::attn_dispatch::{AttnDispatch, AttnDispatchDesc, AttnDispatchResolver};
use max_sys::{
    M_DriverStatus, M_attnDispatchFreeError, M_attnDispatchResolve, MAttnDispatch,
    MAttnDispatchDesc,
};

use super::{Device, DriverError};

/// Resolves on one accelerator, from the kernels' own policies. The device's
/// API and multiprocessor count come from its context, the source the launch
/// reads, so a key resolved here is the launch's.
#[derive(Debug)]
pub struct KernelAttnDispatch {
    /// Keeps `context` valid.
    _device: Device,
    context: NonNull<c_void>,
}

// SAFETY: the context is MAX's process-wide one for the device and the entry
// only reads device attributes through it, which any thread may do.
unsafe impl Send for KernelAttnDispatch {}
// SAFETY: as for `Send`; `resolve` takes `&self` and holds no state.
unsafe impl Sync for KernelAttnDispatch {}

impl KernelAttnDispatch {
    /// A resolver for the accelerator at `ordinal`; `None` when the driver
    /// hands out no address for its context, which is a kind of driver and
    /// not a failure.
    ///
    /// # Errors
    /// The driver cannot open the device, or fails to hand out the address.
    pub fn accelerator(ordinal: i64) -> Result<Option<Self>, String> {
        let open = |e: DriverError| format!("attention dispatch on device {ordinal}: {e}");
        Self::on(Device::accelerator(ordinal).map_err(open)?, open)
    }

    /// A resolver for the CPU, which a host runtime computes on.
    ///
    /// # Errors
    /// As [`Self::accelerator`].
    pub fn host() -> Result<Option<Self>, String> {
        let open = |e: DriverError| format!("attention dispatch on the CPU: {e}");
        Self::on(Device::cpu().map_err(open)?, open)
    }

    fn on(device: Device, open: impl Fn(DriverError) -> String) -> Result<Option<Self>, String> {
        let unsupported = M_DriverStatus::M_DRIVER_NOT_SUPPORTED.0.cast_signed();
        let context = match device.context_handle() {
            Ok(context) => context,
            Err(DriverError::Call { status, .. }) if status == unsupported => return Ok(None),
            Err(e) => return Err(open(e)),
        };
        Ok(Some(Self {
            _device: device,
            context,
        }))
    }
}

fn scalars(values: &[i64; 8], count: i32) -> smallvec::SmallVec<[i64; 8]> {
    let count = usize::try_from(count).unwrap_or(0).min(values.len());
    values[..count].iter().copied().collect()
}

impl AttnDispatchResolver for KernelAttnDispatch {
    fn resolve(
        &self,
        desc: &AttnDispatchDesc,
        batch_size: usize,
        q_max_seq_len: usize,
        max_cache_valid_length: usize,
    ) -> Result<AttnDispatch, String> {
        let kind = CString::new(desc.kind.as_str())
            .map_err(|_| format!("attention dispatch kind {:?} holds a NUL", desc.kind))?;
        let raw = MAttnDispatchDesc {
            struct_size: u32::try_from(size_of::<MAttnDispatchDesc>())
                .expect("the descriptor is a few words"),
            kind: kind.as_ptr(),
            num_q_heads: desc.num_q_heads,
            num_kv_heads: desc.num_kv_heads,
            head_dim: desc.head_dim,
            page_size: desc.page_size,
            window_size: desc.window_size,
            sparse_indices_stride: desc.sparse_indices_stride,
            kv_dtype: desc.kv_dtype,
            kv_form: desc.kv_form,
            flags: desc.flags,
        };
        let wide = |n: usize| i64::try_from(n).unwrap_or(i64::MAX);
        let mut out = MAttnDispatch::default();
        let mut err = ptr::null_mut();
        // SAFETY: `context` is live while `_device` is; `raw`, `kind`, `out`
        // and `err` outlive the call.
        let status = unsafe {
            M_attnDispatchResolve(
                self.context.as_ptr(),
                &raw const raw,
                wide(batch_size),
                wide(q_max_seq_len),
                wide(max_cache_valid_length),
                &raw mut out,
                &raw mut err,
            )
        };
        if status == 0 {
            return Ok(AttnDispatch {
                key: scalars(&out.key, out.n_key),
                metadata: scalars(&out.metadata, out.n_metadata),
            });
        }
        if err.is_null() {
            return Err(format!("M_attnDispatchResolve failed with status {status}"));
        }
        // SAFETY: a non-null `err` is a NUL-terminated message the caller
        // owns until it frees it.
        let message = unsafe { CStr::from_ptr(err) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: `err` came from the entry and is freed once.
        unsafe { M_attnDispatchFreeError(err) };
        Err(message)
    }
}

#[cfg(test)]
mod gpu_tests {
    use engine_kv::{attn_dispatch::UNSET, dispatch::mla_num_partitions};

    use super::*;

    fn desc(kind: &str) -> AttnDispatchDesc {
        AttnDispatchDesc {
            kind: kind.into(),
            num_q_heads: UNSET,
            num_kv_heads: UNSET,
            head_dim: UNSET,
            page_size: UNSET,
            window_size: UNSET,
            sparse_indices_stride: UNSET,
            kv_dtype: -1,
            kv_form: -1,
            flags: 0,
        }
    }

    fn sm_count() -> usize {
        let count = Device::accelerator(0)
            .and_then(|device| device.multiprocessor_count())
            .expect("the device reports its multiprocessor count");
        usize::try_from(count).expect("a positive count")
    }

    /// The kernels answer through the entry what the Rust port of the
    /// 64-head SM100 MLA split answers, at the shapes that port covers. A
    /// CUDA device only: the port is the CUDA rule.
    #[test]
    #[ignore = "requires GPU"]
    fn the_kernels_answer_what_the_rust_ports_answered() {
        let resolver = KernelAttnDispatch::accelerator(0)
            .expect("open device 0")
            .expect("the driver hands out its context");
        if Device::accelerator(0)
            .expect("open device 0")
            .api()
            .as_deref()
            != Some("cuda")
        {
            return;
        }
        let sm_count = sm_count();
        let mha = AttnDispatchDesc {
            num_kv_heads: 8,
            ..desc("mha")
        };
        let mla = AttnDispatchDesc {
            num_q_heads: 64,
            head_dim: 576,
            page_size: 128,
            kv_dtype: 1,
            ..desc("mla")
        };
        for batch in [1, 4, 32] {
            for cache in [1, 500, 4096, 65_536, 1_000_000] {
                // No comparison for MHA: the Rust port rounds its count up to a
                // power of two, which the kernels' CUDA rule does not.
                let got = resolver
                    .resolve(&mha, batch, 1, cache)
                    .expect("mha resolves");
                assert_eq!(got.key.len(), 1);
                assert!((1..=32).contains(&got.key[0]), "b{batch} c{cache}");
                let wide = |n: usize| i64::try_from(n).unwrap();
                assert_eq!(
                    got.metadata.as_slice(),
                    [wide(batch), 1, got.key[0], wide(cache)]
                );

                let got = resolver
                    .resolve(&mla, batch, 1, cache)
                    .expect("mla resolves");
                let want = mla_num_partitions(batch, cache, 1, 64, sm_count);
                assert_eq!(
                    got.key[0],
                    i64::try_from(want).unwrap(),
                    "b{batch} c{cache}"
                );
                assert_eq!(got.metadata.as_slice()[2], got.key[0]);
            }
        }
    }

    /// The 128-head MLA split resolves.
    #[test]
    #[ignore = "requires GPU"]
    fn two_mla_head_groups_resolve() {
        let resolver = KernelAttnDispatch::accelerator(0)
            .expect("open device 0")
            .expect("the driver hands out its context");
        let mla = AttnDispatchDesc {
            num_q_heads: 128,
            head_dim: 576,
            page_size: 128,
            kv_dtype: 0,
            ..desc("mla")
        };
        let got = resolver
            .resolve(&mla, 1, 1, 65_536)
            .expect("128 heads resolve");
        assert_eq!(got.key.len(), 2);
        assert!(got.key[0] >= 1);
    }

    /// A refusal carries the kernels' message.
    #[test]
    #[ignore = "requires GPU"]
    fn a_refusal_carries_the_kernels_message() {
        let resolver = KernelAttnDispatch::accelerator(0)
            .expect("open device 0")
            .expect("the driver hands out its context");
        let err = resolver.resolve(&desc("mamba"), 1, 1, 128).unwrap_err();
        assert!(err.contains("unknown attention dispatch kind"), "{err}");
        let err = resolver.resolve(&desc("mla"), 1, 1, 128).unwrap_err();
        assert!(err.contains("num_q_heads"), "{err}");
    }
}

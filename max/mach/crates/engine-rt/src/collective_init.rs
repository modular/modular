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
//! One-time collective-group setup (`max/mach/docs/collective-regions.md`).
//!
//! The `collective_init` graph sets up the collective group of the
//! decoder's devices, so the group exists before the decoder's first
//! collective. Mach runs it exactly once at boot whenever the artifact
//! records it, and reads back each device's region addresses and sizes.
//!
//! A decoder whose collectives read their group's memory as graph inputs
//! cannot have the engine allocate it: the group allocates its regions
//! itself. For such a decoder, Mach wraps each region as a device tensor the
//! decoder's `collective_regions` inputs bind to for the process's life. The
//! group owns the memory; nothing here frees it.

use engine_core::{Dtype, RuntimeBridge, TensorHandle};
use tracing::info;

/// One region of a device's collective group memory. The discriminant is the
/// region's position in each device's `collective_init` output.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Region {
    Data = 0,
    Signal = 1,
    Tcm = 2,
}

impl Region {
    pub const ALL: [Self; 3] = [Self::Data, Self::Signal, Self::Tcm];

    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Data => "data",
            Self::Signal => "signal",
            Self::Tcm => "tcm",
        }
    }
}

/// The int64 words of one device's `collective_init` output: each region's
/// address, then its size in bytes, in [`Region::ALL`] order.
const WORDS: usize = 2 * Region::ALL.len();

/// Every device's collective regions, wrapped as `uint8` device tensors.
pub struct CollectiveRegions {
    /// `tensors[device][region as usize]`.
    tensors: Vec<[TensorHandle; 3]>,
}

impl CollectiveRegions {
    /// `device`'s `region` tensor, or `None` past the devices the group spans.
    #[must_use]
    pub fn tensor(&self, region: Region, device: usize) -> Option<&TensorHandle> {
        self.tensors
            .get(device)
            .map(|regions| &regions[region as usize])
    }

    /// The devices the group spans.
    #[must_use]
    pub fn devices(&self) -> usize {
        self.tensors.len()
    }
}

/// Reason the collective-group setup failed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CollectiveInitError {
    /// The D2H copy of a device's output failed.
    HostCopyFailed { device: usize },
    /// A device's output was not int64.
    BadDtype { device: usize, got: Dtype },
    /// A device's output had the wrong element count.
    BadLength { device: usize, got: usize },
    /// A device reported a null address or a zero size for a region.
    EmptyRegion {
        device: usize,
        region: Region,
        address: u64,
        bytes: u64,
    },
    /// Two devices reported different sizes for one region. The decoder
    /// declares one size per region for every device.
    UnevenRegion {
        region: Region,
        first: u64,
        device: usize,
        got: u64,
    },
    /// The runtime could not wrap a region as a device tensor.
    WrapFailed {
        device: usize,
        region: Region,
        reason: String,
    },
}

impl std::fmt::Display for CollectiveInitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::HostCopyFailed { device } => write!(
                f,
                "collective_init output for device {device} failed to copy to host"
            ),
            Self::BadDtype { device, got } => write!(
                f,
                "collective_init output for device {device} has dtype {got:?}, expected Int64"
            ),
            Self::BadLength { device, got } => write!(
                f,
                "collective_init output for device {device} has {got} elements, expected {WORDS}"
            ),
            Self::EmptyRegion {
                device,
                region,
                address,
                bytes,
            } => write!(
                f,
                "collective_init reported device {device}'s {} region at {address:#x} with \
                 {bytes} bytes",
                region.as_str()
            ),
            Self::UnevenRegion {
                region,
                first,
                device,
                got,
            } => write!(
                f,
                "collective_init reported a {got}-byte {} region on device {device}, but \
                 {first} bytes on device 0",
                region.as_str()
            ),
            Self::WrapFailed {
                device,
                region,
                reason,
            } => write!(
                f,
                "cannot wrap device {device}'s {} region: {reason}",
                region.as_str()
            ),
        }
    }
}

impl std::error::Error for CollectiveInitError {}

/// Each device's `[address, bytes]` pairs, as int64 words of a host tensor.
fn host_words(rt: &dyn RuntimeBridge, host: &TensorHandle) -> [u64; WORDS] {
    // SAFETY: `host` is a live host tensor of `WORDS` int64 elements, read
    // before the next bridge call. Byte-wise read: the C-side host buffer
    // carries no alignment guarantee.
    let bytes = unsafe { std::slice::from_raw_parts(rt.tensor_data(host), WORDS * 8) };
    let mut words = [0; WORDS];
    for (word, chunk) in words.iter_mut().zip(bytes.as_chunks::<8>().0) {
        *word = u64::from_le_bytes(*chunk);
    }
    words
}

/// Each device's collective regions as the `collective_init` graph reported
/// them: checked, not yet wrapped.
#[derive(Debug)]
pub struct CollectiveGroup {
    /// `reported[device]`: each region's address, then its size in bytes, in
    /// [`Region::ALL`] order.
    reported: Vec<[u64; WORDS]>,
}

impl CollectiveGroup {
    /// Wrap each device's regions as `uint8` device tensors, for a decoder
    /// that reads them as inputs.
    ///
    /// # Errors
    /// [`CollectiveInitError::WrapFailed`] if the runtime refuses a region.
    pub fn wrap_regions(
        &self,
        rt: &mut dyn RuntimeBridge,
    ) -> Result<CollectiveRegions, CollectiveInitError> {
        let mut tensors = Vec::with_capacity(self.reported.len());
        for (d, words) in self.reported.iter().enumerate() {
            let mut wrap = |region: Region| {
                let r = region as usize;
                let name = format!("_collective_{}_d{d}", region.as_str());
                // SAFETY: the group the graph set up allocated this range on
                // device `d` and keeps it for the process's life;
                // `run_collective_init` refused a null address, a zero size
                // and uneven sizes.
                unsafe { rt.wrap_device_memory_on(&name, words[2 * r], words[2 * r + 1], d) }
                    .map_err(|reason| CollectiveInitError::WrapFailed {
                        device: d,
                        region,
                        reason,
                    })
            };
            tensors.push([
                wrap(Region::Data)?,
                wrap(Region::Signal)?,
                wrap(Region::Tcm)?,
            ]);
        }
        Ok(CollectiveRegions { tensors })
    }
}

/// Run the `collective_init` MEF once over `n_devices` and check the regions
/// each device reports.
///
/// The graph takes one `int32[1]` input per device, which only places the
/// setup on that device, and returns one `int64[6]` host tensor per device.
/// Every device reporting all zeros means the collectives on these devices
/// use no group whose regions a graph can read, and set themselves up when
/// they first run; that returns `None`.
///
/// # Errors
/// See [`CollectiveInitError`]. Load and execute failures inside the bridge
/// follow the bridge's own convention, as every other MEF load at boot.
///
/// # Panics
/// If `n_devices == 0` (gated upstream by the decoder's records).
pub fn run_collective_init(
    rt: &mut dyn RuntimeBridge,
    mef_path: &str,
    n_devices: usize,
) -> Result<Option<CollectiveGroup>, CollectiveInitError> {
    assert!(
        n_devices >= 1,
        "a collective group spans registered devices"
    );
    let placement: Vec<TensorHandle> = (0..n_devices)
        .map(|d| {
            let name = format!("_collective_init_device_{d}");
            rt.alloc_zeroed_gpu_tensor_on(&name, &[1], Dtype::Int32, d)
        })
        .collect();

    info!(mef_path, n_devices, "running collective init");
    let compiled = rt.load_mef(mef_path);
    let model = rt.init_mef(&compiled);
    let mut input_map = rt.create_input_map(n_devices);
    for (i, tensor) in placement.iter().enumerate() {
        rt.wire_slot(&mut input_map, i, tensor);
    }
    // batch_id 0: the setup runs before any batch exists.
    let mut output_map = rt.execute_model_with(0, &model, &mut input_map);
    // TODO(ehein): drop these once a device run shows that unloading the
    // module leaves the group's regions in place. The group's state is
    // process-wide, but this module's code created it, and only a run with
    // the module loaded has been checked.
    std::mem::forget(model);
    std::mem::forget(compiled);

    let mut reported: Vec<[u64; WORDS]> = Vec::with_capacity(n_devices);
    for d in 0..n_devices {
        let output = rt.get_tensor_from_map(&mut output_map, &format!("output{d}"));
        let host = rt.copy_tensor_to_host(&output);
        if host.is_null() {
            return Err(CollectiveInitError::HostCopyFailed { device: d });
        }
        let dtype = rt.tensor_dtype(&host);
        if dtype != Dtype::Int64 {
            return Err(CollectiveInitError::BadDtype {
                device: d,
                got: dtype,
            });
        }
        let n = rt.tensor_num_elements(&host);
        if n != WORDS {
            return Err(CollectiveInitError::BadLength { device: d, got: n });
        }
        reported.push(host_words(rt, &host));
    }

    if reported.iter().flatten().all(|word| *word == 0) {
        info!(n_devices, "collective init set up no group with regions");
        return Ok(None);
    }
    let mut bytes = [0u64; 3];
    for (d, words) in reported.iter().enumerate() {
        for (r, region) in Region::ALL.into_iter().enumerate() {
            let (address, size) = (words[2 * r], words[2 * r + 1]);
            if address == 0 || size == 0 {
                return Err(CollectiveInitError::EmptyRegion {
                    device: d,
                    region,
                    address,
                    bytes: size,
                });
            }
            if d == 0 {
                bytes[r] = size;
            } else if size != bytes[r] {
                return Err(CollectiveInitError::UnevenRegion {
                    region,
                    first: bytes[r],
                    device: d,
                    got: size,
                });
            }
        }
    }

    info!(
        n_devices,
        data_bytes = bytes[0],
        signal_bytes = bytes[1],
        tcm_bytes = bytes[2],
        "collective init complete"
    );
    Ok(Some(CollectiveGroup { reported }))
}

#[cfg(test)]
mod tests {
    use engine_core::test_util::{FakeBridge, FakeTensorMeta};

    use super::*;

    /// Installs `outputs` as the graph's per-device host outputs.
    fn install(rt: &FakeBridge, outputs: &[[i64; WORDS]]) {
        for (d, words) in outputs.iter().enumerate() {
            let id = 9_000 + u32::try_from(d).expect("device fits u32");
            rt.set_map_lookup(&format!("output{d}"), id);
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Int64,
                    num_elements: WORDS,
                    data: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
                },
            );
        }
    }

    fn device_words(d: i64) -> [i64; WORDS] {
        let base = 0x10_0000_0000 * (d + 1);
        [base, 4096, base + 0x1000, 64, base + 0x2000, 256]
    }

    /// Runs `collective_init` on `rt` over `n` devices and returns the group
    /// it reports.
    fn group(rt: &mut FakeBridge, n: usize) -> CollectiveGroup {
        run_collective_init(rt, "/x/collective_init.mef", n)
            .expect("setup")
            .expect("a group with regions")
    }

    #[test]
    fn runs_once_and_wraps_every_region_on_its_device() {
        let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
        install(&rt, &[device_words(0), device_words(1)]);
        let group = group(&mut rt, 2);
        assert_eq!(rt.execute_model_with_calls().len(), 1);
        assert!(rt.wrap_device_memory_calls().is_empty());
        let regions = group.wrap_regions(&mut rt).expect("wrapped");
        // One placement input per device, on that device.
        let placed: Vec<_> = rt
            .alloc_calls()
            .iter()
            .map(|c| (c.shape.clone(), c.dtype, c.device_index))
            .collect();
        assert_eq!(
            placed,
            [(vec![1], Dtype::Int32, 0), (vec![1], Dtype::Int32, 1)]
        );
        assert_eq!(rt.wire_slot_calls().len(), 2);
        let wraps: Vec<_> = rt
            .wrap_device_memory_calls()
            .iter()
            .map(|c| (c.address, c.bytes, c.device_index))
            .collect();
        let at = |d: i64, w: usize| u64::try_from(device_words(d)[w]).expect("positive");
        assert_eq!(
            wraps,
            [
                (at(0, 0), 4096, 0),
                (at(0, 2), 64, 0),
                (at(0, 4), 256, 0),
                (at(1, 0), 4096, 1),
                (at(1, 2), 64, 1),
                (at(1, 4), 256, 1),
            ]
        );
        assert_eq!(regions.devices(), 2);
        assert!(regions.tensor(Region::Tcm, 1).is_some());
        assert!(regions.tensor(Region::Data, 2).is_none());
    }

    /// All-zero outputs on every device mean the collectives set up no group
    /// with regions; a zero region on only some devices is still refused.
    #[test]
    fn all_zero_outputs_report_no_group() {
        let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
        install(&rt, &[[0; WORDS], [0; WORDS]]);
        assert!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 2)
                .expect("setup")
                .is_none()
        );
        assert_eq!(rt.execute_model_with_calls().len(), 1);

        let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
        install(&rt, &[device_words(0), [0; WORDS]]);
        assert!(matches!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 2),
            Err(CollectiveInitError::EmptyRegion {
                device: 1,
                region: Region::Data,
                ..
            })
        ));
    }

    #[test]
    fn refuses_an_empty_or_uneven_region() {
        let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
        let mut null = device_words(1);
        null[2] = 0;
        install(&rt, &[device_words(0), null]);
        assert!(matches!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 2),
            Err(CollectiveInitError::EmptyRegion {
                device: 1,
                region: Region::Signal,
                ..
            })
        ));
        assert!(rt.wrap_device_memory_calls().is_empty());

        let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
        let mut uneven = device_words(1);
        uneven[5] = 512;
        install(&rt, &[device_words(0), uneven]);
        assert_eq!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 2).err(),
            Some(CollectiveInitError::UnevenRegion {
                region: Region::Tcm,
                first: 256,
                device: 1,
                got: 512,
            })
        );
    }

    #[test]
    fn refuses_a_malformed_output_or_a_failed_copy() {
        let mut rt = FakeBridge::new().with_devices(1).with_execute_recording();
        rt.set_map_lookup("output0", 9_000);
        rt.set_tensor_meta(
            9_000,
            FakeTensorMeta {
                dtype: Dtype::Uint64,
                num_elements: WORDS,
                data: vec![0; WORDS * 8],
            },
        );
        assert_eq!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 1).err(),
            Some(CollectiveInitError::BadDtype {
                device: 0,
                got: Dtype::Uint64
            })
        );

        let mut rt = FakeBridge::new().with_devices(1).with_execute_recording();
        rt.set_map_lookup("output0", 9_000);
        rt.set_tensor_meta(
            9_000,
            FakeTensorMeta {
                dtype: Dtype::Int64,
                num_elements: 4,
                data: vec![0; 32],
            },
        );
        assert_eq!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 1).err(),
            Some(CollectiveInitError::BadLength { device: 0, got: 4 })
        );

        // An output the map does not hold copies to a null handle, as a
        // failed copy does.
        let mut rt = FakeBridge::new().with_devices(1).with_execute_recording();
        assert_eq!(
            run_collective_init(&mut rt, "/x/collective_init.mef", 1).err(),
            Some(CollectiveInitError::HostCopyFailed { device: 0 })
        );
    }

    /// Under the HAL the driver can report success with no memory behind the
    /// wrap; the bridge turns that into a refusal, which fails the wrap.
    #[test]
    fn a_refused_wrap_fails_the_wrap() {
        let mut rt = FakeBridge::new().with_devices(2).with_execute_recording();
        install(&rt, &[device_words(0), device_words(1)]);
        let group = group(&mut rt, 2);
        rt.fail_next_device_memory_wraps(1);
        let err = group.wrap_regions(&mut rt).err().expect("a refused wrap");
        assert!(matches!(
            err,
            CollectiveInitError::WrapFailed {
                device: 0,
                region: Region::Data,
                ..
            }
        ));
        assert!(
            err.to_string().contains("the driver wrapped no memory"),
            "{err}"
        );
    }
}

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
//! Boot-time device-ref validation: the compiled MEF's baked-in device refs
//! against the devices the runtime context actually registered.
//!
//! A MEF bakes the *export-time* device refs into its graphs: exported under
//! `CUDA_VISIBLE_DEVICES=2,3`, every graph records `gpu:0`/`gpu:1` — the
//! ordinals *inside the visible set*. The engine registers raw
//! `--devices` ordinals (`gpu:2`/`gpu:3` when the flag says `2,3` without a
//! visibility restriction), and MAX keys its device map by `DeviceRef`
//! (`ModelExecution.cpp`'s context lookup, `model.cpp`'s input-device check).
//! A mismatch therefore passes boot silently and dies on the FIRST forward
//! with an opaque error ("input 'input0' on incorrect device",
//! "DeviceRef=gpu:0 ... not configured in `InferenceSession`").
//!
//! Comparing the two sets at load time turns that into a boot error naming
//! both sides and the visibility convention that reconciles them.

/// Checks every compiled-MEF device ref against the registered set.
///
/// `mef_refs` is what the compiled artifact requires (label, id) pairs from
/// the shim introspection; `registered` is what the runtime context carries:
/// the CPU device plus one accelerator per boot ordinal. Returns `Err` naming
/// every missing ref and the registered set — the caller turns it into a
/// boot refusal. An empty `mef_refs` is a bug in the introspection path
/// (a MEF cannot reference zero devices), so it is refused too.
pub fn check_device_refs(
    mef_refs: &[(String, u64)],
    registered: &[(String, u64)],
) -> Result<(), String> {
    if mef_refs.is_empty() {
        return Err(
            "compiled MEF reports no device refs; the device-ref introspection \
             is inconsistent with the artifact"
                .to_owned(),
        );
    }
    let missing: Vec<String> = mef_refs
        .iter()
        .filter(|r| !registered.iter().any(|d| d == &**r))
        .map(|(label, id)| format!("{label}:{id}"))
        .collect();
    if missing.is_empty() {
        return Ok(());
    }
    let registered = registered
        .iter()
        .map(|(label, id)| format!("{label}:{id}"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(format!(
        "the compiled MEF requires devices not registered in this runtime \
         context: MEF needs [{}], registered [{}]. The MEF baked the device \
         refs of its EXPORT environment: exported under \
         CUDA_VISIBLE_DEVICES=<gpus>, its graphs address gpu:0..gpu:N-1. \
         Boot with that same CUDA_VISIBLE_DEVICES restriction and \
         --devices 0..N-1 (or an ordinal set matching the MEF's refs), so \
         the registered refs line up",
        missing.join(", "),
        registered,
    ))
}

/// The devices registered in a standard engine runtime context: one `cpu:0`
/// plus one `gpu:<ordinal>` per boot device ordinal, in registration order.
#[must_use]
pub fn registered_refs(device_ordinals: &[usize]) -> Vec<(String, u64)> {
    let mut refs = vec![("cpu".to_owned(), 0)];
    refs.extend(
        device_ordinals
            .iter()
            .map(|&ordinal| ("gpu".to_owned(), ordinal as u64)),
    );
    refs
}

#[cfg(test)]
mod tests {
    use super::{check_device_refs, registered_refs};

    #[test]
    fn matching_refs_pass() {
        // The B0 convention: CVD=2,3 + --devices 0,1; MEF refs gpu:0/gpu:1.
        let mef = vec![
            ("cpu".to_owned(), 0),
            ("gpu".to_owned(), 0),
            ("gpu".to_owned(), 1),
        ];
        assert_eq!(
            check_device_refs(&mef, &registered_refs(&[0, 1])),
            Ok(()),
            "the MEF's refs must be a subset of the registered ones"
        );
    }

    #[test]
    fn mef_refs_may_use_fewer_devices_than_registered() {
        // A single-GPU MEF serving on a two-device boot: refs must be a
        // subset, not equal sets.
        let mef = vec![("gpu".to_owned(), 0)];
        assert_eq!(check_device_refs(&mef, &registered_refs(&[0, 1])), Ok(()));
    }

    #[test]
    fn export_boot_ordinal_mismatch_is_refused_with_both_sides() {
        // DF-3's O/C arms: MEF exported under CVD=2,3 (refs gpu:0/gpu:1),
        // booted with raw --devices 2,3 (registers gpu:2/gpu:3). The first
        // forward would die on "input 'input0' on incorrect device".
        let mef = vec![
            ("cpu".to_owned(), 0),
            ("gpu".to_owned(), 0),
            ("gpu".to_owned(), 1),
        ];
        let err = check_device_refs(&mef, &registered_refs(&[2, 3])).unwrap_err();
        assert!(
            err.contains("gpu:0") && err.contains("gpu:1"),
            "the missing refs are named: {err}"
        );
        assert!(
            err.contains("gpu:2") && err.contains("gpu:3"),
            "the registered set is named: {err}"
        );
        assert!(
            err.contains("CUDA_VISIBLE_DEVICES"),
            "the reconciliation convention is named: {err}"
        );
    }

    #[test]
    fn label_mismatch_is_refused_even_with_matching_ids() {
        // A device id alone is not a ref: same id under a different label
        // (e.g. an "npu" export on a gpu-registered boot) must not pass by
        // accident of the numeric collision.
        let mef = vec![("npu".to_owned(), 0)];
        assert!(
            check_device_refs(&mef, &registered_refs(&[0])).is_err(),
            "label is part of the ref identity"
        );
    }

    #[test]
    fn empty_introspection_is_refused() {
        assert!(check_device_refs(&[], &registered_refs(&[0])).is_err());
    }
}

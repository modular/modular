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
//! The expert-load tally a profiled export's graph adds to: one running
//! uint64 `[rows, slots_per_gpu]` count per GPU, an `ep_payload` input after
//! the EP pointer tables. Its shape comes from the export sidecar, so serving
//! it needs nothing from the model's registry entry.

use super::spec::{EplbSpec, EplbSpecError};
use crate::config::{ExtraInputKind, ExtraInputSpec, ModelParams};

/// One GPU's tally: a row per histogram layer (dense layers stay zero) and a
/// column per local physical slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertLoadShape {
    pub rows: u32,
    pub slots_per_gpu: u32,
}

impl ExpertLoadShape {
    #[must_use]
    pub fn dims(self) -> [i64; 2] {
        [i64::from(self.rows), i64::from(self.slots_per_gpu)]
    }

    #[must_use]
    pub fn bytes(self) -> u64 {
        u64::from(self.rows) * u64::from(self.slots_per_gpu) * 8
    }
}

impl EplbSpec {
    /// The tally the export's graph counts into, if it counts.
    #[must_use]
    pub fn expert_load_shape(&self) -> Option<ExpertLoadShape> {
        self.counters.then_some(ExpertLoadShape {
            rows: self.num_layers,
            slots_per_gpu: self.slots_per_gpu,
        })
    }
}

/// The tally `mef_path`'s graph counts into, from its EPLB sidecar; `None`
/// when no sidecar sits beside it or the graph does not count.
///
/// A counting graph needs its tallies whether or not `--eplb` reads them back,
/// so the sidecar alone decides. With `--eplb` (`eplb_requested`) a sidecar
/// that does not read is left to the EPLB gate to report.
///
/// # Errors
/// A sidecar that does not read, without `--eplb`: the engine cannot tell
/// whether the graph takes tallies.
pub fn expert_load_from_sidecar(
    mef_path: &str,
    eplb_requested: bool,
) -> Result<Option<ExpertLoadShape>, String> {
    match EplbSpec::read(mef_path) {
        Ok(spec) => Ok(spec.expert_load_shape()),
        Err(EplbSpecError::Missing(_)) => Ok(None),
        Err(_) if eplb_requested => Ok(None),
        Err(e) => Err(format!(
            "{e}; the engine cannot tell whether the graph counts EPLB expert load"
        )),
    }
}

impl ModelParams {
    /// Declares the decoder's expert-load tally when the export counts, right
    /// after its EP pointer tables, where `EPBatchManager` declares it.
    ///
    /// # Errors
    /// The slot map has no EP tail to place the tally after.
    pub fn bind_expert_load_tally(&mut self, shape: Option<ExpertLoadShape>) -> Result<(), String> {
        if shape.is_none() {
            return Ok(());
        }
        let extras = &mut self.input_slots.extra_inputs;
        if extras
            .iter()
            .any(|e| e.kind == ExtraInputKind::EplbExpertLoad)
        {
            return Ok(());
        }
        let Some(ptrs) = extras
            .iter()
            .position(|e| e.kind == ExtraInputKind::EpPointerTensors)
        else {
            return Err(format!(
                "{} declares no EP tail to place the expert-load tally after",
                self.name
            ));
        };
        extras.insert(
            ptrs + 1,
            ExtraInputSpec {
                name: "eplb_expert_load",
                kind: ExtraInputKind::EplbExpertLoad,
            },
        );
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eplb::spec::tests::spec_json;

    const M3: &str = crate::model_registry::GLM_5_3_FLASH_PIPELINE_STAGE_ENTRY;
    const SHAPE: ExpertLoadShape = ExpertLoadShape {
        rows: 62,
        slots_per_gpu: 33,
    };

    fn kinds(model: &ModelParams) -> Vec<ExtraInputKind> {
        model
            .input_slots
            .extra_inputs
            .iter()
            .map(|e| e.kind)
            .collect()
    }

    #[test]
    fn the_sidecar_sizes_the_tally_only_when_the_export_counts() {
        let mut spec = EplbSpec::parse(&spec_json("h").to_string()).unwrap();
        assert_eq!(
            spec.expert_load_shape(),
            Some(ExpertLoadShape {
                rows: 4,
                slots_per_gpu: 32
            })
        );
        spec.counters = false;
        assert_eq!(spec.expert_load_shape(), None);
        assert_eq!(SHAPE.dims(), [62, 33]);
        assert_eq!(SHAPE.bytes(), 62 * 33 * 8);
    }

    #[test]
    fn the_sidecar_alone_decides_the_tally() {
        use crate::eplb::spec::tests::{mef_hash, write_export};

        let mef = write_export("tally-sidecar", None);
        let path = mef.to_str().unwrap();
        assert_eq!(expert_load_from_sidecar(path, false), Ok(None));

        let sidecar = mef.with_extension("eplb-spec.json");
        std::fs::write(&sidecar, spec_json(&mef_hash(&mef)).to_string()).unwrap();
        let counting = Some(ExpertLoadShape {
            rows: 4,
            slots_per_gpu: 32,
        });
        assert_eq!(expert_load_from_sidecar(path, false), Ok(counting));
        assert_eq!(expert_load_from_sidecar(path, true), Ok(counting));

        std::fs::write(&sidecar, spec_json("another mef").to_string()).unwrap();
        let err = expert_load_from_sidecar(path, false).unwrap_err();
        assert!(
            err.contains("cannot tell whether the graph counts"),
            "{err}"
        );
        assert_eq!(expert_load_from_sidecar(path, true), Ok(None));
    }

    #[test]
    fn a_registry_map_takes_the_tally_right_after_its_pointer_tables() {
        let mut model = crate::model_registry::params_for_id(M3).expect("registered");
        let before = kinds(&model);
        let ptrs = before
            .iter()
            .position(|&k| k == ExtraInputKind::EpPointerTensors)
            .expect("an EP entry");
        model.bind_expert_load_tally(Some(SHAPE)).unwrap();
        let mut want = before.clone();
        want.insert(ptrs + 1, ExtraInputKind::EplbExpertLoad);
        assert_eq!(kinds(&model), want);

        let slots = &model.input_slots;
        let (tally, _) = slots
            .extra_input_of_kind(ExtraInputKind::EplbExpertLoad)
            .unwrap();
        assert_eq!(
            slots.extra_input_slot(tally, 8),
            slots.extra_input_slot(ptrs, 8) + ExtraInputKind::EpPointerTensors.width(8)
        );
        assert_eq!(ExtraInputKind::EplbExpertLoad.width(8), 8);

        model.bind_expert_load_tally(Some(SHAPE)).unwrap();
        assert_eq!(kinds(&model), want, "binding twice adds one tally");
    }

    #[test]
    fn a_model_that_does_not_count_is_left_alone() {
        let mut model = crate::model_registry::params_for_id(M3).expect("registered");
        let before = model.clone();
        model.bind_expert_load_tally(None).unwrap();
        assert_eq!(model, before);
    }
}

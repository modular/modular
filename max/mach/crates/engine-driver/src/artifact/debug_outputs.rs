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
//! The opt-in debug dump: the tensors a debug export returns beside its
//! graph's own outputs, written to a file as they are.
//!
//! The artifact names them in a `debug_outputs` group. The engine doesn't
//! know what they mean, and reads them only when `MACH_DEBUG_OUTPUTS=<path>`
//! asks for the dump. Each step that serves a request then appends one JSON
//! line, and the tensors' bytes in the line's order:
//!
//! ```json
//! {"batch":42,"splits":[0,2,4],"requests":[7,9,8,null],"outputs":[{"path":"debug.scores.0","dtype":"float32","shape":[2,16]},{"path":"debug.scores.1","dtype":"float32","shape":[2,16]}]}
//! ```
//!
//! `requests` holds the request id of each row the step ran, or null for a
//! padding row. `splits` holds each data-parallel replica's first row, then
//! the row count.
//!
//! The host copies the tensors once it has launched the step and the step's
//! grammar masks are final, so it waits for every step while the dump is on.

use std::{fs::File, io::Write as _, path::Path};

use engine_batch::Field;
use engine_core::{ReadyBatch, RuntimeBridge, TensorHandle, TensorMapHandle};
use serde::Serialize;
use tracing::warn;

use crate::artifact::decoder_plan::DecoderPlan;

const ENV: &str = "MACH_DEBUG_OUTPUTS";

/// The open dump.
pub(crate) struct DebugOutputs {
    file: File,
    /// Each tensor's path in the artifact's output tree.
    paths: Vec<String>,
    /// The runtime's name for each tensor.
    names: Vec<&'static str>,
}

#[derive(Serialize)]
struct Step<'a> {
    batch: u64,
    splits: Vec<usize>,
    requests: Vec<Option<u64>>,
    outputs: Vec<Tensor<'a>>,
}

#[derive(Serialize)]
struct Tensor<'a> {
    path: &'a str,
    dtype: Option<&'static str>,
    shape: Option<Vec<i64>>,
}

impl DebugOutputs {
    /// Opens the dump the environment asks for, or `None` when it asks for
    /// none.
    ///
    /// # Errors
    /// A graph that names no debug outputs, more outputs than the engine can
    /// name, or a file it cannot create.
    pub(crate) fn from_env(plan: &DecoderPlan) -> Result<Option<Self>, String> {
        std::env::var_os(ENV)
            .map(|path| Self::create(Path::new(&path), plan))
            .transpose()
    }

    fn create(path: &Path, plan: &DecoderPlan) -> Result<Self, String> {
        let paths: Vec<String> = (plan.outputs.iter())
            .filter(|slot| slot.field == Field::DebugOutput)
            .map(|slot| slot.path.clone())
            .collect();
        if paths.is_empty() {
            return Err(format!(
                "{ENV} is set, but the artifact's graph returns no debug outputs. Unset it, or \
                 serve a debug export"
            ));
        }
        let names = plan.output_names(Field::DebugOutput);
        if names.len() != paths.len() {
            return Err(format!(
                "{ENV}: the engine can name {} of the graph's {} debug outputs",
                names.len(),
                paths.len()
            ));
        }
        let file = File::create(path)
            .map_err(|err| format!("{ENV}: cannot create {}: {err}", path.display()))?;
        warn!(
            "{ENV}: every step waits to write {paths:?} to {}",
            path.display()
        );
        Ok(Self { file, paths, names })
    }

    /// The runtime's names for the tensors, in the order [`Self::write`]
    /// takes them.
    pub(crate) fn names(&self) -> &[&'static str] {
        &self.names
    }

    /// Reads a synchronous step's tensors from its `output` and appends them.
    /// `rows` and `real_rows` are as [`Self::write`] takes them.
    pub(crate) fn read(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        output: &mut TensorMapHandle,
        batch: &ReadyBatch,
        real_rows: Option<&[usize]>,
        rows: usize,
    ) {
        let tensors: Vec<TensorHandle> = (self.names.iter())
            .map(|name| rt.get_tensor_from_map(output, name))
            .collect();
        self.write(rt, batch, real_rows, rows, &tensors);
    }

    /// Appends a step of `rows` launched rows. `batch` holds those rows, or
    /// only the real ones of a padded step, where `real_rows[i]` is the
    /// launched row of its row `i` and every replica is equally wide.
    pub(crate) fn write(
        &mut self,
        rt: &mut dyn RuntimeBridge,
        batch: &ReadyBatch,
        real_rows: Option<&[usize]>,
        rows: usize,
        tensors: &[TensorHandle],
    ) {
        if batch.inert {
            return;
        }
        let mut requests = vec![None; rows];
        for (i, seq) in batch.sequences.iter().enumerate() {
            requests[real_rows.map_or(i, |real| real[i])] = (!seq.is_padding).then_some(seq.id.0);
        }
        let replicas = batch.data_parallel_splits.len().saturating_sub(1).max(1);
        let splits = if real_rows.is_none() && !batch.data_parallel_splits.is_empty() {
            batch.data_parallel_splits.to_vec()
        } else {
            (0..=replicas).map(|r| r * rows / replicas).collect()
        };
        let hosts: Vec<TensorHandle> = (tensors.iter())
            .map(|tensor| rt.copy_tensor_to_host(tensor))
            .collect();
        let step = Step {
            batch: batch.batch_id,
            splits,
            requests,
            outputs: (self.paths.iter().zip(tensors))
                .map(|(path, tensor)| Tensor {
                    path,
                    dtype: rt.tensor_dtype(tensor).max_dtype_name(),
                    shape: rt.tensor_shape(tensor),
                })
                .collect(),
        };
        let mut record = serde_json::to_vec(&step).expect("a step serializes");
        record.push(b'\n');
        for (host, path) in hosts.iter().zip(&self.paths) {
            assert!(!host.is_null(), "{path} did not copy to the host");
            let bytes = rt.tensor_num_elements(host) * rt.tensor_dtype(host).size_bytes();
            // SAFETY: the host copy holds `bytes` bytes and outlives the slice.
            record.extend_from_slice(unsafe {
                std::slice::from_raw_parts(rt.tensor_data(host), bytes)
            });
        }
        // Written whole, so a killed engine leaves at most one partial step.
        if let Err(err) = self.file.write_all(&record) {
            warn!("{ENV}: dropping a step: {err}");
        }
    }
}

/// Refuses the dump on a decoder that has no step to dump.
///
/// # Errors
/// The environment asks for the dump.
pub(crate) fn refuse() -> Result<(), String> {
    match std::env::var_os(ENV) {
        Some(_) => Err(format!(
            "{ENV} dumps the debug outputs of a speculative decoder, and this artifact has none"
        )),
        None => Ok(()),
    }
}

#[cfg(test)]
impl DebugOutputs {
    /// A dump into `file` of tensors named as `(path, runtime name)`.
    pub(crate) fn fake(file: File, outputs: &[(&str, &'static str)]) -> Self {
        Self {
            file,
            paths: outputs.iter().map(|(path, _)| (*path).to_owned()).collect(),
            names: outputs.iter().map(|&(_, name)| name).collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use engine_core::{
        Dtype, RequestId, SequenceInfo,
        test_util::{FakeBridge, FakeTensorMeta},
    };

    use super::*;
    use crate::artifact::executor::tests::plain_decoder_plan;

    /// An ordinary export has nothing to dump, so asking for one stops the
    /// boot before a file is made.
    #[test]
    fn a_graph_without_debug_outputs_refuses_the_dump() {
        let path = std::env::temp_dir().join(format!("debug-refused-{}", std::process::id()));
        let refusal = DebugOutputs::create(&path, &plain_decoder_plan()).err();
        assert!(refusal.is_some_and(|err| err.contains("returns no debug outputs")));
        assert!(!path.exists());
    }

    fn row(id: u64, is_padding: bool) -> SequenceInfo {
        SequenceInfo {
            id: RequestId(id),
            is_padding,
            ..SequenceInfo::default()
        }
    }

    /// The format the dump's readers parse. A padded step names its rows the
    /// same way whether its batch holds the padding rows or only the real
    /// ones, and a step that serves no request leaves no record.
    #[test]
    fn a_step_is_a_json_line_of_its_rows_and_tensors_then_their_bytes() {
        let mut rt = FakeBridge::new();
        for (id, bytes) in [(1, [1, 2, 3, 4]), (2, [5, 6, 7, 8])] {
            rt.set_tensor_meta(
                id,
                FakeTensorMeta {
                    dtype: Dtype::Uint8,
                    num_elements: 4,
                    data: bytes.to_vec(),
                },
            );
            rt.set_tensor_shape(id, vec![2, 2]);
        }
        let path = std::env::temp_dir().join(format!("debug-outputs-{}", std::process::id()));
        let mut dump = DebugOutputs::fake(
            File::create(&path).expect("create the dump"),
            &[("debug.x.0", "output3"), ("debug.x.1", "output4")],
        );
        let tensors = [
            TensorHandle::test_sentinel(1),
            TensorHandle::test_sentinel(2),
        ];
        let launched = ReadyBatch {
            batch_id: 42,
            sequences: [row(7, false), row(0, true), row(8, false), row(9, false)]
                .into_iter()
                .collect(),
            data_parallel_splits: [0, 2, 4].into_iter().collect(),
            ..ReadyBatch::default()
        };
        dump.write(&mut rt, &launched, None, 4, &tensors);
        let real = ReadyBatch {
            sequences: [row(7, false), row(8, false), row(9, false)]
                .into_iter()
                .collect(),
            data_parallel_splits: [0, 1, 3].into_iter().collect(),
            ..launched
        };
        dump.write(&mut rt, &real, Some(&[0, 2, 3]), 4, &tensors);
        let idle = ReadyBatch {
            inert: true,
            ..real
        };
        dump.write(&mut rt, &idle, None, 3, &tensors);

        let line = r#"{"batch":42,"splits":[0,2,4],"requests":[7,null,8,9],"outputs":[{"path":"debug.x.0","dtype":"uint8","shape":[2,2]},{"path":"debug.x.1","dtype":"uint8","shape":[2,2]}]}"#;
        let step = [line.as_bytes(), b"\n", &[1, 2, 3, 4, 5, 6, 7, 8]].concat();
        assert_eq!(std::fs::read(&path).expect("read the dump"), step.repeat(2));
        std::fs::remove_file(&path).expect("remove the dump");
    }
}

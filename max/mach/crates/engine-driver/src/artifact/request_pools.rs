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
//! The pools a decoder graph keeps request state in: what a request's next
//! step reads of its last one, beside its KV cache.
//!
//! The graph names each state in its `request_pools` group and declares a
//! pool of it wherever its rows run. The engine reads only a pool's device and
//! the shape of its rows, so a graph adds a state without an engine change. A
//! request's row is its seat ([`engine_core::SequenceInfo::seat`]), in every
//! pool of its data-parallel replica.

use engine_batch::Field;
use engine_core::{Dtype, ReadyBatch, RuntimeBridge, SequenceInfo, TensorHandle, TensorMapHandle};
use engine_rt::graph_staging::elements;

use crate::artifact::{
    decoder_plan::DecoderPlan,
    planned_input_set::{replica_rows, static_dims},
};

/// Every request pool a decoder's plan declares.
#[derive(Default)]
pub(crate) struct RequestPools(Vec<Pool>);

struct Pool {
    /// The graph input it is wired to.
    slot: usize,
    state: String,
    /// The data-parallel replica whose requests hold its rows.
    replica: usize,
    row_bytes: usize,
    tensor: TensorHandle,
}

impl RequestPools {
    /// Allocates the pools of `plan`, zeroed, on the devices they declare: a
    /// row for each of a replica's `seats`, after row 0, which padding rows
    /// read and write. A replica spans `replica_devices` devices.
    pub(crate) fn allocate(
        rt: &mut dyn RuntimeBridge,
        plan: &DecoderPlan,
        seats: usize,
        replica_devices: usize,
    ) -> Self {
        let rows = i64::try_from(seats + 1).expect("rows fit i64");
        let pools = (plan.inputs.iter().zip(&plan.shapes).enumerate())
            .filter(|(_, (input, _))| input.field == Field::RequestPool)
            .map(|(slot, (input, shape))| {
                let device = DecoderPlan::device_of(input);
                let dtype = Dtype::from_max_name(&input.dtype).expect("checked by DecoderPlan");
                let row = static_dims(&shape[1..]).expect("checked by DecoderPlan");
                let dims: Vec<i64> = std::iter::once(rows).chain(row.iter().copied()).collect();
                Pool {
                    slot,
                    state: input.name.clone(),
                    replica: device / replica_devices,
                    row_bytes: elements(&row) * dtype.size_bytes(),
                    tensor: rt.alloc_gpu_tensor_zeroed_on(&input.path, &dims, dtype, device),
                }
            })
            .collect();
        Self(pools)
    }

    /// Wires each pool to its input of `map`, which must not outlive them.
    pub(crate) fn wire(&self, rt: &mut dyn RuntimeBridge, map: &mut TensorMapHandle) {
        for pool in &self.0 {
            rt.wire_slot(map, pool.slot, &pool.tensor);
        }
    }

    /// Readies the pool rows of `batch` before its step reads them: zeros for
    /// a request's first step in its seat, whose rows an earlier request may
    /// have written, then what the host builds of its state. Each write queues
    /// on the pool's stream, after the steps already launched.
    pub(crate) fn start_rows(&self, rt: &mut dyn RuntimeBridge, batch: &ReadyBatch) {
        for pool in &self.0 {
            for seq in &batch.sequences[replica_rows(batch, pool.replica)] {
                pool.start_row(rt, seq);
            }
        }
    }
}

impl Pool {
    fn start_row(&self, rt: &mut dyn RuntimeBridge, seq: &SequenceInfo) {
        let at = seq.seat as usize * self.row_bytes;
        if seq.first_in_seat {
            rt.zero_tensor_range(&self.tensor, at, self.row_bytes);
        }
        let parts = seq.initial_state.as_deref().unwrap_or_default();
        for part in parts.iter().filter(|part| part.state == self.state) {
            assert!(
                part.offset + part.bytes.len() <= self.row_bytes,
                "a request's initial {} state stays inside its row",
                self.state
            );
            let (bytes, len) = (part.bytes.as_ptr(), part.bytes.len());
            // SAFETY: the bytes live for the call, and the copy reads them
            // before it returns.
            unsafe { rt.copy_to_tensor_range(&self.tensor, at + part.offset, bytes, len) };
        }
    }
}

#[cfg(test)]
mod tests {
    use std::{collections::BTreeMap, sync::Arc};

    use engine_batch::{Compute, Node};
    use engine_core::{ready_batch::StateSegment, test_util::FakeBridge};

    use super::*;
    use crate::artifact::decoder_plan::Resources;

    /// A DP2/TP2 decoder that keeps `states`: the name, dtype and row shape of
    /// each, with a pool on every device of a replica or on its first only.
    fn plan(states: &[(&str, &str, Vec<i64>, bool)]) -> Result<DecoderPlan, String> {
        let leaf = |dtype: &str, rows: &str, row: &[i64], device: usize| {
            let mut shape = vec![serde_json::json!(rows)];
            shape.extend(row.iter().map(|&n| serde_json::json!(n)));
            serde_json::json!({"dtype": dtype, "shape": shape, "device": format!("gpu:{device}")})
        };
        let mut children = vec![serde_json::json!({
            "name": "rows",
            "children": [leaf("uint32", "rows", &[], 0), leaf("uint32", "rows", &[], 2)],
        })];
        for (name, dtype, row, everywhere) in states {
            let pool = |device| leaf(dtype, "request_pool_rows", row, device);
            children.push(if *everywhere {
                serde_json::json!({"name": name, "children": [[pool(0), pool(1)], [pool(2), pool(3)]]})
            } else {
                serde_json::json!({"name": name, "children": [pool(0), pool(2)]})
            });
        }
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "request_pools", "kind": "request_pools", "children": children}
        ]))
        .expect("tree");
        DecoderPlan::new(
            &tree,
            None,
            &BTreeMap::from([("rows".to_owned(), 8)]),
            &Resources {
                data_parallel_degree: 2,
                n_devices: 4,
                compute: Compute::Gpus,
            },
        )
    }

    /// A step of two rows on each replica at the given seats, of requests that
    /// start there or not.
    fn step(rows: [(u32, bool); 4]) -> ReadyBatch {
        ReadyBatch {
            sequences: (rows.into_iter())
                .map(|(seat, first_in_seat)| SequenceInfo {
                    seat,
                    first_in_seat,
                    ..SequenceInfo::default()
                })
                .collect(),
            data_parallel_splits: [0, 2, 4].into_iter().collect(),
            ..ReadyBatch::default()
        }
    }

    /// A state of any name gets a zeroed pool on each device it declares, one
    /// row longer than the replica's seats, and a request's first step in a
    /// seat clears its row of every pool of its replica, and no other row.
    #[test]
    fn a_state_the_engine_does_not_know_starts_from_zeros() {
        let plan = plan(&[
            ("draft_probs", "float32", vec![3, 16], false),
            ("history", "int64", vec![5], true),
        ])
        .expect("the engine plans a state by its shape");
        let mut rt = FakeBridge::new();
        let pools = RequestPools::allocate(&mut rt, &plan, 8, 2);
        let allocs = rt.alloc_calls();
        let made: Vec<_> = (allocs.iter())
            .map(|a| (a.device_index, a.shape.clone(), a.zeroed_on_stream))
            .collect();
        assert_eq!(
            made,
            [
                (0, vec![9, 3, 16], true),
                (2, vec![9, 3, 16], true),
                (0, vec![9, 5], true),
                (1, vec![9, 5], true),
                (2, vec![9, 5], true),
                (3, vec![9, 5], true),
            ]
        );
        let cleared = |rows| {
            let rt = &mut FakeBridge::new();
            let pools = RequestPools::allocate(rt, &plan, 8, 2);
            let ids: Vec<u32> = rt.alloc_calls().iter().map(|a| a.id).collect();
            pools.start_rows(rt, &step(rows));
            (rt.zero_tensor_range_calls().into_iter())
                .map(|zero| {
                    let pool = ids.iter().position(|&id| Some(id) == zero.tensor_id);
                    (pool.expect("a pool"), zero.byte_offset, zero.byte_len)
                })
                .collect::<Vec<_>>()
        };
        let (probs, history) = (3 * 16 * 4, 5 * 8);
        assert_eq!(
            cleared([(3, false), (5, true), (5, false), (1, false)]),
            [
                (0, 5 * probs, probs),
                (2, 5 * history, history),
                (3, 5 * history, history)
            ],
            "only the first replica's request that starts"
        );
        assert_eq!(
            cleared([(3, false), (0, false), (2, false), (0, false)]),
            []
        );
        drop(pools);
    }

    /// The engine sizes a pool, so its rows are symbolic and each row's shape
    /// is fixed.
    #[test]
    fn a_pool_the_engine_cannot_size_is_refused() {
        let tree: Node = serde_json::from_value(serde_json::json!([
            {"name": "request_pools", "kind": "request_pools", "children": [
                {"name": "rows", "children": [{"dtype": "uint32", "shape": ["rows"], "device": "gpu:0"}]},
                {"name": "history", "children": [{"dtype": "int64", "shape": [9, 5], "device": "gpu:0"}]}
            ]}
        ]))
        .expect("tree");
        let one_gpu = Resources {
            data_parallel_degree: 1,
            n_devices: 1,
            compute: Compute::Gpus,
        };
        let dims = BTreeMap::from([("rows".to_owned(), 8)]);
        let err = DecoderPlan::new(&tree, None, &dims, &one_gpu).expect_err("a fixed row count");
        assert!(err.contains("symbolic row count"), "{err}");
    }

    /// A request's state starts from the parts the host built of it, over the
    /// cleared row, and a row that continues keeps its bytes.
    #[test]
    fn a_starting_row_takes_what_the_host_built() {
        let plan = plan(&[
            ("draft_probs", "float32", vec![2], false),
            ("history", "int32", vec![3], false),
        ])
        .expect("plan");
        let mut rt = FakeBridge::new();
        let pools = RequestPools::allocate(&mut rt, &plan, 3, 2);
        let ids: Vec<u32> = rt.alloc_calls().iter().map(|a| a.id).collect();
        let (probs, history) = (2 * 4, 3 * 4);
        // Earlier steps wrote every row.
        for (&id, row) in ids.iter().zip([probs, probs, history, history]) {
            rt.write_device_bytes_id(id, 0, &vec![7; 4 * row]);
        }
        let part = |offset, byte| StateSegment {
            state: "history",
            offset,
            bytes: [byte; 4].into(),
        };
        let mut batch = step([(3, true), (1, false), (1, false), (2, false)]);
        batch.sequences[0].initial_state = Some(Arc::new([part(0, 1), part(8, 2)]));
        pools.start_rows(&mut rt, &batch);
        let started = |row: usize, bytes: &[u8]| {
            let mut pool = vec![7u8; 4 * row];
            pool[3 * row..].copy_from_slice(bytes);
            pool
        };
        assert_eq!(rt.device_bytes_id(ids[0]), started(probs, &[0; 8]));
        assert_eq!(
            rt.device_bytes_id(ids[2]),
            started(history, &[1, 1, 1, 1, 0, 0, 0, 0, 2, 2, 2, 2])
        );
        // The other replica's requests continue.
        assert_eq!(rt.device_bytes_id(ids[1]), vec![7; 4 * probs]);
        assert_eq!(rt.device_bytes_id(ids[3]), vec![7; 4 * history]);
    }
}

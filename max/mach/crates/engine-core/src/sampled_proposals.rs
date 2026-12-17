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
//! Layout metadata for sampled draft proposals.

/// Where a sampled export keeps each row's proposal distribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProbsLayout {
    /// One tensor on device 0.
    Device0,
    /// One tensor per replica on its leader device.
    PerReplica { replicas: usize },
}

impl ProbsLayout {
    /// Number of graph inputs and outputs in this layout.
    #[must_use]
    pub fn slots(self) -> usize {
        match self {
            Self::Device0 => 1,
            Self::PerReplica { replicas } => replicas,
        }
    }

    /// Leader device for `replica` among `n_devices`.
    #[must_use]
    pub fn leader(self, replica: usize, n_devices: usize) -> usize {
        match self {
            Self::Device0 => 0,
            Self::PerReplica { replicas } => replica * (n_devices / replicas),
        }
    }
}

/// Whether the sidecar declares sampled proposals.
#[must_use]
pub fn declares_sampled_proposals(manifest: &serde_json::Value) -> bool {
    matches!(draft_proposal(manifest), Ok(true))
}

/// The sidecar's `runtime_shapes.draft_proposal`: `sampled` means the
/// drafter proposes its own distributions, `argmax` that it does not. A
/// missing or null key reads argmax — the export default — and a malformed
/// one is a refusal.
pub fn draft_proposal(manifest: &serde_json::Value) -> Result<bool, String> {
    match manifest
        .get("runtime_shapes")
        .and_then(|shapes| shapes.get("draft_proposal"))
    {
        None | Some(serde_json::Value::Null) => Ok(false),
        Some(serde_json::Value::String(proposal)) if proposal == "argmax" => Ok(false),
        Some(serde_json::Value::String(proposal)) if proposal == "sampled" => Ok(true),
        Some(other) => Err(format!(
            "runtime_shapes.draft_proposal is recorded as {other}, not \
             \"argmax\" or \"sampled\"; the boot refuses to serve it"
        )),
    }
}

/// The replica count declared by an export's runtime layout.
#[must_use]
pub fn replicas(data_parallel: bool, kv_devices: usize) -> usize {
    if data_parallel { kv_devices.max(1) } else { 1 }
}

/// The maximum padded row count when each replica is capped at its share.
#[must_use]
pub fn padded_row_bound(max_batch_size: usize, replicas: usize) -> usize {
    let replicas = replicas.max(1);
    max_batch_size.div_ceil(replicas) * replicas
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sidecar(proposal: &str) -> serde_json::Value {
        serde_json::json!({ "runtime_shapes": { "draft_proposal": proposal } })
    }

    #[test]
    fn only_a_sampled_sidecar_declares_sampled_proposals() {
        assert!(declares_sampled_proposals(&sidecar("sampled")));
        assert!(!declares_sampled_proposals(&sidecar("argmax")));
        assert!(!declares_sampled_proposals(&serde_json::json!({})));
    }

    #[test]
    fn a_per_replica_layout_keeps_each_replica_on_its_leader() {
        let layout = ProbsLayout::PerReplica { replicas: 2 };
        assert_eq!(layout.slots(), 2);
        assert_eq!([layout.leader(0, 8), layout.leader(1, 8)], [0, 4]);
        assert_eq!(ProbsLayout::Device0.slots(), 1);
        assert_eq!(ProbsLayout::Device0.leader(1, 8), 0);
    }

    #[test]
    fn padded_rows_round_up_to_the_replica_count() {
        assert_eq!(padded_row_bound(79, 4), 80);
        assert_eq!(padded_row_bound(96, 4), 96);
        assert_eq!(padded_row_bound(79, 1), 79);
    }
}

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
//! dKV tier bring-up telemetry, scraped from a real registry: the attached
//! level and the outcome/reason count that says why a boot serves without the
//! tier.

use engine_telemetry::metrics::{
    DkvTierFailure, DkvTierOutcome, DkvTierRefusal, record_dkv_tier_bring_up,
};

mod common;

use common::exposition;

/// The value of the one sample of `name` carrying every tag in `tags`.
fn sample(registry: &prometheus::Registry, name: &str, tags: &[(&str, &str)]) -> Option<f64> {
    exposition(registry)
        .lines()
        .filter(|line| !line.starts_with('#'))
        .find(|line| {
            line.split(['{', ' ']).next() == Some(name)
                && tags
                    .iter()
                    .all(|(k, v)| line.contains(&format!("{k}=\"{v}\"")))
        })
        .and_then(|line| line.rsplit_once(' '))
        .and_then(|(_, value)| value.parse::<f64>().ok())
}

/// A boot that gave up on the tier says so: the level is 0 and the count names
/// the gate. Without these, a pod that never asked for dKV and a pod that lost
/// it export exactly the same series, because the connector never ran.
#[tokio::test]
async fn a_refused_bring_up_records_the_level_and_the_gate() {
    let telemetry = engine_telemetry::test_scope::TestTelemetry::install();
    let registry = telemetry.registry();

    record_dkv_tier_bring_up(DkvTierOutcome::Refused(DkvTierRefusal::UnkeyedIdentity));
    record_dkv_tier_bring_up(DkvTierOutcome::Refused(DkvTierRefusal::PrefixCachingOff));
    record_dkv_tier_bring_up(DkvTierOutcome::Refused(DkvTierRefusal::StageDevices));
    record_dkv_tier_bring_up(DkvTierOutcome::Failed(DkvTierFailure::ReplicaBuffers {
        replica: 3,
    }));

    assert_eq!(
        sample(registry, "max_dkv_tier_attached", &[]),
        Some(0.0),
        "a boot that never attached reads 0 rather than no-data"
    );
    for reason in ["unkeyed-identity", "prefix-caching-off", "stage-devices"] {
        assert_eq!(
            sample(
                registry,
                "max_dkv_tier_bring_up_total",
                &[("outcome", "refused"), ("reason", reason)]
            ),
            Some(1.0),
            "refused {reason}"
        );
    }
    // A gate this build never refused mints no series, so a dashboard's rate
    // over the reasons it cares about stays empty rather than reading zero.
    assert_eq!(
        sample(
            registry,
            "max_dkv_tier_bring_up_total",
            &[("outcome", "refused"), ("reason", "no-unified-cache")]
        ),
        None
    );
    // A failure a single replica caused carries it, so the pod log can name the
    // replica without a join on the boot line.
    assert_eq!(
        sample(
            registry,
            "max_dkv_tier_bring_up_total",
            &[
                ("outcome", "failed"),
                ("reason", "replica-buffers"),
                ("replica", "3")
            ]
        ),
        Some(1.0)
    );
    // A step that fails over every replica at once carries no replica tag,
    // which keeps the series one per pod rather than one per replica.
    record_dkv_tier_bring_up(DkvTierOutcome::Failed(DkvTierFailure::Handshake));
    assert_eq!(
        sample(
            registry,
            "max_dkv_tier_bring_up_total",
            &[("outcome", "failed"), ("reason", "handshake")]
        ),
        Some(1.0)
    );
    // A pipeline stage records its own bring-up, so a stage that lost the
    // tier reads as failed rather than as a pod that never asked for it.
    record_dkv_tier_bring_up(DkvTierOutcome::Failed(DkvTierFailure::PipelineStage));
    assert_eq!(
        sample(
            registry,
            "max_dkv_tier_bring_up_total",
            &[("outcome", "failed"), ("reason", "pipeline-stage")]
        ),
        Some(1.0)
    );

    every_other_give_up_names_its_step(registry);
    a_deferred_tier_reads_attached_once_every_replica_is(registry);

    record_dkv_tier_bring_up(DkvTierOutcome::Attached);
    assert_eq!(
        sample(registry, "max_dkv_tier_attached", &[]),
        Some(1.0),
        "an attach after a refusal is the boot's last word on the tier"
    );
    assert_eq!(
        sample(
            registry,
            "max_dkv_tier_bring_up_total",
            &[("outcome", "attached"), ("reason", "attached")]
        ),
        Some(1.0)
    );
}

/// A boot that defers replicas serves without the tier until each attaches
/// in the background. Deferrals and late attaches are counted per replica, so
/// the two reconcile, and the level reads 1 only once the last waiting replica
/// is in. It never drops back: a late attach recorded after it leaves it at 1.
fn a_deferred_tier_reads_attached_once_every_replica_is(registry: &prometheus::Registry) {
    for replica in [1, 2] {
        record_dkv_tier_bring_up(DkvTierOutcome::Deferred { replica });
    }
    assert_eq!(sample(registry, "max_dkv_tier_attached", &[]), Some(0.0));
    for replica in ["1", "2"] {
        assert_eq!(
            sample(
                registry,
                "max_dkv_tier_bring_up_total",
                &[
                    ("outcome", "deferred"),
                    ("reason", "not-admitted"),
                    ("replica", replica)
                ]
            ),
            Some(1.0),
            "deferred replica {replica}"
        );
    }

    record_dkv_tier_bring_up(DkvTierOutcome::AttachedLate {
        replica: 1,
        every_replica: false,
    });
    assert_eq!(
        sample(registry, "max_dkv_tier_attached", &[]),
        Some(0.0),
        "another replica still waits"
    );

    record_dkv_tier_bring_up(DkvTierOutcome::AttachedLate {
        replica: 2,
        every_replica: true,
    });
    assert_eq!(sample(registry, "max_dkv_tier_attached", &[]), Some(1.0));

    record_dkv_tier_bring_up(DkvTierOutcome::AttachedLate {
        replica: 3,
        every_replica: false,
    });
    assert_eq!(
        sample(registry, "max_dkv_tier_attached", &[]),
        Some(1.0),
        "a late attach never lowers the level"
    );
    for replica in ["1", "2", "3"] {
        assert_eq!(
            sample(
                registry,
                "max_dkv_tier_bring_up_total",
                &[
                    ("outcome", "attached"),
                    ("reason", "late"),
                    ("replica", replica)
                ]
            ),
            Some(1.0),
            "replica {replica}"
        );
    }
}

/// Every other give-up of the bring-up names its step too, so no exit leaves
/// the tier looking as if it was never asked for.
fn every_other_give_up_names_its_step(registry: &prometheus::Registry) {
    for (failure, tags) in [
        (
            DkvTierFailure::ArenaMemory,
            &[("reason", "arena-memory")][..],
        ),
        (
            DkvTierFailure::StoreShards,
            &[("reason", "store-shards")][..],
        ),
        (
            DkvTierFailure::ReplicaMirrors { replica: 1 },
            &[("reason", "replica-mirrors"), ("replica", "1")][..],
        ),
        (
            DkvTierFailure::MirrorCopier,
            &[("reason", "mirror-copier")][..],
        ),
        (DkvTierFailure::Mirrors, &[("reason", "mirrors")][..]),
    ] {
        record_dkv_tier_bring_up(DkvTierOutcome::Failed(failure));
        let tags: Vec<_> = [("outcome", "failed")]
            .into_iter()
            .chain(tags.iter().copied())
            .collect();
        assert_eq!(
            sample(registry, "max_dkv_tier_bring_up_total", &tags),
            Some(1.0),
            "{failure:?}"
        );
    }
}

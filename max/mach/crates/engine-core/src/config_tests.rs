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

use super::*;

/// `--spec` off (the default) means draft rows never merge into a step
/// regardless of what `--num-speculative-tokens` is set to -- clap keeps
/// its own default even when spec is disabled.
#[test]
fn spec_rows_are_not_charged_when_spec_is_disabled() {
    let budget = RoutedExpertRowBudget {
        enable_chunked_prefill: true,
        max_batch_input_tokens: 8192,
        spec_enabled: false,
        num_speculative_tokens: 2,
        per_row_verify: false,
    };
    assert_eq!(routed_expert_rows_charged(&budget, 2048, 4), 8192);
}

/// `select_decode_requests` always admits up to `max_batch_size` decode
/// rows in the same step, independent of the chunked-prefill budget --
/// a small `--max-batch-input-tokens` only caps the prefill portion.
#[test]
fn chunked_prefill_budget_does_not_cap_decode_batch_size() {
    let budget = RoutedExpertRowBudget {
        enable_chunked_prefill: true,
        max_batch_input_tokens: 8,
        spec_enabled: false,
        num_speculative_tokens: 0,
        per_row_verify: false,
    };
    assert_eq!(routed_expert_rows_charged(&budget, 2048, 32), 32);
}

fn synthetic(requested: Option<f32>, recorded: Option<f64>) -> SyntheticAcceptance {
    SyntheticAcceptance {
        requested,
        recorded,
        k: 5,
        narrows_verify: false,
    }
}

#[test]
fn synthetic_acceptance_flag_must_match_the_artifact_record() {
    let check =
        |requested, recorded| check_synthetic_acceptance(synthetic(requested, recorded), "a");
    assert_eq!(check(None, None), Ok(()));
    assert_eq!(check(Some(3.51), Some(3.51)), Ok(()));
    let unacknowledged = check(None, Some(3.51)).unwrap_err();
    assert!(
        unacknowledged.contains("--synthetic-acceptance-length 3.51"),
        "{unacknowledged}"
    );
    let unrecorded = check(Some(3.51), None).unwrap_err();
    assert!(
        unrecorded.contains("max export --synthetic-acceptance-rate"),
        "{unrecorded}"
    );
    let mismatched = check(Some(3.0), Some(3.51)).unwrap_err();
    assert!(mismatched.contains("disagrees"), "{mismatched}");
}

#[test]
fn synthetic_acceptance_length_must_lie_in_one_to_k_plus_one() {
    for length in [1.0_f32, 6.0] {
        let facts = synthetic(Some(length), Some(f64::from(length)));
        assert_eq!(check_synthetic_acceptance(facts, "a"), Ok(()));
    }
    for length in [0.5_f32, 6.5, f32::NAN] {
        let facts = synthetic(Some(length), Some(f64::from(length)));
        let refused = check_synthetic_acceptance(facts, "a").unwrap_err();
        assert!(refused.contains("must be in [1, 6]"), "{length}: {refused}");
    }
}

#[test]
fn synthetic_acceptance_refuses_a_verify_width_below_k() {
    let narrowed = SyntheticAcceptance {
        narrows_verify: true,
        ..synthetic(Some(3.51), Some(3.51))
    };
    let refused = check_synthetic_acceptance(narrowed, "a").unwrap_err();
    assert!(refused.contains("a narrower step"), "{refused}");
    let unflagged = SyntheticAcceptance {
        narrows_verify: true,
        ..synthetic(None, None)
    };
    assert_eq!(check_synthetic_acceptance(unflagged, "a"), Ok(()));
}

#[test]
fn kv_cache_config_default_is_standard_kv_bf16_split_k() {
    // The Default group is a paired K+V bf16 split-K group — the shape
    // and record byte-identity anchor for existing models.
    let kv = KVCacheConfig::default();
    assert_eq!(kv.arity, 2);
    assert_eq!(kv.dtype, Dtype::Bfloat16);
    assert_eq!(kv.dispatch_metadata, DispatchMetadataSchema::split_k());
}

#[test]
fn dispatch_metadata_schema_default_matches_split_k() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen, NumPartitions, QMaxSeqLen};
    let schema = DispatchMetadataSchema::default();
    assert_eq!(schema, DispatchMetadataSchema::split_k());
    assert_eq!(
        schema.fields.as_slice(),
        &[BatchSize, QMaxSeqLen, NumPartitions, MaxCacheValidLen]
    );
    assert_eq!(schema.len(), 4);
    assert!(!schema.is_empty());
}

#[test]
fn dispatch_metadata_schema_alternate_record() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen};
    let schema = DispatchMetadataSchema {
        fields: SmallVec::from_slice(&[BatchSize, MaxCacheValidLen]),
        ..Default::default()
    };
    assert_ne!(schema, DispatchMetadataSchema::split_k());
    assert_eq!(schema.len(), 2);
    assert_eq!(schema.fields.as_slice(), &[BatchSize, MaxCacheValidLen]);
}

#[test]
fn a_self_partitioning_device_record_keeps_the_kernels_field_order() {
    use DispatchMetadataField::{BatchSize, MaxCacheValidLen};
    let schema = DispatchMetadataSchema::device_batch_cache_length();
    assert_eq!(schema.fields.as_slice(), &[BatchSize, MaxCacheValidLen]);
    assert_eq!(schema.residency, MetadataResidency::Device);

    let sparse = KVCacheConfig {
        num_layers: 57,
        num_kv_heads: 4,
        head_dim: 128,
        dispatch_metadata: schema.clone(),
        ..Default::default()
    };
    assert_eq!(sparse.validate(), Ok(()));
    let indexer = KVCacheConfig {
        num_kv_heads: 1,
        arity: 1,
        ..sparse.clone()
    };
    assert_eq!(indexer.validate(), Ok(()));

    // Reordered or extended fields violate the kernel's layout.
    for fields in [
        &[MaxCacheValidLen, BatchSize][..],
        &[
            BatchSize,
            DispatchMetadataField::QMaxSeqLen,
            MaxCacheValidLen,
        ][..],
    ] {
        assert_eq!(
            KVCacheConfig {
                dispatch_metadata: DispatchMetadataSchema {
                    fields: SmallVec::from_slice(fields),
                    residency: MetadataResidency::Device,
                    ..Default::default()
                },
                ..sparse.clone()
            }
            .validate(),
            Err(KVCacheConfigError::UnknownDeviceSchema),
            "{fields:?}",
        );
    }

    // Q heads select MLA's split-K heuristic, which needs a fan-out field.
    assert_eq!(
        KVCacheConfig {
            attn: KvAttn::mla(64),
            ..sparse
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingNumPartitions),
    );
}

#[test]
fn an_mla_latent_with_q_heads_is_valid() {
    let latent = KVCacheConfig {
        num_kv_heads: 1,
        head_dim: 512,
        arity: 1,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        attn: KvAttn::mla(64),
        ..Default::default()
    };
    assert_eq!(latent.validate(), Ok(()));
    assert_eq!(
        KVCacheConfig {
            attn: KvAttn::MHA,
            ..latent
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingQHeads),
    );
}

#[test]
fn bytes_per_page_scales_with_arity_and_dtype() {
    // Default: arity 2, bf16 (2 bytes). page_size 4, 3 layers, 5 heads, 8 dim.
    let kv = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 5,
        head_dim: 8,
        ..Default::default()
    };
    assert_eq!(kv.bytes_per_page(4), 2 * 3 * 4 * 5 * 8 * 2);
    // K-only fp32: arity 1, 4 bytes → half the planes, double the element.
    let kv_f32 = KVCacheConfig {
        num_layers: 3,
        num_kv_heads: 5,
        head_dim: 8,
        arity: 1,
        dtype: Dtype::Float32,
        ..Default::default()
    };
    // arity 1 → planes drop out; element size 4 (fp32).
    assert_eq!(kv_f32.bytes_per_page(4), 3 * 4 * 5 * 8 * 4);
}

#[test]
fn kv_cache_config_validate_accepts_default_and_rejects_bad_fields() {
    let good = KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 1,
        ..Default::default()
    };
    assert_eq!(good.validate(), Ok(()));

    assert_eq!(
        KVCacheConfig {
            arity: 0,
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::ZeroArity)
    );
    assert_eq!(
        KVCacheConfig {
            num_kv_heads: 0,
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::ZeroKvHeads)
    );
    assert_eq!(
        KVCacheConfig {
            dtype: Dtype::Unknown,
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::UnknownDtype)
    );
    assert_eq!(
        KVCacheConfig {
            dispatch_metadata: DispatchMetadataSchema {
                fields: SmallVec::new(),
                ..Default::default()
            },
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::EmptyDispatchSchema)
    );
    // A one-token window is the same defect one step along: the query
    // token attends to itself and to nothing else.
    assert_eq!(
        KVCacheConfig {
            storage: KvStorage::window(1),
            ..good.clone()
        }
        .validate(),
        Err(KVCacheConfigError::DegenerateSlidingWindow)
    );
    // A replay rebuilds a window's pages, never a full group's.
    for caching in [PageCaching::Private, PageCaching::Replayed] {
        assert_eq!(
            KVCacheConfig {
                storage: KvStorage::Full {
                    caching,
                    sparse_offload: false,
                    dcp: Dcp::Off,
                },
                ..good.clone()
            }
            .validate(),
            Err(KVCacheConfigError::RebuiltGroupNotWindow)
        );
    }
    // Two is the shallowest window that reads anything back.
    assert_eq!(
        KVCacheConfig {
            storage: KvStorage::window(2),
            ..good
        }
        .validate(),
        Ok(())
    );
}

/// An MSA index group is replicated across TP because every device holds
/// its one key head whole, so a group marked `msa_index` with more heads
/// is refused rather than stored as one device's shard and broadcast over
/// the others.
#[test]
fn an_msa_index_group_is_one_key_head() {
    let index = KVCacheConfig {
        num_layers: 2,
        num_kv_heads: 1,
        head_dim: 128,
        arity: 1,
        attn: KvAttn::MsaIndex,
        ..Default::default()
    };
    assert_eq!(index.validate(), Ok(()));
    assert_eq!(
        KVCacheConfig {
            num_kv_heads: 4,
            ..index
        }
        .validate(),
        Err(KVCacheConfigError::MsaIndexNotOneKeyHead)
    );
}

/// A host mirror follows one logical page per token, so a compressed
/// group can never hand it pages. A window or ring cannot carry the flag.
#[test]
fn sparse_offload_needs_one_slot_per_token() {
    let good = KVCacheConfig {
        num_layers: 1,
        num_kv_heads: 1,
        head_dim: 1,
        storage: KvStorage::Full {
            caching: PageCaching::Shared,
            sparse_offload: true,
            dcp: Dcp::Off,
        },
        ..Default::default()
    };
    assert_eq!(good.validate(), Ok(()));
    let compressed = KVCacheConfig {
        tokens_per_slot: NonZeroUsize::new(4).expect("nonzero"),
        ..good
    };
    assert_eq!(
        compressed.validate(),
        Err(KVCacheConfigError::SparseOffloadCompressed)
    );
}

/// Residency, `NumPartitions` and `num_q_heads` are one decision spread
/// across three fields. Any two without the third yields a group that runs
/// and is wrong — the flash heuristic on a latent cache, or an eighth slot
/// nothing ever fills — so `validate` must reject each pairing.
#[test]
fn an_incomplete_mla_group_is_rejected_rather_than_run_wrong() {
    let mla = KVCacheConfig {
        num_kv_heads: 1,
        head_dim: 576,
        dispatch_metadata: DispatchMetadataSchema::mla(),
        attn: KvAttn::mla(96),
        ..Default::default()
    };
    assert_eq!(mla.validate(), Ok(()), "the complete tuple");

    // Device-resident, but the heuristic switch is absent: the group would
    // silently take the flash curve off `num_kv_heads`, which is 1.
    assert_eq!(
        KVCacheConfig {
            attn: KvAttn::MHA,
            ..mla.clone()
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingQHeads),
    );

    // Device-resident with Q heads but without `NumPartitions`: nothing
    // computes the fan-out the MLA curve was declared for.
    let no_np = DispatchMetadataSchema {
        fields: SmallVec::from_slice(&[
            DispatchMetadataField::BatchSize,
            DispatchMetadataField::QMaxSeqLen,
        ]),
        residency: MetadataResidency::Device,
        ..Default::default()
    };
    assert_eq!(
        KVCacheConfig {
            dispatch_metadata: no_np,
            ..mla.clone()
        }
        .validate(),
        Err(KVCacheConfigError::MlaSchemaMissingNumPartitions),
    );

    // Q heads on a host schema: the caller expected the MLA curve and the
    // group reserves no eighth slot, so they would not get it.
    assert_eq!(
        KVCacheConfig {
            dispatch_metadata: DispatchMetadataSchema::split_k(),
            ..mla.clone()
        }
        .validate(),
        Err(KVCacheConfigError::QHeadsOnMhaSchema),
    );
}

/// `Ladder512` sizes the host record's `NumPartitions`; a schema without
/// that field, or on the device, would leave the count it computes
/// unread.
#[test]
fn ladder512_needs_a_host_record_with_num_partitions() {
    let ladder = |schema: DispatchMetadataSchema| KVCacheConfig {
        num_layers: 9,
        num_kv_heads: 4,
        head_dim: 320,
        arity: 1,
        dispatch_metadata: DispatchMetadataSchema {
            partition_policy: PartitionPolicy::Ladder512,
            ..schema
        },
        ..KVCacheConfig::default()
    };
    assert_eq!(ladder(DispatchMetadataSchema::split_k()).validate(), Ok(()));
    for schema in [
        DispatchMetadataSchema::device_batch_cache_length(),
        DispatchMetadataSchema {
            fields: SmallVec::from_slice(&[
                DispatchMetadataField::BatchSize,
                DispatchMetadataField::MaxCacheValidLen,
            ]),
            ..DispatchMetadataSchema::split_k()
        },
    ] {
        assert_eq!(
            ladder(schema.clone()).validate(),
            Err(KVCacheConfigError::Ladder512WithoutHostNumPartitions),
            "{schema:?}",
        );
    }
}

#[test]
fn sampler_overrides_default_resolves_to_engine_defaults() {
    // No overrides -> the resolved config is byte-identical to the engine
    // default, so a caller that supplies nothing is unaffected.
    let defaults = SamplerConfig::default();
    let resolved = SamplerOverrides::default().resolve(&defaults).unwrap();
    assert_eq!(resolved, defaults);
}

#[test]
fn sampler_overrides_partial_override_preserves_unset_defaults() {
    // Only temperature + top_p supplied; top_k and seed keep the engine
    // defaults. Confirms omitted fields fall back rather than zeroing.
    let defaults = SamplerConfig {
        repetition_penalty: 1.0,
        temperature: 0.0,
        top_k: 40,
        top_p: 0.9,
        min_p: 0.05,
        seed: 7,
        thinking_temperature: None,
    };
    let overrides = SamplerOverrides {
        temperature: Some(0.5),
        top_p: Some(0.8),
        ..SamplerOverrides::default()
    };
    let resolved = overrides.resolve(&defaults).unwrap();
    assert_eq!(
        resolved,
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.5,
            top_k: 40,
            top_p: 0.8,
            min_p: 0.05,
            seed: 7,
            thinking_temperature: None,
        }
    );
}

#[test]
fn sampler_overrides_full_override_replaces_every_field() {
    let overrides = SamplerOverrides {
        repetition_penalty: None,
        presence_penalty: None,
        frequency_penalty: None,
        temperature: Some(0.7),
        top_k: Some(20),
        top_p: Some(0.95),
        min_p: Some(0.1),
        seed: Some(1234),
        thinking_temperature: None,
    };
    let resolved = overrides.resolve(&SamplerConfig::default()).unwrap();
    assert_eq!(
        resolved,
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 0.7,
            top_k: 20,
            top_p: 0.95,
            min_p: 0.1,
            seed: 1234,
            thinking_temperature: None,
        }
    );
}

#[test]
fn sampler_config_validate_accepts_greedy_and_nucleus_bounds() {
    // temperature == 0 (greedy) and top_p == 1.0 (upper bound) are valid.
    assert!(SamplerConfig::default().validate().is_ok());
    assert!(
        SamplerConfig {
            repetition_penalty: 1.0,
            temperature: 1.5,
            top_k: 1,
            top_p: 1.0,
            min_p: 1.0,
            seed: 0,
            thinking_temperature: None,
        }
        .validate()
        .is_ok()
    );
}

#[test]
fn sampler_config_validate_rejects_bad_temperature() {
    assert_eq!(
        SamplerConfig {
            temperature: -0.1,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTemperature { temperature: -0.1 })
    );
    assert!(matches!(
        SamplerConfig {
            temperature: f32::NAN,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTemperature { .. })
    ));
    assert!(matches!(
        SamplerConfig {
            temperature: f32::INFINITY,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTemperature { .. })
    ));
}

#[test]
fn sampler_config_validate_rejects_nonpositive_top_k() {
    assert_eq!(
        SamplerConfig {
            top_k: 0,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopK { top_k: 0 })
    );
    assert_eq!(
        SamplerConfig {
            top_k: -5,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopK { top_k: -5 })
    );
}

#[test]
fn sampler_config_validate_rejects_top_p_outside_unit_interval() {
    // 0.0 is excluded (open lower bound); > 1.0 is excluded; non-finite too.
    assert_eq!(
        SamplerConfig {
            top_p: 0.0,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopP { top_p: 0.0 })
    );
    assert_eq!(
        SamplerConfig {
            top_p: 1.5,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopP { top_p: 1.5 })
    );
    assert!(matches!(
        SamplerConfig {
            top_p: f32::NAN,
            ..SamplerConfig::default()
        }
        .validate(),
        Err(SamplerConfigError::InvalidTopP { .. })
    ));
}

#[test]
fn sampler_config_validate_rejects_min_p_outside_unit_interval() {
    for min_p in [-0.1, 1.5, f32::NAN, f32::INFINITY] {
        let err = SamplerConfig {
            min_p,
            ..SamplerConfig::default()
        }
        .validate()
        .expect_err("outside [0, 1]");
        assert!(
            matches!(err, SamplerConfigError::InvalidMinP { .. }),
            "{err:?}"
        );
    }
    assert_eq!(
        SamplerOverrides {
            min_p: Some(2.0),
            ..SamplerOverrides::default()
        }
        .resolve(&SamplerConfig::default())
        .map_err(|e| e.to_string()),
        Err("min_p must be finite and in [0, 1], got 2".into())
    );
}

#[test]
fn sampler_config_validate_rejects_a_bad_thinking_temperature() {
    for thinking_temperature in [-0.1, f32::NAN, f32::INFINITY] {
        let err = SamplerConfig {
            thinking_temperature: Some(thinking_temperature),
            ..SamplerConfig::default()
        }
        .validate()
        .expect_err("not finite and >= 0");
        assert!(
            matches!(err, SamplerConfigError::InvalidThinkingTemperature { .. }),
            "{err:?}"
        );
    }
    assert_eq!(
        SamplerOverrides {
            thinking_temperature: Some(-1.0),
            ..SamplerOverrides::default()
        }
        .resolve(&SamplerConfig::default())
        .map_err(|e| e.to_string()),
        Err("thinking_temperature must be finite and >= 0, got -1".into())
    );
}

#[test]
fn a_request_thinking_temperature_overrides_the_engine_default() {
    let defaults = SamplerConfig {
        thinking_temperature: Some(0.6),
        ..SamplerConfig::default()
    };
    let resolve = |thinking_temperature| {
        SamplerOverrides {
            thinking_temperature,
            ..SamplerOverrides::default()
        }
        .resolve(&defaults)
        .unwrap()
        .thinking_temperature
    };
    assert_eq!(resolve(None), Some(0.6));
    assert_eq!(resolve(Some(0.0)), Some(0.0));
    assert_eq!(resolve(Some(1.2)), Some(1.2));
}

#[test]
fn sampler_overrides_resolve_surfaces_validation_error() {
    // A bad override resolves and then fails validation, surfacing the typed
    // error rather than silently clamping.
    let overrides = SamplerOverrides {
        top_p: Some(2.0),
        ..SamplerOverrides::default()
    };
    assert_eq!(
        overrides.resolve(&SamplerConfig::default()),
        Err(SamplerConfigError::InvalidTopP { top_p: 2.0 })
    );
}

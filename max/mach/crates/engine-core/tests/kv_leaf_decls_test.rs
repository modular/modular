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
//! Leaf declarations over the whole model registry (design 3.3, 3.16).

use engine_core::{
    Dcp, KvAttn, KvStorage, LeafDecl, LeafDeclCtx, LeafDeclKind, LeafRole, LeafShape, LeafSource,
    ModelParams, ScratchInit, SpecAlgorithm, SpecScratch, leaf_decls, model_registry,
};

fn model(id: &str) -> ModelParams {
    model_registry::params_for_id(id).unwrap_or_else(|| panic!("{id} is registered"))
}

/// The model as an engine with spec on holds it: draft groups appended.
fn with_spec(id: &str, algorithm: SpecAlgorithm) -> (ModelParams, usize) {
    let mut m = model(id);
    let draft = model_registry::spec_draft_kv_groups(id, algorithm);
    let n = draft.len();
    m.kv_cache_configs.extend(draft);
    (m, n)
}

fn names(d: &[LeafDecl]) -> Vec<&str> {
    d.iter().map(|l| l.name.as_str()).collect()
}

#[test]
fn every_registered_model_declares_a_valid_leaf_list() {
    for id in model_registry::registered_ids() {
        let m = model(id);
        let d = leaf_decls(&m, &LeafDeclCtx::plain(1));
        let groups = m.kv_cache_configs.len();
        // Conv, state unless the pool is conv-only, and GLM-5.3-Flash's tail
        // ring, or the declared leaves when the model lists them instead.
        let rec = m.state_pool.as_ref().map_or(m.recurrent_leaves.len(), |p| {
            1 + usize::from(p.has_recurrence()) + usize::from(p.tail.is_some())
        });
        assert_eq!(d.len(), groups + rec, "{id}");
        let mut seen = std::collections::HashSet::new();
        for l in &d {
            assert!(seen.insert(l.name.clone()), "{id}: duplicate {}", l.name);
            assert_eq!(l.role, LeafRole::Target, "{id}");
        }
        // The coupled leaves are the state pool's, and nothing else is
        // coupled; a lone conv leaf has nothing to couple with.
        let coupled: Vec<_> = d
            .iter()
            .filter(|l| matches!(l.shape, LeafShape::Recurrent { couple: Some(_) }))
            .collect();
        assert_eq!(coupled.len(), if rec > 1 { rec } else { 0 }, "{id}");
    }
}

/// Only an MLA latent and an MSA indexer's key head are the same on every
/// device. Under wide TP (fewer KV heads than devices) devices in different
/// head groups hold different heads, so the leaf is not replicated: dKV and
/// disagg must move every shard. Nor is a decode context parallel (DCP)
/// group's latent: each rank holds its own share of the positions, so saving
/// one rank's page and broadcasting it would hand every other rank the wrong
/// tokens.
#[test]
fn only_mla_and_msa_index_leaves_are_replicated_across_tp() {
    let wide = ModelParams {
        name: "test/wide-tp".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 4,
            head_dim: 128,
            ..Default::default()
        }],
        page_size: 128,
        ..Default::default()
    };
    assert_eq!(
        wide.attention_tp_degree(8),
        8,
        "four heads over eight devices"
    );
    let d = leaf_decls(&wide, &LeafDeclCtx::plain(8));
    assert!(
        !d[0].replicated_across_tp(),
        "a wide-TP leaf is not replicated"
    );

    // No registered model pairs an index cache with DCP, so a synthetic one
    // pins that splitting its positions keeps it from being replicated.
    let index = |dcp_size| ModelParams {
        name: "test/msa-index".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 2,
            num_kv_heads: 1,
            head_dim: 128,
            arity: 1,
            storage: KvStorage::FULL.with_dcp(Dcp::new(dcp_size, 1).expect("a DCP layout")),
            attn: KvAttn::MsaIndex,
            ..Default::default()
        }],
        page_size: 128,
        ..Default::default()
    };
    let replicated =
        |m: &ModelParams| leaf_decls(m, &LeafDeclCtx::plain(8))[0].replicated_across_tp();
    assert!(replicated(&index(1)), "an index leaf is replicated");
    assert!(
        !replicated(&index(2)),
        "a DCP index leaf holds one rank's positions"
    );

    for id in model_registry::registered_ids() {
        let m = model(id);
        for n_devices in [1, 2, 4, 8] {
            let tp = m.attention_tp_degree(n_devices);
            let d = leaf_decls(&m, &LeafDeclCtx::plain(n_devices));
            for (l, kv) in d.iter().zip(&m.kv_cache_configs) {
                assert_eq!(
                    l.replicated_across_tp(),
                    (kv.num_q_heads().is_some() || kv.attn == KvAttn::MsaIndex)
                        && tp > 1
                        && kv.dcp().size() == 1,
                    "{id} at {n_devices} devices: {}",
                    l.name
                );
            }
        }
    }

    let dcp = engine_core::test_models::glm_5_3_nvfp4_dcp(8, 128);
    assert!(dcp.kv_cache_configs.iter().all(|kv| kv.dcp().size() == 8));
    let d = leaf_decls(&dcp, &LeafDeclCtx::plain(8));
    assert!(!d.is_empty());
    for (l, kv) in d.iter().zip(&dcp.kv_cache_configs) {
        assert!(kv.num_q_heads().is_some(), "{} is an MLA leaf", l.name);
        assert!(
            !l.replicated_across_tp(),
            "a DCP8 MLA leaf holds one rank's positions: {}",
            l.name
        );
    }
}

/// MiniMax-M3.1 as `--spec-algorithm dspark` boots it under the NVFP4 KV
/// format: the MSA cache, the indexer's key cache, their scales, then the
/// drafter. MAX's `MSAIndexKVCacheParams` holds the indexer's one key head
/// whole on every device of a replica, so at EP8/DP2 (four devices a replica)
/// the index cache and its scales are replicated, as MAX's dKV connector
/// stores them. At EP8/DP8 a replica is one device and nothing is.
#[test]
fn minimax_m31_replicates_its_index_cache_across_a_replicas_devices() {
    // At eight devices: two TP4 replicas, or eight TP1 ones.
    let replicated = |dp: usize| {
        let (mut m, n) = with_spec(
            "modular/MiniMax-M3.1-preview-ep8-dp8",
            SpecAlgorithm::Dspark,
        );
        m.data_parallel = dp;
        m.apply_kv_cache_format("float4_e2m1fn").expect("packs");
        let ctx = LeafDeclCtx {
            draft_groups: n,
            ..LeafDeclCtx::plain(8)
        };
        leaf_decls(&m, &ctx)
            .into_iter()
            .map(|l| (l.name.clone(), l.replicated_across_tp()))
            .collect::<Vec<_>>()
    };
    let expected = |index: bool| {
        [
            ("g0.full", false),
            ("g1.full", index),
            ("g2.full", false),
            ("g3.full", index),
            ("draft0.window", false),
        ]
        .map(|(name, replicated)| (name.to_owned(), replicated))
    };
    assert_eq!(replicated(2), expected(true));
    assert_eq!(replicated(8), expected(false));
}

#[test]
fn a_window_group_is_a_window_leaf() {
    let m = engine_core::test_models::windowed_full_hybrid();
    let d = leaf_decls(&m, &LeafDeclCtx::plain(2));
    let windows: Vec<_> = d
        .iter()
        .filter(|l| matches!(l.shape.kind(), LeafDeclKind::Window { .. }))
        .collect();
    assert_eq!(windows.len(), 1, "{:?}", names(&d));
    assert!(matches!(
        windows[0].shape.kind(),
        LeafDeclKind::Window { tokens: 512 }
    ));
}

#[test]
fn a_window_draft_leaf_is_zero_initialized() {
    let m = ModelParams {
        name: "test/window-draft".into(),
        kv_cache_configs: smallvec::smallvec![
            engine_core::KVCacheConfig {
                num_layers: 2,
                num_kv_heads: 8,
                head_dim: 128,
                ..Default::default()
            },
            engine_core::KVCacheConfig {
                num_layers: 1,
                num_kv_heads: 8,
                head_dim: 128,
                dtype: engine_core::Dtype::Bfloat16,
                dtype_pinned: true,
                storage: KvStorage::window(4096),
                ..Default::default()
            },
        ],
        ..Default::default()
    };
    let d = leaf_decls(
        &m,
        &LeafDeclCtx {
            n_devices: 1,
            draft_groups: 1,
            scratch: SpecScratch::None,
            image_embeddings: false,
        },
    );
    let draft = d.iter().find(|l| l.role == LeafRole::Draft).unwrap();
    assert!(matches!(
        draft.shape.kind(),
        LeafDeclKind::Window { tokens: 4096 }
    ));
    // The base graph never writes the drafter's cache, so its fresh pages
    // are zeroed; target leaves are written by every forward and are not.
    assert_eq!(draft.scratch_init, ScratchInit::Zero);
    assert!(
        d.iter()
            .filter(|l| l.role == LeafRole::Target)
            .all(|l| l.scratch_init == ScratchInit::None)
    );
}

#[test]
fn a_kvless_model_declares_no_leaves() {
    for id in model_registry::registered_ids() {
        let m = model(id);
        if m.kv_cache_configs.is_empty() && m.state_pool.is_none() {
            assert!(leaf_decls(&m, &LeafDeclCtx::plain(1)).is_empty());
        }
    }
}

/// A conv-only pool (LFM3's short convolutions) declares its conv leaf alone,
/// uncoupled: there is no recurrent leaf to couple it with.
#[test]
fn a_conv_only_pool_declares_one_uncoupled_conv_leaf() {
    let m = ModelParams {
        name: "test/conv-only".into(),
        kv_cache_configs: smallvec::smallvec![engine_core::KVCacheConfig {
            num_layers: 6,
            num_kv_heads: 8,
            head_dim: 64,
            ..Default::default()
        }],
        page_size: 128,
        state_pool: Some(engine_core::StatePoolConfig::conv_only(
            18,
            2048,
            6,
            engine_core::Dtype::Bfloat16,
        )),
        ..Default::default()
    };
    let d = leaf_decls(&m, &LeafDeclCtx::plain(1));
    assert_eq!(names(&d), ["g0.full", "rec.conv"]);
    let conv = &d[1];
    assert_eq!(
        (conv.shape, conv.source),
        (LeafShape::Recurrent { couple: None }, LeafSource::RecConv)
    );
}

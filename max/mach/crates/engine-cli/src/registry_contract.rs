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
//! Every registered model's engine contract against a checked-in golden.
//!
//! One row per (model, facet): the model's device-independent identity
//! (`meta`), then the device-major input slot map and the KV geometry at one
//! device and, for a multi-device entry, at two, four and eight, the
//! decode-capture decision, the reachable capture partition shapes, and the
//! startup-gate verdict `engine-cli` reaches under default flags. A
//! change that moves any existing model's contract fails here, naming the
//! row, so a PR that only adds a model adds only its own rows and leaves every
//! existing row byte-identical.
//!
//! Regenerate after an intended change, then review the diff:
//!
//! ```text
//! MACH_REGEN_REGISTRY_GOLDEN=1 cargo test -p engine-cli registry_contract
//! ```

use std::{
    collections::{HashMap, HashSet},
    fmt::Write as _,
};

use clap::Parser;
use engine_core::{
    Config, DispatchMetadataField, InputSlotMap, ModelParams, PartitionPolicy, SpecAlgorithm,
    model_registry,
};
use engine_kv::{CaptureGeometry, PartitionShape};
use engine_rt::graph_capture_manager::{key_carries_m3_dense_split, m3_dense_key_fields};
use serde_json::{Value, json};
use smallvec::SmallVec;

use super::{Cli, Startup};

const GOLDEN: &str = include_str!("../testdata/registry_contract.jsonl");
const GOLDEN_PATH: &str = "testdata/registry_contract.jsonl";
/// The comment block at the top of the golden. Regeneration writes it back,
/// and readers skip lines that start with `#`.
const GOLDEN_HEADER: &str = "\
# Do NOT add new entries to the Mach model registry (exceptions: DI and PP).
# Serve a new model from its `max export` pipeline artifact through
# engine-executor instead, following
# .agents/skills/model-migration/migrations/0004-mach-registry-to-model-agnostic-msn.md
# If you are unsure, ask in #project-max-serve-next.
# Lines starting with `#` are comments; every other line is one JSON row.
";
const REGEN_ENV: &str = "MACH_REGEN_REGISTRY_GOLDEN";

/// B200's SM count; the partition curve only moves the shapes, not which
/// models share them.
const SM_COUNT: usize = 148;
const SHAPE_BATCHES: [usize; 3] = [1, 8, 32];
const SHAPE_SEQ_LENS: [usize; 2] = [8192, 32_768];

/// The device counts each entry is checked at: one device always, and two,
/// four and eight when it is tensor- or expert-parallel servable. `true` marks
/// an `--ep` form.
/// The registry does not record which of these an entry is built for, so a
/// count it cannot serve is pinned by its `gates@` refusal.
fn device_forms(id: &str) -> Vec<(usize, bool)> {
    let mut forms = vec![(1, false)];
    let ep = model_registry::is_ep_servable(id);
    if model_registry::is_tp_servable(id) || ep {
        forms.extend([(2, ep), (4, ep), (8, ep)]);
    }
    forms
}

/// The device-independent identity a request path and a spec boot read: the
/// stop tokens, the vocabulary the sampler sees, how weights are adapted at
/// load, and the registry's spec and load capabilities.
fn meta_row(id: &str, model: &ModelParams) -> Value {
    let algorithms: Vec<String> = [
        SpecAlgorithm::Mtp,
        SpecAlgorithm::Dflash2,
        SpecAlgorithm::Dflash,
    ]
    .into_iter()
    .filter(|a| model_registry::model_supports_spec_algorithm(id, *a))
    .map(|a| format!("{a:?}"))
    .collect();
    json!({
        "eos": model.eos_token_ids.as_slice(),
        "vocab": model.vocab_size,
        "sampleable_vocab": model.sampleable_vocab_size,
        "weight_adaptation": format!("{:?}", model.weight_adaptation),
        "spec_algorithms": algorithms,
        "spec_state_rollback": model_registry::supports_spec_state_rollback(id),
        "spec_draft_in_checkpoint": model_registry::spec_draft_is_in_checkpoint(id),
        "mtp_drafter": format!("{:?}", model.mtp_drafter),
        "spec_mixed_verify": model
            .spec_mixed_verify
            .iter()
            .map(|a| format!("{a:?}"))
            .collect::<Vec<_>>(),
        "strict_load": model_registry::requires_strict_load(id),
        "verified_device_counts": model_registry::verified_device_counts(id),
    })
}

/// The vision-serving facet, one row per vision-capable entry: the registry's
/// encoder family and the per-modality soft-token ids the media path scans
/// the prompt for. A family/prompt-contract drift here breaks image serving
/// at request time, far from the line that moved.
fn vision_row(model: &ModelParams) -> Value {
    let tokens = model_registry::multimodal_tokens_for_id(&model.name)
        .expect("a vision row is only emitted for a vision-capable entry");
    let modality = |m: engine_core::ModalityTokens| {
        json!({
            "soft_token_id": m.soft_token_id,
            "begin_token_id": m.begin_token_id,
            "end_token_id": m.end_token_id,
        })
    };
    json!({
        "vision_family": format!("{:?}", model.vision_family),
        "image": modality(tokens.image),
        "video": tokens.video.map(modality),
    })
}

/// The assigned top-level fields as `[name, base, width]`; unused fields are
/// left out, so a field added later does not move an existing row.
fn slot_row(map: &InputSlotMap, n_devices: usize) -> Value {
    let c = &map.field_cardinality;
    let mut fields = Vec::new();
    for (name, slot, cardinality) in [
        (
            "data_parallel_splits",
            map.data_parallel_splits,
            engine_core::Cardinality::Single,
        ),
        (
            "host_input_row_offsets",
            map.host_row_offsets,
            engine_core::Cardinality::Single,
        ),
        ("tokens", map.tokens, c.tokens),
        ("row_offsets", map.row_offsets, c.row_offsets),
        ("return_n_logits", map.return_n_logits, c.return_n_logits),
        ("image_embeddings", map.image_embeddings, c.image_embeddings),
        (
            "image_token_indices",
            map.image_token_indices,
            c.image_token_indices,
        ),
        ("signal_buffer", map.signal_buffer, c.signal_buffer),
        (
            "indexer_score_scratch",
            map.indexer_score_scratch,
            c.indexer_score_scratch,
        ),
        (
            "token_positions",
            map.token_positions,
            engine_core::Cardinality::Single,
        ),
    ] {
        if slot != InputSlotMap::UNUSED {
            fields.push(json!([name, slot, cardinality.count(n_devices)]));
        }
    }
    let extras: Vec<Value> = map
        .extra_inputs
        .iter()
        .enumerate()
        .map(|(i, e)| {
            json!([
                e.name,
                format!("{:?}", e.kind),
                map.extra_input_slot(i, n_devices),
                e.kind.width(n_devices),
            ])
        })
        .collect();
    json!({
        "total": map.total_slots(n_devices),
        "valid": map.validate_device_major(n_devices).is_ok(),
        "fields": fields,
        "kv_starts": map.kv_cache_group_start.as_slice(),
        // One width for every group; every registered model is uniform.
        "kv_width": map.kv_group_width,
        "extras": extras,
        "state_pool": map.state_pool.map(|s| format!("{s:?}")),
    })
}

fn kv_row(model: &ModelParams, n_devices: usize) -> Value {
    let groups: Vec<Value> = model
        .kv_cache_configs
        .iter()
        .map(|kv| {
            let schema = &kv.dispatch_metadata;
            let mut group = json!({
                "layers": kv.num_layers,
                "heads": kv.num_kv_heads,
                "heads_per_device": kv.kv_heads_per_device(model.attention_tp_degree(n_devices)),
                "head_dim": kv.head_dim,
                "arity": kv.arity,
                "dtype": format!("{:?}", kv.dtype),
                "dtype_pinned": kv.dtype_pinned,
                "window": kv.sliding_window(),
                "q_heads": kv.num_q_heads(),
                "schema": format!("{:?}/{:?}", schema.fields.as_slice(), schema.residency),
                "group_width": schema.kv_group_width(),
                "capture_keyable": schema.is_capture_compatible(),
            });
            // Only where it is not the default, so existing rows stay put.
            if schema.partition_policy != PartitionPolicy::Legacy {
                group["partition_policy"] = json!(format!("{:?}", schema.partition_policy));
            }
            if schema.unread {
                group["record_unread"] = json!(true);
            }
            group
        })
        .collect();
    let mut row = json!({
        "page_size": model.page_size,
        "bytes_per_page": model.bytes_per_page_on_device(n_devices),
        "groups": groups,
    });
    // A DCP-sharded page holds `page_size / dcp_size` rows on each device, the
    // page size its graph is exported with. Only where sharded, so existing
    // rows stay put.
    if model.dcp_size() > 1 {
        row["dcp_size"] = json!(model.dcp_size());
    }
    if model.dcp_interleave() > 1 {
        row["dcp_interleave"] = json!(model.dcp_interleave());
    }
    row
}

/// The leaves the registry declares for the model with no speculation:
/// kind, role, source and coupling, no sizing (the adapter sizes them).
fn leaves_row(model: &ModelParams, n_devices: usize) -> Value {
    let leaves: Vec<Value> =
        engine_core::leaf_decls(model, &engine_core::LeafDeclCtx::plain(n_devices))
            .iter()
            .map(|l| {
                json!({
                    "name": l.name,
                    "kind": format!("{:?}", l.shape.kind()),
                    "role": format!("{:?}", l.role),
                    "source": format!("{:?}", l.source),
                    "replicated": l.replicated_across_tp(),
                    "couple": match l.shape {
                        engine_core::LeafShape::Recurrent { couple } => couple,
                        _ => None,
                    },
                })
            })
            .collect();
    json!({
        "leaves": leaves,
    })
}

fn capture_row(model: &ModelParams) -> Value {
    json!({
        "schema_blocker": model.decode_capture_blocker(),
    })
}

/// One reachable decode shape, with the dense route's splits its run adds to
/// the graph key (empty unless the key carries them).
struct ShapeKeys {
    shape: PartitionShape,
    m3_dense: Vec<(usize, SmallVec<[usize; 6]>)>,
}

/// The shapes as `per_group_np:cache_length:max_cache_length;` entries. M3
/// also records each probe length and its capped dense fields. This is what
/// [`shapes_digest`] hashes, and what a failing `shapes@` row prints.
fn shapes_text(shapes: &[ShapeKeys]) -> String {
    let mut text = String::new();
    for ShapeKeys { shape: s, m3_dense } in shapes {
        let _ = write!(
            text,
            "{:?}:{}:{}",
            s.per_group_np.as_slice(),
            s.cache_length,
            s.max_cache_length
        );
        if !m3_dense.is_empty() {
            let _ = write!(text, ":m3={m3_dense:?}");
        }
        text.push(';');
    }
    text
}

/// FNV-1a over [`shapes_text`]: the lists run to hundreds of entries, so the
/// row keeps their count and a digest.
fn shapes_digest(shapes: &[ShapeKeys]) -> String {
    let hash = shapes_text(shapes)
        .bytes()
        .fold(0xcbf2_9ce4_8422_2325_u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3)
        });
    format!("{}:{hash:016x}", shapes.len())
}

/// The reachable shapes per `bs{batch}/len{max_seq_len}` cell, each with the
/// deep-head splits and M3 dense probe fields warmup keys inside it. Uses
/// `GraphCaptureManager`'s probe lengths and key-field builders, with
/// `max_cache_valid_len` = cache length plus the one decode token.
fn shape_cells(model: &ModelParams, n_devices: usize) -> Vec<(String, Vec<ShapeKeys>)> {
    let mut cells = Vec::new();
    // At the heads one attention replica's device runs, as the shapes below
    // count them: a data-parallel entry's replicas span fewer devices.
    if engine_kv::dispatch::mla_dispatch_unsupported(model, model.attention_tp_degree(n_devices))
        .is_some()
    {
        return cells;
    }
    for max_seq_len in SHAPE_SEQ_LENS {
        let config = Config {
            max_batch_size: 32,
            max_seq_len,
            device_ordinals: if n_devices > 1 {
                (0..n_devices).collect()
            } else {
                Vec::new()
            },
            ..Config::default()
        };
        let geometry = CaptureGeometry::from_registry(&config, model);
        for batch in SHAPE_BATCHES {
            let shapes = geometry
                .reachable_partition_shapes(SM_COUNT, batch)
                .into_iter()
                .map(|shape| {
                    let m3_dense = if key_carries_m3_dense_split(&geometry) {
                        engine_rt::decode_probe_lengths(&geometry, &shape)
                            .map(|len| {
                                let rows = model.kv_cache_configs.iter().map(|kv| {
                                    kv.dispatch_metadata
                                        .fields
                                        .iter()
                                        .map(|field| {
                                            if *field == DispatchMetadataField::MaxCacheValidLen {
                                                i64::try_from(len + 1)
                                                    .expect("cache length fits in i64")
                                            } else {
                                                0
                                            }
                                        })
                                        .collect::<Vec<_>>()
                                });
                                (len, m3_dense_key_fields(&geometry, batch, SM_COUNT, rows))
                            })
                            .collect()
                    } else {
                        Vec::new()
                    };
                    ShapeKeys { shape, m3_dense }
                })
                .collect();
            cells.push((format!("bs{batch}/len{max_seq_len}"), shapes));
        }
    }
    cells
}

fn shapes_row(model: &ModelParams, n_devices: usize) -> Value {
    Value::Object(
        shape_cells(model, n_devices)
            .into_iter()
            .map(|(cell, shapes)| (cell, Value::String(shapes_digest(&shapes))))
            .collect(),
    )
}

/// The expanded shapes of each cell whose digest moved between two
/// `shapes@` rows, so a failure names the shapes rather than two digests.
/// Only the current side can be expanded; the golden keeps digests alone.
fn shapes_moved(was: &str, now: &str) -> String {
    let (Ok(was), Ok(now)) = (
        serde_json::from_str::<Value>(was),
        serde_json::from_str::<Value>(now),
    ) else {
        return String::new();
    };
    let (Some(id), Some(n_devices)) = (
        now[0].as_str(),
        now[1]
            .as_str()
            .and_then(|f| f.strip_prefix("shapes@"))
            .and_then(|n| n.parse().ok()),
    ) else {
        return String::new();
    };
    let Some(model) = model_registry::params_for_id(id) else {
        return String::new();
    };
    let mut out = String::new();
    for (cell, shapes) in shape_cells(&model, n_devices) {
        if was[2][&cell] != now[2][&cell] {
            let _ = write!(out, "\n    {cell} now: {}", shapes_text(&shapes));
        }
    }
    out
}

/// The argv every registry-wide boot shares: the per-form tail — `--devices`
/// for a multi-device form, `--ep` with its init MEF for an expert-parallel
/// one.
pub(crate) fn boot_argv_tail(argv: &mut Vec<String>, n_devices: usize, ep: bool) {
    if n_devices > 1 {
        let devices = (0..n_devices)
            .map(|d| d.to_string())
            .collect::<Vec<_>>()
            .join(",");
        argv.push("--devices".to_owned());
        argv.push(devices);
    }
    if ep {
        argv.extend(
            ["--ep", "--ep-init-mef", "/dev/null"]
                .into_iter()
                .map(str::to_owned),
        );
    }
}

/// The verdict `engine-cli` reaches under default flags plus the ones the
/// entry needs to boot at all (`--no-sampler`, `--devices`, `--ep` for an
/// expert-parallel form): the whole of `main`'s `resolve_startup`, with the
/// artifact paths left at defaults.
fn gate_row(id: &str, model: &ModelParams, n_devices: usize, ep: bool) -> Value {
    let mut argv = [
        "engine-cli",
        "--model-id",
        id,
        "--model-mef-path",
        "/dev/null",
        "--weights-path",
        "/dev/null",
        "--no-sampler",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect::<Vec<_>>();
    boot_argv_tail(&mut argv, n_devices, ep);
    let cli = super::with_overlap_default(Cli::try_parse_from(argv).expect("default flags parse"));
    let verdict = super::config_from_mef_flags(&cli)
        .and_then(|config| super::resolve_startup(&cli, config, model, false, |_| {}))
        .map(|startup| {
            let Startup {
                config,
                sched,
                relaxed_capture,
                ..
            } = startup;
            json!({
                "capture": config.enable_graph_capture,
                "capture_relaxed": relaxed_capture,
                "eager_decode": config.enable_graph_capture
                    && model.decode_capture_blocker().is_some(),
                "prefix": config.enable_prefix_caching,
                "chunked_prefill": sched.enable_chunked_prefill,
            })
        });
    match verdict {
        Ok(v) => v,
        Err(e) => json!({ "refused": e }),
    }
}

/// Whether golden row `g` and generated row `row` hold the same JSON.
/// Compared as values, not text: a workspace build turns on `serde_json`'s
/// `preserve_order` through feature unification, which changes key order but
/// not content.
fn same_row(g: &str, row: &str) -> bool {
    let parse = |r: &str| serde_json::from_str::<Value>(r).expect("a row parses");
    parse(g) == parse(row)
}

fn rows() -> Vec<String> {
    let mut rows = Vec::new();
    let mut push = |id: &str, facet: String, value: Value| {
        rows.push(serde_json::to_string(&json!([id, facet, value])).expect("row serializes"));
    };
    for id in model_registry::registered_ids() {
        let model = model_registry::params_for_id(id).expect("a registered id builds");
        push(id, "meta".to_owned(), meta_row(id, &model));
        if model_registry::multimodal_tokens_for_id(id).is_some() {
            push(id, "vision".to_owned(), vision_row(&model));
        }
        for (n_devices, ep) in device_forms(id) {
            let map = model.expanded_input_slots(n_devices);
            push(
                id,
                format!("slots@{n_devices}"),
                map.map_or_else(
                    |e| json!({ "error": format!("{e:?}") }),
                    |m| slot_row(&m, n_devices),
                ),
            );
            push(id, format!("kv@{n_devices}"), kv_row(&model, n_devices));
            push(
                id,
                format!("leaves@{n_devices}"),
                leaves_row(&model, n_devices),
            );
            push(id, format!("capture@{n_devices}"), capture_row(&model));
            push(
                id,
                format!("shapes@{n_devices}"),
                shapes_row(&model, n_devices),
            );
            push(
                id,
                format!("gates@{n_devices}{}", if ep { "+ep" } else { "" }),
                gate_row(id, &model, n_devices, ep),
            );
        }
    }
    rows
}

#[test]
fn registry_contract_matches_the_golden() {
    let rows = rows();
    if std::env::var_os(REGEN_ENV).is_some() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(GOLDEN_PATH);
        let mut text = String::from(GOLDEN_HEADER);
        text.push_str(&rows.join("\n"));
        text.push('\n');
        std::fs::write(&path, text).expect("write the golden");
        return;
    }
    assert!(
        GOLDEN.starts_with(GOLDEN_HEADER),
        "the golden lost its header comment; regenerate with \
         {REGEN_ENV}=1 cargo test -p engine-cli registry_contract"
    );
    let golden: Vec<&str> = GOLDEN.lines().filter(|l| !l.starts_with('#')).collect();
    let key = |row: &str| -> String {
        let v: Value = serde_json::from_str(row).expect("a golden row parses");
        format!(
            "{} {}",
            v[0].as_str().unwrap_or(""),
            v[1].as_str().unwrap_or("")
        )
    };
    let by_key: HashMap<String, &str> = golden.iter().map(|g| (key(g), *g)).collect();
    let row_keys: HashSet<String> = rows.iter().map(|r| key(r)).collect();
    let mut diffs = Vec::new();
    for row in &rows {
        match by_key.get(&key(row)) {
            None => diffs.push(format!("new row: {row}")),
            Some(g) if !same_row(g, row) => diffs.push(format!(
                "changed:\n  was {g}\n  now {row}{}",
                shapes_moved(g, row)
            )),
            Some(_) => {}
        }
    }
    for g in &golden {
        if !row_keys.contains(&key(g)) {
            diffs.push(format!("gone: {g}"));
        }
    }
    assert!(
        diffs.is_empty(),
        "{} registry contract row(s) moved; if intended, regenerate with \
         {REGEN_ENV}=1 cargo test -p engine-cli registry_contract and review the \
         diff:\n{}",
        diffs.len(),
        diffs.join("\n"),
    );
    assert_eq!(rows.len(), golden.len(), "row order or duplicates differ");
    assert!(
        rows.iter().zip(&golden).all(|(r, g)| r == g),
        "rows match but their order moved; regenerate"
    );
}

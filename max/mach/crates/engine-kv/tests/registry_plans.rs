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
//! Invariants over every registered model's KV plan (design 8.3).
//!
//! For each registry entry, at each device count it can serve at, and for the
//! base run and every speculative algorithm it supports: derive the `KvSpec`
//! from the registry's leaf declarations, plan it on a nominal pool, and
//! check properties every plan must hold. No graph, no GPU, milliseconds.

use engine_core::{LeafDeclCtx, ModelParams, SpecAlgorithm, SpecScratch, model_registry};
use engine_kv::{
    derive::{DeriveInput, Derived, derive},
    pool::{
        geometry::{
            Plan, SearchBounds, local_window_anchor_stride, plan_with_bounds,
            tier_window_anchor_stride,
        },
        spec::{LeafKind, window_pages},
    },
};
use serde_json::{Value, json};

/// `--kv-jenga-max-padding-fraction 0.1`: the padded plan the refusal check
/// also covers.
const PADDING_FRACTION: f64 = 0.1;

/// A nominal per-device pool: large enough that every model that fits its
/// target hardware plans, small enough that a runaway huge page shows.
const NOMINAL_POOL_BYTES: u64 = 128 << 30;
const NOMINAL_MAX_SEQ_LEN: u32 = 65_536;
const NOMINAL_MAX_BATCH: u32 = 32;

/// The device counts each entry is planned at: its verified counts when the
/// registry lists them, else one device and, when it is tensor or expert
/// parallel servable, two, four and eight.
fn device_counts(id: &str) -> Vec<usize> {
    let verified = model_registry::verified_device_counts(id);
    if !verified.is_empty() {
        return verified.to_vec();
    }
    let mut counts = vec![1];
    if model_registry::is_tp_servable(id) || model_registry::is_ep_servable(id) {
        counts.extend([2, 4, 8]);
    }
    counts
}

const ALGORITHMS: [SpecAlgorithm; 4] = [
    SpecAlgorithm::Mtp,
    SpecAlgorithm::Dflash2,
    SpecAlgorithm::Dflash,
    SpecAlgorithm::Dspark,
];

/// The model as a spec run holds it (draft groups appended) with its leaf
/// context.
fn spec_run(id: &str, algorithm: SpecAlgorithm, n_devices: usize) -> (ModelParams, LeafDeclCtx) {
    let mut model = model_registry::params_for_id(id).expect("registered");
    let draft = model_registry::spec_draft_kv_groups(id, algorithm);
    let draft_groups = draft.len();
    model.kv_cache_configs.extend(draft);
    // The Qwen3.8-27B export is ring-only; every other model snapshots.
    let ring_export = model.state_pool.as_ref().is_some_and(|p| p.ring.is_some());
    let scratch = SpecScratch::for_model(&model, ring_export);
    (
        model,
        LeafDeclCtx {
            n_devices,
            draft_groups,
            scratch,
            image_embeddings: false,
        },
    )
}

/// Derive and plan one registry row, or the row's refusal already prefixed
/// with the stage that produced it.
fn plan_one(
    model: &ModelParams,
    ctx: LeafDeclCtx,
    fraction: f64,
) -> Result<(Derived, Plan), String> {
    let prefix_caching = !engine_core::Config::prefix_caching_blocked_by(model);
    let input = DeriveInput {
        model,
        ctx,
        max_seq_len: NOMINAL_MAX_SEQ_LEN,
        max_batch_size: NOMINAL_MAX_BATCH,
        prefix_caching,
    };
    let derived = derive(&input).map_err(|e| format!("derive: {e}"))?;
    let bounds = SearchBounds {
        max_padding_fraction: fraction,
        ..SearchBounds::default()
    };
    let planned = plan_with_bounds(&derived.spec, NOMINAL_POOL_BYTES, None, &bounds)
        .map_err(|e| format!("plan: {e}"))?;
    Ok((derived, planned))
}

fn plan_row(model: &ModelParams, ctx: LeafDeclCtx, fraction: f64) -> Value {
    let (derived, planned) = match plan_one(model, ctx, fraction) {
        Err(e) => return json!({ "error": e }),
        Ok(v) => v,
    };
    let layout = planned
        .layout
        .as_ref()
        .expect("a planned spec has a layout");
    let leaves: Vec<Value> = planned
        .leaves
        .iter()
        .zip(&layout.leaves)
        .map(|(pl, b)| {
            json!({
                "name": pl.name,
                "kind": format!("{:?}", pl.class.kind()),
                "role": format!("{:?}", pl.role),
                "bytes": b.data_bytes,
                "stride": b.stride,
                "pad_bytes": b.stride - b.data_bytes,
                "ratio": pl.ratio,
                "couple": pl.class.couple().map(|c| c.0),
                "replicated": pl.replicated_across_tp,
            })
        })
        .collect();
    json!({
        "page_size": planned.page_size,
        "prefix_caching": planned.prefix_caching,
        "replicas": derived.replicas,
        "huge_bytes": layout.huge_bytes,
        "huge_pages": planned.huge_pages,
        "rung_period_pages": planned.rung_period_pages,
        "local_anchor_stride_pages": local_window_anchor_stride(&planned),
        "tier_anchor_stride_pages": tier_window_anchor_stride(&planned),
        "leaves": leaves,
    })
}

/// The whole registry space, one row each: every registered
/// entry, at each device count it can serve at, for the base run and every
/// speculative algorithm it supports. Both consumers share this walk: [`rows`]
/// maps these through [`plan_row`] and [`planned_rows`] through [`plan_one`],
/// so a row filter added here moves both.
fn registry_runs() -> Vec<(&'static str, String, ModelParams, LeafDeclCtx)> {
    let mut runs = Vec::new();
    for id in model_registry::registered_ids() {
        for n in device_counts(id) {
            runs.push((
                id,
                format!("plan@{n}"),
                model_registry::params_for_id(id).expect("registered"),
                LeafDeclCtx::plain(n),
            ));
            for algorithm in ALGORITHMS {
                // A drafter answers to its descriptor's methods as well as
                // to the entry's `spec_algorithms`, so ask both.
                if !model_registry::model_supports_spec_algorithm(id, algorithm)
                    && model_registry::spec_drafter(id, algorithm).is_none()
                {
                    continue;
                }
                let (model, ctx) = spec_run(id, algorithm, n);
                runs.push((id, format!("plan+{algorithm}@{n}"), model, ctx));
            }
        }
    }
    runs
}

fn rows(fraction: f64) -> Vec<String> {
    registry_runs()
        .into_iter()
        .map(|(id, facet, model, ctx)| {
            serde_json::to_string(&json!([id, facet, plan_row(&model, ctx, fraction)]))
                .expect("row serializes")
        })
        .collect()
}

/// The same registry space as [`rows`], with each row's planned `Plan` (or
/// its refusal), so a test can read the plan's own leaves.
fn planned_rows(fraction: f64) -> Vec<(String, String, Option<Plan>)> {
    registry_runs()
        .into_iter()
        .map(|(id, facet, model, ctx)| {
            let plan = plan_one(&model, ctx, fraction).ok().map(|(_, p)| p);
            (id.to_string(), facet, plan)
        })
        .collect()
}

/// A row whose cached windows all have one size `W` keeps the tier stride at
/// `8W`. The rows with two window sizes are pinned by
/// `the_tier_stride_is_8w_of_the_widest_window`.
#[test]
fn single_window_rows_keep_the_8w_tier_stride() {
    let mut checked = 0;
    for (id, facet, planned) in planned_rows(0.0) {
        let Some(planned) = planned else {
            continue;
        };
        let windows: std::collections::BTreeSet<u32> = planned
            .leaves
            .iter()
            .filter(|l| l.class.cacheable())
            .filter_map(|l| match l.class.kind() {
                LeafKind::Window { tokens } => Some(window_pages(tokens, planned.page_size)),
                _ => None,
            })
            .collect();
        let [w] = windows.into_iter().collect::<Vec<_>>()[..] else {
            continue;
        };
        assert_eq!(tier_window_anchor_stride(&planned), 8 * w, "{id} {facet}");
        checked += 1;
    }
    assert!(
        checked > 0,
        "no single-window row: did the leaf kinds change?"
    );
}

/// Every model that has KV declares leaves that plan at some device count, or
/// refuses with a named reason (an unpad-able leaf), never panics.
#[test]
fn every_plan_row_plans_or_names_its_refusal() {
    for row in rows(0.0).into_iter().chain(rows(PADDING_FRACTION)) {
        let v: Value = serde_json::from_str(&row).expect("row parses");
        let body = &v[2];
        if let Some(e) = body.get("error") {
            let msg = e.as_str().unwrap_or("");
            assert!(
                msg.contains("--kv-jenga-max-padding-fraction")
                    || msg.contains("boot check")
                    || msg.contains("cannot hold"),
                "{}: {msg}",
                v[0]
            );
        }
    }
}

/// Every paged leaf of every registered model declares a stride alignment (its
/// graph reads `page_stride`; boot refuses a padded plan on a MEF whose sidecar
/// lacks `page_stride_honored`), and no recurrent or scratch leaf does.
#[test]
fn every_paged_leaf_opts_in_and_no_other_does() {
    for id in model_registry::registered_ids() {
        let model = model_registry::params_for_id(id).expect("registered");
        let Ok(derived) = derive(&DeriveInput {
            model: &model,
            ctx: LeafDeclCtx::plain(1),
            max_seq_len: NOMINAL_MAX_SEQ_LEN,
            max_batch_size: NOMINAL_MAX_BATCH,
            prefix_caching: true,
        }) else {
            continue;
        };
        for l in &derived.spec.leaves {
            let paged = matches!(
                l.class.binding(),
                engine_kv::pool::spec::LeafBinding::Paged { .. }
            );
            assert_eq!(l.stride_alignment.is_some(), paged, "{id} {}", l.name);
        }
    }
}

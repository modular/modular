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
//! Unit tests for [`super::GraphInputStager`], over the CPU fake bridge.

use engine_core::{Dtype, test_util::FakeBridge};
use smallvec::smallvec;

use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum In {
    Tokens,
    Offsets,
    Lengths,
    Record,
    Table,
    Replica(usize),
}

fn describe(
    id: In,
    dtype: Dtype,
    max_shape: &[i64],
    destinations: &[usize],
) -> InputDescriptor<In> {
    InputDescriptor::new(id, dtype, max_shape, destinations, &format!("{id:?}"))
}

/// `id`'s device bytes on `device`, through the view a map would wire.
fn bytes(rt: &mut FakeBridge, stager: &mut GraphInputStager<In>, id: In, device: usize) -> Vec<u8> {
    let view = stager.view(rt, id, device);
    rt.device_bytes(view)
}

/// The root allocation and offset of `id`'s wired view on `device`.
fn root(
    rt: &mut FakeBridge,
    stager: &mut GraphInputStager<In>,
    id: In,
    device: usize,
) -> Option<(u32, usize)> {
    let view = stager.view(rt, id, device);
    rt.view_root(view)
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

fn i64_bytes(v: &[i64]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_ne_bytes()).collect()
}

// ---- CachedGPUView (moved from persistent_input_map) ------------------------

#[test]
fn initial_state_needs_recreate() {
    let cache = CachedGPUView::new();
    // `cached_shape` starts empty, so any real shape triggers recreation.
    assert!(cache.needs_recreate(&[0]));
    assert!(cache.needs_recreate(&[1]));
    assert!(cache.needs_recreate(&[100]));
}

#[test]
fn same_product_different_shape_needs_recreate() {
    // The lookup_table is 2D `[batch_size, lut_width]`; distinct shapes
    // with the same element count (16*5 == 10*8 == 80) must NOT alias the
    // cached view — keying on the product would reuse a wrong-stride view.
    let mut cache = CachedGPUView::new();
    cache.cached_shape = smallvec![16, 5];
    assert!(cache.needs_recreate(&[10, 8]));
    cache.cached_shape = smallvec![10, 8];
    assert!(!cache.needs_recreate(&[10, 8]));
}

#[test]
fn same_size_does_not_need_recreate() {
    let mut cache = CachedGPUView::new();
    cache.cached_shape = smallvec![32];
    assert!(!cache.needs_recreate(&[32]));
}

#[test]
fn different_size_needs_recreate() {
    let mut cache = CachedGPUView::new();
    cache.cached_shape = smallvec![32];
    assert!(cache.needs_recreate(&[31]));
    assert!(cache.needs_recreate(&[33]));
    assert!(cache.needs_recreate(&[0]));
}

#[test]
fn zero_size_needs_recreate_from_uninitialized() {
    let mut cache = CachedGPUView::new();
    assert!(cache.needs_recreate(&[0]));
    // After caching size 0, same size no longer needs recreation.
    cache.cached_shape = smallvec![0];
    assert!(!cache.needs_recreate(&[0]));
}

#[test]
fn steady_state_decode_no_recreation() {
    // Once the cache is warmed at a stable batch size, subsequent
    // steps must not trigger recreation.
    let mut tokens_cache = CachedGPUView::new();
    let mut row_offsets_cache = CachedGPUView::new();
    let batch_size: i64 = 32;

    assert!(tokens_cache.needs_recreate(&[batch_size]));
    assert!(row_offsets_cache.needs_recreate(&[batch_size + 1]));
    tokens_cache.cached_shape = smallvec![batch_size];
    row_offsets_cache.cached_shape = smallvec![batch_size + 1];

    for _ in 0..100 {
        assert!(!tokens_cache.needs_recreate(&[batch_size]));
        assert!(!row_offsets_cache.needs_recreate(&[batch_size + 1]));
    }
}

#[test]
fn batch_size_change_triggers_recreation() {
    let mut cache = CachedGPUView::new();
    cache.cached_shape = smallvec![32];

    assert!(cache.needs_recreate(&[31]));
    cache.cached_shape = smallvec![31];
    assert!(!cache.needs_recreate(&[31]));
}

// ---- Descriptors ------------------------------------------------------------

#[test]
#[should_panic(expected = "needs at least one destination device")]
fn an_input_without_destinations_is_refused() {
    let mut rt = FakeBridge::new();
    let _ = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Tokens, Dtype::Int64, &[4], &[])],
        DeviceBacking::Stable,
    );
}

#[test]
#[should_panic(expected = "is described twice")]
fn an_input_described_twice_is_refused() {
    let mut rt = FakeBridge::new();
    let _ = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Tokens, Dtype::Int64, &[4], &[0]),
            describe(In::Tokens, Dtype::Int64, &[8], &[0]),
        ],
        DeviceBacking::Stable,
    );
}

#[test]
#[should_panic(expected = "lists device 1 twice")]
fn a_repeated_destination_is_refused() {
    let mut rt = FakeBridge::new();
    let _ = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Tokens, Dtype::Int64, &[4], &[1, 1])],
        DeviceBacking::Stable,
    );
}

/// Capacity is the element count, as in MAX: a 2D table may be restaged at
/// any shape whose product fits, which the packed LUT relies on.
#[test]
fn capacity_is_checked_on_the_element_count() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Table, Dtype::Uint32, &[4, 8], &[0])],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Table, &[16, 2], &[7_u32; 32]);
    let _ = st.send();
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Table, 0),
        u32_bytes(&[7; 32])
    );
}

#[test]
#[should_panic(
    expected = "graph input Table needs 33 elements (shape=[11, 3]), more than its \
                           max_shape=[4, 8] allows (32)"
)]
fn staging_past_capacity_names_the_input_shape_and_capacity() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Table, Dtype::Uint32, &[4, 8], &[0])],
        DeviceBacking::Stable,
    );
    stager.begin(&mut rt).put(In::Table, &[11, 3], &[0_u32; 33]);
}

#[test]
#[should_panic(expected = "graph input Tokens at [1]")]
fn writing_the_wrong_element_width_is_refused() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Tokens, Dtype::Int64, &[4], &[0])],
        DeviceBacking::Stable,
    );
    stager.begin(&mut rt).put(In::Tokens, &[1], &[1_u32]);
}

// ---- Layout -----------------------------------------------------------------

/// Small inputs sharing a destination list share one arena, smallest first,
/// each region 256-byte aligned; an input wider than 64 KiB gets its own,
/// allocated at its own dtype and shape under its own name.
#[test]
fn small_inputs_fuse_smallest_first_and_wide_inputs_stand_alone() {
    let mut rt = FakeBridge::new();
    let wide = i64::try_from(FUSE_MAX_BYTES / 8 + 1).expect("small");
    let stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Tokens, Dtype::Int64, &[wide], &[0]),
            describe(In::Lengths, Dtype::Uint32, &[100], &[0]),
            describe(In::Record, Dtype::Int64, &[3], &[0]),
            describe(In::Offsets, Dtype::Uint32, &[65], &[0]),
        ],
        DeviceBacking::Stable,
    );
    let layout = stager.layout();
    assert_eq!(layout.len(), 2);
    // Record (24 B) < Offsets (260 B) < Lengths (400 B), regions rounded to 256.
    assert_eq!(layout[0].2, vec![In::Record, In::Offsets, In::Lengths]);
    assert_eq!(layout[0].1, 256 + 512 + 512);
    assert_eq!(stager.backing(In::Record, 0).1, 0);
    assert_eq!(stager.backing(In::Offsets, 0).1, 256);
    assert_eq!(stager.backing(In::Lengths, 0).1, 768);
    assert_eq!(layout[1].2, vec![In::Tokens]);

    let allocs = rt.alloc_calls();
    let arena = allocs
        .iter()
        .find(|a| a.name == "t_arena0")
        .expect("shared arena");
    assert_eq!(
        (arena.shape.clone(), arena.dtype),
        (vec![1280], Dtype::Uint8)
    );
    let own = allocs
        .iter()
        .find(|a| a.name == "Tokens")
        .expect("own arena");
    assert_eq!((own.shape.clone(), own.dtype), (vec![wide], Dtype::Int64));
}

/// An input at exactly 64 KiB still fuses; one byte more does not.
#[test]
fn the_fuse_limit_is_inclusive() {
    let mut rt = FakeBridge::new();
    let at = i64::try_from(FUSE_MAX_BYTES).expect("small");
    let stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Tokens, Dtype::Uint8, &[at], &[0]),
            describe(In::Offsets, Dtype::Uint8, &[at + 1], &[0]),
            describe(In::Record, Dtype::Uint8, &[1], &[0]),
        ],
        DeviceBacking::Stable,
    );
    let layout = stager.layout();
    assert_eq!(layout[0].2, vec![In::Record, In::Tokens]);
    assert_eq!(layout[1].2, vec![In::Offsets]);
}

/// Arenas key on the exact destination list: a DP split's replica inputs and
/// the all-device inputs never share one.
#[test]
fn each_destination_list_gets_its_own_arena() {
    let mut rt = FakeBridge::new().with_devices(2);
    let stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Tokens, Dtype::Int64, &[8], &[0]),
            describe(In::Offsets, Dtype::Uint32, &[9], &[0, 1]),
            describe(In::Replica(0), Dtype::Uint32, &[8], &[0]),
            describe(In::Replica(1), Dtype::Uint32, &[8], &[1]),
        ],
        DeviceBacking::Stable,
    );
    let dests: Vec<Vec<usize>> = stager.layout().iter().map(|a| a.0.to_vec()).collect();
    // Arenas open in size order: the replicas (32 B), the offsets (36 B).
    assert_eq!(dests, vec![vec![0], vec![1], vec![0, 1]]);
    let names: Vec<String> = rt.alloc_calls().into_iter().map(|a| a.name).collect();
    assert_eq!(
        names,
        ["t_arena0", "t_arena1", "t_arena2_d0", "t_arena2_d1"]
    );
}

/// Per-input staging gives every input a buffer of its own, so no view is
/// made at a nonzero offset of a shared arena.
#[test]
fn per_input_staging_views_every_input_at_offset_zero() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::with_layout(
        &mut rt,
        "t",
        vec![
            describe(In::Record, Dtype::Int64, &[2], &[0]).packed(),
            describe(In::Offsets, Dtype::Uint32, &[9], &[0]).packed(),
            describe(In::Lengths, Dtype::Uint32, &[100], &[0]),
        ],
        DeviceBacking::Stable,
        StagingLayout::PerInput,
    );
    // One arena per input, none shared.
    assert_eq!(stager.layout().len(), 3);
    let mut st = stager.begin(&mut rt);
    st.put(In::Record, &[2], &[1_i64, 2]);
    st.put(In::Offsets, &[9], &[0_u32; 9]);
    st.put(In::Lengths, &[100], &[0_u32; 100]);
    let _ = st.send();
    let mut roots = Vec::new();
    for id in [In::Record, In::Offsets, In::Lengths] {
        let (root, offset) = root(&mut rt, &mut stager, id, 0).expect("a view");
        assert_eq!(offset, 0, "{id:?} is viewed at offset 0");
        roots.push(root);
    }
    roots.sort_unstable();
    roots.dedup();
    assert_eq!(roots.len(), 3, "every input has its own device buffer");
    assert!(
        rt.create_view_at_calls()
            .iter()
            .all(|call| call.byte_offset == 0),
        "no view is made at a nonzero offset"
    );
}

// ---- Sending ----------------------------------------------------------------

/// One host buffer fans out to every destination: one copy per destination,
/// every byte equal, and the shared inputs land in one copy each.
#[test]
fn one_host_buffer_fans_out_to_every_destination() {
    let mut rt = FakeBridge::new().with_host_pads().with_devices(4);
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Offsets, Dtype::Uint32, &[5], &[0, 1, 2, 3]),
            describe(In::Lengths, Dtype::Uint32, &[4], &[0, 1, 2, 3]),
        ],
        DeviceBacking::Stable,
    );
    let pads_before = rt.host_pad_addrs().len();
    let mut st = stager.begin(&mut rt);
    st.put(In::Offsets, &[3], &[0_u32, 2, 5]);
    st.put(In::Lengths, &[2], &[9_u32, 11]);
    let _ = st.send();
    assert_eq!(
        rt.host_pad_addrs().len() - pads_before,
        1,
        "one pad per arena"
    );
    let copies = rt.range_copy_calls();
    assert_eq!(copies.len(), 4, "one fused copy per destination");
    assert!(rt.copy_tensor_ranges_batches().is_empty());
    assert!(rt.copy_tensor_range_calls().is_empty());
    assert!(copies.iter().all(|c| c.from_pad));
    assert_eq!(
        copies.iter().map(|c| c.device).collect::<Vec<_>>(),
        [0, 1, 2, 3]
    );
    for d in 0..4 {
        assert_eq!(
            bytes(&mut rt, &mut stager, In::Offsets, d),
            u32_bytes(&[0, 2, 5])
        );
        assert_eq!(
            bytes(&mut rt, &mut stager, In::Lengths, d),
            u32_bytes(&[9, 11])
        );
    }
}

/// A member not staged this step splits the run, so the fused copy never
/// carries the bytes it would have held, and its device bytes keep the value
/// the graph last read.
#[test]
fn an_unstaged_middle_member_splits_the_run_and_keeps_its_bytes() {
    for fanout in [false, true] {
        for pinned in [false, true] {
            let mut rt = FakeBridge::new().with_devices(3);
            if pinned {
                rt = rt.with_host_pads().with_host_pad_copies();
            }
            let inputs = (0..3)
                .map(|i| describe(In::Replica(i), Dtype::Uint8, &[512], &[0, 1, 2]).packed())
                .collect();
            let mut stager =
                GraphInputStager::new(&mut rt, "skipped", inputs, DeviceBacking::Stable);
            if fanout {
                stager = stager.with_peer_fanout();
            }
            for step in 1..=2_u8 {
                let first = rt.range_copy_calls().len();
                let peer_first = rt.copy_tensor_range_calls().len();
                let members: &[usize] = if step == 1 { &[0, 1, 2] } else { &[0, 2] };
                let mut staging = stager.begin(&mut rt);
                for &i in members {
                    staging.put_bytes(In::Replica(i), &[256], &[step; 256]);
                }
                let _ = staging.send();
                let expected = if step == 1 {
                    vec![(0, 1280)]
                } else {
                    vec![(0, 256), (1024, 256)]
                };
                for device in 0..3 {
                    let copies: Vec<_> = rt.range_copy_calls()[first..]
                        .iter()
                        .filter(|c| c.device == device)
                        .map(|c| (c.dst_offset, c.byte_len))
                        .collect();
                    assert_eq!(
                        copies,
                        if fanout && device > 0 {
                            vec![]
                        } else {
                            expected.clone()
                        }
                    );
                    for i in 0..3 {
                        let value = if i == 1 { 1 } else { step };
                        assert_eq!(
                            bytes(&mut rt, &mut stager, In::Replica(i), device),
                            vec![value; 256]
                        );
                    }
                }
                if fanout {
                    let peers = rt.copy_tensor_range_calls();
                    for batch in peers[peer_first..].chunks_exact(expected.len()) {
                        assert_eq!(
                            batch
                                .iter()
                                .map(|c| (c.dst_offset, c.byte_len))
                                .collect::<Vec<_>>(),
                            expected
                        );
                    }
                }
            }
        }
    }
}

/// An input staged only on step 2 of 3 still reads its step-2 value on step 3,
/// while its neighbors change every step: nothing stale is ever copied over it.
#[test]
fn an_input_staged_on_one_step_only_survives_the_next() {
    let mut rt = FakeBridge::new().with_host_pads().with_deferred_copies();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Record, Dtype::Uint32, &[2], &[0]),
            describe(In::Offsets, Dtype::Uint32, &[2], &[0]),
            describe(In::Lengths, Dtype::Uint32, &[2], &[0]),
        ],
        DeviceBacking::Stable,
    );
    for step in 1..=3_u32 {
        let mut st = stager.begin(&mut rt);
        st.put(In::Record, &[2], &[step; 2]);
        if step == 2 {
            st.put(In::Offsets, &[2], &[42_u32; 2]);
        }
        st.put(In::Lengths, &[2], &[step * 10; 2]);
        let _ = st.send();
        rt.drain_all();
    }
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Offsets, 0),
        u32_bytes(&[42; 2])
    );
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Record, 0),
        u32_bytes(&[3; 2])
    );
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Lengths, 0),
        u32_bytes(&[30; 2])
    );
}

/// An input with an arena of its own copies, and stages, only this step's
/// bytes, not its capacity.
#[test]
fn a_wide_input_copies_only_this_steps_bytes() {
    let mut rt = FakeBridge::new().with_host_pads();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Tokens, Dtype::Int64, &[1 << 16], &[0])],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Tokens, &[3], &[5_i64, 6, 7]);
    let _ = st.send();
    let copies = rt.range_copy_calls();
    assert_eq!(copies.len(), 1);
    assert_eq!((copies[0].dst_offset, copies[0].byte_len), (0, 24));
    assert_eq!(rt.host_pad_addrs().len(), 1, "one 24-byte pad");
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Tokens, 0),
        i64_bytes(&[5, 6, 7])
    );
    // A wide input is viewed straight off its own allocation, as before.
    assert_eq!(
        rt.create_view_calls().last().map(|c| c.new_shape.clone()),
        Some(vec![3])
    );
}

/// The pads drop as soon as the send returns. Under deferred copies the
/// device queue runs only afterwards, and still sees every staged byte: the
/// copies went through the pad handle, so the pads' release waited for them.
#[test]
fn pads_dropped_at_the_send_still_feed_their_late_copies() {
    let mut rt = FakeBridge::new()
        .with_host_pads()
        .with_deferred_copies()
        .with_devices(2);
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Offsets, Dtype::Uint32, &[3], &[0, 1]),
            describe(In::Tokens, Dtype::Int64, &[1 << 14], &[0]),
        ],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Offsets, &[3], &[0_u32, 1, 2]);
    st.put(In::Tokens, &[2], &[8_i64, 9]);
    let _ = st.send();
    assert!(rt.queued_ops(0) > 0, "copies wait for the queue");
    rt.drain_all();
    for d in 0..2 {
        assert_eq!(
            bytes(&mut rt, &mut stager, In::Offsets, d),
            u32_bytes(&[0, 1, 2])
        );
    }
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Tokens, 0),
        i64_bytes(&[8, 9])
    );
}

/// A staging dropped without a send issues no copy.
#[test]
fn an_abandoned_staging_copies_nothing() {
    let mut rt = FakeBridge::new().with_host_pads();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Offsets, Dtype::Uint32, &[3], &[0])],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Offsets, &[3], &[1_u32, 2, 3]);
    drop(st);
    assert!(rt.range_copy_calls().is_empty());
}

/// Staging an input twice in one step with the same bytes is the same input;
/// it is sent once.
#[test]
fn restaging_the_same_value_is_a_no_op() {
    let mut rt = FakeBridge::new().with_host_pads();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Record, Dtype::Int64, &[2], &[0])],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Record, &[2], &[4_i64, 5]);
    st.put(In::Record, &[2], &[4_i64, 5]);
    let _ = st.send();
    assert_eq!(rt.range_copy_calls().len(), 1);
}

#[test]
#[should_panic(expected = "staged twice in one step with different values")]
fn restaging_a_different_value_panics() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Record, Dtype::Int64, &[2], &[0])],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Record, &[2], &[4_i64, 5]);
    st.put(In::Record, &[2], &[4_i64, 6]);
}

#[test]
#[should_panic(expected = "was staged as [2] and then as [1] in one step")]
fn restaging_at_another_shape_panics() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Record, Dtype::Int64, &[2], &[0])],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Record, &[2], &[4_i64, 5]);
    st.put(In::Record, &[1], &[4_i64]);
}

#[test]
#[should_panic(expected = "wired before it was ever staged")]
fn a_view_before_any_staging_panics() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![describe(In::Record, Dtype::Int64, &[2], &[0])],
        DeviceBacking::Stable,
    );
    let _ = stager.view(&mut rt, In::Record, 0);
}

// ---- Backing ----------------------------------------------------------------

/// A `Stable` stager's views keep their addresses across steps — what a
/// captured graph binds — and a view is recreated only when its shape changes.
#[test]
fn stable_views_keep_their_addresses() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Record, Dtype::Int64, &[2], &[0]),
            describe(In::Offsets, Dtype::Uint32, &[9], &[0]),
        ],
        DeviceBacking::Stable,
    );
    let allocs = rt.alloc_calls().len();
    let mut roots = Vec::new();
    for len in [3_i64, 3, 5] {
        let mut st = stager.begin(&mut rt);
        st.put(In::Record, &[2], &[1_i64, 2]);
        st.put(
            In::Offsets,
            &[len],
            &vec![0_u32; usize::try_from(len).expect("small")],
        );
        let _ = st.send();
        roots.push(root(&mut rt, &mut stager, In::Offsets, 0).expect("a view"));
        let _ = root(&mut rt, &mut stager, In::Record, 0);
    }
    assert_eq!(
        rt.alloc_calls().len(),
        allocs,
        "no allocation after construction"
    );
    assert!(roots.windows(2).all(|w| w[0] == w[1]));
    assert_eq!(
        rt.create_view_at_calls().len(),
        3,
        "Record once, Offsets at [3] and [5]"
    );
}

/// A `Fresh` stager allocates at its one staging, so each step's map gets new
/// device memory, and refuses a second staging.
#[test]
fn fresh_stagers_allocate_per_staging_and_stage_once() {
    let mut rt = FakeBridge::new();
    let describe_all = || vec![describe(In::Record, Dtype::Int64, &[2], &[0])];
    let mut a = GraphInputStager::new(&mut rt, "f", describe_all(), DeviceBacking::Fresh);
    assert!(rt.alloc_calls().is_empty(), "nothing before the staging");
    let mut st = a.begin(&mut rt);
    st.put(In::Record, &[2], &[1_i64, 2]);
    let _ = st.send();
    let mut b = GraphInputStager::new(&mut rt, "f", describe_all(), DeviceBacking::Fresh);
    let mut st = b.begin(&mut rt);
    st.put(In::Record, &[2], &[3_i64, 4]);
    let _ = st.send();
    let ra = root(&mut rt, &mut a, In::Record, 0).expect("view");
    let rb = root(&mut rt, &mut b, In::Record, 0).expect("view");
    assert_ne!(ra.0, rb.0, "each step's map has its own device memory");
    assert_eq!(bytes(&mut rt, &mut a, In::Record, 0), i64_bytes(&[1, 2]));
}

#[test]
#[should_panic(expected = "a Fresh stager (f) stages once")]
fn a_fresh_stager_refuses_a_second_staging() {
    let mut rt = FakeBridge::new();
    let mut a = GraphInputStager::new(
        &mut rt,
        "f",
        vec![describe(In::Record, Dtype::Int64, &[2], &[0])],
        DeviceBacking::Fresh,
    );
    let _ = a.begin(&mut rt).send();
    let _ = a.begin(&mut rt);
}

/// A `Fresh` arena starts uninitialized. Its staging copies each staged
/// member with the member's aligned tail as zeros and zeroes only the members
/// it did not stage, so the graph reads what a zeroed arena held.
#[test]
fn a_fresh_arena_zeroes_only_what_its_staging_does_not_write() {
    for pinned in [false, true] {
        for staged in [
            &[In::Tokens, In::Lengths][..],
            &[In::Tokens, In::Offsets, In::Lengths],
        ] {
            let mut rt = FakeBridge::new();
            if pinned {
                rt = rt.with_host_pads().with_host_pad_copies();
            }
            let inputs = vec![
                describe(In::Tokens, Dtype::Uint32, &[3], &[0]),
                describe(In::Offsets, Dtype::Uint32, &[4], &[0]),
                describe(In::Lengths, Dtype::Int64, &[2], &[0]),
            ];
            let mut stager = GraphInputStager::new(&mut rt, "f", inputs, DeviceBacking::Fresh);
            let mut st = stager.begin(&mut rt);
            let mut expected = vec![0_u8; 3 * ALIGNMENT];
            for &id in staged {
                match id {
                    In::Tokens => {
                        st.put(id, &[3], &[1_u32, 2, 3]);
                        expected[..12].copy_from_slice(&u32_bytes(&[1, 2, 3]));
                    }
                    In::Offsets => {
                        st.put(id, &[4], &[6_u32, 7, 8, 9]);
                        expected[256..272].copy_from_slice(&u32_bytes(&[6, 7, 8, 9]));
                    }
                    _ => {
                        st.put(id, &[2], &[4_i64, 5]);
                        expected[512..528].copy_from_slice(&i64_bytes(&[4, 5]));
                    }
                }
            }
            let _ = st.send();

            let arena = rt
                .alloc_calls()
                .into_iter()
                .find(|a| a.name == "f_arena0")
                .expect("one shared arena");
            assert!(arena.uninitialized && !arena.zeroed_on_stream);
            let zeros: Vec<_> = rt
                .zero_tensor_range_calls()
                .iter()
                .map(|z| (z.byte_offset, z.byte_len))
                .collect();
            let unstaged: &[(usize, usize)] = if staged.len() == 3 {
                &[]
            } else {
                &[(256, 256)]
            };
            assert_eq!(zeros, unstaged);
            assert_eq!(rt.device_bytes_id(arena.id), expected);
        }
    }
}

/// An own arena staged below its described shape zeroes the rest.
#[test]
fn a_fresh_own_arena_zeroes_past_a_smaller_staged_shape() {
    let mut rt = FakeBridge::new();
    let wide = FUSE_MAX_BYTES + ALIGNMENT;
    let shape = [i64::try_from(wide).expect("fits i64")];
    let inputs = vec![describe(In::Table, Dtype::Uint8, &shape, &[0])];
    let mut stager = GraphInputStager::new(&mut rt, "f", inputs, DeviceBacking::Fresh);
    let mut st = stager.begin(&mut rt);
    st.put_bytes(In::Table, &[100], &[7; 100]);
    let _ = st.send();

    let zeros: Vec<_> = rt
        .zero_tensor_range_calls()
        .iter()
        .map(|z| (z.byte_offset, z.byte_len))
        .collect();
    assert_eq!(zeros, [(100, wide - 100)]);
    let arena = rt
        .alloc_calls()
        .into_iter()
        .find(|a| a.name == "Table")
        .expect("an own arena");
    let mut expected = vec![0_u8; wide];
    expected[..100].fill(7);
    assert_eq!(rt.device_bytes_id(arena.id), expected);
}

/// Submission lag: a forward reaches the stream only after the next step has
/// already sent. Over `Fresh` memory it still reads its own step's inputs;
/// over one reused buffer it would read the next step's, which is why only
/// the maps whose reuse is ordered by a blocking point are `Stable`.
#[test]
fn a_late_forward_reads_its_own_inputs_only_over_fresh_memory() {
    fn staged(rt: &mut FakeBridge, stager: &mut GraphInputStager<In>, v: i64) {
        let mut st = stager.begin(rt);
        st.put(In::Record, &[2], &[v, v]);
        let _ = st.send();
        let _ = stager.view(rt, In::Record, 0);
    }
    let describe_all = || vec![describe(In::Record, Dtype::Int64, &[2], &[0])];

    let mut rt = FakeBridge::new().with_host_pads().with_deferred_copies();
    let mut step1 = GraphInputStager::new(&mut rt, "f", describe_all(), DeviceBacking::Fresh);
    staged(&mut rt, &mut step1, 1);
    let mut step2 = GraphInputStager::new(&mut rt, "f", describe_all(), DeviceBacking::Fresh);
    staged(&mut rt, &mut step2, 2);
    let forward1 = rt.queue_read(step1.staged_view(In::Record, 0).expect("wired"));
    rt.drain_all();
    assert_eq!(rt.read_result(forward1), Some(i64_bytes(&[1, 1])));

    let mut rt = FakeBridge::new().with_host_pads().with_deferred_copies();
    let mut reused = GraphInputStager::new(&mut rt, "s", describe_all(), DeviceBacking::Stable);
    staged(&mut rt, &mut reused, 1);
    staged(&mut rt, &mut reused, 2);
    let forward1 = rt.queue_read(reused.staged_view(In::Record, 0).expect("wired"));
    rt.drain_all();
    assert_eq!(
        rt.read_result(forward1),
        Some(i64_bytes(&[2, 2])),
        "the fake must be able to see the race the backing choice avoids",
    );
}

// ---- Geometries -------------------------------------------------------------

/// Copies per device for a geometry: `lists` maps each input to its
/// destination list; every input is small and staged.
fn copies_per_device(n_devices: usize, lists: &[Vec<usize>]) -> Vec<usize> {
    let mut rt = FakeBridge::new().with_host_pads().with_devices(n_devices);
    let inputs = lists
        .iter()
        .enumerate()
        .map(|(i, l)| describe(In::Replica(i), Dtype::Uint32, &[4], l))
        .collect();
    let mut stager = GraphInputStager::new(&mut rt, "g", inputs, DeviceBacking::Stable);
    let mut st = stager.begin(&mut rt);
    for i in 0..lists.len() {
        st.put(In::Replica(i), &[4], &[u32::try_from(i).expect("small"); 4]);
    }
    let _ = st.send();
    for (i, l) in lists.iter().enumerate() {
        for &d in l {
            let v = u32::try_from(i).expect("small");
            assert_eq!(
                bytes(&mut rt, &mut stager, In::Replica(i), d),
                u32_bytes(&[v; 4])
            );
        }
    }
    let mut per = vec![0; n_devices];
    for c in rt.range_copy_calls() {
        per[c.device] += 1;
    }
    per
}

#[test]
fn tp2_issues_one_copy_per_device_per_list() {
    // Tokens on device 0; row offsets and metadata on both.
    let lists = [vec![0], vec![0], vec![0, 1], vec![0, 1], vec![0, 1]];
    assert_eq!(copies_per_device(2, &lists), [2, 1]);
}

#[test]
fn dp2_keeps_each_replicas_metadata_on_its_own_device() {
    let lists = [vec![0], vec![0, 1], vec![0], vec![1], vec![0], vec![1]];
    assert_eq!(copies_per_device(2, &lists), [2, 2]);
}

#[test]
fn glm_tp8_fans_every_shared_input_out_in_one_copy_per_device() {
    let all: Vec<usize> = (0..8).collect();
    let lists = [vec![0], vec![0], all.clone(), all.clone(), all.clone(), all];
    assert_eq!(copies_per_device(8, &lists), [2, 1, 1, 1, 1, 1, 1, 1]);
}

/// M3 EP8/DP2 with TP4 attention: lists `{0}`, `{0..3}`, `{4..7}`, `{0..7}`
/// give four small arenas. Device 0 is in three, device 5 in two.
#[test]
fn m3_2x4_issues_one_copy_per_arena_a_device_belongs_to() {
    let first: Vec<usize> = (0..4).collect();
    let second: Vec<usize> = (4..8).collect();
    let all: Vec<usize> = (0..8).collect();
    let lists = [
        vec![0],
        vec![0],
        first.clone(),
        first,
        second.clone(),
        second,
        all.clone(),
        all,
    ];
    assert_eq!(copies_per_device(8, &lists), [3, 2, 2, 2, 2, 2, 2, 2]);
}

/// A pipeline stage names its devices by local ordinal, so a stage's stager
/// looks exactly like a single-device one.
#[test]
fn a_pipeline_stage_uses_local_ordinals() {
    let lists = [vec![0], vec![0], vec![0]];
    assert_eq!(copies_per_device(1, &lists), [1]);
}

/// A pad request refused after pads worked (an exhausted pinned pool) stages
/// that step pageable, lands the same bytes, and asks for a pad again.
#[test]
fn an_exhausted_pad_pool_stages_pageable_for_that_step_only() {
    let mut rt = FakeBridge::new().with_host_pads();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Record, Dtype::Int64, &[1], &[0]),
            describe(In::Offsets, Dtype::Uint32, &[3], &[0]),
        ],
        DeviceBacking::Stable,
    );
    for step in 0..3_u32 {
        if step == 1 {
            rt.refuse_host_pads(1);
        }
        let record = i64::from(step) - 5;
        let offsets = [step, step + 1, step + 2];
        let mut st = stager.begin(&mut rt);
        st.put(In::Record, &[1], &[record]);
        st.put(In::Offsets, &[3], &offsets);
        let _ = st.send();
        assert_eq!(
            bytes(&mut rt, &mut stager, In::Record, 0),
            i64_bytes(&[record])
        );
        assert_eq!(
            bytes(&mut rt, &mut stager, In::Offsets, 0),
            u32_bytes(&offsets)
        );
    }
    let from_pad: Vec<bool> = rt.range_copy_calls().iter().map(|c| c.from_pad).collect();
    assert_eq!(from_pad, [true, false, true]);
}

/// Heap staging (a bridge without pads) sends the same bytes, through the
/// pageable range copy.
#[test]
fn pageable_staging_sends_the_same_bytes() {
    let mut rt = FakeBridge::new();
    let mut stager = GraphInputStager::new(
        &mut rt,
        "t",
        vec![
            describe(In::Record, Dtype::Int64, &[1], &[0]),
            describe(In::Offsets, Dtype::Uint32, &[3], &[0]),
        ],
        DeviceBacking::Stable,
    );
    let mut st = stager.begin(&mut rt);
    st.put(In::Record, &[1], &[-3_i64]);
    st.put(In::Offsets, &[3], &[1_u32, 2, 3]);
    let _ = st.send();
    assert!(rt.range_copy_calls().iter().all(|c| !c.from_pad));
    assert_eq!(bytes(&mut rt, &mut stager, In::Record, 0), i64_bytes(&[-3]));
    assert_eq!(
        bytes(&mut rt, &mut stager, In::Offsets, 0),
        u32_bytes(&[1, 2, 3])
    );
}

#[test]
fn peer_fanout_batches_ranges_per_destination_across_replicas() {
    check_peer_fanout_batches(&[0, 1, 2], &[3, 4, 5]);
}

#[test]
fn peer_fanout_uploads_higher_numbered_leaders_before_reading_them() {
    check_peer_fanout_batches(&[2, 0, 1], &[5, 3, 4]);
}

fn check_peer_fanout_batches(first: &[usize], second: &[usize]) {
    for pinned in [false, true] {
        let mut rt = FakeBridge::new().with_devices(6);
        if pinned {
            rt = rt.with_host_pads();
        }
        let mut inputs = Vec::new();
        for (replica, destinations) in [first, second].iter().enumerate() {
            for field in 0..4 {
                let capacity = if field == 3 { 16_385 } else { 128 };
                inputs.push(describe(
                    In::Replica(replica * 4 + field),
                    Dtype::Uint32,
                    &[capacity],
                    destinations,
                ));
            }
        }
        let mut stager =
            GraphInputStager::new(&mut rt, "t", inputs, DeviceBacking::Stable).with_peer_fanout();
        let mut addresses = Vec::new();
        for step in 1..=2_u32 {
            let mut staging = stager.begin(&mut rt);
            for id in [0, 2, 3, 4, 6, 7] {
                // The unstaged middle field splits the shared arena's runs;
                // field 3 lives in a separate arena on the same devices.
                let value = step * 100 + u32::try_from(id).unwrap();
                staging.put(In::Replica(id), &[2], &[value, value + 1]);
            }
            let _ = staging.send();
            let mut current_addresses = Vec::new();
            for (replica, destinations) in [first, second].iter().enumerate() {
                for field in [0, 2, 3] {
                    let id = In::Replica(replica * 4 + field);
                    let value = step * 100 + u32::try_from(replica * 4 + field).unwrap();
                    for &destination in *destinations {
                        // Immediate fake copies also detect reads of a leader
                        // issued before that step's upload.
                        assert_eq!(
                            bytes(&mut rt, &mut stager, id, destination),
                            u32_bytes(&[value, value + 1])
                        );
                        current_addresses.push(root(&mut rt, &mut stager, id, destination));
                    }
                }
            }
            if step == 1 {
                addresses = current_addresses;
            } else {
                assert_eq!(current_addresses, addresses);
            }
            assert_eq!(rt.synchronize_devices_calls(), 0);
            let batches = rt.copy_tensor_ranges_batches();
            assert_eq!(batches, vec![3; 4 * usize::try_from(step).unwrap()]);
            let peer_copies = rt.copy_tensor_range_calls();
            // The fake records batch members as scalar calls too; no extra
            // scalar submits may escape the batches.
            assert_eq!(peer_copies.len(), batches.iter().sum::<usize>());
            let recent = &peer_copies[peer_copies.len() - 12..];
            let mut expected = Vec::new();
            for (a, arena) in stager.arenas.iter().enumerate() {
                for &s in &arena.members {
                    let slot = &stager.slots[s];
                    if slot.staged_shape.is_none() {
                        continue;
                    }
                    for pos in 1..arena.destinations.len() {
                        expected.push((
                            arena.destinations[pos],
                            engine_core::test_util::CopyTensorRangeCall {
                                dst_id: rt.sentinel_id_of(&stager.device[a][pos]),
                                dst_offset: slot.offset,
                                src_id: rt.sentinel_id_of(&stager.device[a][0]),
                                src_offset: slot.offset,
                                byte_len: 8,
                            },
                        ));
                    }
                }
            }
            expected.sort_by_key(|(device, c)| (*device, c.src_id, c.src_offset));
            for (batch, expected_batch) in recent
                .as_chunks::<3>()
                .0
                .iter()
                .zip(expected.as_chunks::<3>().0)
            {
                let mut actual = batch.to_vec();
                actual.sort_by_key(|c| (c.src_id, c.src_offset));
                assert_eq!(
                    actual,
                    expected_batch
                        .iter()
                        .map(|(_, c)| c.clone())
                        .collect::<Vec<_>>()
                );
            }
            let uploads = rt.range_copy_calls();
            assert_eq!(uploads.len(), 6 * usize::try_from(step).unwrap());
            assert!(
                uploads
                    .iter()
                    .all(|c| c.device == first[0] || c.device == second[0])
            );
        }
    }
}

#[test]
fn packed_runs_do_not_overwrite_an_unstaged_member() {
    for pinned in [false, true] {
        let mut rt = FakeBridge::new().with_devices(2);
        if pinned {
            rt = rt.with_host_pads().with_host_pad_copies();
        }
        let inputs = (0..3)
            .map(|i| describe(In::Replica(i), Dtype::Uint32, &[16_385], &[0, 1]).packed())
            .collect();
        let mut stager = GraphInputStager::new(&mut rt, "packed", inputs, DeviceBacking::Stable)
            .with_peer_fanout();
        for step in 1..=2 {
            let copies = rt.range_copy_calls().len();
            let mut staging = stager.begin(&mut rt);
            for i in 0..3 {
                if step == 2 && i == 1 {
                    continue;
                }
                staging.put(In::Replica(i), &[1], &[step]);
            }
            let _ = staging.send();
            // Each underfilled member leaves more than 64 KiB before the next.
            assert_eq!(rt.range_copy_calls().len() - copies, 4 - step as usize);
            for i in 0..3 {
                for device in 0..2 {
                    let expected = if i == 1 { 1 } else { step };
                    assert_eq!(
                        bytes(&mut rt, &mut stager, In::Replica(i), device),
                        u32_bytes(&[expected])
                    );
                }
            }
        }
        assert_eq!(rt.copy_tensor_ranges_batches(), [3, 2]);
        assert_eq!(rt.synchronize_devices_calls(), 0);
    }
}

#[test]
fn gap_budget_applies_to_captured_and_peer_fanout() {
    for fanout in [false, true] {
        for pinned in [false, true] {
            for gap in [
                MERGE_GAP_BYTES - ALIGNMENT,
                MERGE_GAP_BYTES,
                MERGE_GAP_BYTES + ALIGNMENT,
            ] {
                let mut rt = FakeBridge::new().with_devices(2);
                if pinned {
                    rt = rt.with_host_pads().with_host_pad_copies();
                }
                let capacity = 2 * MERGE_GAP_BYTES;
                let inputs = (0..2)
                    .map(|i| {
                        describe(
                            In::Replica(i),
                            Dtype::Uint8,
                            &[i64::try_from(capacity).unwrap()],
                            &[0, 1],
                        )
                        .packed()
                    })
                    .collect();
                let mut stager =
                    GraphInputStager::new(&mut rt, "gap", inputs, DeviceBacking::Stable);
                if fanout {
                    stager = stager.with_peer_fanout();
                }
                let first = vec![7; capacity - gap];
                let second = vec![9; ALIGNMENT];
                let mut staging = stager.begin(&mut rt);
                staging.put_bytes(
                    In::Replica(0),
                    &[i64::try_from(first.len()).unwrap()],
                    &first,
                );
                staging.put_bytes(
                    In::Replica(1),
                    &[i64::try_from(second.len()).unwrap()],
                    &second,
                );
                let _ = staging.send();
                let expected = if gap <= MERGE_GAP_BYTES {
                    vec![capacity + ALIGNMENT]
                } else {
                    vec![first.len(), second.len()]
                };
                for device in 0..2 {
                    let copied: Vec<_> = rt
                        .range_copy_calls()
                        .iter()
                        .filter(|c| c.device == device)
                        .map(|c| c.byte_len)
                        .collect();
                    assert_eq!(
                        copied,
                        if fanout && device == 1 {
                            vec![]
                        } else {
                            expected.clone()
                        }
                    );
                    assert_eq!(bytes(&mut rt, &mut stager, In::Replica(0), device), first);
                    assert_eq!(bytes(&mut rt, &mut stager, In::Replica(1), device), second);
                }
                assert_eq!(
                    rt.copy_tensor_ranges_batches(),
                    if fanout { vec![expected.len()] } else { vec![] }
                );
            }
        }
    }
}

#[test]
fn empty_ranges_do_not_copy_capacity_or_bridge_a_large_gap() {
    let mut rt = FakeBridge::new();
    let inputs = (0..3)
        .map(|i| describe(In::Replica(i), Dtype::Uint8, &[65_792], &[0]).packed())
        .collect();
    let mut stager = GraphInputStager::new(&mut rt, "empty", inputs, DeviceBacking::Stable);
    let mut staging = stager.begin(&mut rt);
    for i in 0..3 {
        staging.put_bytes(In::Replica(i), &[0], &[]);
    }
    let _ = staging.send();
    assert!(rt.range_copy_calls().is_empty());
    let mut staging = stager.begin(&mut rt);
    staging.put_bytes(In::Replica(0), &[256], &[1; 256]);
    staging.put_bytes(In::Replica(1), &[0], &[]);
    staging.put_bytes(In::Replica(2), &[1], &[2]);
    let _ = staging.send();
    assert_eq!(
        rt.range_copy_calls()
            .iter()
            .map(|c| c.byte_len)
            .collect::<Vec<_>>(),
        [256, 1]
    );
}

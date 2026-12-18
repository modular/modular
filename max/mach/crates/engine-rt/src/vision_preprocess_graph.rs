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
//! Preprocesses images and video with a pipeline artifact's
//! `vision_preprocess` and `vision_preprocess_video` graphs on the media
//! pool. The host lays each item out and decodes it; the graphs do the rest,
//! and their outputs are the planned vision encoder's inputs by name.
//!
//! A clip runs its graph once per encoder attention segment, fed as the
//! segment's frames leave the decoder, so a clip never holds more than one
//! segment's frames. A segment is a frame (gemma4, which runs its image
//! graph), a temporal patch (Qwen3.5, and GLM-5.3-Flash, whose every patch
//! is an engine item of its own) or up to four temporal groups (MiniMax-M3).

use std::{
    collections::BTreeMap,
    path::Path,
    sync::{Arc, Condvar, Mutex, PoisonError},
};

use engine_core::{
    ClipItemPreprocessor, Dtype, FrameItemPreprocessor, ImageItemPreprocessor, PreparedClipItem,
    SegmentedClipPreprocessor, VideoItemPreprocessor, VideoPipeline,
    media_ingest::PreparedImageItem,
    mrope::{MROPE_AXES, RunPositions},
    pipeline_artifact::{GraphRole, PipelineArtifact},
    request::EmbeddingSource,
    vision_plan::{HostInput, HostTensor, PreprocessOutput, VisionInputs, VisionPlan},
};
use multimodal::{Layout, Profile, ResizeStrategy, VideoLayoutMode, minimax_m3::LayoutHint};
use vision_preprocess::{
    GraphClip, M3ClipPlan, PreprocessError, plan_frame_clip, plan_m3_clip,
    plan_temporal_patch_clip, plan_whole_clip, prepare_graph_image,
};

use crate::cpu_graph::CpuGraphRunner;

/// The most runners one graph loads: the media pool's largest size
/// (`MAX_MEDIA_THREADS`), so its workers never wait on one another, while a
/// larger burst (the `spawn_blocking` fallback, or a disaggregated encoder's
/// in-flight ensures) waits for a runner instead of loading more.
pub const MAX_GRAPH_RUNNERS: usize = 16;

/// One of an artifact's preprocessing graphs, shared by every media-pool
/// worker.
struct GraphRunners {
    /// What each graph output is, in output order.
    outputs: Vec<PreprocessOutput>,
    /// The encoder inputs each run's outputs must be, laid out as ingest
    /// declared.
    plan: VisionPlan,
    /// Patches per embedding row: the profile's `merge_size` squared.
    patches_per_row: usize,
    mef_path: String,
    runners: Pool<CpuGraphRunner>,
}

/// Up to `limit` loaded runners. A worker checks a runner out per run, loads
/// another when none is idle and fewer than `limit` exist, and otherwise
/// waits for one to come back.
struct Pool<T> {
    state: Mutex<PoolState<T>>,
    returned: Condvar,
    limit: usize,
}

struct PoolState<T> {
    idle: Vec<T>,
    loaded: usize,
}

impl<T> Pool<T> {
    fn new(first: T, limit: usize) -> Self {
        Self {
            state: Mutex::new(PoolState {
                idle: vec![first],
                loaded: 1,
            }),
            returned: Condvar::new(),
            limit: limit.max(1),
        }
    }

    /// Checks a runner out, calling `load` for a new one while fewer than
    /// `limit` exist and otherwise waiting for one to come back. A failed
    /// load frees its place for the next caller.
    fn check_out(&self, load: impl FnOnce() -> Result<T, String>) -> Result<T, String> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        loop {
            if let Some(runner) = state.idle.pop() {
                return Ok(runner);
            }
            if state.loaded < self.limit {
                state.loaded += 1;
                break;
            }
            state = self
                .returned
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        drop(state);
        load().inspect_err(|_| {
            self.state
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .loaded -= 1;
            self.returned.notify_one();
        })
    }

    fn check_in(&self, runner: T) {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .idle
            .push(runner);
        self.returned.notify_one();
    }

    fn loaded(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .loaded
    }
}

impl GraphRunners {
    /// Loads `artifact`'s `role` graph for the vision encoder `plan` binds,
    /// and the layout profile it preprocesses for, or `None` when the
    /// artifact has no such graph. Up to `limit` runners serve it at once.
    fn load(
        artifact: &PipelineArtifact,
        role: GraphRole,
        plan: &VisionPlan,
        limit: usize,
    ) -> Result<Option<(Self, &'static Profile)>, String> {
        let Some(graph) = artifact.graph(role) else {
            return Ok(None);
        };
        let cannot = |e: String| {
            format!(
                "the {} graph in {} cannot be served: {e}",
                role.as_str(),
                artifact.dir.display()
            )
        };
        let metadata = artifact
            .vision
            .as_ref()
            .ok_or_else(|| cannot("the artifact has no vision section".into()))?;
        let profile = metadata.config.profile;
        let merge = profile.vision().merge_size as usize;
        let outputs = graph
            .output_tree()
            .map_err(cannot)?
            .ok_or_else(|| cannot("it names no outputs".into()))?;
        let mef_path = graph
            .mef_path
            .to_str()
            .ok_or_else(|| cannot("its MEF path is not UTF-8".into()))?
            .to_owned();
        // Loaded at boot, so a graph that does not load, or whose MEF returns
        // other outputs than its tree names, fails startup rather than the
        // first item.
        let runner = CpuGraphRunner::load(Path::new(&mef_path)).map_err(cannot)?;
        let outputs = plan
            .preprocess_fields(&outputs, runner.outputs())
            .map_err(cannot)?;
        Ok(Some((
            Self {
                outputs,
                plan: plan.clone(),
                patches_per_row: merge * merge,
                mef_path,
                runners: Pool::new(runner, limit),
            },
            profile,
        )))
    }

    /// Runs the graph for an item the host laid out as `rows` embedding rows
    /// of `patches` patches in all, and names its outputs. The host sized the
    /// item as the graph checks, so a failed run, or outputs the encoder does
    /// not take, is the server's fault. A run that disagrees with the
    /// artifact's layout fails the item: one returning positions must place
    /// `rows` placeholder tokens on the decoder's axes, and one returning none
    /// must return `patches` patches.
    fn run(
        &self,
        inputs: &[HostInput<'_>],
        rows: usize,
        patches: usize,
    ) -> Result<GraphItem, PreprocessError> {
        let mut runner = self
            .runners
            .check_out(|| CpuGraphRunner::load(Path::new(&self.mef_path)))
            .map_err(|e| internal("load", &e))?;
        let outputs = runner.run(inputs);
        self.runners.check_in(runner);
        let outputs = outputs.map_err(|e| internal("run", &e))?;
        if outputs.len() != self.outputs.len() {
            return Err(internal(
                "run",
                &format!(
                    "it returned {} outputs, not {}",
                    outputs.len(),
                    self.outputs.len()
                ),
            ));
        }
        let (mut tensors, mut ids, mut advance) = (BTreeMap::new(), None, None);
        for (output, tensor) in self.outputs.iter().zip(outputs) {
            match output {
                PreprocessOutput::Input(name) => {
                    tensors.insert(name.clone(), tensor);
                }
                PreprocessOutput::PositionIds => ids = Some(tensor),
                PreprocessOutput::PositionAdvance => advance = Some(tensor),
            }
        }
        self.plan
            .check_tensors(&tensors)
            .map_err(|e| internal("run", &e))?;
        let inputs = VisionInputs { tensors, rows };
        let positions = if let (Some(ids), Some(advance)) = (ids, advance) {
            Some(run_positions(&ids, &advance, rows)?)
        } else {
            let returned = self.plan.anchor_rows(&inputs);
            if returned != patches {
                return Err(PreprocessError::Layout(format!(
                    "the preprocessing graph returned {returned} patches, but \
                     vision_config.json lays the item out as {patches} patches over \
                     {rows} embedding rows"
                )));
            }
            None
        };
        Ok(GraphItem { inputs, positions })
    }
}

/// One run's outputs: the encoder's inputs and, when the graph returns them,
/// the item's decoder positions.
struct GraphItem {
    inputs: VisionInputs,
    positions: Option<RunPositions>,
}

/// The positions a graph returned for an item ingest lays out as `rows`
/// placeholder tokens.
fn run_positions(
    ids: &HostTensor,
    advance: &HostTensor,
    rows: usize,
) -> Result<RunPositions, PreprocessError> {
    let &[axes, columns] = ids.shape.as_slice() else {
        return Err(internal(
            "run",
            &format!("it returned positions of shape {:?}", ids.shape),
        ));
    };
    if axes != MROPE_AXES || columns != rows {
        return Err(PreprocessError::Layout(format!(
            "the preprocessing graph returned positions for {columns} placeholder tokens on \
             {axes} axes, but vision_config.json lays the item out as {rows} tokens and the \
             decoder takes {MROPE_AXES} axes"
        )));
    }
    Ok(RunPositions::new(ids.ints(), advance.ints()[0]))
}

/// The patches an image graph returns for an image laid out as `layout`:
/// one per grid cell under a DeepSeek-V4.1 letterbox, whose span also holds
/// a newline per merged row, a start and an end and whose grid pads to whole
/// merged cells, and `patches_per_row` per placeholder token otherwise.
fn image_patches(profile: &Profile, layout: &Layout, patches_per_row: usize) -> usize {
    match profile.vision().strategy {
        ResizeStrategy::DeepseekV41Letterbox { .. } => {
            layout.grid_t as usize * layout.grid_h as usize * layout.grid_w as usize
        }
        _ => layout.token_count as usize * patches_per_row,
    }
}

/// Logs a server-side preprocessing failure in full, MEF path and MAX's text
/// included, and returns the error the request sees, which has neither.
fn internal(what: &str, detail: &str) -> PreprocessError {
    tracing::error!(detail, "the vision preprocessing graph failed to {what}");
    PreprocessError::Internal(format!("the preprocessing graph failed to {what}"))
}

/// An artifact's `vision_preprocess` graph, run per image.
pub struct GraphImagePreprocessor {
    profile: &'static Profile,
    graph: Arc<GraphRunners>,
}

impl GraphImagePreprocessor {
    /// Loads `artifact`'s `vision_preprocess` graph for the vision encoder
    /// `plan` binds, or `None` when the artifact has none.
    ///
    /// # Errors
    /// When the graph does not load, or its outputs are not the encoder's
    /// inputs.
    pub fn for_artifact(
        artifact: &PipelineArtifact,
        plan: &VisionPlan,
    ) -> Result<Option<Self>, String> {
        Ok(GraphRunners::load(
            artifact,
            GraphRole::VisionPreprocess,
            plan,
            MAX_GRAPH_RUNNERS,
        )?
        .map(|(graph, profile)| Self {
            profile,
            graph: Arc::new(graph),
        }))
    }

    /// The graph's MEF, which a disaggregated encoder must share.
    #[must_use]
    pub fn mef_path(&self) -> &str {
        &self.graph.mef_path
    }

    /// How many runners the graph has loaded: one at boot, and one more for
    /// each worker that found every loaded runner busy.
    #[must_use]
    pub fn runners_loaded(&self) -> usize {
        self.graph.runners.loaded()
    }
}

impl ImageItemPreprocessor for GraphImagePreprocessor {
    fn prepare_image(
        &self,
        bytes: &[u8],
        hint: LayoutHint,
    ) -> Result<PreparedImageItem, PreprocessError> {
        let image = prepare_graph_image(self.profile, bytes, hint.max_long_side_pixel())?;
        let (width, height) = image.rgba.dimensions();
        let shape = [1, height as usize, width as usize, 4];
        let pixels = HostInput {
            dtype: Dtype::Uint8,
            shape: &shape,
            bytes: image.rgba.as_raw(),
        };
        let size = HostTensor::new(vec![image.size.len()], &image.size);
        let layout = image.layout;
        let rows = layout.token_count as usize;
        let patches = image_patches(self.profile, &layout, self.graph.patches_per_row);
        let item = self.graph.run(&[pixels, size.view()], rows, patches)?;
        let vision = self.profile.vision();
        let merge = vision.merge_size;
        Ok(PreparedImageItem {
            source: EmbeddingSource::Inputs(Arc::new(item.inputs)),
            num_soft_tokens: rows,
            merged_grid: (vision.merged_grid(&layout))
                .unwrap_or((layout.grid_h / merge, layout.grid_w / merge)),
            positions: item.positions,
            decode_time: image.decode_time,
        })
    }
}

/// An artifact's graphs, run per encoder attention segment of a clip: its
/// `vision_preprocess_video` graph, or for a profile that lays frames out on
/// their own, its `vision_preprocess` graph per frame.
pub struct GraphVideoPreprocessor {
    profile: &'static Profile,
    mode: VideoLayoutMode,
    graph: Arc<GraphRunners>,
}

impl GraphVideoPreprocessor {
    /// Loads the graph `artifact` preprocesses its video with for the vision
    /// encoder `plan` binds, or `None` when its profile serves no video or
    /// it has no such graph. A profile that lays frames out on their own
    /// runs `image`'s graph, sharing its runners, when it is given.
    ///
    /// # Errors
    /// When the graph does not load, or its outputs are not the encoder's
    /// inputs.
    pub fn for_artifact(
        artifact: &PipelineArtifact,
        plan: &VisionPlan,
        image: Option<&GraphImagePreprocessor>,
    ) -> Result<Option<Self>, String> {
        let video = artifact
            .vision
            .as_ref()
            .and_then(|metadata| metadata.config.profile.video());
        let Some(video) = video else {
            return Ok(None);
        };
        let mode = video.video_layout_mode();
        if mode == VideoLayoutMode::PerFrame
            && let Some(image) = image
        {
            return Ok(Some(Self {
                profile: image.profile,
                mode,
                graph: Arc::clone(&image.graph),
            }));
        }
        let role = if mode == VideoLayoutMode::PerFrame {
            GraphRole::VisionPreprocess
        } else {
            GraphRole::VisionPreprocessVideo
        };
        Ok(
            GraphRunners::load(artifact, role, plan, MAX_GRAPH_RUNNERS)?.map(|(graph, profile)| {
                Self {
                    profile,
                    mode,
                    graph: Arc::new(graph),
                }
            }),
        )
    }

    /// Decodes `clip` and runs the graph over each of its segments, each
    /// returning the embedding rows of `rows(segment index)`.
    fn run_segments(
        &self,
        bytes: &[u8],
        clip: &GraphClip,
        rows: impl Fn(usize) -> usize,
    ) -> Result<Vec<GraphItem>, PreprocessError> {
        let (width, height) = (clip.size.0 as usize, clip.size.1 as usize);
        let sizes = clip.sizes.concat();
        // The image graph takes one size; a video graph takes them in turn.
        let sizes = if self.mode == VideoLayoutMode::PerFrame {
            HostTensor::new(vec![2], &sizes)
        } else {
            HostTensor::new(vec![clip.sizes.len(), 2], &sizes)
        };
        let mut segments = Vec::new();
        clip.decode_runs(bytes, |frames, count| {
            let shape = [count, height, width, 4];
            let pixels = HostInput {
                dtype: Dtype::Uint8,
                shape: &shape,
                bytes: frames,
            };
            let rows = rows(segments.len());
            segments.push(self.graph.run(
                &[pixels, sizes.view()],
                rows,
                rows * self.graph.patches_per_row,
            )?);
            Ok(())
        })?;
        Ok(segments)
    }
}

impl VideoItemPreprocessor for GraphVideoPreprocessor {
    fn pipeline(&self) -> VideoPipeline<'_> {
        match self.mode {
            // A temporal patch is one item, as a frame is; `prepare_frames`
            // plans the clip by the mode.
            VideoLayoutMode::PerFrame | VideoLayoutMode::PerTemporalPatch => {
                VideoPipeline::PerFrame(self)
            }
            VideoLayoutMode::PerClip => VideoPipeline::PerClip(self),
            VideoLayoutMode::PerSegmentedClip { .. } => VideoPipeline::PerSegmentedClip(self),
        }
    }
}

impl FrameItemPreprocessor for GraphVideoPreprocessor {
    /// A frame per item (gemma4), or a temporal patch per item
    /// (GLM-5.3-Flash), whose index stands in for the frame's: the clip's
    /// layout follows from its bytes alone, so the index names the pixels.
    fn prepare_frames(
        &self,
        bytes: &[u8],
        num_frames: usize,
    ) -> Result<Vec<(usize, PreparedImageItem)>, PreprocessError> {
        let merge = self.profile.vision().merge_size;
        let (clip, rows, grid, indices) = if self.mode == VideoLayoutMode::PerTemporalPatch {
            let (clip, layout) = plan_temporal_patch_clip(self.profile, bytes)?;
            let patches = (0..layout.grid_t as usize).collect();
            let grid = (layout.grid_h, layout.grid_w);
            (clip, layout.tokens_per_run as usize, grid, patches)
        } else {
            let (clip, layout) = plan_frame_clip(self.profile, bytes, num_frames)?;
            let frames = clip.frames.clone();
            let grid = (layout.grid_h, layout.grid_w);
            (clip, layout.token_count as usize, grid, frames)
        };
        let items = self.run_segments(bytes, &clip, |_| rows)?;
        if items.len() != indices.len() {
            return Err(PreprocessError::Layout(format!(
                "the clip ran {} segments but lays out {}",
                items.len(),
                indices.len()
            )));
        }
        Ok(indices
            .into_iter()
            .zip(items)
            .map(|(index, item)| {
                let item = PreparedImageItem {
                    source: EmbeddingSource::Inputs(Arc::new(item.inputs)),
                    num_soft_tokens: rows,
                    merged_grid: (grid.0 / merge, grid.1 / merge),
                    positions: item.positions,
                    decode_time: std::time::Duration::ZERO,
                };
                (index, item)
            })
            .collect())
    }

    fn planned_runs(&self, bytes: &[u8]) -> Result<Option<usize>, PreprocessError> {
        if self.mode != VideoLayoutMode::PerTemporalPatch {
            return Ok(None);
        }
        let (_, layout) = plan_temporal_patch_clip(self.profile, bytes)?;
        Ok(Some(layout.grid_t as usize))
    }
}

/// A Qwen3.5 clip stays one engine item: its temporal patches, each its own
/// attention segment, pack into one as items pack into a launch.
impl ClipItemPreprocessor for GraphVideoPreprocessor {
    fn prepare_clip(&self, bytes: &[u8]) -> Result<PreparedClipItem, PreprocessError> {
        let (clip, layout) = plan_whole_clip(self.profile, bytes)?;
        let merge = self.profile.vision().merge_size;
        let merged = (layout.grid_h / merge, layout.grid_w / merge);
        let per_patch = merged.0 as usize * merged.1 as usize;
        let segments = self.run_segments(bytes, &clip, |_| per_patch)?;
        if segments.len() != layout.grid_t as usize {
            return Err(PreprocessError::Layout(format!(
                "the clip ran {} temporal patches but lays out {}",
                segments.len(),
                layout.grid_t
            )));
        }
        let launch = self
            .graph
            .plan
            .pack(&segments.iter().map(|s| &s.inputs).collect::<Vec<_>>())
            .map_err(PreprocessError::Layout)?;
        // A temporal patch is one placeholder run, so each run's positions
        // are its patch's.
        let positions = segments
            .into_iter()
            .map(|s| s.positions)
            .collect::<Option<Arc<[_]>>>();
        Ok(PreparedClipItem {
            source: EmbeddingSource::Inputs(Arc::new(VisionInputs {
                tensors: launch.tensors,
                rows: launch.item_rows.iter().sum(),
            })),
            grid_t: layout.grid_t,
            merged_grid: merged,
            num_soft_tokens: layout.token_count as usize,
            positions,
        })
    }
}

impl SegmentedClipPreprocessor for GraphVideoPreprocessor {
    fn plan_clip(&self, bytes: &[u8], hint: &LayoutHint) -> Result<M3ClipPlan, PreprocessError> {
        plan_m3_clip(self.profile, bytes, hint)
    }

    fn prepare_segments(
        &self,
        bytes: &[u8],
        plan: &M3ClipPlan,
    ) -> Result<Vec<(EmbeddingSource, usize)>, PreprocessError> {
        let rows: Vec<usize> = plan
            .layout
            .segments()
            .map(|segment| segment.rows as usize)
            .collect();
        let segments = self.run_segments(bytes, &GraphClip::for_segments(plan), |i| {
            rows.get(i).copied().unwrap_or(0)
        })?;
        if segments.len() != rows.len() {
            return Err(PreprocessError::Layout(format!(
                "the clip ran {} segments but lays out {}",
                segments.len(),
                rows.len()
            )));
        }
        Ok(segments
            .into_iter()
            .map(|item| {
                let rows = item.inputs.rows;
                (EmbeddingSource::Inputs(Arc::new(item.inputs)), rows)
            })
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use std::{sync::mpsc, time::Duration};

    use super::{Pool, image_patches};

    /// A DeepSeek-V4.1 image returns one patch per grid cell, which its span
    /// of merged rows, newlines and delimiters does not count; a Qwen3.5 image
    /// returns `merge_size` squared patches per placeholder token.
    #[test]
    fn an_image_returns_its_layouts_patches() {
        let deepseek = multimodal::profile("deepseek-v41").unwrap();
        let layout = deepseek.vision().layout(640, 420, None).unwrap();
        let patches = image_patches(deepseek, &layout, 9);
        assert_eq!(patches, (layout.grid_h * layout.grid_w) as usize);
        assert_ne!(patches, layout.token_count as usize * 9);
        let qwen = multimodal::profile("qwen3_5").unwrap();
        let layout = qwen.vision().layout(640, 420, None).unwrap();
        assert_eq!(
            image_patches(qwen, &layout, 4),
            layout.token_count as usize * 4
        );
        assert_eq!(
            image_patches(qwen, &layout, 4),
            (layout.grid_h * layout.grid_w) as usize
        );
    }

    #[test]
    fn an_idle_runner_is_reused_without_a_load() {
        let pool = Pool::new(0, 2);
        let runner = pool.check_out(|| panic!("one is idle")).unwrap();
        pool.check_in(runner);
        assert_eq!(pool.check_out(|| panic!("one is idle")), Ok(0));
        assert_eq!(pool.loaded(), 1);
    }

    #[test]
    fn a_busy_pool_loads_another_runner_up_to_its_limit() {
        let pool = Pool::new(0, 2);
        let first = pool.check_out(|| panic!("one is idle")).unwrap();
        assert_eq!(pool.check_out(|| Ok(1)), Ok(1));
        assert_eq!(pool.loaded(), 2);
        pool.check_in(first);
    }

    #[test]
    fn a_full_pool_waits_for_a_runner_to_come_back() {
        let pool = Pool::new(0, 1);
        let first = pool.check_out(|| panic!("one is idle")).unwrap();
        let (sent, got) = mpsc::channel();
        std::thread::scope(|s| {
            s.spawn(|| {
                let runner = pool.check_out(|| panic!("the pool is full")).unwrap();
                sent.send(runner).unwrap();
            });
            assert!(got.recv_timeout(Duration::from_millis(100)).is_err());
            pool.check_in(first);
            assert_eq!(got.recv_timeout(Duration::from_secs(10)), Ok(0));
        });
        assert_eq!(pool.loaded(), 1);
    }

    #[test]
    fn a_failed_load_frees_its_place() {
        let pool = Pool::new(0, 2);
        let _first = pool.check_out(|| panic!("one is idle")).unwrap();
        assert!(pool.check_out(|| Err("no".into())).is_err());
        assert_eq!(pool.loaded(), 1);
        assert_eq!(pool.check_out(|| Ok(1)), Ok(1));
        assert_eq!(pool.loaded(), 2);
    }
}

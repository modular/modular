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
//! Each request's images, from a pipeline's coordinator to its first stage.
//!
//! Only stage 0 embeds tokens, so only it encodes images, and it runs in the
//! coordinator's process. A plan names its rows by request id alone, so the
//! images stay in memory beside the plans instead of riding in them.

use std::{
    collections::HashSet,
    ops::Range,
    sync::{Arc, Mutex, OnceLock, PoisonError},
};

use engine_core::{
    ReadyBatch, VisionEmbeddingCache,
    request::{EmbeddingSource, RequestImage},
};
use hashbrown::HashMap;

/// The images of every live request that has any, by request id.
#[derive(Default)]
pub struct PipelineMedia {
    requests: Mutex<HashMap<u64, Arc<[RequestImage]>>>,
    /// Stage 0 never runs its vision tower: every image arrives as rows.
    encoder_only: bool,
    /// Stage 0's embedding cache, where a request pins its images from the
    /// chunk that first meets each until the last.
    vision_cache: OnceLock<Arc<Mutex<VisionEmbeddingCache>>>,
}

impl PipelineMedia {
    /// A registry whose first stage serves images only from rows a
    /// disaggregated encoder produced.
    #[must_use]
    pub fn encoder_only() -> Self {
        Self {
            encoder_only: true,
            ..Self::default()
        }
    }

    /// Whether stage 0 refuses images that need its vision tower.
    #[must_use]
    pub fn is_encoder_only(&self) -> bool {
        self.encoder_only
    }

    /// Has each request pin its images in stage 0's embedding `cache`, as a
    /// complete engine's scheduler pins them in its executor's.
    ///
    /// # Errors
    /// Returns an error when a cache is already set, as only one first stage
    /// reads the registry.
    pub fn set_vision_cache(&self, cache: Arc<Mutex<VisionEmbeddingCache>>) -> Result<(), String> {
        self.vision_cache
            .set(cache)
            .map_err(|_| "a pipeline's images are already encoded by a stage".into())
    }

    /// Whether one of `request`'s images has a placeholder in `chunk`.
    #[cfg(test)]
    #[must_use]
    pub fn meets_images(&self, request: u64, chunk: Range<usize>) -> bool {
        self.images(request).is_some_and(|images| {
            images
                .iter()
                .any(|image| !image.active_rows(chunk.start, chunk.end).is_empty())
        })
    }

    /// Whether one of `request`'s images with a placeholder in `chunk` may
    /// need stage 0's encoder: any but rows a disaggregated encoder sent,
    /// which stage 0 only copies in. A cached image still counts, since
    /// whether it stays cached is decided only when the chunk runs.
    #[must_use]
    pub fn needs_encode(&self, request: u64, chunk: Range<usize>) -> bool {
        self.images(request).is_some_and(|images| {
            images.iter().any(|image| {
                !image.active_rows(chunk.start, chunk.end).is_empty()
                    && !matches!(
                        image.source,
                        EmbeddingSource::HostBytes(_) | EmbeddingSource::DeviceRows(_)
                    )
            })
        })
    }

    /// Pins `request`'s images that `chunk` meets and its prompt meets again
    /// after it, and unpins those it no longer meets. Another ticket's
    /// inserts then cannot evict an image the request has partly prefilled,
    /// which would cost its next chunk a second encode. Call it while the
    /// chunk's batch pins its own images, so none is evictable in between.
    pub fn retain_past(&self, request: u64, chunk: Range<usize>) {
        let (Some(cache), Some(images)) = (self.vision_cache.get(), self.images(request)) else {
            return;
        };
        let meets = |image: &RequestImage| !image.active_rows(chunk.start, chunk.end).is_empty();
        // A chunk that meets none changes nothing, since every image the
        // request pins recurs at or after the chunk's end.
        if !images.iter().any(meets) {
            return;
        }
        let remaining: HashSet<i64> = images
            .iter()
            .filter(|image| !image.active_rows(chunk.end, usize::MAX).is_empty())
            .map(|image| image.content_key)
            .collect();
        let mut cache = cache.lock().unwrap_or_else(PoisonError::into_inner);
        for image in images.iter() {
            if remaining.contains(&image.content_key) && meets(image) {
                cache.acquire(request, image.content_key);
            }
        }
        cache.retain_request_keys(request, &remaining);
    }

    /// Has `batch` pin the images it carries in stage 0's embedding cache
    /// through its forward and the inserts after it, as a complete engine's
    /// scheduler has each batch pin them.
    pub fn lease(&self, batch: &mut ReadyBatch) {
        let (Some(vision), Some(cache)) = (&mut batch.vision, self.vision_cache.get()) else {
            return;
        };
        vision.cache_lease = Some(VisionEmbeddingCache::lease(
            Arc::clone(cache),
            (batch.sequences.iter())
                .flat_map(|seq| seq.images.iter().map(|image| image.content_key)),
        ));
    }

    /// Registers `request`'s images until the returned guard drops. The
    /// coordinator keeps the guard with the request, which outlives every
    /// plan that names it.
    ///
    /// # Panics
    /// Panics when `request` already has images registered: request ids are
    /// never reused.
    #[must_use]
    pub fn attach(
        self: &Arc<Self>,
        request: u64,
        images: Arc<[RequestImage]>,
    ) -> PipelineMediaGuard {
        let previous = self
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .insert(request, Arc::clone(&images));
        assert!(
            previous.is_none(),
            "request {request} registered its images twice"
        );
        PipelineMediaGuard {
            media: Arc::clone(self),
            request,
            images,
        }
    }

    /// The images `request` was submitted with, or `None` for a request
    /// without any.
    #[must_use]
    pub fn images(&self, request: u64) -> Option<Arc<[RequestImage]>> {
        self.requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&request)
            .cloned()
    }
}

/// Keeps a request's images in [`PipelineMedia`] until it drops.
pub struct PipelineMediaGuard {
    media: Arc<PipelineMedia>,
    request: u64,
    images: Arc<[RequestImage]>,
}

impl PipelineMediaGuard {
    #[must_use]
    pub fn images(&self) -> &[RequestImage] {
        &self.images
    }
}

impl Drop for PipelineMediaGuard {
    fn drop(&mut self) {
        self.media
            .requests
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .remove(&self.request);
        // A request retired mid-prompt still pins the images it had reached.
        if let Some(cache) = self.media.vision_cache.get() {
            cache
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .release_request(self.request);
        }
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use engine_core::request::{EmbeddingSource, MediaGrid};
    use smallvec::SmallVec;

    use super::*;

    /// An image of `rows` placeholder tokens from `first` on, keyed `key`.
    pub(crate) fn image(key: i64, first: i32, rows: i32) -> RequestImage {
        RequestImage {
            content_key: key,
            image_token_indices: (first..first + rows).collect::<SmallVec<_>>(),
            num_tokens: u32::try_from(rows).expect("rows fit u32"),
            source: EmbeddingSource::HostBytes(Arc::from(vec![0u8; 4].into_boxed_slice())),
            grid: MediaGrid::Unknown,
            positions: None,
        }
    }

    #[test]
    fn only_images_stage_0_would_encode_need_its_encoder() {
        let media = Arc::new(PipelineMedia::default());
        // Any source but rows an encoder sent goes through stage 0's encoder.
        let patches = RequestImage {
            source: EmbeddingSource::Pull(engine_core::request::EmbeddingHandle {
                content_key: 2,
                rows: 4,
                hidden: 8,
            }),
            ..image(2, 10, 4)
        };
        // A pulled image at [0, 4), one stage 0 encodes at [10, 14).
        let _guard = media.attach(7, Arc::from(vec![image(1, 0, 4), patches]));
        assert!(!media.needs_encode(7, 0..8));
        assert!(media.needs_encode(7, 8..12));
        assert!(media.needs_encode(7, 0..16));
        assert!(!media.needs_encode(7, 14..20));
        assert!(!media.needs_encode(8, 0..16));
        assert!(media.meets_images(7, 0..8));
    }

    #[test]
    fn a_request_s_images_are_found_until_its_guard_drops() {
        let media = Arc::new(PipelineMedia::default());
        let images: Arc<[RequestImage]> = Arc::from(vec![image(1, 0, 4)]);
        let guard = media.attach(7, images);
        assert_eq!(media.images(7).map(|images| images.len()), Some(1));
        assert!(media.images(8).is_none());
        drop(guard);
        assert!(media.images(7).is_none());
    }

    /// A request holds an image it has partly prefilled until its last
    /// chunk, and its guard releases one a canceled request still holds.
    #[test]
    fn a_request_pins_an_image_from_its_first_chunk_to_its_last() {
        let media = Arc::new(PipelineMedia::default());
        let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1 << 20)));
        media.set_vision_cache(Arc::clone(&cache)).unwrap();
        assert!(media.set_vision_cache(Arc::clone(&cache)).is_err());
        let pins = |request| cache.lock().unwrap().request_ref_count(request);
        // Placeholders 2..8.
        let _finished = media.attach(7, Arc::from(vec![image(1, 2, 6)]));
        assert!(!media.meets_images(7, 0..2));
        assert!(media.meets_images(7, 0..4));
        media.retain_past(7, 0..4);
        assert_eq!(pins(7), 1);
        media.retain_past(7, 4..8);
        assert_eq!(pins(7), 0);

        let canceled = media.attach(8, Arc::from(vec![image(2, 2, 6)]));
        media.retain_past(8, 0..4);
        assert_eq!(pins(8), 1);
        drop(canceled);
        assert_eq!(pins(8), 0);
    }

    /// An image the prompt repeats stays pinned between its occurrences.
    #[test]
    fn a_repeated_image_stays_pinned_until_its_last_occurrence() {
        let media = Arc::new(PipelineMedia::default());
        let cache = Arc::new(Mutex::new(VisionEmbeddingCache::new(1 << 20)));
        media.set_vision_cache(Arc::clone(&cache)).unwrap();
        let _guard = media.attach(7, Arc::from(vec![image(1, 0, 4), image(1, 20, 4)]));
        media.retain_past(7, 0..8);
        assert_eq!(cache.lock().unwrap().request_ref_count(7), 1);
        media.retain_past(7, 8..16);
        assert_eq!(cache.lock().unwrap().request_ref_count(7), 1);
        media.retain_past(7, 16..32);
        assert_eq!(cache.lock().unwrap().request_ref_count(7), 0);
    }
}

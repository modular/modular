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
use criterion::{BatchSize, Criterion, black_box, criterion_group, criterion_main};
use tokenizer_models::cache::{CacheEntry, Config, MessageCache};

struct BenchEntry {
    data: Vec<u8>,
}

impl BenchEntry {
    fn new(size: usize) -> Self {
        Self {
            data: vec![0u8; size],
        }
    }
}

impl CacheEntry for BenchEntry {
    fn memory_bytes(&self) -> usize {
        self.data.len()
    }
    fn tokens(&self) -> &[u32] {
        &[]
    }
}

fn make_entry(key: u64) -> (u64, BenchEntry) {
    (key, BenchEntry::new(100))
}

fn new_cache(limit: usize) -> MessageCache<BenchEntry> {
    MessageCache::<BenchEntry>::new(Config {
        cache_memory_limit: limit,
        ..Default::default()
    })
}

fn bench_cache(c: &mut Criterion) {
    c.bench_function("cache_lookup_hit", |b| {
        let mut cache = new_cache(0);
        cache.insert_batch(vec![make_entry(42)]);
        b.iter(|| {
            black_box(cache.peek(black_box(42)));
        });
    });

    c.bench_function("cache_lookup_miss", |b| {
        let cache = new_cache(0);
        b.iter(|| {
            black_box(cache.peek(black_box(99)));
        });
    });

    // Steady-state insert into an existing cache. Setup (cache creation)
    // is excluded from timing via iter_batched.
    c.bench_function("cache_insert_no_eviction", |b| {
        let mut key = 0u64;
        b.iter_batched(
            || {
                key = key.wrapping_add(1);
                (new_cache(0), make_entry(key))
            },
            |(mut cache, entry)| {
                cache.insert_batch(vec![entry]);
                black_box(cache.cache_len());
            },
            BatchSize::SmallInput,
        );
    });

    c.bench_function("cache_insert_with_eviction", |b| {
        let mut cache = new_cache(1000);
        // Pre-fill to capacity (10 x 100 bytes = 1000)
        for i in 0..10 {
            cache.insert_batch(vec![make_entry(i)]);
        }
        let mut key = 100u64;
        b.iter(|| {
            let entry = make_entry(key);
            cache.insert_batch(vec![entry]);
            key += 1;
        });
    });

    // Batch insert: 10 entries at once. Setup excluded from timing.
    c.bench_function("cache_insert_batch_10", |b| {
        b.iter_batched(
            || {
                let cache = new_cache(5000);
                let batch: Vec<_> = (0..10).map(make_entry).collect();
                (cache, batch)
            },
            |(mut cache, batch)| {
                cache.insert_batch(batch);
                black_box(cache.cache_len());
            },
            BatchSize::SmallInput,
        );
    });

    // Amortized eviction cost across a burst of inserts.
    // Cache creation is part of what we're measuring here (full lifecycle).
    c.bench_function("memory_evict_chain", |b| {
        b.iter_batched(
            || new_cache(500),
            |mut cache| {
                for i in 0..20u64 {
                    cache.insert_batch(vec![make_entry(i)]);
                }
                black_box(cache.cache_len());
            },
            BatchSize::SmallInput,
        );
    });

    c.bench_function("tools_cache_hit", |b| {
        let mut cache = new_cache(0);
        cache.encode_prefix_cached_into_buffer(42, || vec![1, 2, 3, 4, 5]);
        b.iter(|| {
            cache.clear_buffer();
            cache.encode_prefix_cached_into_buffer(black_box(42), || unreachable!());
            black_box(cache.buffer_slice());
        });
    });

    // Tools cache is a single slot: different key replaces the cached value.
    // No unbounded growth since there's only one stored entry at a time.
    c.bench_function("tools_cache_miss", |b| {
        let mut cache = new_cache(0);
        let mut key = 1u64;
        b.iter(|| {
            cache.clear_buffer();
            cache.encode_prefix_cached_into_buffer(key, || vec![1, 2, 3, 4, 5]);
            key += 1;
        });
    });
}

criterion_group!(benches, bench_cache);
criterion_main!(benches);

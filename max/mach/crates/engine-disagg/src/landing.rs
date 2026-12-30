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
//! Registered memory handed out in contiguous spans: where a disaggregated
//! encoder keeps rows engines read, and where an engine's reads of them land.
//!
//! An [`Arena`] is never freed. A NIXL registration of it can outlive any
//! free, so it lives as long as the process, and a [`Span`] returns its
//! chunks to the arena on drop.

use std::{
    alloc::{Layout, alloc_zeroed},
    fmt,
    ptr::NonNull,
    sync::{Arc, Mutex, MutexGuard, PoisonError},
};

#[cfg(feature = "nixl")]
use dkv_fabric::Fabric;

use crate::transport::MemKind;

/// Registered memory is handed out in runs of chunks this size.
pub const CHUNK: usize = 2 << 20;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Memory handed out in contiguous runs of [`CHUNK`]s: host memory the arena
/// allocates itself, or a GPU region owned elsewhere for the life of the
/// process.
pub struct Arena {
    /// The fabric an encoder's arena is registered with; `None` for a landing,
    /// which its reader's transport registers.
    #[cfg(feature = "nixl")]
    fabric: Option<Arc<Fabric>>,
    base: NonNull<u8>,
    chunks: usize,
    mem: MemKind,
    device: u32,
    used: Mutex<Vec<bool>>,
}

// SAFETY: `base` is this arena's own allocation, or a region its creator
// keeps for the life of the process, never freed. Spans own disjoint runs of
// it, which `used` tracks under its lock.
unsafe impl Send for Arena {}
// SAFETY: as above; shared access only allocates and frees runs under the lock.
unsafe impl Sync for Arena {}

impl fmt::Debug for Arena {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Arena")
            .field("base", &self.base)
            .field("chunks", &self.chunks)
            .field("mem", &self.mem)
            .finish_non_exhaustive()
    }
}

impl Arena {
    /// Allocates `bytes` of host memory (rounded up to whole chunks), left
    /// for its user to register.
    ///
    /// # Errors
    ///
    /// Returns why the allocation failed.
    pub fn unregistered(bytes: usize) -> Result<Arc<Self>, String> {
        Self::alloc_host(bytes).map(Arc::new)
    }

    fn alloc_host(bytes: usize) -> Result<Self, String> {
        let chunks = bytes.div_ceil(CHUNK).max(1);
        let size = chunks * CHUNK;
        let layout = Layout::from_size_align(size, CHUNK).map_err(|e| e.to_string())?;
        // SAFETY: `layout` has a nonzero size.
        let base = NonNull::new(unsafe { alloc_zeroed(layout) })
            .ok_or_else(|| format!("could not allocate a {size}-byte arena"))?;
        Ok(Self {
            #[cfg(feature = "nixl")]
            fabric: None,
            base,
            chunks,
            mem: MemKind::Dram,
            device: 0,
            used: Mutex::new(vec![false; chunks]),
        })
    }

    /// An arena over `len` bytes of GPU memory at `base` on CUDA ordinal
    /// `device`, owned elsewhere for the life of the process, left for its
    /// user to register.
    ///
    /// # Errors
    ///
    /// Returns why the region is unusable.
    pub fn over_vram_unregistered(base: u64, len: usize, device: u32) -> Result<Arc<Self>, String> {
        let chunks = len / CHUNK;
        let base = usize::try_from(base)
            .ok()
            .and_then(|b| NonNull::new(b as *mut u8))
            .filter(|_| chunks > 0)
            .ok_or_else(|| format!("unusable GPU region of {len} bytes at {base:#x}"))?;
        Ok(Arc::new(Self {
            #[cfg(feature = "nixl")]
            fabric: None,
            base,
            chunks,
            mem: MemKind::Vram,
            device,
            used: Mutex::new(vec![false; chunks]),
        }))
    }

    /// Allocates `bytes` (rounded up to whole chunks) and registers them with
    /// `fabric` for peers to read.
    ///
    /// # Errors
    ///
    /// Returns why the allocation or the registration failed.
    #[cfg(feature = "nixl")]
    pub fn new(fabric: Arc<Fabric>, bytes: usize) -> Result<Arc<Self>, String> {
        let mut arena = Self::alloc_host(bytes)?;
        arena.register_with(&fabric)?;
        arena.fabric = Some(fabric);
        Ok(Arc::new(arena))
    }

    /// As [`over_vram_unregistered`](Self::over_vram_unregistered),
    /// registered with `fabric` for peers to read.
    ///
    /// # Errors
    ///
    /// Returns why the region is unusable or the registration failed.
    #[cfg(feature = "nixl")]
    pub fn over_vram(
        fabric: Arc<Fabric>,
        base: u64,
        len: usize,
        device: u32,
    ) -> Result<Arc<Self>, String> {
        let arena = Self::over_vram_unregistered(base, len, device)?;
        arena.register_with(&fabric)?;
        Ok(Arc::new(Self {
            fabric: Some(fabric),
            ..Arc::into_inner(arena).ok_or("a fresh arena is unique")?
        }))
    }

    /// Registers the whole region with `fabric`, for peers to read.
    ///
    /// # Errors
    ///
    /// Returns why the registration failed.
    #[cfg(feature = "nixl")]
    pub fn register_with(&self, fabric: &Fabric) -> Result<(), String> {
        let addr = self.base.as_ptr() as usize;
        match self.mem {
            MemKind::Vram => fabric.register_vram(self.device, addr, self.capacity()),
            MemKind::Dram => fabric.register_dram(addr, self.capacity()),
        }
        .map_err(|e| e.to_string())
    }

    /// The fabric the arena is registered with, if it has one of its own.
    #[cfg(feature = "nixl")]
    #[must_use]
    pub fn fabric(&self) -> Option<&Arc<Fabric>> {
        self.fabric.as_ref()
    }

    /// The memory the region is in.
    #[must_use]
    pub fn mem(&self) -> MemKind {
        self.mem
    }

    /// Whether the region is GPU memory, and on which CUDA ordinal.
    #[must_use]
    pub fn vram_device(&self) -> Option<u32> {
        (self.mem == MemKind::Vram).then_some(self.device)
    }

    /// Total bytes.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.chunks * CHUNK
    }

    /// Bytes currently handed out, in whole chunks.
    #[must_use]
    pub fn in_use(&self) -> usize {
        lock(&self.used).iter().filter(|&&u| u).count() * CHUNK
    }

    /// Bytes in the longest run of free chunks: the largest span
    /// [`alloc`](Self::alloc) can hand out now. Well below the free bytes
    /// when the free chunks are fragmented.
    #[must_use]
    pub fn largest_free(&self) -> usize {
        let used = lock(&self.used);
        let (mut longest, mut run) = (0, 0);
        for &u in used.iter() {
            run = if u { 0 } else { run + 1 };
            longest = longest.max(run);
        }
        longest * CHUNK
    }

    /// Where the region starts, as the fabric addresses it.
    #[must_use]
    pub fn base_addr(&self) -> u64 {
        self.base.as_ptr() as u64
    }

    /// A contiguous span of `len` bytes, or `None` when no run of free chunks
    /// is long enough.
    #[must_use]
    pub fn alloc(self: &Arc<Self>, len: usize) -> Option<Span> {
        if len == 0 {
            return None;
        }
        let n = len.div_ceil(CHUNK);
        let mut used = lock(&self.used);
        let mut run = 0;
        for i in 0..self.chunks {
            if used[i] {
                run = 0;
                continue;
            }
            run += 1;
            if run == n {
                let first = i + 1 - n;
                used[first..=i].fill(true);
                return Some(Span {
                    arena: Arc::clone(self),
                    first,
                    n,
                    len,
                });
            }
        }
        None
    }

    /// A span holding a copy of `bytes`, or `None` when the arena is full or
    /// is GPU memory.
    #[must_use]
    pub fn copy_in(self: &Arc<Self>, bytes: &[u8]) -> Option<Span> {
        if self.mem != MemKind::Dram {
            return None;
        }
        let span = self.alloc(bytes.len())?;
        // SAFETY: the span is fresh, so nothing else reads or writes its
        // bytes, and it holds `bytes.len()` of them.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), span.as_mut_ptr(), bytes.len()) };
        Some(span)
    }

    fn free(&self, first: usize, n: usize) {
        lock(&self.used)[first..first + n].fill(false);
    }
}

/// A run of an [`Arena`]'s chunks, returned to it on drop.
pub struct Span {
    arena: Arc<Arena>,
    first: usize,
    n: usize,
    len: usize,
}

impl fmt::Debug for Span {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Span")
            .field("addr", &self.addr())
            .field("len", &self.len)
            .finish_non_exhaustive()
    }
}

impl Span {
    /// Where the bytes start, as the fabric addresses them.
    #[must_use]
    pub fn addr(&self) -> u64 {
        self.as_ptr() as u64
    }

    /// Bytes in the span.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the span is empty; an arena never hands out an empty one.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Arena bytes the span holds: its length in whole chunks.
    #[must_use]
    pub fn reserved(&self) -> usize {
        self.n * CHUNK
    }

    /// The arena the span is from.
    #[must_use]
    pub fn arena(&self) -> &Arc<Arena> {
        &self.arena
    }

    /// The bytes. Only valid once nothing writes them any more: a span the
    /// NIC fills is read only after its read completed.
    ///
    /// # Panics
    ///
    /// Panics on a span of GPU memory, which the host cannot read.
    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        assert!(
            self.arena.mem == MemKind::Dram,
            "a GPU span has no host slice"
        );
        // SAFETY: the span owns `len` bytes of the arena's live host
        // allocation.
        unsafe { std::slice::from_raw_parts(self.as_ptr(), self.len) }
    }

    /// The span's offset from its arena's base.
    #[must_use]
    pub fn offset(&self) -> usize {
        self.first * CHUNK
    }

    fn as_ptr(&self) -> *const u8 {
        self.arena.base.as_ptr().wrapping_add(self.first * CHUNK)
    }

    fn as_mut_ptr(&self) -> *mut u8 {
        self.arena.base.as_ptr().wrapping_add(self.first * CHUNK)
    }
}

impl AsRef<[u8]> for Span {
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for Span {
    fn drop(&mut self) {
        self.arena.free(self.first, self.n);
    }
}

/// GPU memory allocated with the CUDA driver, outside any runtime: one
/// allocation on one device, never freed, because a NIXL registration of it
/// may outlive any free.
#[cfg(feature = "nixl")]
#[derive(Debug)]
pub struct DeviceMemory {
    ctx: Arc<cudarc::driver::CudaContext>,
    base: u64,
    len: usize,
}

#[cfg(feature = "nixl")]
impl DeviceMemory {
    /// Allocates `len` bytes on `device`, in its primary context.
    ///
    /// # Errors
    ///
    /// Returns why CUDA could not allocate.
    pub fn alloc(device: usize, len: usize) -> Result<Arc<Self>, String> {
        let ctx = cudarc::driver::CudaContext::new(device).map_err(|e| format!("{e:?}"))?;
        ctx.bind_to_thread().map_err(|e| format!("{e:?}"))?;
        // SAFETY: allocates `len` bytes in the bound context; the pointer is
        // never freed.
        let base =
            unsafe { cudarc::driver::result::malloc_sync(len) }.map_err(|e| format!("{e:?}"))?;
        Ok(Arc::new(Self { ctx, base, len }))
    }

    /// Where the allocation starts.
    #[must_use]
    pub fn base(&self) -> u64 {
        self.base
    }

    /// Its size in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether it is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copies `len` bytes from device address `src` to `dst` on this device,
    /// returning once the copy is done.
    ///
    /// # Errors
    ///
    /// Returns why CUDA refused the copy.
    ///
    /// # Safety
    ///
    /// `src` must hold `len` readable bytes and `dst` `len` writable bytes on
    /// this device, and nothing may write `src` or touch `dst` until this
    /// returns.
    pub unsafe fn copy_device_to_device(
        &self,
        dst: u64,
        src: u64,
        len: usize,
    ) -> Result<(), String> {
        self.ctx.bind_to_thread().map_err(|e| format!("{e:?}"))?;
        // SAFETY: the caller's contract.
        unsafe { cudarc::driver::result::memcpy_dtod_sync(dst, src, len) }
            .map_err(|e| format!("{e:?}"))
    }
}

/// Makes `GPUDirect` RDMA writes into a GPU landing visible to the GPU's own
/// work before a request copies from it, on GPUs that do not order those
/// writes themselves (`CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING`).
#[cfg(feature = "nixl")]
#[derive(Debug)]
pub struct GpuDirectFlush {
    ctx: Arc<cudarc::driver::CudaContext>,
    needed: bool,
}

#[cfg(feature = "nixl")]
impl GpuDirectFlush {
    /// The flush for CUDA ordinal `device`.
    ///
    /// # Errors
    ///
    /// Returns why the device could not be queried.
    pub fn new(device: u32) -> Result<Self, String> {
        use cudarc::driver::sys::{CUGPUDirectRDMAWritesOrdering, CUdevice_attribute};
        let ctx =
            cudarc::driver::CudaContext::new(device as usize).map_err(|e| format!("{e:?}"))?;
        let ordering = ctx
            .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_GPU_DIRECT_RDMA_WRITES_ORDERING)
            .map_err(|e| format!("{e:?}"))?;
        let owner = CUGPUDirectRDMAWritesOrdering::CU_GPU_DIRECT_RDMA_WRITES_ORDERING_OWNER as i32;
        Ok(Self {
            ctx,
            needed: ordering < owner,
        })
    }

    /// Returns once every completed RDMA write to this GPU is visible to it.
    ///
    /// # Errors
    ///
    /// Returns why the driver refused the flush.
    pub fn flush(&self) -> Result<(), String> {
        use cudarc::driver::sys::{
            CUflushGPUDirectRDMAWritesScope, CUflushGPUDirectRDMAWritesTarget,
        };
        if !self.needed {
            return Ok(());
        }
        self.ctx.bind_to_thread().map_err(|e| format!("{e:?}"))?;
        // SAFETY: a driver call with a bound context and no pointers.
        let rc = unsafe {
            cudarc::driver::sys::cuFlushGPUDirectRDMAWrites(
                CUflushGPUDirectRDMAWritesTarget::CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TARGET_CURRENT_CTX,
                CUflushGPUDirectRDMAWritesScope::CU_FLUSH_GPU_DIRECT_RDMA_WRITES_TO_OWNER,
            )
        };
        rc.result().map_err(|e| format!("{e:?}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_take_whole_chunks_and_return_them_on_drop() {
        let arena = Arena::unregistered(3 * CHUNK).unwrap();
        let a = arena.alloc(1).unwrap();
        let b = arena.alloc(CHUNK + 1).unwrap();
        assert_eq!((a.reserved(), b.reserved()), (CHUNK, 2 * CHUNK));
        assert!(arena.alloc(1).is_none());
        drop(a);
        assert_eq!(arena.in_use(), 2 * CHUNK);
        drop(b);
        assert_eq!(arena.in_use(), 0);
        let copied = arena.copy_in(b"rows").unwrap();
        assert_eq!(copied.as_slice(), b"rows");
    }

    #[test]
    fn the_largest_free_run_sees_fragmentation() {
        let arena = Arena::unregistered(4 * CHUNK).unwrap();
        assert_eq!(arena.largest_free(), 4 * CHUNK);
        let spans: Vec<Span> = (0..4).map(|_| arena.alloc(1).unwrap()).collect();
        assert_eq!(arena.largest_free(), 0);
        let [a, _b, c, d] = <[Span; 4]>::try_from(spans).unwrap();
        drop((a, c));
        // Two chunks free, but not side by side.
        assert_eq!(arena.capacity() - arena.in_use(), 2 * CHUNK);
        assert_eq!(arena.largest_free(), CHUNK);
        assert!(arena.alloc(2 * CHUNK).is_none());
        drop(d);
        assert_eq!(arena.largest_free(), 2 * CHUNK);
    }

    #[test]
    fn a_gpu_region_hands_out_spans_but_takes_no_copies() {
        let arena = Arena::over_vram_unregistered(0x10_0000_0000, 2 * CHUNK, 3).unwrap();
        assert_eq!(arena.vram_device(), Some(3));
        assert!(arena.copy_in(b"x").is_none());
        let span = arena.alloc(CHUNK).unwrap();
        assert_eq!(span.offset(), 0);
        assert!(Arena::over_vram_unregistered(0, CHUNK, 0).is_err());
        assert!(Arena::over_vram_unregistered(0x1000, CHUNK - 1, 0).is_err());
    }
}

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
//! In-process random weights from a list of (name, dtype, shape), with
//! the serving perf sim's rules (`max_private/utils/serving_perf_sim/lib/
//! serving_step_bench.py`, `Pools` and `fill`): one 64 MiB random block per
//! dtype class, tiled to cover the largest tensor, each weight an overlapping
//! view at a 256-byte-aligned offset; norms one, float biases zero, scales
//! small constants, integers zero, FP8 finite. The values only keep
//! activations finite; they carry no model behavior.

use std::{collections::BTreeMap, path::PathBuf};

use hashbrown::HashMap;
use memmap2::MmapMut;
use smallvec::SmallVec;

use crate::{
    dtype::{canonical_dtype, dtype_bits},
    safetensors::{LoadedTensor, SafeTensorsFile, TensorEntry, WeightLoader},
};

const BLOCK: usize = 1 << 26;
const ALIGN: usize = 256;

/// One weight to stand in: its name as the graph binds it, dtype and shape.
#[derive(Clone, Debug)]
pub struct SyntheticWeight {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
enum Pool {
    Bf16,
    F32,
    Fp8,
    U8,
}

enum Fill {
    /// One element's bytes, repeated.
    Const(Vec<u8>),
    Random(Pool),
}

fn fill_rule(name: &str, dtype: &str) -> Result<Fill, String> {
    let floating = matches!(dtype, "BF16" | "F32");
    let constant = |value: f32| match dtype {
        "BF16" => Fill::Const(bf16_bits(value).to_le_bytes().to_vec()),
        _ => Fill::Const(value.to_le_bytes().to_vec()),
    };
    if floating && (name.contains("_norm") || name.ends_with("norm.weight")) {
        return Ok(constant(1.0));
    }
    if floating && name.ends_with("bias") {
        return Ok(constant(0.0));
    }
    if name.rsplit('.').next().unwrap_or(name).contains("scale") {
        match dtype {
            "F32" => return Ok(constant(1.0e-3)),
            "F8_E4M3" => return Ok(Fill::Const(vec![0x20])),
            "BF16" | "I32" | "I64" => {}
            _ => return Ok(Fill::Const(vec![120])),
        }
    }
    match dtype {
        "I32" => Ok(Fill::Const(vec![0; 4])),
        "I64" => Ok(Fill::Const(vec![0; 8])),
        "BF16" => Ok(Fill::Random(Pool::Bf16)),
        "F32" => Ok(Fill::Random(Pool::F32)),
        "F8_E4M3" => Ok(Fill::Random(Pool::Fp8)),
        "BOOL" | "U8" | "I8" | "U16" | "I16" | "U32" | "U64" => Ok(Fill::Random(Pool::U8)),
        // Random bytes of another float format can be NaN or infinite.
        _ => Err(format!(
            "{name}: no finite synthetic fill for dtype {dtype}"
        )),
    }
}

fn bf16_bits(value: f32) -> u16 {
    // Truncation, as the perf sim's `>> 16`.
    (value.to_bits() >> 16) as u16
}

/// splitmix64: no RNG crate in this one's dependency tree.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    fn unit(&mut self) -> f32 {
        ((self.next() >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }

    /// Box-Muller, two normals per pair of uniforms.
    fn normal_pair(&mut self) -> (f32, f32) {
        let r = (-2.0 * self.unit().ln()).sqrt();
        let t = std::f32::consts::TAU * self.unit();
        (r * t.cos(), r * t.sin())
    }
}

fn block(pool: Pool, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(BLOCK);
    match pool {
        Pool::U8 => (0..BLOCK / 8).for_each(|_| out.extend_from_slice(&rng.next().to_le_bytes())),
        // A sign bit over a magnitude below 0x60: finite E4M3 values of
        // magnitude at most 32.
        #[allow(clippy::cast_possible_truncation)]
        Pool::Fp8 => (0..BLOCK).for_each(|_| {
            let r = rng.next();
            out.push(((r % 0x60) as u8) | ((((r >> 32) & 1) as u8) << 7));
        }),
        Pool::Bf16 => (0..BLOCK / 4).for_each(|_| {
            let (a, b) = rng.normal_pair();
            out.extend_from_slice(&bf16_bits(a * 0.02).to_le_bytes());
            out.extend_from_slice(&bf16_bits(b * 0.02).to_le_bytes());
        }),
        Pool::F32 => (0..BLOCK / 8).for_each(|_| {
            let (a, b) = rng.normal_pair();
            out.extend_from_slice(&(a * 0.02).to_le_bytes());
            out.extend_from_slice(&(b * 0.02).to_le_bytes());
        }),
    }
    out
}

fn anon(len: usize, path: &str) -> Result<MmapMut, String> {
    MmapMut::map_anon(len.max(1)).map_err(|e| format!("cannot map {len} bytes for {path}: {e}"))
}

fn file(
    path: &str,
    mmap: MmapMut,
    tensors: HashMap<String, TensorEntry>,
) -> Result<SafeTensorsFile, String> {
    let mmap = mmap
        .make_read_only()
        .map_err(|e| format!("cannot seal {path}: {e}"))?;
    let region = mmap.as_ptr();
    let region_len = mmap.len();
    Ok(SafeTensorsFile {
        path: PathBuf::from(path),
        // A synthetic file has no file to read, so the mapping it built is
        // what its entries borrow.
        handle: std::ptr::null_mut(),
        mmap: Some(mmap),
        mapping: region,
        mapping_size: region_len,
        data_region: region,
        data_region_size: region_len,
        tensors,
    })
}

/// One mapping of every constant run, each filled with its element, and
/// where each run starts in it.
fn const_runs_mapped(
    const_runs: &HashMap<Vec<u8>, usize>,
) -> Result<(MmapMut, HashMap<Vec<u8>, usize>), String> {
    let mut run_at: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut consts_len = 0usize;
    for (element, len) in const_runs {
        consts_len = consts_len.next_multiple_of(ALIGN);
        run_at.insert(element.clone(), consts_len);
        consts_len += len;
    }
    let mut consts = anon(consts_len, "synthetic constants")?;
    for (element, len) in const_runs {
        let run = &mut consts[run_at[element]..][..*len];
        if let [byte] = element[..] {
            run.fill(byte);
        } else {
            for chunk in run.chunks_mut(element.len()) {
                chunk.copy_from_slice(&element[..chunk.len()]);
            }
        }
    }
    Ok((consts, run_at))
}

impl WeightLoader {
    /// Random weights for `weights`, from `seed`. Never releases its pages:
    /// they are anonymous memory, which a release would zero.
    ///
    /// # Errors
    /// A dtype this crate cannot size or fill finitely, a duplicate name, or
    /// a failed mapping.
    pub fn synthetic(weights: &[SyntheticWeight], seed: u64) -> Result<Self, String> {
        let mut rng = Rng(seed);
        // Ordered, so a seed draws each pool's block the same way every run.
        let mut largest: BTreeMap<Pool, usize> = BTreeMap::new();
        // One run per constant element, as long as its largest tensor: every
        // tensor of that element views the run's start, as random ones share
        // a pool, so a model's GiBs of block scales fill once.
        let mut const_runs: HashMap<Vec<u8>, usize> = HashMap::new();
        let mut planned = Vec::with_capacity(weights.len());
        for w in weights {
            let dtype = canonical_dtype(&w.dtype).unwrap_or(w.dtype.as_str());
            let bits = dtype_bits(dtype)
                .ok_or_else(|| format!("{}: cannot size dtype {}", w.name, w.dtype))?;
            let bytes = (w.shape.iter().product::<usize>() * bits).div_ceil(8);
            let rule = fill_rule(&w.name, dtype)?;
            match &rule {
                Fill::Random(pool) => {
                    let l = largest.entry(*pool).or_default();
                    *l = (*l).max(bytes);
                }
                Fill::Const(element) => {
                    let l = const_runs.entry(element.clone()).or_default();
                    *l = (*l).max(bytes);
                }
            }
            planned.push((w, dtype, bytes, rule));
        }

        let mut pools: Vec<(Pool, MmapMut)> = Vec::new();
        for (&pool, &max) in &largest {
            let b = block(pool, &mut rng);
            let mut m = anon(BLOCK + max, "synthetic pool")?;
            for chunk in m.chunks_mut(BLOCK) {
                chunk.copy_from_slice(&b[..chunk.len()]);
            }
            pools.push((pool, m));
        }
        let (consts, run_at) = const_runs_mapped(&const_runs)?;

        let mut tables: Vec<HashMap<String, TensorEntry>> = vec![HashMap::new(); pools.len() + 1];
        let mut entries = Vec::with_capacity(planned.len());
        let mut cursor = 0usize;
        for (w, dtype, bytes, rule) in planned {
            let (file_index, data_offset) = match rule {
                Fill::Random(pool) => {
                    let start = (cursor % BLOCK) & !(ALIGN - 1);
                    cursor += 7919 * 64;
                    let index = pools.iter().position(|(p, _)| *p == pool).expect("pool");
                    (index, start)
                }
                Fill::Const(element) => (pools.len(), run_at[&element]),
            };
            let entry = TensorEntry {
                dtype: dtype.to_owned(),
                shape: w.shape.iter().copied().collect::<SmallVec<_>>(),
                data_offset,
                byte_size: bytes,
            };
            if tables[file_index].insert(w.name.clone(), entry).is_some() {
                return Err(format!("{} is named twice", w.name));
            }
            entries.push(LoadedTensor {
                renamed: w.name.clone(),
                file_index,
                original: w.name.clone(),
            });
        }
        let mut files = Vec::with_capacity(tables.len());
        let consts_table = tables.pop().expect("constants table");
        for ((pool, m), t) in pools.into_iter().zip(tables) {
            files.push(file(&format!("<synthetic {pool:?}>"), m, t)?);
        }
        files.push(file("<synthetic constants>", consts, consts_table)?);
        Ok(Self {
            files,
            entries,
            ignored: Vec::new(),
            synthetic: true,
        })
    }
}

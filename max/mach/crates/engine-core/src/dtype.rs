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
//! Element dtype for runtime tensors.
//!
//! Wraps [`max_sys::M_Dtype`] with the subset of variants the engine
//! uses. Cross the C-API boundary via [`Dtype::to_m_dtype`] /
//! [`Dtype::from_m_dtype`].

/// The `--kv-cache-dtype` value that stores K/V as packed NVFP4: `uint8`
/// bytes of two E2M1 elements, with `float8_e4m3fn` scales in a companion
/// group. Not a [`Dtype`], since no single element type describes it.
pub const FP4_KV_CACHE_FORMAT: &str = "float4_e2m1fn";

/// Element dtype for an engine-side tensor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Dtype {
    /// Catch-all for any dtype the engine doesn't recognise. Maps to
    /// `M_UNKNOWN` on the C side.
    #[default]
    Unknown,
    /// 64-bit signed integer (`M_INT64`). Token IDs and shape metadata.
    Int64,
    /// 32-bit signed integer (`M_INT32`).
    Int32,
    /// 64-bit unsigned integer (`M_UINT64`).
    Uint64,
    /// 32-bit unsigned integer (`M_UINT32`). KV `cache_lengths` /
    /// `lookup_table`.
    Uint32,
    /// 8-bit unsigned integer (`M_UINT8`).
    Uint8,
    /// 8-bit signed integer (`M_INT8`). Shape carriers in exported graphs.
    Int8,
    /// Boolean (`M_BOOL`). Stored as one byte per element by the MAX C API.
    Bool,
    /// `bfloat16` (`M_BFLOAT16`). KV cache blocks.
    Bfloat16,
    /// `float16` (`M_FLOAT16`). KV cache blocks and fp16-native logits.
    Float16,
    /// `float32` (`M_FLOAT32`).
    Float32,
    /// `float8_e4m3fn` (`M_FLOAT8_E4M3FN`). Native pure-fp8 KV cache
    /// blocks (NVIDIA SM100 attention path), and the Engram weight
    /// tables' code rows.
    Float8E4M3fn,
    /// `float8_e8m0fnu` (`M_FLOAT8_E8M0FNU`). The Engram scale tables'
    /// E8M0 rows, staged as raw bytes.
    Float8E8M0fnu,
    /// 16-bit signed integer (`M_INT16`). Inkling's raw image patches.
    Int16,
    /// 16-bit unsigned integer (`M_UINT16`). Bit-preserving scalar views.
    Uint16,
}

impl Dtype {
    /// Convert to the MAX C-API dtype enum.
    #[must_use]
    pub fn to_m_dtype(self) -> max_sys::M_Dtype {
        use max_sys::M_Dtype as M;
        match self {
            Self::Unknown => M::M_UNKNOWN,
            Self::Int64 => M::M_INT64,
            Self::Int32 => M::M_INT32,
            Self::Uint64 => M::M_UINT64,
            Self::Uint32 => M::M_UINT32,
            Self::Int8 => M::M_INT8,
            Self::Int16 => M::M_INT16,
            Self::Uint16 => M::M_UINT16,
            Self::Uint8 => M::M_UINT8,
            Self::Bool => M::M_BOOL,
            Self::Bfloat16 => M::M_BFLOAT16,
            Self::Float16 => M::M_FLOAT16,
            Self::Float32 => M::M_FLOAT32,
            Self::Float8E4M3fn => M::M_FLOAT8_E4M3FN,
            Self::Float8E8M0fnu => M::M_FLOAT8_E8M0FNU,
        }
    }

    /// Convert from the MAX C-API dtype enum. Unrecognised inputs
    /// collapse to [`Dtype::Unknown`]; use [`Dtype::try_from_m_dtype`]
    /// on paths where silent reinterpretation as a generic byte buffer
    /// would corrupt downstream pointer arithmetic.
    #[must_use]
    pub fn from_m_dtype(d: max_sys::M_Dtype) -> Self {
        Self::try_from_m_dtype(d).unwrap_or(Self::Unknown)
    }

    /// Convert from the MAX C-API dtype enum, returning `None` for any
    /// dtype the engine doesn't currently model. Use this on the hot
    /// path — the C++ prototype's `toInternalDtype` asserts on
    /// unsupported dtypes, so silently producing an `Unknown` here
    /// would mask the same class of bug.
    #[must_use]
    pub fn try_from_m_dtype(d: max_sys::M_Dtype) -> Option<Self> {
        use max_sys::M_Dtype as M;
        Some(match d {
            M::M_INT64 => Self::Int64,
            M::M_INT32 => Self::Int32,
            M::M_UINT64 => Self::Uint64,
            M::M_UINT32 => Self::Uint32,
            M::M_INT8 => Self::Int8,
            M::M_INT16 => Self::Int16,
            M::M_UINT16 => Self::Uint16,
            M::M_UINT8 => Self::Uint8,
            M::M_BOOL => Self::Bool,
            M::M_BFLOAT16 => Self::Bfloat16,
            M::M_FLOAT16 => Self::Float16,
            M::M_FLOAT32 => Self::Float32,
            M::M_FLOAT8_E4M3FN => Self::Float8E4M3fn,
            M::M_FLOAT8_E8M0FNU => Self::Float8E8M0fnu,
            _ => return None,
        })
    }

    /// Parse a KV-cache storage format name (the values accepted by
    /// `gen_mef --kv-cache-dtype` / MAX's `KVCacheConfig.kv_cache_format`).
    #[must_use]
    pub fn parse_kv_cache_format(name: &str) -> Option<Self> {
        match name {
            "bfloat16" => Some(Self::Bfloat16),
            "float16" => Some(Self::Float16),
            "float8_e4m3fn" => Some(Self::Float8E4M3fn),
            _ => None,
        }
    }

    /// Inverse of [`Self::parse_kv_cache_format`]: the storage format name,
    /// or `None` for a dtype that is not a KV-cache format.
    #[must_use]
    pub fn kv_cache_format_name(self) -> Option<&'static str> {
        match self {
            Self::Bfloat16 => Some("bfloat16"),
            Self::Float16 => Some("float16"),
            Self::Float8E4M3fn => Some("float8_e4m3fn"),
            _ => None,
        }
    }

    /// Size of one element in bytes.
    ///
    /// # Panics
    ///
    /// Panics on [`Dtype::Unknown`] — sizing a buffer for an unknown
    /// dtype would silently misalign pointer arithmetic in
    /// `copy_to_tensor` / `upload_to_gpu`.
    #[must_use]
    pub fn size_bytes(self) -> usize {
        match self {
            Self::Int64 | Self::Uint64 => 8,
            Self::Int32 | Self::Uint32 | Self::Float32 => 4,
            Self::Int16 | Self::Uint16 | Self::Bfloat16 | Self::Float16 => 2,
            Self::Int8 | Self::Uint8 | Self::Bool | Self::Float8E4M3fn | Self::Float8E8M0fnu => 1,
            Self::Unknown => panic!("Dtype::Unknown has no defined element size"),
        }
    }

    /// MAX's own spelling of the dtype, as a `gen_mef --input-spec` sidecar
    /// writes it after the `DType.` prefix. `None` for [`Dtype::Unknown`],
    /// which names nothing MAX would declare.
    #[must_use]
    pub fn max_dtype_name(self) -> Option<&'static str> {
        Some(match self {
            Self::Int64 => "int64",
            Self::Int32 => "int32",
            Self::Uint64 => "uint64",
            Self::Uint32 => "uint32",
            Self::Int8 => "int8",
            Self::Int16 => "int16",
            Self::Uint16 => "uint16",
            Self::Uint8 => "uint8",
            Self::Bool => "bool",
            Self::Bfloat16 => "bfloat16",
            Self::Float16 => "float16",
            Self::Float32 => "float32",
            Self::Float8E4M3fn => "float8_e4m3fn",
            Self::Float8E8M0fnu => "float8_e8m0fnu",
            Self::Unknown => return None,
        })
    }

    /// Inverse of [`Self::max_dtype_name`]: the dtype MAX spells `name`, or
    /// `None` for one the engine does not model.
    #[must_use]
    pub fn from_max_name(name: &str) -> Option<Self> {
        [
            Self::Int64,
            Self::Int32,
            Self::Uint64,
            Self::Uint32,
            Self::Int8,
            Self::Int16,
            Self::Uint16,
            Self::Uint8,
            Self::Bool,
            Self::Bfloat16,
            Self::Float16,
            Self::Float32,
            Self::Float8E4M3fn,
            Self::Float8E8M0fnu,
        ]
        .into_iter()
        .find(|d| d.max_dtype_name() == Some(name))
    }

    /// Whether this dtype is a valid KV cache storage dtype.
    ///
    /// bf16, fp16 and native fp8 (`float8_e4m3fn`); the SM100 attention path
    /// consumes fp8 K/V at tensorwise scale 1.
    #[must_use]
    pub fn is_kv_cache_supported(self) -> bool {
        matches!(self, Self::Bfloat16 | Self::Float16 | Self::Float8E4M3fn)
    }
}

/// Bits per element for a dtype named by either side of a MEF's weight
/// contract.
///
/// The two sides spell dtypes differently and neither spelling is canonical:
/// the checkpoint header uses safetensors names (`BF16`, `F8_E4M3`), while the
/// registry records whatever `str()` produced for the array MAX loaded —
/// `DType.bfloat16` for a MAX buffer, `float32` for a numpy array, and
/// `bfloat16` once `gen_mef` normalizes it. Accept all of them; an unrecognized
/// spelling is reported as unchecked rather than assumed to match, because
/// silently skipping the check is the failure this module exists to prevent.
#[must_use]
pub fn dtype_bits(dtype: &str) -> Option<usize> {
    let d = dtype
        .rsplit_once('.')
        .map_or(dtype, |(_, name)| name)
        .trim()
        .to_ascii_lowercase();
    Some(match d.as_str() {
        "f4" | "float4_e2m1fn" | "float4_e2m1fnx2" => 4,
        "f6_e2m3" | "f6_e3m2" | "float6_e2m3fn" | "float6_e3m2fn" => 6,
        "bool" | "u8" | "i8" | "uint8" | "int8" | "f8_e5m2" | "f8_e4m3" | "f8_e8m0"
        | "f8_e4m3fnuz" | "f8_e5m2fnuz" | "float8_e4m3fn" | "float8_e4m3fnuz" | "float8_e5m2"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" => 8,
        "i16" | "u16" | "f16" | "bf16" | "int16" | "uint16" | "float16" | "bfloat16" => 16,
        "i32" | "u32" | "f32" | "int32" | "uint32" | "float32" => 32,
        "i64" | "u64" | "f64" | "c64" | "int64" | "uint64" | "float64" => 64,
        _ => return None,
    })
}

/// The safetensors spelling of a dtype named by either side of the contract
/// (see [`dtype_bits`]), or `None` for one this crate does not know. Two
/// spellings name the same element type exactly when this maps them to the
/// same string.
#[must_use]
pub fn canonical_dtype(dtype: &str) -> Option<&'static str> {
    let d = dtype
        .rsplit_once('.')
        .map_or(dtype, |(_, name)| name)
        .trim()
        .to_ascii_lowercase();
    Some(match d.as_str() {
        "bool" => "BOOL",
        "u8" | "uint8" => "U8",
        "i8" | "int8" => "I8",
        "u16" | "uint16" => "U16",
        "i16" | "int16" => "I16",
        "u32" | "uint32" => "U32",
        "i32" | "int32" => "I32",
        "u64" | "uint64" => "U64",
        "i64" | "int64" => "I64",
        "f16" | "float16" => "F16",
        "bf16" | "bfloat16" => "BF16",
        "f32" | "float32" => "F32",
        "f64" | "float64" => "F64",
        "f8_e4m3" | "float8_e4m3fn" => "F8_E4M3",
        "f8_e5m2" | "float8_e5m2" => "F8_E5M2",
        "f8_e8m0" | "float8_e8m0fnu" => "F8_E8M0",
        "f8_e4m3fnuz" | "float8_e4m3fnuz" => "F8_E4M3FNUZ",
        "f8_e5m2fnuz" | "float8_e5m2fnuz" => "F8_E5M2FNUZ",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_through_m_dtype() {
        for d in [
            Dtype::Int64,
            Dtype::Int32,
            Dtype::Uint64,
            Dtype::Uint32,
            Dtype::Int8,
            Dtype::Int16,
            Dtype::Uint16,
            Dtype::Uint8,
            Dtype::Bool,
            Dtype::Bfloat16,
            Dtype::Float16,
            Dtype::Float32,
            Dtype::Float8E4M3fn,
            Dtype::Float8E8M0fnu,
        ] {
            assert_eq!(d, Dtype::from_m_dtype(d.to_m_dtype()));
        }
    }

    #[test]
    fn unknown_round_trips() {
        assert_eq!(
            Dtype::Unknown,
            Dtype::from_m_dtype(max_sys::M_Dtype::M_UNKNOWN)
        );
        assert_eq!(Dtype::Unknown.to_m_dtype(), max_sys::M_Dtype::M_UNKNOWN);
    }

    #[test]
    fn size_bytes() {
        assert_eq!(Dtype::Int64.size_bytes(), 8);
        assert_eq!(Dtype::Uint64.size_bytes(), 8);
        assert_eq!(Dtype::Int32.size_bytes(), 4);
        assert_eq!(Dtype::Uint32.size_bytes(), 4);
        assert_eq!(Dtype::Float32.size_bytes(), 4);
        assert_eq!(Dtype::Int8.size_bytes(), 1);
        assert_eq!(Dtype::Int16.size_bytes(), 2);
        assert_eq!(Dtype::Uint16.size_bytes(), 2);
        assert_eq!(Dtype::Bfloat16.size_bytes(), 2);
        assert_eq!(Dtype::Float16.size_bytes(), 2);
        assert_eq!(Dtype::Float8E4M3fn.size_bytes(), 1);
        assert_eq!(Dtype::Float8E8M0fnu.size_bytes(), 1);
        assert_eq!(Dtype::Uint8.size_bytes(), 1);
        assert_eq!(Dtype::Bool.size_bytes(), 1);
    }

    #[test]
    #[should_panic(expected = "Dtype::Unknown has no defined element size")]
    fn size_bytes_panics_on_unknown() {
        let _ = Dtype::Unknown.size_bytes();
    }

    /// The names the check in `slot_map_check` compares against a sidecar,
    /// so a typo here reads as a graph reorder at load time.
    #[test]
    fn max_dtype_names_match_the_sidecar_spelling() {
        assert_eq!(Dtype::Bfloat16.max_dtype_name(), Some("bfloat16"));
        assert_eq!(Dtype::Float16.max_dtype_name(), Some("float16"));
        assert_eq!(Dtype::Float32.max_dtype_name(), Some("float32"));
        assert_eq!(Dtype::Float8E4M3fn.max_dtype_name(), Some("float8_e4m3fn"));
        assert_eq!(
            Dtype::Float8E8M0fnu.max_dtype_name(),
            Some("float8_e8m0fnu")
        );
        assert_eq!(Dtype::Uint32.max_dtype_name(), Some("uint32"));
        assert_eq!(Dtype::Unknown.max_dtype_name(), None);
    }

    #[test]
    fn try_from_m_dtype_rejects_unsupported() {
        assert!(Dtype::try_from_m_dtype(max_sys::M_Dtype::M_UNKNOWN).is_none());
        assert_eq!(
            Dtype::try_from_m_dtype(max_sys::M_Dtype::M_BFLOAT16),
            Some(Dtype::Bfloat16)
        );
        assert_eq!(
            Dtype::try_from_m_dtype(max_sys::M_Dtype::M_FLOAT16),
            Some(Dtype::Float16)
        );
    }

    #[test]
    fn float16_is_a_kv_cache_format() {
        assert_eq!(
            Dtype::parse_kv_cache_format("float16"),
            Some(Dtype::Float16)
        );
        assert_eq!(Dtype::Float16.kv_cache_format_name(), Some("float16"));
        assert!(Dtype::Float16.is_kv_cache_supported());
        assert_eq!(Dtype::from_max_name("float16"), Some(Dtype::Float16));
    }
}

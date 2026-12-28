//===----------------------------------------------------------------------===//
// Copyright (c) 2026, Modular Inc. All rights reserved.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions:
// https://llvm.org/LICENSE.txt
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//===----------------------------------------------------------------------===//
//! Built-in Cascade Rust workers.
//!
//! Each module defines a `RustWorker` and self-registers via
//! `register_worker!`. Adding a worker is just adding a file here plus a
//! `pub(crate) mod` line to keep it linked (so `inventory` sees its
//! registration) -- nothing changes in the runtime or in Python.

use std::path::Path;

use formatspec::ConstraintPolicy;
use formatspec_serve::Artifact;
use tokenizer_models::cache::Config;
use tokenizer_models::dispatch::{for_model, BuildMode, FamilyTokenizer};

use crate::{CascadeValueType, Fields};

pub(crate) mod adder_worker;
#[cfg(feature = "mach")]
pub(crate) mod format_spec_parser;
#[cfg(feature = "mach")]
pub(crate) mod mach_worker;
pub(crate) mod stream_metadata;
pub(crate) mod tokenizer_worker;

/// `model`'s tokenizer as the pipeline artifact at `artifact` names it, built
/// as the orchestrator builds it, or by `model`'s name when there is no
/// artifact or it names none.
///
/// Universal reads the checkpoint files the artifact references from the Hugging
/// Face cache, downloading any it lacks, so a worker builds this in its
/// constructor, off the event loop.
pub(crate) fn artifact_tokenizer(
    model: &str,
    artifact: Option<&Path>,
    config: Config,
) -> Result<FamilyTokenizer, String> {
    let named = match artifact {
        Some(dir) => Artifact::open(dir)?.tokenizer()?,
        None => None,
    };
    match named {
        Some(tokenizer) => tokenizer.build(model, config),
        None => for_model(model, config, BuildMode::Auto),
    }
}

/// The server policy (`--tool-call-policy` or `--response-format-policy`)
/// `state` holds under `key`, or `None` when it names none.
pub(crate) fn constraint_policy(
    state: &Fields,
    key: &str,
) -> Result<Option<ConstraintPolicy>, String> {
    match state.get(key) {
        None | Some(CascadeValueType::None) => Ok(None),
        Some(CascadeValueType::Str(policy)) => policy
            .parse::<ConstraintPolicy>()
            .map(Some)
            .map_err(|error| error.to_string()),
        Some(other) => Err(format!("worker state's {key} must be a string, got {other:?}")),
    }
}

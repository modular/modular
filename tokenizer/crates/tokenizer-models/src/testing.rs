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
//! Seams for the tests of a family registered from a descriptor outside this
//! crate, which cannot reach crate-private code. Not an API: nothing outside a
//! test calls these.

use tokenizer_core::FamilySpec;

use crate::{
    cache::Config, template::TemplateEncoder, universal::Universal,
    whole_prompt::WholePromptEncoder,
};

/// The vendored copy of `spec`'s template `label`: a registered family's own,
/// else the file in [`TEMPLATES_DIR_ENV`](tokenizer_core::families::TEMPLATES_DIR_ENV)'s
/// directories whose bytes hash to it, which tests stage.
///
/// # Panics
///
/// When there is none.
#[must_use]
pub fn vendored_template(spec: &'static FamilySpec, label: &str) -> &'static str {
    let template = spec.template_spec(label);
    template
        .source
        .or_else(|| template.in_templates_dir())
        .unwrap_or_else(|| {
            panic!(
                "no vendored {label:?} template of {} in {}",
                spec.name,
                tokenizer_core::families::TEMPLATES_DIR_ENV
            )
        })
}

/// `spec`'s template encoder at the flavor labelled `label`, rendering its
/// [`vendored_template`].
///
/// # Panics
///
/// When it does not build.
#[must_use]
pub fn template_encoder(spec: &'static FamilySpec, label: &str, config: Config) -> TemplateEncoder {
    TemplateEncoder::for_flavor(spec, label, vendored_template(spec, label), config)
        .unwrap_or_else(|error| panic!("{error}"))
}

/// The chat template Universal would load for `model` from `cache`.
#[must_use]
pub fn cached_template(cache: &hf_hub::Cache, model: &str) -> Option<String> {
    crate::universal::cached_template(cache, model)
}

/// Universal over `template`, as a checkpoint shipping it is served.
#[must_use]
pub fn universal_from_template(model: &str, template: &str, config: Config) -> Universal {
    WholePromptEncoder::from_framing(
        crate::universal::UniversalFraming::from_templates(model, template, None),
        config,
    )
}

/// Where `theirs` renders a prompt differently from the template a registered
/// family's descriptor carries for `model`.
#[must_use]
pub fn template_divergence(spec: &'static FamilySpec, theirs: &str, model: &str) -> Option<String> {
    crate::template::template_divergence(spec, theirs, model)
}

/// Whether this build parses JSON integers past `u64` exactly.
#[must_use]
pub fn wide_ints_are_exact() -> bool {
    crate::template_json::wide_ints_are_exact()
}

/// Whether the encoder's decomposed render was checked against a full render
/// and kept: the state a warm template encoder serves from.
#[must_use]
pub fn decomposition_validated(encoder: &crate::template::TemplateEncoder) -> bool {
    encoder.framing.decomposition_validated()
}

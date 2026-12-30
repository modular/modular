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

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use super::{SchemaPlanCause, ValuePlan, resolve::Typing};

pub(super) const MAX_REFERENCE_DEPTH: usize = 32;
pub(super) const MAX_SCHEMA_NODES: usize = 2048;
pub(super) const MAX_SCHEMA_NESTING_DEPTH: usize = 64;

/// A schema node that narrows an arm, by its index in [`ResolverState`].
pub(super) type FragmentId = u32;

/// What a narrowing row refers to: a node of the document, or the members of
/// an arm's `exact` once two arms merge and the list no longer says whose
/// narrowing holds where.
pub(super) enum Fragment<'a> {
    Node(&'a Map<String, Value>),
    Members(Vec<Value>),
}

/// Bounds a resolver walk. The document's size is settled once, by the preflight
/// in [`ResolverState::new`]; what is left per step is nesting depth and `$ref`
/// cycles. A `$ref` target is planned once per typing and reused, so a target
/// many paths share, as in an `allOf` of two references to the level below at
/// every level, costs its walk once rather than once per path.
pub(super) struct ResolverState<'a> {
    active_references: HashSet<&'a str>,
    reference_depth: usize,
    nesting_depth: usize,
    targets: HashMap<(*const Value, Typing), ValuePlan>,
    fragments: Vec<Fragment<'a>>,
    node_ids: HashMap<*const Map<String, Value>, FragmentId>,
}

impl<'a> ResolverState<'a> {
    pub(super) fn new(schema: &Value) -> Result<Self, SchemaPlanCause> {
        let mut pending = vec![schema];
        let mut nodes = 0;
        while let Some(value) = pending.pop() {
            nodes += 1;
            if nodes > MAX_SCHEMA_NODES {
                return Err(SchemaPlanCause::TooLarge);
            }
            let child_count = match value {
                Value::Array(values) => values.len(),
                Value::Object(object) => object.len(),
                _ => 0,
            };
            let remaining = MAX_SCHEMA_NODES
                .checked_sub(nodes + pending.len())
                .ok_or(SchemaPlanCause::TooLarge)?;
            if child_count > remaining {
                return Err(SchemaPlanCause::TooLarge);
            }
            match value {
                Value::Array(values) => pending.extend(values),
                Value::Object(object) => pending.extend(object.values()),
                _ => {}
            }
        }
        Ok(Self {
            active_references: HashSet::new(),
            reference_depth: 0,
            nesting_depth: 0,
            targets: HashMap::new(),
            fragments: Vec::new(),
            node_ids: HashMap::new(),
        })
    }

    pub(super) fn with_nesting<T>(
        &mut self,
        resolve: impl FnOnce(&mut Self) -> Result<T, SchemaPlanCause>,
    ) -> Result<T, SchemaPlanCause> {
        if self.nesting_depth >= MAX_SCHEMA_NESTING_DEPTH {
            return Err(SchemaPlanCause::TooDeep);
        }
        self.nesting_depth += 1;
        let result = resolve(self);
        self.nesting_depth -= 1;
        result
    }

    pub(super) fn with_reference<T>(
        &mut self,
        reference: &'a str,
        resolve: impl FnOnce(&mut Self) -> Result<T, SchemaPlanCause>,
    ) -> Result<T, SchemaPlanCause> {
        if self.reference_depth >= MAX_REFERENCE_DEPTH || !self.active_references.insert(reference)
        {
            return Err(SchemaPlanCause::TooDeep);
        }
        self.reference_depth += 1;
        let result = resolve(self);
        self.reference_depth -= 1;
        self.active_references.remove(reference);
        result
    }

    /// The plan of a `$ref` target, from the cache or from `plan`. Only a plan
    /// that succeeded is kept, and one that did walked no cycle.
    pub(super) fn target_plan(
        &mut self,
        target: &'a Value,
        typing: Typing,
        plan: impl FnOnce(&mut Self) -> Result<ValuePlan, SchemaPlanCause>,
    ) -> Result<ValuePlan, SchemaPlanCause> {
        let key = (std::ptr::from_ref(target), typing);
        if let Some(planned) = self.targets.get(&key) {
            return Ok(planned.clone());
        }
        let planned = plan(self)?;
        self.targets.insert(key, planned.clone());
        Ok(planned)
    }

    /// One id per node however many paths reach it, so a row that meets the
    /// same `$ref` target twice holds it once.
    pub(super) fn node(&mut self, node: &'a Map<String, Value>) -> FragmentId {
        let fragments = &mut self.fragments;
        *self
            .node_ids
            .entry(std::ptr::from_ref(node))
            .or_insert_with(|| push(fragments, Fragment::Node(node)))
    }

    pub(super) fn members(&mut self, members: Vec<Value>) -> FragmentId {
        push(&mut self.fragments, Fragment::Members(members))
    }

    pub(super) fn fragment(&self, id: FragmentId) -> &Fragment<'a> {
        &self.fragments[id as usize]
    }
}

fn push<'a>(fragments: &mut Vec<Fragment<'a>>, fragment: Fragment<'a>) -> FragmentId {
    let id = FragmentId::try_from(fragments.len()).expect("the step budget bounds the fragments");
    fragments.push(fragment);
    id
}

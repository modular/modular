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
//! `python_repr` against CPython's own `repr`, over the whole codepoint space.
//!
//! A tool declaration spells a non-string enum member and a container constraint value
//! with `str()`, which for a container is `repr()`, so a schema can put any codepoint
//! through this path. Spelling one character differently from the reference changes the
//! prompt bytes and so the ids, and no golden covers a space this size.
//!
//! Every scalar value is compared, not a stride: the rule turns on the character's general
//! category, and a stride samples past whichever category block regressed.

use std::collections::HashSet;

use icu_properties::{CodePointMapData, props::GeneralCategory};
use serde_json::{Value, json};
use tokenizer_models::python::python_repr;
use tokenizer_testdata::{differential::Divergences, oracle::Oracle};

/// Scalar values: every codepoint but the surrogate block, which `char` cannot hold.
const SCALAR_VALUES: usize = 0x11_0000 - 0x800;

/// Values per request. Sized so neither direction's line outgrows a pipe buffer by much,
/// since the two sides strictly alternate.
const BATCH: usize = 4096;

/// One character from each class the rule separates: the C0 and C1 controls, DEL, the
/// non-ASCII separators (Zs, Zl, Zp), a format character (Cf), a private-use one (Co), a
/// noncharacter and an unassigned plane (Cn), the characters CPython names with a
/// backslash, and printable text at each escape width.
const SPECIMENS: &[char] = &[
    '\0',
    '\u{1}',
    '\u{1f}',
    ' ',
    '\t',
    '\n',
    '\r',
    '\\',
    '\'',
    '"',
    '\u{7f}',
    '\u{80}',
    '\u{9f}',
    '\u{a0}',
    '\u{ad}',
    '\u{200b}',
    '\u{2028}',
    '\u{2029}',
    '\u{3000}',
    '\u{e000}',
    '\u{feff}',
    '\u{fffe}',
    'é',
    '木',
    '\u{1f600}',
    '\u{e0001}',
    '\u{f0000}',
    '\u{10fffd}',
    '\u{10ffff}',
];

/// CPython's quote choice has four inputs (neither quote, either one, both), and the
/// quote it lands on then decides which characters need a backslash.
const CONTEXTS: &[&str] = &[
    "plain",
    "it's",
    "say \"hi\"",
    "both ' and \"",
    "'",
    "\"",
    "'\"",
    "",
];

/// The shapes a tool declaration reaches `repr` through: a container, whose elements
/// CPython spells with `repr` however deep they sit.
fn container_cases() -> Vec<Value> {
    vec![
        json!([["\u{1}"]]),
        json!(["\u{200b}", "plain"]),
        json!({"\u{0}": "\u{7f}"}),
        json!({"k": ["a\u{1}b", {"\u{2028}": null}]}),
        json!([true, false, null, 1, -2, 1.5, 1e16, 1e-7]),
        json!([]),
        json!({}),
        json!({"it's": "say \"hi\""}),
        json!([["nested", ["\u{10ffff}"]]]),
        json!({"café": "\u{ad}"}),
    ]
}

#[test]
fn python_repr_matches_cpython_over_every_scalar_value() {
    let mut oracle = Oracle::start_with("python_repr_oracle.py", &[])
        .expect("the repr oracle needs only a python3 on PATH");
    let unidata = oracle.ready()["unidata_version"]
        .as_str()
        .expect("the oracle reports its Unicode version")
        .to_string();
    let skew = version_skew(&mut oracle);
    let skewed = skew.len();
    eprintln!(
        "cpython-repr: reference interpreter is Unicode {unidata}; {skewed} codepoint(s) \
         assigned only in ours"
    );

    let mut sweep = Sweep::new(oracle, skew);
    for cp in 0..=0x10_FFFFu32 {
        if let Some(c) = char::from_u32(cp) {
            sweep.check(json!(c.to_string()));
        }
    }
    for c in SPECIMENS {
        for ctx in CONTEXTS {
            sweep.check(json!(format!("{ctx}{c}{ctx}")));
            sweep.check(json!(format!("{c}{ctx}{c}")));
        }
    }
    for ctx in CONTEXTS {
        sweep.check(json!(ctx));
    }
    for case in container_cases() {
        sweep.check(case);
    }

    let mixed = SPECIMENS.len() * CONTEXTS.len() * 2;
    let want = SCALAR_VALUES - skewed + mixed + CONTEXTS.len() + container_cases().len();
    sweep.finish(want);
}

/// Codepoints the reference interpreter has no assignment for and our Unicode table does.
///
/// `str.isprintable()` reads the interpreter's own table, so a character assigned after
/// its Unicode version reprs as an escape there and bare here. That is the interpreter's
/// age showing, not a divergence, and the caller holds those cases to the newer spelling
/// instead of dropping them.
///
/// Only that direction. A codepoint *our* table calls unassigned and CPython does not
/// means ours is the older one, which drops escapes the reference emits, so it fails.
fn version_skew(oracle: &mut Oracle) -> HashSet<u32> {
    let mut req = json!({"kind": "unassigned"});
    let resp = oracle.request(&mut req);
    let ranges = resp["ranges"]
        .as_array()
        .unwrap_or_else(|| panic!("oracle response carries no ranges: {resp}"))
        .clone();
    let mut cpython_unassigned = vec![false; 0x11_0000];
    for range in &ranges {
        let (lo, hi) = (range[0].as_u64().unwrap(), range[1].as_u64().unwrap());
        for cp in lo..=hi {
            cpython_unassigned[cp as usize] = true;
        }
    }
    // Unassigned is the majority of the space, so its size proves nothing; long-assigned
    // anchors are what catch ranges that arrived garbled and would excuse real characters.
    for c in ['a', 'é', '木', '\u{1f600}'] {
        assert!(
            !cpython_unassigned[c as usize],
            "the reference interpreter reports U+{:04X} as unassigned, so the ranges are wrong",
            c as u32
        );
    }

    let icu = CodePointMapData::<GeneralCategory>::new();
    let (mut skew, mut stale) = (HashSet::new(), Vec::new());
    for cp in 0..=0x10_FFFFu32 {
        let Some(c) = char::from_u32(cp) else {
            continue;
        };
        let ours = icu.get(c) == GeneralCategory::Unassigned;
        match (cpython_unassigned[cp as usize], ours) {
            (true, false) => {
                skew.insert(cp);
            }
            (false, true) => stale.push(cp),
            _ => {}
        }
    }
    assert!(
        stale.is_empty(),
        "our Unicode table is older than the reference interpreter's: {} codepoint(s) it has \
         assigned are unassigned here, starting at U+{:04X}. Bump `icu_properties`.",
        stale.len(),
        stale[0],
    );
    for c in SPECIMENS {
        assert!(
            !skew.contains(&(*c as u32)),
            "specimen U+{:04X} sits in the version skew, so the mixed cases built from it \
             would not be held to the reference",
            *c as u32
        );
    }
    skew
}

/// Batches values to the oracle and compares each answer against ours.
struct Sweep {
    oracle: Oracle,
    pending: Vec<Value>,
    div: Divergences,
    skew: HashSet<u32>,
    attributed: usize,
}

impl Sweep {
    fn new(oracle: Oracle, skew: HashSet<u32>) -> Self {
        Self {
            oracle,
            pending: Vec::with_capacity(BATCH),
            div: Divergences::new("cpython", "native").for_subject("cpython-repr"),
            skew,
            attributed: 0,
        }
    }

    fn check(&mut self, value: Value) {
        self.pending.push(value);
        if self.pending.len() == BATCH {
            self.flush();
        }
    }

    fn flush(&mut self) {
        if self.pending.is_empty() {
            return;
        }
        let mut req = json!({"kind": "repr", "values": self.pending});
        let resp = self.oracle.request(&mut req);
        let reprs = resp["reprs"]
            .as_array()
            .unwrap_or_else(|| panic!("oracle response carries no reprs: {resp}"));
        assert_eq!(
            reprs.len(),
            self.pending.len(),
            "the oracle answered {} of {} values",
            reprs.len(),
            self.pending.len()
        );
        for (value, want) in self.pending.iter().zip(reprs) {
            let want = want.as_str().expect("a repr is a string");
            let got = python_repr(value);
            if let Some(c) = lone_char(value).filter(|c| self.skew.contains(&(*c as u32))) {
                // The two legal readings of a codepoint only our table has assigned: bare
                // if we also find it printable, else the same escape the reference chose.
                assert!(
                    got == format!("'{c}'") || got == want,
                    "U+{:04X} is unassigned in the reference interpreter, so this spelling is \
                     neither its escape ({want}) nor the bare character: {got}",
                    c as u32
                );
                self.attributed += 1;
                continue;
            }
            // The case prints as the value's own JSON; a bare control character in the
            // failure line would be invisible.
            self.div
                .compare("repr", value.to_string().as_str(), &want, &got.as_str());
        }
        self.pending.clear();
    }

    fn finish(&mut self, want_checks: usize) {
        self.flush();
        assert_eq!(
            self.attributed,
            self.skew.len(),
            "the version-skew cases and the codepoints in the skew do not line up"
        );
        self.div.assert_none("cpython repr", want_checks);
    }
}

/// The one character of a single-character string.
fn lone_char(value: &Value) -> Option<char> {
    let mut chars = value.as_str()?.chars();
    let c = chars.next()?;
    chars.next().is_none().then_some(c)
}

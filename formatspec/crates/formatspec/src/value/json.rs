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

//! The `json` value surface: the args body is already JSON.

use serde_json::Value;

use super::{DecodedArgs, EMPTY_OBJECT};
use crate::partial_json::PartialJson;

/// Decode a JSON argument body: serde parse plus normalize, falling back to a
/// best-effort completion of a truncated one, which is then `partial`.
///
/// serde runs first and a complete body never reaches the fallback. That order is
/// the point: the partial parser reads numbers as `i64` and then `f64`, so a
/// complete body carrying an integer wider than `i64` would come back silently
/// rounded — `12345678901234567890` as `12345678901234567168`.
pub(crate) fn decode_json(body: &str) -> DecodedArgs {
    let t = body.trim();
    if t.is_empty() {
        return DecodedArgs {
            json: EMPTY_OBJECT.to_string(),
            partial: false,
        };
    }
    match serde_json::from_str::<Value>(t) {
        Ok(v) => DecodedArgs {
            json: serde_json::to_string(&v).unwrap_or_else(|_| t.to_string()),
            partial: false,
        },
        Err(_) => DecodedArgs {
            json: PartialJson::default()
                .parse_value(t, true)
                .map_or_else(|| t.to_string(), |(v, _)| v.to_string()),
            partial: true,
        },
    }
}

/// Decodes a `json_frame` body, `{"<name_key>":NAME,"<args_key>":ARGS}`, into
/// the function name and the normalized arguments. Returns `None` if no name is
/// available. Serde reads a complete object. A truncated object is completed
/// and marked `partial`. It names a call only if the name member closed before
/// the args member started. A cut inside the name string would otherwise
/// complete it to a name that the model did not write.
pub(crate) fn decode_json_frame(
    body: &str,
    name_key: &str,
    args_key: &str,
) -> Option<(String, DecodedArgs)> {
    let t = body.trim();
    let (frame, complete) = match serde_json::from_str::<Value>(t) {
        Ok(v) => (v, true),
        Err(_) => (PartialJson::default().parse_value(t, true)?.0, false),
    };
    let object = frame.as_object()?;
    let name = object.get(name_key)?.as_str().filter(|n| !n.is_empty())?;
    if !complete {
        let member = |key: &str| t.find(&serde_json::to_string(key).expect("a key serializes"));
        match (member(name_key), member(args_key)) {
            (Some(name_at), Some(args_at)) if name_at < args_at => {}
            _ => return None,
        }
    }
    // A cut immediately after the args key gives a null value. Report it as an
    // empty object, as the other layouts do.
    let json = match object.get(args_key) {
        Some(args) if complete || !args.is_null() => args.to_string(),
        _ => EMPTY_OBJECT.to_string(),
    };
    Some((
        name.to_string(),
        DecodedArgs {
            json,
            partial: !complete,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_decode_roundtrips_normalized() {
        let d = decode_json(r#"{"b":2,"a":1}"#);
        assert!(!d.partial);
        let v: Value = serde_json::from_str(&d.json).unwrap();
        assert_eq!(v["a"], serde_json::json!(1));
    }

    /// serde owns every complete body, so a value the partial parser would round
    /// through `f64` survives intact.
    #[test]
    fn an_integer_wider_than_i64_is_not_rounded() {
        let d = decode_json(r#"{"n":12345678901234567890}"#);
        assert!(!d.partial);
        assert_eq!(d.json, r#"{"n":12345678901234567890}"#);
    }

    #[test]
    fn surrogate_argument_escapes_match_the_parser_domain() {
        let pair = decode_json(r#"{"x":"\uD83D\uDE00"}"#);
        assert!(!pair.partial);
        assert_eq!(pair.json, r#"{"x":"😀"}"#);

        for escaped in [r#"\uD800"#, r#"\uDC00"#] {
            let input = format!(r#"{{"x":"{escaped}"}}"#);
            let decoded = decode_json(&input);
            assert!(decoded.partial, "unpaired surrogate was accepted: {input}");
            assert_eq!(decoded.json, r#"{"x":"�"}"#);
        }
    }

    #[test]
    fn a_frame_yields_its_name_and_args() {
        let (name, args) =
            decode_json_frame(r#"{"name":"f","args":{"b":2,"a":1}}"#, "name", "args").unwrap();
        assert_eq!(name, "f");
        assert!(!args.partial);
        assert_eq!(args.json, r#"{"b":2,"a":1}"#);
    }

    #[test]
    fn a_truncated_frame_names_a_call_only_once_its_args_began() {
        let (name, args) = decode_json_frame(r#"{"name":"f","args":{"a":"x"#, "name", "args")
            .expect("the name closed before the args began");
        assert_eq!(name, "f");
        assert!(args.partial);
        assert!(decode_json_frame(r#"{"name":"f"#, "name", "args").is_none());
        assert!(decode_json_frame(r#"{"name":"f","#, "name", "args").is_none());
    }

    #[test]
    fn a_frame_cut_right_after_the_args_key_has_empty_arguments() {
        for body in [r#"{"name":"f","args""#, r#"{"name":"f","args":"#] {
            let (name, args) = decode_json_frame(body, "name", "args").expect(body);
            assert_eq!(name, "f");
            assert!(args.partial, "{body}");
            assert_eq!(args.json, "{}", "{body}");
        }
    }

    /// Only an unconstrained model writes the arguments first. A cut inside
    /// the name must not name a call.
    #[test]
    fn a_frame_cut_inside_a_name_written_after_the_args_is_no_call() {
        assert!(decode_json_frame(r#"{"args":{},"name":"get_wea"#, "name", "args").is_none());
        let (name, _) = decode_json_frame(r#"{"args":{},"name":"get_weather"}"#, "name", "args")
            .expect("a closed frame names its call whatever the key order");
        assert_eq!(name, "get_weather");
    }

    #[test]
    fn a_frame_without_a_name_is_no_call() {
        assert!(decode_json_frame(r#"{"args":{"a":1}}"#, "name", "args").is_none());
        assert!(decode_json_frame("[1,2]", "name", "args").is_none());
    }

    #[test]
    fn empty_body_is_empty_object() {
        let d = decode_json("  ");
        assert!(!d.partial);
        assert_eq!(d.json, "{}");
    }

    #[test]
    fn unparseable_body_is_partial() {
        let d = decode_json(r#"{"a":1"#);
        assert!(d.partial);
    }
}

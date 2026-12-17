# encoder-request

The request front end of the multimodal encoder. It parses an OpenAI chat
completion and extracts the media it references, in prompt order — the input
side of the encode pipeline.

Pure and I/O-free. It answers *which* media appear and in what order; fetching
bytes for a `MediaSource::Url` (inline `data:` decode or an SSRF-safe `http(s)`
fetch) happens at the transport edge, not here.

## Modules

- [`openai`](src/openai.rs) — the routing-relevant slice of the OpenAI chat
  schema (`ChatCompletionRequest`, messages, string-or-parts content). Parses in
  one streaming pass and tolerates unknown fields and unknown part types.
- [`media`](src/media.rs) — the normalized media model (`Modality`,
  `MediaSource`, `MediaRef`) and `extract`, which pulls media refs in prompt
  order. Two orthogonal axes (modality × source) rather than a per-wire-field
  cross product, so a new modality is a match arm plus a registry entry.

## Testing

```sh
cargo test -p encoder-request
```

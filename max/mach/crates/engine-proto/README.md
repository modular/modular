# engine-proto

Prost-generated protobuf types and tonic-generated service traits for
the Mach Inference Engine gRPC API. Single source of truth — every
Rust consumer (`engine-server`, future clients) imports from here
rather than re-running codegen.

## Wire format

The proto sources live in [`proto/modular/mach/v1/`](proto/modular/mach/v1/):
`inference.proto` (the `InferenceEngine` service), `admin.proto`
(`EngineAdmin`) and `pipeline.proto` (`PipelineWorker`). They are the only copy
of the schema: they are published to the Buf Schema Registry as
`buf.build/modular/mach`, and non-Rust consumers fetch bindings from there.
See [engine-proto-bsr](../../docs/engine-proto-bsr.md) for the publishing flow,
labels, and the breaking-change gate.

The service and its request shape, abridged (the `.proto` carries the field
semantics):

```protobuf
service InferenceEngine {
  rpc Generate(GenerateRequest) returns (stream GenerateResponse);
  rpc GenerateImage(GenerateImageRequest) returns (stream GenerateImageResponse);
  rpc GetModelInfo(GetModelInfoRequest) returns (GetModelInfoResponse);
  rpc ResetPrefixCache(ResetPrefixCacheRequest) returns (ResetPrefixCacheResponse);
}

message GenerateRequest {
  repeated int64   token_ids         = 1;
  reserved 2;                              // legacy field; do not reuse
  int64            max_new_tokens    = 3;  // 0 = no explicit limit
  bool             ignore_eos        = 4;
  StructuredOutput structured_output = 5;  // FormatSpec wire frame
  optional float   temperature       = 6;  // 0 = greedy
  optional int64   top_k             = 7;
  optional float   top_p             = 8;
  optional uint64  seed              = 9;  // explicit 0 differs from absent
  repeated MediaItem media           = 10; // one per placeholder run
  bytes            dkv_cache_hint    = 11; // opaque to Mach; dKV owns it
}

message GenerateResponse {
  int64           token                = 1;  // not meaningful when done
  bool            done                 = 2;
  FinishReason    finish_reason        = 3;  // STOP | LENGTH (terminal only)
  optional uint32 cached_prompt_tokens = 4;  // prefix-cache hit (terminal)
}

message GenerateImageRequest {
  repeated int64  token_ids = 1;
  uint32          width     = 2;
  uint32          height    = 3;
  uint32          num_steps = 4;  // 0 = bundle default
  optional uint64 seed      = 5;  // absent = engine picks
  optional float  guidance  = 6;  // absent = bundle default
}

message GenerateImageResponse {
  oneof msg {
    ImageProgress  progress = 1;  // once per completed denoise step
    GeneratedImage image    = 2;  // terminal: raw RGB8 + dims + seed
  }
}
```

The abridgement stops at tag 11. Tags 12 to 17 (disaggregation, the
presence, frequency and repetition penalties, `score_labels`) are in the
`.proto`, which is the source of truth.

### Wire-tag contract

Tag 2 of `GenerateRequest` is reserved for wire compatibility with the
retired C++ prototype, which used it for a since-removed field. **Do not**
renumber existing fields or reuse a reserved tag. Add new fields with the
next free tag; a request that omits a new field is byte-identical on the wire
to one sent before the field existed, which is what lets the orchestrator and
the engine roll independently. CI's `buf breaking` check refuses a
wire-incompatible edit unless the PR carries `proto-breaking-ok`.

## Generated code

`build.rs` runs `buf generate` (configured by `buf.gen.yaml`) and the output
is committed under [`src/gen/`](src/gen/). Rust builds always compile the
committed files, never a fresh fetch from BSR.

- With `buf` on `PATH`, every `cargo build -p engine-proto` regenerates
  `src/gen/` from the `.proto`.
- Without `buf`, `build.rs` prints a cargo warning and compiles the committed
  files unchanged. A `.proto` edit made this way ships stale bindings; CI
  catches it by running `buf generate` and failing on any diff under
  `src/gen/`.
- `BUF_GEN_DISABLE=1` skips generation on purpose. CI uses it to prove the
  committed output builds on its own.

To change the schema: edit the `.proto`, run `buf generate` (or a build with
`buf` installed), and commit `src/gen/` alongside it. Never edit the
generated files by hand.

## Build / Test

```sh
cargo build -p engine-proto
cargo test  -p engine-proto
```

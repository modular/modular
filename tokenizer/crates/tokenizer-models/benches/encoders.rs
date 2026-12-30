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
use criterion::{Criterion, criterion_group, criterion_main};
use tokenizer_models::{
    ChatTokenizer,
    deepseek_v3::{self, DeepSeekV3},
    deepseek_v41::DeepSeekV41,
    kimi_k2::{self, KimiK2},
    kimi_k25::{self, KimiK25},
    raw::{RawContent, RawMessage},
};

fn k2_messages() -> Vec<kimi_k2::Message> {
    vec![
        kimi_k2::Message::new("system", "You are a helpful assistant."),
        kimi_k2::Message::new("user", "What is the capital of France?"),
        kimi_k2::Message::new("assistant", "The capital of France is Paris."),
        kimi_k2::Message::new("user", "What about Germany?"),
        kimi_k2::Message::new("assistant", "The capital of Germany is Berlin."),
    ]
}

fn k25_messages() -> Vec<kimi_k25::Message> {
    vec![
        kimi_k25::Message::new("system", "You are a helpful assistant."),
        kimi_k25::Message::new("user", "What is the capital of France?"),
        kimi_k25::Message {
            role: "assistant".into(),
            content: Some("The capital of France is Paris.".into()),
            reasoning_content: Some("The user asked about France's capital.".into()),
            ..Default::default()
        },
        kimi_k25::Message::new("user", "What about Germany?"),
    ]
}

fn ds_messages() -> Vec<deepseek_v3::Message> {
    vec![
        deepseek_v3::Message {
            role: "system".into(),
            content: Some("You are a helpful assistant.".into()),
            ..Default::default()
        },
        deepseek_v3::Message {
            role: "user".into(),
            content: Some("What is the capital of France?".into()),
            ..Default::default()
        },
        deepseek_v3::Message {
            role: "assistant".into(),
            content: Some("The capital of France is Paris.".into()),
            ..Default::default()
        },
        deepseek_v3::Message {
            role: "user".into(),
            content: Some("What about Germany?".into()),
            ..Default::default()
        },
        deepseek_v3::Message {
            role: "assistant".into(),
            content: Some("The capital of Germany is Berlin.".into()),
            ..Default::default()
        },
    ]
}

/// V4.1 takes the borrowed wire form, so it replays the V3 conversation through that.
fn raw_messages(messages: &[deepseek_v3::Message]) -> Vec<RawMessage<'_>> {
    messages
        .iter()
        .map(|m| RawMessage {
            role: &m.role,
            content: m.content.as_deref().map(RawContent::Text),
            name: None,
            reasoning_content: None,
            tool_call_id: None,
            tool_calls: vec![],
        })
        .collect()
}

fn bench_encoders(c: &mut Criterion) {
    let k2_msgs = k2_messages();
    c.bench_function("k2_cold", |b| {
        b.iter(|| {
            let mut enc = KimiK2::new();
            enc.encode_messages(&k2_msgs, None, true).unwrap()
        });
    });
    c.bench_function("k2_warm", |b| {
        let mut enc = KimiK2::new();
        enc.encode_messages(&k2_msgs, None, true).unwrap();
        b.iter(|| enc.encode_messages(&k2_msgs, None, true).unwrap());
    });

    let k25_msgs = k25_messages();
    c.bench_function("k25_cold", |b| {
        b.iter(|| {
            let mut enc = KimiK25::new();
            enc.encode_messages(&k25_msgs, None, true, true).unwrap()
        });
    });
    c.bench_function("k25_warm", |b| {
        let mut enc = KimiK25::new();
        enc.encode_messages(&k25_msgs, None, true, true).unwrap();
        b.iter(|| enc.encode_messages(&k25_msgs, None, true, true).unwrap());
    });

    let ds_msgs = ds_messages();
    c.bench_function("ds_cold", |b| {
        b.iter(|| {
            let mut enc = DeepSeekV3::new();
            enc.encode_messages(&ds_msgs, true).unwrap()
        });
    });
    c.bench_function("ds_warm", |b| {
        let mut enc = DeepSeekV3::new();
        enc.encode_messages(&ds_msgs, true).unwrap();
        b.iter(|| enc.encode_messages(&ds_msgs, true).unwrap());
    });

    let dsv41_msgs = raw_messages(&ds_msgs);
    c.bench_function("dsv41_cold", |b| {
        b.iter(|| {
            let mut enc = DeepSeekV41::new();
            enc.encode_chat(&dsv41_msgs, None, true, None)
                .unwrap()
                .len()
        });
    });
    c.bench_function("dsv41_warm", |b| {
        let mut enc = DeepSeekV41::new();
        enc.encode_chat(&dsv41_msgs, None, true, None).unwrap();
        b.iter(|| {
            enc.encode_chat(&dsv41_msgs, None, true, None)
                .unwrap()
                .len()
        });
    });
}

criterion_group!(benches, bench_encoders);
criterion_main!(benches);

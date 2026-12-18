# ===----------------------------------------------------------------------=== #
# Copyright (c) 2026, Modular Inc. All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions:
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ===----------------------------------------------------------------------=== #
"""The Rust ``RustTokenizer`` through the Cascade ``RustRuntime``, and which
models ``make_tokenizer_worker`` gives it."""

from __future__ import annotations

import asyncio
import hashlib
import json
import pickle
from collections.abc import AsyncIterator, Mapping
from pathlib import Path

import numpy as np
import pytest
import pytest_asyncio
from max._artifact.metadata import ARTIFACT_VERSION
from max.experimental.cascade import ChatMessage, Worker
from max.experimental.cascade.core import InvalidRequestError
from max.experimental.cascade.core.pipeline_method import (
    _pipeline_method_scope,
)
from max.experimental.cascade.interfaces.gen_ai import (
    GenAIChunk,
    GenAIImageChunk,
    GenAITextChunk,
    GenAITool,
    GenAIToolCall,
    RawTextChunk,
)
from max.experimental.cascade.rust_runtime import tokenizer as rust_tokenizer
from max.experimental.cascade.rust_runtime.adder import Adder
from max.experimental.cascade.rust_runtime.local_rust_runtime import (
    RustResultIter,
    RustRuntime,
)
from max.experimental.cascade.rust_runtime.tokenizer import RustTokenizer
from max.experimental.cascade.workers import max_tokenizer
from max.experimental.cascade.workers.max_tokenizer import (
    HFTokenizerOptions,
    MAXTokenizer,
    make_tokenizer_worker,
)
from max.pipelines.sampling import ToolCallPolicy

_LLAMA = "meta-llama/Llama-3.1-8B-Instruct"
_HELLO = [ChatMessage.text("user", "hello world")]


@pytest_asyncio.fixture
async def gemma(rust_runtime: RustRuntime) -> RustTokenizer:
    return await rust_runtime.deploy(RustTokenizer("gemma-4"))


def _artifact(root: Path, tokenizer: Mapping[str, object] | None) -> Path:
    """Writes a pipeline artifact holding *tokenizer* as its section, with its
    files listed by sha256 as ``max export`` lists them."""
    root.mkdir(parents=True)
    files = {
        "LICENSE": "MAX License",
        "tokenizer/chat_templates/default.jinja": "ARTIFACT {{ messages[0]['content'] }}",
    }
    sections = {} if tokenizer is None else {"tokenizer": tokenizer}
    files["artifact.json"] = json.dumps(sections)
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
    digests = {
        name: hashlib.sha256(text.encode()).hexdigest()
        for name, text in files.items()
    }
    metadata = {"artifact_version": ARTIFACT_VERSION, "files": digests}
    (root / "metadata.json").write_text(json.dumps(metadata))
    return root


_LLAMA_SECTION: Mapping[str, object] = {
    "family": "llama3",
    "flavor": "standard",
    "chat_templates": {
        "default": {"$file": "tokenizer/chat_templates/default.jinja"}
    },
}


def test_an_artifact_that_names_a_family_gets_the_rust_tokenizer(
    tmp_path: Path,
) -> None:
    named = _artifact(tmp_path / "a", _LLAMA_SECTION)
    worker = make_tokenizer_worker("org/other", artifact=named)
    assert isinstance(worker, RustTokenizer)
    assert worker.artifact == named
    for name, section in [
        ("b", None),
        ("c", {"family": None}),
        ("d", {"family": "universal"}),
    ]:
        unnamed = _artifact(tmp_path / name, section)
        assert (
            type(make_tokenizer_worker("org/other", artifact=unnamed))
            is MAXTokenizer
        )
    # An unnamed family is the model name's, as Llama's module-v3
    # architecture exports it.
    by_name = _artifact(tmp_path / "e", {"family": None})
    assert isinstance(
        make_tokenizer_worker(_LLAMA, artifact=by_name), RustTokenizer
    )
    # Without a section nothing pins the checkpoint's revision, so even a
    # fast-path name stays on Hugging Face.
    sectionless = _artifact(tmp_path / "f", None)
    assert type(make_tokenizer_worker(_LLAMA, artifact=sectionless)) is (
        MAXTokenizer
    )


def test_a_fast_path_model_without_an_artifact_uses_hugging_face() -> None:
    """Only an artifact carries what a family's tokenizer needs, so a model
    served without one never gets the Rust tokenizer, whatever its name."""
    assert type(make_tokenizer_worker(_LLAMA)) is MAXTokenizer
    assert not rust_tokenizer.serves(_LLAMA)


def test_a_build_without_the_rust_runtime_uses_hugging_face(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(max_tokenizer, "_rust_tokenizer_module", lambda: None)
    named = _artifact(tmp_path / "a", _LLAMA_SECTION)
    assert type(make_tokenizer_worker(_LLAMA, artifact=named)) is MAXTokenizer


def test_a_custom_chat_template_keeps_hugging_face(tmp_path: Path) -> None:
    # Only the Hugging Face tokenizer applies a --chat-template.
    worker = make_tokenizer_worker(
        _LLAMA,
        artifact=_artifact(tmp_path / "a", _LLAMA_SECTION),
        hf=HFTokenizerOptions(chat_template="{{ messages }}"),
    )
    assert type(worker) is MAXTokenizer


def test_an_explicit_tokenizer_impl_wins() -> None:
    worker = make_tokenizer_worker(
        _LLAMA, "max.experimental.cascade.workers.max_tokenizer:MAXTokenizer"
    )
    assert type(worker) is MAXTokenizer


def test_the_rust_tokenizer_pickles_its_constructor_state(
    tmp_path: Path,
) -> None:
    policy = ToolCallPolicy.FORCE_STRICT_FALSE
    worker = RustTokenizer(_LLAMA, policy, tmp_path)
    assert worker.deploy_hints == ["rust"]
    assert worker.__getstate__() == {
        "model": _LLAMA,
        "artifact_path": str(tmp_path),
        "tool_call_policy": "force_strict_false",
    }
    rebuilt = pickle.loads(pickle.dumps(worker))
    assert (rebuilt.model_path, rebuilt.tool_call_policy, rebuilt.artifact) == (
        _LLAMA,
        policy,
        tmp_path,
    )
    assert RustTokenizer("gemma-4").__getstate__()["artifact_path"] is None


@pytest.mark.asyncio
async def test_encode_returns_int32_ids_of_the_chat_template(
    gemma: RustTokenizer,
) -> None:
    async with _pipeline_method_scope():
        chat = await (await gemma.encode(_HELLO, None))
        plain = await (await gemma.encode_prompt("hello world"))
        text = await (await gemma.decode(chat, False))
    assert isinstance(chat, np.ndarray) and chat.dtype == np.int32
    assert plain.tolist() == [23391, 1902]
    assert "hello world" in text and text != "hello world"


@pytest.mark.asyncio
async def test_a_prompt_gets_the_bos_its_checkpoint_adds(
    rust_runtime: RustRuntime,
) -> None:
    llama = await rust_runtime.deploy(RustTokenizer(_LLAMA))
    async with _pipeline_method_scope():
        ids = await (await llama.encode_prompt("hello world"))
    assert ids.tolist() == [128000, 15339, 1917]


@pytest.mark.asyncio
async def test_a_kwarg_the_server_sets_is_refused(gemma: RustTokenizer) -> None:
    async with _pipeline_method_scope():
        with pytest.raises(
            InvalidRequestError, match="cannot set 'tools'"
        ) as e:
            await (await gemma.encode(_HELLO, {"tools": []}))
    assert e.value.param == "chat_template_kwargs"


@pytest.mark.asyncio
async def test_a_tool_history_and_tool_menu_render(
    rust_runtime: RustRuntime,
) -> None:
    # Llama 3 writes each tool with `tojson`, so the schema's key order shows.
    llama = await rust_runtime.deploy(RustTokenizer(_LLAMA))
    call = GenAIToolCall(id="call_0", name="lookup", arguments='{"q": 1}')
    history = [
        ChatMessage.text("user", "find it"),
        ChatMessage(role="assistant", content=[call]),
        ChatMessage(
            role="tool",
            content=[GenAITextChunk(text="found")],
            tool_call_id="call_0",
        ),
    ]

    def tool(order: list[str]) -> GenAITool:
        properties = {name: {"type": "string"} for name in order}
        return GenAITool(
            name="lookup",
            parameters={"type": "object", "properties": properties},
        )

    async with _pipeline_method_scope():
        plain = await (await llama.encode(history, None))
        first = await (
            await llama.encode_with_tools(history, [tool(["a", "b"])], None)
        )
        again = await (
            await llama.encode_with_tools(history, [tool(["a", "b"])], None)
        )
        swapped = await (
            await llama.encode_with_tools(history, [tool(["b", "a"])], None)
        )
        rendered = await (await llama.decode(first, False))
    assert '"q": 1' in rendered and "found" in rendered
    assert len(first) > len(plain)
    # The schema keeps the request's key order, so the prompt is stable and
    # follows it.
    assert first.tolist() == again.tolist()
    assert first.tolist() != swapped.tolist()


@pytest.mark.asyncio
async def test_an_artifact_names_the_tokenizer_and_its_template(
    rust_runtime: RustRuntime, tmp_path: Path
) -> None:
    artifact = _artifact(tmp_path / "model.m", _LLAMA_SECTION)
    tokenizer = await rust_runtime.deploy(
        RustTokenizer("org/other", None, artifact)
    )
    async with _pipeline_method_scope():
        ids = await (
            await tokenizer.encode([ChatMessage.text("user", "hi")], None)
        )
        text = await (await tokenizer.decode(ids, True))
    assert text == "ARTIFACT hi"


async def _one_per_chunk(ids: list[int]) -> AsyncIterator[np.ndarray]:
    """Yields each token id as its own int32 chunk, as a decode step does."""
    for token in ids:
        yield np.asarray([token], dtype=np.int32)


@pytest.mark.asyncio
async def test_decode_stream_counts_every_token(gemma: RustTokenizer) -> None:
    source = "日本語 🚀 café"
    async with _pipeline_method_scope():
        ids = (await (await gemma.encode_prompt(source))).tolist()
        stream = await gemma.decode_stream(_one_per_chunk(ids), None)
        pieces = [p async for p in stream if isinstance(p, RawTextChunk)]
    assert "".join(piece.text for piece in pieces) == source
    # Usage and the rate metrics are only right if the counts sum exactly.
    assert sum(piece.num_tokens for piece in pieces) == len(ids)


@pytest.mark.asyncio
async def test_a_rust_token_stream_reaches_decode_stream_as_a_handle(
    rust_runtime: RustRuntime,
) -> None:
    """A model worker's stream on the Rust runtime, as Mach's decode is,
    reaches ``decode_stream`` with no Python task between them.

    ``Adder.count`` stands in for Mach, which needs an engine.
    """
    tokenizer = await rust_runtime.deploy(RustTokenizer("gemma-4"))
    model = await rust_runtime.deploy(Adder())
    async with _pipeline_method_scope():
        tokens = await model.count(4)
        assert isinstance(tokens, RustResultIter)
        tasks_before = asyncio.all_tasks()
        text = await tokenizer.decode_stream(tokens, [])
        assert asyncio.all_tasks() == tasks_before
        pieces = [p async for p in text if isinstance(p, RawTextChunk)]
    assert sum(piece.num_tokens for piece in pieces) == 4


@pytest.mark.asyncio
async def test_ctor_error_fails_deploy_and_registers_no_worker(
    rust_runtime: RustRuntime,
) -> None:
    """A failing Rust constructor fails the deploy, and leaves no worker
    behind to call."""
    modelless = type(
        "RustTokenizer",
        (RustTokenizer,),
        {"__getstate__": lambda self: {}},
    )
    with pytest.raises(RuntimeError, match="`model` string"):
        await rust_runtime.deploy(modelless("gemma-4"))
    with pytest.raises(KeyError, match="unknown worker id"):
        async with rust_runtime.call_method(
            "RustTokenizer-0", "encode_prompt", ["hi"], {}
        ):
            pass


@pytest.mark.asyncio
async def test_a_pending_python_arg_is_converted(
    rust_runtime: RustRuntime,
) -> None:
    """A pending arg that resolves to pydantic models is dumped like a
    direct one."""
    worker_id = await rust_runtime.deploy_worker(RustTokenizer("gemma-4"))
    messages: asyncio.Future[list[ChatMessage]] = (
        asyncio.get_running_loop().create_future()
    )
    async with rust_runtime.call_method(
        worker_id, "encode", [messages, None], {}
    ) as resid:
        messages.set_result([ChatMessage.text("user", "hello world")])
        token_ids = await rust_runtime.get_result(resid)
    assert isinstance(token_ids, np.ndarray) and len(token_ids)


@pytest.mark.asyncio
async def test_decode_stream_requires_an_input_stream(
    rust_runtime: RustRuntime,
) -> None:
    worker_id = await rust_runtime.deploy_worker(RustTokenizer("gemma-4"))
    with pytest.raises(TypeError, match="requires a ResultIter argument"):
        async with rust_runtime.call_method(
            worker_id, "decode_stream", [None, None], {}
        ):
            pass


@pytest.mark.asyncio
async def test_deploy_rejects_non_dict_state(rust_runtime: RustRuntime) -> None:
    tupled = type(
        "RustTokenizer",
        (RustTokenizer,),
        {"__getstate__": lambda self: ("gemma-4",)},
    )
    with pytest.raises(TypeError, match="state must be a dict"):
        await rust_runtime.deploy(tupled("gemma-4"))


@pytest.mark.asyncio
async def test_deploy_requires_user_defined_getstate(
    rust_runtime: RustRuntime,
) -> None:
    """The default __getstate__ (every instance attribute) is not accepted."""
    bare = type("RustTokenizer", (Worker,), {})
    with pytest.raises(TypeError, match="must define __getstate__"):
        await rust_runtime.deploy(bare())


def test_serves_reads_only_the_artifact_section(tmp_path: Path) -> None:
    named = _artifact(tmp_path / "a", _LLAMA_SECTION)
    assert rust_tokenizer.serves("org/other", named)
    assert not rust_tokenizer.serves("org/other")


# Each family's image placeholder id.
_DSV41 = "deepseek-ai/DeepSeek-V4.1-Flash-1017"
_DSV41_IMAGE_ID = 129264
_GEMMA4 = "google/gemma-4-31B-it"
_GEMMA4_IMAGE_ID = 258880


def _image() -> GenAIImageChunk:
    return GenAIImageChunk(data=b"png")


async def _ids(
    rust_runtime: RustRuntime, model: str, messages: list[ChatMessage]
) -> list[int]:
    tokenizer = await rust_runtime.deploy(RustTokenizer(model))
    async with _pipeline_method_scope():
        ids = await (await tokenizer.encode(messages, None))
    return ids.tolist()


@pytest.mark.asyncio
async def test_each_image_renders_one_placeholder(
    rust_runtime: RustRuntime,
) -> None:
    messages = [
        ChatMessage(
            role="user",
            content=[_image(), GenAITextChunk(text="and"), _image()],
        ),
        ChatMessage(role="user", content=[_image()]),
    ]
    ids = await _ids(rust_runtime, _DSV41, messages)
    assert ids.count(_DSV41_IMAGE_ID) == 3


@pytest.mark.asyncio
async def test_gemma4_renders_one_placeholder_per_image_in_order(
    rust_runtime: RustRuntime,
) -> None:
    content: list[GenAIChunk] = [
        GenAITextChunk(text="first"),
        _image(),
        GenAITextChunk(text="second"),
        _image(),
    ]
    tokenizer = await rust_runtime.deploy(RustTokenizer(_GEMMA4))
    async with _pipeline_method_scope():
        ids = await (
            await tokenizer.encode(
                [ChatMessage(role="user", content=content)], None
            )
        )
        at = [i for i, token in enumerate(ids) if token == _GEMMA4_IMAGE_ID]
        assert len(at) == 2
        before = await (await tokenizer.decode(ids[: at[0]], False))
        between = await (await tokenizer.decode(ids[at[0] + 1 : at[1]], False))
        text_only = await (
            await tokenizer.encode([ChatMessage.text("user", "hi")], None)
        )
    assert before.endswith("first")
    assert between == "second"
    assert _GEMMA4_IMAGE_ID not in text_only.tolist()


@pytest.mark.asyncio
async def test_an_image_in_a_tool_message_is_refused(
    rust_runtime: RustRuntime,
) -> None:
    tool = ChatMessage(role="tool", content=[_image()], tool_call_id="c")
    with pytest.raises(InvalidRequestError, match="tool messages"):
        await _ids(rust_runtime, _GEMMA4, [tool])


_LFM3 = "LiquidAI/LFM3-1.7B"
_NEMOTRON = "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16"
_UNIVERSAL_SECTION: Mapping[str, object] = {
    "family": "universal",
    "chat_templates": _LLAMA_SECTION["chat_templates"],
}


def test_a_verified_universal_checkpoint_gets_the_rust_tokenizer(
    tmp_path: Path,
) -> None:
    """LFM3's Universal tokenizer matches Hugging Face's, so it takes the
    Rust tokenizer from an artifact, whose files pin the served revision;
    without one, and for Universal models off the list, Hugging Face
    keeps it."""
    universal = _artifact(tmp_path / "a", _UNIVERSAL_SECTION)
    assert isinstance(
        make_tokenizer_worker(_LFM3, artifact=universal), RustTokenizer
    )
    unnamed = _artifact(tmp_path / "b", {"family": None})
    assert isinstance(
        make_tokenizer_worker(_LFM3, artifact=unnamed), RustTokenizer
    )
    assert type(make_tokenizer_worker(_LFM3)) is MAXTokenizer
    assert type(make_tokenizer_worker(_NEMOTRON, artifact=universal)) is (
        MAXTokenizer
    )
    assert type(
        make_tokenizer_worker("HuggingFaceTB/SmolLM2-135M-Instruct")
    ) is (MAXTokenizer)


@pytest.mark.asyncio
async def test_lfm3_builds_universal_from_its_artifact(
    rust_runtime: RustRuntime, tmp_path: Path
) -> None:
    """An artifact naming the universal family builds from the checkpoint
    files it references, with the artifact's chat template."""
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "tokenizer.json").write_text(
        json.dumps(
            {
                "model": {
                    "type": "WordLevel",
                    "vocab": {"[UNK]": 0, "ARTIFACT": 1, "hi": 2},
                    "unk_token": "[UNK]",
                },
                "pre_tokenizer": {"type": "Whitespace"},
            }
        )
    )
    (checkpoint / "tokenizer_config.json").write_text("{}")
    files = {
        name: {
            "$hf": {
                "repo_id": str(checkpoint),
                "revision": "main",
                "path": name,
            }
        }
        for name in ("tokenizer.json", "tokenizer_config.json")
    }
    artifact = _artifact(
        tmp_path / "model.m", {**_UNIVERSAL_SECTION, "files": files}
    )
    tokenizer = await rust_runtime.deploy(RustTokenizer(_LFM3, None, artifact))
    async with _pipeline_method_scope():
        ids = await (
            await tokenizer.encode([ChatMessage.text("user", "hi")], None)
        )
    assert ids.tolist() == [1, 2]

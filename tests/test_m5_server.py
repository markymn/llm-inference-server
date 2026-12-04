"""M5: the official openai client works against our server, streaming included."""

import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

from minillm.engine import Engine
from minillm.generate import greedy_generate
from minillm.server.api import create_app
from minillm.server.async_engine import AsyncEngine

pytestmark = pytest.mark.model

openai = pytest.importorskip("openai")
uvicorn = pytest.importorskip("uvicorn")


@pytest.fixture(scope="module")
def server(our_model, tokenizer):
    engine = Engine(our_model, num_blocks=256, block_size=16)
    app = create_app(AsyncEngine(engine), tokenizer, "qwen")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    deadline = time.time() + 30
    while not srv.started:
        assert time.time() < deadline, "server did not start"
        time.sleep(0.05)
    yield engine, openai.OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="unused")
    srv.should_exit = True
    thread.join(timeout=10)


def expected_text(our_model, tokenizer, prompt_ids, max_tokens):
    ids = greedy_generate(our_model, prompt_ids, max_tokens, our_model.cfg.eos_token_ids)
    return tokenizer.decode(ids, skip_special_tokens=True)


def test_completion_matches_engine_greedy(server, our_model, tokenizer):
    _, client = server
    prompt = "The three laws of thermodynamics are"
    r = client.completions.create(model="qwen", prompt=prompt, max_tokens=20, temperature=0)
    want = expected_text(our_model, tokenizer, tokenizer.encode(prompt), 20)
    assert r.choices[0].text == want
    assert r.choices[0].finish_reason == "length"
    assert r.usage.completion_tokens == 20
    assert r.usage.prompt_tokens == len(tokenizer.encode(prompt))


def test_streaming_completion_equals_non_streaming(server):
    _, client = server
    kw = {"model": "qwen", "prompt": "def quicksort(arr):", "max_tokens": 24, "temperature": 0}
    full = client.completions.create(**kw).choices[0].text
    chunks = list(client.completions.create(stream=True, **kw))
    assert len(chunks) > 3
    assert "".join(c.choices[0].text for c in chunks) == full
    assert chunks[-1].choices[0].finish_reason == "length"


def test_chat_stream_and_non_stream(server, our_model, tokenizer):
    _, client = server
    msgs = [{"role": "user", "content": "Name two colors."}]
    r = client.chat.completions.create(model="qwen", messages=msgs, max_tokens=30, temperature=0)
    text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    want = expected_text(our_model, tokenizer, tokenizer.encode(text), 30)
    assert r.choices[0].message.role == "assistant"
    assert r.choices[0].message.content == want

    chunks = list(
        client.chat.completions.create(
            model="qwen", messages=msgs, max_tokens=30, temperature=0, stream=True
        )
    )
    assert chunks[0].choices[0].delta.role == "assistant"
    assert "".join(c.choices[0].delta.content or "" for c in chunks) == want
    assert chunks[-1].choices[0].finish_reason == r.choices[0].finish_reason


def test_stop_string(server):
    _, client = server
    kw = {"model": "qwen", "prompt": "1, 2, 3, 4,", "max_tokens": 30, "temperature": 0}
    full = client.completions.create(**kw).choices[0].text
    assert " 7" in full, full
    r = client.completions.create(stop=[" 7"], **kw)
    assert r.choices[0].text == full[: full.index(" 7")]
    assert r.choices[0].finish_reason == "stop"
    streamed = list(client.completions.create(stop=" 7", stream=True, **kw))
    assert "".join(c.choices[0].text for c in streamed) == r.choices[0].text


def test_concurrent_requests_are_batched_and_correct(server, our_model, tokenizer):
    engine, client = server
    prompts = [f"Fact number {i} about the ocean:" for i in range(8)]
    steps_before = engine.stats.steps

    def call(p):
        return client.completions.create(model="qwen", prompt=p, max_tokens=12, temperature=0)

    with ThreadPoolExecutor(8) as ex:
        results = list(ex.map(call, prompts))
    for p, r in zip(prompts, results, strict=True):
        assert r.choices[0].text == expected_text(our_model, tokenizer, tokenizer.encode(p), 12)
    # 8 x 12 tokens one-at-a-time would need >= 96 steps; batching needs far fewer.
    assert engine.stats.steps - steps_before < 96


def test_client_disconnect_aborts_and_frees_blocks(server):
    engine, client = server
    stream = client.completions.create(
        model="qwen", prompt="Write a long story:", max_tokens=500, temperature=0, stream=True
    )
    next(iter(stream))
    stream.close()
    deadline = time.time() + 20
    while engine.blocks.num_free != engine.blocks.num_blocks:
        assert time.time() < deadline, "aborted request kept its KV blocks"
        time.sleep(0.05)
    assert not engine.has_work()


def test_bad_request(server):
    _, client = server
    with pytest.raises(openai.BadRequestError):
        client.completions.create(model="qwen", prompt="hi", n=2)

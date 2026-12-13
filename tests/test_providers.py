"""Provider contracts, with local doubles at the optional SDK boundaries."""
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from c2k.cluster.embed import Embedder, HashingEmbedder, SentenceTransformerEmbedder
from c2k.extract.llm import AnthropicLLM, LLMProvider, MockLLM, extract_json
from c2k.extract.prompts import load_prompt


def test_explicit_provider_subclasses_require_all_methods():
    class IncompleteLLM(LLMProvider):
        name = "incomplete"

    class IncompleteEmbedder(Embedder):
        name = "incomplete"

    with pytest.raises(TypeError, match="complete_json"):
        IncompleteLLM()
    with pytest.raises(TypeError, match="embed"):
        IncompleteEmbedder()


def test_anthropic_joins_text_blocks_ignoring_nontext_and_parses_json(monkeypatch):
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=constructor))
    request = constructor.return_value.messages.create
    request.return_value = SimpleNamespace(content=[
        SimpleNamespace(text='```\n{"answer": '), SimpleNamespace(type="tool_use"),
        SimpleNamespace(text='"YES"}\n```'),
    ])
    provider = AnthropicLLM("local-fixture", api_key="dummy", temperature=0.2)
    assert provider.complete_json("judge", "pair", max_tokens=42) == {"answer": "YES"}
    constructor.assert_called_once_with(api_key="dummy")
    request.assert_called_once_with(model="local-fixture", temperature=0.2, max_tokens=42,
                                    system="judge", messages=[{"role": "user", "content": "pair"}])


def test_transformer_adapter_preserves_order_and_requests_normalized_vectors(monkeypatch):
    constructor = Mock()
    monkeypatch.setitem(sys.modules, "sentence_transformers", SimpleNamespace(SentenceTransformer=constructor))
    encode = constructor.return_value.encode
    encode.return_value = [(0, 1), (0.6, -0.8)]
    embedder = SentenceTransformerEmbedder("local-fixture")
    vectors = embedder.embed(("помощь", "help"))
    constructor.assert_called_once_with("local-fixture")
    encode.assert_called_once_with(["помощь", "help"], normalize_embeddings=True)
    assert vectors == [[0.0, 1.0], [0.6, -0.8]]
    assert all(isinstance(v, float) for row in vectors for v in row)


def test_short_tokens_keep_word_feature_even_without_ngrams():
    first, second, blank = HashingEmbedder(ngram=5).embed(["I", "i <email>", "<email>"])
    assert first == second
    assert sum(x * x for x in first) == 1
    assert not any(blank)


def test_non_json_reply_surfaces_decode_error():
    with pytest.raises(json.JSONDecodeError):
        extract_json("Sorry, I could not extract a case.")


def test_missing_prompt_dispatches_by_name_and_unknown_task_fails():
    llm = MockLLM()
    prompt = load_prompt("custom_task")
    with pytest.raises(KeyError, match="custom_task"):
        llm.complete_json(prompt, "принтер")
    llm.register("custom_task", lambda p: {"question": p["text"]})
    assert json.loads(llm.complete(prompt, "принтер")) == {"question": "принтер"}


@pytest.mark.parametrize(("hits", "citations", "reason"), [
    ([{"case_id": "weak", "cosine": 0.4, "solution": "Reset the device."}], [], "confirmed past resolution"),
    ([{"case_id": "pending", "cosine": 0.9, "status": "unresolved", "solution": "Wait."}],
     ["pending"], "no confirmed resolution yet"),
    ([{"case_id": "access", "cosine": 0.9, "solution": "Check your plan.", "escalation_flag": True}],
     ["access"], "confirmation or action by a staff member"),
])
def test_offline_answer_role_escalates_weak_pending_and_sensitive_hits(hits, citations, reason):
    response = MockLLM().complete_json(load_prompt("answer"), json.dumps({"hits": hits, "lang": "en"}))
    assert response["escalate"] is True
    assert response["based_on"] == citations
    assert reason in response["answer"]

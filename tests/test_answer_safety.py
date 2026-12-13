"""A model response must be grounded in the cases shown to it."""
import pytest

from c2k.extract.llm import MockLLM
from c2k.pipeline import run_pipeline
from c2k.retrieve.answer import answer_question
from conftest import msg

QUERY = "Can I get a guest pass for a dog?"


@pytest.fixture
def guest_index():
    messages = [msg("c", 1, 0, "u", QUERY),
                msg("c", 2, 5, "a", "Register the dog at reception."),
                msg("d", 3, 0, "v", "The air conditioning is freezing, can you help?")]
    index = run_pipeline(messages).index
    by_topic = {case.topic: case for case in index.cases.values()}
    guest = by_topic["guest_pass"]
    pending = by_topic["ac_temperature"]
    guest.related_case_ids = [pending.case_id]
    assert pending.status == "unresolved"
    return index


def test_pet_specific_solution_supports_pet_query(guest_index):
    answer = answer_question(QUERY, guest_index, MockLLM(), topk=1)
    assert not answer.escalate and "Register the dog" in answer.text
    assert answer.based_on == [answer.hits[0].case_id]
    assert answer.evidence[0]["evidence_msg_ids"] == [1, 2]


@pytest.mark.parametrize("problem", ["non_object", "empty_answer", "unknown_citation", "unresolved_context"])
def test_unsafe_model_reply_hands_off_without_partial_evidence(guest_index, problem):
    def reply(payload):
        top = payload["hits"][0]["case_id"]
        context = payload["context"][0]["case_id"]
        if problem == "non_object":
            return ["unchecked"]
        if problem == "empty_answer":
            return {"answer": " ", "based_on": [top], "escalate": False}
        extra = "unseen" if problem == "unknown_citation" else context
        return {"answer": "unchecked", "based_on": [top, extra], "escalate": False}

    model = MockLLM()
    model.register("answer", reply)
    answer = answer_question(QUERY, guest_index, model, topk=1)
    assert len(model.calls) == 1
    assert answer.escalate and not answer.evidence and not answer.based_on
    assert "human agent" in answer.text and "unchecked" not in answer.text

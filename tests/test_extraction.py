"""Disagreement, missing evidence and validation at the model boundaries."""
import json

import pytest

from c2k.extract.llm import MockLLM
from c2k.extract.prompts import load_prompt
from c2k.extract.stages import run_needs_help
from c2k.normalize.threads import build_threads
from c2k.pipeline import run_pipeline
from conftest import msg


def test_offline_roles_decline_greetings_and_agent_initiated_threads():
    model = MockLLM()
    payload = {"thread_id": "c:1", "messages": [msg("c", 1, 0, "u", "hello").to_dict()]}
    verdict = model.complete_json(load_prompt("worker_needs_help"), json.dumps(payload))
    assert not verdict["needs_help"] and verdict["reason"] == "GREETING_AND_ACK_TRASH"
    result = model.complete_json(load_prompt("worker_extract"), json.dumps(payload))
    assert result == {"cases": [], "drop_reason": "NO_REQUESTER_QUESTION"}
    payload["messages"] = [msg("c", 2, 1, "a", "Update your profile.").to_dict(),
                           msg("c", 3, 2, "u", "I already updated it.").to_dict()]
    verdict = model.complete_json(load_prompt("worker_needs_help"), json.dumps(payload))
    assert not verdict["needs_help"] and verdict["reason"] == "AGENT_INITIATED_NO_REQUESTER_ASK"


def test_thin_anchor_logs_low_confidence_verdict():
    question = msg("c", 1, 0, "u", "printer")
    drops = []
    verdict, = run_needs_help(build_threads([question]), {1: question}, MockLLM(), drops)
    assert verdict.to_dict()["confidence"] == "low"
    assert not verdict.needs_help and drops[0].reason == verdict.reason == "TOO_THIN"


@pytest.mark.parametrize(("task", "reply", "reason"), [
    ("needs_help", {"needs_help": True, "first_help_msg_id": 99}, "INVALID_ANCHOR_MSG_ID"),
    ("extract", {"cases": [], "drop_reason": "NOT_A_REQUEST"}, "NOT_A_REQUEST"),
    ("extract", {"cases": [{"case": "Missing topic"}]}, "TOPIC_MISSING"),
])
def test_model_disagreement_is_audited_and_never_indexed(task, reply, reason):
    model = MockLLM()
    model.register(task, lambda payload: reply)
    result = run_pipeline([msg("c", 1, 0, "u", "Can I get a locker?")], llm=model)
    assert not result.raw_cases and not result.index.cases
    drop, = result.drops
    assert (drop.stage, drop.key, drop.reason) == ("worker_" + task, "c:1", reason)
    assert model.calls[-1][0] == task
    if reason == "NOT_A_REQUEST":
        assert drop.detail == "prequalifier_disagreement=true"


@pytest.mark.parametrize(("contact", "kind"), [("a@example.invalid", "email"), ("+1 555 010 2233", "phone")])
def test_merge_cannot_reintroduce_personal_data(contact, kind):
    model = MockLLM()
    model.register("merge", lambda payload: {"solution": f"Contact {contact} to reconnect."})
    messages = [msg("c", 1, 0, "u", "Why does the wifi keep dropping?"),
                msg("c", 2, 5, "a", "Forget the network and reconnect."),
                msg("d", 3, 0, "v", "Why does the wifi keep dropping?"),
                msg("d", 4, 5, "a", "Try the other network.")]
    result = run_pipeline(messages, llm=model)
    assert len(result.filtered_raw) == 2
    assert not result.canonical and not result.index.cases and not result.graph["nodes"]
    drop, = result.drops
    case, verdict = result.rule_drops[0]
    assert drop.stage == "post_filter_canonical"
    assert drop.key == case["case_id"]
    assert drop.reason == verdict.failed_rule == "reject_pii_leak"
    assert kind in drop.detail and contact not in drop.detail

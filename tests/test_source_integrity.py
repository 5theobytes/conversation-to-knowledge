from dataclasses import replace

import pytest

from c2k.extract.llm import MockLLM
from c2k.extract.anonymize import has_raw_volatile, scrub
from c2k.ingest.loader import load_messages
from c2k.pipeline import PipelineConfig, run_pipeline
from c2k.retrieve.index import CaseIndex
from conftest import ROOT


@pytest.mark.parametrize("reverse", [False, True])
def test_chat_local_ids_fail_before_any_extraction(reverse):
    messages = {m.msg_id: m for m in load_messages(ROOT / "demo_data/synthetic_messages.jsonl")}
    rows = [messages[i] for i in (1001, 1002, 1003)]
    rows += [replace(messages[i], msg_id=i - 38, reply_to=1001 if i == 1040 else None)
             for i in (1039, 1040)]
    model = MockLLM()
    with pytest.raises(ValueError, match="globally unique"):
        run_pipeline(rows[::-1] if reverse else rows, llm=model)
    assert model.calls == []


def test_split_clusters_keep_evidence_and_stable_distinct_keys():
    rows = load_messages(ROOT / "demo_data/synthetic_messages.jsonl")
    cfg = PipelineConfig(require_same_requester_for_merge=True)
    result = run_pipeline(rows, config=cfg)
    assert len(result.canonical) == len(result.index.cases) == 32
    assert not result.kb_report["n_violations"]
    reverse = run_pipeline(rows[::-1], config=cfg)
    assert set(reverse.index.cases) == set(result.index.cases)
    for case in result.canonical:
        assert result.index.cases[case.case_id] is case
        assert sorted(reverse.index.cases[case.case_id].member_thread_ids) == sorted(case.member_thread_ids)
    with pytest.raises(ValueError, match="Duplicate case_id"):
        CaseIndex.build([case, case], result.index.embedder)


@pytest.mark.parametrize("names", [["Mira", "Mira Okonkwo"], ["Mira Okonkwo", "Mira", ""]])
def test_name_order_and_backstop(names):
    assert scrub("Mira  Okonkwo!", names).text == "<person_name>!"
    assert has_raw_volatile("<person_name> Okonkwo", names) == ["name"]
    assert not has_raw_volatile(scrub("Okonkwo and Mira", names).text, names)

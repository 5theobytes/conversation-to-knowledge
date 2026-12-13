"""Grounded answer with an evidence trail.

retrieve top-K -> expand RELATED_TO / LEADS_TO -> ask the ``answer`` role.
Hard rules (enforced here, not only in the prompt):
* top-1 cosine below ``threshold`` -> no answer, escalate to a human;
* unresolved case -> say so, escalate;
* the reply always carries the case_ids it relied on and, through them,
  the thread ids and message ids the case was built from. That is the audit
  trail: every sentence in the KB can be traced back to raw messages.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from ..extract.lexicon import PET_TERMS
from ..extract.llm import LLMProvider
from ..extract.prompts import load_prompt
from ..normalize.lang import detect_lang
from .index import CaseIndex, Hit

SIMILARITY_THRESHOLD = 0.55


@dataclass
class Answer:
    query: str
    lang: str
    text: str
    escalate: bool
    based_on: list[str]
    hits: list[Hit]
    context_cases: list[str]
    evidence: list[dict[str, Any]] = field(default_factory=list)

    def render(self) -> str:
        lines = [f"Q ({self.lang}): {self.query}", f"A: {self.text}", f"escalate_to_human: {self.escalate}",
                 "evidence trail:"]
        if not self.hits:
            lines.append("  (no hits)")
        for h in self.hits:
            lines.append(f"  - {h.case_id} [{h.case.topic}] cosine={h.cosine:.3f} via={h.matched_via} status={h.case.status} "
                         f"escalation_flag={h.case.escalation_flag}")
            lines.append(f"      matched: {h.matched_text[:90]}")
            lines.append(f"      threads: {h.case.member_thread_ids}  evidence_msg_ids: {h.case.evidence_msg_ids}")
        if self.context_cases:
            lines.append(f"  context (related/leads_to): {self.context_cases}")
        lines.append(f"  based_on: {self.based_on}")
        return "\n".join(lines)


def answer_question(query: str, index: CaseIndex, llm: LLMProvider, topk: int = 3,
                    threshold: float = SIMILARITY_THRESHOLD) -> Answer:
    lang = detect_lang(query)
    hits = index.search(query, topk=topk)
    extras = index.expand(hits)
    context_ids = [case.case_id for case in extras]

    def handoff() -> Answer:
        messages = {
            "en": "I don't have a confirmed past resolution for this; passing it to a human agent.",
            "ru": "Подтверждённого ответа нет. Передаю вопрос сотруднику.",
            "th": "ยังไม่มีคำตอบที่ยืนยันได้ ขอส่งต่อให้เจ้าหน้าที่ค่ะ",
        }
        return Answer(query, lang, messages.get(lang, messages["en"]), True, [], hits, context_ids)

    if not hits or hits[0].cosine < threshold:
        return handoff()
    top = hits[0].case
    if top.status == "unresolved" or not top.solution:
        return handoff()
    if top.topic == "guest_pass" and PET_TERMS.search(query):
        if not PET_TERMS.search(top.case + " " + top.solution):
            return handoff()

    system = load_prompt("answer")
    payload = {"query": query, "lang": lang, "threshold": threshold,
               "hits": [h.to_dict() for h in hits],
               "context": [{"case_id": c.case_id, "topic": c.topic, "case": c.case, "solution": c.solution} for c in extras]}
    r = llm.complete_json(system, json.dumps(payload, ensure_ascii=False))
    # Only the cases supplied in this call can substantiate the answer.
    primary = {hit.case_id: hit.case for hit in hits if hit.cosine >= threshold}
    sources = primary | {case.case_id: case for case in extras}
    if not isinstance(r, dict):
        return handoff()
    text = r.get("answer")
    citations = r.get("based_on")
    if not isinstance(text, str) or not text.strip() or not isinstance(citations, list):
        return handoff()
    if not any(cid in citations for cid in primary):
        return handoff()

    escalate = r.get("escalate") is not False or top.escalation_flag or top.status == "escalated"
    evidence = []
    for cid in citations:
        if not isinstance(cid, str) or cid not in sources:
            return handoff()
        case = sources[cid]
        if not case.member_thread_ids or not case.evidence_msg_ids:
            return handoff()
        if case.status == "unresolved" or not case.solution:
            return handoff()
        escalate = escalate or case.escalation_flag or case.status == "escalated"
        evidence.append({"case_id": cid, "threads": case.member_thread_ids,
                         "evidence_msg_ids": case.evidence_msg_ids})
    return Answer(query, lang, text, escalate, citations, hits, context_ids, evidence)

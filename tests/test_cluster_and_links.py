from c2k.canonicalize.graph import build_graph, to_cypher
from c2k.canonicalize.links import find_related, leads_candidates
from c2k.canonicalize.merge import assemble, stable_case_id
from c2k.canonicalize.utterances import build_utterance_index
from c2k.cluster.cluster import Cluster, cluster_cases
from c2k.cluster.embed import HashingEmbedder, cosine
from c2k.models import RawCase


def raw(rid, topic, case, from_id="u1", oq="how to fix wifi", ts=0, status="resolved", sol="Agent response: reconnect"):
    return RawCase(raw_id=rid, thread_id=f"c:{ts}", chat_id="c", from_id=from_id, topic=topic, case=case, solution=sol,
                   status=status, original_question=oq, original_question_lang="en", evidence_msg_ids=[ts], msg_ids=[ts],
                   ts_first=ts, ts_last=ts + 10, n_agent=1, n_requester=1, requester_text_len=40, escalation_flag=False)


def test_hashing_embedder_is_deterministic_and_normalized():
    e = HashingEmbedder()
    a, b = e.embed(["wifi keeps dropping on floor 3", "wifi keeps dropping on floor 3"])
    assert abs(cosine(a, b) - 1.0) < 1e-9
    assert abs(sum(x * x for x in a) - 1.0) < 1e-9
    c = e.embed(["invoice shows a wrong amount"])[0]
    assert cosine(a, c) < 0.3


def test_cluster_within_topic_only():
    raws = [raw("r1", "wifi_access", "A member reports unstable wifi at their desk."),
            raw("r2", "wifi_access", "A member reports unstable wifi at their desk.", from_id="u2", ts=5),
            raw("r3", "printer_issue", "A member reports unstable wifi at their desk.", ts=9),   # same text, other topic
            raw("r4", "wifi_access", "A member asks for the guest wifi password.", ts=12)]
    cl = cluster_cases(raws, HashingEmbedder(), threshold=0.82)
    sizes = {c.cluster_id: sorted(c.raw_ids) for c in cl}
    assert sizes["wifi_access-001"] == ["r1", "r2"]
    assert len([c for c in cl if c.topic == "printer_issue"]) == 1
    assert any(c.raw_ids == ["r4"] for c in cl)


def test_cluster_same_requester_precondition():
    raws = [raw("r1", "wifi_access", "same text"), raw("r2", "wifi_access", "same text", from_id="u2", ts=5)]
    cl = cluster_cases(raws, HashingEmbedder(), threshold=0.82, require_same_requester=True)
    assert len(cl) == 2


def test_assemble_canonical_record():
    raws = [raw("r1", "wifi_access", "A member reports unstable wifi.", oq="wifi down", ts=0, status="unresolved", sol=None),
            raw("r2", "wifi_access", "A member reports unstable wifi.", oq="WIFI  down", ts=50),
            raw("r3", "wifi_access", "A member reports unstable wifi.", oq="internet keeps dropping", ts=100)]
    cc = assemble(Cluster("wifi_access-001", "wifi_access", ["r1", "r2", "r3"]), raws, None)
    assert cc.case_id == stable_case_id("wifi_access", "A member reports unstable wifi.")
    assert cc.instances_count == 3 and cc.status == "resolved"
    assert cc.original_questions == ["wifi down", "internet keeps dropping"]   # dedup on normalised text
    assert cc.first_seen_ts == 0 and cc.last_seen_ts == 110
    assert cc.member_thread_ids == ["c:0", "c:50", "c:100"]


def test_unresolved_singleton_gets_fallback_solution():
    r = raw("r1", "ac_temperature", "Too cold.", status="unresolved", sol=None)
    cc = assemble(Cluster("ac_temperature-001", "ac_temperature", ["r1"]), [r], None)
    assert cc.status == "unresolved" and "no concrete resolution" in cc.solution


def test_related_and_leads_candidates():
    e = HashingEmbedder()
    raws = [raw("r1", "wifi_access", "A member reports unstable wifi at their desk on floor three."),
            raw("r2", "wifi_access", "A member reports unstable wifi at their desk on floor two.", ts=5),
            raw("r3", "parking", "A member asks about parking.", ts=9)]
    cases = [assemble(Cluster(f"{r.topic}-00{i}", r.topic, [r.raw_id]), [r], None) for i, r in enumerate(raws, 1)]
    vecs = e.embed([f"{c.topic} | {c.case}" for c in cases])
    rel = find_related(cases, vecs, topk=3, min_cos=0.5)
    assert rel[cases[0].case_id] == [cases[1].case_id]
    assert cases[2].case_id not in rel[cases[0].case_id]
    pairs = leads_candidates(cases, vecs, lo=0.3, hi=0.99)
    assert pairs and {pairs[0][0], pairs[0][1]} == {0, 1}


def test_utterance_index_and_graph():
    raws = [raw("r1", "wifi_access", "A member reports unstable wifi.", oq="wifi down", ts=0),
            raw("r2", "wifi_access", "A member reports unstable wifi.", oq="wifi down", ts=5)]
    cc = assemble(Cluster("wifi_access-001", "wifi_access", ["r1", "r2"]), raws, None)
    cc.volatile_kinds = ["amount"]
    utt = build_utterance_index([cc])
    assert len(utt[cc.case_id]["utterances"]) == 1
    g = build_graph([cc], "preamble")
    assert g["_stats"]["nodes_by_label"] == {"Topic": 1, "Case": 1, "Solution": 1, "VolatileKind": 1}
    assert g["_stats"]["edges_by_type"] == {"INSTANCE_OF": 1, "RESOLVED_BY": 1, "MENTIONS_VOLATILE": 1}
    cy = to_cypher(g)
    assert "MERGE (n:Case {case_id:" in cy and "MERGE (a)-[:RESOLVED_BY]->(b)" in cy


def test_merge_skips_stale_clusters_and_preserves_only_available_resolution():
    from c2k.canonicalize.merge import merge_clusters
    from c2k.extract.llm import MockLLM

    raws = [raw("r1", "wifi_access", "Wifi signal drops.", status="unresolved", sol=None),
            raw("r2", "wifi_access", "Wifi signal drops.", ts=10)]
    clusters = [Cluster("stale", "wifi_access", ["deleted"]), Cluster("wifi", "wifi_access", ["r1", "r2"])]
    model = MockLLM()
    case, = merge_clusters(clusters, raws, model)
    assert [task for task, _ in model.calls] == ["merge"]
    assert case.instances_count == clusters[1].size == 2
    assert case.status == "resolved" and case.solution == raws[1].solution


def test_utterances_keep_earliest_spelling_and_add_later_thread_ids():
    r = raw("r1", "wifi_access", "Wifi signal drops.")
    case = assemble(Cluster("wifi", r.topic, [r.raw_id]), [r], None)
    case.question_records = [
        {"text": "wifi  down", "ts": 5, "thread_id": "c:5"},
        {"text": "  ", "ts": 1, "thread_id": "c:1"},
        {"text": "Wifi down", "ts": 2, "thread_id": "c:2"},
    ]
    entry = build_utterance_index([case])[case.case_id]
    assert entry["utterances"] == [{"text": "Wifi down", "ts": 2, "lang": "en",
                                    "thread_id": "c:2", "also_seen_in": ["c:5"]}]


def test_links_without_model_and_graph_without_dangling_edges():
    from c2k.canonicalize.links import build_links

    raws = [raw("r1", "wifi_access", "Wifi drops at desk one.", sol=None),
            raw("r2", "wifi_access", "Wifi drops at desk two.", ts=5)]
    a, b = [assemble(Cluster(r.raw_id, r.topic, [r.raw_id]), [r], None) for r in raws]
    build_links([a, b], HashingEmbedder(), None)
    assert a.related_case_ids == [b.case_id] and b.related_case_ids == [a.case_id]
    assert a.leads_to_case_ids == b.leads_to_case_ids == []
    a.related_case_ids.append("deleted")
    b.leads_to_case_ids.append("deleted")
    graph = build_graph([a, b])
    assert graph["_stats"]["edges_by_type"] == {"RELATED_TO": 2, "INSTANCE_OF": 2, "RESOLVED_BY": 1}
    ids = {n["id"] for n in graph["nodes"]}
    assert all(e["to"] in ids and e["from"] in ids for e in graph["edges"])


def test_cypher_literal_formatting_escapes_values_inside_lists():
    from c2k.canonicalize.graph import _cyp

    assert _cyp([None, True, 0.25, "O'Brien\nA\\B"]) == r"[null, true, 0.25, 'O\'Brien A\\B']"


def test_kb_report_distinguishes_each_violation_on_the_same_case():
    from c2k.validate.kb_checks import validate_kb

    r = raw("r1", "access_card", "Card lost.", oq="", status="unresolved", sol="Agent handled the request.")
    case = assemble(Cluster("card", r.topic, [r.raw_id]), [r], None)
    case.leads_to_case_ids.append(case.case_id)
    report = validate_kb([case], {"access_card"})
    for key in ("self_links", "escalation_flag_topic_violations", "meta_solution_violations",
                "missing_utterances", "unresolved_with_solution"):
        assert report[key] == [case.case_id]
    assert report["n_violations"] == 5 and report["score"] == 0.75

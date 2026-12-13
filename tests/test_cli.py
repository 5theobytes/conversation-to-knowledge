"""Run both command-line entry points with temporary inputs and outputs."""
import io
import json
import runpy
import sys
from contextlib import redirect_stdout

import pytest

from c2k.io import read_jsonl, write_jsonl
from c2k.models import CanonicalCase
from conftest import ROOT, msg


def test_generate_then_run_demo(tmp_path, monkeypatch, capsys):
    data = tmp_path / "input" / "messages.jsonl"
    out = tmp_path / "artifacts"
    script = ROOT / "scripts" / "make_synthetic.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--out", str(data), "--seed", "7", "--n", "40"])
    with pytest.raises(SystemExit) as done:
        runpy.run_path(str(script), run_name="__main__")
    assert done.value.code == 0
    assert "135 messages / 40 conversations" in capsys.readouterr().out
    expected = ROOT / "demo_data" / "synthetic_messages.jsonl"
    assert data.read_text(encoding="utf-8") == expected.read_text(encoding="utf-8")

    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    monkeypatch.setattr(sys, "argv", ["demo.py", "--data", str(data), "--out", str(out)])
    # Exercise the CLI's UTF-8 handling without replacing pytest's own stream.
    with redirect_stdout(io.TextIOWrapper(io.BytesIO(), encoding="ascii")):
        with pytest.raises(SystemExit) as done:
            runpy.run_module("demo", run_name="__main__")
        sys.stdout.flush()
        text = sys.stdout.buffer.getvalue().decode("utf-8")
    assert done.value.code == 0
    assert "Q (th): ค่าสมาชิกรายเดือนตัดวันไหนคะ" in text
    assert "kb score: 1.0  violations: 0" in text
    assert f"artifacts written to {out}" in text

    def load(name):
        return json.loads((out / name).read_text(encoding="utf-8"))

    stats = load("stats.json")
    threads = {t["thread_id"] for t in read_jsonl(out / "threads.jsonl")}
    raw = {r["raw_id"] for r in read_jsonl(out / "cases_raw.jsonl")}
    cases = [CanonicalCase.from_dict(row) for row in read_jsonl(out / "cases_canonical.jsonl")]
    assert len(threads) == stats["threads"] == 41
    assert len(raw) == stats["raw_cases"] == 33
    assert len(cases) == stats["canonical_cases"] == 16
    assert {rid for c in cases for rid in c.raw_ids} == raw
    assert {tid for c in cases for tid in c.member_thread_ids} <= threads
    assert len(list(read_jsonl(out / "trash.jsonl"))) == sum(stats["drops_by_stage"].values()) == 8
    assert set(load("utterances_by_case.json")) == {c.case_id for c in cases}
    assert load("graph.json")["_stats"] == stats["graph"]
    assert load("kb_report.json")["n_violations"] == 0
    cypher = (out / "import.cypher").read_text(encoding="utf-8")
    assert cypher.count("MERGE (n:Case ") == len(cases)
    assert cypher.count("MERGE (a)-[") == stats["graph"]["n_edges"]


def test_demo_dry_run_reports_dropped_case_and_empty_index(tmp_path, monkeypatch):
    data = tmp_path / "request.jsonl"
    out = tmp_path / "dry-run"
    assert write_jsonl(data, [msg("c", 1, 0, "u1", "Where can I buy a bicycle?").to_dict()]) == 1
    monkeypatch.setattr(sys, "path", [str(ROOT), *sys.path])
    monkeypatch.setattr(sys, "argv", ["demo.py", "--data", str(data), "--out", str(out), "--no-write"])
    with redirect_stdout(io.StringIO()) as output:
        demo = runpy.run_module("demo")
        assert demo["main"]() == 0
    assert "example rule drop -> reject_topic_other_dump" in output.getvalue()
    assert output.getvalue().count("(no hits)") == len(demo["SAMPLE_QUESTIONS"])
    assert not out.exists()

"""Recompute the release's published medians without GPUs or network access."""
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
lab = root / "experiments/research"
sys.path.insert(0, str(lab))
import q4bench
import agentbench
import stability

if not __debug__:
    raise SystemExit("Run with assertions enabled")
evidence = root / "evidence"
archive = json.loads((evidence / "trials.json").read_text())
for trial in ("cc2733dcd4a0", "c487017143fc"):
    data = evidence / trial
    for name, reps in (("screen", 1), ("repeat", 3)):
        score = q4bench.score(lab / "base.jsonl", data / (name+".jsonl"), reps)
        assert score["parity"] and score == archive[trial]["score" if reps == 1 else "repeat"]
    agent = agentbench.evaluate(lab / "agent-base.jsonl", data / "agent.jsonl")
    assert agent["ok"] and agent == archive[trial]["agent"]
    print(trial, "warm floor", min(score["floor"], agent["floor"]), "decode", score["geomean"])
audit = stability.report(evidence / "b8847a5b6b8b/quality.jsonl", 20)
assert all(audit[k]["passed"] == audit[k]["n"] == 60 for k in ("original", "fixed"))
capacity = archive["e327c834a70f"]["capacity"]
assert capacity["retrieved"] and capacity["capacity_ok"] and capacity["sent"] == 131008
print("120/120 tool checks and recorded 131008-token retrieval verified")

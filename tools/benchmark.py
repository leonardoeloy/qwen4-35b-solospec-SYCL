"""Run synthetic requests against a server the operator has already started."""
import argparse
import json
from pathlib import Path
import sys

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "experiments/research"))
import agentbench
import context_probe
import q4bench
import stability

parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--base", type=Path)
parser.add_argument("--port", type=int, default=18081)
parser.add_argument("--audit", action="store_true")
parser.add_argument("--capacity", action="store_true")
args = parser.parse_args()
d = args.output
d.mkdir(parents=True, exist_ok=False)
q4bench.infer(args.port, "List the first ten primes.", 32, timeout=240)
agentbench.run(args.port, d/"agent.jsonl")
q4bench.run(args.port, d/"screen.jsonl", reps=1)
q4bench.run(args.port, d/"repeat.jsonl")
report = {}
if args.base:
    for case, n in (("screen", 1), ("repeat", 3)):
        file = case+".jsonl"
        report[case] = q4bench.score(args.base/file, d/file, reps=n)
    report["agent"] = agentbench.evaluate(args.base/"agent.jsonl", d/"agent.jsonl")
    if all(report[c]["parity"] for c in ("screen", "repeat")) and report["agent"]["ok"]:
        report["warm_floor"] = min(report["repeat"]["floor"], report["agent"]["floor"])
if args.audit:
    stability.run(args.port, d/"quality.jsonl", reps=20)
    report["audit"] = stability.report(d/"quality.jsonl", reps=20)
if args.capacity:
    report["capacity"] = context_probe.probe(args.port)
result = json.dumps(report, indent=2)
(d/"summary.json").write_text(result+"\n")
print(result)

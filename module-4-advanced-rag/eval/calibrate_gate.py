"""Calibrate the relevance-gate threshold on the DEV split only (the test split is never looked at).

For every dev question the pipeline runs with the gate disabled and records the best re-ranker score.
The threshold is the value that rejects the most out-of-scope questions while keeping the in-scope
false-abstain rate within the guardrail (<= 5 %); ties are broken towards the middle of the safe interval.

Usage: python eval/calibrate_gate.py --config it1 [--embedder minilm]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_eval import MAX_K, load_split  # noqa: E402
from stack import Stack, build  # noqa: E402


def best_scores(config: str, embedder: str) -> list[tuple[str, str, float]]:
    stack = Stack(embedder)
    retriever = build(config, stack, gate=False)
    out = []
    for row in load_split("dev"):
        state = retriever.new_state()
        for turn in row["history"]:
            retriever.retrieve(turn, top_k=MAX_K, state=state)
        _, debug = retriever.retrieve_debug(row["question"], MAX_K, state)
        out.append((row["id"], row["category"], debug["best_score"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="it1")
    ap.add_argument("--embedder", default="minilm")
    ap.add_argument("--max-false-abstain", type=float, default=0.05)
    a = ap.parse_args()

    rows = best_scores(a.config, a.embedder)
    ins = np.array([s for _, c, s in rows if c != "out_of_scope"])
    oos = np.array([s for _, c, s in rows if c == "out_of_scope"])
    print(f"in-scope best scores : min {ins.min():.2f}  p5 {np.percentile(ins, 5):.2f}  median {np.median(ins):.2f}")
    print(f"out-of-scope         : {np.round(np.sort(oos), 2).tolist()}")
    print("lowest in-scope      :", sorted(((round(s, 2), q) for q, c, s in rows if c != "out_of_scope"))[:5])

    grid = np.round(np.arange(-11.0, 4.01, 0.25), 2)
    res = [(t, float((oos < t).mean()), float((ins < t).mean())) for t in grid]
    print("\nthreshold  oos_rejected  in_scope_false_abstain")
    for t, r, f in res:
        if 0 < r or f > 0:
            print(f"{t:8.2f}  {r:12.2f}  {f:10.3f}")
    safe = [x for x in res if x[2] <= a.max_false_abstain]
    best_r = max(x[1] for x in safe)
    interval = [x[0] for x in safe if x[1] == best_r]
    chosen = float(np.median(interval))
    print(f"\nbest OOS rejection within guardrail: {best_r:.2f} for thresholds {interval[0]} .. {interval[-1]} -> chosen {chosen}")
    (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"gate_calibration_{a.config}.json").write_text(
        json.dumps({"config": a.config, "embedder": a.embedder, "chosen": chosen, "interval": [interval[0], interval[-1]],
                    "dev_scores": rows}, indent=1))


if __name__ == "__main__":
    main()

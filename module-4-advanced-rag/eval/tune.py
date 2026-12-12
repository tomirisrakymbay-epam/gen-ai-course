"""Quick DEV-only comparison of configurations / option overrides (used for design decisions; never reads test).

Usage: python eval/tune.py it1 "it1:rerank_field=enriched_text" "it1:text_field=embed_text" [--embedder minilm]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from metrics import add_typos, oos_metrics, query_metrics  # noqa: E402
from report import DOC_SIZES  # noqa: E402
from run_eval import MAX_K, load_split, run_question  # noqa: E402
from stack import Stack, build  # noqa: E402

CATS = ("direct", "paraphrase", "follow_up", "multi_destination")


def parse(spec: str) -> tuple[str, dict]:
    name, _, rest = spec.partition(":")
    over = {}
    for kv in filter(None, rest.split(",")):
        k, v = kv.split("=")
        over[k] = {"true": True, "false": False}.get(v.lower(), v)
        try:
            over[k] = float(v) if "." in v or "e" in v.lower() else int(v)
        except ValueError:
            pass
    return name, over


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+")
    ap.add_argument("--embedder", default="minilm")
    ap.add_argument("--seeds", default="0,1,2,3")
    a = ap.parse_args()
    rows = load_split("dev")
    stack = Stack(a.embedder)
    seeds = [int(s) for s in a.seeds.split(",")]
    print(f"{'spec':48s} {'CR@4':>6s} {'OOS':>6s} {'ER@4':>6s} {'CC@4':>6s} {'FA':>5s} | CR by type (dir/para/fu/multi) | CR@4 typos")
    for spec in a.specs:
        name, over = parse(spec)
        retr = build(name, stack, **over)
        res = {}
        for seed in seeds:
            m, oos = [], []
            for row in rows:
                hits, _ = run_question(retr, row, add_typos(row["question"], 0.2, seed, row["id"]))
                ranked = [h.payload["chunk_id"] for h in hits]
                if row["category"] == "out_of_scope":
                    oos.append(oos_metrics(ranked)["correct_reject"])
                else:
                    m.append((row["category"], query_metrics(ranked, row["gold"], 4, DOC_SIZES)))
            res[seed] = (m, oos)
        stack.flush()
        m, oos = res[0]
        avg = lambda key, cat=None: 100 * np.mean([q[key] for c, q in m if cat is None or c == cat])  # noqa: E731
        typo = [100 * np.mean([q["context_relevance"] for _, q in res[s][0]]) for s in seeds if s]
        print(f"{spec:48s} {avg('context_relevance'):6.1f} {100 * np.mean(oos):6.1f} {avg('evidence_recall'):6.1f} "
              f"{avg('complete'):6.1f} {avg('false_abstain'):5.1f} | "
              + "/".join(f"{avg('context_relevance', c):.0f}" for c in CATS)
              + (f" | {np.mean(typo):.1f}" if typo else ""), flush=True)


if __name__ == "__main__":
    main()

"""Automated retrieval evaluation of the RAG subsystem under a range of operational conditions.

Conditions measured for every configuration:
  * query type     - direct, paraphrase, follow-up (multi-turn), multi-destination, out-of-scope
  * context budget - top-k = 2 / 4 / 6
  * input noise    - clean, and realistic typos (rate --noise-rate) with several random seeds
  * embedding model - local MiniLM (dense), lexical hashing, or the production API model (`api`)

Examples
  python eval/run_eval.py --configs baseline --label baseline
  python eval/run_eval.py --configs baseline,it1 --embedders minilm,hash --label it1 --compare baseline \
      --append-report "Iteration 1 - measurements"

Outputs eval/results/<label>.json (every ranked list, reproducible) and eval/results/<label>.md (tables).
"""
import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from metrics import add_typos  # noqa: E402
from report import load, render  # noqa: E402
from stack import CONFIGS, ROOT, Stack, build  # noqa: E402

MAX_K = 6
DATASET = HERE / "dataset"
RESULTS = HERE / "results"


def load_split(name: str) -> list[dict]:
    rows = [json.loads(line) for line in (DATASET / f"{name}.jsonl").read_text(encoding="utf-8").splitlines() if line]
    for r in rows:
        r["split"] = name
    return rows


def sha(name: str) -> str:
    return hashlib.sha256((DATASET / f"{name}.jsonl").read_bytes()).hexdigest()[:12]


def run_question(retriever, row: dict, question: str) -> tuple[list, float]:
    state = retriever.new_state() if hasattr(retriever, "new_state") else None
    for turn in row["history"]:  # replay earlier chat turns so stateful pipelines see the conversation
        retriever.retrieve(turn, top_k=MAX_K, state=state)
    t0 = time.perf_counter()
    hits = retriever.retrieve(question, top_k=MAX_K, state=state)
    return hits, (time.perf_counter() - t0) * 1000


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--embedders", default="minilm,hash")
    ap.add_argument("--noise-rate", type=float, default=0.2)
    ap.add_argument("--noise-seeds", default="1,2,3", help="typo seeds; seed 0 (clean) is always run")
    ap.add_argument("--label", required=True)
    ap.add_argument("--compare", default=None, help="config to compare against (paired bootstrap)")
    ap.add_argument("--include", default="", help="earlier result files to merge into the report")
    ap.add_argument("--append-report", default=None, metavar="HEADING", help="append the tables to REPORT.md")
    ap.add_argument("--no-latency", action="store_true")
    a = ap.parse_args()

    configs = [c for c in a.configs.split(",") if c]
    embedders = [e for e in a.embedders.split(",") if e]
    seeds = [0] + [int(s) for s in a.noise_seeds.split(",") if s and int(s) != 0]
    rows = load_split("dev") + load_split("test")

    runs, latency = [], []
    for emb in embedders:
        stack = Stack(emb, cached=True)
        for cfg in configs:
            retriever = build(cfg, stack)
            t0 = time.time()
            for seed in seeds:
                for row in rows:
                    q = add_typos(row["question"], a.noise_rate, seed, row["id"])
                    hits, _ = run_question(retriever, row, q)
                    runs.append({
                        "config": cfg, "embedder": emb, "seed": seed, "qid": row["id"], "split": row["split"],
                        "category": row["category"], "question": q, "gold": row["gold"],
                        "ranked": [h.payload["chunk_id"] for h in hits],
                        "scores": [round(h.score, 4) for h in hits],
                    })
            stack.flush()
            print(f"[{emb:6s}] {cfg:22s} {len(seeds) * len(rows)} retrievals in {time.time() - t0:.1f}s", flush=True)

        if not a.no_latency:  # cold pass: no caches, clean TEST questions, timing of the final turn only
            cold = Stack(emb, cached=False)
            for cfg in configs:
                retriever = build(cfg, cold)
                for row in [r for r in rows if r["split"] == "test"]:
                    _, ms = run_question(retriever, row, row["question"])
                    latency.append({"config": cfg, "embedder": emb, "qid": row["id"], "ms": round(ms, 2)})

    meta = {
        "label": a.label, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "configs": configs, "embedders": embedders, "noise_rate": a.noise_rate, "seeds": seeds,
        "dev_sha": sha("dev"), "test_sha": sha("test"), "python": platform.python_version(),
    }
    RESULTS.mkdir(parents=True, exist_ok=True)
    out_json = RESULTS / f"{a.label}.json"
    out_json.write_text(json.dumps({"meta": meta, "runs": runs, "latency": latency}))

    files = [f for f in a.include.split(",") if f] + [str(out_json)]
    all_runs, all_lat, _ = load(files)
    md = render(all_runs, all_lat, meta, compare=a.compare, compare_only=configs)  # comparisons for this run's configs
    (RESULTS / f"{a.label}.md").write_text(md + "\n")
    print("\n" + md)

    if a.append_report:
        report = ROOT / "REPORT.md"
        with report.open("a", encoding="utf-8") as f:
            f.write(f"\n### {a.append_report}\n\n<!-- auto-generated: eval/results/{a.label}.md -->\n{md}\n")
        print(f"\nAppended to {report}")


if __name__ == "__main__":
    main()

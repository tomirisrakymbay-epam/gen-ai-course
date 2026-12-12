"""Supplementary check (written after the main evaluation, see REPORT.md 5.5): out-of-scope questions asked in the
middle of a conversation. The frozen out-of-scope questions have no chat history, so this case was not covered.

Usage: python eval/check_mid_conversation.py [--configs baseline,it3,it3.1,it3.1+raw-gate]
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from run_eval import run_question  # noqa: E402
from stack import Stack, build  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default="baseline,it3,it3.1,it3.1+raw-gate")
    a = ap.parse_args()
    rows = [json.loads(x) for x in (HERE / "dataset" / "mid_conversation_oos.jsonl").read_text().splitlines() if x]
    stack = Stack("minilm")
    print(f"| Config | Mid-conversation OOS rejected ({len(rows)} questions) | Still answered from context |")
    print("|---|---|---|")
    for cfg in a.configs.split(","):
        r = build(cfg, stack)
        missed = [row["question"] for row in rows if run_question(r, row, row["question"])[0]]
        stack.flush()
        print(f"| {cfg} | {len(rows) - len(missed)}/{len(rows)} = {100 * (1 - len(missed) / len(rows)):.0f} % | "
              f"{'; '.join(missed) or '-'} |")


if __name__ == "__main__":
    main()

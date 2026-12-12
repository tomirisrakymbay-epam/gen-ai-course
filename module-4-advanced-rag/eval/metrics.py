"""Retrieval metrics, typo noise and bootstrap statistics for the evaluation harness."""
import random
import re

import numpy as np

KS = (2, 4, 6)
CATEGORIES = ("direct", "paraphrase", "follow_up", "multi_destination")
OOS = "out_of_scope"

# metric key -> (short label, description)
METRICS = {
    "context_relevance": ("Context Relevance", "share of the top-k context that comes from the guide(s) holding the question's "
                          "evidence, normalised by the most that is achievable (min(k, chunks in those guides))"),
    "evidence_recall": ("Evidence Recall", "share of required evidence groups present in the top-k context"),
    "complete": ("Complete-Context Rate", "share of questions whose top-k context holds ALL required evidence"),
    "hit": ("Hit Rate", "at least one relevant chunk in the top-k"),
    "hit1": ("Hit@1", "the first chunk is an evidence chunk"),
    "mrr": ("MRR", "1 / rank of the first relevant chunk (0 if none in top-k)"),
    "precision": ("Chunk Precision", "evidence chunks / k"),
    "false_abstain": ("False-Abstain Rate", "in-scope question returned with an empty context"),
}


def doc_of(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


def query_metrics(ranked: list[str], gold: list[list[str]], k: int, doc_sizes: dict[str, int] | None = None) -> dict:
    """Metrics for one in-scope question. `ranked` = chunk ids in rank order, `gold` = evidence groups,
    `doc_sizes` = number of chunks per guide (needed for the normalisation of context relevance)."""
    top = ranked[:k]
    relevant = {cid for grp in gold for cid in grp}
    satisfied = [any(cid in top for cid in grp) for grp in gold]
    first = next((i for i, cid in enumerate(top, 1) if cid in relevant), None)
    gold_docs = {doc_of(cid) for cid in relevant}
    on_topic = sum(doc_of(cid) in gold_docs for cid in top)
    achievable = min(k, sum((doc_sizes or {}).get(d, k) for d in gold_docs))
    return {
        "context_relevance": on_topic / achievable,
        "evidence_recall": sum(satisfied) / len(gold),
        "complete": float(all(satisfied)),
        "hit": float(any(satisfied)),
        "hit1": float(bool(top) and top[0] in relevant),
        "mrr": 1.0 / first if first else 0.0,
        "precision": sum(cid in relevant for cid in top) / k,
        "false_abstain": float(len(ranked) == 0),
    }


def oos_metrics(ranked: list[str]) -> dict:
    return {"correct_reject": float(len(ranked) == 0)}


# ------------------------------------------------------------------ input noise
KEYBOARD = {
    "a": "qwsz", "b": "vghn", "c": "xdfv", "d": "serfcx", "e": "wsdr", "f": "drtgvc", "g": "ftyhbv", "h": "gyujnb",
    "i": "ujko", "j": "huikmn", "k": "jiolm", "l": "kop", "m": "njk", "n": "bhjm", "o": "iklp", "p": "ol",
    "q": "wa", "r": "edft", "s": "awedxz", "t": "rfgy", "u": "yhji", "v": "cfgb", "w": "qase", "x": "zsdc",
    "y": "tghu", "z": "asx",
}


def add_typos(text: str, rate: float, seed: int, key: str) -> str:
    """Inject realistic typos: each word of >= 4 letters is corrupted with probability `rate`
    by one edit (swap adjacent letters, drop, double, or hit a neighbouring key).
    Deterministic for a given (seed, key)."""
    if rate <= 0 or seed == 0:
        return text
    rng = random.Random(f"{seed}:{key}")

    def corrupt(m: re.Match) -> str:
        w = m.group(0)
        if len(w) < 4 or rng.random() >= rate:
            return w
        i = rng.randrange(1, len(w) - 1)  # keep the first letter, like most real typos
        op = rng.choice(("swap", "drop", "double", "neighbour"))
        if op == "swap":
            return w[:i] + w[i + 1] + w[i] + w[i + 2 :]
        if op == "drop":
            return w[:i] + w[i + 1 :]
        if op == "double":
            return w[:i] + w[i] + w[i:]
        near = KEYBOARD.get(w[i].lower())
        return w[:i] + (rng.choice(near) if near else w[i]) + w[i + 1 :]

    return re.sub(r"[A-Za-z]+", corrupt, text)


# ------------------------------------------------------------------ statistics
def stratified_bootstrap_indices(categories: list[str], n_boot: int, seed: int = 7) -> np.ndarray:
    """Resample question indices with replacement within each category (keeps the category mix fixed)."""
    rng = np.random.default_rng(seed)
    cats = np.asarray(categories)
    groups = [np.flatnonzero(cats == c) for c in dict.fromkeys(categories)]
    out = np.empty((n_boot, len(categories)), dtype=np.int64)
    for b in range(n_boot):
        out[b] = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
    return out


def mean_ci(values: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    boots = values[idx].mean(axis=1)
    return float(values.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def paired_uplift(base: np.ndarray, new: np.ndarray, idx: np.ndarray) -> dict:
    """Relative uplift (new/base - 1) with a paired bootstrap 95 % CI and the share of resamples with uplift >= 30 %."""
    b, n = base[idx].mean(axis=1), new[idx].mean(axis=1)
    rel = n / np.where(b == 0, np.nan, b) - 1
    rel = rel[~np.isnan(rel)]
    abs_d = n - b
    point = new.mean() / base.mean() - 1 if base.mean() else float("nan")
    return {
        "base": float(base.mean()),
        "new": float(new.mean()),
        "abs_delta": float(new.mean() - base.mean()),
        "abs_ci": (float(np.percentile(abs_d, 2.5)), float(np.percentile(abs_d, 97.5))),
        "rel": float(point),
        "rel_ci": (float(np.percentile(rel, 2.5)), float(np.percentile(rel, 97.5))),
        "p_rel_ge_30": float((rel >= 0.30).mean()),
        "p_worse": float((abs_d < 0).mean()),
    }

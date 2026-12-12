"""Advanced retrieval pipeline (Module 4).

Iteration 1 - ranking and abstention:
  * metadata-enriched chunk text (region / type / best season / tags become searchable)
  * hybrid candidate generation: dense (vector store) + BM25, fused with Reciprocal Rank Fusion
  * cross-encoder re-ranking of the candidates (ms-marco-MiniLM-L-6-v2)
  * relevance gate: if even the best re-ranked chunk scores below a calibrated threshold, return an empty
    context so the LLM answers "not found in the guides"

Iteration 2 - query understanding (see rag/query.py):
  * conversation-aware rewriting into a standalone question (ellipsis, omitted destination)
  * destination-aware retrieval: one filtered sub-retrieval per destination the question is about
  * coverage-aware context assembly: every destination gets its best chunk first, remaining slots prefer
    chunks about the destinations under discussion (`target_bonus`, in re-ranker logits)

Iteration 3 - anchor-guide expansion (small-to-big):
  * when the question names no destination and none is under discussion, but the best re-ranked chunk is
    confident (score >= `anchor_min_score`), its guide becomes the implicit destination: the other sections of
    that guide get `anchor_bonus`, so the context describes the place the question turned out to be about
"""
from dataclasses import dataclass

from .chunking import Chunk
from .lexical import BM25Index
from .pipeline import RagAnswer, build_messages
from .query import Analysis, ConversationState, QueryAnalyzer
from .vector_store import Hit


@dataclass
class AdvancedOptions:
    text_field: str = "enriched_text"   # chunk text indexed for dense + BM25 retrieval (the vector index must match)
    rerank_field: str = "embed_text"     # text shown to the cross-encoder (metadata lines confuse it, see REPORT.md 3.2)
    hybrid: bool = True                  # add BM25 candidates and fuse with RRF
    rerank: bool = True                  # cross-encoder re-ranking
    gate: bool = True                    # empty context when the best re-ranker score < gate_threshold
    gate_threshold: float = -4.0         # cross-encoder logit, calibrated on the dev split (REPORT.md 3.2)
    candidate_k: int = 12                # candidates taken from each retriever
    rrf_k: int = 60
    contextualize: bool = False          # iteration 2: conversation-aware standalone question
    entity_aware: bool = False           # iteration 2: per-destination sub-retrieval + coverage-aware assembly
    target_bonus: float = 0.0            # extra score for chunks about the destinations under discussion
    gate_skip_explicit: bool = False     # do not gate questions that name a known destination
    anchor_bonus: float = 0.0            # iteration 3: bonus for the top chunk's guide when no destination is known
    anchor_min_score: float = 0.0        # iteration 3: re-ranker score the top chunk needs to become an anchor
    topic_switch: bool = False           # 3.1: a turn naming a place no guide knows is not treated as a follow-up
    gate_raw_on_carry: bool = False      # 3.1: for carried-over turns, also gate the question *as asked* against
                                         #      the chunks about to be shown (the carried name must not unlock the gate)


# Named configurations measured in REPORT.md. Every option is spelled out, so changing a default above can never
# silently change an earlier iteration. Values marked "dev" were chosen on the dev split only.
_IT1 = dict(text_field="enriched_text", rerank_field="enriched_text",  # dev: eval/tune.py
            hybrid=True, rerank=True, gate=True, gate_threshold=-9.375,  # dev: eval/calibrate_gate.py
            candidate_k=12, rrf_k=60, contextualize=False, entity_aware=False, target_bonus=0.0, gate_skip_explicit=False,
            anchor_bonus=0.0, anchor_min_score=0.0, topic_switch=False, gate_raw_on_carry=False)
_IT2 = {**_IT1, "contextualize": True, "entity_aware": True, "target_bonus": 5.0, "candidate_k": 6}  # dev
PRESETS: dict[str, dict] = {
    "it1": _IT1,                                                   # iteration 1
    "it1-no-gate": {**_IT1, "gate": False},                        # ablation
    "it1-no-rerank": {**_IT1, "rerank": False, "gate": False},     # ablation
    "it2": _IT2,                                                   # iteration 2
    "it2-no-contextualize": {**_IT2, "contextualize": False},      # ablation: destination-aware, no chat history
    # iteration 3: anchor-guide expansion; the relevance gate is the confidence check (anchor_min_score = gate)
    "it3": {**_IT2, "anchor_bonus": 5.0, "anchor_min_score": -9.375},  # dev
    # 3.1: conversation-level out-of-scope handling, a fix found in the manual demo (REPORT.md 5.5)
    "it3.1": {**_IT2, "anchor_bonus": 5.0, "anchor_min_score": -9.375, "topic_switch": True},
    "it3.1+raw-gate": {**_IT2, "anchor_bonus": 5.0, "anchor_min_score": -9.375, "topic_switch": True,
                       "gate_raw_on_carry": True},  # evaluated, not adopted (doubles false abstains under typos)
}
DEFAULT_PRESET = "it3.1"


def options_for(preset: str = DEFAULT_PRESET, **overrides) -> AdvancedOptions:
    return AdvancedOptions(**{**PRESETS[preset], **overrides})


class AdvancedRagPipeline:
    name = "advanced"

    def __init__(self, embedder, store, chunks: list[Chunk], reranker=None, llm=None, options: AdvancedOptions | None = None):
        self.embedder, self.store, self.reranker, self.llm = embedder, store, reranker, llm
        self.o = options or AdvancedOptions()
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.texts = [getattr(c, self.o.text_field) for c in chunks]
        self.rerank_texts = [getattr(c, self.o.rerank_field) for c in chunks]
        self.pos = {c.chunk_id: i for i, c in enumerate(chunks)}
        self.bm25 = BM25Index(self.texts) if self.o.hybrid else None
        self.analyzer = QueryAnalyzer(chunks, self.o.topic_switch) if (self.o.contextualize or self.o.entity_aware) else None
        if self.o.rerank and reranker is None:
            raise ValueError("rerank=True needs a reranker")

    # ------------------------------------------------------------------ candidates
    def _candidates(self, query: str, doc_ids: list[str] | None = None) -> list[str]:
        """Chunk ids from dense (+ BM25) retrieval, fused with Reciprocal Rank Fusion."""
        vec = self.embedder.embed_one(query)
        dense = [h.payload["chunk_id"] for h in self.store.search(vec, top_k=self.o.candidate_k, min_score=-1.0, doc_ids=doc_ids)]
        if not self.bm25:
            return dense
        allowed = {i for i, c in enumerate(self.chunks) if c.doc_id in doc_ids} if doc_ids else None
        lexical = [self.chunks[i].chunk_id for i, _ in self.bm25.search(query, self.o.candidate_k, allowed)]
        fused: dict[str, float] = {}
        for ranking in (dense, lexical):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (self.o.rrf_k + rank + 1)
        return sorted(fused, key=lambda c: -fused[c])

    def _score(self, query: str, ids: list[str]) -> dict[str, float]:
        if self.o.rerank:
            return dict(zip(ids, self.reranker.score(query, [self.rerank_texts[self.pos[c]] for c in ids])))
        n = len(ids)
        return {cid: float(n - i) / n for i, cid in enumerate(ids)}  # keep fused order

    def _hit(self, cid: str, score: float) -> Hit:
        return Hit(round(float(score), 4), self.by_id[cid].to_payload())

    # ------------------------------------------------------------------ public API
    def new_state(self) -> ConversationState | None:
        return ConversationState() if self.o.contextualize else None

    def retrieve(self, question: str, top_k: int | None = None, state=None) -> list[Hit]:
        return self.retrieve_debug(question, top_k, state)[0]

    def _analyze(self, question: str, state) -> Analysis:
        if self.analyzer is None:
            return Analysis(question, question, [], False)
        a = self.analyzer.analyze(question, state if self.o.contextualize else None)
        if not self.o.contextualize:  # entity-aware only: use names in this turn, no rewriting
            return Analysis(question, question, a.targets if a.explicit else [], a.explicit)
        return a

    def _assemble(self, ranked: list[str], scores: dict[str, float], targets: list[str], bonus: float | None = None) -> list[str]:
        """Best chunk of every target destination first (by score), then the rest with a bonus for targets."""
        reps = []
        for d in targets:
            best = next((c for c in ranked if self.by_id[c].doc_id == d), None)
            if best:
                reps.append(best)
        reps.sort(key=lambda c: -scores[c])
        tset = set(targets)
        rest = [c for c in ranked if c not in reps]
        bonus = self.o.target_bonus if bonus is None else bonus
        rest.sort(key=lambda c: -(scores[c] + (bonus if self.by_id[c].doc_id in tset else 0.0)))
        return reps + rest

    def retrieve_debug(self, question: str, top_k: int | None = None, state=None) -> tuple[list[Hit], dict]:
        k = top_k or 4
        analysis = self._analyze(question, state)
        query = analysis.standalone
        targets = analysis.targets if self.o.entity_aware else []
        ids = self._candidates(query)
        for d in targets:  # filtered sub-retrieval: guarantees candidates from every destination asked about
            ids += [c for c in self._candidates(query, doc_ids=[d]) if c not in ids]
        scores = self._score(query, ids)
        ranked = sorted(ids, key=lambda c: -scores[c])
        best = scores[ranked[0]] if ranked else float("-inf")
        debug = {"standalone": query, "targets": targets, "rewrite": analysis.rewrite, "best_score": best}
        gated = self.o.gate and best < self.o.gate_threshold and not (self.o.gate_skip_explicit and analysis.explicit)
        if gated:
            debug["gated"] = True
            hits: list[Hit] = []
        else:
            if targets:
                ranked = self._assemble(ranked, scores, targets)
            elif self.o.anchor_bonus > 0 and ranked and best >= self.o.anchor_min_score:
                anchor = self.by_id[ranked[0]].doc_id
                debug["anchor"] = anchor
                extra = [c for c in self._candidates(query, doc_ids=[anchor]) if c not in scores]
                if extra:  # the anchor guide's other sections may not be among the global candidates
                    scores.update(self._score(query, extra))
                    ranked = sorted(scores, key=lambda c: -scores[c])
                ranked = self._assemble(ranked, scores, [anchor], self.o.anchor_bonus)
            hits = [self._hit(c, scores[c]) for c in ranked[:k]]
            if hits and self.o.gate and self.o.gate_raw_on_carry and analysis.rewrite == "carry-over":
                raw_best = max(self._score(question, [h.payload["chunk_id"] for h in hits]).values())
                debug["raw_best_score"] = raw_best
                if raw_best < self.o.gate_threshold:
                    debug["gated"] = True
                    hits = []
        if self.analyzer is not None:
            QueryAnalyzer.update(state, analysis, hits[0].payload["doc_id"] if hits else None)
        return hits, debug

    def ask(self, question: str, top_k: int | None = None, state=None, history=None) -> RagAnswer:
        hits, debug = self.retrieve_debug(question, top_k, state)
        answer = self.llm.chat(build_messages(debug["standalone"], hits, history))
        return RagAnswer(answer, hits, debug["standalone"], debug)

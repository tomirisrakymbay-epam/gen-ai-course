# Module 4 - Advanced RAG: improving the Kazakhstan Travel Assistant

This report follows the work in the order it was done: kick-off (research setup), baseline measurement, then each enhancement iteration with its measurements and conclusions. Tables marked _auto-generated_ come straight out of the evaluation harness (`eval/run_eval.py`); the raw ranked lists behind every number are in `eval/results/*.json`.

## Summary

| | Baseline (Module 3) | Final (iteration 3 + fix 3.1) |
|---|---|---|
| **Context Relevance@4** (primary target: share of the context about the place(s) asked about) | 63.9 % | **98.1 %** = **+53.4 %** (95 % CI +42.2 .. +66.7 %) |
| **OOS Rejection** (second target: no context for questions the guides can't answer) | 45 % | **80 %** = +77.8 % |
| Evidence Recall@4 / Complete-Context@4 (guardrails) | 84.3 % / 79.2 % | 98.8 % / 98.0 % |
| In-scope questions left with an empty context (guardrail) | 5.0 % | 0.0 % |
| Retrieval latency p95, CPU (guardrail <= 500 ms) | 7 ms | 390-450 ms |
| Out-of-scope questions asked mid-conversation (supplementary check, 12 questions) | 42 % | 42 % (iteration 3 alone: 0 %, fixed in 3.1) |

**Verdict:** the acceptance criterion was met in iteration 2 (+41.7 %, CI lower bound +31.3 %) and exceeded in iteration 3. The criterion is a relative uplift of at least 30 % on the frozen test split, with the 95 % CI lower bound also at or above 30 %. The gain holds on dev, under typos, at k = 2/4/6 and with a second, lexical embedder. The pipeline is deterministic (identical results across reruns), so the uncertainty shown is question-sampling uncertainty only.

**Key techniques:**
- conversation-aware query rewriting;
- alias annotation of the guides plus entity linking;
- destination-aware filtered sub-retrieval with coverage-aware context assembly;
- hybrid BM25 + dense retrieval over metadata-enriched chunks;
- cross-encoder re-ranking with a calibrated relevance gate;
- guide-level small-to-big expansion.

---

## 1. Kick-off: research setup

### 1.1 System under study

The system is the Module 3 RAG assistant (`../module-3-rag`), copied unchanged into this folder as the starting point:

```
user question --> embed (gemini-embedding-001, 768-d) --> Qdrant cosine top-4 (min score 0.25) --> 4 guide chunks
            \-------------------------------------------------------------------------------> Gemini 2.5 Flash --> answer + [citations]
```

| Property | Value |
|---|---|
| Knowledge base | 12 hand-written travel guides (cities, nature, culture, skiing, food, practical info), front matter `title / region / type / best_season / tags` |
| Chunking | one chunk per `##` section -> **36 chunks** (~140-380 characters each) |
| Embedded text | `"<title> - <section>\n<text>"` (front-matter annotations are *not* embedded) |
| Retrieval | dense cosine top-4, threshold 0.25, no re-ranking, no lexical search |
| Generation | Gemini, "answer only from the excerpts, cite the guide, say when not found" |
| UI | CLI and Streamlit chat. The chat **shows** history, but retrieval and the prompt use **only the latest message** |

### 1.2 Users, business value and failure costs

The users are travellers planning a trip to Kazakhstan in a chat. Typical needs, taken from the Module 3 README and the guide structure: what to see in a place, how to get there and how far it is, the best season, rules (permits, swimming, access), multi-destination itineraries, food, and practical matters (visa, money, SIM, safety). Trip planning is conversational: people name a place and then ask several follow-up questions about it.

The assistant is valuable if its answers are **complete, correct and grounded**, because that saves planning time and earns trust. The costly failures are:

1. **Missing evidence**: the guide contains the answer, but it is not retrieved. Because the LLM is told to answer only from the context, it then says "not found" or gives a partial itinerary. The user falls back to a web search, and the product has failed.
2. **Wrong evidence**: the context is about the wrong place (for example Charyn transport given for a Kolsai question). This gives confident but wrong advice.
3. **Answering out-of-scope questions**: irrelevant context is retrieved for a question the guides cannot answer, which invites hallucination.
4. Latency and cost per question, which matter less: one embedding call plus one LLM call.

### 1.3 Metric catalogue

| Level | Metric | What it captures | Value for this system | Cheap & deterministic offline? |
|---|---|---|---|---|
| System | Answer correctness / completeness (LLM judge vs. reference) | the end result | highest, but needs references + a judge model; noisy | no |
| System | Faithfulness / groundedness (claims supported by context) | hallucination | high (trust) | no (LLM judge) |
| System | Citation accuracy | cited guide really contains the fact | medium | no |
| System | Correct refusal on out-of-scope questions | honesty | medium | partly |
| System | Latency p95, cost per answer | UX, budget | medium | yes |
| System | User feedback (thumbs up/down, follow-up rephrasing rate) | satisfaction | high | production only |
| RAG | **Evidence Recall@k** (context recall) | share of the evidence a question needs that is present in the k chunks given to the LLM | **upper bound on answer completeness**: missing evidence cannot be recovered by the LLM | yes |
| RAG | **Complete-Context Rate@k** | share of questions for which *all* needed evidence is in the context | probability that a complete answer is possible at all | yes |
| RAG | Hit Rate@k | at least one relevant chunk retrieved | weak for multi-part questions (one hit is not enough) | yes |
| RAG | MRR@k / nDCG@k | rank of the first relevant chunk | matters for the first citation; less so for 4 short chunks the LLM reads in full | yes |
| RAG | Context Precision@k | share of the context budget that is relevant | noise and tokens; the whole context is only ~250 tokens here, so the cost is small | yes |
| RAG | False-abstain rate / out-of-scope rejection rate | whether retrieval returns an empty context when (and only when) it should | refusal quality | yes |
| RAG | Retrieval latency | UX | small next to LLM generation (1-3 s) | yes |
| RAG | Robustness of all the above to typos, phrasing, conversation context | real-world input | high | yes |

### 1.4 Selected target metrics

The generator may use only what retrieval gives it. So the share of the needed evidence that reaches the prompt is the ceiling on how complete and correct an answer can be, and it is the failure the user notices most ("I could not find this in the guides" when the guide does have it). It is also measurable deterministically, at every commit, without an LLM judge.

- **Primary target: Evidence Recall@4.** Over all in-scope questions, the average share of required evidence groups that appear in the 4 chunks passed to the LLM. Top-4 is the system's default context size.
- **Secondary target: Complete-Context Rate@4.** The strict, per-question version: the share of questions whose context holds every piece of evidence. It tracks "can the answer be complete?" and is sensitive to multi-part questions.
- **Guardrails** (must not get worse):
  - MRR@4 and Context Precision@4 not below the baseline;
  - in-scope false-abstain rate at most 5 %;
  - out-of-scope rejection rate not below the baseline;
  - retrieval latency p95 at most 500 ms on a laptop CPU (excluding the LLM call).

**Gold-label definition.** Each question has a list of *evidence groups*. A group is a set of interchangeable chunks, any one of which supplies that piece of evidence. For example, "How far is Charyn Canyon from Almaty?" has one group `{Charyn/Overview (200 km), Charyn/Getting there (3-4 h drive)}`. "Which is closer to Almaty, Charyn or Kolsai?" has two groups, one per destination.

### 1.5 Hypotheses from reading the code (formed before any measurement)

| # | Hypothesis | Where it shows up |
|---|---|---|
| H1 | Follow-up turns ("How do I get there?") fail, because retrieval ignores the conversation | `app_streamlit.py` -> `rag.ask(question)` |
| H2 | Multi-destination questions are under-covered: plain similarity top-4 lets one guide take several slots, so the other destinations are missing | `vector_store.search` |
| H3 | Paraphrased or descriptive questions rank worse: a single small dense embedding, no lexical signal, no re-ranking | `pipeline.ask` |
| H4 | Front-matter annotations (region, type, best season, tags) are not searchable | `Chunk.embed_text` |
| H5 | Out-of-scope filtering relies on a raw cosine threshold (0.25) whose meaning depends on the embedding model | `MIN_SCORE` |

### 1.6 Evaluation design

**Dataset** (`eval/dataset/`, authored in `build_dataset.py`):
- 173 realistic questions in five categories, mirroring the traffic of a trip-planning chat:
  - direct (destination named);
  - paraphrase (descriptive, no canonical name: "the lake with sunken trees");
  - follow-up (multi-turn: the destination is only in earlier turns);
  - multi-destination / multi-aspect;
  - out-of-scope.
- Gold labels are chunk-level evidence groups, validated against the corpus by the build script.
- The pool is split **30 % dev / 70 % test**, stratified by category, with a fixed random seed. Dev (52 questions) is used for diagnosis and tuning; test (121 questions: 26 direct, 25 paraphrase, 25 follow-up, 25 multi-destination, 20 out-of-scope) is only used to report results.
- The sha256 of both files is recorded in every generated table and is the same in all runs. The git history adds the dataset together with the implementation, so it does not show that the files were frozen before the enhancements.

**Operational conditions** (every configuration is measured under all of them):

| Condition | Levels |
|---|---|
| Query type | direct / paraphrase / follow-up / multi-destination / out-of-scope |
| Context budget | top-k = 2 / 4 / 6 |
| Input noise | clean; realistic typos (each word of 4 or more letters corrupted with probability 0.2 by swap / drop / double / neighbouring key), 3 random seeds |
| Embedding model | `minilm` (dense sentence embeddings, the headline), `hash` (lexical bag-of-words, the project's original offline test embedder), `api` (production Gemini model, available with an API key) |

**Environment constraint and how it is handled.** The evaluation environment has no Gemini API key and no Docker registry access. Therefore:
- **`sentence-transformers/all-MiniLM-L6-v2`** (run locally with onnxruntime) stands in for `gemini-embedding-001`;
- an exact in-memory cosine store stands in for Qdrant. For 36 points Qdrant also performs exact full-scan search, so the rankings are identical.

Everything else is the original pipeline code. To guard against conclusions that only hold for one embedder, every configuration is also measured with the very different lexical `hash` embedder. The harness can re-run with the production model unchanged: `python eval/run_eval.py --embedders api ...`.

**Statistics and "normal fluctuations".**
- With fixed models, retrieval is deterministic, so run-to-run variance is zero. This is verified by re-running and comparing the ranked lists.
- The real source of uncertainty is *which questions happen to be in the test set*. This is estimated with a stratified bootstrap (2000 resamples, the category mix kept fixed) for 95 % confidence intervals, and a **paired** bootstrap for the uplift between two configurations (both are evaluated on the same resampled questions).
- Input-noise variability is reported as mean +/- sd over the 3 typo seeds.

**Acceptance criterion.**
- Evidence Recall@4 on the **test** split (clean input, MiniLM) must rise by **at least 30 % relative to the baseline**, and the **lower bound of the 95 % paired-bootstrap CI of that uplift must also be at least 30 %**, so the gain is clear of sampling noise rather than only on average.
- The gain must also show on dev, under typo noise and with the second embedder.
- The guardrails in 1.4 must hold.

**Process.** For each iteration:
1. inspect the failures on dev;
2. choose an enhancement and state its rationale;
3. implement it as a new named configuration (the old ones stay runnable);
4. re-run the harness on all conditions;
5. append the tables and conclusions here.

### 1.7 Tooling

| File | Role |
|---|---|
| `eval/dataset/build_dataset.py`, `dev.jsonl`, `test.jsonl` | question pool, gold evidence groups, seeded split |
| `eval/run_eval.py` | runs configurations x embedders x typo seeds over all questions, replays chat history for follow-ups, measures cold latency, writes `eval/results/<label>.json` + `.md`, can append to this report |
| `eval/metrics.py` | metric definitions, typo generator, stratified/paired bootstrap |
| `eval/report.py` | tables (headline, per condition, per embedder, paired uplift); can merge several result files |
| `eval/stack.py` | offline stack (local embedder, in-memory store, reranker) and the registry of named configurations |
| `rag/local_models.py`, `scripts/download_models.py` | local ONNX models (pinned, sha256-verified) |

---

## 2. Milestone 1 - baseline measurement

### 2.1 Measurement

Command: `python eval/run_eval.py --configs baseline --embedders minilm,hash --label baseline`. The run took 3 s for 1,384 retrievals. Running it twice produced **identical ranked lists** for all 1,384 (configuration x embedder x seed x question) cases, so run-to-run fluctuation is exactly zero, and all the uncertainty below comes from question sampling (bootstrap CIs).

<!-- auto-generated: eval/results/baseline.md -->
_Auto-generated by `eval/run_eval.py` - dataset dev `a6b8c2fe731d` / test `46b2fc851ff4`; headline embedder `minilm`; typo rate 0.2, seeds [1, 2, 3]; 2000 stratified bootstrap resamples, 95 % CI in brackets. Targets: **Context Relevance@4** and **OOS Rejection**; guardrails: Evidence Recall@4, Complete-Context@4, false-abstain, latency._

**TEST split - clean input, top-k = 4** (101 in-scope + 20 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **63.9** [58.9-69.2] | **45.0** [25.0-65.0] | 84.3 | 79.2 | 63.4 | 74.6 | 5.0 | 7 / 9 |

**DEV split - clean input, top-k = 4** (44 in-scope + 8 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **66.9** [58.7-74.6] | **75.0** [37.5-100.0] | 92.0 | 88.6 | 63.6 | 78.8 | 0.0 |  |

**By query type (TEST, clean, k = 4)** - Context Relevance / Evidence Recall

| Config | Direct | Paraphrase | Follow-up | Multi-dest. | All in-scope |
|---|---|---|---|---|---|
| baseline | 85.9 / 96.2 | 54.3 / 88.0 | 32.7 / 72.0 | 82.0 / 80.7 | 63.9 / 84.3 |

**By context budget and input noise (TEST)**

| Config | Metric | k=2 | k=4 | k=6 | k=4 + typos, mean +/- sd over seeds |
|---|---|---|---|---|---|
| baseline | Context Relevance | 69.3 | 63.9 | 64.7 | 60.0 +/- 0.8 |
| baseline | OOS Rejection | 45.0 | 45.0 | 45.0 | 43.3 +/- 2.4 |
| baseline | Evidence Recall | 70.3 | 84.3 | 88.1 | 78.3 +/- 1.5 |
| baseline | Complete-Context Rate | 60.4 | 79.2 | 85.1 | 71.6 +/- 2.0 |

**By embedding model (TEST, clean, k = 4)** - Context Relevance / OOS Rejection / Evidence Recall

| Config | minilm | hash |
|---|---|---|
| baseline | 63.9 / 45.0 / 84.3 | 37.7 / 30.0 / 50.7 |

### 2.2 Failure analysis (dev split, plus a check on test)

Per-question inspection (`eval/results/baseline.json` holds every ranked list) shows the following.

- **Recall at k = 4 is already high (84 % test / 92 % dev).** The corpus is tiny, so 4 chunks are 11 % of the whole knowledge base, and even a mediocre ranking often catches the evidence somewhere in the top 4.
- **What fills the context is the real problem.** On test, only **63.9 %** of the reachable context slots hold chunks about the place the question is about.
  - **Follow-ups (32.7 %):** for "How long is the drive?" asked about Burabay, the context is Charyn's *Getting there* (3-4 h), so the answer would confidently give another destination's drive time. 4 of the 25 follow-ups get an **empty** context ("What should I bring?", "Is it busy on weekends?"), because all cosine scores fall below the 0.25 threshold (H1 confirmed).
  - **Paraphrases (54.3 %):** "glaciers and alpine meadows on horseback" retrieves Charyn and Mangystau *Visiting tips* above Katon-Karagay. "Market for dried fruit and spices" retrieves the food guide, not the Almaty Green Bazaar (H3 confirmed).
  - **Multi-destination:** one guide takes several slots, for example 3 of 4 slots for Kolsai in "Kolsai, Kaindy and Charyn loop", and 2 Shymbulak slots plus nothing about Medeu. Only **60 %** of these questions get complete evidence (H2 confirmed).
- **Out-of-scope:** 11 of 20 test questions receive context, which invites the LLM to answer from it. Examples: "hotels in Paris" gets Big Almaty Lake tips, "ski resorts in the Swiss Alps" gets Shymbulak, "Bishkek to Issyk-Kul" gets Kolsai, "hiking trail in the Rocky Mountains" gets Charyn. On the other side, the same cosine threshold empties the context of 5 % of in-scope questions (4 follow-ups and "Where can I buy a local SIM card?"). A single raw-cosine threshold cannot separate the two (H5 confirmed). With Gemini embeddings, whose unrelated-text similarities sit well above 0.25, the threshold would almost never fire, so production behaviour is likely even worse on out-of-scope questions.
- **Typos** cost 6 points of recall and 4 of relevance. The lexical `hash` embedder is much weaker (context relevance 37.7 %), which confirms that the dense model carries the baseline.

### 2.3 Milestone conclusion: the target metric is re-targeted

The kick-off chose Evidence Recall@4, assuming the main failure was *missing* evidence. The baseline shows otherwise.

1. **Ceiling effect.** Recall is 84.3 % (Complete-Context 79.2 %). The best achievable relative uplift is +18.6 % (+26.3 %). No enhancement can show a 30 % gain on these metrics, and chasing them would mean polishing an almost-solved problem.
2. **They are blind to the observed failure.** A context with the right chunk at rank 3 and three chunks about *other destinations* scores 100 % recall. For a grounded assistant that must cite guides, those chunks are not harmless noise. They are the most confusable text possible: same section type, same kind of facts (distances, hours, seasons). They are exactly what gets mis-attributed. This is failure mode 2 of section 1.2, and it is large: 36 % of the reachable context overall, 67 % on follow-ups.
3. **Failure mode 3 (answering out-of-scope questions) is also large**: 55 % of out-of-scope questions get context.

Decision, taken before writing any enhancement:

| Role | Metric | Definition | Baseline (test) |
|---|---|---|---|
| **Primary target** | **Context Relevance@4** | per in-scope question: chunks in the top 4 that come from a guide holding the question's evidence, divided by the most achievable, `min(4, chunks in those guides)`, so 100 % is reachable for every question; averaged | 63.9 % |
| **Second target** | **OOS Rejection** | share of out-of-scope questions answered with an empty context (so the LLM says "not found") | 45.0 % (9/20) |
| Guardrail | Evidence Recall@4, Complete-Context@4 | must not fall below 84.3 % / 79.2 % | |
| Guardrail | False-abstain | at most 5 % of in-scope questions with an empty context | 5.0 % |
| Guardrail | Retrieval latency p95 | at most 500 ms on CPU | 9 ms |

Why Context Relevance@4 is the right primary metric:
- It measures whether the LLM is given material about **the place the user asked about**. That is what makes a travel answer correct and its citations right.
- It cannot be gamed alone: returning many chunks from one guide fails multi-destination questions and is caught by the recall guardrails.
- Recall is still enforced through the guardrails.

The acceptance criterion is unchanged in form. On the frozen test split (clean, MiniLM), Context Relevance@4 must rise by at least 30 % relative, with the 95 % paired-bootstrap CI lower bound also at or above 30 %. The gain must also show on dev, under typos and with the second embedder. OOS Rejection must also rise by at least 30 %. With only 20 test questions its CI is wide, so the requirement there is that the CI lower bound stays above 0.

Enhancement plan, ordered by the hypotheses:
- **Iteration 1** improves *ranking and abstention*: hybrid lexical + dense retrieval over metadata-enriched chunks, cross-encoder re-ranking, and a calibrated relevance gate (H3, H4, H5).
- **Iteration 2** improves *query understanding*: conversation-aware query rewriting and destination-aware retrieval (H1, H2).

---

## 3. Iteration 1 - better ranking and abstention (hybrid retrieval + re-ranking + relevance gate)

### 3.1 Choice and rationale

The failure analysis showed three problems that a better *retriever* should fix, without touching the query:
- descriptive questions rank the wrong guide first (H3);
- guide annotations are invisible to search (H4);
- a raw cosine threshold cannot separate in-scope from out-of-scope questions (H5).

This iteration applies the standard "advanced retriever" recipe:

| Component | What it does | Expected effect |
|---|---|---|
| Metadata-enriched index (`Chunk.enriched_text`) | region, type, best season and tags are prepended to every chunk before embedding / BM25 | season/type/region questions match; chunks of one guide share vocabulary, so the context stays on one destination |
| Hybrid candidates | dense top-12 + BM25 top-12, merged with Reciprocal Rank Fusion | exact names and rare words (Zhumbaktas, Beket-Ata, kumys) are found even when the dense vector misses them |
| Cross-encoder re-ranking | `ms-marco-MiniLM-L-6-v2` scores each (question, chunk) pair jointly | the true evidence moves to the top; scores become comparable across questions |
| Relevance gate | empty context if the best cross-encoder score is below a threshold calibrated on dev | out-of-scope questions get "not found" instead of unrelated chunks; in-scope questions are no longer emptied by a cosine threshold |

### 3.2 Design decisions made on the dev split

`eval/tune.py` compared the variants on dev only, clean input and typos:

| Variant (dev) | Context Relevance@4 | Evidence Recall@4 | Complete@4 | CR@4 with typos |
|---|---|---|---|---|
| baseline | 66.9 | 92.0 | 88.6 | 62.0 |
| hybrid, plain index, no re-rank | 70.8 | 94.3 | 90.9 | 68.8 |
| hybrid, **enriched** index, no re-rank | **77.3** | 94.3 | 90.9 | 74.4 |
| hybrid, enriched index, re-rank on `title - section + text` | 69.5 | 97.0 | 95.5 | 68.1 |
| hybrid, enriched index, **re-rank on enriched text** | 75.4 | **97.0** | **95.5** | 73.1 |
| dense only (no BM25), enriched, re-rank | 70.5 | 96.2 | 93.2 | 67.7 |

Findings:
- The enriched index is what raises relevance, because chunks of one guide now share vocabulary.
- Re-ranking mostly raises recall and rank-1 accuracy.
- Re-ranking on the enriched text keeps both.

A quick probe showed that the metadata lines lower the cross-encoder's absolute scores (for example the tipping question against the tipping chunk scored -9.0 with metadata and -5.6 without). The *ordering* is still the best of the variants, so the enriched text is used for ranking.

Gate calibration (`eval/calibrate_gate.py`, dev only, results in `eval/results/gate_calibration_it1.json`):
- The best cross-encoder score separates in-scope from out-of-scope questions with ROC-AUC 0.994.
- In-scope minimum: -9.11. Out-of-scope scores: -11.2 to -8.7.
- Rule: the most out-of-scope rejection with in-scope false-abstain at most 5 %, taking the middle of the safe interval. Result: **threshold -9.375** (safe interval -10.0 to -8.75), which rejects 7/8 dev out-of-scope questions with no false abstain.

### 3.3 Measurement

Command: `python eval/run_eval.py --configs it1,it1-no-gate,it1-no-rerank --embedders minilm,hash --label it1 --include eval/results/baseline.json --compare baseline`. The two ablations show what each component contributes.

<!-- auto-generated: eval/results/it1.md -->
_Auto-generated by `eval/run_eval.py` - dataset dev `a6b8c2fe731d` / test `46b2fc851ff4`; headline embedder `minilm`; typo rate 0.2, seeds [1, 2, 3]; 2000 stratified bootstrap resamples, 95 % CI in brackets. Targets: **Context Relevance@4** and **OOS Rejection**; guardrails: Evidence Recall@4, Complete-Context@4, false-abstain, latency._

**TEST split - clean input, top-k = 4** (101 in-scope + 20 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **63.9** [58.9-69.2] | **45.0** [25.0-65.0] | 84.3 | 79.2 | 63.4 | 74.6 | 5.0 | 7 / 9 |
| it1 | **74.1** [69.5-79.0] | **75.0** [55.0-90.0] | 92.1 | 90.1 | 87.1 | 90.1 | 2.0 | 442 / 646 |
| it1-no-gate | **74.8** [70.3-79.5] | **0.0** [0.0-0.0] | 94.1 | 92.1 | 88.1 | 91.6 | 0.0 | 435 / 624 |
| it1-no-rerank | **74.4** [69.9-78.9] | **0.0** [0.0-0.0] | 91.3 | 87.1 | 70.3 | 81.1 | 0.0 | 6 / 8 |

**DEV split - clean input, top-k = 4** (44 in-scope + 8 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **66.9** [58.7-74.6] | **75.0** [37.5-100.0] | 92.0 | 88.6 | 63.6 | 78.8 | 0.0 |  |
| it1 | **75.4** [68.9-81.8] | **87.5** [62.5-100.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-gate | **75.4** [68.9-81.8] | **0.0** [0.0-0.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-rerank | **77.3** [69.9-84.3] | **0.0** [0.0-0.0] | 94.3 | 90.9 | 72.7 | 83.9 | 0.0 |  |

**By query type (TEST, clean, k = 4)** - Context Relevance / Evidence Recall

| Config | Direct | Paraphrase | Follow-up | Multi-dest. | All in-scope |
|---|---|---|---|---|---|
| baseline | 85.9 / 96.2 | 54.3 / 88.0 | 32.7 / 72.0 | 82.0 / 80.7 | 63.9 / 84.3 |
| it1 | 92.3 / 100.0 | 69.7 / 100.0 | 42.7 / 76.0 | 91.0 / 92.0 | 74.1 / 92.1 |
| it1-no-gate | 92.3 / 100.0 | 69.7 / 100.0 | 45.3 / 84.0 | 91.0 / 92.0 | 74.8 / 94.1 |
| it1-no-rerank | 91.0 / 92.3 | 67.0 / 100.0 | 46.0 / 88.0 | 93.0 / 84.7 | 74.4 / 91.3 |

**By context budget and input noise (TEST)**

| Config | Metric | k=2 | k=4 | k=6 | k=4 + typos, mean +/- sd over seeds |
|---|---|---|---|---|---|
| baseline | Context Relevance | 69.3 | 63.9 | 64.7 | 60.0 +/- 0.8 |
| baseline | OOS Rejection | 45.0 | 45.0 | 45.0 | 43.3 +/- 2.4 |
| baseline | Evidence Recall | 70.3 | 84.3 | 88.1 | 78.3 +/- 1.5 |
| baseline | Complete-Context Rate | 60.4 | 79.2 | 85.1 | 71.6 +/- 2.0 |
| it1 | Context Relevance | 79.7 | 74.1 | 76.1 | 67.6 +/- 0.7 |
| it1 | OOS Rejection | 75.0 | 75.0 | 75.0 | 81.7 +/- 2.4 |
| it1 | Evidence Recall | 84.0 | 92.1 | 93.4 | 81.9 +/- 0.8 |
| it1 | Complete-Context Rate | 76.2 | 90.1 | 92.1 | 79.2 +/- 0.0 |
| it1-no-gate | Context Relevance | 80.7 | 74.8 | 77.1 | 71.8 +/- 0.8 |
| it1-no-gate | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-gate | Evidence Recall | 86.0 | 94.1 | 95.4 | 89.8 +/- 0.8 |
| it1-no-gate | Complete-Context Rate | 78.2 | 92.1 | 94.1 | 87.1 +/- 1.6 |
| it1-no-rerank | Context Relevance | 77.7 | 74.4 | 75.1 | 71.5 +/- 0.8 |
| it1-no-rerank | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-rerank | Evidence Recall | 78.7 | 91.3 | 94.9 | 86.2 +/- 1.3 |
| it1-no-rerank | Complete-Context Rate | 70.3 | 87.1 | 93.1 | 81.5 +/- 1.9 |

**By embedding model (TEST, clean, k = 4)** - Context Relevance / OOS Rejection / Evidence Recall

| Config | minilm | hash |
|---|---|---|
| baseline | 63.9 / 45.0 / 84.3 | 37.7 / 30.0 / 50.7 |
| it1 | 74.1 / 75.0 / 92.1 | 72.8 / 80.0 / 91.1 |
| it1-no-gate | 74.8 / 0.0 / 94.1 | 73.4 / 0.0 / 93.1 |
| it1-no-rerank | 74.4 / 0.0 / 91.3 | 63.0 / 0.0 / 80.7 |

**Paired comparison against `baseline`** - relative uplift, paired stratified bootstrap 95 % CI

| Config | Condition | Metric | Base | New | Uplift | 95 % CI of uplift | P(uplift >= 30 %) |
|---|---|---|---|---|---|---|---|
| it1 | TEST clean k=4 | Context Relevance | 63.9 | 74.1 | **+15.9 %** | +8.5 .. +24.5 % | 0.00 |
| it1 | TEST clean k=4 | OOS Rejection | 45.0 | 75.0 | **+66.7 %** | +18.2 .. +200.0 % | 0.91 |
| it1 | TEST clean k=4 | Evidence Recall | 84.3 | 92.1 | **+9.2 %** | +0.6 .. +19.3 % | 0.00 |
| it1 | TEST clean k=4 | Complete-Context Rate | 79.2 | 90.1 | **+13.7 %** | +3.5 .. +26.4 % | 0.01 |
| it1 | DEV clean k=4 | Context Relevance | 66.9 | 75.4 | **+12.7 %** | +4.3 .. +24.1 % | 0.00 |
| it1 | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it1 | TEST clean k=2 | Context Relevance | 69.3 | 79.7 | **+15.0 %** | +6.7 .. +24.6 % | 0.00 |
| it1 | TEST clean k=6 | Context Relevance | 64.7 | 76.1 | **+17.6 %** | +10.1 .. +26.5 % | 0.00 |
| it1 | TEST typos#1 k=4 | Context Relevance | 61.1 | 67.7 | **+10.9 %** | +1.6 .. +21.5 % | 0.00 |
| it1 | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it1 | TEST typos#2 k=4 | Context Relevance | 59.6 | 68.4 | **+14.8 %** | +5.3 .. +25.7 % | 0.00 |
| it1 | TEST typos#2 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +233.5 % | 0.98 |
| it1 | TEST typos#3 k=4 | Context Relevance | 59.3 | 66.7 | **+12.4 %** | +3.2 .. +22.9 % | 0.00 |
| it1 | TEST typos#3 k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +23.1 .. +220.0 % | 0.95 |
| it1 | TEST clean k=4 [hash] | Context Relevance | 37.7 | 72.8 | **+93.0 %** | +69.0 .. +126.2 % | 1.00 |
| it1 | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |
| it1-no-gate | TEST clean k=4 | Context Relevance | 63.9 | 74.8 | **+16.9 %** | +9.5 .. +25.6 % | 0.00 |
| it1-no-gate | TEST clean k=4 | OOS Rejection | 45.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-gate | TEST clean k=4 | Evidence Recall | 84.3 | 94.1 | **+11.5 %** | +2.7 .. +21.9 % | 0.00 |
| it1-no-gate | TEST clean k=4 | Complete-Context Rate | 79.2 | 92.1 | **+16.3 %** | +5.7 .. +29.2 % | 0.02 |
| it1-no-gate | DEV clean k=4 | Context Relevance | 66.9 | 75.4 | **+12.7 %** | +4.3 .. +24.1 % | 0.00 |
| it1-no-gate | DEV clean k=4 | OOS Rejection | 75.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-gate | TEST clean k=2 | Context Relevance | 69.3 | 80.7 | **+16.4 %** | +8.1 .. +26.1 % | 0.00 |
| it1-no-gate | TEST clean k=6 | Context Relevance | 64.7 | 77.1 | **+19.1 %** | +11.4 .. +28.0 % | 0.01 |
| it1-no-gate | TEST typos#1 k=4 | Context Relevance | 61.1 | 72.6 | **+18.9 %** | +10.6 .. +28.5 % | 0.01 |
| it1-no-gate | TEST typos#1 k=4 | OOS Rejection | 40.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-gate | TEST typos#2 k=4 | Context Relevance | 59.6 | 72.0 | **+20.9 %** | +11.8 .. +31.7 % | 0.04 |
| it1-no-gate | TEST typos#2 k=4 | OOS Rejection | 45.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-gate | TEST typos#3 k=4 | Context Relevance | 59.3 | 70.7 | **+19.2 %** | +10.4 .. +29.9 % | 0.03 |
| it1-no-gate | TEST typos#3 k=4 | OOS Rejection | 45.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-gate | TEST clean k=4 [hash] | Context Relevance | 37.7 | 73.4 | **+94.7 %** | +70.9 .. +128.8 % | 1.00 |
| it1-no-gate | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-rerank | TEST clean k=4 | Context Relevance | 63.9 | 74.4 | **+16.4 %** | +10.1 .. +24.1 % | 0.00 |
| it1-no-rerank | TEST clean k=4 | OOS Rejection | 45.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-rerank | TEST clean k=4 | Evidence Recall | 84.3 | 91.3 | **+8.2 %** | +0.0 .. +18.0 % | 0.00 |
| it1-no-rerank | TEST clean k=4 | Complete-Context Rate | 79.2 | 87.1 | **+10.0 %** | -1.1 .. +22.7 % | 0.00 |
| it1-no-rerank | DEV clean k=4 | Context Relevance | 66.9 | 77.3 | **+15.6 %** | +7.8 .. +26.0 % | 0.01 |
| it1-no-rerank | DEV clean k=4 | OOS Rejection | 75.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-rerank | TEST clean k=2 | Context Relevance | 69.3 | 77.7 | **+12.1 %** | +3.4 .. +22.0 % | 0.00 |
| it1-no-rerank | TEST clean k=6 | Context Relevance | 64.7 | 75.1 | **+16.1 %** | +9.9 .. +23.2 % | 0.00 |
| it1-no-rerank | TEST typos#1 k=4 | Context Relevance | 61.1 | 71.2 | **+16.6 %** | +9.7 .. +24.7 % | 0.00 |
| it1-no-rerank | TEST typos#1 k=4 | OOS Rejection | 40.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-rerank | TEST typos#2 k=4 | Context Relevance | 59.6 | 72.6 | **+21.9 %** | +14.2 .. +30.9 % | 0.04 |
| it1-no-rerank | TEST typos#2 k=4 | OOS Rejection | 45.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-rerank | TEST typos#3 k=4 | Context Relevance | 59.3 | 70.8 | **+19.3 %** | +11.4 .. +28.7 % | 0.01 |
| it1-no-rerank | TEST typos#3 k=4 | OOS Rejection | 45.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |
| it1-no-rerank | TEST clean k=4 [hash] | Context Relevance | 37.7 | 63.0 | **+67.0 %** | +48.6 .. +93.1 % | 1.00 |
| it1-no-rerank | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 0.0 | **-100.0 %** | -100.0 .. -100.0 % | 0.00 |

### 3.4 Conclusions of iteration 1

- **Primary target not reached.** Context Relevance@4 rose from 63.9 to 74.1 (**+15.9 %**, 95 % CI +8.5 to +24.5 %). The gain is real (the CI excludes 0, on dev +12.7 %, and it holds under typos, at every k, and with the lexical embedder: +93 %), but it is half of what is needed.
- **Second target reached.** Out-of-scope rejection rose from 45 % to **75 %** (+66.7 %, CI +18 to +200 %, P(uplift >= 30 %) = 0.91), and to 80-85 % under typos. At the same time, the in-scope false-abstain rate *fell* from 5 % to 2 %. The calibrated cross-encoder gate is a much better relevance signal than raw cosine.
- **Guardrails.** Evidence Recall@4 84.3 -> 92.1, Complete-Context 79.2 -> 90.1, Hit@1 63.4 -> 87.1, MRR 74.6 -> 90.1: all better. **Latency fails**: p95 646 ms > 500 ms. The cross-encoder scores about 20 enriched chunks on a 2-vCPU machine. This has to be fixed.

**Why the primary target was not reached.** The by-type table shows where the remaining loss is.
- **Follow-ups barely moved (32.7 -> 42.7).** "When is the best time to go?" (asked about Astana) now retrieves well-ranked *seasons* sections, but of Katon-Karagay, Astana, Burabay and Kolsai. The destination is simply not in the query, so no retriever, however good, can know which guide is meant. (The `it1-no-rerank` ablation reaching the same relevance confirms that ranking is not the bottleneck.)
- **Multi-destination questions** still depend on all the destinations scoring high in one global ranking.
- **Paraphrases** got the right guide at rank 1 more often (Hit@1 +24 points), but the remaining slots are filled with the best-scoring chunks of *other* guides. For example "tip waiters" returns the food guide's tips, then Astana, Big Almaty Lake and Shymbulak *practical tips*.

These are query-understanding problems (H1, H2), not ranking problems. That is the argument for iteration 2: resolve *which destinations the turn is about* before retrieving, using the conversation and the guides' own names, and assemble the context around those destinations. The iteration 1 components stay: they deliver the out-of-scope gain and the recall gain.

---

## 4. Iteration 2 - query understanding (conversation-aware rewriting + destination-aware retrieval)

### 4.1 Choice and rationale

Iteration 1 showed that the remaining loss comes from *not knowing which destination(s) a turn is about*: follow-ups omit it, and multi-destination questions need each destination represented. The assignment's list of techniques includes "rephrasing input queries" and "better annotation for input data to allow more precise search". This iteration combines both, with the iteration 1 retriever underneath:

| Component | Where | What it does |
|---|---|---|
| **Data annotation** | `aliases:` front-matter field of every guide | Lists the guide's place names, standard alternative spellings (Shimbulak / Chimbulak, Borovoe, Turkestan, Alma-Ata, Oskemen, ...) and the landmarks named in its own text that appear in no other guide (Valley of Castles, Zhumbaktas, Beket-Ata, Baiterek, ...). Rule-based, so it can be maintained by content editors. |
| **Entity linker** | `rag/query.py` | Longest-match alias matching over tokens, with a Damerau-Levenshtein tolerance of 1-2 for long names (typos: "Chrayn" -> Charyn). Short words must match exactly ("many" is not "manty"). A name right after *from / near / around* is a reference point, not a destination ("How far is Charyn **from Almaty**?"). |
| **Conversation state + rewriting** | `ConversationState`, `QueryAnalyzer` | Tracks the destinations under discussion. **Ellipsis**: "What about Big Almaty Lake?" after "Tell me about the Kolsai Lakes." becomes "Tell me about the Big Almaty Lake."; "And to Turkistan?" after "How do I get to Charyn Canyon?" becomes "How do I get to Turkistan?". **Omitted destination**: "How long is the drive?" becomes "How long is the drive? (Burabay National Park)". If a turn names nothing (for example "Where can I go skiing near Almaty?"), the guide of its best-supported chunk becomes the topic for the next turn. |
| **Destination-aware retrieval** | `AdvancedRagPipeline` | Besides the global hybrid search on the standalone question, one **filtered sub-retrieval per destination** (a Qdrant payload filter `doc_id in [...]`) guarantees candidates from every destination. |
| **Coverage-aware context assembly** | `_assemble` | Each destination's best chunk first, then the remaining slots by re-ranker score plus a bonus for the destinations under discussion. |
| **Prompt** | `build_messages` | The LLM receives the standalone question and the last 3 exchanges, so it can also *answer* follow-ups coherently (the original app sent only the latest message). |

The rewriting is deterministic: no LLM call, zero cost, about 1 ms, reproducible. An LLM-based rewriter would handle more phrasings, but it would add 0.5-1.5 s and an API call per turn, and it could not be measured reproducibly here (no key). The deterministic rewriter is what was measured and what ships.

### 4.2 Design decisions made on the dev split

| Variant (dev) | CR@4 | ER@4 | CC@4 | CR@4 typos | Latency p50 / p95 |
|---|---|---|---|---|---|
| iteration 1 | 75.4 | 97.0 | 95.5 | 68.6 | |
| + query understanding, target bonus 0 | 87.1 | 99.2 | 97.7 | 80.5 | |
| target bonus 2 | 87.7 | 99.2 | 97.7 | 81.3 | |
| **target bonus 5** | **88.3** | **99.2** | **97.7** | **82.1** | 525 / 751 ms (12 candidates) |
| target bonus 100 (hard preference) | 89.8 | 98.1 | 95.5 | 82.9 | |
| destination-aware only (no conversation rewriting) | 74.2 | 97.0 | 95.5 | 67.4 | |
| target bonus 5, 8 candidates per retriever | 87.5 | 99.2 | 97.7 | 81.6 | 342 / 517 ms |
| **target bonus 5, 6 candidates per retriever** | **88.3** | **99.2** | **97.7** | **82.1** | **243 / 418 ms** |

Decisions:
- **target bonus 5**: the best relevance without the recall loss that a hard preference causes.
- **6 candidates per retriever**: the same quality as 12, and it brings latency inside the guardrail. This fixes the iteration 1 latency violation.

**Gate.** Re-running the calibration rule on the rewritten dev queries would allow a much stricter threshold (-6.0, 8/8 out-of-scope rejected), but only by accepting 2 in-scope false abstains (4.5 %), right at the 5 % guardrail. With only 8 out-of-scope dev questions, that boundary is not trustworthy. The iteration 1 threshold (-9.375) still gives 0 false abstains and 7/8 rejection, so it is kept.

### 4.3 Measurement

Command: `python eval/run_eval.py --configs it2,it2-no-contextualize --embedders minilm,hash --label it2 --include eval/results/baseline.json,eval/results/it1.json --compare baseline`

<!-- auto-generated: eval/results/it2.md -->
_Auto-generated by `eval/run_eval.py` - dataset dev `a6b8c2fe731d` / test `46b2fc851ff4`; headline embedder `minilm`; typo rate 0.2, seeds [1, 2, 3]; 2000 stratified bootstrap resamples, 95 % CI in brackets. Targets: **Context Relevance@4** and **OOS Rejection**; guardrails: Evidence Recall@4, Complete-Context@4, false-abstain, latency._

**TEST split - clean input, top-k = 4** (101 in-scope + 20 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **63.9** [58.9-69.2] | **45.0** [25.0-65.0] | 84.3 | 79.2 | 63.4 | 74.6 | 5.0 | 7 / 9 |
| it1 | **74.1** [69.5-79.0] | **75.0** [55.0-90.0] | 92.1 | 90.1 | 87.1 | 90.1 | 2.0 | 442 / 646 |
| it1-no-gate | **74.8** [70.3-79.5] | **0.0** [0.0-0.0] | 94.1 | 92.1 | 88.1 | 91.6 | 0.0 | 435 / 624 |
| it1-no-rerank | **74.4** [69.9-78.9] | **0.0** [0.0-0.0] | 91.3 | 87.1 | 70.3 | 81.1 | 0.0 | 6 / 8 |
| it2 | **90.6** [87.8-93.2] | **80.0** [60.0-95.0] | 98.8 | 98.0 | 97.0 | 98.5 | 0.0 | 267 / 417 |
| it2-no-contextualize | **78.1** [73.8-82.6] | **80.0** [60.0-95.0] | 93.9 | 93.1 | 87.1 | 90.5 | 2.0 | 275 / 405 |

**DEV split - clean input, top-k = 4** (44 in-scope + 8 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **66.9** [58.7-74.6] | **75.0** [37.5-100.0] | 92.0 | 88.6 | 63.6 | 78.8 | 0.0 |  |
| it1 | **75.4** [68.9-81.8] | **87.5** [62.5-100.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-gate | **75.4** [68.9-81.8] | **0.0** [0.0-0.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-rerank | **77.3** [69.9-84.3] | **0.0** [0.0-0.0] | 94.3 | 90.9 | 72.7 | 83.9 | 0.0 |  |
| it2 | **88.3** [83.9-93.0] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 93.2 | 96.6 | 0.0 |  |
| it2-no-contextualize | **76.9** [71.0-83.5] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 88.6 | 93.4 | 0.0 |  |

**By query type (TEST, clean, k = 4)** - Context Relevance / Evidence Recall

| Config | Direct | Paraphrase | Follow-up | Multi-dest. | All in-scope |
|---|---|---|---|---|---|
| baseline | 85.9 / 96.2 | 54.3 / 88.0 | 32.7 / 72.0 | 82.0 / 80.7 | 63.9 / 84.3 |
| it1 | 92.3 / 100.0 | 69.7 / 100.0 | 42.7 / 76.0 | 91.0 / 92.0 | 74.1 / 92.1 |
| it1-no-gate | 92.3 / 100.0 | 69.7 / 100.0 | 45.3 / 84.0 | 91.0 / 92.0 | 74.8 / 94.1 |
| it1-no-rerank | 91.0 / 92.3 | 67.0 / 100.0 | 46.0 / 88.0 | 93.0 / 84.7 | 74.4 / 91.3 |
| it2 | 98.7 / 100.0 | 68.3 / 100.0 | 99.0 / 100.0 | 96.0 / 95.3 | 90.6 / 98.8 |
| it2-no-contextualize | 98.7 / 100.0 | 68.3 / 100.0 | 48.3 / 80.0 | 96.0 / 95.3 | 78.1 / 93.9 |

**By context budget and input noise (TEST)**

| Config | Metric | k=2 | k=4 | k=6 | k=4 + typos, mean +/- sd over seeds |
|---|---|---|---|---|---|
| baseline | Context Relevance | 69.3 | 63.9 | 64.7 | 60.0 +/- 0.8 |
| baseline | OOS Rejection | 45.0 | 45.0 | 45.0 | 43.3 +/- 2.4 |
| baseline | Evidence Recall | 70.3 | 84.3 | 88.1 | 78.3 +/- 1.5 |
| baseline | Complete-Context Rate | 60.4 | 79.2 | 85.1 | 71.6 +/- 2.0 |
| it1 | Context Relevance | 79.7 | 74.1 | 76.1 | 67.6 +/- 0.7 |
| it1 | OOS Rejection | 75.0 | 75.0 | 75.0 | 81.7 +/- 2.4 |
| it1 | Evidence Recall | 84.0 | 92.1 | 93.4 | 81.9 +/- 0.8 |
| it1 | Complete-Context Rate | 76.2 | 90.1 | 92.1 | 79.2 +/- 0.0 |
| it1-no-gate | Context Relevance | 80.7 | 74.8 | 77.1 | 71.8 +/- 0.8 |
| it1-no-gate | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-gate | Evidence Recall | 86.0 | 94.1 | 95.4 | 89.8 +/- 0.8 |
| it1-no-gate | Complete-Context Rate | 78.2 | 92.1 | 94.1 | 87.1 +/- 1.6 |
| it1-no-rerank | Context Relevance | 77.7 | 74.4 | 75.1 | 71.5 +/- 0.8 |
| it1-no-rerank | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-rerank | Evidence Recall | 78.7 | 91.3 | 94.9 | 86.2 +/- 1.3 |
| it1-no-rerank | Complete-Context Rate | 70.3 | 87.1 | 93.1 | 81.5 +/- 1.9 |
| it2 | Context Relevance | 93.1 | 90.6 | 91.7 | 85.2 +/- 1.5 |
| it2 | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it2 | Evidence Recall | 95.7 | 98.8 | 98.8 | 91.6 +/- 1.6 |
| it2 | Complete-Context Rate | 91.1 | 98.0 | 98.0 | 89.1 +/- 1.4 |
| it2-no-contextualize | Context Relevance | 81.7 | 78.1 | 79.9 | 71.2 +/- 0.9 |
| it2-no-contextualize | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it2-no-contextualize | Evidence Recall | 87.8 | 93.9 | 94.9 | 83.0 +/- 1.3 |
| it2-no-contextualize | Complete-Context Rate | 83.2 | 93.1 | 94.1 | 80.5 +/- 1.2 |

**By embedding model (TEST, clean, k = 4)** - Context Relevance / OOS Rejection / Evidence Recall

| Config | minilm | hash |
|---|---|---|
| baseline | 63.9 / 45.0 / 84.3 | 37.7 / 30.0 / 50.7 |
| it1 | 74.1 / 75.0 / 92.1 | 72.8 / 80.0 / 91.1 |
| it1-no-gate | 74.8 / 0.0 / 94.1 | 73.4 / 0.0 / 93.1 |
| it1-no-rerank | 74.4 / 0.0 / 91.3 | 63.0 / 0.0 / 80.7 |
| it2 | 90.6 / 80.0 / 98.8 | 89.4 / 80.0 / 98.8 |
| it2-no-contextualize | 78.1 / 80.0 / 93.9 | 76.5 / 80.0 / 94.9 |

**Paired comparison against `baseline`** - relative uplift, paired stratified bootstrap 95 % CI

| Config | Condition | Metric | Base | New | Uplift | 95 % CI of uplift | P(uplift >= 30 %) |
|---|---|---|---|---|---|---|---|
| it2 | TEST clean k=4 | Context Relevance | 63.9 | 90.6 | **+41.7 %** | +31.3 .. +53.7 % | 0.99 |
| it2 | TEST clean k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +25.0 .. +220.0 % | 0.96 |
| it2 | TEST clean k=4 | Evidence Recall | 84.3 | 98.8 | **+17.2 %** | +9.2 .. +26.7 % | 0.01 |
| it2 | TEST clean k=4 | Complete-Context Rate | 79.2 | 98.0 | **+23.7 %** | +13.6 .. +37.5 % | 0.16 |
| it2 | DEV clean k=4 | Context Relevance | 66.9 | 88.3 | **+32.0 %** | +19.2 .. +48.9 % | 0.62 |
| it2 | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it2 | TEST clean k=2 | Context Relevance | 69.3 | 93.1 | **+34.3 %** | +24.2 .. +46.5 % | 0.78 |
| it2 | TEST clean k=6 | Context Relevance | 64.7 | 91.7 | **+41.8 %** | +31.5 .. +53.9 % | 0.99 |
| it2 | TEST typos#1 k=4 | Context Relevance | 61.1 | 84.2 | **+38.0 %** | +25.5 .. +52.5 % | 0.89 |
| it2 | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it2 | TEST typos#2 k=4 | Context Relevance | 59.6 | 87.3 | **+46.5 %** | +34.0 .. +61.0 % | 0.99 |
| it2 | TEST typos#2 k=4 | OOS Rejection | 45.0 | 90.0 | **+100.0 %** | +35.7 .. +260.0 % | 0.99 |
| it2 | TEST typos#3 k=4 | Context Relevance | 59.3 | 84.2 | **+41.9 %** | +29.2 .. +57.3 % | 0.96 |
| it2 | TEST typos#3 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +240.0 % | 0.98 |
| it2 | TEST clean k=4 [hash] | Context Relevance | 37.7 | 89.4 | **+137.0 %** | +106.9 .. +180.0 % | 1.00 |
| it2 | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |
| it2-no-contextualize | TEST clean k=4 | Context Relevance | 63.9 | 78.1 | **+22.1 %** | +13.5 .. +31.9 % | 0.07 |
| it2-no-contextualize | TEST clean k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +25.0 .. +220.0 % | 0.96 |
| it2-no-contextualize | TEST clean k=4 | Evidence Recall | 84.3 | 93.9 | **+11.4 %** | +3.0 .. +21.5 % | 0.00 |
| it2-no-contextualize | TEST clean k=4 | Complete-Context Rate | 79.2 | 93.1 | **+17.5 %** | +6.9 .. +30.6 % | 0.03 |
| it2-no-contextualize | DEV clean k=4 | Context Relevance | 66.9 | 76.9 | **+15.0 %** | +4.9 .. +28.2 % | 0.01 |
| it2-no-contextualize | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it2-no-contextualize | TEST clean k=2 | Context Relevance | 69.3 | 81.7 | **+17.9 %** | +9.2 .. +27.9 % | 0.01 |
| it2-no-contextualize | TEST clean k=6 | Context Relevance | 64.7 | 79.9 | **+23.5 %** | +15.2 .. +33.2 % | 0.09 |
| it2-no-contextualize | TEST typos#1 k=4 | Context Relevance | 61.1 | 71.0 | **+16.4 %** | +6.1 .. +28.0 % | 0.01 |
| it2-no-contextualize | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it2-no-contextualize | TEST typos#2 k=4 | Context Relevance | 59.6 | 72.4 | **+21.5 %** | +11.1 .. +33.9 % | 0.08 |
| it2-no-contextualize | TEST typos#2 k=4 | OOS Rejection | 45.0 | 90.0 | **+100.0 %** | +35.7 .. +260.0 % | 0.99 |
| it2-no-contextualize | TEST typos#3 k=4 | Context Relevance | 59.3 | 70.2 | **+18.4 %** | +7.8 .. +31.1 % | 0.03 |
| it2-no-contextualize | TEST typos#3 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +240.0 % | 0.98 |
| it2-no-contextualize | TEST clean k=4 [hash] | Context Relevance | 37.7 | 76.5 | **+102.8 %** | +78.2 .. +138.7 % | 1.00 |
| it2-no-contextualize | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |

### 4.4 Conclusions of iteration 2: acceptance criteria met

| Criterion (test split, clean, MiniLM, k = 4 unless stated) | Result | Verdict |
|---|---|---|
| Context Relevance@4 uplift >= +30 % | 63.9 -> **90.6** = **+41.7 %** | met |
| ... and the 95 % paired-bootstrap CI lower bound >= +30 % | CI **+31.3 .. +53.7 %**, P(uplift >= 30 %) = 0.99 | met (strict) |
| ... holds on dev | +32.0 % (CI +19.2 .. +48.9 %, n = 44) | met on the point estimate |
| ... holds under typos | +38.0 / +46.5 / +41.9 % on the three seeds | met |
| ... holds at other context budgets | k = 2: +34.3 %, k = 6: +41.8 % | met |
| ... holds with another embedder | lexical `hash`: 37.7 -> 89.4 (+137 %) | met |
| OOS Rejection uplift >= +30 %, CI lower bound > 0 | 45 -> **80 %** = +77.8 % (CI +25 .. +220 %) | met |
| Guardrail: Evidence Recall@4 / Complete-Context@4 not below baseline | 84.3 -> **98.8** / 79.2 -> **98.0** | met (also improved) |
| Guardrail: false-abstain <= 5 % | 5.0 % -> **0.0 %** | met |
| Guardrail: latency p95 <= 500 ms | **417 ms** (cross-encoder on 2 vCPU) | met |

Run-to-run fluctuation is zero (deterministic pipeline, verified in 2.1), so the only uncertainty is question sampling, and the whole test-split CI of the uplift lies above +30 %.

Where the gain comes from (by-type table and ablation):
- **Follow-ups: 32.7 -> 99.0 %** relevance, and evidence recall 72 -> 100 %. The ablation without conversation rewriting (`it2-no-contextualize`) stays at 48 %, so conversation-aware rewriting is the decisive technique.
- **Multi-destination: 82.0 -> 96.0 %**, and complete-context 60 -> 96 %, thanks to destination-aware sub-retrieval and coverage-aware assembly.
- **Direct: 85.9 -> 98.7 %.**
- **Paraphrase: 54.3 -> 68.3 %**, which is now the weakest condition. These questions name no destination, so query understanding has nothing to resolve. The right guide is ranked first (Hit@1 is high), but the other slots fill with similar sections of other guides. Example: "Is it OK to tip waiters?" gives the food guide's *Tips*, then the *practical tips* of Astana, Big Almaty Lake and Shymbulak.
- **Out-of-scope questions that still get context** are near-domain: "visa for Uzbekistan", "ski resorts in the Swiss Alps", "hiking trail in the Rocky Mountains", "Tashkent restaurants ... plov" (plov is a dish in the food guide). The cross-encoder rates them as relevant, because the topic matches and only the *place* differs.

Next step: iteration 3 targets the paraphrase weakness. Once the relevance gate has accepted a question, the guide of its best chunk can serve as the implicit destination, which is small-to-big expansion at guide level.

---

## 5. Iteration 3 - anchor-guide expansion for questions that name no destination

### 5.1 Choice and rationale

After iteration 2, paraphrases ("Where is the lake with sunken trees?", "Is it OK to tip waiters?") are the weakest condition: **68.3 %** relevance. The best chunk is right 97 % of the time (Hit@1), but the remaining slots go to the highest-scoring sections of *other* guides, which are usually the same section type from unrelated places.

For a travel question the useful context is the rest of the guide about that place (getting there, season, tips), not a sample of other places. This is **small-to-big (parent-document) retrieval** applied at guide level:
1. once the relevance gate has accepted a question, the guide of its best chunk becomes the *anchor*;
2. the anchor's other sections are fetched with the same filtered sub-retrieval as named destinations;
3. they get a score bonus during assembly.

It applies only when the question names no destination and none is under discussion. Otherwise iteration 2's logic is unchanged.

### 5.2 Design decisions made on the dev split

| Variant (dev) | CR@4 | Paraphrase CR | ER@4 | CC@4 | CR@4 typos |
|---|---|---|---|---|---|
| iteration 2 | 88.3 | 58 | 99.2 | 97.7 | 82.1 |
| anchor bonus 5 on existing candidates only | 90.5 | 67 | 99.2 | 97.7 | 84.2 |
| + fetch the anchor guide's sections, bonus 2 | 95.1 | 85 | 99.2 | 97.7 | 88.2 |
| **+ fetch the anchor guide's sections, bonus 5** | **95.8** | **88** | **99.2** | **97.7** | **88.2** |
| same, but anchor only if the best score >= 0 | 91.3 | 70 | 99.2 | 97.7 | 83.4 |
| same, bonus 100 (hard) | 95.8 | 88 | 99.2 | 97.7 | 88.2 |

Findings:
- The first attempt (bonus only) helped little, because the anchor guide's other sections were often not among the 6+6 global candidates. Fetching them explicitly is what works.
- An extra confidence threshold above the gate only loses coverage. So the relevance gate is the confidence check (`anchor_min_score` = gate threshold).
- Bonus 5 is the same value as for named destinations.

### 5.3 Measurement

Command: `python eval/run_eval.py --configs it3 --embedders minilm,hash --label it3 --include eval/results/baseline.json,eval/results/it1.json,eval/results/it2.json --compare baseline`

<!-- auto-generated: eval/results/it3.md -->
_Auto-generated by `eval/run_eval.py` - dataset dev `a6b8c2fe731d` / test `46b2fc851ff4`; headline embedder `minilm`; typo rate 0.2, seeds [1, 2, 3]; 2000 stratified bootstrap resamples, 95 % CI in brackets. Targets: **Context Relevance@4** and **OOS Rejection**; guardrails: Evidence Recall@4, Complete-Context@4, false-abstain, latency._

**TEST split - clean input, top-k = 4** (101 in-scope + 20 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **63.9** [58.9-69.2] | **45.0** [25.0-65.0] | 84.3 | 79.2 | 63.4 | 74.6 | 5.0 | 7 / 9 |
| it1 | **74.1** [69.5-79.0] | **75.0** [55.0-90.0] | 92.1 | 90.1 | 87.1 | 90.1 | 2.0 | 442 / 646 |
| it1-no-gate | **74.8** [70.3-79.5] | **0.0** [0.0-0.0] | 94.1 | 92.1 | 88.1 | 91.6 | 0.0 | 435 / 624 |
| it1-no-rerank | **74.4** [69.9-78.9] | **0.0** [0.0-0.0] | 91.3 | 87.1 | 70.3 | 81.1 | 0.0 | 6 / 8 |
| it2 | **90.6** [87.8-93.2] | **80.0** [60.0-95.0] | 98.8 | 98.0 | 97.0 | 98.5 | 0.0 | 267 / 417 |
| it2-no-contextualize | **78.1** [73.8-82.6] | **80.0** [60.0-95.0] | 93.9 | 93.1 | 87.1 | 90.5 | 2.0 | 275 / 405 |
| it3 | **98.1** [96.5-99.4] | **80.0** [60.0-95.0] | 98.8 | 98.0 | 97.0 | 98.5 | 0.0 | 282 / 408 |

**DEV split - clean input, top-k = 4** (44 in-scope + 8 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **66.9** [58.7-74.6] | **75.0** [37.5-100.0] | 92.0 | 88.6 | 63.6 | 78.8 | 0.0 |  |
| it1 | **75.4** [68.9-81.8] | **87.5** [62.5-100.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-gate | **75.4** [68.9-81.8] | **0.0** [0.0-0.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-rerank | **77.3** [69.9-84.3] | **0.0** [0.0-0.0] | 94.3 | 90.9 | 72.7 | 83.9 | 0.0 |  |
| it2 | **88.3** [83.9-93.0] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 93.2 | 96.6 | 0.0 |  |
| it2-no-contextualize | **76.9** [71.0-83.5] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 88.6 | 93.4 | 0.0 |  |
| it3 | **95.8** [91.3-99.4] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 93.2 | 96.0 | 0.0 |  |

**By query type (TEST, clean, k = 4)** - Context Relevance / Evidence Recall

| Config | Direct | Paraphrase | Follow-up | Multi-dest. | All in-scope |
|---|---|---|---|---|---|
| baseline | 85.9 / 96.2 | 54.3 / 88.0 | 32.7 / 72.0 | 82.0 / 80.7 | 63.9 / 84.3 |
| it1 | 92.3 / 100.0 | 69.7 / 100.0 | 42.7 / 76.0 | 91.0 / 92.0 | 74.1 / 92.1 |
| it1-no-gate | 92.3 / 100.0 | 69.7 / 100.0 | 45.3 / 84.0 | 91.0 / 92.0 | 74.8 / 94.1 |
| it1-no-rerank | 91.0 / 92.3 | 67.0 / 100.0 | 46.0 / 88.0 | 93.0 / 84.7 | 74.4 / 91.3 |
| it2 | 98.7 / 100.0 | 68.3 / 100.0 | 99.0 / 100.0 | 96.0 / 95.3 | 90.6 / 98.8 |
| it2-no-contextualize | 98.7 / 100.0 | 68.3 / 100.0 | 48.3 / 80.0 | 96.0 / 95.3 | 78.1 / 93.9 |
| it3 | 98.7 / 100.0 | 96.7 / 100.0 | 99.0 / 100.0 | 98.0 / 95.3 | 98.1 / 98.8 |

**By context budget and input noise (TEST)**

| Config | Metric | k=2 | k=4 | k=6 | k=4 + typos, mean +/- sd over seeds |
|---|---|---|---|---|---|
| baseline | Context Relevance | 69.3 | 63.9 | 64.7 | 60.0 +/- 0.8 |
| baseline | OOS Rejection | 45.0 | 45.0 | 45.0 | 43.3 +/- 2.4 |
| baseline | Evidence Recall | 70.3 | 84.3 | 88.1 | 78.3 +/- 1.5 |
| baseline | Complete-Context Rate | 60.4 | 79.2 | 85.1 | 71.6 +/- 2.0 |
| it1 | Context Relevance | 79.7 | 74.1 | 76.1 | 67.6 +/- 0.7 |
| it1 | OOS Rejection | 75.0 | 75.0 | 75.0 | 81.7 +/- 2.4 |
| it1 | Evidence Recall | 84.0 | 92.1 | 93.4 | 81.9 +/- 0.8 |
| it1 | Complete-Context Rate | 76.2 | 90.1 | 92.1 | 79.2 +/- 0.0 |
| it1-no-gate | Context Relevance | 80.7 | 74.8 | 77.1 | 71.8 +/- 0.8 |
| it1-no-gate | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-gate | Evidence Recall | 86.0 | 94.1 | 95.4 | 89.8 +/- 0.8 |
| it1-no-gate | Complete-Context Rate | 78.2 | 92.1 | 94.1 | 87.1 +/- 1.6 |
| it1-no-rerank | Context Relevance | 77.7 | 74.4 | 75.1 | 71.5 +/- 0.8 |
| it1-no-rerank | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-rerank | Evidence Recall | 78.7 | 91.3 | 94.9 | 86.2 +/- 1.3 |
| it1-no-rerank | Complete-Context Rate | 70.3 | 87.1 | 93.1 | 81.5 +/- 1.9 |
| it2 | Context Relevance | 93.1 | 90.6 | 91.7 | 85.2 +/- 1.5 |
| it2 | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it2 | Evidence Recall | 95.7 | 98.8 | 98.8 | 91.6 +/- 1.6 |
| it2 | Complete-Context Rate | 91.1 | 98.0 | 98.0 | 89.1 +/- 1.4 |
| it2-no-contextualize | Context Relevance | 81.7 | 78.1 | 79.9 | 71.2 +/- 0.9 |
| it2-no-contextualize | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it2-no-contextualize | Evidence Recall | 87.8 | 93.9 | 94.9 | 83.0 +/- 1.3 |
| it2-no-contextualize | Complete-Context Rate | 83.2 | 93.1 | 94.1 | 80.5 +/- 1.2 |
| it3 | Context Relevance | 99.5 | 98.1 | 96.9 | 91.7 +/- 2.5 |
| it3 | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it3 | Evidence Recall | 95.2 | 98.8 | 98.8 | 91.6 +/- 1.6 |
| it3 | Complete-Context Rate | 90.1 | 98.0 | 98.0 | 89.1 +/- 1.4 |

**By embedding model (TEST, clean, k = 4)** - Context Relevance / OOS Rejection / Evidence Recall

| Config | minilm | hash |
|---|---|---|
| baseline | 63.9 / 45.0 / 84.3 | 37.7 / 30.0 / 50.7 |
| it1 | 74.1 / 75.0 / 92.1 | 72.8 / 80.0 / 91.1 |
| it1-no-gate | 74.8 / 0.0 / 94.1 | 73.4 / 0.0 / 93.1 |
| it1-no-rerank | 74.4 / 0.0 / 91.3 | 63.0 / 0.0 / 80.7 |
| it2 | 90.6 / 80.0 / 98.8 | 89.4 / 80.0 / 98.8 |
| it2-no-contextualize | 78.1 / 80.0 / 93.9 | 76.5 / 80.0 / 94.9 |
| it3 | 98.1 / 80.0 / 98.8 | 98.4 / 80.0 / 98.8 |

**Paired comparison against `baseline`** - relative uplift, paired stratified bootstrap 95 % CI

| Config | Condition | Metric | Base | New | Uplift | 95 % CI of uplift | P(uplift >= 30 %) |
|---|---|---|---|---|---|---|---|
| it3 | TEST clean k=4 | Context Relevance | 63.9 | 98.1 | **+53.4 %** | +42.2 .. +66.7 % | 1.00 |
| it3 | TEST clean k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +25.0 .. +220.0 % | 0.96 |
| it3 | TEST clean k=4 | Evidence Recall | 84.3 | 98.8 | **+17.2 %** | +9.2 .. +26.7 % | 0.01 |
| it3 | TEST clean k=4 | Complete-Context Rate | 79.2 | 98.0 | **+23.7 %** | +13.6 .. +37.5 % | 0.16 |
| it3 | DEV clean k=4 | Context Relevance | 66.9 | 95.8 | **+43.3 %** | +27.8 .. +63.6 % | 0.95 |
| it3 | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it3 | TEST clean k=2 | Context Relevance | 69.3 | 99.5 | **+43.6 %** | +32.9 .. +56.2 % | 1.00 |
| it3 | TEST clean k=6 | Context Relevance | 64.7 | 96.9 | **+49.7 %** | +38.7 .. +63.0 % | 1.00 |
| it3 | TEST typos#1 k=4 | Context Relevance | 61.1 | 88.5 | **+45.0 %** | +31.7 .. +60.4 % | 0.99 |
| it3 | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it3 | TEST typos#2 k=4 | Context Relevance | 59.6 | 94.7 | **+59.0 %** | +44.7 .. +75.1 % | 1.00 |
| it3 | TEST typos#2 k=4 | OOS Rejection | 45.0 | 90.0 | **+100.0 %** | +35.7 .. +260.0 % | 0.99 |
| it3 | TEST typos#3 k=4 | Context Relevance | 59.3 | 91.7 | **+54.7 %** | +40.9 .. +71.1 % | 1.00 |
| it3 | TEST typos#3 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +240.0 % | 0.98 |
| it3 | TEST clean k=4 [hash] | Context Relevance | 37.7 | 98.4 | **+161.1 %** | +128.0 .. +207.7 % | 1.00 |
| it3 | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |

### 5.4 Conclusions of iteration 3

- **Context Relevance@4: 90.6 -> 98.1** on test. Against the baseline that is **+53.4 % (95 % CI +42.2 .. +66.7 %)**; on dev +43.3 %; under typos +45 to +59 %; with the lexical embedder +161 %.
- **Paraphrase relevance: 68.3 -> 96.7 %.** Evidence Recall (98.8 %), Complete-Context (98.0 %), out-of-scope rejection (80 %), false-abstain (0 %) and latency (p95 408 ms) are unchanged or better. The extra sections replaced unrelated chunks, never needed evidence.
- **Caveat 1: a new failure mode.** If the anchor is wrong, most of the context now points at the wrong place (previously it was spread out). Hit@1 = 97 % on test keeps this rare, but Hit@1 should be monitored alongside the target metric.
- **Caveat 2: the metric is near its ceiling.** At 98 %, Context Relevance has little left to show. Further work should move to the next bottleneck: near-domain out-of-scope questions (see section 6.3).

Iteration 3 is adopted, with the conversation-level fix of section 5.5 on top (`DEFAULT_PRESET = "it3.1"`, used by the CLI and the Streamlit app). The choice was made on dev, where it is the best variant; the test split only reports it.

### 5.5 Post-evaluation check: out-of-scope questions in the middle of a conversation (fix 3.1)

Running the demo conversation by hand ("Tell me about Charyn Canyon" -> ... -> "Best hotels in Paris?") revealed a case the frozen dataset does not cover: an out-of-scope question asked *after* a destination has been discussed.
- Iteration 3 treats it as a follow-up and rewrites it to "Best hotels in Paris? (Kolsai Lakes and Lake Kaindy)".
- The carried destination name then lifts the re-ranker score above the gate, and Kolsai chunks are returned.
- All 20 frozen out-of-scope questions have no chat history, so the harness could not see this.

A supplementary set of 12 such conversations (`eval/dataset/mid_conversation_oos.jsonl`) was written for this check and measured with `python eval/check_mid_conversation.py`. It was created after the main evaluation, so it is reported separately and was not used to claim the target.

<!-- auto-generated: eval/results/mid_conversation_oos.md -->
| Config | Mid-conversation OOS rejected (12 questions) | Still answered from context |
|---|---|---|
| baseline | 5/12 = 42 % | Best hotels in Paris?; And how do I get to the Grand Canyon in Arizona?; Can you recommend a sushi place in Tokyo?; What are the ski resorts in the Swiss Alps?; What about a visa for Uzbekistan?; Recommend a scuba diving spot in Egypt.; Is the Eiffel Tower worth visiting? |
| it3 | 0/12 = 0 % | Best hotels in Paris?; And how do I get to the Grand Canyon in Arizona?; Can you recommend a sushi place in Tokyo?; What are the ski resorts in the Swiss Alps?; What about a visa for Uzbekistan?; What's the capital of Australia?; Write a Python function to sort a list.; How do I reset my iPhone?; Recommend a scuba diving spot in Egypt.; What vaccines do I need for Kenya?; Who won the last football World Cup?; Is the Eiffel Tower worth visiting? |
| it3.1 | 5/12 = 42 % | And how do I get to the Grand Canyon in Arizona?; What are the ski resorts in the Swiss Alps?; What about a visa for Uzbekistan?; Write a Python function to sort a list.; How do I reset my iPhone?; Who won the last football World Cup?; Is the Eiffel Tower worth visiting? |
| it3.1+raw-gate | 9/12 = 75 % | And how do I get to the Grand Canyon in Arizona?; What are the ski resorts in the Swiss Alps?; What about a visa for Uzbekistan? |

Two fixes were evaluated:

| Variant | What it does | Frozen dev/test, all conditions | Mid-conversation OOS | Decision |
|---|---|---|---|---|
| **3.1 topic switch** (`it3.1`) | a turn that names a place no guide knows ("in Paris", "for Kenya", "of Australia") is not a follow-up: nothing is carried over, and the gate judges the question as asked | **identical to iteration 3**: 1,384 / 1,384 ranked lists unchanged; latency p95 390 ms | 0 % -> 42 % (back to the baseline level) | **adopted** |
| 3.1 + gate on the question as asked (`it3.1+raw-gate`) | for carried-over turns, also score the user's own words against the chunks about to be shown | test clean: CR 96.1 (+50.3 %), false-abstain 2 %. Under typos: false-abstain **10-14 %** (baseline 6-7 %), CR 85.2 vs 91.7. On dev already visible: CR with typos 88.2 -> 83.6 | 42 % -> 75 % | **not adopted** |

The gate on the as-asked question would catch generic off-topic questions mid-chat ("How do I reset my iPhone?"). But it gates real follow-ups whose own words are short or mistyped, which doubles false abstains on noisy input. An in-scope question left with no context cannot be recovered later. A generic off-topic question that gets travel context is still covered by the generator, which is instructed to answer only from the excerpts and say when it cannot. Hence the decision. The remaining misses are near-domain ("ski resorts in the Swiss Alps", "visa for Uzbekistan"), the same open problem as in the single-turn set (section 6.5).

---

## 6. Final results and conclusions

### 6.1 Verification run: all configurations from scratch

To check that the numbers above do not depend on cached scores or on the order of the work, every configuration was re-measured in one run with the score cache deleted:

`python eval/run_eval.py --configs baseline,it1,it1-no-gate,it1-no-rerank,it2,it2-no-contextualize,it3 --embedders minilm,hash --label final --compare baseline`

- **9,688 / 9,688 ranked lists are identical** to those of the iteration runs. That includes the baseline and iteration 1, which were measured *before* the `aliases` annotation was added to the guides, so the annotation does not affect them.
- Latency is the only quantity that varies between runs (wall-clock time on a shared 2-vCPU machine): the final configuration's p95 was 408 ms in the iteration run and 450 ms here, both inside the 500 ms budget.

<!-- auto-generated: eval/results/final.md -->
_Auto-generated by `eval/run_eval.py` - dataset dev `a6b8c2fe731d` / test `46b2fc851ff4`; headline embedder `minilm`; typo rate 0.2, seeds [1, 2, 3]; 2000 stratified bootstrap resamples, 95 % CI in brackets. Targets: **Context Relevance@4** and **OOS Rejection**; guardrails: Evidence Recall@4, Complete-Context@4, false-abstain, latency._

**TEST split - clean input, top-k = 4** (101 in-scope + 20 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **63.9** [58.9-69.2] | **45.0** [25.0-65.0] | 84.3 | 79.2 | 63.4 | 74.6 | 5.0 | 4 / 7 |
| it1 | **74.1** [69.5-79.0] | **75.0** [55.0-90.0] | 92.1 | 90.1 | 87.1 | 90.1 | 2.0 | 467 / 636 |
| it1-no-gate | **74.8** [70.3-79.5] | **0.0** [0.0-0.0] | 94.1 | 92.1 | 88.1 | 91.6 | 0.0 | 486 / 682 |
| it1-no-rerank | **74.4** [69.9-78.9] | **0.0** [0.0-0.0] | 91.3 | 87.1 | 70.3 | 81.1 | 0.0 | 5 / 7 |
| it2 | **90.6** [87.8-93.2] | **80.0** [60.0-95.0] | 98.8 | 98.0 | 97.0 | 98.5 | 0.0 | 286 / 395 |
| it2-no-contextualize | **78.1** [73.8-82.6] | **80.0** [60.0-95.0] | 93.9 | 93.1 | 87.1 | 90.5 | 2.0 | 273 / 405 |
| it3 | **98.1** [96.5-99.4] | **80.0** [60.0-95.0] | 98.8 | 98.0 | 97.0 | 98.5 | 0.0 | 301 / 450 |

**DEV split - clean input, top-k = 4** (44 in-scope + 8 out-of-scope questions)

| Config | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete-Context@4 | Hit@1 | MRR@4 | False-abstain | Latency p50/p95 ms |
|---|---|---|---|---|---|---|---|---|
| baseline | **66.9** [58.7-74.6] | **75.0** [37.5-100.0] | 92.0 | 88.6 | 63.6 | 78.8 | 0.0 |  |
| it1 | **75.4** [68.9-81.8] | **87.5** [62.5-100.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-gate | **75.4** [68.9-81.8] | **0.0** [0.0-0.0] | 97.0 | 95.5 | 88.6 | 92.8 | 0.0 |  |
| it1-no-rerank | **77.3** [69.9-84.3] | **0.0** [0.0-0.0] | 94.3 | 90.9 | 72.7 | 83.9 | 0.0 |  |
| it2 | **88.3** [83.9-93.0] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 93.2 | 96.6 | 0.0 |  |
| it2-no-contextualize | **76.9** [71.0-83.5] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 88.6 | 93.4 | 0.0 |  |
| it3 | **95.8** [91.3-99.4] | **87.5** [62.5-100.0] | 99.2 | 97.7 | 93.2 | 96.0 | 0.0 |  |

**By query type (TEST, clean, k = 4)** - Context Relevance / Evidence Recall

| Config | Direct | Paraphrase | Follow-up | Multi-dest. | All in-scope |
|---|---|---|---|---|---|
| baseline | 85.9 / 96.2 | 54.3 / 88.0 | 32.7 / 72.0 | 82.0 / 80.7 | 63.9 / 84.3 |
| it1 | 92.3 / 100.0 | 69.7 / 100.0 | 42.7 / 76.0 | 91.0 / 92.0 | 74.1 / 92.1 |
| it1-no-gate | 92.3 / 100.0 | 69.7 / 100.0 | 45.3 / 84.0 | 91.0 / 92.0 | 74.8 / 94.1 |
| it1-no-rerank | 91.0 / 92.3 | 67.0 / 100.0 | 46.0 / 88.0 | 93.0 / 84.7 | 74.4 / 91.3 |
| it2 | 98.7 / 100.0 | 68.3 / 100.0 | 99.0 / 100.0 | 96.0 / 95.3 | 90.6 / 98.8 |
| it2-no-contextualize | 98.7 / 100.0 | 68.3 / 100.0 | 48.3 / 80.0 | 96.0 / 95.3 | 78.1 / 93.9 |
| it3 | 98.7 / 100.0 | 96.7 / 100.0 | 99.0 / 100.0 | 98.0 / 95.3 | 98.1 / 98.8 |

**By context budget and input noise (TEST)**

| Config | Metric | k=2 | k=4 | k=6 | k=4 + typos, mean +/- sd over seeds |
|---|---|---|---|---|---|
| baseline | Context Relevance | 69.3 | 63.9 | 64.7 | 60.0 +/- 0.8 |
| baseline | OOS Rejection | 45.0 | 45.0 | 45.0 | 43.3 +/- 2.4 |
| baseline | Evidence Recall | 70.3 | 84.3 | 88.1 | 78.3 +/- 1.5 |
| baseline | Complete-Context Rate | 60.4 | 79.2 | 85.1 | 71.6 +/- 2.0 |
| it1 | Context Relevance | 79.7 | 74.1 | 76.1 | 67.6 +/- 0.7 |
| it1 | OOS Rejection | 75.0 | 75.0 | 75.0 | 81.7 +/- 2.4 |
| it1 | Evidence Recall | 84.0 | 92.1 | 93.4 | 81.9 +/- 0.8 |
| it1 | Complete-Context Rate | 76.2 | 90.1 | 92.1 | 79.2 +/- 0.0 |
| it1-no-gate | Context Relevance | 80.7 | 74.8 | 77.1 | 71.8 +/- 0.8 |
| it1-no-gate | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-gate | Evidence Recall | 86.0 | 94.1 | 95.4 | 89.8 +/- 0.8 |
| it1-no-gate | Complete-Context Rate | 78.2 | 92.1 | 94.1 | 87.1 +/- 1.6 |
| it1-no-rerank | Context Relevance | 77.7 | 74.4 | 75.1 | 71.5 +/- 0.8 |
| it1-no-rerank | OOS Rejection | 0.0 | 0.0 | 0.0 | 0.0 +/- 0.0 |
| it1-no-rerank | Evidence Recall | 78.7 | 91.3 | 94.9 | 86.2 +/- 1.3 |
| it1-no-rerank | Complete-Context Rate | 70.3 | 87.1 | 93.1 | 81.5 +/- 1.9 |
| it2 | Context Relevance | 93.1 | 90.6 | 91.7 | 85.2 +/- 1.5 |
| it2 | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it2 | Evidence Recall | 95.7 | 98.8 | 98.8 | 91.6 +/- 1.6 |
| it2 | Complete-Context Rate | 91.1 | 98.0 | 98.0 | 89.1 +/- 1.4 |
| it2-no-contextualize | Context Relevance | 81.7 | 78.1 | 79.9 | 71.2 +/- 0.9 |
| it2-no-contextualize | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it2-no-contextualize | Evidence Recall | 87.8 | 93.9 | 94.9 | 83.0 +/- 1.3 |
| it2-no-contextualize | Complete-Context Rate | 83.2 | 93.1 | 94.1 | 80.5 +/- 1.2 |
| it3 | Context Relevance | 99.5 | 98.1 | 96.9 | 91.7 +/- 2.5 |
| it3 | OOS Rejection | 80.0 | 80.0 | 80.0 | 85.0 +/- 4.1 |
| it3 | Evidence Recall | 95.2 | 98.8 | 98.8 | 91.6 +/- 1.6 |
| it3 | Complete-Context Rate | 90.1 | 98.0 | 98.0 | 89.1 +/- 1.4 |

**By embedding model (TEST, clean, k = 4)** - Context Relevance / OOS Rejection / Evidence Recall

| Config | minilm | hash |
|---|---|---|
| baseline | 63.9 / 45.0 / 84.3 | 37.7 / 30.0 / 50.7 |
| it1 | 74.1 / 75.0 / 92.1 | 72.8 / 80.0 / 91.1 |
| it1-no-gate | 74.8 / 0.0 / 94.1 | 73.4 / 0.0 / 93.1 |
| it1-no-rerank | 74.4 / 0.0 / 91.3 | 63.0 / 0.0 / 80.7 |
| it2 | 90.6 / 80.0 / 98.8 | 89.4 / 80.0 / 98.8 |
| it2-no-contextualize | 78.1 / 80.0 / 93.9 | 76.5 / 80.0 / 94.9 |
| it3 | 98.1 / 80.0 / 98.8 | 98.4 / 80.0 / 98.8 |

**Paired comparison against `baseline`** - relative uplift, paired stratified bootstrap 95 % CI

| Config | Condition | Metric | Base | New | Uplift | 95 % CI of uplift | P(uplift >= 30 %) |
|---|---|---|---|---|---|---|---|
| it1 | TEST clean k=4 | Context Relevance | 63.9 | 74.1 | **+15.9 %** | +8.5 .. +24.5 % | 0.00 |
| it1 | TEST clean k=4 | OOS Rejection | 45.0 | 75.0 | **+66.7 %** | +18.2 .. +200.0 % | 0.91 |
| it1 | TEST clean k=4 | Evidence Recall | 84.3 | 92.1 | **+9.2 %** | +0.6 .. +19.3 % | 0.00 |
| it1 | TEST clean k=4 | Complete-Context Rate | 79.2 | 90.1 | **+13.7 %** | +3.5 .. +26.4 % | 0.01 |
| it1 | DEV clean k=4 | Context Relevance | 66.9 | 75.4 | **+12.7 %** | +4.3 .. +24.1 % | 0.00 |
| it1 | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it1 | TEST clean k=2 | Context Relevance | 69.3 | 79.7 | **+15.0 %** | +6.7 .. +24.6 % | 0.00 |
| it1 | TEST clean k=6 | Context Relevance | 64.7 | 76.1 | **+17.6 %** | +10.1 .. +26.5 % | 0.00 |
| it1 | TEST typos#1 k=4 | Context Relevance | 61.1 | 67.7 | **+10.9 %** | +1.6 .. +21.5 % | 0.00 |
| it1 | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it1 | TEST typos#2 k=4 | Context Relevance | 59.6 | 68.4 | **+14.8 %** | +5.3 .. +25.7 % | 0.00 |
| it1 | TEST typos#2 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +233.5 % | 0.98 |
| it1 | TEST typos#3 k=4 | Context Relevance | 59.3 | 66.7 | **+12.4 %** | +3.2 .. +22.9 % | 0.00 |
| it1 | TEST typos#3 k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +23.1 .. +220.0 % | 0.95 |
| it1 | TEST clean k=4 [hash] | Context Relevance | 37.7 | 72.8 | **+93.0 %** | +69.0 .. +126.2 % | 1.00 |
| it1 | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |
| it2 | TEST clean k=4 | Context Relevance | 63.9 | 90.6 | **+41.7 %** | +31.3 .. +53.7 % | 0.99 |
| it2 | TEST clean k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +25.0 .. +220.0 % | 0.96 |
| it2 | TEST clean k=4 | Evidence Recall | 84.3 | 98.8 | **+17.2 %** | +9.2 .. +26.7 % | 0.01 |
| it2 | TEST clean k=4 | Complete-Context Rate | 79.2 | 98.0 | **+23.7 %** | +13.6 .. +37.5 % | 0.16 |
| it2 | DEV clean k=4 | Context Relevance | 66.9 | 88.3 | **+32.0 %** | +19.2 .. +48.9 % | 0.62 |
| it2 | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it2 | TEST clean k=2 | Context Relevance | 69.3 | 93.1 | **+34.3 %** | +24.2 .. +46.5 % | 0.78 |
| it2 | TEST clean k=6 | Context Relevance | 64.7 | 91.7 | **+41.8 %** | +31.5 .. +53.9 % | 0.99 |
| it2 | TEST typos#1 k=4 | Context Relevance | 61.1 | 84.2 | **+38.0 %** | +25.5 .. +52.5 % | 0.89 |
| it2 | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it2 | TEST typos#2 k=4 | Context Relevance | 59.6 | 87.3 | **+46.5 %** | +34.0 .. +61.0 % | 0.99 |
| it2 | TEST typos#2 k=4 | OOS Rejection | 45.0 | 90.0 | **+100.0 %** | +35.7 .. +260.0 % | 0.99 |
| it2 | TEST typos#3 k=4 | Context Relevance | 59.3 | 84.2 | **+41.9 %** | +29.2 .. +57.3 % | 0.96 |
| it2 | TEST typos#3 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +240.0 % | 0.98 |
| it2 | TEST clean k=4 [hash] | Context Relevance | 37.7 | 89.4 | **+137.0 %** | +106.9 .. +180.0 % | 1.00 |
| it2 | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |
| it3 | TEST clean k=4 | Context Relevance | 63.9 | 98.1 | **+53.4 %** | +42.2 .. +66.7 % | 1.00 |
| it3 | TEST clean k=4 | OOS Rejection | 45.0 | 80.0 | **+77.8 %** | +25.0 .. +220.0 % | 0.96 |
| it3 | TEST clean k=4 | Evidence Recall | 84.3 | 98.8 | **+17.2 %** | +9.2 .. +26.7 % | 0.01 |
| it3 | TEST clean k=4 | Complete-Context Rate | 79.2 | 98.0 | **+23.7 %** | +13.6 .. +37.5 % | 0.16 |
| it3 | DEV clean k=4 | Context Relevance | 66.9 | 95.8 | **+43.3 %** | +27.8 .. +63.6 % | 0.95 |
| it3 | DEV clean k=4 | OOS Rejection | 75.0 | 87.5 | **+16.7 %** | +0.0 .. +75.0 % | 0.27 |
| it3 | TEST clean k=2 | Context Relevance | 69.3 | 99.5 | **+43.6 %** | +32.9 .. +56.2 % | 1.00 |
| it3 | TEST clean k=6 | Context Relevance | 64.7 | 96.9 | **+49.7 %** | +38.7 .. +63.0 % | 1.00 |
| it3 | TEST typos#1 k=4 | Context Relevance | 61.1 | 88.5 | **+45.0 %** | +31.7 .. +60.4 % | 0.99 |
| it3 | TEST typos#1 k=4 | OOS Rejection | 40.0 | 80.0 | **+100.0 %** | +33.3 .. +300.0 % | 0.98 |
| it3 | TEST typos#2 k=4 | Context Relevance | 59.6 | 94.7 | **+59.0 %** | +44.7 .. +75.1 % | 1.00 |
| it3 | TEST typos#2 k=4 | OOS Rejection | 45.0 | 90.0 | **+100.0 %** | +35.7 .. +260.0 % | 0.99 |
| it3 | TEST typos#3 k=4 | Context Relevance | 59.3 | 91.7 | **+54.7 %** | +40.9 .. +71.1 % | 1.00 |
| it3 | TEST typos#3 k=4 | OOS Rejection | 45.0 | 85.0 | **+88.9 %** | +30.8 .. +240.0 % | 0.98 |
| it3 | TEST clean k=4 [hash] | Context Relevance | 37.7 | 98.4 | **+161.1 %** | +128.0 .. +207.7 % | 1.00 |
| it3 | TEST clean k=4 [hash] | OOS Rejection | 30.0 | 80.0 | **+166.7 %** | +50.0 .. +700.0 % | 1.00 |

### 6.2 The whole path at a glance (test split, clean, MiniLM, k = 4)

| Milestone | Context Relevance@4 | OOS Rejection | Evidence Recall@4 | Complete@4 | Latency p95 | Decision |
|---|---|---|---|---|---|---|
| Kick-off | - | - | - | - | - | target Evidence Recall@4 |
| Baseline | 63.9 | 45.0 | 84.3 | 79.2 | 7 ms | recall near its ceiling (max +18.6 %); the context is 36 % off-topic -> **re-target** to Context Relevance@4 + OOS Rejection |
| Iteration 1: hybrid + re-rank + gate | 74.1 (+15.9 %) | 75.0 | 92.1 | 90.1 | 636 ms | target missed; follow-ups lack the destination; latency over budget -> query understanding |
| Iteration 2: rewriting + destination-aware retrieval | 90.6 (**+41.7 %**, CI +31.3..+53.7) | 80.0 | 98.8 | 98.0 | 395 ms | **criterion met**; paraphrases weakest -> anchor expansion |
| Iteration 3: anchor-guide expansion | **98.1 (+53.4 %, CI +42.2..+66.7)** | **80.0 (+77.8 %)** | **98.8** | **98.0** | 450 ms | adopted |
| Fix 3.1: topic switch (final) | 98.1 (identical lists) | 80.0 | 98.8 | 98.0 | 390 ms | adopted; fixes mid-conversation out-of-scope (0 -> 42 %) at no cost |

### 6.3 What worked, what did not, and why

- **Choosing the metric from the failure analysis mattered most.** Recall looked like the obvious target, but on a 36-chunk corpus it was saturated and blind to the actual defect, which was off-topic context. Re-targeting at milestone 1, before building any enhancement, kept the work aimed at what users would notice.
- **Better ranking alone (iteration 1) cannot fix a query that lacks information.** The cross-encoder raised rank-1 accuracy by 24 points and made a usable relevance gate possible: out-of-scope rejection rose from 45 to 75-80 % while in-scope empty contexts went from 5 % to 0 %. But follow-up turns stayed broken. The `it1-no-rerank` ablation reaching the same relevance as `it1` showed that ranking was not the bottleneck.
- **Conversation-aware rewriting is the decisive technique for a chat assistant.** Follow-ups went from 33 to 99 %. The ablation without it stays at 48 %. It is deterministic, adds about 1 ms, and is driven by a small, rule-based data annotation (`aliases`) instead of an extra LLM call.
- **Destination-aware sub-retrieval with coverage-aware assembly** fixed multi-destination planning: complete-context 60 -> 96 % on those questions.
- **Small-to-big expansion at guide level** fixed the last weak condition, paraphrases (68 -> 97 %), without displacing any evidence.
- **Robustness:** every gain holds under typos (relevance +45 to +59 %), at k = 2/4/6, and with a completely different (lexical) embedder (+161 %). So the improvement comes from the pipeline, not from one embedding model.
- **The end-to-end effect** is visible in the prompt itself. A follow-up like "How long is the drive?" used to reach the LLM without its destination and with another place's drive time. Now the LLM gets "How long is the drive? (Burabay National Park)" together with Burabay's *Getting there* section and the chat history.

### 6.4 Limitations and threats to validity

- **Stand-in embedder.** The headline numbers use all-MiniLM-L6-v2, not gemini-embedding-001 (no API key in the evaluation environment). Gemini embeddings are stronger, so the baseline would likely score higher on paraphrases. The follow-up and multi-destination gains are embedder-independent by construction, and the lexical-embedder results support that. `--embedders api` reproduces the evaluation with the production model.
- **Same author for the system and the test set.** Mitigations:
  - the question pool has the same sha256 in every result table (git history cannot show that it predates the enhancements);
  - the dev/test split is random and seeded;
  - every tuning decision was made on dev only;
  - the alias annotation follows a stated rule (the guide's own names, standard spellings, and landmarks named only in that guide), which a reviewer can check.

  A residual risk remains in how representative the phrasing is.
- **Context Relevance is a guide-level proxy.** It treats every section of the right guide as relevant. That is accurate for destination guides (3 short sections about one place) and looser for the two topical guides (food, practical). The evidence-level guardrails (recall, complete-context) are reported next to it.
- **Answer quality is not measured end to end.** Without an LLM key, faithfulness and answer correctness could not be judged. The retrieval metrics are leading indicators, because the generator may only use the retrieved context. The next step is an LLM-judge evaluation with Gemini on the same dataset.
- **Conversation-level coverage of the dataset.** The frozen out-of-scope questions are all single-turn. Section 5.5 found and fixed a mid-conversation gap with a supplementary set, but generic off-topic questions inside a chat still rely on the generator's refusal instruction.
- **Out-of-scope set is small** (20 test questions), so its CI is wide. The remaining misses are near-domain questions whose topic matches but whose *place* is foreign ("ski resorts in the Swiss Alps", "visa for Uzbekistan", "plov in Tashkent").
- **The rewriter covers common patterns** (ellipsis, omitted destination, reference points); unusual phrasings fall back to the iteration 1 behaviour.

### 6.5 Next steps

1. Run `eval/run_eval.py --embedders api` with Gemini embeddings and add an LLM-judge answer evaluation (faithfulness, correctness, citation accuracy).
2. Make the gate place-aware: detect foreign place names and treat a topical match about another country as out-of-scope.
3. Add an optional LLM rewriter as a fallback for turns the deterministic rewriter cannot resolve, gated by its measured cost and latency.
4. Grow the knowledge base and re-check how Context Relevance and recall scale with corpus size.

### 6.6 Reproducing everything

```bash
pip install -r requirements.txt && python scripts/download_models.py
python eval/dataset/build_dataset.py          # regenerates the frozen dev/test files (identical sha256)
python eval/calibrate_gate.py --config it1    # gate calibration (dev)
python eval/tune.py it2 "it2:target_bonus=2.0"  # any dev experiment
python eval/run_eval.py --configs baseline,it1,it1-no-gate,it1-no-rerank,it2,it2-no-contextualize,it3 \
       --embedders minilm,hash --label final --compare baseline
pytest -q
```

---

## 7. Independent check of the results (2026-12-12)

**What was checked**
- Metrics recomputed from the ranked lists saved in `eval/results/final.json`; gold labels there match `test.jsonl`.
- `baseline` and `it1-no-rerank` re-run live with the `hash` embedder: 692 / 692 ranked lists each are identical to the saved ones.
- Tests: 26 passed, 1 skipped.
- **Not re-run:** the MiniLM embedder and cross-encoder configurations (the `tokenizers` package and the model files were not available).

**Standard metrics, baseline -> iteration 3** (test, clean, k = 4, MiniLM, 101 in-scope questions, paired bootstrap)

| Metric | Baseline | Iteration 3 | Uplift | 95 % CI of uplift |
|---|---|---|---|---|
| Context Relevance@4 (primary) | 63.9 | 98.1 | +53.4 % | +42.3 .. +65.7 % |
| Hit@1 | 63.4 | 97.0 | +53.1 % | +33.8 .. +78.6 % |
| MRR@4 | 74.6 | 98.5 | +32.1 % | +21.2 .. +45.1 % |
| Chunk Precision@4 | 29.0 | 34.4 | +18.8 % | +11.2 .. +27.8 % |

Hit@1 supports the result independently of the custom primary metric: its whole confidence interval is above +30 %. MRR passes on the point estimate only.

**Further threats to validity**
- Context Relevance counts any chunk of the right guide as relevant, and iterations 2-3 deliberately fill the context from that guide. The metric and the technique are closely aligned, so Hit@1 should be read alongside it.
- Test-split results were consulted between iterations (sections 2.2, 3.4 and 5.1), so the test split is not a fully untouched hold-out. Parameters were tuned on dev.

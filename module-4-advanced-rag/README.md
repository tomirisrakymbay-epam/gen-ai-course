# Kazakhstan Travel Assistant - Module 4: Advanced RAG

This module improves the Module 3 RAG assistant (`../module-3-rag`, copied here as the baseline). The full research is in **[REPORT.md](REPORT.md)**: kick-off, metrics, baseline, three enhancement iterations and conclusions.

## Result

| Test split (101 in-scope + 20 out-of-scope questions, k = 4) | Baseline (Module 3) | Final (iteration 3 + fix 3.1) | Change |
|---|---|---|---|
| **Context Relevance@4** - share of the context about the place(s) asked about (primary target) | 63.9 % | **98.1 %** | **+53.4 %** (95 % CI +42 .. +67 %) |
| **Out-of-scope rejection** - no context for questions the guides can't answer (second target) | 45 % | **80 %** | +78 % |
| Evidence Recall@4 (guardrail) | 84.3 % | 98.8 % | +17 % |
| Complete-Context@4 (guardrail) | 79.2 % | 98.0 % | +24 % |
| Follow-up questions in a chat - Context Relevance | 32.7 % | 99.0 % | x3 |
| In-scope questions left with an empty context | 5.0 % | 0.0 % | |
| Retrieval latency p95 (CPU, excluding the LLM) | 7-9 ms | 390-450 ms | within the 500 ms budget |

The headline numbers use the local `all-MiniLM-L6-v2` embedder as a stand-in for Gemini embeddings (the evaluation environment had no API key). The same gains hold with a completely different lexical embedder, and `--embedders api` re-runs the evaluation with the production model.

## What changed

```
user turn ─► query understanding ─────────────► hybrid retrieval ───────────────► cross-encoder ─► relevance ─► context assembly ─► Gemini
             • conversation state                • dense (Qdrant) + BM25, RRF        re-ranking       gate          • 1 best chunk per destination
             • ellipsis / omitted-destination    • metadata-enriched chunk text                       (calibrated)  • bonus for destinations under
               rewriting -> standalone question  • + one filtered sub-retrieval                                       discussion / anchor guide
             • alias-based destination linking     per destination (payload filter)
```

| Iteration | Technique | Main effect (test) |
|---|---|---|
| 1 | metadata-enriched index, hybrid BM25 + dense with RRF, cross-encoder re-ranking (ms-marco-MiniLM-L-6-v2), calibrated relevance gate | out-of-scope rejection 45 -> 75 %, recall 84 -> 92 %; relevance only +16 % (not enough) |
| 2 | `aliases` data annotation, entity linking, conversation-aware query rewriting, destination-aware sub-retrieval and coverage-aware assembly | relevance +42 % (criterion met), follow-ups 33 -> 99 % |
| 3 | anchor-guide (small-to-big) expansion for questions that name no destination | relevance +53 %, paraphrases 68 -> 97 % |
| 3.1 | topic-switch detection: a turn naming a place no guide knows is not a follow-up (found in a manual demo) | frozen metrics unchanged; mid-conversation out-of-scope questions 0 -> 42 % |

## How to run

```bash
pip install -r requirements.txt
python scripts/download_models.py        # local ONNX embedder + re-ranker (~180 MB, sha256-pinned)
cp .env.example .env                     # add your Google AI Studio key
docker compose up -d                     # Qdrant at http://localhost:6333/dashboard
python scripts/ingest.py --mode both     # baseline + advanced collections
python app_cli.py                        # chat in the terminal (advanced pipeline)
python app_cli.py --mode baseline        # the original pipeline, for comparison
streamlit run app_streamlit.py           # web chat; switch pipelines in the sidebar
pytest -q                                # 27 offline tests (incl. an end-to-end smoke test)
```

A conversation that shows the difference: *"Tell me about Charyn Canyon"* -> *"How do I get there?"* -> *"What about the Kolsai Lakes?"* -> *"What should I pack?"* -> *"Best hotels in Paris?"*. Without an API key, `EMBEDDING_PROVIDER=local python app_cli.py --retrieval-only` shows the retrieved context only.

## How to evaluate

```bash
python eval/run_eval.py --configs baseline,it1,it2,it3 --embedders minilm,hash --label final --compare baseline
python eval/report.py eval/results/final.json --compare baseline      # re-render tables from saved results
python eval/tune.py it3 "it3:target_bonus=2.0"                        # dev-only experiments
python eval/run_eval.py --configs baseline,it3 --embedders api --label gemini --compare baseline   # with the production embedder
```

The harness measures every configuration under each query type (direct, paraphrase, follow-up, multi-destination, out-of-scope), at top-k 2/4/6, with clean and typo-corrupted input (3 seeds) and with several embedders. It writes every ranked list to `eval/results/<label>.json` and the tables to `<label>.md`, with stratified-bootstrap confidence intervals and paired-bootstrap uplift. `--append-report` appends the tables to REPORT.md.

## Files

| Path | Role |
|---|---|
| `rag/advanced.py` | advanced pipeline + the named configurations (`PRESETS`) |
| `rag/query.py` | entity linker, conversation state, query rewriting |
| `rag/lexical.py` | BM25 |
| `rag/local_models.py` | ONNX embedder, cross-encoder, hashing embedder |
| `rag/vector_store.py` | Qdrant REST store (now with payload filters) + exact in-memory store |
| `rag/pipeline.py` | baseline pipeline (unchanged behaviour) and prompt building (now with chat history) |
| `rag/factory.py`, `app_cli.py`, `app_streamlit.py`, `scripts/ingest.py` | app wiring |
| `data/guides/*.md` | knowledge base; `aliases:` annotation added |
| `eval/` | dataset, harness, metrics, report generator, dev-only tuning and gate calibration, results |
| `REPORT.md` | the research report |

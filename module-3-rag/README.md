# Kazakhstan Travel Assistant (RAG)

A chat assistant that helps plan a trip to Kazakhstan. Ask "What should I see in 3 days in Almaty?" or "How do I get to Charyn Canyon?" and it answers from a curated set of travel guides, citing the guide each fact comes from.

> **Demo video:** https://drive.google.com/file/d/1H-QLxAAjIlF93x9SN7L6wQ9VdmYRqnKt/view?usp=sharing

## 1. Idea and concepts
General LLMs give generic or outdated travel advice and can invent distances, seasons or rules. With RAG, the question is embedded, the most relevant guide sections are retrieved from a vector database, and the LLM must answer **only** from them. The dataset can be updated without retraining anything.

**Concepts:** section-aware chunking with metadata (region, type, best season), dense embeddings with cosine search, similarity threshold, grounded prompting with citations, and an explicit "not found in the guides" behaviour.

## 2. Architecture
```
 user question
      |
  [CLI / Streamlit UI] -> EmbeddingsClient -> query vector
                                                  |
                                        Qdrant (cosine top-k) -> guide chunks + metadata
                                                  |
      question + chunks in one prompt -> ChatClient (Gemini via Google AI Studio) -> answer + sources
```
| Component | File | Notes |
|---|---|---|
| Dataset | `data/guides/*.md` | 12 annotated guides |
| Chunking | `rag/chunking.py` | split by `##` section, front-matter metadata |
| Embeddings client | `rag/llm_client.py` (`EmbeddingsClient`) | Google AI Studio `gemini-embedding-001`, 768 dims (task types for documents vs queries) |
| Vector DB | `docker-compose.yml`, `rag/vector_store.py` | Qdrant in Docker, REST API, cosine distance |
| Ingestion script | `scripts/ingest.py` | chunk -> embed -> upsert (idempotent, deterministic IDs) |
| LLM client | `rag/llm_client.py` (`ChatClient`) | Gemini `generateContent`, retries on 429/5xx |
| RAG pipeline | `rag/pipeline.py` | embed -> search -> prompt -> LLM |
| UIs | `app_cli.py`, `app_streamlit.py` | CLI and Streamlit chat |
| Tests | `tests/` | offline tests with an in-memory fake Qdrant |

## 3. Dataset concept
Twelve guides covering cities (Almaty, Astana), nature (Charyn Canyon, Kolsai and Kaindy, Big Almaty Lake, Mangystau, Burabay, Altai), culture (Turkistan), activities (Shymbulak skiing), food, and practical information (transport, money, entry, safety). Each file has front matter (`title`, `region`, `type`, `best_season`, `tags`) and consistent sections (Overview, Highlights, Getting there, Visiting tips). The text was drafted with LLM help from general knowledge and should be reviewed against official sources. The dataset is small but varied, so queries such as "winter activity", "food", or "desert tour" land on clearly different documents.

## 4. Technical details
- Python 3.10+, only `requests`, `python-dotenv` (+ `streamlit` for the web UI); Qdrant is used via REST.
- Embedded text for each chunk is `"<title> - <section>\n<text>"`, so chunks keep their context.
- Point IDs are `uuid5(doc_id#chunk_index)`, so re-ingesting updates instead of duplicating.
- Embedding vectors are reduced to 768 dimensions (`outputDimensionality`) and normalised; chunks use task type `RETRIEVAL_DOCUMENT`, questions `RETRIEVAL_QUERY`.
- Defaults: top-k 4, similarity threshold 0.25, temperature 0.1.

## 5. Requirements
- Docker (WSL on Windows) for Qdrant.
- A free Google AI Studio API key (https://aistudio.google.com/apikey). The clients also support EPAM AI DIAL and OpenAI-compatible endpoints via `LLM_PROVIDER` in `.env`.

## 6. Limitations
- Small dataset covering only the main destinations; no live data (prices, opening hours, weather, border or permit rules).
- Facts were drafted with an LLM and may be outdated or imprecise. Always verify visa rules and permits officially.
- No re-ranking, hybrid search or query rewriting; the chat UI does not use earlier turns for retrieval.
- Free-tier Gemini keys have rate limits; ingestion batches requests but may need a retry. Model IDs change over time, so update `CHAT_MODEL` if one is retired.
- No authentication on the UI or Qdrant (local dev setup).

## 7. How to run
```bash
pip install -r requirements.txt
cp .env.example .env            # add your Google AI Studio key
docker compose up -d            # Qdrant at http://localhost:6333/dashboard
python scripts/ingest.py        # chunk, embed, load
python app_cli.py "Where can I ski near Almaty and when is the season?"
streamlit run app_streamlit.py  # web UI
pytest -q                       # offline tests
```
Example questions: *"Plan 3 days in Almaty in October"*, *"What is beshbarmak?"*, *"How do I visit Kaindy lake?"*, *"Best time for the Mangystau desert?"*, and an out-of-scope one (*"Best hotels in Paris?"*) to show the "not found in guides" behaviour.


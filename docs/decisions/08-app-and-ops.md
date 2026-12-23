# 08 — App, packaging and operations

Code: `src/contract_rag/api.py`, `ui/` (`index.html`, `style.css`, `app.js`, `text.mjs`), `Dockerfile`, `docker-compose.yml`, `Makefile`
Tests: `tests/test_api.py`, `tests/ui_text.test.mjs`

## Shape
```
browser ─HTTP─► api (FastAPI :8000, serves the UI too) ─► qdrant (:6333)
                 │  ▲                                  └► Gemini (answers)
         event ──┘  └── step calls ── inngest (dev server :8288)
```
| Decision | Why |
|---|---|
| UI talks only to the API | One owner of the data; the UI can be swapped (React, Slack bot) without touching retrieval |
| `POST /ingest` saves the PDF, sends an Inngest event, returns **202** | Ingesting a long contract takes 10-60 s; the user shouldn't wait on an open HTTP request. Inngest runs it as per-batch steps with retries and a dashboard |
| `POST /query` stays synchronous | The user is waiting for exactly this answer; a queue would only add polling |
| UI is plain HTML/CSS/JS served by the API | First version was Streamlit: quick, but it looked like a form and couldn't show a clause beside the answer. Static files need no build step, no extra container and no CORS, and dropping Streamlit removed its dependencies |
| `/query` returns the whole cited clause (`section_text`) | The UI highlights the quote inside its clause, so a reader checks it in context. The highlighter uses the API's word-exact rule: a changed number is never highlighted |
| Contract text reaches the page only as text nodes, plus a Content-Security-Policy | A PDF is untrusted input: `<script>` in a contract must show up as text, never run |
| Embedding models baked into the image | First request isn't a 0.45 GB download; containers start ready |
| Named volumes for Qdrant data and uploads | `docker compose down` / rebuilds keep the index |
| Versions pinned (Qdrant 1.20 = client 1.20, Inngest 1.53) | `latest` breaks silently on a future pull |
| Runs as a non-root user | Basic container hygiene |
| Inngest mode from the environment | Signing key set → Inngest Cloud; none → local dev server. No code change to deploy |

## Docker image: what the first builds taught
| Problem found | Fix |
|---|---|
| Build crashed: the Gemini client was created at import and refuses to start without an API key | Client created on first use (`gemini.client()`); importing the app needs no key |
| Every code change re-downloaded the 0.45 GB model (13-min rebuilds): the download step came after `COPY src` | Models downloaded right after dependencies, before the code: code-only rebuild now ~2 s |
| Every README edit did the same (20 min): `README.md` was copied before the dependency step because `pyproject.toml` names it | README copied with the code; only the last, fast step needs it |
| A separate `chown -R /models` duplicated the model into a new layer | `chown` in the same step as the download: image 3.9 → 3.1 GB (2.2 GB since Streamlit went) |
| Per-question JSON logs never appeared: uvicorn configures only its own loggers | Our logger gets its own handler |

## Verified end to end (Docker, 2026-12-11)
`make demo` → 5 contracts, 310 chunks in 67 s · UI question on one contract → answered, New York law, verified
quote, pages 15-16 · upload via `POST /ingest` → Inngest run → searchable 41 chunks ~4 s later · off-topic
question → `not_found` with no LLM call, JSON log line written · `docker compose up` after restart → data kept.

## Upload safety (trust boundary)
| Check | Why |
|---|---|
| Size cap (`MAX_UPLOAD_MB`, 25) | Bounded memory and disk per request |
| File must *start with* `%PDF` | The client's content type and file name are claims, not facts |
| `doc_id` from the name, path parts and odd characters stripped | `../../etc/passwd.pdf` becomes `passwd`; it's used as a file name and a payload value |
| Write to `.part`, then atomic rename | Ingestion never reads a half-written file |
| Scanned PDF → `NonRetriableError` | Retrying can't add a text layer; fail once with the reason |

## Deleting a contract
`DELETE /documents/{doc_id}`, and a bin button with a confirmation in the UI.

| Decision | Why |
|---|---|
| Remove the PDF first, then the index entries | If Qdrant fails halfway, the contract is still listed and can be deleted again. The other order could leave a private PDF on disk that nothing shows |
| Ingestion checks that the PDF still exists after each batch | A contract deleted while it is being indexed would otherwise come back with the next batch |
| Only the copy in `UPLOAD_DIR` is deleted | Contracts loaded from the command line keep their original file |
| The embedding cache is left alone | It holds hashes and vectors, no text or names, and makes adding the same contract again cheap |

## Observability
One JSON log line per question: hashed question (not the text: contracts are confidential), status, whether the
LLM was called, top similarity, sources, citations kept/rejected, tokens, latency, model and prompt version.
Enough to find bad answers (`status`, `rejected_citations`), track cost (`tokens`) and compare prompt versions.
Ingestion is visible per step in the Inngest dashboard.

## Changes made with Phase 7's evidence
- `FINAL_K` 5 → 10: the gold clause reaches the LLM 88% of the time instead of 78% (+1.4k tokens/question).
  End-to-end numbers in 07 were measured with 5; rerun `make eval-generation` to confirm the gain.
- Eval judge back to `gemini-3.5-flash` via the API (the project assumes a paid key; the free tier's
  20 requests/day was a temporary constraint, not a design input).
- Section titles are escaped in the prompt (`"` → `&quot;`) so a quoted title can't break the source tag.
- Tutorial leftovers removed (old splitter, 3072-d store, `embed_texts`): llama-index no longer ships in the image.

## Deliberately deferred
- Auth and per-user document isolation (any caller can query every contract).
- Contract routing for cross-contract questions (07, finding 3).
- Hosted deployment; Langfuse-style tracing.

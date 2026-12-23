APP_PORT ?= 8000
export APP_PORT

.PHONY: up demo down logs test eval-retrieval eval-generation

up:            ## build and start qdrant, api (with the UI), inngest; APP_PORT=8010 if 8000 is taken
	docker compose up -d --build --wait --remove-orphans

demo: up       ## load the 5 sample contracts, then open http://localhost:$(APP_PORT)
	docker compose exec api python -m contract_rag.ingest data/sample
	@echo "Ready: http://localhost:$(APP_PORT)"

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	uv run pytest -q
	node --test tests/ui_text.test.mjs

eval-retrieval:   ## local, no API calls (needs evals/ingest_variants.py run first)
	uv run python evals/retrieval_eval.py

eval-generation:  ## Gemini answers + Gemini judge on the test split
	uv run python evals/generation_eval.py

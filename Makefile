.PHONY: up demo down logs test eval-retrieval eval-generation

up:            ## build and start qdrant, api, inngest, ui
	docker compose up -d --build --wait

demo: up       ## load the 5 sample contracts, then open http://localhost:8501
	docker compose exec api python -m contract_rag.ingest data/sample
	@echo "Ready: http://localhost:8501"

down:
	docker compose down

logs:
	docker compose logs -f api

test:
	uv run pytest -q

eval-retrieval:   ## local, no API calls (needs evals/ingest_variants.py run first)
	uv run python evals/retrieval_eval.py

eval-generation:  ## Gemini answers + Gemini judge on the test split
	uv run python evals/generation_eval.py

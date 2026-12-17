# One image for the API and the UI (compose picks the command).
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.12 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

# Dependencies first: this layer is reused until pyproject/uv.lock change.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

ENV PATH=/app/.venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE=/models \
    EMBED_CACHE=/data/cache/embeddings.sqlite \
    UPLOAD_DIR=/data/uploads

# Bake the embedding models into the image (~0.45 GB): containers start ready, no download at first request.
# Before the code COPY on purpose: a code change must not throw away this layer and re-download the model.
# Names must match embedding.LOCAL_MODEL / SPARSE_MODEL.
# chown in the same layer: a separate `chown -R` would copy the 0.45 GB into a new layer.
RUN useradd --create-home app \
 && python -c "from fastembed import TextEmbedding, SparseTextEmbedding; \
TextEmbedding('snowflake/snowflake-arctic-embed-m', cache_dir='/models'); SparseTextEmbedding('Qdrant/bm25', cache_dir='/models')" \
 && chown -R app /models

COPY src ./src
COPY prompts ./prompts
COPY ui ./ui
COPY data/sample ./data/sample
RUN uv sync --frozen --no-dev

RUN mkdir -p /data && chown app /data
USER app

EXPOSE 8000 8501
CMD ["uvicorn", "contract_rag.api:app", "--host", "0.0.0.0", "--port", "8000"]

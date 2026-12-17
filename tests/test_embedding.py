import math

import numpy as np
from types import SimpleNamespace

import pytest
from google.genai.errors import ClientError

from contract_rag import embedding, gemini


@pytest.fixture(autouse=True)
def tmp_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(embedding, "CACHE_PATH", str(tmp_path / "emb.sqlite"))


class FakeModels:
    """Stands in for client.models: records calls, returns un-normalised 768-dim vectors."""

    def __init__(self, drop_one=False):
        self.calls, self.drop_one = [], drop_one

    def embed_content(self, model, contents, config):
        self.calls.append((len(contents), config["task_type"], config["output_dimensionality"]))
        vecs = [SimpleNamespace(values=[3.0, 4.0] + [0.0] * 766) for _ in contents]
        return SimpleNamespace(embeddings=vecs[:-1] if self.drop_one else vecs)


@pytest.fixture
def gemini_backend(monkeypatch):
    monkeypatch.setattr(embedding, "BACKEND", "gemini")


@pytest.fixture
def fake(gemini_backend, monkeypatch):
    models = FakeModels()
    monkeypatch.setattr(gemini, "client", lambda: SimpleNamespace(models=models))
    return models


def test_documents_are_batched_at_100(fake):
    out = embedding.embed_documents([f"chunk {i}" for i in range(250)])
    assert len(out) == 250
    assert [n for n, _, _ in fake.calls] == [100, 100, 50]
    assert all(t == "RETRIEVAL_DOCUMENT" and d == 768 for _, t, d in fake.calls)


def test_query_uses_query_task_type(fake):
    embedding.embed_query("What is the notice period?")
    assert fake.calls == [(1, "RETRIEVAL_QUERY", 768)]


def test_vectors_are_unit_length(fake):
    v = embedding.embed_query("q")
    assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0)
    assert v[:2] == [0.6, 0.8]  # [3, 4] / 5


def test_count_mismatch_fails_loudly(gemini_backend, monkeypatch):
    fake_client = SimpleNamespace(models=FakeModels(drop_one=True))
    monkeypatch.setattr(gemini, "client", lambda: fake_client)
    with pytest.raises(RuntimeError, match="asked for 3"):
        embedding.embed_documents(["a", "b", "c"])


def test_sdk_retries_5xx_but_leaves_429_to_us(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")  # CI has no key; building the client makes no call
    gemini.client.cache_clear()
    retry = gemini.client()._api_client._http_options.retry_options
    gemini.client.cache_clear()  # later tests must not reuse the dummy-key client
    assert retry.attempts == 6  # SDK default is no retries at all
    assert 429 not in retry.http_status_codes and 503 in retry.http_status_codes


def test_cache_avoids_repeat_api_calls(fake):
    embedding.embed_documents(["a", "b"])
    embedding.embed_documents(["a", "b", "c"])
    assert [n for n, _, _ in fake.calls] == [2, 1]  # only "c" was new
    embedding.embed_query("a")
    assert fake.calls[-1] == (1, "RETRIEVAL_QUERY", 768)  # same text, different task: different vector


def test_cached_vectors_match_fresh_ones(fake):
    fresh = embedding.embed_documents(["x"])
    cached = embedding.embed_documents(["x"])
    assert len(fake.calls) == 1 and cached[0] == pytest.approx(fresh[0])  # float32 storage: approx


def quota_error(delay: str) -> ClientError:
    return ClientError(429, {"error": {"code": 429, "message": "quota", "details": [
        {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": delay}]}})


class FlakyModels(FakeModels):
    def __init__(self, errors):
        super().__init__()
        self.errors = list(errors)

    def embed_content(self, model, contents, config):
        if self.errors:
            raise self.errors.pop(0)
        return super().embed_content(model, contents, config)


def test_per_minute_429_waits_as_told_then_succeeds(gemini_backend, monkeypatch):
    sleeps = []
    monkeypatch.setattr(gemini.time, "sleep", sleeps.append)
    fake_client = SimpleNamespace(models=FlakyModels([quota_error("50s")]))
    monkeypatch.setattr(gemini, "client", lambda: fake_client)
    assert len(embedding.embed_documents(["a"])) == 1
    assert 50 <= sleeps[0] <= 51  # server's hint + jitter


def test_daily_429_fails_fast_with_clear_message(gemini_backend, monkeypatch):
    monkeypatch.setattr(gemini.time, "sleep", lambda s: pytest.fail("must not wait 18 hours"))
    fake_client = SimpleNamespace(models=FlakyModels([quota_error("66022s")]))
    monkeypatch.setattr(gemini, "client", lambda: fake_client)
    with pytest.raises(gemini.QuotaExhausted, match="18.3 h"):
        embedding.embed_documents(["a"])


def test_bm25_matches_exact_terms():
    docs = embedding.sparse_documents(["14.7 Limitation of Liability", "Governing law is Delaware"])
    q = embedding.sparse_query("liability limitation")
    overlap = [len(set(q.indices) & set(d.indices)) for d in docs]
    assert overlap[0] == 2 and overlap[1] == 0  # stemming: "limitation" == "Limitation"


class FakeLocal:
    """Stands in for the fastembed model: records exactly what text it was asked to embed."""

    def __init__(self):
        self.seen = []

    def embed(self, texts, batch_size):
        self.seen += list(texts)
        return (np.array([3.0, 4.0] + [0.0] * 766) for _ in texts)


@pytest.fixture
def local(monkeypatch):
    model = FakeLocal()
    monkeypatch.setattr(embedding, "BACKEND", "local")
    monkeypatch.setattr(embedding, "_local", lambda: model)
    return model


def test_default_backend_is_local_arctic():
    assert embedding.BACKEND == "local" and embedding.EMBED_MODEL == "snowflake/snowflake-arctic-embed-m"


def test_local_adds_query_prefix_only_to_questions(local):
    embedding.embed_documents(["14.7 Limitation of Liability"])
    embedding.embed_query("Who is liable for lost profits?")
    assert local.seen == [
        "14.7 Limitation of Liability",  # documents: as-is
        "Represent this sentence for searching relevant passages: Who is liable for lost profits?",
    ]


def test_local_vectors_are_normalized_and_cached(local):
    v = embedding.embed_query("q")
    assert v[:2] == pytest.approx([0.6, 0.8])
    embedding.embed_query("q")
    assert len(local.seen) == 1  # second call served from cache

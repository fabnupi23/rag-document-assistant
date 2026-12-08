import uuid
from typing import Any

import pytest
from pydantic import ValidationError

from rag_assistant.core.config import FAKE_MIN_SIMILARITY, Settings
from rag_assistant.core.errors import VectorStoreError
from rag_assistant.llm.factory import build_providers
from rag_assistant.llm.fake import HashingEmbedder
from rag_assistant.llm.ollama import OllamaEmbedder
from rag_assistant.vectorstore.lance import LanceVectorStore, VectorRecord

BASE: dict[str, Any] = {
    "database_url": "postgresql+asyncpg://u:p@localhost/x_test",
    "_env_file": None,
}


def _vector(*values: float, dim: int = 4) -> list[float]:
    return [*values, *([0.0] * (dim - len(values)))]


class TestLanceVectorStore:
    async def test_add_search_filter_and_delete(self, tmp_path):
        store = LanceVectorStore(tmp_path, dimension=4)
        doc_a, doc_b = uuid.uuid4(), uuid.uuid4()
        near, far, other = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        await store.add(
            [
                VectorRecord(near, doc_a, _vector(1, 0)),
                VectorRecord(far, doc_a, _vector(0, 1)),
                VectorRecord(other, doc_b, _vector(0.9, 0.1)),
            ]
        )
        assert await store.count() == 3

        hits = await store.search(_vector(1, 0), limit=3)
        assert hits[0].chunk_id == near
        assert hits[0].similarity == pytest.approx(1.0, abs=1e-6)
        assert [h.chunk_id for h in hits] == [near, other, far]

        filtered = await store.search(_vector(1, 0), limit=3, document_ids=[doc_b])
        assert [h.chunk_id for h in filtered] == [other]

        await store.delete_document(doc_a)
        assert await store.count() == 1
        await store.clear()
        assert await store.count() == 0

    async def test_add_nothing_is_a_no_op(self, tmp_path):
        store = LanceVectorStore(tmp_path, dimension=4)
        await store.add([])
        assert await store.count() == 0

    async def test_rejects_wrong_query_dimension(self, tmp_path):
        store = LanceVectorStore(tmp_path, dimension=4)
        with pytest.raises(VectorStoreError, match="wrong dimension"):
            await store.search([1.0, 0.0], limit=1)

    def test_detects_index_built_with_another_model(self, tmp_path):
        LanceVectorStore(tmp_path, dimension=4)
        with pytest.raises(VectorStoreError, match="re-ingest"):
            LanceVectorStore(tmp_path, dimension=8)


class TestSettings:
    def test_defaults_target_local_ollama(self):
        settings = Settings(**BASE)
        assert settings.llm_provider == "ollama"
        assert settings.llm_model == "llama3.2:3b"
        assert settings.max_upload_bytes == 20 * 1024 * 1024

    @pytest.mark.parametrize(
        "override",
        [
            {"database_url": "postgresql://u:p@h/db"},
            {"ollama_base_url": "ftp://ollama"},
            {"chunk_size": 300, "chunk_overlap": 300},
            {"api_key": "short"},
            {"top_k": 0},
        ],
    )
    def test_rejects_invalid_values(self, override):
        with pytest.raises(ValidationError):
            Settings(**{**BASE, **override})

    def test_fake_provider_lowers_default_threshold_unless_set(self):
        assert Settings(**BASE).min_similarity == 0.5
        assert Settings(**BASE, llm_provider="fake").min_similarity == FAKE_MIN_SIMILARITY
        explicit = Settings(**BASE, llm_provider="fake", min_similarity=0.7)
        assert explicit.min_similarity == 0.7

    def test_threshold_from_environment_wins_for_fake_provider(self, monkeypatch):
        monkeypatch.setenv("RAG_LLM_PROVIDER", "fake")
        monkeypatch.setenv("RAG_MIN_SIMILARITY", "0.65")
        assert Settings(**BASE).min_similarity == 0.65

    def test_blank_api_key_disables_auth(self):
        assert Settings(**BASE, api_key="   ").api_key is None

    def test_error_messages_do_not_echo_secrets(self):
        with pytest.raises(ValidationError) as info:
            Settings(**{**BASE, "database_url": "mysql://root:hunter2@db/x"})
        assert "hunter2" not in str(info.value.errors(include_input=False))


async def test_provider_factory_selects_implementation():
    fake = build_providers(Settings(**BASE, llm_provider="fake", embedding_dim=32))
    assert isinstance(fake.embedder, HashingEmbedder)
    await fake.aclose()

    real = build_providers(Settings(**BASE))
    assert isinstance(real.embedder, OllamaEmbedder)
    await real.aclose()

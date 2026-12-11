import asyncio
import json
import math

from app.config import Settings
from app.vectorstore.manual_vector import (
    MANUAL_MODEL_TAG,
    ManualVectorizer,
    manual_vector,
)


def test_embedding_mode_keeps_one_explicit_collection_setting():
    manual = Settings(_env_file=None, embedding_mode="manual", qdrant_collection="tict_knowledge_v3")
    ollama = Settings(_env_file=None, embedding_mode="ollama", qdrant_collection="tict_knowledge_v2")

    assert manual.qdrant_collection == "tict_knowledge_v3"
    assert manual.embedding_version == MANUAL_MODEL_TAG
    assert manual.retrieval_top_k == 250
    assert ollama.qdrant_collection == "tict_knowledge_v2"
    assert ollama.embedding_version is None


def test_manual_vectorizer_generates_normalized_query_embedding(tmp_path):
    model_path = tmp_path / "vectorizer.json"
    training_texts = ["prompt injection model security", "protect private information"]
    model_path.write_text(json.dumps({
        "model": MANUAL_MODEL_TAG,
        "dimension": 1024,
        "dataset_version": "test-dataset",
        "idf": {"prompt": 2.0, "injection": 2.0, "model": 1.0, "security": 1.0},
        "training_texts": training_texts,
    }), encoding="utf-8")
    vectorizer = ManualVectorizer(model_path)

    vector = asyncio.run(vectorizer.embed("How to stop prompt injection?"))

    assert len(vector) == 1024
    assert math.isclose(math.sqrt(sum(value * value for value in vector)), 1.0, abs_tol=1e-6)
    assert vector == manual_vector("How to stop prompt injection?", vectorizer.idf)
    assert asyncio.run(vectorizer.model_version()) == MANUAL_MODEL_TAG

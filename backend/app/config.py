from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embedding_model: str = "bge-m3:latest"
    ollama_chat_model: str = "granite4.2:3b"
    ollama_context_length: int = 4096
    ollama_think: bool = False
    qdrant_path: str = "./data/vector_db"
    qdrant_collection: str = "tict_knowledge_v2"
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "tict_poc"
    knowledge_base_dir: str = "./data/knowledge_base/extracted"
    embedding_dimension: int = 1024
    retrieval_top_k: int = 4
    rag_prompt_char_limit: int = 7000
    rag_history_char_limit: int = 1200
    chunk_size: int = 700
    chunk_overlap: int = 100
    embedding_batch_size: int = 8
    max_input_length: int = 4000
    max_output_length: int = 800
    generation_timeout: int = 300
    embedding_timeout: int = 600
    rate_limit_per_minute: int = 30

    def model_post_init(self, __context) -> None:
        for name in ("qdrant_path", "knowledge_base_dir"):
            value = getattr(self, name)
            if isinstance(value, str) and not Path(value).is_absolute():
                setattr(self, name, str(PROJECT_ROOT / value))


settings = Settings()

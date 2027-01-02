from pydantic import BaseModel, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CORS_ORIGINS = "http://127.0.0.1:8000,http://localhost:8000"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=PROJECT_ROOT / ".env", extra="ignore")

    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_embedding_model: str = "bge-m3:latest"
    embedding_mode: str = "manual"
    manual_vectorizer_path: str = "./data/vector_db/manual_models/tict_knowledge_v3.json"
    manual_embedding_version: str = "manual-hashing-tfidf:token-ngram-v1"
    manual_training_archive: str = "./KnowledgeBase/knowledge-database-V3.zip"
    ollama_chat_model: str = "granite4.2:3b"
    ollama_analysis_model: str = "granite4.2:3b"
    ollama_context_length: int = 4096
    ollama_think: bool = False
    ollama_keep_alive: str = "30m"
    ollama_warm_on_startup: bool = True
    analysis_max_output_length: int = 220
    analysis_num_ctx: int = 1024
    qdrant_path: str = "./data/vector_db"
    qdrant_collection: str = "tict_knowledge_v3"
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "tict_poc"
    knowledge_base_dir: str = "./data/knowledge_base_v3"
    embedding_dimension: int = 1024
    retrieval_top_k: int = 250
    rag_prompt_char_limit: int = 2400
    rag_history_char_limit: int = 400
    chunk_size: int = 700
    chunk_overlap: int = 100
    embedding_batch_size: int = 8
    max_input_length: int = 4000
    max_output_length: int = 300
    generation_timeout: int = 120
    embedding_timeout: int = 600
    rate_limit_per_minute: int = 30

    # Authentication (A07). When TICT_AUTH_SECRET is set, protected routes accept signed
    # HMAC tokens/sessions. When OIDC_ISSUER (and optionally OIDC_AUDIENCE) is set,
    # they additionally/primarily accept OIDC bearer JWTs verified against the
    # issuer's JWKS (RS256/ES256) or a shared HS256 secret (OIDC_JWT_SECRET).
    auth_secret: str | None = Field(default=None, validation_alias="TICT_AUTH_SECRET")
    # Shared client key that the browser login endpoint exchanges for a session token.
    # If unset, /api/auth/login is unavailable and the UI cannot obtain tokens (fail closed).
    browser_api_key: str | None = Field(default=None, validation_alias="TICT_BROWSER_API_KEY")
    # Auto-login for the single-user local UI: when true (default), the browser can
    # obtain a session token from /api/auth/auto-login without typing a key. Set to 0
    # in multi-user/prod deployments and rely on the API key / OIDC instead.
    auto_login: bool = Field(default=True, validation_alias="TICT_AUTO_LOGIN")
    oidc_issuer: str | None = Field(default=None, validation_alias="OIDC_ISSUER")
    oidc_audience: str | None = Field(default=None, validation_alias="OIDC_AUDIENCE")
    oidc_jwt_secret: str | None = Field(default=None, validation_alias="OIDC_JWT_SECRET")
    jwt_jwks_url: str | None = Field(default=None, validation_alias="JWT_JWKS_URL")

    # Request boundary protection (LLM06 Unbounded Consumption).
    max_request_body_bytes: int = 1 * 1024 * 1024
    max_project_upload_bytes: int = 30 * 1024 * 1024
    rate_limit_window_seconds: int = 60
    rate_limit_analysis_per_minute: int = 10
    # OWASP-recommended conservative defaults; override for clustered/public deployments.
    cors_allow_origins: str = DEFAULT_CORS_ORIGINS
    cors_allow_methods: str = "GET,POST,DELETE"
    cors_allow_headers: str = "Content-Type"
    cors_allow_credentials: bool = False
    trust_proxy_headers: bool = False
    llm_request_timeout_seconds: float = 60.0
    llm_connect_timeout_seconds: float = 10.0
    analysis_timeout_seconds: int = 300
    # Archive ingestion limits (LLM05 Data and Model Poisoning).
    max_zip_bytes: int = 200 * 1024 * 1024
    max_zip_entries: int = 500
    max_zip_uncompressed_bytes: int = 1024 * 1024 * 1024
    max_zip_ratio: float = 100.0
    max_zip_single_member_bytes: int = 64 * 1024 * 1024

    # --- File logging ---
    log_dir: str = Field(default="./logs", validation_alias="LOG_DIR")
    log_retention_days: int = Field(default=30, validation_alias="LOG_RETENTION_DAYS")
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")

    def model_post_init(self, __context) -> None:
        if self.embedding_mode not in {"ollama", "manual"}:
            raise ValueError("EMBEDDING_MODE must be either 'ollama' or 'manual'")
        for name in (
            "qdrant_path",
            "knowledge_base_dir",
            "manual_vectorizer_path",
            "manual_training_archive",
            "log_dir",
        ):
            value = getattr(self, name)
            if isinstance(value, str) and not Path(value).is_absolute():
                setattr(self, name, str(PROJECT_ROOT / value))

    @field_validator(
        "max_request_body_bytes",
        "max_project_upload_bytes",
        "max_zip_bytes",
        "max_zip_uncompressed_bytes",
        "max_zip_entries",
        "max_zip_ratio",
        "max_zip_single_member_bytes",
        "rate_limit_per_minute",
        "rate_limit_window_seconds",
        "rate_limit_analysis_per_minute",
        "generation_timeout",
        "embedding_timeout",
    )
    @classmethod
    def _must_be_positive(cls, value, info):
        if value <= 0:
            raise ValueError(f"{info.field_name} must be positive")
        return value

    @property
    def cors_origins(self) -> list[str]:
        return [origin.strip() for origin in self.cors_allow_origins.split(",") if origin.strip()]

    @property
    def cors_methods(self) -> list[str]:
        return [method.strip().upper() for method in self.cors_allow_methods.split(",") if method.strip()]

    @property
    def cors_headers(self) -> list[str]:
        return [header.strip() for header in self.cors_allow_headers.split(",") if header.strip()]

    @property
    def embedding_version(self) -> str | None:
        return self.manual_embedding_version if self.embedding_mode == "manual" else None


settings = Settings()

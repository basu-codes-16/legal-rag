from pathlib import Path
from dotenv import load_dotenv
load_dotenv()

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths
    data_dir: Path = Field(default=Path("data"))
    chroma_dir: Path = Field(default=Path("chroma_db"))

    # Chunking
    chunk_target_tokens: int = Field(default=512, ge=64)
    chunk_max_tokens: int = Field(default=768, ge=128)
    chunk_overlap_tokens: int = Field(default=51, ge=0)

    # Embeddings
    embedding_model: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    embedding_device: str = Field(default="cpu")

    # Chroma
    chroma_collection_name: str = Field(default="legal_rag")

    # LLM API keys
    groq_api_key: str = Field(default="")
    gemini_api_key: str = Field(default="")
    openrouter_api_key: str = Field(default="")

    # ── Per-agent model assignments ───────────────────────────────────────────
    # All default to Groq. Gemini is intentionally excluded from tool-calling
    # nodes due to active LangGraph incompatibilities (issues #417, #4780).
    retriever_model: str = Field(default="groq:llama-3.1-8b-instant")
    cross_ref_model: str = Field(default="groq:llama-3.1-8b-instant")
    orchestrator_model: str = Field(default="groq:llama-3.3-70b")
    analyst_model: str = Field(default="groq:llama-3.3-70b")
    synthesizer_model: str = Field(default="groq:llama-3.3-70b")

    @field_validator("chunk_max_tokens")
    @classmethod
    def max_must_exceed_target(cls, v: int, info) -> int:
        target = info.data.get("chunk_target_tokens", 512)
        if v < target:
            raise ValueError(
                f"chunk_max_tokens ({v}) must be >= chunk_target_tokens ({target})"
            )
        return v


# Singleton — import this everywhere instead of instantiating Settings directly
settings = Settings()

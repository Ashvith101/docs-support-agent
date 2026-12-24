"""Runtime settings, read from the environment (see ``.env.example``)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=REPO_ROOT / ".env", extra="ignore")

    database_url: str = "postgresql://localhost:5432/docs_agent"

    # Documentation source: a public git repository of Markdown / MDX files.
    docs_repo_url: str = "https://github.com/pipecat-ai/docs"
    docs_site_url: str = "https://docs.pipecat.ai"
    docs_dir: Path = REPO_ROOT / "data" / "pipecat-docs"

    # Local embedding model (384 dimensions, runs on CPU through ONNX Runtime).
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dim: int = 384

    # Chunking
    chunk_max_chars: int = 1600
    chunk_overlap_chars: int = 200

    # Retrieval. "pages" (vector search, then rank whole pages) is the default because it
    # scored best on the evaluation set (see evals/README.md). "vector", "hybrid" and
    # "keyword" stay available for comparison.
    retrieval_mode: str = "pages"
    top_k: int = 5
    candidates_per_method: int = 30
    rrf_k: int = 60
    page_candidates: int = 40  # chunks fetched before pages are ranked
    page_extra_chunks: int = 2  # a page's score = best chunk + weight x the next N chunks
    page_extra_weight: float = 0.2
    chunks_per_page: int = 2  # chunks returned from each page

    # Answering
    llm_provider: str = "groq"  # "groq" or "gemini"
    groq_api_key: str = ""
    chat_model: str = "openai/gpt-oss-120b"
    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.5-flash"
    # Put the search results for the question into the first model call, so most
    # questions need one model call and not two or more.
    prefetch: bool = True
    max_agent_steps: int = 6

    cors_origins: str = "http://localhost:3000"

    # Requests per minute, per client address
    chat_rate_per_min: int = 10
    search_rate_per_min: int = 60

    # MCP server over HTTP: JSON object of sha256(key) -> scopes. Empty disables HTTP.
    mcp_api_keys: str = ""
    mcp_public_url: str = ""

    @property
    def llm_configured(self) -> bool:
        return bool(self.gemini_api_key if self.llm_provider == "gemini" else self.groq_api_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()

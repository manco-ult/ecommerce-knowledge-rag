from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_project_env() -> None:
    """Use this project's file for helpers which still read os.environ."""
    load_dotenv(ENV_FILE, override=True)


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=ENV_FILE, env_file_encoding="utf-8", extra="ignore",
    )

    @classmethod
    def settings_customise_sources(cls, settings_cls, init_settings, env_settings,
                                   dotenv_settings, file_secret_settings):
        # A dependency can inject another .env into os.environ at import time.
        return init_settings, dotenv_settings, env_settings, file_secret_settings

    knowledge_service_token: SecretStr = SecretStr("")
    commerce_service_token: SecretStr = SecretStr("")
    commerce_api_base_url: str = "http://127.0.0.1:18081"
    openai_api_key: SecretStr = SecretStr("")
    llm_base_url: str = "https://api.deepseek.com"
    llm_model: str = "deepseek-chat"
    query_timeout: float = Field(45, gt=0)
    commerce_timeout: float = Field(5, gt=0)
    milvus_url: str = "http://127.0.0.1:19530"
    milvus_token: SecretStr = SecretStr("")
    policy_collection: str = "kb_policies_v1"
    chunks_collection: str = "kb_chunks"
    item_name_collection: str = "kb_item_names"
    bge_m3_path: str = "BAAI/bge-m3"
    bge_reranker_large: str = "BAAI/bge-reranker-large"
    bge_device: str = "cpu"
    rerank_min_score: float = Field(0.5, ge=0, le=1)
    redis_url: SecretStr = SecretStr("redis://127.0.0.1:6379/0")
    retrieval_cache_enabled: bool = True
    retrieval_cache_ttl: int = Field(3600, gt=0)
    retrieval_cache_timeout: float = Field(0.2, gt=0)
    retrieval_cache_kb_version: str = Field("v1", min_length=1)
    retrieval_cache_version: str = Field("v1", min_length=1)


@lru_cache
def get_settings() -> Settings:
    load_project_env()
    return Settings()

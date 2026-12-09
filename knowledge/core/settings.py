from pathlib import Path

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=Path(__file__).resolve().parents[2] / ".env",
                                      env_file_encoding="utf-8", extra="ignore")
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
    chunks_collection: str = "kb_chunks_v1"
    item_name_collection: str = "kb_item_names_v1"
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

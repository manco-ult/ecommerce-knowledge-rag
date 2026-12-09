import hashlib
import json
import logging

from pydantic import TypeAdapter, ValidationError
from redis.asyncio import Redis
from redis.exceptions import RedisError

from knowledge.schema.evidence import RetrievalHit

log = logging.getLogger(__name__)
HITS = TypeAdapter(list[RetrievalHit])


class RetrievalCache:
    """Cache public document evidence after retrieval and reranking."""

    def __init__(self, settings):
        self.settings = settings
        self.enabled = settings.retrieval_cache_enabled
        self.client = Redis.from_url(
            settings.redis_url.get_secret_value(),
            decode_responses=True,
            socket_connect_timeout=settings.retrieval_cache_timeout,
            socket_timeout=settings.retrieval_cache_timeout,
            retry_on_timeout=False,
        ) if self.enabled else None

    def key(self, query, collection, names):
        settings = self.settings
        payload = {
            "collection": collection,
            "query": query,
            "names": sorted(set(names)),
            "configuration": {
                "milvus_url": settings.milvus_url,
                "bge_m3_path": settings.bge_m3_path,
                "bge_reranker_large": settings.bge_reranker_large,
                "bge_device": settings.bge_device,
                "rerank_min_score": settings.rerank_min_score,
                "llm_model": settings.llm_model,
                "llm_base_url": settings.llm_base_url,
            },
        }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
        return (f"knowledge:retrieval:{settings.retrieval_cache_kb_version}:"
                f"{settings.retrieval_cache_version}:{collection}:{digest}")

    async def get(self, key):
        if self.client is None:
            return None
        try:
            value = await self.client.get(key)
            if value is None:
                return None
            return HITS.validate_json(value) or None
        except (RedisError, OSError, TimeoutError, UnicodeError, ValidationError) as exc:
            log.warning("retrieval_cache read skipped (%s)", type(exc).__name__)
            return None

    async def put(self, key, hits):
        if self.client is None or not hits:
            return
        value = HITS.dump_json(hits).decode("utf-8")
        try:
            await self.client.set(key, value, ex=self.settings.retrieval_cache_ttl)
        except (RedisError, OSError, TimeoutError) as exc:
            log.warning("retrieval_cache write skipped (%s)", type(exc).__name__)

    async def close(self):
        if self.client is not None:
            await self.client.aclose()

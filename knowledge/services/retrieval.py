import asyncio
import logging
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from weakref import WeakValueDictionary

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from knowledge.core.http import ServiceError
from knowledge.schema.evidence import RetrievalHit

log = logging.getLogger(__name__)


class SearchState(TypedDict, total=False):
    collection: str
    query: str
    item_names: list[str]
    embedding_hits: list[RetrievalHit]
    hyde_hits: list[RetrievalHit]
    result: list[RetrievalHit]


class Retrieval:
    """One GPU worker per service. Each query keeps its own two ranked lists."""
    def __init__(self, settings, model, cache=None):
        self.settings = settings
        self.model = model
        self.cache = cache
        # Waiting callers retain their lock. Unused keys disappear automatically.
        self.cache_locks = WeakValueDictionary()
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="milvus-bge")
        self.client = self.encoder = self.reranker = None
        builder = StateGraph(SearchState)
        builder.add_node("vector_search", self.vector_search)
        builder.add_node("hyde_search", self.hyde_search)
        builder.add_node("rrf_rerank", self.rrf_rerank)
        builder.add_edge(START, "vector_search")
        builder.add_edge(START, "hyde_search")
        builder.add_edge(["vector_search", "hyde_search"], "rrf_rerank")
        builder.add_edge("rrf_rerank", END)
        self.graph = builder.compile()

    async def run(self, function, *args):
        try:
            return await asyncio.get_running_loop().run_in_executor(self.worker, function, *args)
        except TimeoutError as exc:
            raise ServiceError(504, "timeout", "文档检索超时。") from exc
        except Exception as exc:
            log.warning("检索依赖异常 %s (%s)", function.__name__, type(exc).__name__)
            raise ServiceError(503, "unavailable", "文档检索暂不可用。") from exc

    def db(self):
        if self.client is None:
            from pymilvus import MilvusClient
            self.client = MilvusClient(uri=self.settings.milvus_url,
                                       token=self.settings.milvus_token.get_secret_value(), timeout=5)
        return self.client

    def populated(self, collection):
        db = self.db()
        if not db.has_collection(collection, timeout=5):
            return False
        # Milvus statistics may lag behind freshly inserted rows.
        return True

    def hybrid(self, collection, query, names, fields):
        from pymilvus import WeightedRanker
        from knowledge.utils.milvus_util import create_hybrid_search_requests, item_names_filter
        from knowledge.utils.embedding_util import generate_bge_m3_hybrid_vectors
        if self.encoder is None:
            from pymilvus.model.hybrid import BGEM3EmbeddingFunction
            self.encoder = BGEM3EmbeddingFunction(model_name=self.settings.bge_m3_path,
                                                  device=self.settings.bge_device,
                                                  use_fp16=self.settings.bge_device.startswith("cuda"))
        vec = generate_bge_m3_hybrid_vectors(self.encoder, [query])
        expr, params = item_names_filter(names) if names else (None, None)
        requests = create_hybrid_search_requests(vec["dense"][0], vec["sparse"][0], expr=expr, expr_params=params)
        return self.db().hybrid_search(collection_name=collection, reqs=requests,
                                       ranker=WeightedRanker(0.5, 0.5), limit=5,
                                       output_fields=fields, timeout=5)[0]

    async def align(self, name):
        collection = self.settings.item_name_collection
        if not await self.run(self.populated, collection):
            # A manual-only collection can still be filtered by exact item_name.
            return [name], []
        rows = await self.run(self.hybrid, collection, name, [], ["item_name"])
        strong = [h["entity"]["item_name"] for h in rows if h["distance"] >= 0.7]
        if name in strong:
            return [name], []
        if len(strong) == 1:
            return strong, []
        choices = [h["entity"]["item_name"] for h in rows if h["distance"] >= 0.6]
        return [], list(dict.fromkeys(choices))[:3]

    async def search(self, query, collection, names=()):
        names = tuple(names)
        if self.cache is None or not self.cache.enabled:
            return await self._search_uncached(query, collection, names)

        key = self.cache.key(query, collection, names)
        lock = self.cache_locks.setdefault(key, asyncio.Lock())
        async with lock:
            hits = await self.cache.get(key)
            if hits is not None:
                log.info("retrieval_cache hit key=%s", key)
                return hits
            log.info("retrieval_cache miss key=%s", key)
            hits = await self._search_uncached(query, collection, names)
            await self.cache.put(key, hits)
            return hits

    async def _search_uncached(self, query, collection, names):
        if not await self.run(self.populated, collection):
            return []
        
        state = await self.graph.ainvoke({"query": query, "collection": collection, "item_names": list(names)})
        return state["result"]

    async def hits(self, state, query):
        rows = await self.run(self.hybrid, state["collection"], query, state["item_names"],
                              ["chunk_id", "title", "content"])
        hits = []
        for row in rows:
            entity = row["entity"]
            content = entity["content"].strip()
            if content:
                ref = f"{state['collection']}:{entity['chunk_id']}"
                hits.append(RetrievalHit(ref=ref, label=(entity["title"] or ref)[:256],
                                         content=content, score=float(row["distance"])))
        return hits

    async def vector_search(self, state):
        return {"embedding_hits": await self.hits(state, state["query"])}

    async def hyde_search(self, state):
        hypothetical = await self.model.complete(
            "写一小段可能回答问题的检索用假设文档，仅供向量召回。", state["query"])
        return {"hyde_hits": await self.hits(state, hypothetical)}

    def rerank(self, query, hits):
        if self.reranker is None:
            from FlagEmbedding import FlagReranker
            self.reranker = FlagReranker(self.settings.bge_reranker_large, devices=[self.settings.bge_device],
                                         use_fp16=self.settings.bge_device.startswith("cuda"))
        scores = self.reranker.compute_score([[query, h.content] for h in hits], normalize=True)
        if isinstance(scores, (float, int)):
            scores = [scores]
        for hit, score in zip(hits, scores, strict=True):
            hit.score = float(score)
        ranked = sorted((h for h in hits if h.score >= self.settings.rerank_min_score),
                        key=lambda h: h.score, reverse=True)
        for index in range(3, len(ranked)):
            if ranked[index - 1].score - ranked[index].score >= 0.15:
                return ranked[:index]
        return ranked

    async def rrf_rerank(self, state):
        scores = defaultdict(float)
        by_ref = {}
        for ranking in (state["embedding_hits"], state["hyde_hits"]):
            for rank, hit in enumerate(ranking, 1):
                scores[hit.ref] += 1 / (60 + rank)
                by_ref[hit.ref] = hit
        candidates = [by_ref[key] for key in sorted(scores, key=scores.get, reverse=True)[:10]]
        return {"result": await self.run(self.rerank, state["query"], candidates) if candidates else []}

    def close(self):
        self.worker.shutdown(wait=True, cancel_futures=True)
        if self.client is not None:
            self.client.close()

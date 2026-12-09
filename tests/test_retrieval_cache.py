import asyncio
import os
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi.testclient import TestClient
from redis.exceptions import ConnectionError, TimeoutError

from knowledge.app import app
from knowledge.core.deps import lifespan
from knowledge.core.http import ServiceError
from knowledge.core.settings import Settings
from knowledge.schema.evidence import RetrievalHit
from knowledge.services.retrieval import Retrieval
from knowledge.services.retrieval_cache import RetrievalCache


class MemoryRedis:
    def __init__(self):
        self.values = {}
        self.writes = []

    async def get(self, key):
        return self.values.get(key)

    async def set(self, key, value, *, ex):
        self.values[key] = value
        self.writes.append((key, ex))

    async def aclose(self):
        pass


def example_hits():
    return [RetrievalHit(ref="policies:1", label="退货规则", content="质量问题退货运费由商家承担。", score=0.9)]


class CacheApiTests(unittest.TestCase):
    def test_two_users_share_evidence_and_receive_separately_generated_answers(self):
        settings = Settings(_env_file=None, knowledge_service_token="test-service-token",
                            retrieval_cache_enabled=True)
        with patch("knowledge.services.retrieval_cache.Redis.from_url", return_value=MemoryRedis()):
            cache = RetrievalCache(settings)
        retrieval = Retrieval(settings, None, cache)
        retrieval.run = AsyncMock(return_value=True)
        retrieval.graph = SimpleNamespace(ainvoke=AsyncMock(return_value={"result": example_hits()}))
        model = SimpleNamespace(complete=AsyncMock(return_value={
            "answer": "质量问题退货运费由商家承担。", "used": [0], "complete": True,
        }))
        with patch("knowledge.core.deps.get_settings", return_value=settings), \
             patch("knowledge.core.deps.RetrievalCache", return_value=cache), \
             patch("knowledge.core.deps.Retrieval", return_value=retrieval), \
             patch("knowledge.core.deps.AnswerModel", return_value=model), TestClient(app) as client:
            for user in ("user-a", "user-b"):
                response = client.post("/v1/knowledge/query", headers={
                    "Authorization": "Bearer test-service-token",
                }, json={
                    "message_id": user + "-message", "session_id": user + "-session", "sender_id": user,
                    "query": "退货运费谁承担？", "intents": ["return_policy"],
                    "focused_object": None, "recent_messages": [],
                })
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["message_id"], user + "-message")
                self.assertEqual(response.json()["outcome"], "answered")
                self.assertEqual(response.json()["sources"][0]["ref"], "policies:1")
        retrieval.graph.ainvoke.assert_awaited_once()
        self.assertEqual(model.complete.await_count, 2)


class RetrievalCacheTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.settings = Settings(_env_file=None, retrieval_cache_enabled=True, retrieval_cache_ttl=3600)
        self.redis = MemoryRedis()
        with patch("knowledge.services.retrieval_cache.Redis.from_url", return_value=self.redis):
            self.cache = RetrievalCache(self.settings)
        self.retrieval = Retrieval(self.settings, None, self.cache)
        self.retrieval.run = AsyncMock(return_value=True)
        self.retrieval.graph = SimpleNamespace(ainvoke=AsyncMock(return_value={"result": example_hits()}))
        self.addCleanup(self.retrieval.close)
        self.addAsyncCleanup(self.cache.close)

    async def test_hit_skips_original_retrieval_and_returns_independent_objects(self):
        first = await self.retrieval.search("退货规则：运费谁承担？", "policies")
        first[0].content = "调用者修改了本次结果"
        second = await self.retrieval.search("退货规则：运费谁承担？", "policies")
        self.assertEqual(second, example_hits())
        self.assertIsInstance(second[0], RetrievalHit)
        self.retrieval.run.assert_awaited_once()
        self.retrieval.graph.ainvoke.assert_awaited_once()
        self.assertEqual(len(self.redis.writes), 1)
        self.assertEqual(self.redis.writes[0][1], 3600)

    async def test_key_preserves_query_and_separates_collection_names_and_versions(self):
        key = self.cache.key("运费？", "policies", ("型号B", "型号A", "型号A"))
        self.assertEqual(key, self.cache.key("运费？", "policies", ["型号A", "型号B"]))
        for query, collection, names in (
            ("运费？ ", "policies", ["型号A", "型号B"]),
            ("运费？", "manuals", ["型号A", "型号B"]),
            ("运费？", "policies", ["型号A"]),
        ):
            self.assertNotEqual(key, self.cache.key(query, collection, names))
        for field, value in (("retrieval_cache_kb_version", "v2"), ("retrieval_cache_version", "v2"),
                             ("rerank_min_score", 0.8), ("llm_model", "another-model")):
            with self.subTest(field=field):
                with patch.object(self.cache, "settings", self.settings.model_copy(update={field: value})):
                    self.assertNotEqual(key, self.cache.key("运费？", "policies", ["型号A", "型号B"]))

    async def test_different_inputs_execute_separate_searches(self):
        for args in (("运费？", "policies"), ("退货条件？", "policies"),
                     ("运费？", "manuals"), ("运费？", "policies", ["型号A"])):
            await self.retrieval.search(*args)
        self.assertEqual(self.retrieval.graph.ainvoke.await_count, 4)
        self.assertEqual(len(self.redis.values), 4)

    async def test_corrupt_cache_falls_back_and_replaces_value(self):
        key = self.cache.key("运费？", "policies", ())
        for value in ("invalid-json", '{"answer":"错误结构"}',
                      '[{"ref":"x","label":"x","content":"x","score":"invalid"}]'):
            self.redis.values[key] = value
            self.assertEqual(await self.retrieval.search("运费？", "policies"), example_hits())
        self.assertEqual(self.retrieval.graph.ainvoke.await_count, 3)

    async def test_redis_connection_and_timeout_errors_preserve_results(self):
        for failure in (ConnectionError("offline"), TimeoutError("slow")):
            with self.subTest(failure=type(failure).__name__):
                with patch.object(self.redis, "get", AsyncMock(side_effect=failure)), \
                     patch.object(self.redis, "set", AsyncMock(side_effect=failure)):
                    self.assertEqual(await self.retrieval.search("运费？", "policies"), example_hits())
        self.assertEqual(self.retrieval.graph.ainvoke.await_count, 2)

    async def test_empty_results_failures_and_cancellation_are_not_cached(self):
        self.retrieval.graph.ainvoke.return_value = {"result": []}
        for _ in range(2):
            self.assertEqual(await self.retrieval.search("运费？", "policies"), [])
        self.retrieval.graph.ainvoke.side_effect = ServiceError(503, "unavailable", "检索不可用")
        with self.assertRaises(ServiceError):
            await self.retrieval.search("运费？", "policies")
        self.retrieval.graph.ainvoke.side_effect = asyncio.CancelledError()
        with self.assertRaises(asyncio.CancelledError):
            await self.retrieval.search("运费？", "policies")
        self.assertEqual(self.redis.values, {})
        self.retrieval.graph.ainvoke.side_effect = None
        self.retrieval.graph.ainvoke.return_value = {"result": example_hits()}
        self.assertEqual(await self.retrieval.search("运费？", "policies"), example_hits())

    async def test_disabled_cache_bypasses_redis(self):
        self.cache.enabled = False
        with patch.object(self.redis, "get", AsyncMock()) as get:
            await self.retrieval.search("运费？", "policies")
            await self.retrieval.search("运费？", "policies")
            get.assert_not_awaited()
        self.assertEqual(self.redis.writes, [])
        self.assertEqual(self.retrieval.graph.ainvoke.await_count, 2)

    async def test_same_key_concurrency_reuses_successful_search(self):
        async def slow_search(state):
            await asyncio.sleep(0.02)
            return {"result": example_hits()}

        self.retrieval.graph.ainvoke.side_effect = slow_search
        results = await asyncio.gather(*(self.retrieval.search("运费？", "policies") for _ in range(8)))
        self.assertTrue(all(result == example_hits() for result in results))
        self.retrieval.graph.ainvoke.assert_awaited_once()
        self.assertEqual(len(self.retrieval.cache_locks), 0)

    async def test_lifespan_closes_resources_even_when_graph_initialization_fails(self):
        cache = SimpleNamespace(close=AsyncMock())
        retrieval = SimpleNamespace(close=lambda: None)
        with patch("knowledge.core.deps.get_settings", return_value=self.settings), \
             patch("knowledge.core.deps.RetrievalCache", return_value=cache), \
             patch("knowledge.core.deps.Retrieval", return_value=retrieval), \
             patch.object(retrieval, "close") as close, \
             patch("knowledge.core.deps.build_graph", side_effect=RuntimeError("initialization failed")):
            with self.assertRaises(RuntimeError):
                async with lifespan(SimpleNamespace(state=SimpleNamespace())):
                    self.fail("Initialization should fail before serving requests")
            close.assert_called_once()
            cache.close.assert_awaited_once()


@unittest.skipUnless(os.environ.get("RUN_REDIS_CACHE_TEST") == "1", "requires local Redis")
class LiveRedisCacheTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.settings = Settings(_env_file=None, retrieval_cache_enabled=True,
                                 redis_url=os.environ.get("TEST_REDIS_URL", "redis://127.0.0.1:6379/0"),
                                 retrieval_cache_ttl=2)
        self.cache = RetrievalCache(self.settings)
        self.addAsyncCleanup(self.cache.close)
        await self.cache.client.ping()
        self.collection = "cache_test_" + uuid.uuid4().hex
        self.key = self.cache.key("运费？", self.collection, ())
        self.addAsyncCleanup(self.delete_test_key)
        self.retrieval = Retrieval(self.settings, None, self.cache)
        self.retrieval.run = AsyncMock(return_value=True)
        self.retrieval.graph = SimpleNamespace(ainvoke=AsyncMock(return_value={"result": example_hits()}))
        self.addCleanup(self.retrieval.close)

    async def delete_test_key(self):
        await self.cache.client.delete(self.key)

    async def test_real_string_json_ttl_expiration_and_cross_instance_hit(self):
        await self.retrieval.search("运费？", self.collection)
        self.assertEqual(await self.cache.client.type(self.key), "string")
        value = await self.cache.client.get(self.key)
        self.assertIn("质量问题", value)
        self.assertGreater(await self.cache.client.pttl(self.key), 0)
        await asyncio.sleep(0.15)
        before = await self.cache.client.pttl(self.key)
        second_cache = RetrievalCache(self.settings)
        self.addAsyncCleanup(second_cache.close)
        self.assertEqual(await second_cache.get(self.key), example_hits())
        self.assertLessEqual(await self.cache.client.pttl(self.key), before)
        await self.retrieval.search("运费？", self.collection)
        self.retrieval.graph.ainvoke.assert_awaited_once()
        await asyncio.sleep(2.05)
        self.assertIsNone(await self.cache.client.get(self.key))
        await self.retrieval.search("运费？", self.collection)
        self.assertEqual(self.retrieval.graph.ainvoke.await_count, 2)

    async def test_real_corrupt_value_is_rebuilt(self):
        await self.cache.client.set(self.key, "broken-json", ex=2)
        self.assertEqual(await self.retrieval.search("运费？", self.collection), example_hits())
        self.assertEqual(await self.cache.get(self.key), example_hits())

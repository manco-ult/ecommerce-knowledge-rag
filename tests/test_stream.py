import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from knowledge.api.query_router import stream_query
from knowledge.processor.query_process.v1_graph import build_graph
from knowledge.schema.evidence import RetrievalHit
from knowledge.schema.v1 import KnowledgeRequest


class KnowledgeStreamTests(unittest.IsolatedAsyncioTestCase):
    async def run_graph(self, used):
        body = KnowledgeRequest(message_id="m", sender_id="u", session_id="s", query="运费",
                                intents=["return_policy"], focused_object=None, recent_messages=[])
        hits = [RetrievalHit(ref="kb:1", label="规则", content="内部证据原文", score=1.0)]
        retrieval = SimpleNamespace(search=AsyncMock(return_value=hits))
        model = SimpleNamespace(complete=AsyncMock(return_value={"answer": "回复", "used": used, "complete": True}))
        settings = SimpleNamespace(query_timeout=3, policy_collection="policies")
        graph = build_graph(None, retrieval, model, settings)
        app = SimpleNamespace(state=SimpleNamespace(graph=graph, settings=settings))
        frames = [frame async for frame in stream_query(body, app)]
        self.assertNotIn("内部证据原文", "".join(frames))
        return [json.loads(f.split("data: ")[1]) for f in frames]

    async def test_only_validated_answer_follows_progress(self):
        events = await self.run_graph([0])
        self.assertEqual([e.get("stage") for e in events], ["policy", "answer", None])
        self.assertEqual(events[-1]["sources"][0]["ref"], "kb:1")
        self.assertEqual(events[-1]["outcome"], "answered")

    async def test_invalid_source_never_streams_draft(self):
        events = await self.run_graph([7])
        self.assertEqual(events[-1]["code"], "upstream_failure")
        self.assertFalse(any("answer" in event for event in events))

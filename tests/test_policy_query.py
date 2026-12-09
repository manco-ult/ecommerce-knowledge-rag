import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from knowledge.core.http import ServiceError
from knowledge.core.settings import Settings
from knowledge.processor.query_process.v1_graph import build_graph
from knowledge.schema.v1 import KnowledgeRequest
from knowledge.services.model import AnswerModel


async def captured_query(model, question, history, intent="return_policy"):
    retrieval = SimpleNamespace(search=AsyncMock(return_value=[]))
    graph = build_graph(None, retrieval, model, SimpleNamespace(policy_collection="policies"))
    request = KnowledgeRequest(
        message_id="sample", session_id="sample", sender_id="sample", focused_object=None,
        query=question, intents=[intent],
        recent_messages=[{"role": role, "text": text} for role, text in history],
    )
    await graph.ainvoke({"request": request})
    retrieval.search.assert_awaited_once()
    return retrieval.search.await_args.args[0]


class PolicyQueryTests(unittest.IsolatedAsyncioTestCase):
    async def test_stable_base(self):
        model = SimpleNamespace(complete=AsyncMock(return_value={"context_facts": []}))
        question = "退货运费谁承担？"
        for history in ([], [("user", "你好")], [("user", "发票开好了")]):
            self.assertEqual(await captured_query(model, question, history), "退货规则：" + question)
        self.assertEqual(model.complete.await_count, 2)
        self.assertTrue(all(call.kwargs["structured"] for call in model.complete.await_args_list))

    async def test_facts_follow_history(self):
        history = [("user", "我刚签收，商品有质量问题"), ("user", "包装破损")]
        facts = ["包装破损", "商品有质量问题", "刚签收", "包装破损"]
        for selection in (facts, list(reversed(facts))):
            model = SimpleNamespace(complete=AsyncMock(return_value={"context_facts": selection}))
            self.assertEqual(await captured_query(model, "那运费呢？", history),
                             "退货规则：那运费呢？（相关条件：刚签收；商品有质量问题；包装破损）")

    async def test_invalid_output_reaches_upstream_failure(self):
        for result in ({}, {"context_facts": "运费"}, {"context_facts": [1]}, {"context_facts": [" "]},
                       {"context_facts": ["并未提过"]}, {"context_facts": ["品有质量"]}):
            with self.subTest(result=result):
                model = SimpleNamespace(complete=AsyncMock(return_value=result))
                with self.assertRaises(ServiceError) as error:
                    await captured_query(model, "那运费呢？", [("user", "商品"), ("user", "有质量问题")])
                self.assertEqual((error.exception.status, error.exception.code), (502, "upstream_failure"))


@unittest.skipUnless(os.environ.get("RUN_LIVE_POLICY_TEST") == "1", "requires configured LLM")
class LivePolicyQueryTests(unittest.IsolatedAsyncioTestCase):
    async def test_relevance(self):
        question = "退货运费谁承担？"
        quality = [("user", "商品有质量问题，准备退货")]
        cases = [
            ("无历史", [], question, None, None),
            ("闲聊", [("user", "你好呀"), ("bot", "你好，有什么可以帮你？")], question, None, None),
            ("发票", [("user", "我想开电子发票。")], question, None, None),
            ("换题", quality, "换个问题，七天无理由退货的运费谁承担？", None, None),
            ("质量追问", quality, "那运费呢？", "质量问题", None),
            ("无理由追问", [("user", "我要七天无理由退货。")], "那运费呢？", "七天无理由", None),
            ("完整问句", quality, question, "质量问题", None),
            ("纠正", quality + [("user", "说错了，商品没有坏，我想七天无理由退货。")],
             "那运费呢？", "七天无理由", "有质量问题"),
        ]
        async with httpx.AsyncClient() as http:
            model = AnswerModel(Settings(), http)
            for label, history, text, required, obsolete in cases:
                with self.subTest(case=label):
                    actual = await captured_query(model, text, history)
                    base = "退货规则：" + text
                    self.assertTrue(actual.startswith(base))
                    extra = actual[len(base):]
                    if required is None:
                        self.assertEqual(extra, "", "误加无关条件")
                    else:
                        self.assertIn(required, extra, "遗漏必要条件")
                    if obsolete:
                        self.assertNotIn(obsolete, extra, "误加已纠正条件")

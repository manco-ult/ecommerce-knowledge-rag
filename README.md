# 电商知识检索与问答服务

基于 FastAPI、LangGraph、Milvus、BGE-M3 和 Redis 的 RAG 服务。政策和商品手册提供文档证据，电商接口提供按用户读取的订单及物流事实。服务返回回答状态和引用来源。

原问题与 HyDE 假设答案分别进行稠密、稀疏混合检索，再通过 RRF 融合和 BGE Reranker 重排。本项目的改造将政策查询改为由 Python 根据模型提取的历史条件确定性生成，并增加 Redis 证据缓存。命中时跳过 HyDE、召回和重排。

- `knowledge/` 包含查询 API、检索和回答编排。
- `knowledge-import-backend/` 包含文档解析、切片、向量化与入库代码。
- `demo_documents/` 提供 5 篇模拟政策和 6 篇模拟商品手册。
- 需要客服前端、会话和业务数据时，参见配套项目 `ecommerce-support-agent` 的 [启动说明](https://github.com/manco-ult/ecommerce-support-agent#本地启动)。纯政策查询可以单独运行。

## 知识检索界面

![独立知识库页面展示退货运费问题、引用的退换货规则以及检索和回答阶段](docs/images/rag.png)

图中回答来自模拟退换货规则。检索服务返回引用来源，页面展开了“检索店铺规则”和“基于证据生成回答”两个阶段。

截图使用[独立演示页](knowledge/front/chat.html)和本地临时适配器，将旧版页面的请求转到 `POST /v1/knowledge/query`。当前服务不托管该旧版页面。可按下方[验收步骤](#验收与缓存演示)在接口文档中复现同一查询，或使用配套客服前端体验实时进度。

默认请求返回 JSON。设置请求头 `Accept: text/event-stream` 后，接口通过 `progress` 推送阶段信息，完成引用校验后通过 `done` 返回答案与来源。流内错误通过 `error` 返回。

## 本地启动

准备 Docker Compose、uv 和 Python 3.11 或 3.12。推荐 Linux 或 WSL。GPU 环境可将 `BGE_DEVICE` 设为 `cuda:0`。CPU 可以运行，首次加载和检索耗时会更长。

先在仓库根目录启动 Milvus 和 Redis。如果本机已在运行兼容的 Milvus 与 Redis，可直接在 `.env` 设置连接地址。

```bash
docker compose up -d --wait
cp .env.example .env
uv sync --locked --python 3.11 --extra retrieval --extra demo-import
```

准备 BGE-M3 和 BGE Reranker Large 模型权重。将 `BGE_M3_PATH`、`BGE_RERANKER_LARGE` 设为模型目录的绝对路径。填写 `OPENAI_API_KEY`、`LLM_BASE_URL` 和 `LLM_MODEL`，并为 `KNOWLEDGE_SERVICE_TOKEN` 设置一个本地令牌。如果要连 Agent 和中台，让相关服务使用相同的对应令牌。仅导入演示 Markdown 文档时可以跳过 MinerU 配置。

```bash
uv run --no-sync python demo_documents/import_demo_documents.py
uv run --no-sync uvicorn knowledge.app:app --host 127.0.0.1 --port 8001
```

导入完成会打印 `documents=11, chunks=15, item_names=6`。相同文件使用确定的文档和分片标识，重复导入会更新对应记录。文档内容为演示资料。

## 验收与缓存演示

1. 打开 [健康检查](http://127.0.0.1:8001/health)。在 [接口文档](http://127.0.0.1:8001/docs) 点击 **Authorize**，填写本地 Knowledge 令牌。
2. 在 `POST /v1/knowledge/query` 提交下方请求。预期 `outcome` 为 `answered`，并有文档引用。
3. 将 `message_id` 改为 `demo-2` 后重复请求。检索键相同时可复用 Redis 文档证据。回答阶段仍会调用模型。比较冷查询和重复命中时，记录模型是否已预热及测试环境。
4. 连接中台后，可以从客服页面发送空气炸锅商品卡片，询问“说明书里炸篮怎么清洗？”，在客服页面查看回答，在知识接口的 `sources` 字段核对引用。

```json
{
  "message_id": "demo-1",
  "session_id": "demo",
  "sender_id": "u1001",
  "query": "商品有质量问题退货，运费谁承担？需要保留哪些凭证？",
  "intents": ["return_policy"],
  "focused_object": null,
  "recent_messages": []
}
```

运行测试使用 `uv run --no-sync python -m unittest discover -s tests -v`。使用完毕可以停止 Uvicorn 并执行 `docker compose stop`。

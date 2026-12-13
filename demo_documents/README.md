# AI 客服模拟问答资料

本目录包含五篇虚构店铺规则和六篇模拟商品手册。分片保留“模拟测试”标识。价格、库存、订单状态和物流记录由电商中台提供。

从仓库根目录按 [启动说明](../README.md) 安装依赖和模型权重、启动 Milvus 和 Redis，再执行：

```bash
uv run --no-sync python demo_documents/import_demo_documents.py
```

政策、手册和商品名称分别进入 `.env` 中的 `POLICY_COLLECTION`、`CHUNKS_COLLECTION` 与 `ITEM_NAME_COLLECTION`。原始文件和问题样例见 [manifest.json](manifest.json)，写入记录见 [import_record.json](import_record.json)。再次导入同一文件会更新对应记录并清理相关检索缓存。

政策可以试问“商品有质量问题退货，运费谁承担？”。手册可以先发送“美的空气炸锅 5L”商品卡片，再问“说明书里炸篮怎么清洗？”。

# 文档导入器

批量导入演示资料请参见 [RAG 仓库启动说明](../README.md)。以下步骤用于单独导入本地文档。

在本目录复制 `.env.example` 为 `.env`，填好 Milvus 地址、BGE-M3 模型目录和目标集合。Markdown 和 TXT 在本地解析。PDF、Word 等格式使用 MinerU 云端解析，需要配置 `MINERU_API_KEY`，并且文件内容会发送到该服务。

```bash
uv sync --locked --python 3.11
uv run --no-sync python import_document.py /path/to/document.md --item-name "商品名称"
```

商品名称应与检索侧筛选值一致。导入政策资料时，将 `IMPORT_COLLECTION` 设置为查询服务的政策集合。相同文件内容重复导入会更新相同分片。

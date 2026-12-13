"""Import one local document into Milvus from the command line."""
import argparse
import hashlib
import io
import os
import sys
import time
import zipfile
from pathlib import Path

import httpx
from dotenv import load_dotenv
from pymilvus import DataType, MilvusClient

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")

from knowledge.processor.import_process.nodes.ducment_split import DocumentSplitNode


def extract_document(path: Path) -> str:
    if path.suffix.lower() in {".md", ".txt"}:
        return path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() not in {".pdf", ".doc", ".docx", ".ppt", ".pptx", ".png", ".jpg", ".jpeg"}:
        raise ValueError("不支持的文件类型")
    token = os.environ.get("MINERU_API_KEY", "")
    if not token:
        raise ValueError("请配置 MINERU_API_KEY")
    headers = {"Authorization": f"Bearer {token}"}
    with httpx.Client(timeout=60, follow_redirects=True, trust_env=False) as client:
        response = client.post("https://mineru.net/api/v4/file-urls/batch", headers=headers,
                               json={"files": [{"name": path.name}], "model_version": "vlm"})
        response.raise_for_status()
        data = response.json()
        if data.get("code") != 0:
            raise RuntimeError(f"MinerU 创建任务失败: {data.get('msg', '未知错误')}")
        batch = data["data"]["batch_id"]
        upload_url = data["data"]["file_urls"][0]
        with path.open("rb") as source:
            response = client.put(upload_url, content=source)
        response.raise_for_status()
        deadline = time.monotonic() + 900
        while time.monotonic() < deadline:
            response = client.get(f"https://mineru.net/api/v4/extract-results/batch/{batch}", headers=headers)
            response.raise_for_status()
            result = response.json()
            if result.get("code") != 0:
                raise RuntimeError(f"MinerU 查询失败: {result.get('msg', '未知错误')}")
            entries = result["data"].get("extract_result", [])
            if entries and entries[0]["state"] == "failed":
                raise RuntimeError(f"MinerU 解析失败: {entries[0].get('err_msg', '未知错误')}")
            if entries and entries[0]["state"] == "done":
                archive = client.get(entries[0]["full_zip_url"])
                archive.raise_for_status()
                with zipfile.ZipFile(io.BytesIO(archive.content)) as z:
                    files = [n for n in z.namelist() if n.endswith("full.md")]
                    if len(files) != 1:
                        raise RuntimeError("MinerU 结果中未找到唯一的 Markdown 文件")
                    return z.read(files[0]).decode("utf-8")
            time.sleep(3)
    raise TimeoutError("MinerU 解析超时")


def embed(chunks):
    from FlagEmbedding import BGEM3FlagModel

    model_path = os.environ.get("BGE_M3_PATH")
    if not model_path or not Path(model_path).expanduser().is_dir():
        raise ValueError("BGE_M3_PATH 必须指向 WSL 本地 BGE-M3 模型目录")
    device = os.getenv("BGE_DEVICE", "cpu")
    model = BGEM3FlagModel(
        str(Path(model_path).expanduser()),
        devices=[device],
        use_fp16=device.startswith("cuda"),
    )
    result = model.encode(
        [chunk["content"] for chunk in chunks],
        batch_size=8,
        return_dense=True,
        return_sparse=True,
        return_colbert_vecs=False,
    )
    dense = result["dense_vecs"]
    sparse = result["lexical_weights"]
    if dense.shape != (len(chunks), 1024) or len(sparse) != len(chunks):
        raise ValueError("BGE-M3 返回的向量数量或维度不匹配")
    return [
        (vector.tolist(), {int(token): float(weight) for token, weight in weights.items() if weight})
        for vector, weights in zip(dense, sparse, strict=True)
    ]


def store(path, chunks, vectors, item_name):
    collection = os.getenv("IMPORT_COLLECTION", "kb_chunks_v1")
    client = MilvusClient(uri=os.getenv("MILVUS_URL", "http://127.0.0.1:19530"), timeout=10)
    try:
        if not client.has_collection(collection):
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("chunk_id", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("document_id", DataType.VARCHAR, max_length=64)
            schema.add_field("file_title", DataType.VARCHAR, max_length=1024)
            schema.add_field("title", DataType.VARCHAR, max_length=4096)
            schema.add_field("parent_title", DataType.VARCHAR, max_length=4096)
            schema.add_field("item_name", DataType.VARCHAR, max_length=1024)
            schema.add_field("content", DataType.VARCHAR, max_length=65535)
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            index = client.prepare_index_params()
            index.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
            index.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
            client.create_collection(collection, schema=schema, index_params=index)
        document_id = hashlib.sha256(path.read_bytes()).hexdigest()
        rows = []
        for number, (chunk, vector) in enumerate(zip(chunks, vectors, strict=True)):
            chunk_id = hashlib.sha256(f"{document_id}:{number}".encode()).hexdigest()
            dense_vector, sparse_vector = vector
            rows.append({"chunk_id": chunk_id, "document_id": document_id, "file_title": path.name,
                         "title": chunk.get("title") or "", "parent_title": chunk.get("parent_title") or "",
                         "item_name": item_name, "content": chunk["content"],
                         "dense_vector": dense_vector, "sparse_vector": sparse_vector})
        result = client.upsert(collection_name=collection, data=rows)
        client.flush(collection)
        return collection, document_id, result["upsert_count"]
    finally:
        client.close()


def main():
    parser = argparse.ArgumentParser(description="将文档解析、切片、向量化并写入 Milvus")
    parser.add_argument("file", type=Path)
    parser.add_argument("--item-name", help="商品手册所属商品的名称，默认使用文件名（不含扩展名）")
    args = parser.parse_args()
    path = args.file.resolve(strict=True)
    if not path.is_file():
        raise ValueError("输入必须是文件")
    content = extract_document(path)
    if not content.strip():
        raise ValueError("解析结果为空")
    chunks = DocumentSplitNode().process({"md_content": content, "file_title": path.stem})["chunks"]
    if not chunks:
        raise ValueError("文档没有生成切片")
    item_name = args.item_name.strip() if args.item_name else path.stem
    collection, document_id, count = store(path, chunks, embed(chunks), item_name)
    print(f"已写入 {count} 条切片，集合 {collection}，文档标识 {document_id}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"导入失败: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)

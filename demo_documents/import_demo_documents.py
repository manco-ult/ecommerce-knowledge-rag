"""Seed the demo corpus using the sibling document import project's pipeline."""
import hashlib
import importlib.util
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

CORPUS = Path(__file__).resolve().parent
QUERY_ROOT = CORPUS.parent
IMPORT_ROOT = QUERY_ROOT.parent / "knowledge-import-backend"


def main():
    # Both projects use the top-level package name "knowledge". Load only the
    # query settings file before adding the import project's package root.
    spec = importlib.util.spec_from_file_location("demo_settings", QUERY_ROOT / "knowledge/core/settings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    settings = module.get_settings()
    from pymilvus import DataType, MilvusClient
    from redis import Redis

    os.environ["MILVUS_URL"] = settings.milvus_url
    os.environ["BGE_M3_PATH"] = settings.bge_m3_path
    os.environ["BGE_DEVICE"] = settings.bge_device
    sys.path.insert(0, str(IMPORT_ROOT))
    import import_document

    manifest = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
    documents = []
    all_chunks = []
    for entry in manifest["documents"]:
        path = CORPUS / entry["file"]
        chunks = import_document.DocumentSplitNode().process({
            "md_content": import_document.extract_document(path), "file_title": path.stem,
        })["chunks"]
        if not chunks or any("模拟测试" not in chunk["content"] for chunk in chunks):
            raise ValueError("Every demo chunk must preserve its simulation label")
        documents.append((entry, path, chunks, len(all_chunks)))
        all_chunks.extend(chunks)

    names = sorted({entry["item_name"] for entry in manifest["documents"] if entry["kind"] == "manual"})
    vectors = import_document.embed(all_chunks + [{"content": name} for name in names])
    record = {"version": manifest["version"], "imported_at": datetime.now(timezone.utc).isoformat(),
              "embedding_dimension": 1024, "documents": []}
    record_path = CORPUS / "import_record.json"
    for entry, path, chunks, start in documents:
        collection = settings.policy_collection if entry["kind"] == "policy" else settings.chunks_collection
        os.environ["IMPORT_COLLECTION"] = collection
        collection, document_id, count = import_document.store(
            path, chunks, vectors[start:start + len(chunks)], entry["item_name"])
        record["documents"].append({**entry, "collection": collection, "document_id": document_id,
                                    "chunk_count": count})
        record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"imported {entry['file']} -> {collection}, chunks={count}", flush=True)

    client = MilvusClient(uri=settings.milvus_url, token=settings.milvus_token.get_secret_value(), timeout=10)
    try:
        collection = settings.item_name_collection
        if not client.has_collection(collection):
            schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("pk", DataType.VARCHAR, is_primary=True, max_length=64)
            schema.add_field("file_title", DataType.VARCHAR, max_length=1024)
            schema.add_field("item_name", DataType.VARCHAR, max_length=1024)
            schema.add_field("dense_vector", DataType.FLOAT_VECTOR, dim=1024)
            schema.add_field("sparse_vector", DataType.SPARSE_FLOAT_VECTOR)
            indexes = client.prepare_index_params()
            indexes.add_index(field_name="dense_vector", index_type="AUTOINDEX", metric_type="COSINE")
            indexes.add_index(field_name="sparse_vector", index_type="SPARSE_INVERTED_INDEX", metric_type="IP")
            client.create_collection(collection, schema=schema, index_params=indexes)
        rows = [{"pk": hashlib.sha256(("demo-name:" + name).encode()).hexdigest(),
                 "file_title": f"模拟测试使用说明——{name}", "item_name": name,
                 "dense_vector": dense, "sparse_vector": sparse}
                for name, (dense, sparse) in zip(names, vectors[len(all_chunks):], strict=True)]
        client.upsert(collection_name=collection, data=rows)
        client.flush(collection)
        record["item_names"] = {"collection": collection, "names": names, "count": len(rows)}
    finally:
        client.close()

    # Invalidate only the document caches for the collections changed here.
    redis = Redis.from_url(settings.redis_url.get_secret_value(), socket_connect_timeout=0.5, socket_timeout=0.5)
    try:
        removed = 0
        for collection in {settings.policy_collection, settings.chunks_collection}:
            keys = list(redis.scan_iter(match=f"knowledge:retrieval:*:*:{collection}:*", count=100))
            if keys:
                removed += redis.delete(*keys)
        record["invalidated_cache_keys"] = removed
    finally:
        redis.close()
    record_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"completed: documents={len(documents)}, chunks={len(all_chunks)}, item_names={len(names)}", flush=True)


if __name__ == "__main__":
    main()

"""Ingest helper: read text files, chunk, embed, and store in Pinecone.

Usage (example):
    python scripts/ingest.py --source ./data --index my-index --chunk-size 500 --overlap 50

The script intentionally keeps network calls inside `main()` so it is safe to
import for unit testing without contacting Pinecone.
"""
from __future__ import annotations

import argparse
import os
import glob
import logging
from typing import List, Dict, Iterable

from dotenv import load_dotenv


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Chunk text into chunks of approximately `chunk_size` words with `overlap`.

    This simple implementation splits on whitespace and creates sliding-window
    chunks. For more advanced behavior you can split on sentences or use a
    token-based splitter.
    """
    words = text.split()
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    chunks: List[str] = []
    start = 0
    n = len(words)
    while start < n:
        end = min(start + chunk_size, n)
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end == n:
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks


def read_text_files(source_dir: str, pattern: str = "**/*.txt") -> Iterable[Dict[str, str]]:
    """Yield dicts with `path` and `text` for each text file under `source_dir`.
    Uses glob with recursive search.
    """
    base = os.path.abspath(source_dir)
    file_paths = glob.glob(os.path.join(base, pattern), recursive=True)
    for p in file_paths:
        try:
            with open(p, "r", encoding="utf-8") as f:
                text = f.read()
        except Exception:
            # skip unreadable files
            logging.exception("Failed to read file: %s", p)
            continue
        yield {"path": p, "text": text}


def batch_iterable(items: List, batch_size: int):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def main(argv: List[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Ingest text files into Pinecone")
    parser.add_argument("--source", required=True, help="Directory containing text files")
    parser.add_argument("--index", required=False, help="Pinecone index name (env PINECONE_INDEX if omitted)")
    parser.add_argument("--chunk-size", type=int, default=500)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for embeddings/upsert")
    parser.add_argument("--model", default="all-MiniLM-L6-v2", help="SentenceTransformers model name")
    args = parser.parse_args(argv)

    load_dotenv()

    # Lazy imports to keep module import-time cheap
    from embeddings.encoder import EmbeddingEncoder

    try:
        from vector_db.pinecone_client import PineconeClient
    except Exception as e:
        raise RuntimeError("Pinecone client is required to run the ingest script: %s" % e)

    index_name = args.index or os.getenv("PINECONE_INDEX")
    if not index_name:
        raise RuntimeError("Index name must be provided via --index or PINECONE_INDEX env var")

    encoder = EmbeddingEncoder(model_name=args.model)
    pine = PineconeClient(index_name=index_name)

    # Read files, chunk, and prepare upsert vectors
    documents = list(read_text_files(args.source))
    if not documents:
        logging.info("No text files found in %s", args.source)
        return

    vectors_to_upsert = []
    for doc in documents:
        path = doc["path"]
        text = doc["text"]
        chunks = chunk_text(text, chunk_size=args.chunk_size, overlap=args.overlap)
        for i, chunk in enumerate(chunks):
            doc_id = f"{os.path.basename(path)}::chunk::{i}"
            metadata = {"path": path, "chunk_index": i, "text": chunk}
            vectors_to_upsert.append({"id": doc_id, "values": None, "metadata": metadata})

    # Generate embeddings in batches and upsert (we replace None values with actual vectors)
    total = len(vectors_to_upsert)
    logging.info("Preparing to upsert %d chunks (batch_size=%d)", total, args.batch_size)

    for batch in batch_iterable(vectors_to_upsert, args.batch_size):
        texts = [v["metadata"]["text"] for v in batch]
        embeddings = encoder.encode(texts)
        # attach embeddings to vector dicts
        for v, emb in zip(batch, embeddings):
            v["values"] = emb

        # Upsert into Pinecone
        try:
            pine.upsert(batch)
        except Exception:
            logging.exception("Failed to upsert batch")

    logging.info("Ingest completed: upserted %d vectors", total)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()

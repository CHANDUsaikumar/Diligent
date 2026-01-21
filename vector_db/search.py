"""Semantic search helper using embeddings + Pinecone.

Provides a small convenience function `semantic_search` that converts a query
into an embedding, queries Pinecone, and returns the matched text chunks.
"""
from typing import List, Optional

try:
    from embeddings.encoder import embed_text
    from vector_db.pinecone_client import PineconeClient
except Exception:
    # Allow the module to be imported even if dependencies aren't installed; raise
    # at call-time with a clearer error.
    embed_text = None  # type: ignore
    PineconeClient = None  # type: ignore


def semantic_search(query: str, top_k: int = 5, index_name: Optional[str] = None, model_name: str = "all-MiniLM-L6-v2") -> List[str]:
    """Return the top-k matched text chunks for `query` from Pinecone.

    Args:
        query: user query string
        top_k: number of similar documents to return
        index_name: optional Pinecone index name (if None uses PINECONE_INDEX env)
        model_name: sentence-transformers model name to use for embeddings

    Returns:
        A list of matched text chunks (metadata['text']) in rank order.

    Raises:
        RuntimeError: if required packages or environment are missing.
    """
    if embed_text is None or PineconeClient is None:
        raise RuntimeError("Required modules not available: ensure `embeddings` and `vector_db` packages are installed and importable")

    # Create embedding for the query
    try:
        q_vec = embed_text(query, model_name=model_name)
    except Exception as e:
        raise RuntimeError(f"Failed to embed query: {e}")

    # Query Pinecone
    try:
        client = PineconeClient(index_name=index_name)
    except Exception as e:
        raise RuntimeError(f"Failed to initialize PineconeClient: {e}")

    try:
        matches = client.query(q_vec, top_k=top_k, include_metadata=True)
    except Exception as e:
        raise RuntimeError(f"Pinecone query failed: {e}")

    # Extract text chunks from metadata
    texts: List[str] = []
    for m in matches:
        md = m.get("metadata", {})
        text = md.get("text") if isinstance(md, dict) else None
        if text:
            texts.append(text)

    return texts

import os
from typing import List, Dict, Any, Optional

"""Pinecone client wrapper.

This module initializes the Pinecone client from environment variables and
creates (or connects to) an index for storing text embeddings.

Environment variables used:
- PINECONE_API_KEY
- PINECONE_ENVIRONMENT
- PINECONE_INDEX (optional if passed to the constructor)

Note: this is a small scaffold — you can extend the class with more helpers
such as delete_index, fetch, and async variants as needed.
"""

try:
    import pinecone
except Exception:  # pragma: no cover - import-time guard
    pinecone = None


class PineconeClient:
    def __init__(
        self,
        index_name: Optional[str] = None,
        dimension: int = 384,
        metric: str = "cosine",
        pod_type: Optional[str] = None,
    ):
        """Initialize Pinecone and ensure the index exists.

        Args:
            index_name: name of the Pinecone index. If None, will read PINECONE_INDEX.
            dimension: vector dimensionality (default 384 for common sentence-transformers models).
            metric: similarity metric to use for the index (cosine, euclidean, dotproduct).
            pod_type: optional pod type for index creation (e.g., "p1"), pass None to omit.
        """
        if pinecone is None:
            raise RuntimeError("pinecone package not available. Install `pinecone-client` to use this class.")

        api_key = os.getenv("PINECONE_API_KEY")
        environment = os.getenv("PINECONE_ENVIRONMENT")

        if not api_key or not environment:
            raise RuntimeError(
                "PINECONE_API_KEY and PINECONE_ENVIRONMENT must be set in the environment"
            )

        pinecone.init(api_key=api_key, environment=environment)

        # Determine index name
        if index_name is None:
            index_name = os.getenv("PINECONE_INDEX")

        if not index_name:
            raise RuntimeError("PINECONE_INDEX must be provided or set in the environment")

        self.index_name = index_name
        self.dimension = dimension
        self.metric = metric

        # Create the index if it doesn't exist
        existing = pinecone.list_indexes()
        if self.index_name not in existing:
            create_kwargs: Dict[str, Any] = {"name": self.index_name, "dimension": self.dimension, "metric": self.metric}
            if pod_type:
                create_kwargs["pod_type"] = pod_type
            pinecone.create_index(**create_kwargs)

        # Connect to the index
        self.index = pinecone.Index(self.index_name)

    def upsert(self, vectors: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Upsert vectors to the index.

        Vectors should be a list of dicts with keys: id, values (list[float]), metadata (dict).
        Example: {"id": "vec1", "values": [...], "metadata": {"text": "..."}}
        """
        return self.index.upsert(vectors=vectors)

    def query(self, vector: List[float], top_k: int = 5, include_metadata: bool = True) -> List[Dict[str, Any]]:
        resp = self.index.query(vector=vector, top_k=top_k, include_metadata=include_metadata)
        matches = resp.get("matches", [])
        return [{"id": m["id"], "score": m.get("score"), "metadata": m.get("metadata", {})} for m in matches]


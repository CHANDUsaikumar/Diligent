# Personal AI Assistant (FastAPI + Pinecone + Local LLM)

This repository is a minimal scaffold for a personal AI assistant using FastAPI, Pinecone, sentence-transformers and a local LLM (Transformers or llama-cpp).

Structure created:

- `backend/` - FastAPI app and endpoints
- `embeddings/` - embedding encoder wrapper (SentenceTransformers)
- `vector_db/` - Pinecone client wrapper
- `llm/` - local LLM wrapper (Transformers / llama-cpp)
- `ui/` - minimal static UI to test endpoints

Quick start

1. Create a virtual environment and activate it (macOS zsh):

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

2. Create a `.env` file (in project root) and add your Pinecone API key and environment, for example:

```
PINECONE_API_KEY=your_key
PINECONE_ENVIRONMENT=us-west1-gcp
PINECONE_INDEX=your_index_name
```

3. Run the backend (from project root):

```bash
uvicorn backend.main:app --reload
```

Notes
- The scaffold provides minimal implementations and placeholders. Replace models, endpoints, and API keys with your production-ready code.
- If you plan to use `llama-cpp-python`, install the package and provide a local model file; instructions are left to the implementer.

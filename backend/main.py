from typing import List, Optional
import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from vector_db.search import semantic_search
from llm.prompt_builder import build_prompt
from llm.ollama_client import generate_with_ollama


app = FastAPI(title="Personal AI Assistant")

# Allow local development from any origin (adjust in production)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

logger = logging.getLogger("backend")


class ChatRequest(BaseModel):
    query: str
    history: Optional[List[str]] = None


class ChatResponse(BaseModel):
    answer: str
    source_documents: Optional[List[str]] = None


@app.get("/health")
async def health():
    """Simple health check"""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """Handle a user query using RAG: search -> build prompt -> local LLM -> return answer.

    This endpoint is resilient: if Pinecone or the LLM are not available it will
    return a helpful message and any retrieved context.
    """
    # 1) Retrieve relevant documents from Pinecone
    source_texts: List[str] = []
    try:
        source_texts = semantic_search(req.query, top_k=3)
    except Exception as e:
        logger.warning("semantic_search failed: %s", e)

    # 2) Construct a RAG prompt
    prompt = build_prompt(source_texts, req.query)

    # 3) Send prompt to local LLM (Ollama)
    try:
        answer = generate_with_ollama(prompt)
    except Exception as e:
        logger.exception("LLM generation failed: %s", e)
        # Fallback behaviour: if we have context, return a safe excerpt; otherwise return an error message
        if source_texts:
            snippet = source_texts[0][:1000]
            answer = (
                "Could not reach local LLM; returning a context snippet instead:\n\n" + snippet
            )
        else:
            answer = f"Failed to generate answer: {e}"

    # 4) Return the final response
    return ChatResponse(answer=answer, source_documents=source_texts)

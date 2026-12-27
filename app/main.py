from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services.rag_service import generate_support_answer
from app.services.vector_store import build_vector_store, get_chroma_collection

app = FastAPI(title="FinBase Customer Support Assistant API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_INDEX = Path(__file__).resolve().parents[1] / "frontend" / "index.html"

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=6)

class CitationItem(BaseModel):
    doc_id: str
    source: str
    page: int
    chunk_id: str
    similarity: float

class ChatResponse(BaseModel):
    query: str
    answer: str
    grounded: bool
    citations: list[CitationItem]

@app.get("/", include_in_schema=False)
def serve_ui():
    if not FRONTEND_INDEX.exists():
        return {"error": f"index.html not found at {FRONTEND_INDEX}"}
    return FileResponse(FRONTEND_INDEX)

@app.get("/health")
def health_check():
    collection = get_chroma_collection()
    return {"status": "healthy", "indexed_chunks": collection.count()}

@app.post("/reindex")
def reindex_documents():
    count = build_vector_store(reset=True)
    return {"status": "reindexed", "chunks_indexed": count}

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(payload: ChatRequest):
    try:
        result = generate_support_answer(query=payload.query, top_k=payload.top_k)
        return ChatResponse(
            query=payload.query,
            answer=result["answer"],
            grounded=result["grounded"],
            citations=result["citations"],
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


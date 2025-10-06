from __future__ import annotations

from typing import List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, HttpUrl

from .searcher import Searcher
from .synthesizer import Synthesizer, Document
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
import pathlib

class SummarizeRequest(BaseModel):
    urls: List[HttpUrl]
    max_sentences: Optional[int] = 6
    use_deepseek: Optional[bool] = False


class SummarizeResponse(BaseModel):
    summary: str
    sources: List[str]

FRONTEND_DIR = pathlib.Path(__file__).parent / "frontend"

app = FastAPI(title="Multi-Agent Summarizer API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

@app.get("/")
def root():
    index_path = FRONTEND_DIR / "index.html"
    if not index_path.exists():
        return {"message": "frontend not found. open /static/ or place index.html"}
    return FileResponse(str(index_path))

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/summarize", response_model=SummarizeResponse)
def summarize(payload: SummarizeRequest) -> SummarizeResponse:
    if not payload.urls:
        raise HTTPException(status_code=400, detail="urls must not be empty")

    searcher = Searcher()
    pages = searcher.fetch_many([str(u) for u in payload.urls])
    if not pages:
        return SummarizeResponse(summary="(no content)", sources=[])

    docs = [Document(title=p.title, url=p.url, text=p.text) for p in pages]
    synthesizer = Synthesizer(
        max_sentences=payload.max_sentences or 6, 
        use_deepseek=payload.use_deepseek or False
    )
    summary = synthesizer.summarize_documents(docs)
    return SummarizeResponse(summary=summary or "(no content)", sources=[p.url for p in pages])


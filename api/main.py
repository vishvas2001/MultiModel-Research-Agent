import json
import logging
from pathlib import PureWindowsPath
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, StringConstraints

from app.graph.builder import build_graph
from app.rag.ingest import InvalidPDF
from app.rag.retriever import get_vectorstore

app = FastAPI(title="Private-Pulse Research Agent")
graph = build_graph()
MAX_UPLOAD = 20 * 1024 * 1024

logger = logging.getLogger(__name__)


class QueryRequest(BaseModel):
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


def event(kind, **payload):
    return "data: " + json.dumps({"type": kind, **payload}) + "\n\n"


async def graph_event_generator(query):
    try:
        async for update in graph.astream({"query": query}, stream_mode="updates"):
            for node, data in update.items():
                yield event("log", content=node)
                if node == "responder":
                    yield event(
                        "token", content=data["answer"], citations=data["citations"]
                    )
        yield event("done")
    except Exception:
        logger.exception("Research request failed")
        yield event("error", content="Research provider failed. Check the server logs.")


@app.post("/api/chat/stream")
async def chat_stream(request: QueryRequest):
    return StreamingResponse(
        graph_event_generator(request.query), media_type="text/event-stream"
    )


@app.post("/api/upload")
def upload_document(file: Annotated[UploadFile, File()]):
    name = PureWindowsPath(file.filename or "").name
    if name != file.filename or ":" in name or not name.lower().endswith(".pdf"):
        raise HTTPException(422, "Choose a PDF file.")
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "PDF exceeds 20 MiB.")
    try:
        added = get_vectorstore().upload(name, data)
    except InvalidPDF as exc:
        raise HTTPException(422, str(exc)) from exc
    except Exception as exc:
        logger.exception("Indexing failed")
        raise HTTPException(
            503, "Index unavailable. Check storage and embedding provider."
        ) from exc
    return {"status": "indexed" if added else "already_indexed", "chunks_added": added}

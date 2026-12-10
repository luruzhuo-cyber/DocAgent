"""本地 FastAPI 服务；SSE 在工作线程迭代，工具事件即时发送。"""

import json
import re
import threading
import uuid
from pathlib import Path
from typing import Literal
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from pydantic import BaseModel, Field
from docagent.documents import LIMIT, parse_document
from docagent.config import load_settings
from docagent.retrieval import Retriever
from docagent.engine import Engine

app = FastAPI(title="DocAgent", version="1.0.0")
_engine = None
_library_lock = threading.RLock()


def get_engine():
    global _engine
    with _library_lock:
        if _engine is None:
            settings = load_settings()
            _engine = Engine(settings, Retriever(settings, include_samples=False))
            _engine.library_changed = invalidate_papers
        return _engine


def library_dir():
    return Path(load_settings().corpus_dir) / "uploads"


def invalidate_papers():
    with _library_lock:
        invalidate_library()


def collection_root():
    return Path(load_settings().corpus_dir)


def collection_state():
    path = collection_root() / ".library.json"
    return json.loads(path.read_text(encoding="utf8")) if path.exists() else {}


def save_collection(state):
    from docagent.papers import atomic_write

    root = collection_root()
    root.mkdir(parents=True, exist_ok=True)
    atomic_write(
        root / ".library.json", json.dumps(state, ensure_ascii=False).encode("utf8")
    )


def collection(kind, state):
    return state.setdefault(kind, {"groups": [], "items": {}})


def item_path(kind, item_id):
    if kind == "papers" and re.fullmatch(r"paper-[a-f0-9]{20}", item_id):
        path = collection_root() / "papers" / (item_id + ".json")
    elif kind == "documents" and re.fullmatch(r"[a-f0-9]{32}_[^/\\]+\.md", item_id):
        path = library_dir() / item_id
    else:
        raise HTTPException(404, "找不到资料")
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "找不到资料")
    return path


class GroupEdit(BaseModel):
    name: str = Field(min_length=1, max_length=60)


class ItemEdit(BaseModel):
    group: str = Field(default="", max_length=60)
    note: str = Field(default="", max_length=4000)


@app.get("/library/groups")
def groups():
    state = collection_state()
    return {kind: collection(kind, state)["groups"] for kind in ("papers", "documents")}


@app.post("/library/{kind}/groups")
def add_group(kind: Literal["papers", "documents"], req: GroupEdit):
    name = req.name.strip()
    if not name:
        raise HTTPException(422, "请输入分组名称")
    with _library_lock:
        state = collection_state()
        names = collection(kind, state)["groups"]
        if name not in names:
            names.append(name)
            save_collection(state)
    return {"name": name}


@app.delete("/library/{kind}/groups")
def delete_group(kind: Literal["papers", "documents"], name: str):
    with _library_lock:
        state = collection_state()
        current = collection(kind, state)
        if name not in current["groups"]:
            raise HTTPException(404, "找不到分组")
        current["groups"].remove(name)
        for item in current["items"].values():
            if item.get("group") == name:
                item["group"] = ""
        save_collection(state)
    return {"status": "deleted"}


@app.get("/library/{kind}/items/{item_id}")
def library_detail(kind: Literal["papers", "documents"], item_id: str):
    with _library_lock:
        path = item_path(kind, item_id)
        meta = collection(kind, collection_state())["items"].get(item_id, {})
        if kind == "documents":
            return {
                "name": item_id[33:-3],
                "preview": path.read_text(encoding="utf8")[:6000],
                **meta,
            }
        paper = json.loads(path.read_text(encoding="utf8"))
        md = path.with_suffix(".md")
        return {
            **paper,
            "name": paper["title"],
            "preview": (
                md.read_text(encoding="utf8")[:6000]
                if md.exists()
                else paper["abstract"]
            ),
            **meta,
        }


def pdf_path(kind, item_id):
    path = item_path(kind, item_id).with_suffix(".pdf")
    if not path.is_file() or path.is_symlink():
        raise HTTPException(404, "没有已保存的 PDF")
    return path


@app.get("/library/papers/{item_id}/pdf")
def paper_pdf(item_id: str):
    return FileResponse(pdf_path("papers", item_id), media_type="application/pdf")


@app.get("/library/{kind}/{item_id}/pages")
def pdf_pages(kind: Literal["papers", "documents"], item_id: str):
    import pymupdf

    with pymupdf.open(pdf_path(kind, item_id)) as pdf:
        return {"pages": len(pdf)}


@app.get("/library/{kind}/{item_id}/pages/{page}")
def pdf_page(kind: Literal["papers", "documents"], item_id: str, page: int):
    import pymupdf

    with pymupdf.open(pdf_path(kind, item_id)) as pdf:
        if not 1 <= page <= len(pdf):
            raise HTTPException(404, "找不到该页")
        pixmap = pdf[page - 1].get_pixmap(
            matrix=pymupdf.Matrix(1.65, 1.65), alpha=False
        )
        return Response(pixmap.tobytes("png"), media_type="image/png")


@app.get("/library/{kind}/{item_id}/pages/{page}/text")
def pdf_page_text(kind: Literal["papers", "documents"], item_id: str, page: int):
    import pymupdf

    with pymupdf.open(pdf_path(kind, item_id)) as pdf:
        if not 1 <= page <= len(pdf):
            raise HTTPException(404, "找不到该页")
        current = pdf[page - 1]
        width, height = current.rect.width, current.rect.height
        words = []
        for x0, y0, x1, y1, text, *_ in current.get_text("words"):
            box = pymupdf.Rect(x0, y0, x1, y1) * current.rotation_matrix
            words.append(
                {
                    "text": text,
                    "x": box.x0 / width,
                    "y": box.y0 / height,
                    "w": box.width / width,
                    "h": box.height / height,
                }
            )
        return {"words": words, "rotation": current.rotation}


@app.put("/library/{kind}/items/{item_id}")
def edit_item(kind: Literal["papers", "documents"], item_id: str, req: ItemEdit):
    with _library_lock:
        item_path(kind, item_id)
        state = collection_state()
        current = collection(kind, state)
        if req.group and req.group not in current["groups"]:
            raise HTTPException(422, "找不到目标分组")
        current["items"][item_id] = {"group": req.group, "note": req.note}
        save_collection(state)
    return {"status": "saved"}


@app.delete("/library/papers/{item_id}")
def delete_paper(item_id: str):
    from docagent.papers import IMPORT_LOCK

    with IMPORT_LOCK, _library_lock:
        path = item_path("papers", item_id)
        for suffix in (".md", ".pdf", ".json"):
            path.with_suffix(suffix).unlink(missing_ok=True)
        forget_item("papers", item_id)
        invalidate_library()
    return {"status": "deleted"}


def forget_item(kind, item_id):
    state = collection_state()
    if collection(kind, state)["items"].pop(item_id, None) is not None:
        save_collection(state)


@app.get("/papers")
def papers():
    folder = Path(load_settings().corpus_dir) / "papers"
    meta = collection("papers", collection_state())["items"]
    return {
        "papers": [
            {**json.loads(p.read_text(encoding="utf8")), **meta.get(p.stem, {})}
            for p in sorted(folder.glob("paper-*.json"))
        ]
    }


@app.get("/documents")
def documents():
    engine = get_engine()
    meta = collection("documents", collection_state())["items"]
    return {
        "documents": [
            {**d, **meta.get(d["id"], {})}
            for d in engine.retriever.list_documents()
            if d["uploaded"]
        ]
    }


@app.put("/documents/upload")
async def upload(request: Request, filename: str):
    from starlette.concurrency import run_in_threadpool

    name = Path(filename.replace(chr(92), "/")).name
    if not name or len(name) > 140:
        raise HTTPException(400, "文件名无效")
    data = bytearray()
    async for piece in request.stream():
        if len(data) + len(piece) > LIMIT:
            raise HTTPException(413, "文件超过 20 MB")
        data.extend(piece)
    try:
        text = await run_in_threadpool(parse_document, name, bytes(data))
    except ImportError:
        raise HTTPException(503, "请安装 requirements.txt 中的文档解析依赖")
    except Exception as exc:
        detail = str(exc) if type(exc) is ValueError else "解析失败，请检查文件格式"
        raise HTTPException(422, detail)
    with _library_lock:
        folder = library_dir()
        folder.mkdir(parents=True, exist_ok=True)
        safe_name = "".join(c if c.isalnum() or c in " .-_" else "_" for c in name)
        path = folder / (uuid.uuid4().hex + "_" + safe_name + ".md")
        path.write_text(text, encoding="utf-8")
        if Path(name).suffix.lower() == ".pdf":
            path.with_suffix(".pdf").write_bytes(data)
        invalidate_library()
    return {"id": path.name, "name": name, "status": "ready", "preview": text[:1200]}


def invalidate_library():
    global _engine
    _engine = None


@app.delete("/documents/{document_id}")
def delete_document(document_id: str):
    import re

    if not re.fullmatch(r"[a-f0-9]{32}_[^/\\]+\.md", document_id):
        raise HTTPException(404, "找不到可删除的上传文档")
    with _library_lock:
        path = library_dir() / document_id
        if not path.is_file() or path.is_symlink():
            raise HTTPException(404, "找不到文档")
        path.unlink()
        path.with_suffix(".pdf").unlink(missing_ok=True)
        forget_item("documents", document_id)
        invalidate_library()
    return {"status": "deleted"}


class ChatRequest(BaseModel):
    mode: Literal["documents", "general", "auto"] = "documents"
    message: str = Field(min_length=1, max_length=6000)
    session_id: str = Field(
        default="local", min_length=1, max_length=80, pattern=r"^[A-Za-z0-9_-]+$"
    )


@app.get("/", response_class=HTMLResponse)
def home():
    return (
        Path(__file__)
        .with_name("static")
        .joinpath("index.html")
        .read_text(encoding="utf-8")
    )


@app.get("/sessions")
def sessions():
    with get_engine().memory.connect() as db:
        rows = db.execute("""SELECT m.session, COUNT(*),
            (SELECT SUBSTR(u.content,1,48) FROM messages u
             WHERE u.session=m.session AND u.role='user' ORDER BY u.id LIMIT 1)
            FROM messages m GROUP BY m.session ORDER BY MAX(m.id) DESC""").fetchall()
    return {
        "sessions": [
            {"id": key, "messages": count, "title": title} for key, count, title in rows
        ]
    }


@app.get("/sessions/{session_id}")
def session_history(session_id: str):
    memory = get_engine().memory
    with memory.connect() as db:
        traces = db.execute(
            "SELECT payload FROM turn_traces WHERE session=? ORDER BY id", (session_id,)
        ).fetchall()
    return {
        "messages": memory.history(session_id),
        "traces": [json.loads(row[0]) for row in traces],
    }


@app.get("/health")
def health():
    engine = get_engine()
    return {
        "status": "ok",
        "chunks": len(engine.retriever.chunks),
        "llm_configured": bool(engine.settings.llm_api_key),
        "retrieval_mode": engine.retriever.mode,
        "max_steps": engine.settings.max_steps,
    }


@app.post("/chat")
def chat(req: ChatRequest):
    result = get_engine().run(
        req.message,
        req.session_id,
        **({"mode": req.mode} if req.mode != "documents" else {})
    )
    if result["guard"] == "service-error":
        raise HTTPException(status_code=503, detail=result)
    return result


@app.post("/chat/stream")
def stream(req: ChatRequest):
    def generate():
        for event in get_engine().events(
            req.message,
            req.session_id,
            **({"mode": req.mode} if req.mode != "documents" else {})
        ):
            yield "event: " + event["event"] + "\ndata: " + json.dumps(
                event["data"], ensure_ascii=False
            ) + "\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )

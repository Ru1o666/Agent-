from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

try:
    from cil.assistant import CILAssistant
except ImportError:
    from assistant import CILAssistant

BASE_DIR = Path(__file__).resolve().parent
WEB_DIR = BASE_DIR / "web"
OUTPUT_DIR = BASE_DIR / "outputs"
KNOWLEDGE_DIR = BASE_DIR / "knowledge"
OUTPUT_DIR.mkdir(exist_ok=True)
load_dotenv(BASE_DIR.parent / ".env")

app = FastAPI(title="CIL Web UI", version="1.0.0")
app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")
app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


class ChatRequest(BaseModel):
    message: str
    session_id: str = "default"


@lru_cache(maxsize=1)
def get_assistant() -> CILAssistant:
    return CILAssistant(knowledge_dir=KNOWLEDGE_DIR)


def _extract_latest_plot_url(answer: str) -> str | None:
    marker = "结果图已保存到: "
    if marker not in answer:
        return None

    plot_path = answer.split(marker, 1)[1].strip().splitlines()[0]
    try:
        file_path = Path(plot_path)
        if file_path.exists() and OUTPUT_DIR in file_path.parents:
            return f"/outputs/{file_path.name}"
    except OSError:
        return None
    return None


@app.get("/")
def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/health")
def health() -> dict[str, str]:
    if os.getenv("OPENAI_API_KEY"):
        return {"status": "ok"}
    return {"status": "missing_openai_api_key"}


@app.post("/api/chat")
def chat(request: ChatRequest) -> dict[str, str | None]:
    message = request.message.strip()
    if not message:
        raise HTTPException(status_code=400, detail="消息不能为空。")

    try:
        assistant = get_assistant()
        answer = assistant.ask(message, session_id=request.session_id)
    except Exception as exc:
        answer = f"处理失败：{exc}"

    return {
        "answer": answer,
        "plotUrl": _extract_latest_plot_url(answer),
    }


@app.post("/api/chat/clear")
def clear_chat(request: ChatRequest) -> dict[str, str]:
    assistant = get_assistant()
    assistant.clear_history(session_id=request.session_id)
    return {"message": "当前会话记忆已清空。"}
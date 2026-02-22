"""Точка входа backend-приложения SmartDev Workspace (FastAPI)."""

from __future__ import annotations

from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.services.llm_service import generate_response

app: FastAPI = FastAPI()

# Настройка CORS для доступа с фронтенда (Next.js или других клиентов).
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # при необходимости сузить до конкретных доменов
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    """Модель запроса для эндпоинта /api/chat."""

    message: str


@app.get("/health")
async def health() -> dict[str, str]:
    """Проверка доступности сервиса.

    Returns:
        dict[str, str]: Статус сервиса.
    """

    return {"status": "ok"}


@app.post("/api/chat")
async def chat(request: ChatRequest) -> dict[str, Any]:
    """Обработать чат-запрос и получить ответ от LLM через Ollama.

    Args:
        request: Объект с текстом сообщения от пользователя.

    Returns:
        dict[str, Any]: JSON с ответом модели в поле ``response``.

    Raises:
        HTTPException: В случае ошибок при обращении к LLM-сервису.
    """

    try:
        response_text: str = await generate_response(request.message)
    except RuntimeError as exc:
        # Преобразуем ошибку сервиса в HTTP-ошибку для клиента.
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return {"response": response_text}


if __name__ == "__main__":
    """Локальный запуск приложения через Uvicorn."""

    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000)

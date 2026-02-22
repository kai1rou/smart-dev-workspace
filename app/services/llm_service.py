# app/services/llm_service.py
"""Сервис для работы с LLM через Hugging Face Inference API."""

from __future__ import annotations

import os
from typing import Any

import httpx
from dotenv import load_dotenv

load_dotenv()

# Конфигурация Hugging Face Inference API
HF_TOKEN: str | None = os.getenv("HF_TOKEN")
HF_MODEL: str = "mistralai/Mistral-7B-Instruct-v0.3"
HF_BASE_URL: str = "https://api-inference.huggingface.co"
HF_ENDPOINT: str = f"{HF_BASE_URL}/models/{HF_MODEL}"

# Таймауты (секунды)
REQUEST_TIMEOUT: float = 60.0
CONNECT_TIMEOUT: float = 10.0


def _mock_response(prompt: str) -> str:
    """Вернуть mock-ответ, когда HF_TOKEN не задан.

    Args:
        prompt: Исходный запрос пользователя.

    Returns:
        Строка с демонстрационным ответом.
    """
    suffix: str = "…" if len(prompt) > 80 else ""
    return f"🧪 Mock-режим (HF_TOKEN не задан). Ваш запрос: «{prompt[:80]}{suffix}»"


def _parse_hf_response(data: Any) -> str:
    """Извлечь текст ответа из JSON-ответа Hugging Face Inference API.

    Поддерживаются форматы: список с объектами generated_text или один объект.

    Args:
        data: Десериализованный JSON-ответ API.

    Returns:
        Извлечённая строка ответа модели.
    """
    if isinstance(data, list) and len(data) > 0:
        first: Any = data[0]
        if isinstance(first, dict) and "generated_text" in first:
            return str(first["generated_text"]).strip()
        if isinstance(first, str):
            return str(first).strip()
    if isinstance(data, dict) and "generated_text" in data:
        return str(data["generated_text"]).strip()
    if isinstance(data, str):
        return data.strip()
    return "Пустой ответ от модели"


async def generate_response(prompt: str) -> str:
    """
    Получить ответ от модели Mistral-7B через Hugging Face Inference API.

    Если переменная окружения HF_TOKEN не задана, возвращается mock-ответ.

    Args:
        prompt: Текст запроса пользователя.

    Returns:
        Ответ модели в виде строки.

    Raises:
        RuntimeError: При 401 (неверный токен), 503 (модель загружается)
            или других ошибках запроса/парсинга.
    """
    if not HF_TOKEN or not HF_TOKEN.strip():
        return _mock_response(prompt)

    payload: dict[str, Any] = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": 512},
    }
    headers: dict[str, str] = {
        "Authorization": f"Bearer {HF_TOKEN.strip()}",
        "Content-Type": "application/json",
    }
    timeout: httpx.Timeout = httpx.Timeout(REQUEST_TIMEOUT, connect=CONNECT_TIMEOUT)

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response: httpx.Response = await client.post(
                HF_ENDPOINT,
                json=payload,
                headers=headers,
            )
    except httpx.TimeoutException as exc:
        raise RuntimeError("Превышено время ожидания ответа от Hugging Face API.") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Ошибка при запросе к Hugging Face API: {exc!s}") from exc

    if response.status_code == 401:
        raise RuntimeError(
            "Неверный или отсутствующий HF_TOKEN. Проверьте переменную окружения HF_TOKEN."
        )
    if response.status_code == 503:
        raise RuntimeError(
            "Модель ещё загружается на стороне Hugging Face. Повторите запрос через минуту."
        )
    response.raise_for_status()

    try:
        data: Any = response.json()
    except ValueError as exc:
        raise RuntimeError("Не удалось распарсить JSON-ответ от Hugging Face API.") from exc

    return _parse_hf_response(data)

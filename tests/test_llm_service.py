"""Tests for the LLM service layer.

The Groq client is replaced by a mock, so no real (paid or rate-limited) API
request is ever made. We check the happy path and that every kind of Groq
error becomes a clear LLMError with the right HTTP status.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import groq
import httpx
import pytest

from app import llm_service
from app.llm_service import LLMError

MESSAGES = [{"role": "user", "content": "Hello"}]
FAKE_REQUEST = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")


def status_error(error_class, status_code, message="error"):
    """Build a Groq HTTP error the same way the real client does."""
    response = httpx.Response(status_code, request=FAKE_REQUEST)
    return error_class(message, response=response, body=None)


def fake_response(text):
    """Mimic the shape of a Groq chat completion response."""
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


@pytest.fixture
def mock_client(monkeypatch):
    """Configure a fake key and replace the Groq client with a mock."""
    monkeypatch.setattr(llm_service, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm_service, "LLM_PROVIDER", "groq")
    client = MagicMock()
    monkeypatch.setattr(llm_service, "_get_groq_client", lambda: client)
    return client


def test_generate_returns_answer_text(mock_client):
    mock_client.chat.completions.create.return_value = fake_response("  The answer.  ")

    assert llm_service.generate(MESSAGES) == "The answer."
    # The configured model and our messages were sent.
    call = mock_client.chat.completions.create.call_args
    assert call.kwargs["messages"] == MESSAGES
    assert call.kwargs["model"] == llm_service.LLM_MODEL


def test_missing_api_key(monkeypatch):
    monkeypatch.setattr(llm_service, "LLM_API_KEY", "")
    with pytest.raises(LLMError) as info:
        llm_service.generate(MESSAGES)
    assert info.value.status_code == 503
    assert "not configured" in info.value.message


def test_unsupported_provider(monkeypatch):
    monkeypatch.setattr(llm_service, "LLM_API_KEY", "test-key")
    monkeypatch.setattr(llm_service, "LLM_PROVIDER", "gemini")
    with pytest.raises(LLMError) as info:
        llm_service.generate(MESSAGES)
    assert info.value.status_code == 503
    assert "not supported yet" in info.value.message


@pytest.mark.parametrize(
    "error, expected_status, expected_text",
    [
        (groq.APITimeoutError(request=FAKE_REQUEST), 504, "too long"),
        (groq.APIConnectionError(request=FAKE_REQUEST), 502, "Cannot reach"),
        (status_error(groq.RateLimitError, 429), 429, "Too many requests"),
        (status_error(groq.AuthenticationError, 401), 502, "API key"),
        (status_error(groq.NotFoundError, 404), 502, "not available"),
        (status_error(groq.BadRequestError, 400, "The model has been decommissioned"), 502, "not available"),
        (status_error(groq.BadRequestError, 400, "Invalid request"), 502, "rejected the request"),
        (status_error(groq.InternalServerError, 500), 502, "returned an error"),
    ],
)
def test_groq_errors_become_clear_llm_errors(mock_client, error, expected_status, expected_text):
    mock_client.chat.completions.create.side_effect = error

    with pytest.raises(LLMError) as info:
        llm_service.generate(MESSAGES)

    assert info.value.status_code == expected_status
    assert expected_text in info.value.message


def test_empty_answer_is_an_error(mock_client):
    mock_client.chat.completions.create.return_value = fake_response("")
    with pytest.raises(LLMError, match="empty answer"):
        llm_service.generate(MESSAGES)

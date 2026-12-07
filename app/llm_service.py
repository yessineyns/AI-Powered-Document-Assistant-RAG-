"""LLM service layer: the only file that talks to an LLM provider.

The rest of the application calls `generate(messages)` and never imports a
provider library. The RAG pipeline therefore does not care which company
answers the question.

`messages` uses the standard chat format shared by Groq, OpenRouter and
Gemini's OpenAI-compatible endpoint:
    [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}]

To add a provider later (e.g. Gemini or OpenRouter):
1. write a `_generate_with_<provider>(messages)` function below,
2. add one `if` branch in `generate()`,
3. change LLM_PROVIDER / LLM_API_KEY / LLM_MODEL in `.env`.
Nothing in chunking, embeddings, retrieval or prompts has to change.
"""

import logging
from functools import lru_cache

import groq

from app.config import LLM_API_KEY, LLM_MODEL, LLM_PROVIDER, LLM_TIMEOUT_SECONDS

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS = ("groq",)


class LLMError(Exception):
    """An LLM failure with a message that is safe to show to the user.

    `status_code` is the HTTP status the API should return (see app/main.py).
    The real technical details are written to the server log instead.
    """

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def generate(messages: list[dict]) -> str:
    """Send chat messages to the configured LLM and return its answer text."""
    if not LLM_API_KEY:
        raise LLMError("The LLM API key is not configured on the server.", status_code=503)

    if LLM_PROVIDER == "groq":
        return _generate_with_groq(messages)

    raise LLMError(
        f"LLM provider '{LLM_PROVIDER}' is not supported yet. "
        f"Supported: {', '.join(SUPPORTED_PROVIDERS)}.",
        status_code=503,
    )


# --- Groq -----------------------------------------------------------------

@lru_cache(maxsize=1)
def _get_groq_client() -> groq.Groq:
    """Create the Groq client once.

    `max_retries=2`: the client automatically retries short failures
    (rate limits, temporary server errors) twice, waiting a little in between.
    """
    return groq.Groq(api_key=LLM_API_KEY, timeout=LLM_TIMEOUT_SECONDS, max_retries=2)


def _generate_with_groq(messages: list[dict]) -> str:
    """Call Groq's chat completion API and translate its errors into LLMError."""
    try:
        response = _get_groq_client().chat.completions.create(
            model=LLM_MODEL,
            messages=messages,
            temperature=0.2,  # low temperature = more factual, less creative answers
        )
    # The order matters: APITimeoutError is a subclass of APIConnectionError.
    except groq.APITimeoutError as error:
        logger.warning("Groq timeout: %s", error)
        raise LLMError("The AI service took too long to answer. Please try again.", 504) from error
    except groq.APIConnectionError as error:
        logger.warning("Groq connection error: %s", error)
        raise LLMError("Cannot reach the AI service. Check the internet connection.", 502) from error
    except groq.RateLimitError as error:
        logger.warning("Groq rate limit: %s", error)
        raise LLMError("Too many requests right now. Please wait a minute and try again.", 429) from error
    except (groq.AuthenticationError, groq.PermissionDeniedError) as error:
        logger.error("Groq rejected the API key: %s", error)
        raise LLMError("The AI service rejected the API key.", 502) from error
    except groq.NotFoundError as error:
        logger.error("Groq model not found: %s", error)
        raise LLMError(f"The model '{LLM_MODEL}' is not available. Check LLM_MODEL in .env.", 502) from error
    except groq.BadRequestError as error:
        logger.error("Groq bad request: %s", error)
        if "model" in str(error).lower():
            raise LLMError(
                f"The model '{LLM_MODEL}' is not available. Check LLM_MODEL in .env.", 502
            ) from error
        raise LLMError("The AI service rejected the request.", 502) from error
    except groq.APIError as error:  # any other Groq error, e.g. a server error
        logger.error("Groq API error: %s", error)
        raise LLMError("The AI service returned an error. Please try again later.", 502) from error

    answer = response.choices[0].message.content
    if not answer:
        raise LLMError("The AI service returned an empty answer.", 502)
    return answer.strip()

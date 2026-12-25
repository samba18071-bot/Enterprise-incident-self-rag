"""LLM provider factory (Groq + OpenAI) with reliable structured-output helper.

Important model differences handled here:
  - Groq `openai/gpt-oss-120b`: works reliably with `method="json_schema"` for Pydantic outputs
    (default `function_calling` can intermittently fail with `tool_use_failed`).
  - OpenAI `gpt-5-mini`: reasoning model that rejects custom `temperature` values.
"""

from typing import Any, Protocol, TypeVar

from langchain_core.messages import BaseMessage
from pydantic import BaseModel, SecretStr

from app.config import Settings

T = TypeVar("T", bound=BaseModel)


class StructuredRunnable(Protocol):
    async def ainvoke(self, input: Any, *args: Any, **kwargs: Any) -> Any: ...


class ChatModelProtocol(Protocol):
    """Minimal chat-model interface satisfied by ChatGroq, ChatOpenAI, and test fakes."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> StructuredRunnable: ...

    async def ainvoke(self, input: Any, *args: Any, **kwargs: Any) -> Any: ...


def build_chat_model(settings: Settings) -> ChatModelProtocol | None:
    """Instantiate the active chat model from `Settings`, or None if no key is configured."""
    provider = settings.active_llm_provider()
    if provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=settings.groq_chat_model,
            api_key=SecretStr(settings.groq_api_key),
            temperature=0,
            max_retries=5,
        )
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        # NOTE: Do NOT pass `temperature` for GPT-5 reasoning models (`gpt-5-mini`).
        return ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=SecretStr(settings.openai_api_key),
        )
    return None


async def invoke_structured(  # noqa: UP047 — PEP 695 type parameters require Python 3.12
    llm: ChatModelProtocol,
    schema: type[T],
    messages: list[BaseMessage],
    *,
    provider: str,
) -> T:
    """Invoke `llm` and return a validated Pydantic instance matching `schema`."""
    if provider == "groq":
        runnable = llm.with_structured_output(schema, method="json_schema")
    else:
        runnable = llm.with_structured_output(schema)
    result: Any = await runnable.ainvoke(messages)
    if isinstance(result, schema):
        return result
    return schema.model_validate(result)


def extract_text_content(response: Any) -> str:
    """Normalize string or block-list message content into plain text."""
    content = getattr(response, "content", response)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts).strip()
    return str(content).strip()

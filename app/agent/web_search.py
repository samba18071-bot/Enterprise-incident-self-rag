"""External web search fallback using Tavily (`langchain-tavily`)."""

from typing import Any, Protocol

from app.config import Settings


class WebSearchClient(Protocol):
    enabled: bool

    async def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]: ...


class DisabledWebSearch:
    """Safe no-op used when `TAVILY_API_KEY` is not configured."""

    enabled = False

    async def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        return []


class TavilyWebSearch:
    """Live Tavily search client returning normalized EvidenceDoc dicts."""

    enabled = True

    def __init__(self, api_key: str) -> None:
        from langchain_tavily import TavilySearch

        self._tool = TavilySearch(max_results=5, tavily_api_key=api_key)

    async def search(self, query: str, max_results: int = 5) -> list[dict[str, Any]]:
        raw = await self._tool.ainvoke({"query": query})
        items = raw.get("results", []) if isinstance(raw, dict) else raw
        if not isinstance(items, list):
            return []

        docs: list[dict[str, Any]] = []
        for item in items[:max_results]:
            if not isinstance(item, dict):
                continue
            url = str(item.get("url") or "web-result")
            title = str(item.get("title") or url)
            body = str(item.get("content") or "").strip()
            if not body:
                continue
            score = item.get("score")
            docs.append(
                {
                    "origin": "tavily",
                    "source": url,
                    "title": title,
                    "content": f"{title}\n{body}",
                    "score": round(float(score), 3) if isinstance(score, (int, float)) else None,
                }
            )
        return docs


def build_web_search_client(settings: Settings) -> WebSearchClient:
    if settings.active_web_search() == "tavily":
        return TavilyWebSearch(settings.tavily_api_key)
    return DisabledWebSearch()

"""Real async LangGraph node implementations for the Self-RAG workflow.

Every node is built through `create_nodes(...)` so runtime dependencies (Groq/OpenAI LLM,
Local SQLite / Pinecone vector store, Tavily web search) are cleanly injected and easy to
mock in unit tests.
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from app.agent import prompts
from app.agent.llm import ChatModelProtocol, extract_text_content, invoke_structured
from app.agent.schemas import (
    ContextualizedQuery,
    RelevanceGrade,
    RetrievalDecision,
    RewrittenQuery,
    SupportCheck,
    UsefulnessCheck,
)
from app.agent.state import IncidentAgentState
from app.agent.web_search import WebSearchClient
from app.config import Settings
from app.ingestion.vector_store import VectorStore

NodeFn = Callable[[IncidentAgentState], Awaitable[dict[str, Any]]]


def _append_trace(state: IncidentAgentState, step: str) -> list[str]:
    return [*state.get("trace", []), step]


def _dedupe_sources(docs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    seen: set[tuple[str, str, Any]] = set()
    sources: list[dict[str, Any]] = []
    for doc in docs:
        origin = str(doc.get("origin", "local_kb"))
        source = str(doc.get("source", "unknown"))
        chunk_index = doc.get("chunk_index")
        key = (origin, source, chunk_index)
        if key in seen:
            continue
        seen.add(key)
        content = str(doc.get("content", "")).strip()
        sources.append(
            {
                "origin": origin,
                "source": source,
                "score": doc.get("score"),
                "chunk_index": chunk_index,
                "excerpt": content[:420] + ("…" if len(content) > 420 else ""),
            }
        )
    return sources


def create_nodes(
    *,
    llm: ChatModelProtocol | None,
    llm_provider: str,
    vector_store: VectorStore | None,
    web_search: WebSearchClient | None,
    settings: Settings,
) -> dict[str, NodeFn]:
    """Return all LangGraph node callables bound to the active providers."""

    async def contextualize_followup(state: IncidentAgentState) -> dict[str, Any]:
        query = state.get("user_query", "").strip()
        history = state.get("conversation_history") or []
        if not llm or not history:
            return {
                "working_query": query,
                "trace": _append_trace(state, "contextualize_followup (no rewrite needed)"),
            }

        result = await invoke_structured(
            llm,
            ContextualizedQuery,
            [
                SystemMessage(content=prompts.CONTEXTUALIZE_SYSTEM),
                HumanMessage(
                    content=(
                        f"Conversation history:\n{prompts.format_history(history)}\n\n"
                        f"Latest user message: {query}"
                    )
                ),
            ],
            provider=llm_provider,
        )
        rewritten = result.standalone_query.strip() or query
        changed = rewritten.lower() != query.lower()
        note = "rewrote follow-up" if changed else "kept original"
        return {
            "working_query": rewritten,
            "trace": _append_trace(state, f"contextualize_followup ({note})"),
        }

    async def decide_retrieval(state: IncidentAgentState) -> dict[str, Any]:
        if not llm:
            return {
                "needs_private_kb": True,
                "trace": _append_trace(state, "decide_retrieval (skeleton)"),
            }

        query = state.get("working_query") or state.get("user_query", "")
        result = await invoke_structured(
            llm,
            RetrievalDecision,
            [
                SystemMessage(content=prompts.DECIDE_RETRIEVAL_SYSTEM),
                HumanMessage(content=f"User message: {query}"),
            ],
            provider=llm_provider,
        )
        label = "retrieve KB" if result.needs_private_kb else "skip KB (conversational)"
        return {
            "needs_private_kb": result.needs_private_kb,
            "trace": _append_trace(state, f"decide_retrieval ({label})"),
        }

    async def retrieve_pinecone(state: IncidentAgentState) -> dict[str, Any]:
        if not vector_store:
            return {
                "kb_docs": [],
                "trace": _append_trace(state, "retrieve_pinecone (no vector store)"),
            }

        query = state.get("working_query") or state.get("user_query", "")
        docs = await vector_store.search(query, top_k=settings.retrieval_top_k)
        backend_label = "Pinecone" if vector_store.backend_name == "pinecone" else "Local Hybrid KB"
        return {
            "kb_docs": docs,
            "trace": _append_trace(state, f"retrieve_kb ({backend_label}: {len(docs)} hits)"),
        }

    async def grade_relevance(state: IncidentAgentState) -> dict[str, Any]:
        if not llm:
            return {
                "relevance_grade": "pending",
                "relevance_reason": "No LLM configured.",
                "trace": _append_trace(state, "grade_relevance (pending)"),
            }

        docs = state.get("kb_docs") or []
        if not docs:
            return {
                "relevance_grade": "no",
                "relevance_reason": "No matching runbook chunks were found in the knowledge base.",
                "trace": _append_trace(state, "grade_relevance (no — 0 chunks)"),
            }

        query = state.get("working_query") or state.get("user_query", "")
        result = await invoke_structured(
            llm,
            RelevanceGrade,
            [
                SystemMessage(content=prompts.GRADE_RELEVANCE_SYSTEM),
                HumanMessage(
                    content=(
                        f"Question: {query}\n\n"
                        f"Retrieved Evidence:\n{prompts.format_evidence(docs)}"
                    )
                ),
            ],
            provider=llm_provider,
        )
        grade = "yes" if result.relevant else "no"
        return {
            "relevance_grade": grade,
            "relevance_reason": result.reason,
            "trace": _append_trace(state, f"grade_relevance ({grade})"),
        }

    async def rewrite_query(state: IncidentAgentState) -> dict[str, Any]:
        retries = state.get("retrieval_retries", 0) + 1
        query = state.get("working_query") or state.get("user_query", "")
        if not llm:
            return {
                "retrieval_retries": retries,
                "trace": _append_trace(state, f"rewrite_query (attempt {retries})"),
            }

        reason = state.get("relevance_reason", "Previous search returned weak or irrelevant results.")
        result = await invoke_structured(
            llm,
            RewrittenQuery,
            [
                SystemMessage(content=prompts.REWRITE_QUERY_SYSTEM),
                HumanMessage(
                    content=(
                        f"Original user query: {state.get('user_query', query)}\n"
                        f"Previous search query: {query}\n"
                        f"Why it failed: {reason}"
                    )
                ),
            ],
            provider=llm_provider,
        )
        new_query = result.query.strip() or query
        return {
            "working_query": new_query,
            "retrieval_retries": retries,
            "trace": _append_trace(state, f"rewrite_query (attempt {retries}: {new_query[:60]})"),
        }

    async def web_search_tavily(state: IncidentAgentState) -> dict[str, Any]:
        max_web = state.get("max_web_retries", settings.max_web_retries)
        if not web_search or not web_search.enabled:
            return {
                "web_docs": [],
                "web_retries": max_web,
                "web_search_available": False,
                "insufficient_evidence": True,
                "trace": _append_trace(state, "web_search_tavily (skipped — Groq-only mode)"),
            }

        query = state.get("working_query") or state.get("user_query", "")
        web_retries = state.get("web_retries", 0) + 1
        docs = await web_search.search(query, max_results=5)
        return {
            "web_docs": docs,
            "web_retries": web_retries,
            "web_search_available": True,
            "trace": _append_trace(state, f"web_search_tavily ({len(docs)} web results)"),
        }

    async def grade_web_evidence(state: IncidentAgentState) -> dict[str, Any]:
        if not state.get("web_search_available", False):
            return {
                "web_grade": "no",
                "web_reason": "Tavily web search is not configured.",
                "insufficient_evidence": True,
                "trace": _append_trace(state, "grade_web_evidence (unavailable)"),
            }

        docs = state.get("web_docs") or []
        if not docs:
            return {
                "web_grade": "no",
                "web_reason": "No web results returned.",
                "insufficient_evidence": True,
                "trace": _append_trace(state, "grade_web_evidence (no — 0 results)"),
            }

        if not llm:
            return {
                "web_grade": "pending",
                "trace": _append_trace(state, "grade_web_evidence (pending)"),
            }

        query = state.get("working_query") or state.get("user_query", "")
        result = await invoke_structured(
            llm,
            RelevanceGrade,
            [
                SystemMessage(content=prompts.GRADE_WEB_SYSTEM),
                HumanMessage(
                    content=(
                        f"Question: {query}\n\n"
                        f"Web Snippets:\n{prompts.format_evidence(docs)}"
                    )
                ),
            ],
            provider=llm_provider,
        )
        grade = "yes" if result.relevant else "no"
        return {
            "web_grade": grade,
            "web_reason": result.reason,
            "insufficient_evidence": not result.relevant,
            "trace": _append_trace(state, f"grade_web_evidence ({grade})"),
        }

    async def generate_answer(state: IncidentAgentState) -> dict[str, Any]:
        query = state.get("working_query") or state.get("user_query", "")
        if not llm:
            draft = (
                f"[No LLM API Key Configured]\n\n"
                f"Received query: \"{query}\"\n"
                "Add `GROQ_API_KEY` or `OPENAI_API_KEY` to `.env` to run live Self-RAG generation."
            )
            return {
                "draft_answer": draft,
                "mode": "phase_1_skeleton",
                "trace": _append_trace(state, "generate_answer (skeleton)"),
            }

        if not state.get("needs_private_kb", True):
            response = await llm.ainvoke(
                [
                    SystemMessage(content=prompts.GENERATE_DIRECT_SYSTEM),
                    HumanMessage(content=state.get("user_query", query)),
                ]
            )
            return {
                "draft_answer": extract_text_content(response),
                "mode": f"live_{llm_provider}",
                "insufficient_evidence": False,
                "trace": _append_trace(state, f"generate_answer ({llm_provider} direct)"),
            }

        active_evidence = (
            state.get("web_docs") or []
            if state.get("relevance_grade") != "yes" and state.get("web_grade") == "yes"
            else state.get("kb_docs") or []
        )
        revision_feedback = state.get("revision_feedback", "").strip()
        revision_note = ""
        if state.get("revision_count", 0) > 0 and revision_feedback:
            revision_note = (
                f"\n\nPrevious Draft:\n{state.get('draft_answer', '')}\n\n"
                f"Revision Feedback (MUST FIX):\n{revision_feedback}"
            )

        response = await llm.ainvoke(
            [
                SystemMessage(content=prompts.GENERATE_GROUNDED_SYSTEM),
                HumanMessage(
                    content=(
                        f"User Question: {query}\n\n"
                        f"Evidence:\n{prompts.format_evidence(active_evidence)}"
                        f"{revision_note}"
                    )
                ),
            ]
        )
        attempt = state.get("revision_count", 0) + 1
        return {
            "draft_answer": extract_text_content(response),
            "mode": f"live_{llm_provider}",
            "insufficient_evidence": False,
            "trace": _append_trace(state, f"generate_answer ({llm_provider}, draft #{attempt})"),
        }

    async def check_support(state: IncidentAgentState) -> dict[str, Any]:
        if not llm:
            return {
                "is_supported": None,
                "support_feedback": "",
                "trace": _append_trace(state, "check_support (IsSUP - pending)"),
            }

        if not state.get("needs_private_kb", True):
            return {
                "is_supported": True,
                "support_feedback": "Conversational response (no KB claims needed).",
                "trace": _append_trace(state, "check_support (IsSUP: skipped direct reply)"),
            }

        active_evidence = (
            state.get("web_docs") or []
            if state.get("relevance_grade") != "yes" and state.get("web_grade") == "yes"
            else state.get("kb_docs") or []
        )
        result = await invoke_structured(
            llm,
            SupportCheck,
            [
                SystemMessage(content=prompts.ISSUP_SYSTEM),
                HumanMessage(
                    content=(
                        f"Evidence:\n{prompts.format_evidence(active_evidence)}\n\n"
                        f"Draft Answer:\n{state.get('draft_answer', '')}"
                    )
                ),
            ],
            provider=llm_provider,
        )
        verdict = "pass" if result.is_supported else "fail"
        return {
            "is_supported": result.is_supported,
            "support_feedback": result.feedback,
            "revision_feedback": "" if result.is_supported else f"IsSUP failed: {result.feedback}",
            "trace": _append_trace(state, f"check_support (IsSUP: {verdict})"),
        }

    async def check_usefulness(state: IncidentAgentState) -> dict[str, Any]:
        if not llm:
            return {
                "is_useful": None,
                "usefulness_feedback": "",
                "trace": _append_trace(state, "check_usefulness (IsUSE - pending)"),
            }

        if not state.get("needs_private_kb", True):
            return {
                "is_useful": True,
                "usefulness_feedback": "Conversational response.",
                "trace": _append_trace(state, "check_usefulness (IsUSE: skipped direct reply)"),
            }

        query = state.get("working_query") or state.get("user_query", "")
        result = await invoke_structured(
            llm,
            UsefulnessCheck,
            [
                SystemMessage(content=prompts.ISUSE_SYSTEM),
                HumanMessage(
                    content=(
                        f"User Question: {query}\n\n"
                        f"Draft Answer:\n{state.get('draft_answer', '')}"
                    )
                ),
            ],
            provider=llm_provider,
        )
        verdict = "pass" if result.is_useful else "fail"
        return {
            "is_useful": result.is_useful,
            "usefulness_feedback": result.feedback,
            "revision_feedback": "" if result.is_useful else f"IsUSE failed: {result.feedback}",
            "trace": _append_trace(state, f"check_usefulness (IsUSE: {verdict})"),
        }

    async def revise_answer(state: IncidentAgentState) -> dict[str, Any]:
        revisions = state.get("revision_count", 0) + 1
        return {
            "revision_count": revisions,
            "trace": _append_trace(state, f"revise_answer (revision #{revisions})"),
        }

    async def finalize_response(state: IncidentAgentState) -> dict[str, Any]:
        draft = state.get("draft_answer", "").strip()
        if state.get("insufficient_evidence") and not draft:
            web_note = (
                "External web search was also checked and did not yield verified evidence."
                if state.get("web_search_available", False)
                else "External web search is disabled in Groq-only mode (only your uploaded runbooks & docs were searched)."
            )
            answer = (
                "I could not find sufficient verified evidence in your private runbooks to answer this safely.\n\n"
                f"- **Private KB search attempts:** {state.get('retrieval_retries', 0) + 1}\n"
                f"- **Web fallback:** {web_note}\n\n"
                "**Recommended next step:** Upload a relevant runbook/SOP in the left panel, "
                "rephrase with the exact service or alert name, or escalate to the on-call owner."
            )
            sources: list[dict[str, Any]] = []
            mode = f"live_{llm_provider}" if llm else "phase_1_skeleton"
        else:
            answer = draft
            if state.get("is_supported") is False:
                answer = (
                    "> **Caution (Unverified Claims Remain):** After maximum self-check revisions, "
                    "some statements could not be fully verified against the retrieved evidence. "
                    "Double-check the cited sources before acting.\n\n" + answer
                )
            if not state.get("needs_private_kb", True):
                sources = []
            else:
                active_evidence = (
                    state.get("web_docs") or []
                    if state.get("relevance_grade") != "yes" and state.get("web_grade") == "yes"
                    else state.get("kb_docs") or []
                )
                sources = _dedupe_sources(active_evidence)
            mode = state.get("mode", f"live_{llm_provider}" if llm else "phase_1_skeleton")

        return {
            "final_answer": answer,
            "sources": sources,
            "mode": mode,
            "trace": _append_trace(state, "finalize_response"),
        }

    return {
        "contextualize_followup": contextualize_followup,
        "decide_retrieval": decide_retrieval,
        "retrieve_pinecone": retrieve_pinecone,
        "grade_relevance": grade_relevance,
        "rewrite_query": rewrite_query,
        "web_search_tavily": web_search_tavily,
        "grade_web_evidence": grade_web_evidence,
        "generate_answer": generate_answer,
        "check_support": check_support,
        "check_usefulness": check_usefulness,
        "revise_answer": revise_answer,
        "finalize_response": finalize_response,
    }

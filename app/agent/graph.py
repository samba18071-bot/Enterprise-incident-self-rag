"""LangGraph Self-RAG state machine wiring.

Maps 1-to-1 to the architecture diagram:
    Start
      -> contextualize_followup
      -> decide_retrieval
      -> retrieve_pinecone -> grade_relevance
           |-- yes               -> generate_answer
           |-- no (retries left) -> rewrite_query -> retrieve_pinecone
           |-- no (exhausted)    -> web_search_tavily -> grade_web_evidence
                                      |-- yes               -> generate_answer
                                      |-- no (retries left) -> web_search_tavily
                                      |-- no (exhausted)    -> finalize_response (safe fallback)
      -> generate_answer -> check_support (IsSUP)
           |-- supported/pending -> check_usefulness (IsUSE)
           |-- unsupported       -> revise_answer -> generate_answer (capped!)
      -> check_usefulness (IsUSE)
           |-- useful/pending    -> finalize_response
           |-- not useful        -> revise_answer -> generate_answer (capped!)
      -> finalize_response -> END
"""

from typing import Any, Literal, cast

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.agent.llm import ChatModelProtocol
from app.agent.nodes import create_nodes
from app.agent.state import IncidentAgentState
from app.agent.web_search import WebSearchClient
from app.config import Settings
from app.ingestion.vector_store import VectorStore


def route_after_decide_retrieval(state: IncidentAgentState) -> Literal["retrieve", "skip"]:
    return "retrieve" if state.get("needs_private_kb", True) else "skip"


def route_after_grade_relevance(
    state: IncidentAgentState,
) -> Literal["relevant", "rewrite", "web_fallback"]:
    grade = state.get("relevance_grade", "pending")
    if grade in ("yes", "pending"):
        return "relevant"

    retries = state.get("retrieval_retries", 0)
    max_retries = state.get("max_retrieval_retries", 2)
    return "rewrite" if retries < max_retries else "web_fallback"


def route_after_grade_web(
    state: IncidentAgentState,
) -> Literal["good", "retry_web", "insufficient"]:
    grade = state.get("web_grade", "pending")
    if grade in ("yes", "pending"):
        return "good"

    web_retries = state.get("web_retries", 0)
    max_web_retries = state.get("max_web_retries", 1)
    return "retry_web" if web_retries < max_web_retries else "insufficient"


def route_after_support(
    state: IncidentAgentState,
) -> Literal["supported", "revise", "finalize"]:
    supported = state.get("is_supported")
    if supported is True or supported is None:
        return "supported"

    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_answer_revisions", 2)
    return "revise" if revisions < max_revisions else "finalize"


def route_after_usefulness(
    state: IncidentAgentState,
) -> Literal["useful", "revise", "finalize"]:
    useful = state.get("is_useful")
    if useful is True or useful is None:
        return "useful"

    revisions = state.get("revision_count", 0)
    max_revisions = state.get("max_answer_revisions", 2)
    return "revise" if revisions < max_revisions else "finalize"


def build_self_rag_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    *,
    llm: ChatModelProtocol | None = None,
    llm_provider: str = "none",
    vector_store: VectorStore | None = None,
    web_search: WebSearchClient | None = None,
    settings: Settings | None = None,
) -> CompiledStateGraph:
    """Compile the Self-RAG workflow graph with injected runtime dependencies."""
    resolved_settings = settings or Settings.without_env_file()
    node_map = create_nodes(
        llm=llm,
        llm_provider=llm_provider,
        vector_store=vector_store,
        web_search=web_search,
        settings=resolved_settings,
    )

    graph = StateGraph(IncidentAgentState)
    for name, fn in node_map.items():
        graph.add_node(name, cast(Any, fn))

    graph.add_edge(START, "contextualize_followup")
    graph.add_edge("contextualize_followup", "decide_retrieval")

    graph.add_conditional_edges(
        "decide_retrieval",
        route_after_decide_retrieval,
        {"retrieve": "retrieve_pinecone", "skip": "generate_answer"},
    )

    graph.add_edge("retrieve_pinecone", "grade_relevance")
    graph.add_conditional_edges(
        "grade_relevance",
        route_after_grade_relevance,
        {
            "relevant": "generate_answer",
            "rewrite": "rewrite_query",
            "web_fallback": "web_search_tavily",
        },
    )
    graph.add_edge("rewrite_query", "retrieve_pinecone")

    graph.add_edge("web_search_tavily", "grade_web_evidence")
    graph.add_conditional_edges(
        "grade_web_evidence",
        route_after_grade_web,
        {
            "good": "generate_answer",
            "retry_web": "web_search_tavily",
            "insufficient": "finalize_response",
        },
    )

    graph.add_edge("generate_answer", "check_support")
    graph.add_conditional_edges(
        "check_support",
        route_after_support,
        {
            "supported": "check_usefulness",
            "revise": "revise_answer",
            "finalize": "finalize_response",
        },
    )
    graph.add_conditional_edges(
        "check_usefulness",
        route_after_usefulness,
        {
            "useful": "finalize_response",
            "revise": "revise_answer",
            "finalize": "finalize_response",
        },
    )
    graph.add_edge("revise_answer", "generate_answer")
    graph.add_edge("finalize_response", END)

    return graph.compile(checkpointer=checkpointer)

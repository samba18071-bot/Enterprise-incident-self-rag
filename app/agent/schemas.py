"""Structured Pydantic outputs used by Self-RAG routing, grading, and verification nodes."""

from pydantic import BaseModel, Field


class ContextualizedQuery(BaseModel):
    standalone_query: str = Field(
        description="Self-contained search question incorporating conversation history."
    )


class RetrievalDecision(BaseModel):
    needs_private_kb: bool = Field(
        description=(
            "True for any question about uploaded documents, PDFs, summaries, runbooks, SOPs, "
            "incidents, services, outages, troubleshooting, or technical topics. "
            "False only for pure greetings, thanks, or meta questions about the assistant."
        )
    )
    reason: str = Field(description="Short one-sentence rationale.")


class RelevanceGrade(BaseModel):
    relevant: bool = Field(
        description=(
            "True if the provided evidence contains useful facts, symptoms, commands, "
            "or procedures that directly help answer the user's question."
        )
    )
    reason: str = Field(description="Short one-sentence explanation.")


class RewrittenQuery(BaseModel):
    query: str = Field(
        description="Improved keyword-rich technical query optimized for runbook retrieval."
    )
    reason: str = Field(description="Short explanation of what changed.")


class SupportCheck(BaseModel):
    is_supported: bool = Field(
        description=(
            "True ONLY if every factual claim, metric, threshold, command, and escalation step "
            "in the draft answer is directly supported by the provided evidence."
        )
    )
    feedback: str = Field(
        description="If unsupported, list the exact unsupported claims to remove or soften; else brief confirmation."
    )


class UsefulnessCheck(BaseModel):
    is_useful: bool = Field(
        description=(
            "True if the answer is clear, well-structured, accurate to the question, "
            "and actionable for an SRE/DevOps engineer."
        )
    )
    feedback: str = Field(
        description="If not useful, specify what is missing or unclear; else brief confirmation."
    )

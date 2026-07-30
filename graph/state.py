from typing import Annotated, Any, Dict, List, Optional, TypedDict
from operator import add


class SourceRecord(TypedDict):
    id: str
    title: str
    url: str
    document_type: str
    trust_score: float


class VerifiedFact(TypedDict):
    statement: str
    source_ids: List[str]
    confidence: str


class ResearchPlan(TypedDict):
    sub_questions: List[str]
    tools_needed: List[str]
    search_queries: List[str]


class GraphState(TypedDict, total=False):
    question: str
    plan: ResearchPlan
    tool_outputs: Annotated[List[Dict[str, Any]], add]
    retrieved_documents: List[Dict[str, Any]]
    retrieved_context: str
    sources: List[SourceRecord]
    research_notes: str
    verified_facts: List[VerifiedFact]
    conflicts: List[str]
    unverified_claims: List[str]
    summary: str
    final_report: str
    errors: Annotated[List[str], add]
    retry_count: int
    conversation_history: Annotated[List[Dict[str, str]], add]

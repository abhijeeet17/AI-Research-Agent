import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Dict, List

from graph.state import GraphState
from tools import SEARCH_TOOLS, pdf_loader
from rag.pipeline import RAGPipeline
from agents.planner import run_planner
from agents.researcher import run_researcher, format_context_with_source_ids
from agents.fact_checker import run_fact_checker
from agents.summarizer import run_summarizer
from agents.report_generator import run_report_generator
from utils.helpers import normalize_url, deduplicate_by_key, truncate
from utils.logger import get_logger
from config.settings import settings

logger = get_logger(__name__)

_pipeline_cache: Dict[str, RAGPipeline] = {}


def planner_node(state: GraphState) -> Dict[str, Any]:
    question = state["question"]
    try:
        plan = run_planner(question)
    except Exception as exc:
        logger.error(f"planner_node error: {exc}")
        return {"errors": [f"planner_node: {exc}"], "plan": {
            "sub_questions": [question],
            "tools_needed": ["tavily", "wikipedia"],
            "search_queries": [question],
        }}
    return {"plan": plan}


def _run_single_tool(tool_name: str, query: str) -> List[Dict[str, Any]]:
    tool_fn = SEARCH_TOOLS.get(tool_name)
    if tool_fn is None:
        return []
    try:
        results = tool_fn.invoke({"query": query})
        return results or []
    except Exception as exc:
        logger.error(f"Tool '{tool_name}' failed on query '{query}': {exc}")
        return []


def search_node(state: GraphState) -> Dict[str, Any]:
    plan = state.get("plan", {})
    tools_needed = plan.get("tools_needed", ["tavily", "wikipedia"])
    queries = plan.get("search_queries", [state["question"]])

    tasks = [(tool_name, query) for tool_name in tools_needed for query in queries]
    all_results: List[Dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(tasks)))) as executor:
        futures = {executor.submit(_run_single_tool, name, query): (name, query) for name, query in tasks}
        for future in as_completed(futures):
            all_results.extend(future.result())

    deduped = deduplicate_by_key(
        [item for item in all_results if item.get("url")],
        key_fn=lambda item: normalize_url(item["url"]),
    )

    return {"tool_outputs": deduped}


def pdf_retrieval_node(state: GraphState) -> Dict[str, Any]:
    tool_outputs = state.get("tool_outputs", [])
    arxiv_items = [item for item in tool_outputs if item.get("source_type") == "arxiv" and item.get("pdf_url")]

    pdf_results: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(5, max(1, len(arxiv_items)))) as executor:
        futures = {executor.submit(pdf_loader.invoke, {"source": item["pdf_url"]}): item for item in arxiv_items}
        for future in as_completed(futures):
            item = futures[future]
            try:
                result = future.result()
                if result.get("text"):
                    result["title"] = item.get("title", "")
                    pdf_results.append(result)
            except Exception as exc:
                logger.error(f"PDF retrieval failed for {item.get('pdf_url')}: {exc}")

    return {"retrieved_documents": pdf_results}


def rag_node(state: GraphState) -> Dict[str, Any]:
    session_id = state.get("question", "") + "_session"
    pipeline = _pipeline_cache.get(session_id)
    if pipeline is None:
        pipeline = RAGPipeline(fresh_collection=True)
        _pipeline_cache[session_id] = pipeline

    tool_outputs = state.get("tool_outputs", [])
    web_results = [item for item in tool_outputs if item.get("source_type") != "arxiv"]
    arxiv_results = [item for item in tool_outputs if item.get("source_type") == "arxiv"]
    pdf_results = state.get("retrieved_documents", [])

    pipeline.ingest_search_results(web_results + arxiv_results)
    pipeline.ingest_pdf_results(pdf_results)

    plan = state.get("plan", {})
    queries = plan.get("search_queries", [state["question"]])
    documents = pipeline.retrieve(queries, k=settings.retrieval_top_k)

    sources = []
    source_id_by_url: Dict[str, str] = {}
    for index, item in enumerate([*web_results, *arxiv_results]):
        url = normalize_url(item.get("url", ""))
        if url in source_id_by_url:
            continue
        source_id = f"S{index + 1}"
        source_id_by_url[url] = source_id
        sources.append({
            "id": source_id,
            "title": item.get("title", "untitled"),
            "url": item.get("url", ""),
            "document_type": item.get("source_type", "web"),
            "trust_score": 0.9 if item.get("source_type") in ("arxiv", "wikipedia") else 0.6,
        })

    for document in documents:
        raw_url = document.metadata.get("source_url", "")
        normalized = normalize_url(raw_url)
        if normalized not in source_id_by_url:
            source_id = f"S{len(sources) + 1}"
            source_id_by_url[normalized] = source_id
            sources.append({
                "id": source_id,
                "title": document.metadata.get("title", "untitled"),
                "url": raw_url,
                "document_type": document.metadata.get("document_type", "web"),
                "trust_score": 0.6,
            })

    context_map = {normalize_url(document.metadata.get("source_url", "")): document for document in documents}
    context = format_context_with_source_ids(documents, {
        raw_url: source_id_by_url.get(normalize_url(raw_url), "S0")
        for raw_url in [document.metadata.get("source_url", "") for document in documents]
    })

    return {
        "retrieved_context": truncate(context, 20000),
        "sources": sources,
    }


def research_node(state: GraphState) -> Dict[str, Any]:
    plan = state.get("plan", {})
    sub_questions = plan.get("sub_questions", [state["question"]])
    context = state.get("retrieved_context", "")

    try:
        notes = run_researcher(sub_questions, context)
    except Exception as exc:
        logger.error(f"research_node error: {exc}")
        return {"errors": [f"research_node: {exc}"], "research_notes": ""}

    return {"research_notes": notes}


def fact_checker_node(state: GraphState) -> Dict[str, Any]:
    notes = state.get("research_notes", "")
    sources = state.get("sources", [])

    try:
        result = run_fact_checker(notes, sources)
    except Exception as exc:
        logger.error(f"fact_checker_node error: {exc}")
        return {
            "errors": [f"fact_checker_node: {exc}"],
            "verified_facts": [],
            "conflicts": [],
            "unverified_claims": [],
        }

    return {
        "verified_facts": result["verified_facts"],
        "conflicts": result["conflicts"],
        "unverified_claims": result["unverified_claims"],
    }


def summarizer_node(state: GraphState) -> Dict[str, Any]:
    verified_facts = state.get("verified_facts", [])
    notes = state.get("research_notes", "")

    try:
        summary = run_summarizer(verified_facts, notes)
    except Exception as exc:
        logger.error(f"summarizer_node error: {exc}")
        return {"errors": [f"summarizer_node: {exc}"], "summary": ""}

    return {"summary": summary}


def report_generator_node(state: GraphState) -> Dict[str, Any]:
    try:
        report = run_report_generator(
            question=state["question"],
            summary=state.get("summary", ""),
            verified_facts=state.get("verified_facts", []),
            conflicts=state.get("conflicts", []),
            unverified_claims=state.get("unverified_claims", []),
            sources=state.get("sources", []),
        )
    except Exception as exc:
        logger.error(f"report_generator_node error: {exc}")
        return {"errors": [f"report_generator_node: {exc}"], "final_report": ""}

    return {"final_report": report}


def increment_retry_node(state: GraphState) -> Dict[str, Any]:
    return {"retry_count": state.get("retry_count", 0) + 1}

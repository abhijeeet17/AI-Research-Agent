from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import GraphState
from graph.nodes import (
    planner_node,
    search_node,
    pdf_retrieval_node,
    rag_node,
    research_node,
    fact_checker_node,
    summarizer_node,
    report_generator_node,
    increment_retry_node,
)
from graph.edges import route_after_rag, route_after_fact_checker


def build_graph():
    builder = StateGraph(GraphState)

    builder.add_node("planner", planner_node)
    builder.add_node("search", search_node)
    builder.add_node("pdf_retrieval", pdf_retrieval_node)
    builder.add_node("rag", rag_node)
    builder.add_node("research", research_node)
    builder.add_node("fact_checker", fact_checker_node)
    builder.add_node("summarizer", summarizer_node)
    builder.add_node("report_generator", report_generator_node)
    builder.add_node("increment_retry", increment_retry_node)

    builder.set_entry_point("planner")

    builder.add_edge("planner", "search")
    builder.add_edge("search", "pdf_retrieval")
    builder.add_edge("pdf_retrieval", "rag")

    builder.add_conditional_edges(
        "rag",
        route_after_rag,
        {
            "retry_search": "increment_retry",
            "research": "research",
        },
    )
    builder.add_edge("increment_retry", "search")

    builder.add_edge("research", "fact_checker")

    builder.add_conditional_edges(
        "fact_checker",
        route_after_fact_checker,
        {
            "research": "research",
            "summarize": "summarizer",
        },
    )

    builder.add_edge("summarizer", "report_generator")
    builder.add_edge("report_generator", END)

    checkpointer = MemorySaver()
    return builder.compile(checkpointer=checkpointer)


def run_research(question: str, thread_id: str = "default") -> GraphState:
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: GraphState = {
        "question": question,
        "retry_count": 0,
        "tool_outputs": [],
        "errors": [],
        "conversation_history": [{"role": "user", "content": question}],
    }
    final_state = graph.invoke(initial_state, config=config)
    return final_state


def stream_research(question: str, thread_id: str = "default"):
    graph = build_graph()
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: GraphState = {
        "question": question,
        "retry_count": 0,
        "tool_outputs": [],
        "errors": [],
        "conversation_history": [{"role": "user", "content": question}],
    }
    for event in graph.stream(initial_state, config=config, stream_mode="updates"):
        yield event

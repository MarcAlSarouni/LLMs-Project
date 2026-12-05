# LangGraph workflow (see the diagram in the README)

from langgraph.checkpoint.memory import MemorySaver  # in-memory checkpointer (alias of InMemorySaver)
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, StateGraph

from study_assistant import nodes
from study_assistant.state import State

# our Pydantic models stored in the state (needed by the checkpoint serializer)
CHECKPOINT_TYPES = [("study_assistant.schemas", name) for name in
                    ("Quiz", "QuizQuestion", "ReviewVerdict", "GradeReport", "QuestionFeedback")]


def build_graph(checkpointer=None):
    """
    Build and compile the multi-agent graph.

    Args:
        checkpointer: Checkpointer to use. Default: a new MemorySaver.

    Returns:
        CompiledStateGraph: The compiled graph.
    """
    # Create the graph builder
    graph_builder = StateGraph(State)

    # Add the nodes to the graph
    graph_builder.add_node("input_guardrail", nodes.input_guardrail)
    graph_builder.add_node("safety_response", nodes.safety_response)
    graph_builder.add_node("analyze_message", nodes.analyze_message)
    graph_builder.add_node("tutor_agent", nodes.tutor_agent)
    graph_builder.add_node("reviewer_agent", nodes.reviewer_agent)
    graph_builder.add_node("finalize_answer", nodes.finalize_answer)
    graph_builder.add_node("quiz_master_agent", nodes.quiz_master_agent)
    graph_builder.add_node("grader_agent", nodes.grader_agent)
    graph_builder.add_node("responder_agent", nodes.responder_agent)

    # Add the edges to the graph
    graph_builder.add_conditional_edges("input_guardrail", nodes.select_guardrail_edge)
    graph_builder.add_conditional_edges("analyze_message", nodes.select_agent_edge)
    graph_builder.add_edge("tutor_agent", "reviewer_agent")
    graph_builder.add_conditional_edges("reviewer_agent", nodes.select_review_edge)
    graph_builder.add_edge("finalize_answer", END)
    graph_builder.add_edge("quiz_master_agent", END)
    graph_builder.add_edge("grader_agent", END)
    graph_builder.add_edge("responder_agent", END)
    graph_builder.add_edge("safety_response", END)

    # Set the entry point to the `input_guardrail` node
    graph_builder.set_entry_point("input_guardrail")

    # Compile with the checkpointer (state saved after every node, per thread_id)
    if checkpointer is None:
        checkpointer = MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=CHECKPOINT_TYPES))
    graph = graph_builder.compile(checkpointer=checkpointer)
    return graph

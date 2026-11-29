# Streamlit interface, adapted from the course script LangChain_Scripts/P7_PrintToolOutputs.py:
# the chat is rendered with st.chat_message, AI tool calls and tool results are shown in st.status
# boxes, and the graph is kept in st.session_state so it is created only once. The sidebar shows
# the checkpointed LangGraph state (intent, path, quiz, scores) after each turn.
#
#   streamlit run streamlit_app.py

import uuid

import streamlit as st
from langchain_core.messages import AIMessage, ToolMessage

from study_assistant.graph import build_graph
from study_assistant.utils.printing import message_text


def show_turn_messages(messages) -> None:
    """Display the tool calls and tool results of one turn (as in P7)."""
    for message in messages:
        if isinstance(message, AIMessage) and message.tool_calls:
            # AI message that requests a tool call
            for tool_call in message.tool_calls:
                with st.status(f"Tool call: {tool_call['name']}"):
                    st.markdown(str(tool_call["args"]))
        elif isinstance(message, ToolMessage):
            # Result returned from the tool execution
            with st.status(f"Tool result: {message.name}"):
                st.markdown(message_text(message))


def main():
    st.title("COE548 Study Assistant")
    st.write("Ask about any lecture topic, ask for a quiz, then send your answers (e.g. `1-A, 2-C`).")

    # Create the graph only once (session state is not reset when the page re-runs)
    if "graph" not in st.session_state:
        st.session_state.graph = build_graph()
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.chat = []  # list of (role, text, turn_messages)

    config = {"configurable": {"thread_id": st.session_state.thread_id}}

    # Display the previous turns
    for role, text, turn_messages in st.session_state.chat:
        with st.chat_message(role):
            if turn_messages:
                show_turn_messages(turn_messages)
            st.markdown(text)

    prompt = st.chat_input("Your message")
    if prompt:
        st.session_state.chat.append(("user", prompt, []))
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.spinner("Agents working..."):
            state = st.session_state.graph.invoke({"user_message": prompt}, config=config)
        with st.chat_message("assistant"):
            show_turn_messages(state.get("turn_messages", []))
            st.markdown(state.get("final_response") or "")
        st.session_state.chat.append(("assistant", state.get("final_response") or "", state.get("turn_messages", [])))

    # Sidebar: the checkpointed state of this thread
    state = st.session_state.graph.get_state(config).values
    with st.sidebar:
        st.header("Graph state")
        if state:
            quiz = state.get("active_quiz")
            st.write(f"**Path:** {' -> '.join(state.get('agent_path', []))}")
            st.write(f"**Intent:** {state.get('intent')} (confidence {state.get('router_confidence')})")
            st.write(f"**Topic:** {state.get('topic')}")
            st.write(f"**Turns:** {state.get('turn_count')}")
            st.write(f"**Active quiz:** {f'{len(quiz.questions)} questions' if quiz else 'none'}")
            st.write(f"**Scores:** {[f'{s:.0%}' for s in state.get('score_history', [])]}")
            review = state.get("review")
            if review:
                st.write(f"**Review:** passed={review.passed}, score={review.score}")
            st.write(f"**Sources:** {state.get('retrieved_sources')}")
        checkpoints = list(st.session_state.graph.get_state_history(config))
        st.caption(f"{len(checkpoints)} checkpoints saved by MemorySaver for this thread")


main()

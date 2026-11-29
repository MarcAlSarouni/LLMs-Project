# Command-line chat with the multi-agent study assistant.
# Same loop as the course notebooks (3_memory.ipynb / 4_conditional_edges.ipynb):
#   inputs = {"user_message": ...}; config = {"configurable": {"thread_id": ...}}; graph.invoke(...)
# but streamed with stream_mode="updates" so each node's partial state update is printed.
#
#   python main.py                  # thread "1"
#   python main.py --thread alice   # another conversation (separate checkpoint thread)
#
# Commands: /state  /history  /thread <id>  /graph  /quit

import argparse
import json

from study_assistant.graph import build_graph

BOLD, CYAN, RESET = "\033[1m", "\033[96m", "\033[0m"


def describe_update(update: dict) -> str:
    """Compact, readable view of a node's partial state update."""
    shown = {}
    for key, value in (update or {}).items():
        if key in ("message_history", "turn_messages"):
            shown[key] = f"+{len(value)} message(s)" if key == "message_history" else f"{len(value)} message(s)"
        elif hasattr(value, "model_dump"):
            text = json.dumps(value.model_dump(), default=str)
            shown[key] = text[:150] + ("..." if len(text) > 150 else "")
        elif isinstance(value, str) and len(value) > 100:
            shown[key] = value[:100] + "..."
        else:
            shown[key] = value
    return json.dumps(shown, default=str)


def run_turn(graph, user_message: str, thread_id: str, show_updates: bool = True) -> dict:
    """Run one turn and return the new state (as a dict, like graph.invoke)."""
    inputs = {"user_message": user_message}
    config = {"configurable": {"thread_id": thread_id}}  # thread_id is needed for the checkpointer
    for chunk in graph.stream(inputs, config=config, stream_mode="updates"):
        for node_name, update in chunk.items():
            if show_updates:
                print(f"{CYAN}{BOLD}== state update from '{node_name}':{RESET}{CYAN} {describe_update(update)}{RESET}")
    return graph.get_state(config).values


def print_state(graph, thread_id: str) -> None:
    """Show the checkpointed state of a thread (graph.get_state)."""
    snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})
    state = snapshot.values
    if not state:
        print(f"(thread '{thread_id}' has no state yet)")
        return
    quiz = state.get("active_quiz")
    print(f"thread={thread_id}  checkpoint_id={snapshot.config['configurable'].get('checkpoint_id')}")
    print(f"turn_count={state.get('turn_count')}  intent={state.get('intent')}  topic={state.get('topic')}  "
          f"router_confidence={state.get('router_confidence')}")
    print(f"agent_path={state.get('agent_path')}")
    print(f"message_history={len(state.get('message_history', []))} messages  "
          f"active_quiz={f'{len(quiz.questions)} questions on {quiz.topic}' if quiz else None}")
    print(f"score_history={state.get('score_history')}  revision_count={state.get('revision_count')}")
    print(f"retrieved_sources={state.get('retrieved_sources')}  tools_used={state.get('tools_used')}")


def print_history(graph, thread_id: str, limit: int = 20) -> None:
    """List the checkpoints of a thread, most recent first (graph.get_state_history)."""
    for i, snapshot in enumerate(graph.get_state_history({"configurable": {"thread_id": thread_id}})):
        if i >= limit:
            print("...")
            break
        meta = snapshot.metadata or {}
        print(f"step={meta.get('step'):>3}  next={snapshot.next}  turn={snapshot.values.get('turn_count')}  "
              f"intent={snapshot.values.get('intent')}  checkpoint={snapshot.config['configurable']['checkpoint_id'][:13]}")


def main():
    parser = argparse.ArgumentParser(description="COE548 multi-agent study assistant")
    parser.add_argument("--thread", default="1", help="conversation / checkpoint thread id")
    args = parser.parse_args()

    graph = build_graph()
    print(graph.get_graph().draw_ascii())
    thread_id = args.thread
    print(f"{BOLD}COE548 Study Assistant{RESET} (thread '{thread_id}'). Commands: /state /history /thread <id> /graph /quit")

    while True:
        try:
            user_message = input(f"\n{BOLD}Enter a message:{RESET} ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user_message:
            continue
        if user_message == "/quit":
            break
        if user_message == "/state":
            print_state(graph, thread_id)
            continue
        if user_message == "/history":
            print_history(graph, thread_id)
            continue
        if user_message.startswith("/thread"):
            parts = user_message.split(maxsplit=1)
            thread_id = parts[1] if len(parts) > 1 else thread_id
            print(f"Now on thread '{thread_id}'")
            continue
        if user_message == "/graph":
            print(graph.get_graph().draw_ascii())
            continue
        print("--------")
        try:
            new_state = run_turn(graph, user_message, thread_id)
            print("--------")
            print(f"{BOLD}AI:{RESET} {new_state.get('final_response')}")
            print(f"{BOLD}Path:{RESET} {' -> '.join(new_state.get('agent_path', []))}")
        except Exception as error:  # noqa: BLE001
            print(f"[error] {type(error).__name__}: {error}")
        print("--------")


if __name__ == "__main__":
    main()

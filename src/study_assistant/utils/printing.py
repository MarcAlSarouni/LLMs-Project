# Message inspection, adapted from the course scripts:
#   P3_ToolUse.py / P5_LLM_VectorSearch.py  -> "if message.content: print(type, content) else print(tool_calls)"
#   P7_PrintToolOutputs.py                  -> separate handling of AIMessage (response),
#                                              AIMessage (tool call) and ToolMessage (tool result)
# Extended to also show SystemMessage / HumanMessage, every tool call (not only the first one),
# the tool_call_id that links a ToolMessage to its request, and Gemini's list-style content.

import os

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

VERBOSE = os.getenv("VERBOSE", "1") == "1"

GREY, BLUE, YELLOW, GREEN, MAGENTA, CYAN, RESET = (
    "\033[90m", "\033[94m", "\033[93m", "\033[92m", "\033[95m", "\033[96m", "\033[0m")


def message_text(message: BaseMessage) -> str:
    """
    Return the text of a message. Gemini can return `content` as a list of parts.

    Args:
        message (BaseMessage): Any LangChain message.

    Returns:
        str: The text content.
    """
    content = message.content
    if isinstance(content, str):
        return content
    parts = []
    for part in content:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            parts.append(part.get("text", ""))
    return "".join(parts)


def message_kind(message: BaseMessage) -> str:
    """
    Classify a message: the four LangChain message types, with AIMessage split into
    a regular response and a tool-call request.
    """
    if isinstance(message, SystemMessage):
        return "SystemMessage"
    if isinstance(message, HumanMessage):
        return "HumanMessage"
    if isinstance(message, ToolMessage):
        return "ToolMessage (tool result)"
    if isinstance(message, AIMessage):
        return "AIMessage (tool call)" if message.tool_calls else "AIMessage (response)"
    return type(message).__name__


def _short(text: str, limit: int) -> str:
    text = text.strip()
    return text if len(text) <= limit else text[:limit] + f" ... [+{len(text) - limit} chars]"


def print_message(message: BaseMessage, agent: str = "", limit: int = 700) -> None:
    """
    Print one message with its type, content, tool-call details and tool outputs.

    Args:
        message (BaseMessage): The message to print.
        agent (str): The agent that produced / received it.
        limit (int): Maximum number of characters of content to print.
    """
    if not VERBOSE:
        return
    tag = f"[{agent}] " if agent else ""
    kind = message_kind(message)
    if isinstance(message, SystemMessage):
        print(f"{GREY}{tag}{kind} {type(message)}\n    {_short(message_text(message), 250)}{RESET}")
    elif isinstance(message, HumanMessage):
        print(f"{BLUE}{tag}{kind} {type(message)}\n    {_short(message_text(message), limit)}{RESET}")
    elif isinstance(message, AIMessage) and message.tool_calls:
        # AI message requesting tool calls: content is usually empty, the request is in tool_calls
        print(f"{YELLOW}{tag}{kind} {type(message)}")
        for tool_call in message.tool_calls:
            print(f"    -> name={tool_call['name']} args={tool_call['args']} id={tool_call['id']}")
        print(RESET, end="")
    elif isinstance(message, ToolMessage):
        # Tool result: linked to the AIMessage tool call through tool_call_id
        print(f"{MAGENTA}{tag}{kind} {type(message)} name={message.name} tool_call_id={message.tool_call_id}\n"
              f"    {_short(message_text(message), limit)}{RESET}")
    else:
        # Regular AI response with text content
        print(f"{GREEN}{tag}{kind} {type(message)}\n    {_short(message_text(message), limit)}{RESET}")


def print_messages(messages: list[BaseMessage], agent: str = "") -> None:
    """Print a list of messages (e.g. the new messages returned by a ReAct agent)."""
    for message in messages:
        print_message(message, agent)


def print_note(text: str) -> None:
    """Print a highlighted note (structured outputs, routing decisions, state updates)."""
    if VERBOSE:
        print(f"{CYAN}{text}{RESET}")

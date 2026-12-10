from langgraph.graph import StateGraph, MessagesState, START, END
from langgraph.prebuilt.tool_node import ToolNode, tools_condition
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.messages.utils import count_tokens_approximately, filter_messages, trim_messages

from prompts import SYSTEM_PROMPT_REPLY, get_system_prompt
from tools import get_matching_trials, get_clinical_trial
from config import MAX_CONTEXT_TOKENS, MODEL, get_llm

from utils.logger import get_logger


_logs = get_logger(__name__)


llm = get_llm(MODEL)

tools = [get_matching_trials, get_clinical_trial]

system_prompt = get_system_prompt()
_logs.debug(f"Prompt: {system_prompt}")


def call_assistant(state: MessagesState):
    """LLM decides whether to call a tool or not"""

    trimmed = trim_messages(
        state["messages"],
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=MAX_CONTEXT_TOKENS,
        start_on="human",
    )

    response = llm.bind_tools(tools).invoke([SystemMessage(content=system_prompt)] + trimmed)
    return {
        "messages": [response]
    }


def build_messages(message: str, history: list[dict]) -> list[AnyMessage]:
    """The messages sent to the graph: the visible chat so far, plus the new user message.

    history is a list of {"role": "user" or "assistant", "content": text}. It has no tool calls
    or results, so the agent doesn't see those from earlier turns. Turns refused with
    SYSTEM_PROMPT_REPLY are left out. Shared by the app and the evals, so both behave the same.
    """
    messages = []
    for msg in history:
        if msg['role'] == 'user':
            messages.append(HumanMessage(content=msg['content']))
        elif msg['role'] == 'assistant':
            if SYSTEM_PROMPT_REPLY in str(msg['content']):
                messages[-1].name = "off_topic"
                messages.append(AIMessage(content=msg['content'], name="off_topic"))
            else:
                messages.append(AIMessage(content=msg['content']))
    messages.append(HumanMessage(content=message))

    return filter_messages(messages, exclude_names=["off_topic"])


def get_graph():
    builder = StateGraph(MessagesState)
    builder.add_node(call_assistant)
    builder.add_node(ToolNode(tools))
    builder.add_edge(START, "call_assistant")
    builder.add_conditional_edges(
        "call_assistant",
        tools_condition
    )
    builder.add_edge("tools", "call_assistant")
    graph = builder.compile()
    return graph

from langgraph.graph import StateGraph, MessagesState, START, END
from langchain.chat_models import init_chat_model
from langgraph.prebuilt.tool_node import ToolNode, tools_condition
from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.messages.utils import trim_messages, count_tokens_approximately

from prompts import get_system_prompt
from tools import get_matching_trials, get_clinical_trial
from config import API_GATEWAY_KEY, GATEWAY_URL, MAX_CONTEXT_TOKENS, MODEL

from utils.logger import get_logger


_logs = get_logger(__name__)


llm = init_chat_model(
    MODEL,
    base_url=GATEWAY_URL,
    api_key='any value',
    default_headers={"x-api-key": API_GATEWAY_KEY}
)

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

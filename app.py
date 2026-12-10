import time

from config import get_usage_tracker
from main import build_messages, get_graph

import warnings
warnings.filterwarnings("ignore", message=".*HTTP_422_UNPROCESSABLE_ENTITY.*")
import gradio as gr

from utils.logger import get_logger

_logs = get_logger(__name__)

graph = get_graph()

# Tool arguments that are safe to log: the others can hold the patient's description
LOGGED_ARGS = ("n_results", "trial_id")


def format_turn(tool_calls: list[dict], calls: int, cost: float | None, seconds: float) -> str:
    """The log line for one chat turn: tools called, LLM calls, cost and time. No patient details."""
    tools = []
    for call in tool_calls:
        args = ", ".join(f"{name}={call['args'][name]}" for name in LOGGED_ARGS if name in call["args"])
        tools.append(f"{call['name']}({args})")
    cost_text = f"${cost:.4f}" if cost is not None else "cost unknown"
    return f"App turn: tools=[{', '.join(tools)}] | {calls} calls, {cost_text} | {seconds:.1f}s"


def clinical_chat(message: str, history: list[dict]) -> str:
    messages = build_messages(message, history)

    # The tracker counts since the app started, so this turn is the difference
    tracker = get_usage_tracker()
    calls_before, cost_before = tracker.run_total()
    start = time.time()
    response = graph.invoke({"messages": messages})
    seconds = time.time() - start
    calls_after, cost_after = tracker.run_total()

    cost = None if cost_before is None or cost_after is None else cost_after - cost_before
    new_messages = response['messages'][len(messages):]
    tool_calls = [call for msg in new_messages for call in getattr(msg, "tool_calls", None) or []]
    _logs.info(format_turn(tool_calls, calls_after - calls_before, cost, seconds))

    return response['messages'][-1].text  # not .content, which can also hold thinking blocks

chat = gr.ChatInterface(
    fn=clinical_chat
)

if __name__ == "__main__":
    _logs.info('Launching clinical app...')
    try:
        chat.launch()
    except KeyboardInterrupt:
        _logs.info("Shutting down...")
    except Exception as e:
        _logs.error(f"Error: {e}")
    finally:
        chat.close()

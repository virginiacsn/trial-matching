"""Token and cost tracking for every LLM call.

config.get_llm attaches one shared LLMUsageTracker to every model it creates, so each call
(keywords, criteria, agent, judge) is logged with its tokens and cost, and runners can add
the run totals to their results. No project imports: config imports this module.
"""

import logging
import threading
from collections import defaultdict

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, LLMResult

logger = logging.getLogger(__name__)


def call_cost(model: str, input_tokens: int, output_tokens: int, prices: dict) -> float | None:
    """Cost in USD of one call, from prices in USD per million tokens: {model: (input, output)}.

    Matches the longest price key the model name starts with, so a dated id such as
    "claude-haiku-5-5-20261001" uses the "claude-haiku-5-5" price. None if no price is known.
    """
    keys = [key for key in prices if model.startswith(key)]
    if not keys:
        return None
    input_price, output_price = prices[max(keys, key=len)]
    return (input_tokens * input_price + output_tokens * output_price) / 1_000_000


class LLMUsageTracker(BaseCallbackHandler):
    """Callback that keeps LLM totals per model and logs them.

    Each call is logged at DEBUG; every `log_every` calls, a progress line at INFO; a single
    call costing more than `warn_cost_usd` is logged at WARNING. Thread-safe: match_trials
    calls the model from several threads at once.
    """

    def __init__(self, prices: dict[str, tuple[float, float]], log_every: int = 50,
                 warn_cost_usd: float = 0.01):
        super().__init__()
        self.prices = prices
        self.log_every = log_every
        self.warn_cost_usd = warn_cost_usd
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        """Forget all totals (for example between runs in one process)."""
        with self._lock:
            self.totals = defaultdict(lambda: {"calls": 0, "input_tokens": 0, "output_tokens": 0,
                                               "cost_usd": 0.0})

    def on_llm_end(self, response: LLMResult, **kwargs) -> None:
        try:
            generation = response.generations[0][0]
        except IndexError:
            return
        if not isinstance(generation, ChatGeneration) or not isinstance(generation.message, AIMessage):
            return
        message = generation.message
        usage = message.usage_metadata or {}
        model = (message.response_metadata.get("model_name")
                 or message.response_metadata.get("model") or "unknown")
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        cost = call_cost(model, input_tokens, output_tokens, self.prices)

        with self._lock:
            total = self.totals[model]
            total["calls"] += 1
            total["input_tokens"] += input_tokens
            total["output_tokens"] += output_tokens
            if cost is None or total["cost_usd"] is None:
                total["cost_usd"] = None
            else:
                total["cost_usd"] += cost
            calls, run_cost = self._run_calls_and_cost()

        cost_text = f"${cost:.5f}" if cost is not None else "cost unknown (no price)"
        run_text = f"${run_cost:.4f}" if run_cost is not None else "unknown"
        if cost is not None and cost > self.warn_cost_usd:
            logger.warning("Expensive LLM call %s: %d in / %d out, %s (over $%s)",
                           model, input_tokens, output_tokens, cost_text, self.warn_cost_usd)
        else:
            logger.debug("LLM call %s: %d in / %d out, %s | run total: %d calls, %s",
                         model, input_tokens, output_tokens, cost_text, calls, run_text)
        if calls % self.log_every == 0:
            logger.info("LLM usage: %d calls, %s", calls, run_text)

    def _run_calls_and_cost(self) -> tuple[int, float | None]:
        calls = sum(t["calls"] for t in self.totals.values())
        costs = [t["cost_usd"] for t in self.totals.values()]
        return calls, None if None in costs else sum(costs)

    def run_total(self) -> tuple[int, float | None]:
        """Calls and cost in USD so far, over all models. The cost is None if any price is unknown."""
        with self._lock:
            return self._run_calls_and_cost()

    def summary(self) -> dict:
        """Totals per model, for results files and the run journal. Empty if no calls were made."""
        with self._lock:
            return {model: {**total, "cost_usd": round(total["cost_usd"], 6)
                            if total["cost_usd"] is not None else None}
                    for model, total in self.totals.items()}

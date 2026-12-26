"""只根据本轮调用记录决策，不缓存工具结果。"""

from dataclasses import dataclass

from .state import AgentState, ModelCall
from .tools.registry import ToolRegistry


@dataclass(frozen=True)
class ExecutionPolicy:
    max_model_calls: int = 10
    max_tool_calls: int = 16

    max_parallel_tools: int = 3
    model_timeout_seconds: int = 120
    run_timeout_seconds: int = 180
    context_threshold: float = 0.65
    flush_interval_ms: int = 500
    max_corrections: int = 2

    def __post_init__(self):
        if not 0 < self.context_threshold <= 1 or not 0 <= self.max_corrections <= 2:
            raise ValueError("上下文阈值或输出纠正次数无效")
        if (
            self.max_tool_calls < 0
            or min(
                self.max_model_calls,
                self.max_parallel_tools,
                self.model_timeout_seconds,
                self.run_timeout_seconds,
                self.flush_interval_ms,
            )
            <= 0
        ):
            raise ValueError("执行预算无效")

    def final_call(self, state: AgentState) -> bool:
        return (
            len(state.model_calls) + 1 >= self.max_model_calls
            or len(state.tool_calls) >= self.max_tool_calls
        )

    def over_budget(self, state: AgentState, call: ModelCall) -> bool:
        return len(state.tool_calls) + len(call.requests) > self.max_tool_calls

    def repeats(
        self, state: AgentState, call: ModelCall, tools: ToolRegistry
    ) -> tuple[dict[str, str], bool]:
        """只比较相邻的完整只读批次，不跨写入或纠错复用结果。"""
        if len(state.model_calls) < 2:
            return {}, False
        previous = state.model_calls[-2]
        if (
            not previous.in_context
            or not previous.requests
            or not all(
                not req.error and tools.get(req.name).read_only
                for req in (*previous.requests, *call.requests)
            )
        ):
            return {}, False
        records = state.tool_calls[-len(previous.requests) :]
        matches = {}
        force = True
        for req in call.requests:
            for record in records:
                old = record.request
                if (
                    old.name == req.name
                    and old.args == req.args
                    and (
                        record.status == "SUCCEEDED"
                        or record.error_code == "DUPLICATE_REQUEST"
                    )
                ):
                    matches[req.id] = old.id
                    force &= record.error_code == "DUPLICATE_REQUEST"
                    break
        return matches, force and len(matches) == len(call.requests)

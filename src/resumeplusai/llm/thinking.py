"""仅接收三个适配器共同支持的供应商公开流字段。"""
from time import monotonic


def display_delta(chunk):
    choices = chunk.get("choices") or []
    if choices:
        value = (choices[0].get("delta") or {}).get("reasoning_content")
        if isinstance(value, str) and value:
            return value
    return None


class ThinkingClock:
    def __init__(self, result):
        self.result = result
        self.start = None

    def append(self, delta):
        if self.start is None:
            self.start = monotonic() - (self.result.thinking_duration_ms or 0)/1000
        self.result.thinking_content = (self.result.thinking_content or "") + delta
        self.tick()

    def tick(self):
        if self.start is not None:
            self.result.thinking_duration_ms = round((monotonic() - self.start) * 1000)

    def finish(self):
        self.tick()
        self.start = None

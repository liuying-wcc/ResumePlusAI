from langchain_deepseek import ChatDeepSeek

from .base import Adapter, UsageCapture


class DeepSeekAdapter(Adapter):
    headers = ("x-request-id", "x-ds-trace-id")

    def create(self):
        # 指定供应商，避免在使用自定义模型名时被推断为其他渠道。
        return Client(**self.options())


class Client(UsageCapture, ChatDeepSeek):
    pass

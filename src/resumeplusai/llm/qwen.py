from langchain_qwq import ChatQwen

from .base import Adapter, UsageCapture


class QwenAdapter(Adapter):
    headers = ("x-request-id", "x-dashscope-request-id")

    def create(self) -> ChatQwen:
        return Client(**self.options())


class Client(UsageCapture, ChatQwen):
    pass

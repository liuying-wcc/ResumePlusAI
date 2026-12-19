from langchain_openai import ChatOpenAI

from .base import Adapter, UsageCapture


class GlmAdapter(Adapter):
    headers = ("x-request-id", "x-log-id", "request-id")

    def create(self):
        return Client(**self.options())


class Client(UsageCapture, ChatOpenAI):
    def _get_request_payload(self, *args, **kwargs):
        payload = super()._get_request_payload(*args, **kwargs)
        if "max_completion_tokens" in payload:
            payload["max_tokens"] = payload.pop("max_completion_tokens")
        return payload

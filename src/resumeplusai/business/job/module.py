"""目标岗位业务插件：控制面只提供纯静态规则，岗位 JD / 求职意向走独立交替数据块注入。"""

from importlib.resources import files

from ...prompts.templates import ContextPair, job_context_pair

TOOL_NAMES: tuple[str, ...] = ()
INSTRUCTIONS = (
    files(__package__).joinpath("instructions.md").read_text(encoding="utf-8").strip()
)


def register_tools() -> None:
    pass


def enabled(req) -> bool:
    return req is None or (hasattr(req, "job") and hasattr(req, "basicIntent"))


def build_dependencies(req) -> dict[type, object]:
    return {}


def context_messages(req) -> list[ContextPair]:
    return [job_context_pair(getattr(req, "job", None), getattr(req, "basicIntent", None))]

from importlib import import_module
from importlib.resources import files

from .client import ResumeClient
from .workspace import ResumeWorkspace

TOOL_NAMES = ("read_resume", "read_resume_section", "edit_resume")
INSTRUCTIONS = (
    files(__package__).joinpath("instructions.md").read_text(encoding="utf-8").strip()
)


def register_tools() -> None:
    import_module(".tools", __package__)


def enabled(req) -> bool:
    # None 只用于估算当前入口默认的工具定义。实际执行仍由 Java 校验归属和活跃请求。
    return req is None or bool(
        (getattr(req, "userId", None) or 0) > 0
        and (getattr(req, "resumeId", None) or 0) > 0
        and getattr(req, "requestId", None)
    )


def build_dependencies(req) -> dict[type, object]:
    return {ResumeWorkspace: ResumeWorkspace(ResumeClient.from_request(req))}


def final_reminder(dependencies: dict[type, object]) -> str:
    workspace = dependencies.get(ResumeWorkspace)
    if workspace is not None and not workspace.suggestion_count:
        return "本轮未生成修改建议。如用户要求编辑简历，请如实说明未完成的修改。"
    return ""

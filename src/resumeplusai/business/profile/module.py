from importlib import import_module
from importlib.resources import files

from .client import ProfileClient

TOOL_NAMES = ("read_profile_items",)
INSTRUCTIONS = (
    files(__package__).joinpath("instructions.md").read_text(encoding="utf-8").strip()
)


def register_tools() -> None:
    import_module(".tools", __package__)


def enabled(req) -> bool:
    if req is None:
        return False
    return bool(
        getattr(req, "allowReadProfile", False)
        and (getattr(req, "userId", None) or 0) > 0
        and (getattr(req, "resumeId", None) or 0) > 0
        and getattr(req, "requestId", None)
    )


def build_dependencies(req) -> dict[type, object]:
    return {ProfileClient: ProfileClient.from_request(req)}

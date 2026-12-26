from importlib.resources import files

from ..business.registry import final_reminder, instructions

_ROOT = files(__package__)
_BASE = _ROOT.joinpath("system.md").read_text(encoding="utf-8").strip()
FINAL_PROMPT = "\n" + _ROOT.joinpath("final.md").read_text(encoding="utf-8").strip()


def system_prompt(request=None) -> str:
    return "\n\n".join(filter(None, (_BASE, instructions(request))))


def final_prompt(request, dependencies: dict[type, object]) -> str:
    return "\n".join(
        filter(None, (FINAL_PROMPT, final_reminder(request, dependencies)))
    )

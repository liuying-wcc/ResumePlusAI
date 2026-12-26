"""只发现应用内 business 包下有 module.py 的业务子包。"""

import importlib
import pkgutil
from functools import cache
from importlib.util import find_spec
from types import ModuleType

from ..agent.tools.registry import ToolRegistry, registry


@cache
def _modules() -> tuple[ModuleType, ...]:
    package = importlib.import_module(__package__)
    modules = []
    for item in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
        if not item.ispkg or item.name.startswith("_"):
            continue
        path = f"{__package__}.{item.name}.module"
        if find_spec(path) is not None:
            modules.append(importlib.import_module(path))
    return tuple(modules)


def _enabled(req):
    return (module for module in _modules() if module.enabled(req))


@cache
def discover_tools() -> None:
    registered = set()
    for module in _modules():
        module.register_tools()
        for name in module.TOOL_NAMES:
            if name in registered:
                raise ValueError(f"多个业务模块声明了相同工具 {name}")
            registry.get(name)  # 声明与实际注册不匹配时，启动即失败。
            registered.add(name)
    registry.freeze()


def tools_for(req, names: tuple[str, ...] | None = None) -> ToolRegistry:
    discover_tools()
    allowed = {name for module in _enabled(req) for name in module.TOOL_NAMES}
    return registry.scoped(allowed if names is None else allowed.intersection(names))


def build_dependencies(req) -> dict[type, object]:
    dependencies = {}
    if req is None:
        return dependencies
    for module in _enabled(req):
        for kind, service in module.build_dependencies(req).items():
            if kind in dependencies:
                raise ValueError(f"重复的业务依赖 {kind.__name__}")
            dependencies[kind] = service
    return dependencies


def instructions(req=None) -> str:
    return "\n\n".join(
        module.INSTRUCTIONS
        for module in _enabled(req)
        if getattr(module, "INSTRUCTIONS", "")
    )


def final_reminder(req, dependencies: dict[type, object]) -> str:
    reminders = []
    for module in _enabled(req):
        provide = getattr(module, "final_reminder", None)
        if provide and (text := provide(dependencies)):
            reminders.append(text)
    return "\n".join(reminders)

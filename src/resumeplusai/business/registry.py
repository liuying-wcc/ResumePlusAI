"""只发现应用内 business 包下有 module.py 的业务子包。

- 控制面（SystemMessage）：所有插件只通过 INSTRUCTIONS / instructions(req) 提供纯静态规则，严禁混入业务数据；
- 数据面（交替上下文消息对）：动态业务上下文（如岗位 JD）通过 context_messages(req) 独立返回，在对话中间按业务拆条注入；
- 工具面：启动阶段一次性静态注册并冻结（registry.freeze），运行时仅按启用插件返回稳定视图。
"""

import importlib
import pkgutil
from functools import cache
from importlib.util import find_spec
from types import ModuleType

from ..agent.messages import AssistantMessage, UserMessage
from ..agent.tools.registry import ToolRegistry, registry

ContextPair = tuple[UserMessage, AssistantMessage]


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
    """收集启用插件的控制面静态规则（严禁返回业务数据）。"""
    parts = []
    for module in _enabled(req):
        dynamic = getattr(module, "instructions", None)
        text = dynamic(req) if callable(dynamic) else getattr(module, "INSTRUCTIONS", "")
        if text and text.strip():
            parts.append(text.strip())
    return "\n\n".join(parts)


def context_messages(req) -> list[ContextPair]:
    """收集启用插件在对话中间独立注入的业务数据消息对（user 数据模板 + assistant 锚定回执）。"""
    if req is None:
        return []
    pairs: list[ContextPair] = []
    for module in _enabled(req):
        provide = getattr(module, "context_messages", None)
        if callable(provide):
            pairs.extend(provide(req))
    return pairs


def final_reminder(req, dependencies: dict[type, object]) -> str:
    reminders = []
    for module in _enabled(req):
        provide = getattr(module, "final_reminder", None)
        if provide and (text := provide(dependencies)):
            reminders.append(text)
    return "\n".join(reminders)

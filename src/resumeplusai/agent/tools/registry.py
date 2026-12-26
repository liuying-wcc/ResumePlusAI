"""函数声明是工具名、描述、参数协议与执行入口的唯一来源。"""

import inspect
import json
import re
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from types import UnionType
from typing import Union, get_args, get_origin, get_type_hints

from pydantic import BaseModel, ConfigDict, ValidationError, create_model

from ...core.contracts import ChatError
from .context import Correction, ToolContext
from .contracts import ToolRequest
from .definition import ToolDefinition


def result_model(fn):
    annotation = get_type_hints(fn).get("return")
    if get_origin(annotation) in (UnionType, Union):
        args = get_args(annotation)
        if len(args) == 2 and Correction in args:
            annotation = next(a for a in args if a is not Correction)
    if not inspect.isclass(annotation) or not issubclass(annotation, BaseModel):
        raise TypeError(f"{fn.__name__} 必须声明 Pydantic 返回模型，可附加 Correction")
    return annotation


def parameter_model(fn):
    hints = get_type_hints(fn, include_extras=True)
    params = list(inspect.signature(fn).parameters.values())
    if (
        not params
        or hints.get(params[0].name) is not ToolContext
        or params[0].kind
        not in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ):
        raise TypeError(f"{fn.__name__} 首参必须是 ToolContext")
    fields = {}
    for arg in params[1:]:
        if (
            arg.kind not in (arg.POSITIONAL_OR_KEYWORD, arg.KEYWORD_ONLY)
            or arg.name not in hints
            or hints[arg.name] is ToolContext
        ):
            raise TypeError(f"{fn.__name__} 参数定义无效: {arg.name}")
        fields[arg.name] = (
            hints[arg.name],
            ... if arg.default is arg.empty else arg.default,
        )
    # 唯一业务参数为 Pydantic 模型时，直接公开其字段，不额外嵌套 args。
    if len(fields) == 1:
        name, (annotation, default) = next(iter(fields.items()))
        if inspect.isclass(annotation) and issubclass(annotation, BaseModel):
            if default is not ... or annotation.model_config.get("extra") != "forbid":
                raise TypeError(f"{fn.__name__} 输入模型须为必填且禁止额外字段")
            return annotation, name
    return create_model(
        fn.__name__ + "Args",
        __config__=ConfigDict(extra="forbid", strict=True, validate_default=True),
        **fields,
    ), None


class ToolRegistry:
    def __init__(self):
        self._tools = {}
        self._schemas = None

    def tool(
        self,
        fn=None,
        *,
        name=None,
        title=None,
        read_only=False,
        parallel=False,
        summary=None,
        argument_limit=4096,
    ):
        def register(handler):
            if self._schemas is not None:
                raise RuntimeError("工具注册已关闭")
            key = handler.__name__ if name is None else name
            doc = inspect.getdoc(handler)
            if not inspect.iscoroutinefunction(handler) or not doc:
                raise TypeError(f"{key} 必须是有文档的异步函数")
            if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", key) or key in self._tools:
                raise ValueError(f"工具名称无效或重复: {key}")
            if not 1 <= argument_limit <= 65536:
                raise ValueError(f"{key} 参数长度上限无效")
            if summary is not None and not callable(summary):
                raise TypeError(f"{key} 结果摘要必须由函数生成")
            model, model_arg = parameter_model(handler)
            self._tools[key] = ToolDefinition(
                key,
                title or key,
                doc,
                model,
                result_model(handler),
                handler,
                read_only,
                parallel,
                model_arg,
                argument_limit,
                summary,
            )
            return handler

        return register if fn is None else register(fn)

    def get(self, name):
        return self._tools[name]

    def argument_limit(self, name):
        definition = self._tools.get(name)
        return definition.argument_limit if definition else 4096

    def freeze(self):
        if self._schemas is None:
            self._schemas = [definition.schema() for definition in self._tools.values()]

    def schemas(self):
        self.freeze()
        return deepcopy(self._schemas)

    def scoped(self, allowed: Iterable[str]) -> "ToolRegistry":
        """限制本轮的可见工具。请求解析和实际执行也必须使用同一份注册表。"""
        names = set(allowed)
        if names.difference(self._tools):
            raise ValueError("包含未注册的工具")
        # 冻结后共享定义；对外读取 schemas() 时才复制所选工具的协议。
        self.freeze()
        scoped = ToolRegistry()
        scoped._tools = {k: v for k, v in self._tools.items() if k in names}
        scoped._schemas = [s for s in self._schemas if s["function"]["name"] in names]
        return scoped


registry = ToolRegistry()
tool = registry.tool


def _validation_error(exc):
    # 只回填字段路径与错误分类。Pydantic 的 input、ctx 和额外字段名可能含私有数据。
    error = exc.errors(include_input=False, include_context=False, include_url=False)[0]
    kind = error["type"]
    location = error["loc"][:-1] if kind == "extra_forbidden" else error["loc"]
    field = "".join(
        f"[{key}]" if isinstance(key, int) else "." + key for key in location
    ).lstrip(".")
    suggestions = {
        "union_tag_invalid": "请使用工具定义中的类型。",
        "union_tag_not_found": "请提供工具定义要求的类型标识。",
        "missing": "补齐必填字段。",
        "extra_forbidden": "移除工具定义以外的字段。",
        "int_type": "使用整数，不要使用字符串。",
        "string_type": "使用字符串。",
        "literal_error": "按工具定义选择枚举值。",
        "list_type": "该字段应为数组。",
    }
    return {
        "code": "INVALID_ARGUMENT",
        "field": field or "arguments",
        "type": kind,
        "suggestion": suggestions.get(
            kind, "根据工具参数定义检查字段类型、取值和组合。"
        ),
    }


def parse_calls(parts, *, tools: ToolRegistry | None = None) -> list[ToolRequest]:
    tools = registry if tools is None else tools
    requests = []
    ids = set()
    rejected = False
    for index in sorted(parts):
        part = parts[index]
        uid = part.get("id")
        if not isinstance(uid, str) or not uid.strip() or len(uid) > 255 or uid in ids:
            raise ChatError("TOOL_ARGUMENT", "工具调用标识异常，无法关联结果")
        ids.add(uid)
        name = part.get("name", "")
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name):
            raise ChatError("TOOL_ARGUMENT", "工具名称格式异常")
        args, error = {}, None
        try:
            definition = tools.get(name)
            args = definition.parse(json.loads(part["args"] or "{}"))
        except KeyError:
            error = {
                "code": "UNKNOWN_TOOL",
                "suggestion": "请从本轮提供的工具中选择。",
            }
        except ValidationError as exc:
            error = _validation_error(exc)
        except (ValueError, TypeError, RecursionError):
            error = {
                "code": "INVALID_JSON",
                "suggestion": "请重新生成完整、合法的 JSON 参数对象。",
            }
        rejected |= error is not None
        requests.append(ToolRequest(uid, name, args, index, error))
    if rejected:
        # 整批不执行；保留请求 ID 配对，拒绝参数的原始内容不写入快照。
        feedback = {
            "code": "BATCH_REJECTED",
            "suggestion": "同批存在错误，全部工具均未执行。请按需重新请求。",
        }
        return [r if r.error else replace(r, error=feedback) for r in requests]
    return requests

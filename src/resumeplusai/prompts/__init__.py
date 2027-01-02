"""分层提示词装配器：公共基座（L0 安全宪法 + L1 通用方法论）+ 各任务独立系统提示词（L2 纯静态规则）。"""

from importlib.resources import files

from ..business.registry import final_reminder, instructions

_ROOT = files(__package__)


def _read(relative_path: str) -> str:
    return _ROOT.joinpath(relative_path).read_text(encoding="utf-8").strip()


COMMON_SAFETY = _read("common/safety.md")
COMMON_METHODOLOGY = _read("common/methodology.md")
_TASK_RESUME_CHAT = _read("tasks/resume_chat.md")
_TASK_INTENT_ROUTER = _read("tasks/intent_router.md")
_TASK_RECOMMEND_BASE = _read("tasks/recommend_base.md")
FINAL_PROMPT = "\n" + _read("final.md")


def resume_chat_system_prompt(request=None) -> str:
    """编辑器 AI 助手对话控制面系统提示词（100% 纯静态规则，严禁混入业务数据）。"""
    return "\n\n".join(
        filter(
            None,
            (
                COMMON_SAFETY,
                COMMON_METHODOLOGY,
                _TASK_RESUME_CHAT,
                instructions(request),
            ),
        )
    )


# 兼容既有上下文估算模块引用
system_prompt = resume_chat_system_prompt


def intent_router_system_prompt() -> str:
    """前置语义意图路由器系统提示词（公共安全宪法 + 路由专属任务指令）。"""
    return f"{COMMON_SAFETY}\n\n{_TASK_INTENT_ROUTER}"


def recommend_system_prompt(module_label: str, module_instruction: str) -> str:
    """新建简历 AI 分步推荐系统提示词（公共安全宪法 + 通用方法论 + 推荐总则 + 模块专属规则，零业务数据）。"""
    return "\n\n".join(
        (
            COMMON_SAFETY,
            COMMON_METHODOLOGY,
            _TASK_RECOMMEND_BASE,
            f"## 当前步骤模块：{module_label}\n\n{module_instruction.strip()}",
        )
    )


def final_prompt(request, dependencies: dict[type, object]) -> str:
    return "\n".join(
        filter(None, (FINAL_PROMPT, final_reminder(request, dependencies)))
    )

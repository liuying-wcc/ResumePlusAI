"""分步推荐 9 大标准模块独立规则与按业务拆条的交替上下文拼装器。"""

from ...prompts import recommend_system_prompt
from ...prompts.templates import (
    ContextPair,
    confirmed_modules_pair,
    job_context_pair,
    profile_materials_pair,
)
from ...schema.dto import RecommendStepRequest
from ..resume.schemas import LABELS

_MODULE_INSTRUCTIONS: dict[str, str] = {
    "BASIC": (
        "你的任务是根据目标岗位说明（JD）生成精准的「求职意向」（position / city / salary / status）。\n"
        "- position 应直接贴合目标岗位核心职级与方向；\n"
        "- city 优先采用岗位工作城市，若岗位未写明则留空；\n"
        "- salary 仅在 JD 给出合理范围时填写，否则留空；\n"
        "- 绝不虚构或猜测姓名、手机号、邮箱等个人隐私信息。"
    ),
    "EDU": (
        "你的任务是从用户基础简历的「教育经历」素材中筛选并整理最匹配目标岗位的条目：\n"
        "- 严禁篡改学校、专业、学历、时间、GPA 与排名等事实；\n"
        "- 主修课程（courses）可按目标岗位相关度精简排序，保留真实课程；\n"
        "- 按时间倒序输出，每条给出简洁入选理由。"
    ),
    "WORK": (
        "你的任务是从用户基础简历的「工作经历」素材中精选最契合目标岗位的经历，并对职责与成果要点（bullets）做高质量定制润色：\n"
        "- 严禁虚构公司、职位、时间、项目事实或量化数字；\n"
        "- 保留每条原 bullet 的 id（如有），用 STAR 法则与强动词凸显与 JD 强相关的技术难点和成果；\n"
        "- 对与 JD 高度匹配的要点设 selected=true，次要或弱相关要点可设 selected=false 供用户自主勾选；\n"
        "- techStack 仅从该经历真实涉及的技术栈中提炼并前置 JD 关键词。"
    ),
    "INTERN": (
        "你的任务是从用户基础简历的「实习经历」素材中筛选并润色最匹配目标岗位的条目：\n"
        "- 严禁虚构公司、职位、时间或成果数字；\n"
        "- 保留原 bullet 的 id（如有），突出在实习期间独立承担的工程落地与业务价值；\n"
        "- 对高度契合 JD 的要点设 selected=true，次要要点可设 selected=false。"
    ),
    "PROJECT": (
        "你的任务是从用户基础简历的「项目经历」素材中挑选最能证明胜任目标岗位的项目，并定制优化项目亮点（highlights）：\n"
        "- 严禁虚构项目名称、角色、时间、技术栈、链接或性能指标；\n"
        "- 完整保留合法公开链接 link；\n"
        "- 保留原 highlight 的 id（如有），按 JD 关注点突出架构设计、核心攻关与结果，标明 selected 建议；\n"
        "- 结合前序已确认的工作/实习经历避免表述重复，形成互补证据链。"
    ),
    "OPENSOURCE": (
        "你的任务是从用户基础简历的「开源贡献」素材中筛选与目标岗位技术栈最相关的条目，并润色贡献说明（description）：\n"
        "- 严禁虚构仓库名、日期或链接；完整保留原 projectUrl 与 contributionUrl；\n"
        "- 精炼描述解决的核心问题、技术实现与社区影响。"
    ),
    "HONORS": (
        "你的任务是从用户基础简历的「荣誉与证书」素材中筛选对目标岗位最有含金量的条目：\n"
        "- 优先保留技术竞赛、权威专业认证、奖学金与高辨识度荣誉；\n"
        "- 严禁虚构任何奖项或证书，适当合并精简排版。"
    ),
    "SKILL": (
        "你的任务是综合用户的「专业技能」素材、前序已确认经历/项目中真实出现的技术栈以及目标岗位 JD，整理一份结构清晰、层次分明的专业技能清单：\n"
        "- 仅整合用户素材与前序已确认模块中真实具备的技能，严禁为了迎合 JD 凭空添加用户未掌握的技术；\n"
        "- 按技术域分组并前置 JD 核心关键词（如「熟练掌握……」「熟悉……」），语言精炼无水分；\n"
        "- 可输出 1 条结构化总览或按主题拆为多条条目。"
    ),
    "SUMMARY": (
        "这是新建简历推荐的最后一步。你的任务是通读用户前序已确认的完整简历内容与目标岗位 JD（以及可选的个人总结底稿），撰写 1 条高契合度、精炼有力的「个人总结」：\n"
        "- 严格基于前序已确认模块中的真实经历、项目、技能与成果进行提炼，绝不编造任何未出现的新数据或新头衔；\n"
        "- 3–4 句（约 120–200 字），直击目标岗位最看重的胜任力、标志性战绩与核心优势；\n"
        "- 避免「热爱学习、踏实肯干」等空话套话。"
    ),
}


def build_system_prompt(module_type: str) -> str:
    """控制面系统提示词：L0 公共安全宪法 + L1 通用方法论 + L2 推荐总则 + 模块专属规则（零业务数据）。"""
    label = LABELS.get(module_type, module_type)
    return recommend_system_prompt(label, _MODULE_INSTRUCTIONS[module_type])


def build_context_pairs(req: RecommendStepRequest) -> list[ContextPair]:
    """数据面按业务拆条的独立交替消息对：目标岗位 → 前序已确认模块 → 当前模块脱敏素材。"""
    label = LABELS.get(req.moduleType, req.moduleType)
    pairs: list[ContextPair] = [job_context_pair(req.job)]
    confirmed = confirmed_modules_pair(req.confirmedModules, LABELS)
    if confirmed is not None:
        pairs.append(confirmed)
    materials = profile_materials_pair(req.moduleType, label, req.materials)
    if materials is not None:
        pairs.append(materials)
    return pairs


def build_task_prompt(req: RecommendStepRequest) -> str:
    """最后一条纯净任务触发句（不含混杂的原始业务数据块）。"""
    label = LABELS.get(req.moduleType, req.moduleType)
    return f"请基于以上业务材料生成「{label}」模块的高质量定制推荐结果，严格输出符合要求的 JSON。"

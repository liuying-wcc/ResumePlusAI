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

_COMMON_COPY_STYLE = (
    "\n【表达与输出铁律】\n"
    "- 整体说明 rationale 控制在 1–2 句、45 字以内，直接给出核心筛选思路；不要罗列未入选条目名称；\n"
    "- 每条入选条目的 reason 控制在 25 字以内（如「匹配要点：Java 并发、缓存与异步链路」）；\n"
    "- 全部面向求职者的中文说明必须自然通俗，禁止出现「JD」「上下文」「Token」「Schema」「卡片」等工程术语，改用「岗位要求」「已有经历」等日常表达。"
)

_MODULE_INSTRUCTIONS: dict[str, str] = {
    "BASIC": (
        "你的任务是根据目标岗位说明生成精准的「求职意向」（position / city / salary / status）。\n"
        "- position 直接贴合目标岗位核心方向；city / salary 优先沿用岗位字段，无则留空；\n"
        "- 绝不虚构姓名、手机号、邮箱等个人隐私信息。" + _COMMON_COPY_STYLE
    ),
    "EDU": (
        "你的任务是从用户基础简历的「教育经历」素材中整理匹配条目：\n"
        "- 严禁篡改学校、专业、学历、时间、GPA 与排名等事实；\n"
        "- 按最高学历与时间倒序输出。" + _COMMON_COPY_STYLE
    ),
    "WORK": (
        "你的任务是从用户基础简历的「工作经历」素材中精选与目标岗位契合的经历，区分轻重缓急并润色要点：\n"
        "- 严禁虚构公司、职位、时间、项目事实或量化数字；\n"
        "- 【只输出真正建议写入简历的经历】：与目标岗位明显偏离、不建议写入的弱相关经历直接不输出；\n"
        "- 【区分主次与篇幅配额】：将与岗位核心要求高度重合的经历标为 priority='primary'（排在最前，保留 3–4 条高密度 STAR 成果要点）；"
        "仅部分维度相关的经历标为 priority='secondary'（排在其后，主动压缩为 1–2 条最相关的精炼要点）；\n"
        "- 每条经历中只输出建议保留的要点（selected=true），不要输出建议删去的凑数要点；保留原 bullet 的 id（如有）；\n"
        "- 工作经历侧重岗位核心职责与业务结果，为后续项目经历留出底层架构深挖空间，避免重复；\n"
        "- techStack 仅保留该经历真实涉及的技术（不加无意义版本号），并将岗位核心关键词放前排。"
        + _COMMON_COPY_STYLE
    ),
    "INTERN": (
        "你的任务是从用户基础简历的「实习经历」素材中精选与目标岗位契合的经历，区分轻重缓急并润色要点：\n"
        "- 严禁虚构公司、职位、时间或成果数字；\n"
        "- 【只输出真正建议写入简历的经历】：与目标岗位明显偏离的弱相关实习直接不输出；\n"
        "- 【区分主次与篇幅配额】：核心匹配的实习标为 priority='primary'（排最前，保留 2–4 条高密度要点）；"
        "辅助加分的实习标为 priority='secondary'（排其后，主动压缩为 1–2 条最相关要点）；\n"
        "- 每条实习中只输出建议保留的要点（selected=true），不输出建议删去的要点；保留原 bullet 的 id（如有）；\n"
        "- 实习经历侧重整体职责与落地结果，为后续「项目经历」留出技术细节展开空间，避免与项目大段重复；\n"
        "- techStack 仅从真实技术栈中提炼（不加无意义版本号）并前置岗位核心关键词。"
        + _COMMON_COPY_STYLE
    ),
    "PROJECT": (
        "你的任务是从用户基础简历的「项目经历」素材中挑选最能证明胜任目标岗位的项目，区分轻重缓急并定制亮点：\n"
        "- 严禁虚构项目名称、角色、时间、技术栈、链接或性能指标；完整保留合法公开链接 link；\n"
        "- 【只输出真正建议写入简历的项目】：偏离岗位主轴的弱相关项目直接不输出；\n"
        "- 【区分主次与篇幅配额】：最能直击岗位核心要求的 1–2 个主力项目标为 priority='primary'（排在最前，保留 3–4 条深度架构/攻关/结果亮点）；"
        "可作为工程广度补充的项目标为 priority='secondary'（排其后，主动压减为 1–2 条与岗位最相关的精炼亮点）；\n"
        "- 每个项目中只输出建议保留的亮点（selected=true），不输出建议删去的亮点；保留原 highlight 的 id（如有）；\n"
        "- 结合前序已确认的工作/实习经历去重互补，避免把实习描述原样复制到项目亮点中；\n"
        "- techStack 仅保留项目真实技术（不加无意义版本号）并前置岗位核心关键词。"
        + _COMMON_COPY_STYLE
    ),
    "OPENSOURCE": (
        "你的任务是从用户基础简历的「开源贡献」素材中筛选与目标岗位相关的条目并精炼说明：\n"
        "- 严禁虚构仓库名、日期或链接；完整保留原 projectUrl 与 contributionUrl。"
        + _COMMON_COPY_STYLE
    ),
    "HONORS": (
        "你的任务是从用户基础简历的「荣誉与证书」素材中筛选高含金量条目，严禁虚构任何奖项。"
        + _COMMON_COPY_STYLE
    ),
    "SKILL": (
        "你的任务是将用户的「专业技能」知识库与前序已确认经历/项目中真实用到的技术，按目标岗位考察权重重组为一份重点突出、层次清晰的技能清单：\n"
        "- 【严格事实底座】：仅整合基础技能库与前序已确认模块中真实具备的技术，严禁为了迎合岗位凭空写入用户未掌握的技能；\n"
        "- 【按岗位权重重新分组与排序】：不要机械照搬基础技能库的旧顺序，重新整理为 3–4 组（每组填写简短组名 name 与纯净技能正文 content，体现「熟练掌握 / 熟悉 / 了解」分层）；"
        "**正文 content 只写具体技能描述，严禁在正文开头重复再写一遍组名 name**；"
        "将岗位最核心的技术域标为 priority='primary' 置顶，工程交付或跨方向加分项标为 priority='secondary' 精简后置；技术名词不加无意义版本号；\n"
        "- 【岗位技能缺口提醒】：若岗位核心要求中明确强调了某项关键技术（如特定中间件/框架），但用户基础技能库与前序已确认经历中均未体现，请将其填入 missingSkills（最多 5 个简短词），**绝不写入正文 items**；如无明显缺口则留空列表。"
        + _COMMON_COPY_STYLE
    ),
    "SUMMARY": (
        "你的任务是结合用户前序已确认内容与目标岗位，撰写 1 条精炼有力的「个人总结」，严禁虚构事实。"
        + _COMMON_COPY_STYLE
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

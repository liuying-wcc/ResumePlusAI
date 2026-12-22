from importlib.resources import files

SYSTEM_PROMPT = (
    files(__package__).joinpath("system.md").read_text(encoding="utf-8").strip()
)

FINAL_PROMPT = """
现在是本轮最后一次回答，不允许再请求工具。请根据本轮已经取得的材料直接回答。
若依据不足，明确指出缺少的内容，不能假装已经读取，也不能编造事实。"""

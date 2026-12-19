from functools import lru_cache
from hashlib import sha256
import logging
from pathlib import Path

from tokenizers import Tokenizer

from ..core.exceptions import ChatError

TOKENIZER_FILE = Path(__file__).resolve().parents[3] / ".local" / "deepseek-v4.json"
TOKENIZER_HASH = "89085f12ef79460ac5f66d1119325ddfc694b4ab209d80bbd81d35f081dc9614"


@lru_cache(maxsize=1)
def _deepseek_tokenizer():
    try:
        raw = TOKENIZER_FILE.read_bytes()
        if sha256(raw).hexdigest() != TOKENIZER_HASH:
            raise ValueError("unexpected tokenizer digest")
        # tokenizers 1.x 起由编译后的分词器提供 encode，Tokenizer 本身只负责加载与编辑配置。
        return Tokenizer.from_str(raw.decode("utf-8")).compile()
    except Exception as exc:
        logging.warning("DeepSeek tokenizer unavailable, using byte budget (%s)", type(exc).__name__)
        return None


def estimate(config, *texts):
    # 分词器只统计正文，消息模板另留空间。最终使用量以本次响应为准。
    if config.provider == "DEEPSEEK" and config.model in {"deepseek-flash", "deepseek-v4-pro"}:
        tokenizer = _deepseek_tokenizer()
        if tokenizer is not None:
            return 32 + sum(len(tokenizer.encode(t, add_special_tokens=False).ids) + 16 for t in texts)
    return 32 + sum(len(t.encode("utf-8")) + 16 for t in texts)


def validate(config, *texts):
    if estimate(config, *texts) + config.output > config.limit:
        raise ChatError("CONTEXT_LIMIT", "输入超过模型容量，请缩短内容")

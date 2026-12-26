import unicodedata

from markdown_it import MarkdownIt
from markdown_it.common.utils import isMdAsciiPunct, isPunctChar, isWhiteSpace
from markdown_it.parser_inline import ParserInline
from markdown_it.rules_inline.state_inline import Scanned, StateInline
from markdownify import markdownify


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3400 <= code <= 0x4DBF
        or 0x4E00 <= code <= 0x9FFF
        or 0xF900 <= code <= 0xFAFF
        or 0x3040 <= code <= 0x30FF
        or 0xAC00 <= code <= 0xD7AF
    )


def _is_cjk_punct(char: str) -> bool:
    code = ord(char)
    return (
        (0x3000 <= code <= 0x303F or 0xFF01 <= code <= 0xFF60 or 0xFE30 <= code <= 0xFE6F)
        and unicodedata.category(char).startswith("P")
    )


class _CjkFriendlyStateInline(StateInline):
    """允许中文或全角标点紧贴 `*` / `**` 时正常闭合，避免 `**技术栈：**FastAPI` 往返转义。"""

    def scanDelims(self, start: int, canSplitWord: bool) -> Scanned:
        scanned = super().scanDelims(start, canSplitWord)
        if self.src[start] != "*":
            return scanned
        pos = start + scanned.length
        last_char = self.src[start - 1] if start > 0 else " "
        next_char = self.src[pos] if pos < self.posMax else " "
        last_ws = isWhiteSpace(ord(last_char))
        next_ws = isWhiteSpace(ord(next_char))
        last_punct = isMdAsciiPunct(ord(last_char)) or isPunctChar(last_char)
        next_punct = isMdAsciiPunct(ord(next_char)) or isPunctChar(next_char)
        can_open = scanned.can_open or (
            not next_ws
            and next_punct
            and (_is_cjk(last_char) or _is_cjk_punct(next_char))
        )
        can_close = scanned.can_close or (
            not last_ws
            and last_punct
            and (_is_cjk(next_char) or _is_cjk_punct(last_char))
        )
        return Scanned(can_open, can_close, scanned.length)


class _CjkFriendlyParserInline(ParserInline):
    def parse(self, src, md, env, tokens):
        state = _CjkFriendlyStateInline(src, md, env, tokens)
        self.tokenize(state)
        for rule in self.ruler2.getRules(""):
            rule(state)
        return state.tokens


# 只生成编辑器支持的标签，链接、图片和原始 HTML 作为文字显示。
_renderer = MarkdownIt("commonmark", {"html": False, "breaks": True})
_renderer.inline = _CjkFriendlyParserInline()
_renderer.disable(
    ["link", "image", "autolink", "code", "backticks", "fence", "hr", "reference"]
)


def markdown(html: str) -> str:
    return markdownify(
        html, heading_style="ATX", bullets="-", strip=["a", "img"], escape_misc=False
    ).strip()


def html(text: str) -> str:
    return _renderer.render(text).strip().replace("<br />\n", "<br>")

from markdown_it import MarkdownIt
from markdownify import markdownify

# 只生成编辑器支持的标签，链接、图片和原始 HTML 作为文字显示。
_renderer = MarkdownIt("commonmark", {"html": False, "breaks": True}).disable(
    ["link", "image", "autolink", "code", "backticks", "fence", "hr", "reference"]
)


def markdown(html: str) -> str:
    return markdownify(
        html, heading_style="ATX", bullets="-", strip=["a", "img"], escape_misc=False
    ).strip()


def html(text: str) -> str:
    return _renderer.render(text).strip().replace("<br />\n", "<br>")

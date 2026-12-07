"""Display Agent Markdown with browser URLs for referenced raster images."""

from functools import cache
from html import escape
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote
from uuid import uuid4

from nicegui import app, ui

from .. import shared
from ..agent_attachments import IMAGE_SUFFIXES
from ..agent_panels import resolve_path
from .common import file_url


@cache
def _local_image_url(path):
    # Publish the referenced file instead of mounting its entire parent directory.
    return app.add_static_file(local_file=path, url_path=f"/agent-image/{uuid4().hex}",
                               max_cache_age=0)


def _image_url(src, cwd):
    value = unquote(src).replace("\\", "/")
    if value.startswith(("//", "/files/", "/workspace-file/", "/_nicegui/")):
        return None
    if re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*:", value) and not re.match(r"^[a-zA-Z]:/", value):
        return None
    if Path(value).suffix.lower() not in IMAGE_SUFFIXES:
        return None
    if shared.SERVER and shared.current_account() is None:
        return None
    try:
        path = resolve_path(value, cwd=cwd)
        if not shared.SERVER and not Path(value).is_absolute() and not path.is_relative_to(shared.workspace_root()):
            return None
        if path.suffix.lower() in IMAGE_SUFFIXES and path.is_file():
            return file_url(path) if shared.SERVER else _local_image_url(path)
    except (OSError, ValueError, RuntimeError):
        pass
    return None


class _ImageTags(HTMLParser):
    def __init__(self, html, cwd):
        super().__init__()
        self.cwd = cwd
        self.offsets = [0, *(match.end() for match in re.finditer("\n", html))]
        self.replacements = []

    def handle_starttag(self, tag, attrs):
        if tag != "img":
            return
        src = next((value for name, value in attrs if name == "src"), None)
        if not src or not (url := _image_url(src, self.cwd)):
            return
        markup = " ".join(name if value is None else f'{name}="{escape(url if name == "src" else value)}"'
                          for name, value in attrs)
        line, column = self.getpos()
        start = self.offsets[line - 1] + column
        self.replacements.append((start, start + len(self.get_starttag_text()), f"<img {markup}>"))


class AgentMarkdown(ui.markdown):
    """Resolve image paths after Markdown parsing and keep client sanitization."""

    def __init__(self, content: str, *, cwd: Path | None = None):
        self._cwd = cwd
        super().__init__(content)

    def _handle_content_change(self, content):
        super()._handle_content_change(content)
        html = self._props["innerHTML"]
        if "<img" not in html.lower():
            return
        images = _ImageTags(html, self._cwd)
        try:
            images.feed(html)
            images.close()
        except AssertionError:
            return  # Leave malformed markup for the normal sanitizer.
        for start, stop, markup in reversed(images.replacements):
            html = html[:start] + markup + html[stop:]
        self._props["innerHTML"] = html

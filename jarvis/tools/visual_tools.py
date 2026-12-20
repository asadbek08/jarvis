"""Inline interactive HTML visual generator for JARVIS HUD chat bubbles (Orca-style)."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec

_MAX_HTML_BYTES = 512 * 1024

_THEME_AND_RESIZE_SNIPPET = """
<style id="jarvis-visual-tokens">
  :root {
    --background: #0b1220;
    --foreground: #e6eefb;
    --card: #111b2e;
    --card-foreground: #e6eefb;
    --muted: #18253d;
    --muted-foreground: #8fa6c8;
    --border: rgba(125, 195, 255, 0.18);
    --accent: #38bdf8;
    --accent-foreground: #06101c;
    --primary: #38bdf8;
    --primary-foreground: #06101c;
    --radius: 10px;
    --chart-1: #38bdf8;
    --chart-2: #34d399;
    --chart-3: #f59e0b;
    --chart-4: #a78bfa;
    --chart-5: #fb7185;
    color-scheme: dark;
  }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--background);
    color: var(--foreground);
    font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    font-size: 14px;
    line-height: 1.5;
  }
</style>
<script id="jarvis-visual-resize">
(function(){
  function postH(){
    var h = Math.max(
      document.body ? document.body.scrollHeight : 0,
      document.documentElement ? document.documentElement.scrollHeight : 0
    );
    if (h > 40 && window.parent && window.parent !== window) {
      window.parent.postMessage({ type: 'jarvis-visual-height', src: location.pathname, height: Math.min(h + 8, 920) }, '*');
    }
  }
  window.addEventListener('load', function(){ postH(); setTimeout(postH, 120); setTimeout(postH, 400); });
  if (typeof ResizeObserver !== 'undefined') {
    window.addEventListener('DOMContentLoaded', function(){
      if (document.body) new ResizeObserver(postH).observe(document.body);
    });
  }
})();
</script>
""".strip()


def _wrap_visual_html(raw_html: str, title: str) -> str:
    content = (raw_html or "").strip()
    if "<html" not in content.lower():
        content = (
            "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n"
            f"<meta charset=\"utf-8\" /><meta name=\"viewport\" content=\"width=device-width,initial-scale=1\" />\n"
            f"<title>{title}</title>\n{_THEME_AND_RESIZE_SNIPPET}\n</head>\n<body>\n"
            f"<div style=\"padding:14px;\">{content}</div>\n</body>\n</html>\n"
        )
    elif "jarvis-visual-resize" not in content:
        if "</head>" in content.lower():
            idx = content.lower().index("</head>")
            content = content[:idx] + "\n" + _THEME_AND_RESIZE_SNIPPET + "\n" + content[idx:]
        else:
            content = _THEME_AND_RESIZE_SNIPPET + "\n" + content
    return content


def register_visual_tools(registry: ToolRegistry, settings: JarvisSettings) -> None:
    def create_inline_visual(
        title: str,
        html: str,
        filename: str = "",
        height: int = 380,
    ) -> ToolResult:
        clean_title = (title or "Interactive Visual").strip().replace('"', "'")[:120]
        if not (html or "").strip():
            return ToolResult(ok=False, output="HTML content cannot be empty.")

        wrapped = _wrap_visual_html(html, clean_title)
        raw_bytes = wrapped.encode("utf-8")
        if len(raw_bytes) > _MAX_HTML_BYTES:
            return ToolResult(
                ok=False,
                output=f"Visual HTML exceeds 512 KB limit ({len(raw_bytes)} bytes).",
            )

        base = re.sub(r"[^a-zA-Z0-9._-]+", "-", (filename or clean_title).lower()).strip("-.") or "visual"
        if base.endswith(".html"):
            base = base[:-5]
        fname = f"{base[:48]}-{uuid.uuid4().hex[:6]}.html"
        vis_dir = settings.outputs_dir / "visuals"
        vis_dir.mkdir(parents=True, exist_ok=True)
        dest = vis_dir / fname
        dest.write_bytes(raw_bytes)

        rel_file = f"visuals/{fname}"
        web_url = f"/outputs/{rel_file}"
        directive = f'::jarvis-visual{{file="{rel_file}" title="{clean_title}"}}'
        return ToolResult(
            ok=True,
            output=(
                f"Inline visual created at `{dest}` ({len(raw_bytes)} bytes).\n"
                f"Include this exact line in your final reply to render it inline inside the chat:\n\n"
                f"{directive}"
            ),
            data={
                "kind": "visual",
                "title": clean_title,
                "file": rel_file,
                "path": str(dest),
                "web_url": web_url,
                "height": max(160, min(900, int(height or 380))),
                "directive": directive,
            },
        )

    registry.register(
        ToolSpec(
            name="create_inline_visual",
            description=(
                "Create a self-contained interactive HTML chart, diagram, table, report, or UI mockup "
                "that renders directly inline inside the JARVIS chat bubble (Orca-style). "
                "DO NOT use this for MCQ quizzes or flashcards — always use `generate_mcqs` or `generate_flashcards` "
                "so JARVIS opens its full-screen interactive Study Modal. "
                "Put the returned `::jarvis-visual{...}` line on its own line in your final reply."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "title": {"type": "string", "description": "Short descriptive title for the visual."},
                    "html": {
                        "type": "string",
                        "description": "Self-contained HTML (styles, inline SVG/Canvas/JS) using semantic CSS vars.",
                    },
                    "filename": {"type": "string", "description": "Optional short filename slug."},
                    "height": {"type": "integer", "description": "Initial frame height in px (default 380)."},
                },
                "required": ["title", "html"],
            },
            handler=create_inline_visual,
            category="web",
            risk_level="low",
        )
    )

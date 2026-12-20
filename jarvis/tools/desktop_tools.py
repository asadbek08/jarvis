"""Desktop GUI automation, clipboard, screenshot capture, and free vision-model screen inspection."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.parse
from pathlib import Path

from jarvis.config import JarvisSettings
from jarvis.llm.openrouter_pool import OpenRouterFreePool
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec

_GIO_PORTAL_SCREENSHOT_SCRIPT = r"""
import json, sys
import gi
from gi.repository import Gio, GLib

timeout_s = int(sys.argv[1])
token = sys.argv[2]

bus = Gio.bus_get_sync(Gio.BusType.SESSION, None)
sender = bus.get_unique_name().lstrip(":").replace(".", "_")
expected_path = f"/org/freedesktop/portal/desktop/request/{sender}/{token}"

loop = GLib.MainLoop()
state = {"code": 99, "uri": "", "done": False}

def on_response(conn, sender_name, object_path, interface_name, signal_name, params):
    code, results = params.unpack()
    state["code"] = int(code)
    state["uri"] = str(results.get("uri", ""))
    state["done"] = True
    if loop.is_running():
        loop.quit()

sub_ids = [
    bus.signal_subscribe(
        "org.freedesktop.portal.Desktop",
        "org.freedesktop.portal.Request",
        "Response",
        expected_path,
        None,
        Gio.DBusSignalFlags.NONE,
        on_response,
    )
]

opts = {
    "handle_token": GLib.Variant("s", token),
    "interactive": GLib.Variant("b", False),
}
reply = bus.call_sync(
    "org.freedesktop.portal.Desktop",
    "/org/freedesktop/portal/desktop",
    "org.freedesktop.portal.Screenshot",
    "Screenshot",
    GLib.Variant("(sa{sv})", ("", opts)),
    GLib.VariantType("(o)"),
    Gio.DBusCallFlags.NONE,
    10000,
    None,
)
actual_path = reply.unpack()[0]
if actual_path != expected_path and not state["done"]:
    sub_ids.append(
        bus.signal_subscribe(
            "org.freedesktop.portal.Desktop",
            "org.freedesktop.portal.Request",
            "Response",
            actual_path,
            None,
            Gio.DBusSignalFlags.NONE,
            on_response,
        )
    )

if not state["done"]:
    GLib.timeout_add_seconds(timeout_s, lambda: (loop.quit(), False)[1])
    loop.run()

for sid in sub_ids:
    bus.signal_unsubscribe(sid)

print(json.dumps(state))
"""


def _find_gi_python() -> str | None:
    """Return a Python interpreter with PyGObject (gi.repository.Gio) available."""
    candidates = [sys.executable, "/usr/bin/python3", shutil.which("python3") or ""]
    seen: set[str] = set()
    for py in candidates:
        if not py or py in seen or not Path(py).exists():
            continue
        seen.add(py)
        try:
            chk = subprocess.run(
                [py, "-c", "from gi.repository import Gio, GLib"],
                capture_output=True,
                timeout=3,
            )
            if chk.returncode == 0:
                return py
        except Exception:
            continue
    return None


def _capture_via_xdg_portal(dest: Path, timeout: int = 45) -> Path | None:
    """Capture a full Wayland screenshot via XDG Desktop Portal on a single persistent D-Bus connection.

    Keeping the caller's unique D-Bus bus connection alive until Response arrives ensures:
    1) GNOME saves the user's one-time 'Allow' consent permanently in xdg-desktop-portal, so every
       subsequent screenshot runs silently in <150ms with zero prompts.
    2) Unicast org.freedesktop.portal.Request::Response signals are never dropped.
    """
    gi_py = _find_gi_python()
    if not gi_py:
        return None

    token = f"jarvis_{int(time.time() * 1000)}_{os.getpid()}"
    proc = subprocess.run(
        [gi_py, "-c", _GIO_PORTAL_SCREENSHOT_SCRIPT, str(timeout), token],
        capture_output=True,
        text=True,
        timeout=timeout + 5,
    )
    if proc.returncode != 0:
        return None

    lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
    if not lines:
        return None
    payload = json.loads(lines[-1])
    code = int(payload.get("code", 99))
    uri = str(payload.get("uri", ""))

    if code in (1, 2):
        raise PermissionError(
            "Ubuntu/GNOME blocked the screenshot (permission was Denied). "
            "On the GNOME prompt, click 'Allow' on the right (GNOME highlights 'Deny' in orange by default) "
            "— once clicked once, Ubuntu remembers 'Allow' permanently. If you already clicked Deny, "
            "re-enable it in Ubuntu Settings -> Apps (or Privacy & Security) -> Screenshots."
        )
    if code != 0 or not uri.startswith("file://"):
        return None

    src = Path(urllib.parse.unquote(urllib.parse.urlparse(uri).path))
    if not src.exists():
        return None
    shutil.copy2(src, dest)
    # Clean up temporary portal file in ~/Pictures so background captures don't clutter user folders
    try:
        src.unlink()
    except OSError:
        pass
    return dest


def register_desktop_tools(
    registry: ToolRegistry,
    settings: JarvisSettings,
    llm_pool: OpenRouterFreePool,
) -> None:
    def clipboard_get() -> ToolResult:
        try:
            import pyperclip  # type: ignore

            return ToolResult(ok=True, output=pyperclip.paste())
        except Exception:
            pass

        if settings.os_name == "windows":
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "Get-Clipboard"],
                text=True,
                errors="replace",
            )
            return ToolResult(ok=True, output=out.strip())
        for cmd in (["wl-paste"], ["xclip", "-o", "-selection", "clipboard"], ["xsel", "-ob"]):
            if shutil.which(cmd[0]):
                out = subprocess.check_output(cmd, text=True, errors="replace")
                return ToolResult(ok=True, output=out)
        return ToolResult(
            ok=False,
            output="Clipboard unavailable. Install pyperclip or xclip/wl-clipboard.",
        )

    def clipboard_set(text: str) -> ToolResult:
        try:
            import pyperclip  # type: ignore

            pyperclip.copy(text)
            return ToolResult(ok=True, output=f"Copied {len(text)} chars to clipboard.")
        except Exception:
            pass

        if settings.os_name == "windows":
            subprocess.run(
                ["powershell", "-NoProfile", "-Command", "Set-Clipboard"],
                input=text,
                text=True,
                check=True,
            )
            return ToolResult(ok=True, output=f"Copied {len(text)} chars to Windows clipboard.")
        for cmd in (["wl-copy"], ["xclip", "-selection", "clipboard"], ["xsel", "-ib"]):
            if shutil.which(cmd[0]):
                subprocess.run(cmd, input=text, text=True, check=True)
                return ToolResult(ok=True, output=f"Copied {len(text)} chars to Linux clipboard.")
        return ToolResult(
            ok=False,
            output="Clipboard unavailable. Install pyperclip or xclip/wl-clipboard.",
        )

    def _capture_screen_file(dest: Path) -> Path:
        dest.parent.mkdir(parents=True, exist_ok=True)
        is_wayland = os.environ.get("XDG_SESSION_TYPE", "").lower() == "wayland"

        # Fast cross-platform capture for Windows, macOS, and Linux X11
        if not is_wayland:
            try:
                import mss  # type: ignore

                with mss.mss() as sct:
                    sct.shot(output=str(dest))
                if dest.exists() and dest.stat().st_size > 0:
                    return dest
            except Exception:
                pass

            try:
                import pyautogui  # type: ignore

                img = pyautogui.screenshot()
                img.save(str(dest))
                return dest
            except Exception:
                pass

            try:
                from PIL import ImageGrab  # type: ignore

                img = ImageGrab.grab()
                img.save(str(dest))
                return dest
            except Exception:
                pass

        # Linux CLI tools (Wayland & X11)
        for cmd in (
            ["grim", str(dest)],
            ["spectacle", "-b", "-n", "-o", str(dest)],
            ["gnome-screenshot", "-f", str(dest)],
            ["scrot", str(dest)],
        ):
            if shutil.which(cmd[0]):
                res = subprocess.run(cmd, capture_output=True)
                if res.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
                    return dest

        # GNOME/KDE Wayland XDG Desktop Portal (works natively without sudo or scrot)
        if is_wayland:
            portal_shot = _capture_via_xdg_portal(dest)
            if portal_shot is not None:
                return portal_shot

        raise RuntimeError(
            "Unable to capture screenshot on this session. On Ubuntu/GNOME Wayland, click 'Allow' once "
            "on the GNOME screenshot prompt so Ubuntu remembers it permanently; on X11/Windows install mss & Pillow."
        )

    async def analyze_screen(question: str = "Describe what is currently on the screen.") -> ToolResult:
        """Capture the desktop screen and analyze it with a free OpenRouter vision model."""
        dest = settings.outputs_dir / "screenshots" / f"screen_{int(time.time())}.png"
        try:
            saved = await asyncio.to_thread(_capture_screen_file, dest)
        except Exception as exc:
            return ToolResult(ok=False, output=str(exc))

        b64 = base64.b64encode(saved.read_bytes()).decode("ascii")
        resp = await llm_pool.chat_completion(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": question},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{b64}"},
                        },
                    ],
                }
            ],
            task_type="vision",
            require_vision=True,
        )
        return ToolResult(
            ok=True,
            output=f"[Vision Model: {resp.model_used}]\nScreenshot: {saved}\n\n{resp.content}",
            data={"path": str(saved), "model": resp.model_used},
        )

    def gui_action(
        action: str,
        x: int | None = None,
        y: int | None = None,
        text: str = "",
        keys: str = "",
    ) -> ToolResult:
        try:
            import pyautogui  # type: ignore
        except ImportError:
            return ToolResult(
                ok=False,
                output="pyautogui is not installed. Run: pip install pyautogui Pillow",
            )

        pyautogui.FAILSAFE = True
        if action == "click" and x is not None and y is not None:
            pyautogui.click(x, y)
            return ToolResult(ok=True, output=f"Clicked ({x}, {y}).")
        if action == "double_click" and x is not None and y is not None:
            pyautogui.doubleClick(x, y)
            return ToolResult(ok=True, output=f"Double-clicked ({x}, {y}).")
        if action == "move" and x is not None and y is not None:
            pyautogui.moveTo(x, y, duration=0.2)
            return ToolResult(ok=True, output=f"Moved mouse to ({x}, {y}).")
        if action == "type":
            pyautogui.write(text, interval=0.02)
            return ToolResult(ok=True, output=f"Typed {len(text)} characters.")
        if action == "hotkey":
            combo = [k.strip() for k in keys.split("+") if k.strip()]
            pyautogui.hotkey(*combo)
            return ToolResult(ok=True, output=f"Pressed hotkey: {'+'.join(combo)}.")
        return ToolResult(
            ok=False,
            output="Invalid gui_action. Use click|double_click|move|type|hotkey with required parameters.",
        )

    registry.register(
        ToolSpec(
            name="clipboard_get",
            description="Read the current text contents of the OS clipboard.",
            parameters={"type": "object", "properties": {}},
            handler=clipboard_get,
            category="desktop",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="clipboard_set",
            description="Copy text to the OS clipboard.",
            parameters={
                "type": "object",
                "properties": {"text": {"type": "string", "description": "Text to copy."}},
                "required": ["text"],
            },
            handler=clipboard_set,
            category="desktop",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="analyze_screen",
            description=(
                "Take a screenshot of the user's desktop and inspect it using a free OpenRouter "
                "vision model to see open apps, errors, slides, or UI elements."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "What to look for or extract from the screenshot.",
                    }
                },
            },
            handler=analyze_screen,
            category="desktop",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="gui_action",
            description="Control desktop mouse and keyboard (click, double_click, move, type, hotkey).",
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["click", "double_click", "move", "type", "hotkey"],
                    },
                    "x": {"type": "integer", "description": "Screen X coordinate."},
                    "y": {"type": "integer", "description": "Screen Y coordinate."},
                    "text": {"type": "string", "description": "Text to type."},
                    "keys": {"type": "string", "description": "Hotkey combo like 'ctrl+c' or 'alt+tab'."},
                },
                "required": ["action"],
            },
            handler=gui_action,
            category="desktop",
            risk_level="high",
        )
    )

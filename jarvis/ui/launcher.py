"""Cross-platform desktop floating HUD launcher (pywebview -> Chromium app mode -> browser)."""

from __future__ import annotations

import os
import shutil
import socket
import subprocess
import threading
import time
import webbrowser
from pathlib import Path

import httpx
import uvicorn

from jarvis.config import JarvisSettings
from jarvis.server import create_app


def find_available_port(host: str, preferred_port: int, max_tries: int = 25) -> int:
    """Return preferred_port if free, otherwise the next available port."""
    for port in range(preferred_port, preferred_port + max_tries):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred_port


def _wait_for_server(url: str, timeout: float = 12.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{url}/api/health", timeout=1.0)
            if r.status_code == 200:
                return True
        except Exception:
            pass
        time.sleep(0.2)
    return False


def _launch_chromium_app(url: str, settings: JarvisSettings, compact: bool = False) -> bool:
    candidates = [
        "google-chrome",
        "chromium",
        "chromium-browser",
        "brave-browser",
        "microsoft-edge",
        "msedge",
        "chrome",
    ]
    resolved_bins: list[str] = []
    for bin_name in candidates:
        p = shutil.which(bin_name)
        if p:
            resolved_bins.append(p)
    # Standard macOS & Windows install paths (not always on PATH)
    if settings.os_name == "macos":
        for mac_path in (
            "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
            "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
            "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
            "/Applications/Chromium.app/Contents/MacOS/Chromium",
        ):
            if Path(mac_path).exists():
                resolved_bins.append(mac_path)
    elif settings.os_name == "windows":
        for env_k in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
            base = os.environ.get(env_k, "")
            if not base:
                continue
            for rel in (
                r"Google\Chrome\Application\chrome.exe",
                r"Microsoft\Edge\Application\msedge.exe",
                r"BraveSoftware\Brave-Browser\Application\brave.exe",
            ):
                wp = Path(base) / rel
                if wp.exists():
                    resolved_bins.append(str(wp))

    hud_profile = settings.data_dir / "hud_app_profile"
    hud_profile.mkdir(parents=True, exist_ok=True)
    for path in resolved_bins:
        # Dedicated --user-data-dir keeps JARVIS isolated, suppresses Chrome nag popups,
        # and --start-maximized preserves native OS Minimize / Maximize / Close titlebar buttons!
        args = [
            path,
            f"--user-data-dir={hud_profile}",
            "--no-first-run",
            "--no-default-browser-check",
            "--noerrdialogs",
            "--disable-infobars",
            "--disable-component-update",
            "--check-for-update-interval=31536000",
            "--simulate-outdated-no-au=Tue, 31 Dec 2099 23:59:59 GMT",
            "--autoplay-policy=no-user-gesture-required",
            "--class=jarvis-os",
            f"--app={url}",
        ]
        if settings.os_name == "linux":
            args.append("--ozone-platform-hint=auto")
        if compact:
            args.append("--window-size=760,640")
        else:
            args.append("--start-maximized")
        popen_kw: dict = {}
        if settings.os_name != "windows":
            popen_kw["start_new_session"] = True
        subprocess.Popen(args, **popen_kw)
        return True
    return False


def _find_existing_jarvis_url(settings: JarvisSettings) -> str | None:
    """Return the URL of an already-running JARVIS backend if one is online."""
    start_p = min(8765, settings.port)
    end_p = max(start_p + 10, settings.port + 5)
    for port in range(start_p, end_p):
        url = f"http://{settings.host}:{port}"
        try:
            r = httpx.get(f"{url}/api/health", timeout=0.4)
            if r.status_code == 200:
                body = r.json()
                if isinstance(body, dict) and body.get("status") == "ok" and "sound_profile" in body and "tools_count" in body:
                    return url
        except Exception:
            continue
    return None


def launch_desktop_hud(
    settings: JarvisSettings,
    compact: bool = False,
    open_window: bool = True,
) -> None:
    """Start the local FastAPI backend and open the floating Jarvis HUD."""
    if open_window:
        existing_url = _find_existing_jarvis_url(settings)
        if existing_url:
            target_url = f"{existing_url}/?compact=1" if compact else existing_url
            print(f"[Jarvis] Reusing active JARVIS backend at {existing_url}")
            if not _launch_chromium_app(target_url, settings=settings, compact=compact):
                webbrowser.open(target_url)
            return

    actual_port = find_available_port(settings.host, settings.port)
    if actual_port != settings.port:
        print(f"[Jarvis] Port {settings.port} is in use; switching to http://{settings.host}:{actual_port}")
        settings.port = actual_port

    app = create_app(settings=settings)
    base_url = f"http://{settings.host}:{settings.port}"
    target_url = f"{base_url}/?compact=1" if compact else base_url

    # Try native floating always-on-top pywebview window if installed & requested
    if open_window:
        try:
            import webview  # type: ignore

            server_thread = threading.Thread(
                target=uvicorn.run,
                kwargs={
                    "app": app,
                    "host": settings.host,
                    "port": settings.port,
                    "log_level": "warning",
                },
                daemon=True,
            )
            server_thread.start()
            _wait_for_server(base_url)

            width, height = (720, 600) if compact else (1366, 860)
            webview.create_window(
                "JARVIS OS",
                target_url,
                width=width,
                height=height,
                fullscreen=False,
                maximized=not compact,
                on_top=compact,
                resizable=True,
            )
            webview.start()
            return
        except Exception:
            pass

    # Fallback: launch borderless Chromium --app window (or default browser) alongside uvicorn
    if open_window:
        def _opener() -> None:
            if _wait_for_server(base_url):
                if not _launch_chromium_app(target_url, settings=settings, compact=compact):
                    webbrowser.open(target_url)

        threading.Thread(target=_opener, daemon=True).start()

    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")

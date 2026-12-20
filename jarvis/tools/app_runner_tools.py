"""Automated GitHub repo cloner, dependency installer, background app launcher, and browser opener.

Designed so non-technical users can paste any GitHub URL (Node/React/Next/Vite,
Python/FastAPI/Streamlit/Gradio/Flask/Django, or static HTML) and Jarvis will
clone/update it, install dependencies in an isolated environment, launch the server
in the background, detect its live URL, and open the browser automatically.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import psutil

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec

URL_REGEX = re.compile(r"https?://(?:localhost|127\.0\.0\.1|0\.0\.0\.0):\d+(?:/[^\s\"'<>]*)?")
COMMON_PORTS = [5173, 3000, 8000, 8501, 7860, 5000, 8080, 4200, 4173, 3001]


@dataclass
class ManagedApp:
    name: str
    pid: int
    command: str
    cwd: str
    log_path: Path
    url: str = ""
    started_at: float = field(default_factory=time.time)

    def is_running(self) -> bool:
        try:
            proc = psutil.Process(self.pid)
            return proc.is_running() and proc.status() != psutil.STATUS_ZOMBIE
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            return False

    def tail_logs(self, lines: int = 40) -> str:
        if not self.log_path.exists():
            return ""
        content = self.log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        return "\n".join(content[-lines:])

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "pid": self.pid,
            "running": self.is_running(),
            "command": self.command,
            "cwd": self.cwd,
            "url": self.url,
            "log_path": str(self.log_path),
            "started_at": self.started_at,
        }


class ManagedAppManager:
    """Tracks background web apps started by Jarvis across a session."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.apps: dict[str, ManagedApp] = {}
        self.logs_dir = settings.data_dir / "app_logs"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.apps_root = Path.home() / "JarvisApps"

    def stop_app(self, name: str) -> tuple[bool, str]:
        app = self.apps.get(name)
        if not app:
            return False, f"No managed app named '{name}'."
        if not app.is_running():
            return True, f"App '{name}' was already stopped."
        try:
            parent = psutil.Process(app.pid)
            for child in parent.children(recursive=True):
                try:
                    child.terminate()
                except psutil.NoSuchProcess:
                    pass
            parent.terminate()
            _, alive = psutil.wait_procs([parent], timeout=4)
            for p in alive:
                try:
                    p.kill()
                except psutil.NoSuchProcess:
                    pass
            return True, f"Stopped '{name}' (PID {app.pid})."
        except Exception as exc:
            return False, f"Failed to stop '{name}': {exc}"

    def stop_all(self) -> None:
        for name in list(self.apps.keys()):
            self.stop_app(name)

    def list_apps(self) -> list[dict[str, Any]]:
        return [a.to_dict() for a in self.apps.values()]


def _port_is_open(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.35)
        return s.connect_ex((host, port)) == 0


def _find_free_port(preferred: int = 8080) -> int:
    for p in range(preferred, preferred + 50):
        if not _port_is_open(p):
            return p
    return preferred


def _repo_name_from_url(repo_url: str) -> str:
    clean = repo_url.strip().rstrip("/")
    if clean.endswith(".git"):
        clean = clean[:-4]
    parsed = urlparse(clean)
    name = Path(parsed.path).name or "github_app"
    return re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-") or "github_app"


def _normalize_github_url(raw: str) -> str:
    s = raw.strip()
    if s.startswith("github.com/"):
        s = "https://" + s
    if re.match(r"^[a-zA-Z0-9_.-]+/[a-zA-Z0-9_.-]+$", s):
        s = f"https://github.com/{s}"
    # Strip trailing /tree/main or /blob/... if user pasted a browser URL
    m = re.match(r"^(https?://github\.com/[^/]+/[^/]+)", s)
    if m:
        return m.group(1).rstrip("/")
    return s


async def _run_step(cmd: list[str] | str, cwd: Path, timeout: int = 240, shell: bool = False) -> tuple[bool, str]:
    env = os.environ.copy()
    env.setdefault("DEBIAN_FRONTEND", "noninteractive")
    env.setdefault("CI", "true")
    if shell and isinstance(cmd, str):
        proc = await asyncio.create_subprocess_shell(
            cmd,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    else:
        assert isinstance(cmd, list)
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            cwd=str(cwd),
            env=env,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    try:
        out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        return False, f"Timed out after {timeout}s running: {cmd}"
    out = out_b.decode("utf-8", errors="replace").strip()
    err = err_b.decode("utf-8", errors="replace").strip()
    combined = "\n".join(x for x in (out, err) if x)
    return proc.returncode == 0, combined[-3000:]


def _venv_python(repo_dir: Path, os_name: str) -> Path:
    if os_name == "windows":
        return repo_dir / ".venv" / "Scripts" / "python.exe"
    return repo_dir / ".venv" / "bin" / "python"


def _resolve_system_python(os_name: str) -> list[str] | None:
    """Return a real Python interpreter command even when JARVIS runs inside a frozen PyInstaller bundle."""
    if not getattr(sys, "frozen", False):
        return [sys.executable]
    if os_name == "windows":
        for cand in ("python", "python3"):
            p = shutil.which(cand)
            if p and "WindowsApps" not in p:
                return [p]
        if shutil.which("py"):
            return ["py", "-3"]
        local_app = os.environ.get("LOCALAPPDATA", "")
        if local_app:
            py_root = Path(local_app) / "Programs" / "Python"
            if py_root.exists():
                for sub in sorted(py_root.glob("Python3*"), reverse=True):
                    exe = sub / "python.exe"
                    if exe.exists():
                        return [str(exe)]
        return None
    for cand in ("python3", "python"):
        p = shutil.which(cand)
        if p:
            return [p]
    return None


def _bootstrap_starter_configs(repo_dir: Path) -> list[str]:
    """Copy .env.example -> .env and config/*.example.* -> config/* without overwriting existing configs."""
    created: list[str] = []
    env_ex = repo_dir / ".env.example"
    env_dst = repo_dir / ".env"
    if env_ex.exists() and not env_dst.exists():
        shutil.copy2(env_ex, env_dst)
        created.append(".env")
    cfg_dir = repo_dir / "config"
    if cfg_dir.is_dir():
        for ex_file in sorted(cfg_dir.glob("*.example.*")):
            dst_name = ex_file.name.replace(".example.", ".", 1)
            dst_file = cfg_dir / dst_name
            if not dst_file.exists():
                shutil.copy2(ex_file, dst_file)
                created.append(f"config/{dst_name}")
    return created


async def _setup_python_venv(repo_dir: Path, os_name: str) -> tuple[bool, Path, str]:
    py = _venv_python(repo_dir, os_name)
    base_py = _resolve_system_python(os_name)
    if not py.exists():
        if not base_py:
            return (
                False,
                py,
                "Python 3.10+ is required to run Python GitHub apps. "
                "Install Python from https://www.python.org/downloads/ (check 'Add Python to PATH' on Windows) and try again.",
            )
        ok, out = await _run_step([*base_py, "-m", "venv", ".venv"], cwd=repo_dir, timeout=90)
        if not ok:
            # Ubuntu/Debian fallback when python3-venv ensurepip isn't installed
            shutil.rmtree(repo_dir / ".venv", ignore_errors=True)
            ok2, out2 = await _run_step(
                [*base_py, "-m", "venv", "--without-pip", ".venv"],
                cwd=repo_dir,
                timeout=60,
            )
            if not ok2:
                return False, py, f"Failed creating venv: {out}\n{out2}"

    # Determine pip invocation targeting this venv cleanly
    venv_pip = py.parent / ("pip.exe" if os_name == "windows" else "pip")
    if venv_pip.exists():
        pip_base = [str(venv_pip)]
    elif shutil.which("pip3"):
        pip_base = ["pip3", "--python", str(py)]
    elif base_py:
        pip_base = [*base_py, "-m", "pip", "--python", str(py)]
    else:
        pip_base = [str(py), "-m", "pip"]

    req_file = repo_dir / "requirements.txt"
    pyproject = repo_dir / "pyproject.toml"
    logs: list[str] = []

    if req_file.exists():
        ok, out = await _run_step([*pip_base, "install", "-r", "requirements.txt"], cwd=repo_dir, timeout=300)
        logs.append(out)
        if not ok:
            return False, py, f"pip install -r requirements.txt failed:\n{out}"
        req_low = req_file.read_text(encoding="utf-8", errors="ignore").lower()
        if "playwright" in req_low:
            # Install Playwright Chromium non-fatally (falls back to system Chrome/Edge if skipped)
            await _run_step([str(py), "-m", "playwright", "install", "chromium"], cwd=repo_dir, timeout=180)
    elif pyproject.exists():
        ok, out = await _run_step([*pip_base, "install", "-e", "."], cwd=repo_dir, timeout=300)
        logs.append(out)
        if not ok:
            return False, py, f"pip install -e . failed:\n{out}"

    created_cfgs = _bootstrap_starter_configs(repo_dir)
    if created_cfgs:
        logs.append("Initialized starter configs: " + ", ".join(created_cfgs))

    return True, py, "\n".join(logs)


def _detect_python_start(repo_dir: Path, py: Path, port: int) -> tuple[str, int]:
    """Infer how to launch a Python web app."""
    py_q = f'"{py}"'
    # Check common files & frameworks
    req_text = ""
    for f in ("requirements.txt", "pyproject.toml"):
        p = repo_dir / f
        if p.exists():
            req_text += p.read_text(encoding="utf-8", errors="ignore").lower()

    if (repo_dir / "manage.py").exists():
        p = port or _find_free_port(8000)
        return f"{py_q} manage.py runserver 127.0.0.1:{p}", p

    # CLI + Web UI projects (e.g., Job Agent: ui.sh -> `python main.py ui --host 127.0.0.1 --port <PORT>`)
    ui_sh = repo_dir / "ui.sh"
    if (repo_dir / "main.py").exists() and ui_sh.exists():
        ui_txt = ui_sh.read_text(encoding="utf-8", errors="ignore")
        if "main.py" in ui_txt and " ui" in ui_txt:
            p = port or _find_free_port(8770)
            return f"{py_q} -u main.py ui --host 127.0.0.1 --port {p}", p

    # Streamlit
    if "streamlit" in req_text:
        for cand in ("app.py", "main.py", "streamlit_app.py", "Home.py", "src/app.py"):
            if (repo_dir / cand).exists():
                p = port or _find_free_port(8501)
                return (
                    f"{py_q} -m streamlit run {cand} --server.port {p} --server.headless true",
                    p,
                )

    # FastAPI / Uvicorn
    if "fastapi" in req_text or "uvicorn" in req_text:
        for mod, fname in [
            ("main:app", "main.py"),
            ("app:app", "app.py"),
            ("server:app", "server.py"),
            ("api:app", "api.py"),
            ("app.main:app", "app/main.py"),
            ("src.main:app", "src/main.py"),
        ]:
            fp = repo_dir / fname
            if fp.exists():
                src = fp.read_text(encoding="utf-8", errors="ignore")
                if "FastAPI(" in src or "app =" in src:
                    p = port or _find_free_port(8000)
                    return f"{py_q} -m uvicorn {mod} --host 127.0.0.1 --port {p}", p

    # Gradio / Flask / generic script
    for cand in ("app.py", "main.py", "server.py", "run.py"):
        if (repo_dir / cand).exists():
            p = port or _find_free_port(7860 if "gradio" in req_text else 5000)
            return f"{py_q} {cand}", p

    p = port or _find_free_port(8080)
    return f"{py_q} -m http.server {p}", p


def _detect_node_manager(repo_dir: Path) -> str:
    if (repo_dir / "pnpm-lock.yaml").exists() and shutil.which("pnpm"):
        return "pnpm"
    if (repo_dir / "yarn.lock").exists() and shutil.which("yarn"):
        return "yarn"
    if (repo_dir / "bun.lockb").exists() and shutil.which("bun"):
        return "bun"
    return "npm"


def _detect_node_start(repo_dir: Path, mgr: str, port: int) -> tuple[str, int]:
    pkg_path = repo_dir / "package.json"
    scripts: dict[str, str] = {}
    if pkg_path.exists():
        try:
            scripts = json.loads(pkg_path.read_text(encoding="utf-8")).get("scripts") or {}
        except Exception:
            scripts = {}

    for script_name in ("dev", "start", "serve", "preview"):
        if script_name in scripts:
            script_body = str(scripts[script_name]).lower()
            default_port = 5173 if "vite" in script_body else 3000
            target_port = port or default_port
            if mgr == "npm":
                cmd = f"npm run {script_name}"
            else:
                cmd = f"{mgr} {script_name}"
            return cmd, target_port

    p = port or _find_free_port(8080)
    return f"{sys.executable} -m http.server {p}", p


def _open_url_in_browser(url: str, os_name: str) -> None:
    import webbrowser

    try:
        webbrowser.open(url)
    except Exception:
        if os_name == "linux" and shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", url], start_new_session=True)


def register_app_runner_tools(
    registry: ToolRegistry,
    settings: JarvisSettings,
    app_manager: ManagedAppManager,
) -> None:
    async def start_background_process(
        name: str,
        command: str,
        cwd: str = ".",
        expected_port: int = 0,
        open_url: str = "",
        wait_seconds: int = 18,
        open_browser: bool = True,
    ) -> ToolResult:
        """Start any local web server or app cleanly in the background, wait until ready, and open browser."""
        work_dir = Path(os.path.expanduser(cwd)).resolve()
        if not work_dir.exists():
            return ToolResult(ok=False, output=f"Directory does not exist: {work_dir}")

        safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "-", name).strip("-") or f"app-{int(time.time())}"
        if safe_name in app_manager.apps and app_manager.apps[safe_name].is_running():
            app_manager.stop_app(safe_name)

        log_path = app_manager.logs_dir / f"{safe_name}.log"
        log_file = log_path.open("w", encoding="utf-8")

        env = os.environ.copy()
        if expected_port:
            env["PORT"] = str(expected_port)
        env["BROWSER"] = "none"  # Let Jarvis open the browser once confirmed healthy

        # Snapshot already-open common ports so we detect the NEW port opened by this app
        pre_open_ports = {p for p in COMMON_PORTS if _port_is_open(p)}

        if settings.os_name == "windows":
            proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", command],
                cwd=str(work_dir),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
            )
        else:
            proc = subprocess.Popen(
                command,
                cwd=str(work_dir),
                env=env,
                shell=True,
                executable="/bin/bash" if os.path.exists("/bin/bash") else None,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        managed = ManagedApp(
            name=safe_name,
            pid=proc.pid,
            command=command,
            cwd=str(work_dir),
            log_path=log_path,
            url=open_url,
        )
        app_manager.apps[safe_name] = managed

        detected_url = open_url
        deadline = time.time() + max(4, wait_seconds)
        while time.time() < deadline:
            await asyncio.sleep(0.6)
            if not managed.is_running():
                tail = managed.tail_logs(40)
                return ToolResult(
                    ok=False,
                    output=f"App '{safe_name}' exited immediately (PID {proc.pid}).\nLogs:\n{tail}",
                    data={"name": safe_name, "log_path": str(log_path)},
                )

            logs_now = managed.tail_logs(40)
            m = URL_REGEX.search(logs_now)
            if m:
                detected_url = m.group(0).replace("0.0.0.0", "127.0.0.1")
                port_match = re.search(r":(\d+)", detected_url)
                if not port_match or _port_is_open(int(port_match.group(1))):
                    break

            if expected_port and _port_is_open(expected_port):
                detected_url = detected_url or f"http://127.0.0.1:{expected_port}"
                break

            for p in COMMON_PORTS:
                if p not in pre_open_ports and _port_is_open(p):
                    detected_url = f"http://127.0.0.1:{p}"
                    break
            if detected_url and (not expected_port or _port_is_open(expected_port)):
                break

        managed.url = detected_url
        if detected_url and open_browser:
            _open_url_in_browser(detected_url, settings.os_name)

        return ToolResult(
            ok=True,
            output=(
                f"Started '{safe_name}' in background (PID {proc.pid}).\n"
                f"- Directory: {work_dir}\n"
                f"- URL: {detected_url or '(still starting — check logs)'}\n"
                f"- Browser opened: {'Yes' if (detected_url and open_browser) else 'No'}\n"
                f"- Logs: {log_path}\n\n"
                f"Recent output:\n{managed.tail_logs(18)}"
            ),
            data=managed.to_dict(),
        )

    async def clone_and_launch_github_app(
        repo_url: str,
        app_name: str = "",
        start_command: str = "",
        port: int = 0,
        open_browser: bool = True,
    ) -> ToolResult:
        """Clone/update any GitHub repo, auto-install Node/Python requirements, launch in background, and open browser."""
        norm_url = _normalize_github_url(repo_url)
        name = app_name.strip() or _repo_name_from_url(norm_url)
        app_manager.apps_root.mkdir(parents=True, exist_ok=True)
        dest_dir = app_manager.apps_root / name
        steps_log: list[str] = []

        # 1. Clone or pull
        if dest_dir.exists() and (dest_dir / ".git").exists():
            ok, out = await _run_step(["git", "pull", "--ff-only"], cwd=dest_dir, timeout=90)
            steps_log.append(f"git pull ({'ok' if ok else 'warn'}): {out[:250]}")
        else:
            if not shutil.which("git"):
                return ToolResult(ok=False, output="git is not installed on this system.")
            ok, out = await _run_step(
                ["git", "clone", "--depth", "1", norm_url, str(dest_dir)],
                cwd=app_manager.apps_root,
                timeout=180,
            )
            if not ok:
                return ToolResult(ok=False, output=f"git clone failed for {norm_url}:\n{out}")
            steps_log.append(f"Cloned {norm_url} -> {dest_dir}")

        # Copy .env.example -> .env if missing
        for sample in (".env.example", ".env.sample", ".env.template"):
            sample_path = dest_dir / sample
            env_path = dest_dir / ".env"
            if sample_path.exists() and not env_path.exists():
                shutil.copy2(sample_path, env_path)
                steps_log.append(f"Created .env from {sample}")
                break

        # 2. Detect stack(s) — supports root Node, root Python, static HTML, and backend/+frontend/ monorepos
        launched_urls: list[str] = []
        launched_apps: list[dict[str, Any]] = []

        # Check for dual backend/ + frontend/ layout
        backend_dir = next(
            (dest_dir / d for d in ("backend", "server", "api") if (dest_dir / d).is_dir()),
            None,
        )
        frontend_dir = next(
            (dest_dir / d for d in ("frontend", "client", "web", "ui") if (dest_dir / d).is_dir()),
            None,
        )

        async def _install_and_launch_dir(
            sub_dir: Path,
            sub_name: str,
            override_cmd: str,
            req_port: int,
            should_open: bool,
        ) -> ToolResult:
            has_pkg = (sub_dir / "package.json").exists()
            has_py = any(
                (sub_dir / f).exists()
                for f in ("requirements.txt", "pyproject.toml", "manage.py", "app.py", "main.py")
            )
            has_html = (sub_dir / "index.html").exists()

            if has_pkg and not override_cmd:
                mgr = _detect_node_manager(sub_dir)
                if not shutil.which(mgr):
                    return ToolResult(
                        ok=False,
                        output=f"Node.js/{mgr} is required for {sub_dir.name} but not installed.",
                    )
                install_cmd = [mgr, "install"]
                ok_i, out_i = await _run_step(install_cmd, cwd=sub_dir, timeout=300)
                if not ok_i:
                    return ToolResult(ok=False, output=f"{mgr} install failed in {sub_dir}:\n{out_i}")
                steps_log.append(f"Installed Node dependencies in {sub_dir.name} with {mgr}")
                cmd, target_port = _detect_node_start(sub_dir, mgr, req_port)
            elif has_py and not override_cmd:
                ok_v, py_bin, out_v = await _setup_python_venv(sub_dir, settings.os_name)
                if not ok_v:
                    return ToolResult(ok=False, output=out_v)
                steps_log.append(f"Installed Python dependencies in {sub_dir.name}/.venv")
                cmd, target_port = _detect_python_start(sub_dir, py_bin, req_port)
            elif override_cmd:
                if has_py:
                    await _setup_python_venv(sub_dir, settings.os_name)
                elif has_pkg:
                    mgr = _detect_node_manager(sub_dir)
                    await _run_step([mgr, "install"], cwd=sub_dir, timeout=300)
                cmd = override_cmd
                target_port = req_port or 0
            elif has_html:
                target_port = req_port or _find_free_port(8080)
                cmd = f'"{sys.executable}" -m http.server {target_port}'
                steps_log.append(f"Serving static site {sub_dir.name} on port {target_port}")
            else:
                return ToolResult(
                    ok=False,
                    output=(
                        f"Could not auto-detect project type in {sub_dir}. "
                        "Inspect files with list_directory and pass start_command."
                    ),
                )

            res = await start_background_process(
                name=sub_name,
                command=cmd,
                cwd=str(sub_dir),
                expected_port=target_port,
                open_url="",
                wait_seconds=20,
                open_browser=should_open,
            )
            if res.ok and res.data.get("url"):
                launched_urls.append(res.data["url"])
                launched_apps.append(res.data)
            return res

        # Decide root vs monorepo launch
        root_has_runnable = (dest_dir / "package.json").exists() or any(
            (dest_dir / f).exists()
            for f in ("requirements.txt", "pyproject.toml", "manage.py", "app.py", "main.py", "index.html")
        )

        if root_has_runnable or start_command:
            res = await _install_and_launch_dir(dest_dir, name, start_command, port, open_browser)
            if not res.ok:
                return res
            return ToolResult(
                ok=True,
                output=(
                    f"Successfully set up & launched '{name}'!\n"
                    + "\n".join(f"- {s}" for s in steps_log)
                    + f"\n\n{res.output}"
                ),
                data={"repo_dir": str(dest_dir), "apps": launched_apps, "urls": launched_urls},
            )

        # Monorepo with backend + frontend folders
        results_text: list[str] = []
        if backend_dir:
            b_res = await _install_and_launch_dir(backend_dir, f"{name}-backend", "", 0, False)
            results_text.append(f"Backend: {b_res.output}")
        if frontend_dir:
            f_res = await _install_and_launch_dir(frontend_dir, f"{name}-frontend", "", port, open_browser)
            results_text.append(f"Frontend: {f_res.output}")
        if not results_text:
            return ToolResult(
                ok=False,
                output=f"Cloned to {dest_dir}, but no standard Python/Node/HTML entrypoint was found. Use list_directory('{dest_dir}') to inspect.",
            )

        return ToolResult(
            ok=True,
            output=(
                f"Set up & launched monorepo '{name}':\n"
                + "\n".join(f"- {s}" for s in steps_log)
                + "\n\n"
                + "\n\n".join(results_text)
            ),
            data={"repo_dir": str(dest_dir), "apps": launched_apps, "urls": launched_urls},
        )

    def list_running_apps() -> ToolResult:
        apps = app_manager.list_apps()
        if not apps:
            return ToolResult(ok=True, output="No background apps launched by Jarvis right now.")
        lines = [
            f"- {a['name']} | {'RUNNING' if a['running'] else 'STOPPED'} | PID {a['pid']} | {a['url'] or 'no url'} | {a['cwd']}"
            for a in apps
        ]
        return ToolResult(ok=True, output="\n".join(lines), data={"apps": apps})

    def stop_running_app(name: str) -> ToolResult:
        ok, msg = app_manager.stop_app(name)
        return ToolResult(ok=ok, output=msg)

    def get_app_logs(name: str, tail_lines: int = 50) -> ToolResult:
        app = app_manager.apps.get(name)
        if not app:
            return ToolResult(ok=False, output=f"No managed app named '{name}'.")
        return ToolResult(
            ok=True,
            output=f"Logs for '{name}' ({'RUNNING' if app.is_running() else 'STOPPED'}):\n{app.tail_logs(tail_lines)}",
        )

    registry.register(
        ToolSpec(
            name="clone_and_launch_github_app",
            description=(
                "Clone (or update) any GitHub repository into ~/JarvisApps/, automatically detect its stack "
                "(Node/React/Next/Vite, Python/FastAPI/Streamlit/Gradio/Flask/Django, static HTML, or monorepo), "
                "install all requirements in an isolated environment, launch the app in the background, "
                "wait until ready, and automatically open it in the user's browser."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "repo_url": {
                        "type": "string",
                        "description": "GitHub repository URL or 'owner/repo' slug.",
                    },
                    "app_name": {"type": "string", "description": "Optional local folder/app name."},
                    "start_command": {
                        "type": "string",
                        "description": "Optional custom start command if auto-detection isn't desired.",
                    },
                    "port": {"type": "integer", "description": "Optional preferred port."},
                    "open_browser": {"type": "boolean", "description": "Auto-open browser when ready (default true)."},
                },
                "required": ["repo_url"],
            },
            handler=clone_and_launch_github_app,
            category="apps",
            risk_level="high",
        )
    )

    registry.register(
        ToolSpec(
            name="start_background_process",
            description=(
                "Start any local dev server or long-running app in the background (without blocking or timing out), "
                "auto-detect its localhost URL, and open it in the browser."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short app name (e.g. 'job-agent')."},
                    "command": {"type": "string", "description": "Command to launch the app."},
                    "cwd": {"type": "string", "description": "Project working directory."},
                    "expected_port": {"type": "integer", "description": "Expected localhost port (optional)."},
                    "open_url": {"type": "string", "description": "Explicit URL to open once ready (optional)."},
                    "wait_seconds": {"type": "integer", "description": "Seconds to wait for startup (default 18)."},
                },
                "required": ["name", "command", "cwd"],
            },
            handler=start_background_process,
            category="apps",
            risk_level="high",
        )
    )

    registry.register(
        ToolSpec(
            name="list_running_apps",
            description="List all background web apps launched by Jarvis with PID, running status, and URL.",
            parameters={"type": "object", "properties": {}},
            handler=list_running_apps,
            category="apps",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="stop_running_app",
            description="Stop a background web app previously started by Jarvis.",
            parameters={
                "type": "object",
                "properties": {"name": {"type": "string", "description": "Name of the managed app to stop."}},
                "required": ["name"],
            },
            handler=stop_running_app,
            category="apps",
            risk_level="medium",
        )
    )

    registry.register(
        ToolSpec(
            name="get_app_logs",
            description="Read recent stdout/stderr logs of a background app launched by Jarvis.",
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Managed app name."},
                    "tail_lines": {"type": "integer", "description": "Lines to return (default 50)."},
                },
                "required": ["name"],
            },
            handler=get_app_logs,
            category="apps",
            risk_level="low",
        )
    )

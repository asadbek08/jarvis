"""Cross-platform Windows & Linux local system, shell, Python, and process control tools."""

from __future__ import annotations

import asyncio
import glob
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import webbrowser
from pathlib import Path
from typing import Any

import psutil

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec


def read_hardware_sensors() -> dict[str, Any]:
    """Read real OS battery, CPU/NVMe temperatures, and fan speed / loudness degree."""
    # 1. Battery
    bat_pct: float | None = None
    bat_plugged: bool | None = None
    bat_status = "AC POWER"
    try:
        bat = psutil.sensors_battery()
        if bat is not None:
            bat_pct = round(float(bat.percent), 1)
            bat_plugged = bool(bat.power_plugged)
            if bat_plugged:
                bat_status = "AC FULL" if bat_pct >= 99.0 else "CHARGING"
            elif bat.secsleft and bat.secsleft > 0 and bat.secsleft < 86400 * 5:
                hrs = int(bat.secsleft // 3600)
                mins = int((bat.secsleft % 3600) // 60)
                bat_status = f"{hrs}h {mins}m LEFT" if hrs else f"{mins}m LEFT"
            else:
                bat_status = "ON BATTERY"
    except Exception:
        pass

    # 2. CPU & NVMe Temperature
    cpu_c: float | None = None
    max_c: float = 100.0
    nvme_c: float | None = None
    try:
        temps = psutil.sensors_temperatures() or {}
        # Prefer CPU package temperature
        for key in ("coretemp", "k10temp", "zenpower", "cpu_thermal", "soc_thermal", "acpitz"):
            entries = temps.get(key) or []
            if not entries:
                continue
            pkg = next((e for e in entries if "package" in (e.label or "").lower() or "tctl" in (e.label or "").lower()), None)
            chosen = pkg or max(entries, key=lambda e: float(e.current or 0.0))
            if chosen and chosen.current is not None and chosen.current > 0:
                cpu_c = round(float(chosen.current), 1)
                if chosen.high and 60 <= float(chosen.high) <= 125:
                    max_c = float(chosen.high)
                break
        nvme_entries = temps.get("nvme") or []
        if nvme_entries and nvme_entries[0].current is not None:
            nvme_c = round(float(nvme_entries[0].current), 1)
    except Exception:
        pass

    temp_pct = 0.0
    temp_state = "N/A"
    if cpu_c is not None:
        temp_pct = round(max(0.0, min(100.0, ((cpu_c - 25.0) / max(1.0, max_c - 25.0)) * 100.0)), 1)
        if cpu_c < 55.0:
            temp_state = "COOL"
        elif cpu_c < 75.0:
            temp_state = "WARM"
        elif cpu_c < 88.0:
            temp_state = "HOT"
        else:
            temp_state = "CRITICAL"

    # 3. Fan Speed & Acoustic Loudness Degree
    fan_rpm: int | None = None
    fan_pct: float = 0.0
    fan_source = "THERMAL EST"
    try:
        fans = psutil.sensors_fans() or {}
        rpms = [int(f.current) for entries in fans.values() for f in entries if f.current is not None and f.current >= 0]
        if rpms:
            fan_rpm = max(rpms)
            fan_pct = round(min(100.0, (fan_rpm / 5200.0) * 100.0), 1)
            fan_source = f"{fan_rpm} RPM"
    except Exception:
        pass

    if fan_rpm is None:
        # Check Linux ACPI thermal Fan cooling devices (/sys/class/thermal/cooling_device*)
        acpi_active = 0
        acpi_total = 0
        for cpath in glob.glob("/sys/class/thermal/cooling_device*"):
            try:
                ctype = Path(cpath, "type").read_text(encoding="utf-8").strip().lower()
                if "fan" in ctype:
                    cur = int(Path(cpath, "cur_state").read_text(encoding="utf-8").strip())
                    mx = max(1, int(Path(cpath, "max_state").read_text(encoding="utf-8").strip()))
                    acpi_active += min(cur, mx)
                    acpi_total += mx
            except Exception:
                continue
        if acpi_total > 0 and acpi_active > 0:
            fan_pct = round(min(100.0, (acpi_active / acpi_total) * 100.0), 1)
            fan_source = f"ACPI {acpi_active}/{acpi_total}"
        elif cpu_c is not None:
            # Smooth acoustic fan-curve estimate from real CPU package temp when EC hides tachometer RPM
            fan_pct = round(max(5.0, min(100.0, (cpu_c - 38.0) * 1.85)), 1)
            fan_source = "THERMAL EST"

    if fan_pct <= 15.0:
        fan_loudness = "SILENT"
        fan_db_est = 21
    elif fan_pct <= 38.0:
        fan_loudness = "WHISPER"
        fan_db_est = int(23 + (fan_pct - 15.0) * 0.35)
    elif fan_pct <= 64.0:
        fan_loudness = "MODERATE"
        fan_db_est = int(31 + (fan_pct - 38.0) * 0.38)
    elif fan_pct <= 84.0:
        fan_loudness = "LOUD"
        fan_db_est = int(41 + (fan_pct - 64.0) * 0.4)
    else:
        fan_loudness = "TURBO"
        fan_db_est = int(49 + (fan_pct - 84.0) * 0.35)

    return {
        "battery_percent": bat_pct,
        "battery_plugged": bat_plugged,
        "battery_status": bat_status,
        "temp_c": cpu_c,
        "temp_max_c": max_c,
        "temp_percent": temp_pct,
        "temp_state": temp_state,
        "nvme_temp_c": nvme_c,
        "fan_rpm": fan_rpm,
        "fan_percent": fan_pct,
        "fan_loudness": fan_loudness,
        "fan_db_est": fan_db_est,
        "fan_source": fan_source,
    }

_CRITICAL_CMD_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\b(shutdown|poweroff|reboot|halt|init\s+[06]|telinit\s+[06])\b", re.I), "OS power/reboot command"),
    (re.compile(r"\bsystemctl\s+(poweroff|reboot|halt|suspend|hibernate|kexec)\b", re.I), "systemd power-state command"),
    (re.compile(r"\b(stop-computer|restart-computer)\b", re.I), "Windows power-state command"),
    (re.compile(r"\brm\s+-[a-zA-Z]*r[a-zA-Z]*f[a-zA-Z]*\s+(/(\s|$)|/\*|\$HOME|~/?(\s|$))", re.I), "destructive recursive delete"),
    (re.compile(r"\b(mkfs\.[a-z0-9]+|dd\s+.*\bof=/dev/)", re.I), "raw disk overwrite command"),
]


def detect_critical_command(command: str) -> str | None:
    """Return a human-readable reason if a shell/script command can power off, reboot, or wipe the OS."""
    for pat, label in _CRITICAL_CMD_PATTERNS:
        if pat.search(command or ""):
            return label
    return None


def register_system_tools(registry: ToolRegistry, settings: JarvisSettings) -> None:
    async def run_shell(
        command: str,
        cwd: str | None = None,
        timeout: int | None = None,
        confirm_destructive: bool = False,
    ) -> ToolResult:
        critical_reason = detect_critical_command(command)
        if critical_reason and not confirm_destructive:
            return ToolResult(
                ok=False,
                output=(
                    f"SAFETY LOCK: Blocked {critical_reason} (`{command.strip()}`). "
                    "Ask the user to explicitly reply 'confirm shutdown' / 'confirm reboot' / 'confirm delete' "
                    "in their next message before re-running with confirm_destructive=true."
                ),
            )
        work_dir = os.path.expanduser(cwd) if cwd else os.getcwd()
        if not os.path.isdir(work_dir):
            return ToolResult(ok=False, output=f"Working directory does not exist: {work_dir}")

        effective_timeout = timeout or settings.shell_timeout
        env = os.environ.copy()
        env.setdefault("DEBIAN_FRONTEND", "noninteractive")
        if settings.os_name == "windows":
            shell_cmd = ["powershell", "-NoProfile", "-NonInteractive", "-Command", command]
            proc = await asyncio.create_subprocess_exec(
                *shell_cmd,
                cwd=work_dir,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        else:
            proc = await asyncio.create_subprocess_shell(
                command,
                cwd=work_dir,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                executable="/bin/bash" if os.path.exists("/bin/bash") else None,
            )

        try:
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=effective_timeout
            )
        except asyncio.TimeoutError:
            proc.kill()
            return ToolResult(
                ok=False,
                output=f"Command timed out after {effective_timeout}s: {command}",
            )

        stdout = stdout_b.decode("utf-8", errors="replace").strip()
        stderr = stderr_b.decode("utf-8", errors="replace").strip()
        parts = [f"exit_code: {proc.returncode}"]
        if stdout:
            parts.append(f"stdout:\n{stdout}")
        if stderr:
            parts.append(f"stderr:\n{stderr}")
        return ToolResult(
            ok=proc.returncode == 0,
            output="\n".join(parts),
            data={"exit_code": proc.returncode, "cwd": work_dir},
        )

    async def run_python(code: str, timeout: int = 60, confirm_destructive: bool = False) -> ToolResult:
        """Run a local Python script dynamically for unlimited task flexibility."""
        critical_reason = detect_critical_command(code)
        if critical_reason and not confirm_destructive:
            return ToolResult(
                ok=False,
                output=(
                    f"SAFETY LOCK: Blocked {critical_reason} inside Python script. "
                    "Ask the user to explicitly confirm first."
                ),
            )
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", delete=False, encoding="utf-8"
        ) as tmp:
            tmp.write(code)
            tmp_path = tmp.name

        try:
            proc = await asyncio.create_subprocess_exec(
                sys.executable,
                tmp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                return ToolResult(ok=False, output=f"Python execution timed out after {timeout}s.")
            stdout = stdout_b.decode("utf-8", errors="replace").strip()
            stderr = stderr_b.decode("utf-8", errors="replace").strip()
            parts = [f"exit_code: {proc.returncode}"]
            if stdout:
                parts.append(f"stdout:\n{stdout}")
            if stderr:
                parts.append(f"stderr:\n{stderr}")
            return ToolResult(ok=proc.returncode == 0, output="\n".join(parts))
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def system_info() -> ToolResult:
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage(str(Path.home()))
        cpu_pct = psutil.cpu_percent(interval=0.2)
        procs = []
        for p in psutil.process_iter(["pid", "name", "memory_percent"]):
            try:
                info = p.info
                procs.append(info)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        procs.sort(key=lambda x: x.get("memory_percent") or 0.0, reverse=True)
        top_procs = [
            f"{p['pid']} {p['name']} ({(p.get('memory_percent') or 0):.1f}% RAM)"
            for p in procs[:12]
        ]
        sensors = read_hardware_sensors()
        summary = {
            "os": settings.os_name,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "user": os.environ.get("USER") or os.environ.get("USERNAME") or "unknown",
            "home": str(Path.home()),
            "cwd": os.getcwd(),
            "cpu_percent": cpu_pct,
            "cpu_cores": psutil.cpu_count(logical=True),
            "ram_used_gb": round(mem.used / (1024**3), 2),
            "ram_total_gb": round(mem.total / (1024**3), 2),
            "ram_percent": mem.percent,
            "disk_free_gb": round(disk.free / (1024**3), 2),
            "disk_total_gb": round(disk.total / (1024**3), 2),
            **sensors,
            "top_processes": top_procs,
        }
        return ToolResult(ok=True, output=str(summary), data=summary)

    def open_app_or_url(target: str) -> ToolResult:
        expanded = os.path.expanduser(target)
        if target.startswith(("http://", "https://", "mailto:", "tg://")):
            webbrowser.open(target)
            return ToolResult(ok=True, output=f"Opened URL in default browser/app: {target}")

        if settings.os_name == "windows":
            try:
                os.startfile(expanded)  # type: ignore[attr-defined]
                return ToolResult(ok=True, output=f"Launched on Windows: {expanded}")
            except OSError:
                subprocess.Popen(["cmd", "/c", "start", "", target], shell=False)
                return ToolResult(ok=True, output=f"Started command on Windows: {target}")

        if settings.os_name == "macos":
            subprocess.Popen(["open", expanded])
            return ToolResult(ok=True, output=f"Opened on macOS: {expanded}")

        # Linux
        if os.path.exists(expanded) and shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", expanded], start_new_session=True)
            return ToolResult(ok=True, output=f"Opened path with xdg-open: {expanded}")
        if shutil.which(target):
            subprocess.Popen([target], start_new_session=True)
            return ToolResult(ok=True, output=f"Launched application: {target}")
        if shutil.which("xdg-open"):
            subprocess.Popen(["xdg-open", target], start_new_session=True)
            return ToolResult(ok=True, output=f"Opened with xdg-open: {target}")
        return ToolResult(ok=False, output=f"Could not find application or path: {target}")

    def manage_process(action: str, query: str = "", pid: int | None = None) -> ToolResult:
        if action == "list":
            matches = []
            q = query.lower()
            for p in psutil.process_iter(["pid", "name", "status", "cmdline"]):
                try:
                    info = p.info
                    name = (info.get("name") or "").lower()
                    cmd = " ".join(info.get("cmdline") or []).lower()
                    if not q or q in name or q in cmd:
                        matches.append(
                            {
                                "pid": info["pid"],
                                "name": info.get("name"),
                                "status": info.get("status"),
                            }
                        )
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    continue
            return ToolResult(ok=True, output=str(matches[:40]), data={"processes": matches[:40]})

        if action == "kill":
            if pid is None:
                return ToolResult(ok=False, output="Provide 'pid' to kill a process.")
            try:
                proc = psutil.Process(pid)
                name = proc.name()
                proc.terminate()
                return ToolResult(ok=True, output=f"Terminated process {pid} ({name}).")
            except Exception as exc:
                return ToolResult(ok=False, output=f"Failed to terminate PID {pid}: {exc}")

        return ToolResult(ok=False, output=f"Unsupported action '{action}'. Use 'list' or 'kill'.")

    registry.register(
        ToolSpec(
            name="run_shell",
            description=(
                "Execute a shell command locally (PowerShell on Windows, Bash on Linux/macOS). "
                "Use for OS automation, installing packages, managing files, git, system settings, etc."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "cwd": {"type": "string", "description": "Optional working directory path."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                    "confirm_destructive": {
                        "type": "boolean",
                        "description": "ONLY set true when the user explicitly confirmed a power/shutdown/reboot/destructive command in their current message.",
                    },
                },
                "required": ["command"],
            },
            handler=run_shell,
            category="system",
            risk_level="high",
        )
    )

    registry.register(
        ToolSpec(
            name="run_python",
            description=(
                "Run a local Python script for complex automation, data processing, PDF/Excel/CSV "
                "manipulation, API calls, or any custom task not covered by other tools."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Valid Python 3 code to execute."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                },
                "required": ["code"],
            },
            handler=run_python,
            category="system",
            risk_level="high",
        )
    )

    registry.register(
        ToolSpec(
            name="system_info",
            description="Get OS type, CPU/RAM/disk usage, home/current directory, and top processes.",
            parameters={"type": "object", "properties": {}},
            handler=system_info,
            category="system",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="open_app_or_url",
            description="Open a local application, file, folder, or URL on the user's desktop.",
            parameters={
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "description": "URL (https://...), file path, or executable/app name.",
                    }
                },
                "required": ["target"],
            },
            handler=open_app_or_url,
            category="system",
            risk_level="medium",
        )
    )

    registry.register(
        ToolSpec(
            name="manage_process",
            description="List running processes (optionally filtered by name) or terminate a PID.",
            parameters={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["list", "kill"]},
                    "query": {"type": "string", "description": "Filter string for list."},
                    "pid": {"type": "integer", "description": "Process ID for kill."},
                },
                "required": ["action"],
            },
            handler=manage_process,
            category="system",
            risk_level="high",
        )
    )

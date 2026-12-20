"""PyInstaller frozen entry point for the JARVIS OS Desktop App sidecar backend.

Supports three modes from a single cross-platform executable:
  jarvis-backend [--host 127.0.0.1] [--port 8766]   -> Runs FastAPI + Uvicorn backend
  jarvis-backend --wake-daemon [--claps-only]        -> Runs always-on Clap/Snap/Hey Jarvis wake daemon
  jarvis-backend --tool-bridge <tool> '<json_args>'  -> Calls local JARVIS tool bridge
"""

from __future__ import annotations

import argparse
import multiprocessing
import sys


def main(argv: list[str] | None = None) -> int:
    multiprocessing.freeze_support()
    args = list(sys.argv[1:] if argv is None else argv)

    # 1. Tool bridge mode (used by Deep Subscription CLIs via jarvis-tool shim)
    if args and args[0] == "--tool-bridge":
        from jarvis.tool_bridge import main as bridge_main

        return bridge_main(args[1:])

    parser = argparse.ArgumentParser(prog="jarvis-backend", description="JARVIS OS Desktop Sidecar")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8766, help="Bind port (default 8766)")
    parser.add_argument("--wake-daemon", action="store_true", help="Run the wake-word / clap / snap daemon")
    parser.add_argument("--claps-only", action="store_true", help="Run wake daemon without local STT")
    parsed = parser.parse_args(args)

    from jarvis.config import load_settings

    settings = load_settings()
    settings.host = parsed.host
    settings.port = parsed.port

    if parsed.wake_daemon:
        from jarvis.wake_daemon import run_wake_daemon

        run_wake_daemon(settings=settings, claps_only=parsed.claps_only)
        return 0

    import uvicorn
    from jarvis.server import create_app

    app = create_app(settings=settings)
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

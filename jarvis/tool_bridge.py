"""CLI bridge allowing Deep Subscription CLIs (agy/claude/codex) to call live JARVIS tools.

Usage (invoked via $JARVIS_TOOL inside a JARVIS-spawned CLI subprocess):
    python -m jarvis.tool_bridge <tool_name> ['{"arg": "value"}']
"""

from __future__ import annotations

import json
import os
import sys

import httpx


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in ("-h", "--help"):
        print("Usage: python -m jarvis.tool_bridge <tool_name> ['<json_args>']")
        return 0

    tool_name = args[0].strip()
    raw_json = " ".join(args[1:]).strip() if len(args) > 1 else "{}"
    if not raw_json:
        raw_json = "{}"
    try:
        parsed_args = json.loads(raw_json)
        if not isinstance(parsed_args, dict):
            print("Error: tool arguments must be a JSON object.", file=sys.stderr)
            return 2
    except json.JSONDecodeError as exc:
        print(f"Error parsing JSON arguments: {exc}", file=sys.stderr)
        return 2

    bridge_url = (os.environ.get("JARVIS_BRIDGE_URL") or "").strip().rstrip("/")
    bridge_token = (os.environ.get("JARVIS_BRIDGE_TOKEN") or "").strip()
    session_id = (os.environ.get("JARVIS_BRIDGE_SESSION") or "default").strip()

    # Fallback to user-only (0600) runtime bridge file when invoked from a persistent CLI daemon (e.g. agy)
    if not bridge_url or not bridge_token:
        from pathlib import Path

        data_dir = Path(os.path.expanduser(os.environ.get("JARVIS_DATA_DIR") or "~/.jarvis-os"))
        auth_file = data_dir / ".bridge_auth.json"
        if auth_file.exists():
            try:
                cfg = json.loads(auth_file.read_text(encoding="utf-8"))
                bridge_url = bridge_url or str(cfg.get("url") or "").strip().rstrip("/")
                bridge_token = bridge_token or str(cfg.get("token") or "").strip()
            except Exception:
                pass

    if not bridge_url or not bridge_token:
        print("Error: JARVIS tool bridge environment is not configured.", file=sys.stderr)
        return 1

    try:
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{bridge_url}/api/internal/tool",
                headers={"X-Jarvis-Bridge-Token": bridge_token},
                json={
                    "tool": tool_name,
                    "arguments": parsed_args,
                    "session_id": session_id,
                },
            )
    except Exception as exc:
        print(f"Error connecting to JARVIS bridge: {exc}", file=sys.stderr)
        return 1

    if resp.status_code != 200:
        print(f"Bridge error ({resp.status_code}): {resp.text[:500]}", file=sys.stderr)
        return 1

    data = resp.json()
    output = str(data.get("output") or "")
    if output:
        print(output)
    return 0 if data.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())

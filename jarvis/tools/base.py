"""Extensible tool registry and plugin loader for Jarvis."""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

MAX_TOOL_OUTPUT_CHARS = 16000


@dataclass
class ToolResult:
    ok: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_message_content(self) -> str:
        text = self.output
        if len(text) > MAX_TOOL_OUTPUT_CHARS:
            head = text[: MAX_TOOL_OUTPUT_CHARS - 600]
            tail = text[-400:]
            text = f"{head}\n\n... [truncated {len(text) - MAX_TOOL_OUTPUT_CHARS} chars] ...\n\n{tail}"
        if not self.ok:
            return f"ERROR: {text}"
        return text


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[..., Any]
    category: str = "general"
    risk_level: str = "medium"  # low | medium | high

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_tools(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def openai_schemas(self) -> list[dict[str, Any]]:
        return [t.to_openai_schema() for t in self._tools.values()]

    async def execute(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(ok=False, output=f"Unknown tool: '{name}'")
        try:
            if inspect.iscoroutinefunction(spec.handler):
                res = await spec.handler(**arguments)
            else:
                res = await asyncio.to_thread(spec.handler, **arguments)

            if isinstance(res, ToolResult):
                return res
            if isinstance(res, (dict, list)):
                return ToolResult(ok=True, output=json.dumps(res, indent=2, default=str))
            return ToolResult(ok=True, output=str(res))
        except TypeError as exc:
            return ToolResult(ok=False, output=f"Invalid arguments for '{name}': {exc}")
        except Exception as exc:
            return ToolResult(ok=False, output=f"Tool '{name}' failed: {type(exc).__name__}: {exc}")

    def load_plugins(self, plugins_dir: Path, context: dict[str, Any]) -> list[str]:
        """Load custom user plugins from ~/.jarvis-os/plugins/*.py.

        Each plugin file may expose a `register(registry, context)` function.
        """
        loaded: list[str] = []
        if not plugins_dir.exists():
            return loaded
        for py_file in sorted(plugins_dir.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            try:
                spec = importlib.util.spec_from_file_location(
                    f"jarvis_plugin_{py_file.stem}", py_file
                )
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    reg_fn = getattr(module, "register", None)
                    if callable(reg_fn):
                        reg_fn(self, context)
                        loaded.append(py_file.name)
            except Exception:
                continue
        return loaded

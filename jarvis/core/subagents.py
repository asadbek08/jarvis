"""Subagent delegation & parallel worker orchestration for JARVIS OS (Orca-style)."""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING, Any, Literal

from jarvis.llm.brain_router import build_local_workspace_context
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec

if TYPE_CHECKING:
    from jarvis.core.agent import JarvisAgent

SubagentMode = Literal["research", "worker", "deep"]

_READONLY_SUBAGENT_TOOLS = frozenset(
    {
        "read_file",
        "list_directory",
        "search_files",
        "web_search",
        "web_fetch",
        "recall_facts",
        "read_skill",
        "system_info",
        "list_running_apps",
        "get_app_logs",
        "browser_list_tabs",
        "list_automations",
    }
)

_DISALLOWED_IN_CHILD = frozenset({"spawn_subagent", "run_parallel_subagents"})


def _filtered_registry(parent_registry: ToolRegistry, mode: SubagentMode) -> ToolRegistry:
    sub_reg = ToolRegistry()
    for spec in parent_registry.list_tools():
        if spec.name in _DISALLOWED_IN_CHILD:
            continue
        if mode == "research" and spec.name not in _READONLY_SUBAGENT_TOOLS:
            continue
        sub_reg.register(spec)
    return sub_reg


class SubagentOrchestrator:
    """Spawns isolated child research/worker/deep subagents (individually or in parallel)."""

    def __init__(self, parent_agent: JarvisAgent, max_subagent_steps: int = 6) -> None:
        self.parent_agent = parent_agent
        self.max_subagent_steps = max_subagent_steps

    async def run_subagent(
        self,
        role: str,
        task: str,
        mode: SubagentMode = "research",
        provider: str = "auto",
    ) -> dict[str, Any]:
        clean_role = (role or "Specialist").strip()[:60]
        clean_task = (task or "").strip()
        if not clean_task:
            return {"ok": False, "role": clean_role, "mode": mode, "output": "Empty subagent task."}

        # 1. Deep Subscription Subagent when requested & available
        bm = self.parent_agent.brain_manager
        if mode == "deep" and bm is not None:
            chosen = provider if provider in ("claude", "codex", "gemini") else bm.pick_subscription_provider(clean_task)
            if chosen:
                sys_ctx = (
                    f"You are a focused JARVIS subagent acting as '{clean_role}'. "
                    "Complete ONLY the delegated task thoroughly and return a concise, verified report.\n\n"
                    + build_local_workspace_context()
                )
                ok, reply, label = await bm.ask_subscription_cli(
                    chosen,
                    clean_task,
                    system_context=sys_ctx,
                )
                if ok and reply:
                    return {
                        "ok": True,
                        "role": clean_role,
                        "mode": "deep",
                        "model": label,
                        "output": reply,
                    }

        # 2. Isolated child JarvisAgent with scoped registry & capped steps
        from jarvis.core.agent import JarvisAgent

        child_settings = self.parent_agent.settings.model_copy(
            update={"max_steps": min(self.max_subagent_steps, self.parent_agent.settings.max_steps)}
        )
        child_registry = _filtered_registry(self.parent_agent.registry, mode if mode in ("research", "worker") else "research")
        child_agent = JarvisAgent(
            settings=child_settings,
            llm_pool=self.parent_agent.llm_pool,
            registry=child_registry,
            memory=self.parent_agent.memory,
            browser_manager=self.parent_agent.browser_manager if mode == "worker" else None,
            face_auth=self.parent_agent.face_auth,
            skill_manager=self.parent_agent.skill_manager,
            brain_manager=None,  # Keep child deterministic inside tool-calling loop
            allow_subagents=False,
        )
        scoped_prompt = (
            f"[SUBAGENT ROLE: {clean_role} | MODE: {mode}]\n"
            f"Complete this delegated subtask and return a crisp, factual result:\n{clean_task}"
        )
        session_id = f"subagent-{uuid.uuid4().hex[:10]}"
        res = await child_agent.run_turn(
            scoped_prompt,
            session_id=session_id,
            brain_mode="instant" if mode == "research" else "auto",
            stream=False,
        )
        return {
            "ok": True,
            "role": clean_role,
            "mode": mode,
            "model": res.model_used,
            "steps": res.steps_taken,
            "output": res.reply,
        }

    async def run_parallel(self, tasks: list[dict[str, Any]], max_workers: int = 5) -> list[dict[str, Any]]:
        capped = list(tasks[:max_workers])
        coros = [
            self.run_subagent(
                role=str(t.get("role") or f"Worker-{idx}"),
                task=str(t.get("task") or ""),
                mode=str(t.get("mode") or "research"),  # type: ignore[arg-type]
                provider=str(t.get("provider") or "auto"),
            )
            for idx, t in enumerate(capped, 1)
        ]
        raw_results = await asyncio.gather(*coros, return_exceptions=True)
        out: list[dict[str, Any]] = []
        for idx, r in enumerate(raw_results, 1):
            if isinstance(r, Exception):
                out.append(
                    {
                        "ok": False,
                        "role": str(capped[idx - 1].get("role") or f"Worker-{idx}"),
                        "mode": str(capped[idx - 1].get("mode") or "research"),
                        "output": f"Subagent failed: {r}",
                    }
                )
            else:
                out.append(r)
        return out


def register_subagent_tools(registry: ToolRegistry, orchestrator: SubagentOrchestrator) -> None:
    async def spawn_subagent(
        role: str,
        task: str,
        mode: str = "research",
        provider: str = "auto",
    ) -> ToolResult:
        eff_mode: SubagentMode = mode if mode in ("research", "worker", "deep") else "research"  # type: ignore[assignment]
        res = await orchestrator.run_subagent(role=role, task=task, mode=eff_mode, provider=provider)
        header = f"[{res['role']} ({res.get('model', eff_mode)})]"
        return ToolResult(ok=bool(res.get("ok")), output=f"{header}\n{res.get('output', '')}", data=res)

    async def run_parallel_subagents(tasks: list[dict[str, Any]]) -> ToolResult:
        if not tasks or not isinstance(tasks, list):
            return ToolResult(ok=False, output="Provide a non-empty list of {role, task, mode} objects.")
        results = await orchestrator.run_parallel(tasks)
        blocks = []
        for r in results:
            status = "OK" if r.get("ok") else "FAILED"
            blocks.append(f"### {r['role']} [{status} | {r.get('model', r.get('mode', ''))}]\n{r.get('output', '')}")
        all_ok = any(r.get("ok") for r in results)
        return ToolResult(
            ok=all_ok,
            output="\n\n".join(blocks),
            data={"count": len(results), "results": results},
        )

    registry.register(
        ToolSpec(
            name="spawn_subagent",
            description=(
                "Delegate a scoped subtask to an isolated child agent (research=read-only exploration, "
                "worker=can edit files/run commands, deep=connected Claude/Codex/Gemini CLI)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "role": {"type": "string", "description": "Short 2-4 word role (e.g. 'Codebase Researcher')."},
                    "task": {"type": "string", "description": "Clear, self-contained task description and what to return."},
                    "mode": {
                        "type": "string",
                        "enum": ["research", "worker", "deep"],
                        "description": "Execution mode (default 'research').",
                    },
                    "provider": {
                        "type": "string",
                        "enum": ["auto", "claude", "codex", "gemini"],
                        "description": "Preferred subscription CLI when mode='deep'.",
                    },
                },
                "required": ["role", "task"],
            },
            handler=spawn_subagent,
            category="memory",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="run_parallel_subagents",
            description=(
                "Fan out up to 5 independent research/analysis/worker subtasks concurrently in parallel "
                "and return all results together (Orca-style parallel delegation)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "tasks": {
                        "type": "array",
                        "description": "List of independent subtasks to run in parallel.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "role": {"type": "string"},
                                "task": {"type": "string"},
                                "mode": {"type": "string", "enum": ["research", "worker", "deep"]},
                                "provider": {"type": "string", "enum": ["auto", "claude", "codex", "gemini"]},
                            },
                            "required": ["role", "task"],
                        },
                    },
                },
                "required": ["tasks"],
            },
            handler=run_parallel_subagents,
            category="memory",
            risk_level="low",
        )
    )

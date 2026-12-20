"""Persistent scheduled automations, timers, and 5-field cron runner for JARVIS OS (Orca-style)."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Awaitable, Callable

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec

JobRunner = Callable[[str, str], Awaitable[dict[str, Any]]]
NotifyCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


def _parse_cron_field(field: str, min_v: int, max_v: int) -> set[int]:
    values: set[int] = set()
    for part in field.split(","):
        part = part.strip()
        if not part:
            continue
        step = 1
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = max(1, int(step_s))
        else:
            base = part
        if base == "*":
            start, end = min_v, max_v
        elif "-" in base:
            a, b = base.split("-", 1)
            start, end = int(a), int(b)
        else:
            start = end = int(base)
        for v in range(start, end + 1, step):
            if min_v <= v <= max_v:
                values.add(v)
    if not values:
        raise ValueError(f"Invalid cron field: {field!r}")
    return values


def validate_cron_expression(expr: str) -> tuple[set[int], set[int], set[int], set[int], set[int]]:
    """Parse standard 5-field cron: minute hour day-of-month month day-of-week (0/7=Sun..6=Sat)."""
    parts = (expr or "").strip().split()
    if len(parts) != 5:
        raise ValueError("Cron expression must have exactly 5 fields: 'MIN HOUR DOM MON DOW'")
    mins = _parse_cron_field(parts[0], 0, 59)
    hrs = _parse_cron_field(parts[1], 0, 23)
    doms = _parse_cron_field(parts[2], 1, 31)
    months = _parse_cron_field(parts[3], 1, 12)
    raw_dows = _parse_cron_field(parts[4], 0, 7)
    dows = {0 if d == 7 else d for d in raw_dows}
    return mins, hrs, doms, months, dows


def next_cron_timestamp(expr: str, after_ts: float | None = None) -> float:
    """Compute the next local timestamp matching a 5-field cron expression."""
    mins, hrs, doms, months, dows = validate_cron_expression(expr)
    base = datetime.fromtimestamp(after_ts if after_ts is not None else time.time())
    cand = base.replace(second=0, microsecond=0) + timedelta(minutes=1)
    # Search up to 366 days ahead
    limit = cand + timedelta(days=366)
    while cand <= limit:
        if cand.month not in months:
            # Jump to 1st of next month
            if cand.month == 12:
                cand = cand.replace(year=cand.year + 1, month=1, day=1, hour=0, minute=0)
            else:
                cand = cand.replace(month=cand.month + 1, day=1, hour=0, minute=0)
            continue
        # Convert Python weekday (Mon=0..Sun=6) to cron DOW (Sun=0..Sat=6)
        cron_dow = (cand.weekday() + 1) % 7
        if cand.day not in doms or cron_dow not in dows:
            cand = (cand + timedelta(days=1)).replace(hour=0, minute=0)
            continue
        if cand.hour not in hrs:
            cand = (cand + timedelta(hours=1)).replace(minute=0)
            continue
        if cand.minute in mins:
            return cand.timestamp()
        cand += timedelta(minutes=1)
    raise ValueError(f"Could not find next occurrence within 1 year for cron {expr!r}")


@dataclass
class ScheduledJob:
    id: str
    name: str
    prompt: str
    kind: str  # "cron" | "interval" | "once"
    cron_expression: str = ""
    interval_minutes: int = 0
    delay_seconds: int = 0
    max_runs: int = 0  # 0 = unlimited for recurring, 1 for once
    enabled: bool = True
    created_at: float = 0.0
    next_run_at: float = 0.0
    last_run_at: float | None = None
    last_status: str = "pending"
    last_reply: str = ""
    run_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["next_run_iso"] = (
            datetime.fromtimestamp(self.next_run_at).isoformat(timespec="seconds")
            if self.next_run_at
            else None
        )
        return d


class AutomationScheduler:
    """Background persistent cron & timer runner wired directly into JarvisAgent."""

    def __init__(
        self,
        settings: JarvisSettings,
        runner: JobRunner | None = None,
        on_notify: NotifyCallback | None = None,
        poll_interval: float = 15.0,
    ) -> None:
        self.settings = settings
        self.store_path: Path = settings.data_dir / "schedules.json"
        self.runner = runner
        self.on_notify = on_notify
        self.poll_interval = poll_interval
        self._jobs: dict[str, ScheduledJob] = {}
        self._running_ids: set[str] = set()
        self._loop_task: asyncio.Task[Any] | None = None
        self._load()

    def _load(self) -> None:
        if not self.store_path.exists():
            self._jobs = {}
            return
        try:
            raw = json.loads(self.store_path.read_text(encoding="utf-8"))
            jobs: dict[str, ScheduledJob] = {}
            for item in raw if isinstance(raw, list) else []:
                if isinstance(item, dict) and item.get("id"):
                    jobs[str(item["id"])] = ScheduledJob(**item)
            self._jobs = jobs
        except Exception:
            self._jobs = {}

    def _save(self) -> None:
        self.store_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(j) for j in self._jobs.values()]
        self.store_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def list_jobs(self) -> list[dict[str, Any]]:
        return [j.to_dict() for j in sorted(self._jobs.values(), key=lambda x: x.created_at)]

    def add_job(
        self,
        name: str,
        prompt: str,
        cron_expression: str = "",
        delay_seconds: int = 0,
        interval_minutes: int = 0,
        max_runs: int = 0,
    ) -> ScheduledJob:
        clean_name = (name or "Scheduled Task").strip()[:80]
        clean_prompt = (prompt or "").strip()
        if not clean_prompt:
            raise ValueError("Prompt cannot be empty.")

        now = time.time()
        cron = (cron_expression or "").strip()
        if cron:
            nxt = next_cron_timestamp(cron, after_ts=now)
            kind = "cron"
            eff_max = max(0, int(max_runs or 0))
        elif interval_minutes and int(interval_minutes) > 0:
            mins = int(interval_minutes)
            nxt = now + mins * 60
            kind = "interval"
            eff_max = max(0, int(max_runs or 0))
        elif delay_seconds and int(delay_seconds) > 0:
            nxt = now + int(delay_seconds)
            kind = "once"
            eff_max = 1
        else:
            raise ValueError("Provide one of: cron_expression, interval_minutes (>0), or delay_seconds (>0).")

        job = ScheduledJob(
            id=f"job-{uuid.uuid4().hex[:8]}",
            name=clean_name,
            prompt=clean_prompt,
            kind=kind,
            cron_expression=cron,
            interval_minutes=int(interval_minutes or 0),
            delay_seconds=int(delay_seconds or 0),
            max_runs=eff_max,
            enabled=True,
            created_at=now,
            next_run_at=nxt,
        )
        self._jobs[job.id] = job
        self._save()
        return job

    def cancel_job(self, job_id: str) -> bool:
        if job_id not in self._jobs:
            return False
        del self._jobs[job_id]
        self._save()
        return True

    def _compute_next(self, job: ScheduledJob, now: float) -> float:
        if job.kind == "once":
            return 0.0
        if job.kind == "interval" and job.interval_minutes > 0:
            return now + job.interval_minutes * 60
        if job.kind == "cron" and job.cron_expression:
            return next_cron_timestamp(job.cron_expression, after_ts=now)
        return 0.0

    async def execute_job(self, job_id: str) -> dict[str, Any]:
        job = self._jobs.get(job_id)
        if job is None:
            return {"ok": False, "error": f"Automation '{job_id}' not found."}
        if job_id in self._running_ids:
            return {"ok": False, "error": f"Automation '{job_id}' is already running."}

        self._running_ids.add(job_id)
        now = time.time()
        try:
            if self.runner is None:
                res = {"ok": False, "reply": "No runner configured.", "model": "scheduler"}
            else:
                res = await self.runner(job.id, job.prompt)
            job.last_run_at = now
            job.run_count += 1
            job.last_status = "ok" if res.get("ok", True) else "error"
            job.last_reply = str(res.get("reply") or "")[:1500]
            if (job.max_runs and job.run_count >= job.max_runs) or job.kind == "once":
                job.enabled = False
                job.next_run_at = 0.0
            else:
                job.next_run_at = self._compute_next(job, time.time())
            self._save()

            event = {
                "type": "schedule_fired",
                "job_id": job.id,
                "name": job.name,
                "ok": job.last_status == "ok",
                "reply": job.last_reply,
                "model": res.get("model", ""),
                "run_count": job.run_count,
                "next_run_iso": job.to_dict()["next_run_iso"],
            }
            if self.on_notify is not None:
                nres = self.on_notify(event)
                if hasattr(nres, "__await__"):
                    await nres
            return {"ok": True, "job": job.to_dict(), "result": res}
        except Exception as exc:
            job.last_run_at = now
            job.last_status = "error"
            job.last_reply = f"Error: {exc}"[:600]
            job.next_run_at = self._compute_next(job, time.time()) if job.enabled and job.kind != "once" else 0.0
            self._save()
            return {"ok": False, "error": str(exc), "job": job.to_dict()}
        finally:
            self._running_ids.discard(job_id)

    async def tick(self) -> list[str]:
        """Run any due enabled jobs immediately; returns list of triggered job IDs."""
        now = time.time()
        due = [
            j.id
            for j in self._jobs.values()
            if j.enabled and j.next_run_at > 0 and j.next_run_at <= now and j.id not in self._running_ids
        ]
        for jid in due:
            asyncio.create_task(self.execute_job(jid))
        return due

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except asyncio.CancelledError:
                raise
            except Exception:
                pass
            await asyncio.sleep(self.poll_interval)

    def start(self) -> None:
        if self._loop_task is None or self._loop_task.done():
            self._loop_task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._loop_task is not None and not self._loop_task.done():
            self._loop_task.cancel()
            try:
                await self._loop_task
            except asyncio.CancelledError:
                pass
        self._loop_task = None


def register_scheduler_tools(registry: ToolRegistry, scheduler: AutomationScheduler) -> None:
    def schedule_automation(
        name: str,
        prompt: str,
        cron_expression: str = "",
        delay_seconds: int = 0,
        interval_minutes: int = 0,
        max_runs: int = 0,
    ) -> ToolResult:
        try:
            job = scheduler.add_job(
                name=name,
                prompt=prompt,
                cron_expression=cron_expression,
                delay_seconds=delay_seconds,
                interval_minutes=interval_minutes,
                max_runs=max_runs,
            )
            info = job.to_dict()
            return ToolResult(
                ok=True,
                output=(
                    f"Scheduled automation `{job.id}` ({job.name}, kind={job.kind}).\n"
                    f"Next run: {info['next_run_iso']}\nPrompt: {job.prompt}"
                ),
                data=info,
            )
        except Exception as exc:
            return ToolResult(ok=False, output=f"Could not create schedule: {exc}")

    def list_automations() -> ToolResult:
        jobs = scheduler.list_jobs()
        if not jobs:
            return ToolResult(ok=True, output="No scheduled automations configured.", data={"jobs": []})
        lines = []
        for j in jobs:
            sched = j["cron_expression"] or (f"every {j['interval_minutes']}m" if j["interval_minutes"] else f"once ({j['delay_seconds']}s)")
            state = "active" if j["enabled"] else "completed"
            lines.append(
                f"- `{j['id']}` **{j['name']}** [{state} | {sched}] — next: {j['next_run_iso'] or 'none'} | runs: {j['run_count']}"
            )
        return ToolResult(ok=True, output="\n".join(lines), data={"jobs": jobs})

    def cancel_automation(job_id: str) -> ToolResult:
        ok = scheduler.cancel_job(job_id)
        if not ok:
            return ToolResult(ok=False, output=f"Automation `{job_id}` not found.")
        return ToolResult(ok=True, output=f"Cancelled and removed automation `{job_id}`.")

    async def run_automation_now(job_id: str) -> ToolResult:
        res = await scheduler.execute_job(job_id)
        if not res.get("ok"):
            return ToolResult(ok=False, output=str(res.get("error") or "Run failed."))
        reply = res.get("result", {}).get("reply", "")
        return ToolResult(ok=True, output=f"Executed `{job_id}`:\n{reply[:1600]}", data=res)

    registry.register(
        ToolSpec(
            name="schedule_automation",
            description=(
                "Schedule a persistent one-shot timer (delay_seconds), recurring interval (interval_minutes), "
                "or 5-field cron automation (cron_expression like '0 9 * * *' for daily 9am) that JARVIS executes autonomously."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Short label (e.g. 'Daily Work Summary')."},
                    "prompt": {"type": "string", "description": "Instruction JARVIS will execute when triggered."},
                    "cron_expression": {"type": "string", "description": "5-field cron 'MIN HOUR DOM MON DOW'."},
                    "delay_seconds": {"type": "integer", "description": "One-shot timer delay in seconds."},
                    "interval_minutes": {"type": "integer", "description": "Recurring interval in minutes."},
                    "max_runs": {"type": "integer", "description": "Optional max executions (0 = unlimited)."},
                },
                "required": ["name", "prompt"],
            },
            handler=schedule_automation,
            category="automation",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="list_automations",
            description="List all saved JARVIS timers, recurring intervals, and cron automations.",
            parameters={"type": "object", "properties": {}},
            handler=list_automations,
            category="automation",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="cancel_automation",
            description="Cancel and delete a scheduled automation by its job_id.",
            parameters={
                "type": "object",
                "properties": {"job_id": {"type": "string", "description": "Job ID returned by list_automations."}},
                "required": ["job_id"],
            },
            handler=cancel_automation,
            category="automation",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="run_automation_now",
            description="Trigger an existing scheduled automation immediately to test or run it on demand.",
            parameters={
                "type": "object",
                "properties": {"job_id": {"type": "string", "description": "Job ID to execute now."}},
                "required": ["job_id"],
            },
            handler=run_automation_now,
            category="automation",
            risk_level="medium",
        )
    )

"""Zero-latency Auto-Brain Router & Official Subscription CLI Deep Brains (Claude, ChatGPT Codex, Gemini).

Classifies every user task in <0.1ms (pure local deterministic rules — zero extra LLM hop):
  - `reflex`: ultra-fast (~500ms) conversational / quick replies via OpenRouter Fast Pool
  - `action`: tool-calling OS/web/portal/email/study execution via fastest reliable tool model
  - `vision`: screen/image analysis via vision-capable model
  - `deep`:   complex reasoning, math/CS proofs, architecture, debugging, long analysis ->
              automatically routes to the user's connected official Subscription CLI
              (Claude Pro/Max `claude`, ChatGPT Plus/Pro `codex`, or Google `gemini`) when
              logged in, or smoothly falls back to the strongest OpenRouter reasoning model.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psutil

from jarvis.config import JarvisSettings

BrainTier = Literal["reflex", "action", "deep", "vision"]
BrainMode = Literal["auto", "instant", "deep"]
SubProvider = Literal["claude", "codex", "gemini"]
EffortLevel = Literal["low", "medium", "high"]

_HIGH_EFFORT_RE = re.compile(
    r"\b(think\s+deeply|formal\s+proof|mathematical\s+proof|prove\s+that|derive\s+|"
    r"security\s+audit|root\s+cause|distributed\s+consensus|system\s+architecture|"
    r"race\s+condition|deadlock|thesis|research\s+paper|comprehensive|in\s+depth|deep\s+dive)\b",
    re.I,
)

_MEDIUM_EFFORT_RE = re.compile(
    r"\b(compare|trade-?offs?|architecture|design\s+a|refactor|debug|code\s+review|"
    r"review\s+(?:this|my|the)\s+(?:code|pr|diff|commit)|optimize|roadmap|study\s+plan|"
    r"strategy|strategies|algorithm|complexity|big\s+o|implement|build\s+a)\b",
    re.I,
)

_CODEX_STRENGTH_RE = re.compile(
    r"\b(unit\s+test|pytest|algorithm|big\s+o|dynamic\s+programming|leetcode|"
    r"math(?:ematical)?\s+proof|formal\s+proof|derive|verify\s+(?:the\s+)?code|code\s+review|inspect\s+diff)\b",
    re.I,
)

_GEMINI_STRENGTH_RE = re.compile(
    r"\b(summarize\s+all|long\s+context|research\s+(?:across|report|online)|"
    r"compare\s+multiple|market\s+strategies|literature\s+review)\b",
    re.I,
)

_DEEP_KEYWORDS = (
    "think deeply",
    "deeply",
    "deep dive",
    "in depth",
    "step by step proof",
    "prove that",
    "mathematical proof",
    "formal proof",
    "derive ",
    "architecture",
    "system design",
    "design a ",
    "trade-off",
    "tradeoff",
    "compare in detail",
    "critique",
    "review my thesis",
    "thesis",
    "research paper",
    "algorithm complexity",
    "big o",
    "dynamic programming",
    "debug this",
    "root cause",
    "optimize this",
    "refactor",
    "security audit",
    "business plan",
    "strategy",
    "use claude",
    "ask claude",
    "use chatgpt",
    "ask chatgpt",
    "use codex",
    "use gemini",
    "ask gemini",
    "hard problem",
    "complex problem",
    "solve this carefully",
)

_LOCAL_TOOL_RE = re.compile(
    r"\b(portal|university|polito|email|gmail|outlook|inbox|telegram|mcq|mcqs|quiz|"
    r"flashcard|flashcards|anki|clone|screenshot|clipboard|battery|temperature|fan|"
    r"running\s+apps?|stop\s+(?:the\s+)?app|app\s+logs|remember\s+(?:that|my)|"
    r"what\s+do\s+you\s+remember|recall\s+(?:my\s+)?facts?|"
    r"schedule\s+(?:a|an|this|me)|remind\s+me|set\s+a\s+timer|cron\s+job|every\s+(?:morning|day|hour|week)|"
    r"list\s+automations|cancel\s+automation|inline\s+visual|create\s+(?:a|an)\s+(?:chart|diagram|dashboard|visual|mockup)|"
    r"open\s+(?:my\s+)?(?:portal|telegram|inbox|email|gmail|outlook))\b",
    re.I,
)

# Orca-style primary routing: substantive coding, git, file, engineering, writing & technical tasks
# go directly to the connected Antigravity (agy) / Claude / Codex subscription brain in Auto mode.
_ORCA_SUBSTANTIVE_RE = re.compile(
    r"\b(fix|bug|error|traceback|crash|failing|pytest|tests?|git|commit|branch|diff|pr|"
    r"pull\s+request|codebase|repo|repository|function|class|module|endpoint|api|database|sql|"
    r"python|typescript|javascript|react|nextjs|fastapi|docker|linux|bash|shell|script|"
    r"edit\s+(?:the\s+)?file|update\s+(?:the\s+)?code|add\s+a\s+feature|implement|build|create\s+(?:a|an)\s+(?:script|tool|app|service|component)|"
    r"summarize|summarise|translate|rewrite|draft|audit|inspect|check\s+(?:my|the)\s+(?:project|code|repo|git|server|workspace))\b",
    re.I,
)

_WEB_LOOKUP_RE = re.compile(
    r"\b(search|stock|stocks|price|prices|weather|news|right\s+now|how\s+much\s+is|"
    r"current\s+price|today'?s|live\s+price|latest|market|markets|trading)\b",
    re.I,
)

_EXPLICIT_SUB_RE = re.compile(r"\b(use|ask|with)\s+(claude|chatgpt|codex|gemini)\b", re.I)

_DEEP_INTENT_RE = re.compile(
    r"\b(explain|analyze|analyse|compare|contrast|strategy|strategies|architecture|"
    r"architect|system\s+design|design\s+a|trade-?offs?|pros\s+and\s+cons|critique|"
    r"review|evaluate|prove|proof|derive|algorithm|complexity|big\s+o|dynamic\s+programming|"
    r"debug|root\s+cause|refactor|optimize|security\s+audit|thesis|research\s+paper|"
    r"essay|report|roadmap|business\s+plan|study\s+plan|in\s+depth|deep\s+dive|deeply|"
    r"thorough|thoroughly|comprehensive|step\s+by\s+step|solve\s+this|hard\s+problem|"
    r"complex\s+problem|write\s+(?:a|an|the)\s+(?:code|script|program|essay|guide|plan|report)|"
    r"what\s+are\s+the\s+best|how\s+does\s+.+\s+work|why\s+does)\b",
    re.I,
)

_VISION_KEYWORDS = (
    "screenshot",
    "my screen",
    "the screen",
    "on screen",
    "analyze screen",
    "inspect screen",
    "look at screen",
)

_SMALLTALK_RE = re.compile(
    r"^(hi|hello|hey|hey jarvis|hi jarvis|good morning|good afternoon|good evening|"
    r"how are you|how is it going|what'?s up|thanks|thank you|ok|okay|nice|cool|got it|yes|no|sure)[!?. ]*$",
    re.I,
)

SUBSCRIPTION_SPECS: dict[str, dict[str, Any]] = {
    "claude": {
        "name": "Claude Pro / Max",
        "binary": "claude",
        "npm_pkg": "@anthropic-ai/claude-code",
        "login_cmd": ["claude", "login"],
        "auth_paths": [
            Path.home() / ".claude" / ".credentials.json",
        ],
        "env_keys": ["ANTHROPIC_API_KEY"],
        "best_for": "Deep reasoning, architecture, writing, coding & debugging",
        "default_models": [
            {"id": "", "label": "Auto (CLI Default)"},
            {"id": "sonnet", "label": "Claude Sonnet (Latest)"},
            {"id": "opus", "label": "Claude Opus (Latest)"},
            {"id": "haiku", "label": "Claude Haiku (Latest)"},
        ],
    },
    "codex": {
        "name": "ChatGPT Plus / Pro (Codex)",
        "binary": "codex",
        "npm_pkg": "@openai/codex",
        "login_cmd": ["codex", "login"],
        "auth_paths": [
            Path.home() / ".codex" / "auth.json",
        ],
        "env_keys": ["OPENAI_API_KEY"],
        "best_for": "Math/CS reasoning, coding, problem solving & verification",
        "default_models": [
            {"id": "", "label": "Auto (CLI Default)"},
            {"id": "gpt-5.4", "label": "GPT-5.4"},
            {"id": "gpt-5.3-codex", "label": "GPT-5.3 Codex"},
            {"id": "o3", "label": "OpenAI o3"},
        ],
    },
    "gemini": {
        "name": "Google Gemini Pro (Antigravity CLI)",
        "binary": "agy",
        "fallback_binary": "gemini",
        "npm_pkg": "@google/gemini-cli",
        "login_cmd": ["agy", "login"],
        "auth_paths": [
            Path.home() / ".gemini" / "antigravity",
            Path.home() / ".gemini" / "oauth_creds.json",
            Path.home() / ".gemini" / "google_accounts.json",
        ],
        "env_keys": ["GEMINI_API_KEY", "GOOGLE_API_KEY"],
        "best_for": "Gemini Pro deep reasoning, long-context synthesis & research",
        "default_models": [
            {"id": "", "label": "Auto (CLI Default)"},
            {"id": "gemini-4-neon-high", "label": "Gemini Neon (High)"},
            {"id": "gemini-4-neon-xhigh", "label": "Gemini Neon (XHigh)"},
            {"id": "gemini-4-carbon-high", "label": "Gemini Carbon (High)"},
            {"id": "gemini-helium-high", "label": "Gemini Helium (High)"},
            {"id": "gemini-4-hydrogen-high", "label": "Gemini Hydrogen (High)"},
            {"id": "gemini-pro-orchestrator-neon", "label": "Orchestrator (Neon)"},
        ],
    },
}


@dataclass
class BrainDecision:
    tier: BrainTier
    use_subscription_cli: bool
    provider: str  # "openrouter" | "claude" | "codex" | "gemini"
    reason: str
    speed_mode: Literal["instant", "balanced"]
    needs_web_prefetch: bool = False
    model_override: str = ""
    effort: EffortLevel = "low"
    fallback_providers: tuple[str, ...] = ()


def classify_effort(user_text: str, tier: BrainTier = "deep") -> EffortLevel:
    """Calibrate reasoning effort (`low` | `medium` | `high`) to task complexity."""
    if tier in ("reflex", "vision"):
        return "low"
    text = (user_text or "").strip()
    if _HIGH_EFFORT_RE.search(text) or (len(text) >= 240 and bool(_DEEP_INTENT_RE.search(text))):
        return "high"
    if _MEDIUM_EFFORT_RE.search(text) or len(text) >= 120:
        return "medium"
    return "low"


def build_local_workspace_context() -> str:
    """Summarize local project directories and active localhost dev ports for deep subscription CLIs."""
    home = Path.home()
    found_projects: list[str] = []
    markers = (".git", "package.json", "pyproject.toml", "README.md")

    def _scan_dir(base: Path, max_depth: int, depth: int = 0) -> None:
        if len(found_projects) >= 35 or not base.exists() or not base.is_dir():
            return
        try:
            entries = sorted(base.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if len(found_projects) >= 35:
                return
            if not entry.is_dir() or entry.name.startswith(".") or entry.name in ("node_modules", ".venv", "venv", "__pycache__", "dist", "build"):
                continue
            has_marker = any((entry / m).exists() for m in markers)
            if has_marker:
                found_projects.append(str(entry))
            if depth + 1 < max_depth and not (entry / ".git").exists():
                _scan_dir(entry, max_depth, depth + 1)

    _scan_dir(home / "Projects", max_depth=3)
    _scan_dir(home / "JarvisApps", max_depth=2)

    active_ports: list[int] = []
    try:
        seen_ports: set[int] = set()
        for conn in psutil.net_connections(kind="inet"):
            if conn.status == psutil.CONN_LISTEN and conn.laddr:
                port = int(conn.laddr.port)
                if 3000 <= port <= 9999 and port != 8766 and port not in seen_ports:
                    seen_ports.add(port)
                    active_ports.append(port)
        active_ports.sort()
    except Exception:
        pass

    lines = ["LOCAL MACHINE WORKSPACE MAP:"]
    lines.append(f"- Home Directory: {home}")
    if found_projects:
        lines.append("- Discovered Local Projects & Git Repos:")
        for p in found_projects:
            lines.append(f"  - {p}")
    else:
        lines.append("- Discovered Local Projects: (none found under ~/Projects or ~/JarvisApps)")
    if active_ports:
        lines.append("- Currently Listening Localhost Dev Ports: " + ", ".join(f"http://localhost:{pt}" for pt in active_ports))
    else:
        lines.append("- Currently Listening Localhost Dev Ports: (none detected in 3000-9999)")
    return "\n".join(lines)


class SubscriptionBrainManager:
    """Detects, manages, installs, and invokes official subscription CLIs + fast Auto-Brain routing."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.config_path = settings.data_dir / "brain_config.json"
        self.brain_mode: BrainMode = "auto"
        self.preferred_deep_provider: str = "auto"  # "auto" | "claude" | "codex" | "gemini" | "openrouter"
        self.provider_models: dict[str, str] = {}
        self._available_models: dict[str, list[dict[str, str]]] = {}
        self._usage_limits: dict[str, dict[str, Any]] = {}
        self._last_usage_sync: float = 0.0
        self._last_models_sync: float = 0.0
        self._load_config()

    def _load_config(self) -> None:
        if self.config_path.exists():
            try:
                data = json.loads(self.config_path.read_text(encoding="utf-8"))
                bm = str(data.get("brain_mode") or "auto")
                if bm in ("auto", "instant", "deep"):
                    self.brain_mode = bm  # type: ignore[assignment]
                pref = str(data.get("preferred_deep_provider") or "auto")
                if pref in ("auto", "claude", "codex", "gemini", "openrouter"):
                    self.preferred_deep_provider = pref
                raw_pm = data.get("provider_models")
                if isinstance(raw_pm, dict):
                    self.provider_models = {
                        str(k): str(v).strip()
                        for k, v in raw_pm.items()
                        if str(k) in SUBSCRIPTION_SPECS and str(v).strip()
                    }
            except Exception:
                pass

    def _save_config(self) -> None:
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        self.config_path.write_text(
            json.dumps(
                {
                    "brain_mode": self.brain_mode,
                    "preferred_deep_provider": self.preferred_deep_provider,
                    "provider_models": self.provider_models,
                    "updated_at": time.time(),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def set_preferences(
        self,
        brain_mode: str | None = None,
        preferred_deep_provider: str | None = None,
        provider_models: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        if brain_mode in ("auto", "instant", "deep"):
            self.brain_mode = brain_mode  # type: ignore[assignment]
        if preferred_deep_provider in ("auto", "claude", "codex", "gemini", "openrouter"):
            self.preferred_deep_provider = preferred_deep_provider
        if isinstance(provider_models, dict):
            for k, v in provider_models.items():
                if k in SUBSCRIPTION_SPECS:
                    clean_v = str(v or "").strip()
                    if clean_v and clean_v != "auto":
                        self.provider_models[k] = clean_v
                    else:
                        self.provider_models.pop(k, None)
        self._save_config()
        return self.status()

    def _find_binary(self, binary_name: str) -> str | None:
        found = shutil.which(binary_name)
        if found:
            return found
        for extra_dir in (
            Path.home() / ".local" / "bin",
            Path.home() / ".npm-global" / "bin",
            Path("/usr/local/bin"),
        ):
            cand = extra_dir / binary_name
            if cand.exists() and os.access(cand, os.X_OK):
                return str(cand)
        return None

    def _provider_status(self, key: str) -> dict[str, Any]:
        spec = SUBSCRIPTION_SPECS[key]
        bin_path = self._find_binary(spec["binary"])
        active_bin = spec["binary"]
        if not bin_path and spec.get("fallback_binary"):
            bin_path = self._find_binary(spec["fallback_binary"])
            if bin_path:
                active_bin = spec["fallback_binary"]
        installed = bool(bin_path)
        has_auth_file = any(
            (p.is_dir() and any(p.iterdir())) if p.is_dir() else (p.exists() and p.stat().st_size > 10)
            for p in spec["auth_paths"]
        )
        has_env = any(bool(os.environ.get(ek)) for ek in spec["env_keys"])
        connected = installed and (has_auth_file or has_env)
        usage_info = self._usage_limits.get(key)
        avail_models = self._available_models.get(key) or list(spec.get("default_models") or [])
        sel_model = self.provider_models.get(key, "")
        sel_label = next(
            (m["label"] for m in avail_models if m["id"] == sel_model),
            sel_model or "Auto (Default)",
        )
        return {
            "id": key,
            "name": spec["name"],
            "binary": active_bin,
            "binary_path": bin_path,
            "npm_pkg": spec["npm_pkg"],
            "installed": installed,
            "connected": connected,
            "state": "connected" if connected else ("sign_in_needed" if installed else "not_installed"),
            "best_for": spec["best_for"],
            "login_command": " ".join(spec["login_cmd"]),
            "install_command": f"npm install -g {spec['npm_pkg']}",
            "usage": usage_info,
            "selected_model": sel_model,
            "selected_model_label": sel_label,
            "available_models": avail_models,
        }

    @staticmethod
    def _parse_pct(raw_val: str) -> int | None:
        m = re.search(r"(\d+)\s*%", raw_val or "")
        return int(m.group(1)) if m else None

    @staticmethod
    def _format_reset_eta(iso_str: str) -> str:
        from datetime import datetime, timezone

        s = (iso_str or "").strip()
        if not s:
            return ""
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            delta_s = int((dt - datetime.now(timezone.utc)).total_seconds())
            if delta_s <= 0:
                return "now"
            days, rem = divmod(delta_s, 86400)
            hrs, rem = divmod(rem, 3600)
            mins = rem // 60
            if days > 0:
                return f"{days}d {hrs}h"
            if hrs > 0:
                return f"{hrs}h {mins}m"
            return f"{max(1, mins)}m"
        except Exception:
            return s

    @classmethod
    def parse_agy_usage_text(cls, raw: str) -> dict[str, Any]:
        """Parse TSV lines from `agy usage` into clean Gemini & Claude/GPT quota percentages and resets."""
        gemini_5h_pct: int | None = None
        gemini_5h_reset = ""
        gemini_wk_pct: int | None = None
        gemini_wk_reset = ""
        claude_wk_pct: int | None = None
        claude_wk_reset = ""
        claude_5h_raw = ""

        for line in (raw or "").splitlines():
            parts = [p.strip() for p in line.split("\t") if p.strip()]
            if len(parts) < 3:
                continue
            group = parts[0].lower()
            metric = parts[1].lower()
            val = parts[2]
            reset_iso = parts[3] if len(parts) > 3 else ""
            pct = cls._parse_pct(val)

            if "gemini" in group:
                if "five hour" in metric or "5" in metric:
                    gemini_5h_pct = pct
                    gemini_5h_reset = cls._format_reset_eta(reset_iso)
                elif "week" in metric:
                    gemini_wk_pct = pct
                    gemini_wk_reset = cls._format_reset_eta(reset_iso)
            elif "claude" in group or "gpt" in group:
                if "week" in metric:
                    claude_wk_pct = pct
                    claude_wk_reset = cls._format_reset_eta(reset_iso)
                elif "five hour" in metric or "5" in metric:
                    claude_5h_raw = val

        parts_summary = []
        if gemini_5h_pct is not None:
            parts_summary.append(f"5h {gemini_5h_pct}%")
        if gemini_wk_pct is not None:
            parts_summary.append(f"Wk {gemini_wk_pct}%")
        summary = " • ".join(parts_summary)
        return {
            "source": "agy usage",
            "five_hour_pct": gemini_5h_pct,
            "five_hour_reset": gemini_5h_reset,
            "weekly_pct": gemini_wk_pct,
            "weekly_reset": gemini_wk_reset,
            "claude_gpt_weekly_pct": claude_wk_pct,
            "claude_gpt_weekly_reset": claude_wk_reset,
            "claude_gpt_five_hour": claude_5h_raw,
            "summary": summary,
            "updated_at": time.time(),
        }

    async def refresh_usage_limits(self, force: bool = False) -> dict[str, dict[str, Any]]:
        """Query installed CLI usage quotas (cached for 45s so telemetry stays non-blocking)."""
        now = time.time()
        if not force and (now - self._last_usage_sync) < 45.0 and self._usage_limits:
            return self._usage_limits

        self._last_usage_sync = now
        agy_bin = self._find_binary("agy")
        if agy_bin:
            try:
                proc = await asyncio.create_subprocess_exec(
                    agy_bin,
                    "usage",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout_b, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
                if proc.returncode == 0 and stdout_b:
                    parsed = self.parse_agy_usage_text(stdout_b.decode("utf-8", errors="replace"))
                    if parsed.get("summary") or parsed.get("claude_gpt_weekly_pct") is not None:
                        self._usage_limits["gemini"] = parsed
            except Exception:
                pass
        # Never show Antigravity's pool under the separate native Claude card
        if not self._provider_status("claude")["connected"]:
            self._usage_limits.pop("claude", None)
        # Also populate available models from `agy models` (cached 10 minutes)
        if agy_bin and (force or (now - self._last_models_sync) >= 600.0 or "gemini" not in self._available_models):
            self._last_models_sync = now
            try:
                proc_m = await asyncio.create_subprocess_exec(
                    agy_bin,
                    "models",
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                out_m, _ = await asyncio.wait_for(proc_m.communicate(), timeout=6.0)
                if proc_m.returncode == 0 and out_m:
                    parsed_models = self.parse_agy_models_text(out_m.decode("utf-8", errors="replace"))
                    if len(parsed_models) > 1:
                        self._available_models["gemini"] = parsed_models
            except Exception:
                pass
        return self._usage_limits

    @staticmethod
    def parse_agy_models_text(raw: str) -> list[dict[str, str]]:
        """Parse `agy models` CLI output into [{id, label}] with Auto (CLI Default) first."""
        out: list[dict[str, str]] = [{"id": "", "label": "Auto (CLI Default)"}]
        seen: set[str] = {""}
        for line in (raw or "").splitlines():
            clean = re.sub(r"\x1b\[[0-9;?]*[A-Za-z]|\r", "", line).strip()
            if not clean or "fetching" in clean.lower():
                continue
            m = re.match(r"^([a-z0-9._-]+)(?:\t+|\s{2,})(.+)$", clean, re.I)
            if not m:
                continue
            mid, label = m.group(1).strip(), m.group(2).strip()
            if mid and mid not in seen:
                seen.add(mid)
                out.append({"id": mid, "label": label})
        return out

    def status(self) -> dict[str, Any]:
        providers = {k: self._provider_status(k) for k in ("claude", "codex", "gemini")}
        connected_list = [k for k, v in providers.items() if v["connected"]]
        return {
            "brain_mode": self.brain_mode,
            "preferred_deep_provider": self.preferred_deep_provider,
            "connected_subscriptions": connected_list,
            "providers": providers,
            "has_npm": bool(shutil.which("npm")),
            "usage_synced_at": self._last_usage_sync or None,
        }

    def _is_provider_quota_exhausted(self, key: str, provider_info: dict[str, Any] | None = None) -> bool:
        usage = (provider_info or {}).get("usage") or self._usage_limits.get(key)
        if not isinstance(usage, dict):
            return False
        fh = usage.get("five_hour_pct")
        wk = usage.get("weekly_pct")
        return (isinstance(fh, int) and fh <= 0) or (isinstance(wk, int) and wk <= 0)

    def pick_subscription_candidates(
        self,
        explicit_text: str = "",
        ignore_openrouter_pref: bool = False,
    ) -> list[str]:
        """Return ordered connected subscription CLIs (explicit -> preferred -> task-strength, quota-aware)."""
        text = (explicit_text or "").strip()
        low = text.lower()
        st = self.status()["providers"]
        connected = [k for k in ("claude", "codex", "gemini") if st[k]["connected"]]
        if not connected:
            return []

        def _order_by_quota(order: list[str], keep_first: bool = False) -> list[str]:
            uniq: list[str] = []
            for p in order:
                if p in connected and p not in uniq:
                    uniq.append(p)
            if not uniq:
                return []
            if keep_first:
                head, tail = uniq[:1], uniq[1:]
                healthy_tail = [p for p in tail if not self._is_provider_quota_exhausted(p, st[p])]
                exhausted_tail = [p for p in tail if p not in healthy_tail]
                return head + healthy_tail + exhausted_tail
            healthy = [p for p in uniq if not self._is_provider_quota_exhausted(p, st[p])]
            exhausted = [p for p in uniq if p not in healthy]
            return healthy + exhausted

        # 1. Explicit user mention always leads (with other healthy providers as failover)
        if "claude" in low and "claude" in connected:
            return _order_by_quota(["claude", "codex", "gemini"], keep_first=True)
        if ("chatgpt" in low or "codex" in low or "openai" in low) and "codex" in connected:
            return _order_by_quota(["codex", "claude", "gemini"], keep_first=True)
        if "gemini" in low and "gemini" in connected:
            return _order_by_quota(["gemini", "claude", "codex"], keep_first=True)

        if self.preferred_deep_provider == "openrouter" and not ignore_openrouter_pref:
            return []

        # 2. User-configured preferred provider leads unless its quota is exhausted
        if self.preferred_deep_provider in connected:
            rest = [p for p in ("claude", "codex", "gemini") if p != self.preferred_deep_provider]
            return _order_by_quota([self.preferred_deep_provider, *rest], keep_first=False)

        # 3. Auto mode: match connected provider strengths to task type (quota-aware)
        if _CODEX_STRENGTH_RE.search(text):
            base_order = ["codex", "claude", "gemini"]
        elif _GEMINI_STRENGTH_RE.search(text):
            base_order = ["gemini", "claude", "codex"]
        else:
            base_order = ["claude", "codex", "gemini"]
        return _order_by_quota(base_order, keep_first=False)

    def pick_subscription_provider(self, explicit_text: str = "") -> str | None:
        """Select the best connected subscription CLI (honoring explicit mention, preference, task & quota)."""
        cands = self.pick_subscription_candidates(explicit_text)
        return cands[0] if cands else None

    def route_task(
        self,
        user_text: str,
        override_mode: str | None = None,
        pool_available: bool = True,
    ) -> BrainDecision:
        """Ultra-fast (<0.1ms) zero-overhead task complexity classifier & brain selector."""
        text = (user_text or "").strip()
        low = text.lower()
        mode = override_mode if override_mode in ("auto", "instant", "deep") else self.brain_mode

        needs_local_tools = bool(_LOCAL_TOOL_RE.search(text))
        needs_web_lookup = bool(_WEB_LOOKUP_RE.search(text))
        explicit_sub = bool(_EXPLICIT_SUB_RE.search(text))

        # 0. Zero-OpenRouter seamless fallback: when no cloud API pool or local Ollama backend
        # is available, route chat, coding, web lookup (with prefetch), and local tool turns
        # straight through any connected subscription CLI (claude / codex / agy).
        if not pool_available:
            cands = self.pick_subscription_candidates(text, ignore_openrouter_pref=True)
            if cands:
                eff = classify_effort(text, "deep" if not _SMALLTALK_RE.match(text) else "action")
                sub = cands[0]
                return BrainDecision(
                    tier="deep",
                    use_subscription_cli=True,
                    provider=sub,
                    reason=f"No cloud/local pool configured -> Routing via connected {SUBSCRIPTION_SPECS[sub]['name']}",
                    speed_mode="balanced",
                    needs_web_prefetch=needs_web_lookup,
                    effort=eff,
                    fallback_providers=tuple(cands[1:]),
                )

        # 1. Vision requests always go to vision-capable OpenRouter pool
        if any(k in low for k in _VISION_KEYWORDS):
            return BrainDecision(
                tier="vision",
                use_subscription_cli=False,
                provider="openrouter",
                reason="Screen/visual task -> Vision model",
                speed_mode="instant",
                effort="low",
            )

        # 2. Local OS / Portal / Study tool tasks stay on the tool-calling agent loop
        # unless the user explicitly asks for Claude/ChatGPT/Gemini.
        if needs_local_tools and not explicit_sub:
            return BrainDecision(
                tier="action",
                use_subscription_cli=False,
                provider="openrouter",
                reason="Local OS/Portal/Study tool task -> Tool-Calling Agent",
                speed_mode="balanced" if mode == "deep" else "instant",
                effort=classify_effort(text, "action"),
            )

        # 3. Explicit Instant Mode -> fastest OpenRouter reflex/tool pool
        if mode == "instant":
            return BrainDecision(
                tier="action" if needs_web_lookup else "reflex",
                use_subscription_cli=False,
                provider="openrouter",
                reason="Instant mode -> Fastest Reflex/Tool Pool",
                speed_mode="instant",
                effort="low",
            )

        # 4. Explicit Deep Mode OR explicit subscription mention ("ask Gemini...")
        # Checked BEFORE _SMALLTALK_RE and _WEB_LOOKUP_RE so Deep mode always routes
        # to the connected subscription brain (with live web pre-fetch when needed).
        if mode == "deep" or explicit_sub:
            eff = classify_effort(text, "deep")
            cands = self.pick_subscription_candidates(text)
            if cands:
                sub = cands[0]
                return BrainDecision(
                    tier="deep",
                    use_subscription_cli=True,
                    provider=sub,
                    reason=f"Deep reasoning ({eff} effort) -> Connected {SUBSCRIPTION_SPECS[sub]['name']}",
                    speed_mode="balanced",
                    needs_web_prefetch=needs_web_lookup,
                    effort=eff,
                    fallback_providers=tuple(cands[1:]),
                )
            return BrainDecision(
                tier="deep",
                use_subscription_cli=False,
                provider="openrouter",
                reason=f"Deep reasoning ({eff} effort) -> Strongest OpenRouter reasoning model",
                speed_mode="balanced",
                needs_web_prefetch=needs_web_lookup,
                effort=eff,
            )

        # 5. Auto Mode
        if _SMALLTALK_RE.match(text):
            return BrainDecision(
                tier="reflex",
                use_subscription_cli=False,
                provider="openrouter",
                reason="Quick greeting -> Ultra-fast Reflex Brain",
                speed_mode="instant",
                effort="low",
            )

        is_deep_task = (
            any(k in low for k in _DEEP_KEYWORDS)
            or bool(_DEEP_INTENT_RE.search(text))
            or (bool(_ORCA_SUBSTANTIVE_RE.search(text)) and not needs_web_lookup)
            or len(text) >= 95
        )
        # Orca-style Auto routing: when a subscription CLI is connected, also route
        # multi-word non-lookup non-smalltalk substantive prompts (>= 6 words) straight to it!
        if not is_deep_task and not needs_web_lookup and len(text.split()) >= 6 and self.pick_subscription_provider(text):
            is_deep_task = True
        if is_deep_task:
            eff = classify_effort(text, "deep")
            cands = self.pick_subscription_candidates(text)
            if cands:
                sub = cands[0]
                return BrainDecision(
                    tier="deep",
                    use_subscription_cli=True,
                    provider=sub,
                    reason=f"Auto Deep ({eff} effort) -> Connected {SUBSCRIPTION_SPECS[sub]['name']}",
                    speed_mode="balanced",
                    needs_web_prefetch=needs_web_lookup,
                    effort=eff,
                    fallback_providers=tuple(cands[1:]),
                )
            if needs_web_lookup:
                return BrainDecision(
                    tier="action",
                    use_subscription_cli=False,
                    provider="openrouter",
                    reason="Research + Deep task -> OpenRouter Tool-Calling Agent",
                    speed_mode="balanced",
                    effort=eff,
                )
            return BrainDecision(
                tier="deep",
                use_subscription_cli=False,
                provider="openrouter",
                reason=f"Deep reasoning ({eff} effort) -> Strongest OpenRouter reasoning model",
                speed_mode="balanced",
                effort=eff,
            )

        if needs_web_lookup:
            return BrainDecision(
                tier="action",
                use_subscription_cli=False,
                provider="openrouter",
                reason="Live web/market lookup -> Fast Tool-Calling Agent",
                speed_mode="instant",
                effort="low",
            )

        return BrainDecision(
            tier="reflex",
            use_subscription_cli=False,
            provider="openrouter",
            reason="Quick query -> Ultra-fast Reflex Brain",
            speed_mode="instant",
            effort="low",
        )

    async def ask_subscription_cli(
        self,
        provider: str,
        prompt: str,
        system_context: str = "",
        timeout: int = 360,
        stall_timeout: int = 150,
        on_event: Any = None,
        step_offset: int = 0,
        model_override: str | None = None,
        effort: EffortLevel | None = None,
        extra_env: dict[str, str] | None = None,
    ) -> tuple[bool, str, str]:
        """Run a non-interactive reasoning & live local-workspace turn via an official CLI.

        Returns `(ok, reply_text, label)`.
        """
        async def _emit_ev(ev: dict[str, Any]) -> None:
            if on_event is None:
                return
            res = on_event(ev)
            if hasattr(res, "__await__"):
                await res

        st = self._provider_status(provider)
        if not st["installed"]:
            return False, f"{st['name']} CLI (`{st['binary']}`) is not installed.", st["name"]
        if not st["connected"]:
            return False, f"{st['name']} CLI is installed but not signed in. Run `{st['login_command']}` first.", st["name"]

        full_prompt = (
            f"{system_context.strip()}\n\nUSER REQUEST:\n{prompt.strip()}"
            if system_context.strip()
            else prompt.strip()
        )
        bin_path = st["binary_path"]
        home_dir = str(Path.home())
        env = os.environ.copy()
        extra_bins_parts = [str(Path.home() / ".local" / "bin"), str(Path.home() / ".npm-global" / "bin")]
        if extra_env:
            if extra_env.get("JARVIS_EXTRA_BIN"):
                extra_bins_parts.insert(0, extra_env["JARVIS_EXTRA_BIN"])
            for k, v in extra_env.items():
                if k != "JARVIS_EXTRA_BIN":
                    env[k] = v
        env["PATH"] = f"{':'.join(extra_bins_parts)}:{env.get('PATH', '')}"

        is_agy_stream = provider == "gemini" and st["binary"] == "agy"
        chosen_model = (model_override or self.provider_models.get(provider) or "").strip()
        if chosen_model == "auto":
            chosen_model = ""
        if provider == "claude":
            cmd = [
                bin_path,
                "-p",
                full_prompt,
                "--dangerously-skip-permissions",
                "--add-dir",
                home_dir,
                "--output-format",
                "text",
            ]
            if chosen_model:
                cmd.extend(["--model", chosen_model])
        elif provider == "codex":
            cmd = [bin_path, "exec", "--skip-git-repo-check", "--full-auto"]
            if chosen_model:
                cmd.extend(["-m", chosen_model])
            cmd.append(full_prompt)
        elif provider == "gemini":
            if is_agy_stream:
                resolved_effort: EffortLevel = (
                    effort if effort in ("low", "medium", "high") else classify_effort(prompt, "deep")
                )
                cmd = [
                    bin_path,
                    "-p",
                    full_prompt,
                    "--dangerously-skip-permissions",
                    "--add-dir",
                    home_dir,
                    "--output-format",
                    "stream-json",
                    "--effort",
                    resolved_effort,
                    "--disable-slash-commands",
                    "--print-timeout",
                    f"{max(20, timeout - 5)}s",
                ]
                if chosen_model:
                    cmd.extend(["--model", chosen_model])
            else:
                cmd = [bin_path, "-p", full_prompt, "-o", "text", "--skip-trust", "--approval-mode", "plan"]
                if chosen_model:
                    cmd.extend(["-m", chosen_model])
        else:
            return False, f"Unknown subscription provider: {provider}", provider

        proc_kwargs: dict[str, Any] = {
            "cwd": home_dir,
            "env": env,
            "stdin": asyncio.subprocess.DEVNULL,
            "stdout": asyncio.subprocess.PIPE,
            "stderr": asyncio.subprocess.PIPE,
            "limit": 4 * 1024 * 1024,
        }
        if os.name != "nt":
            proc_kwargs["start_new_session"] = True
        proc = await asyncio.create_subprocess_exec(*cmd, **proc_kwargs)

        def _kill_proc_tree() -> None:
            try:
                if os.name != "nt" and proc.pid:
                    os.killpg(proc.pid, signal.SIGKILL)
                else:
                    proc.kill()
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        if is_agy_stream:
            active_tool_steps: dict[Any, tuple[int, str]] = {}
            next_step_counter = 1
            streamed_deltas: list[str] = []
            raw_non_json_lines: list[str] = []
            final_text = ""

            async def _drain_stream() -> bytes:
                nonlocal next_step_counter, final_text
                assert proc.stdout is not None and proc.stderr is not None
                stderr_task = asyncio.create_task(proc.stderr.read())
                eff_stall = max(10, min(stall_timeout, timeout))
                try:
                    while True:
                        line_b = await asyncio.wait_for(proc.stdout.readline(), timeout=eff_stall)
                        if not line_b:
                            break
                        line = line_b.decode("utf-8", errors="replace").strip()
                        if not line:
                            continue
                        try:
                            data = json.loads(line)
                        except json.JSONDecodeError:
                            raw_non_json_lines.append(line)
                            continue
                        ev_kind = data.get("event")
                        if ev_kind == "step_update":
                            su = data.get("step_update") or {}
                            st_type = su.get("step_type")
                            state = su.get("state")
                            s_idx = su.get("step_index")
                            if st_type == "tool":
                                t_info = su.get("tool_info") or {}
                                t_name = su.get("tool_name") or t_info.get("name") or "workspace_tool"
                                params = t_info.get("parameters") or {}
                                if state == "ACTIVE" and s_idx not in active_tool_steps:
                                    ui_step = step_offset + next_step_counter
                                    next_step_counter += 1
                                    active_tool_steps[s_idx] = (ui_step, t_name)
                                    await _emit_ev(
                                        {
                                            "type": "tool_call",
                                            "step": ui_step,
                                            "tool": t_name,
                                            "arguments": params,
                                            "model": "subscription/gemini",
                                        }
                                    )
                                elif state == "DONE":
                                    ui_step, rec_name = active_tool_steps.pop(
                                        s_idx, (step_offset + next_step_counter, t_name)
                                    )
                                    if s_idx is None:
                                        next_step_counter += 1
                                    out_txt = str(t_info.get("output") or "Completed.")[:1800]
                                    await _emit_ev(
                                        {
                                            "type": "tool_result",
                                            "step": ui_step,
                                            "tool": rec_name,
                                            "ok": True,
                                            "output": out_txt,
                                        }
                                    )
                            elif st_type == "agent_response" and state == "ACTIVE" and su.get("text_delta"):
                                delta = str(su["text_delta"])
                                streamed_deltas.append(delta)
                                await _emit_ev(
                                    {
                                        "type": "token",
                                        "delta": delta,
                                        "model": "subscription/gemini",
                                    }
                                )
                        elif ev_kind == "result":
                            res_obj = data.get("result") or {}
                            resp_txt = str(res_obj.get("response") or "").strip()
                            if resp_txt:
                                final_text = resp_txt
                    # Flush any remaining active tool steps that didn't emit a trailing DONE update
                    for ui_step, rec_name in list(active_tool_steps.values()):
                        await _emit_ev(
                            {
                                "type": "tool_result",
                                "step": ui_step,
                                "tool": rec_name,
                                "ok": True,
                                "output": "Completed.",
                            }
                        )
                    active_tool_steps.clear()
                    err_b = await stderr_task
                    await proc.wait()
                    return err_b
                except BaseException:
                    stderr_task.cancel()
                    raise

            try:
                err_b = await asyncio.wait_for(_drain_stream(), timeout=timeout)
            except asyncio.TimeoutError:
                _kill_proc_tree()
                return False, f"{st['name']} timed out after {timeout}s.", st["name"]
            except asyncio.CancelledError:
                _kill_proc_tree()
                raise

            stderr = err_b.decode("utf-8", errors="replace").strip()
            reply = final_text or "".join(streamed_deltas).strip()
            if not reply and proc.returncode == 0 and raw_non_json_lines:
                reply = "\n".join(raw_non_json_lines).strip()
            if proc.returncode != 0 or not reply:
                return False, (stderr or reply or f"{st['name']} exited with code {proc.returncode}"), st["name"]
            return True, reply, f"subscription/{provider}"

        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            _kill_proc_tree()
            return False, f"{st['name']} timed out after {timeout}s.", st["name"]
        except asyncio.CancelledError:
            _kill_proc_tree()
            raise

        stdout = out_b.decode("utf-8", errors="replace").strip()
        stderr = err_b.decode("utf-8", errors="replace").strip()
        if proc.returncode != 0 or not stdout:
            return False, (stderr or stdout or f"{st['name']} exited with code {proc.returncode}"), st["name"]
        return True, stdout, f"subscription/{provider}"

    async def install_cli(self, provider: str) -> dict[str, Any]:
        """Install an official subscription CLI via npm (user-space prefix if needed)."""
        if provider not in SUBSCRIPTION_SPECS:
            return {"ok": False, "error": "Choose claude, codex, or gemini."}
        if not shutil.which("npm"):
            return {"ok": False, "error": "Node.js / npm is required to install the official CLI."}
        pkg = SUBSCRIPTION_SPECS[provider]["npm_pkg"]
        proc = await asyncio.create_subprocess_exec(
            "npm",
            "install",
            "-g",
            pkg,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            out_b, err_b = await asyncio.wait_for(proc.communicate(), timeout=180)
        except asyncio.TimeoutError:
            proc.kill()
            return {"ok": False, "error": f"npm install timed out for {pkg}"}
        if proc.returncode != 0:
            # Fallback to user-local npm prefix (~/.npm-global) so no sudo is needed
            local_prefix = Path.home() / ".npm-global"
            local_prefix.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env["NPM_CONFIG_PREFIX"] = str(local_prefix)
            proc2 = await asyncio.create_subprocess_exec(
                "npm",
                "install",
                "-g",
                pkg,
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            out2, err2 = await asyncio.wait_for(proc2.communicate(), timeout=180)
            if proc2.returncode != 0:
                return {
                    "ok": False,
                    "error": (err2 or out2 or err_b or out_b).decode("utf-8", errors="replace")[-600:],
                    "status": self.status(),
                }
            # Ensure ~/.npm-global/bin is on PATH for this process
            bin_dir = str(local_prefix / "bin")
            if bin_dir not in os.environ.get("PATH", ""):
                os.environ["PATH"] = f"{bin_dir}:{os.environ.get('PATH', '')}"
        return {"ok": True, "provider": provider, "package": pkg, "status": self.status()}

    def launch_oauth_login(self, provider: str) -> dict[str, Any]:
        """Open a real terminal window running the official CLI OAuth sign-in command."""
        if provider not in SUBSCRIPTION_SPECS:
            return {"ok": False, "error": "Unknown provider."}
        st = self._provider_status(provider)
        if not st["installed"]:
            return {"ok": False, "error": f"Install {st['name']} CLI first."}
        login_cmd = st["login_command"]
        shell_line = (
            f'export PATH="$HOME/.local/bin:$HOME/.npm-global/bin:$PATH"; '
            f'{login_cmd}; echo ""; echo "Done! You can close this window and click Refresh Status in JARVIS."; read -r _'
        )
        if self.settings.os_name == "windows":
            subprocess.Popen(["cmd", "/c", "start", "cmd", "/k", login_cmd])
            return {"ok": True, "message": f"Opened Windows terminal for `{login_cmd}`."}
        if self.settings.os_name == "macos":
            osa_cmd = f'tell application "Terminal" to do script "{login_cmd}"'
            subprocess.Popen(["osascript", "-e", osa_cmd])
            return {"ok": True, "message": f"Opened macOS Terminal for `{login_cmd}`."}
        for term in ("gnome-terminal", "x-terminal-emulator", "konsole", "xfce4-terminal", "kitty", "alacritty"):
            tpath = shutil.which(term)
            if not tpath:
                continue
            if term == "gnome-terminal":
                subprocess.Popen([tpath, "--", "bash", "-lc", shell_line], start_new_session=True)
            else:
                subprocess.Popen([tpath, "-e", "bash", "-lc", shell_line], start_new_session=True)
            return {"ok": True, "message": f"Opened terminal running `{login_cmd}` — complete sign-in in your browser!"}
        return {"ok": False, "error": f"Run `{login_cmd}` in your terminal to complete OAuth sign-in."}

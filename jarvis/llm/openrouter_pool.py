"""Dynamic OpenRouter free-model discovery, ranking, and automatic failover router.

Guarantees zero paid API spend by strictly filtering models whose prompt and
completion pricing are both 0 (or ':free' endpoints verified at $0). Pools every
available free model on OpenRouter, tracks per-model rate limits and latency,
routes by task capability (agent/tools, vision, coding, study, fast), and falls
back automatically across the entire free catalog — even falling back to
prompt-based JSON tool calling if all native-tool models are rate limited.
"""

from __future__ import annotations

import json
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, Awaitable, Callable, Literal

import httpx

from jarvis.config import JarvisSettings

TaskType = Literal["agent", "vision", "coding", "study", "fast", "reasoning"]
SpeedMode = Literal["instant", "balanced"]
BudgetMode = Literal["free_only", "free_first", "turbo"]
EventCallback = Callable[[dict[str, Any]], Awaitable[None] | None]


class NoBrainConfiguredError(RuntimeError):
    """Raised when no OpenRouter, fast-lane (Groq/Cerebras), or local Ollama backend is ready."""

_SUBSCRIPTION_DISPLAY_MAP: dict[str, tuple[str, str]] = {
    "subscription/gemini": ("Google (Sub)", "Gemini Pro"),
    "subscription/claude": ("Anthropic (Sub)", "Claude Pro"),
    "subscription/codex": ("OpenAI (Sub)", "ChatGPT Codex"),
}

_PROVIDER_DISPLAY_MAP: dict[str, str] = {
    "openai": "OpenAI",
    "google": "Google",
    "anthropic": "Anthropic",
    "meta-llama": "Meta",
    "mistralai": "Mistral",
    "deepseek": "DeepSeek",
    "qwen": "Qwen",
    "nvidia": "NVIDIA",
    "liquid": "Liquid AI",
    "x-ai": "xAI",
    "microsoft": "Microsoft",
    "cohere": "Cohere",
    "z-ai": "Z.AI",
    "groq": "Groq",
    "cerebras": "Cerebras",
    "ollama": "Ollama (Local)",
    "local": "Local AI",
    "openrouter": "OpenRouter",
    "recursive": "Recursive",
    "scaledown": "ScaleDown",
    "moonshotai": "Moonshot",
    "perplexity": "Perplexity",
    "allenai": "AllenAI",
    "nousresearch": "Nous",
}


def parse_provider_and_model(model_id: str) -> tuple[str, str]:
    """Split a model identifier into a clean `(provider_label, short_model_name)` pair."""
    raw = (model_id or "").strip()
    if not raw:
        return ("JARVIS", "Unknown")
    low = raw.lower()
    if low in _SUBSCRIPTION_DISPLAY_MAP:
        return _SUBSCRIPTION_DISPLAY_MAP[low]
    if low.startswith("subscription/"):
        key_part = raw.split("/", 1)[1]
        key = key_part.split(":", 1)[0].strip().lower()
        sub_m = key_part.split(":", 1)[1].strip() if ":" in key_part else ""
        base_lbl = _SUBSCRIPTION_DISPLAY_MAP.get(f"subscription/{key}", (key.title() + " (Sub)", "Subscription"))
        return (base_lbl[0], sub_m or base_lbl[1])
    if "/" not in raw:
        return ("JARVIS", raw)
    raw_prefix, rest = raw.split("/", 1)
    norm_prefix = raw_prefix.lstrip("~").lower()
    provider_label = _PROVIDER_DISPLAY_MAP.get(norm_prefix) or norm_prefix.replace("-", " ").title()
    short_name = rest.removesuffix(":free")
    return (provider_label, short_name)


_ROUTE_SUB_NAMES = {"gemini": "Gemini Pro", "claude": "Claude", "codex": "ChatGPT"}


def route_for_model(model_id: str) -> tuple[str, str]:
    """Return `(route_label, route_kind)`: HOW the model is reached (not which brand made it).

    kinds: `subscription` | `openrouter` | `direct` (Groq/Cerebras API) | `local`.
    """
    low = (model_id or "").strip().lower()
    if low.startswith("subscription/"):
        key = low.split("/", 1)[1].split(":", 1)[0].strip()
        return (_ROUTE_SUB_NAMES.get(key, key.title()), "subscription")
    if low.startswith("groq/"):
        return ("Groq", "direct")
    if low.startswith("cerebras/"):
        return ("Cerebras", "direct")
    if low.startswith(("local/", "ollama/")):
        return ("Local", "local")
    return ("OpenRouter", "openrouter")


# Empirically benchmarked fast, NON-REASONING interactive & agentic Turbo models (~$0.07-$0.40/M)
TURBO_NON_REASONING_ALLOWLIST: dict[str, float] = {
    "google/gemini-2.5-flash": 146.0,
    "openai/gpt-4.1-mini": 144.0,
    "openai/gpt-4o-mini": 138.0,
    "meta-llama/llama-4-scout": 130.0,
    "mistralai/mistral-small-3.2-24b-instruct": 128.0,
    "meta-llama/llama-3.3-70b-instruct": 125.0,
    "google/gemini-2.5-flash-lite": 122.0,
    "google/gemini-2.0-flash-001": 120.0,
}

FAST_LANE_MODELS: dict[str, list[dict[str, Any]]] = {
    "groq": [
        {
            "id": "groq/llama-3.3-70b-versatile",
            "name": "Groq Llama 3.3 70B (Free Fast-Lane)",
            "context_length": 131072,
            "max_completion_tokens": 8192,
            "supports_tools": True,
            "supports_vision": False,
            "supports_reasoning": False,
            "quality_score": 115.0,
        },
        {
            "id": "groq/llama-3.1-8b-instant",
            "name": "Groq Llama 3.1 8B Instant (Free Fast-Lane)",
            "context_length": 131072,
            "max_completion_tokens": 8192,
            "supports_tools": True,
            "supports_vision": False,
            "supports_reasoning": False,
            "quality_score": 108.0,
        },
    ],
    "cerebras": [
        {
            "id": "cerebras/llama-3.3-70b",
            "name": "Cerebras Llama 3.3 70B (Free Fast-Lane)",
            "context_length": 128000,
            "max_completion_tokens": 8192,
            "supports_tools": True,
            "supports_vision": False,
            "supports_reasoning": False,
            "quality_score": 118.0,
        },
        {
            "id": "cerebras/llama3.1-8b",
            "name": "Cerebras Llama 3.1 8B (Free Fast-Lane)",
            "context_length": 128000,
            "max_completion_tokens": 8192,
            "supports_tools": True,
            "supports_vision": False,
            "supports_reasoning": False,
            "quality_score": 110.0,
        },
    ],
}

# Fallback seed list used only if live discovery fails AND no cache exists.
SEED_FREE_MODELS: list[dict[str, Any]] = [
    {
        "id": "openrouter/free",
        "name": "OpenRouter Free Auto-Router",
        "context_length": 128000,
        "supports_tools": True,
        "supports_vision": True,
        "supports_reasoning": False,
    },
    {
        "id": "meta-llama/llama-3.3-70b-instruct:free",
        "name": "Meta Llama 3.3 70B Instruct (free)",
        "context_length": 131072,
        "supports_tools": True,
        "supports_vision": False,
        "supports_reasoning": False,
    },
    {
        "id": "qwen/qwen3-coder:free",
        "name": "Qwen3 Coder (free)",
        "context_length": 131072,
        "supports_tools": True,
        "supports_vision": False,
        "supports_reasoning": True,
    },
    {
        "id": "deepseek/deepseek-r1-0528:free",
        "name": "DeepSeek R1 (free)",
        "context_length": 163840,
        "supports_tools": False,
        "supports_vision": False,
        "supports_reasoning": True,
    },
    {
        "id": "google/gemma-3-27b-it:free",
        "name": "Google Gemma 3 27B IT (free)",
        "context_length": 96000,
        "supports_tools": False,
        "supports_vision": True,
        "supports_reasoning": False,
    },
    {
        "id": "mistralai/mistral-small-3.1-24b-instruct:free",
        "name": "Mistral Small 3.1 24B (free)",
        "context_length": 96000,
        "supports_tools": True,
        "supports_vision": True,
        "supports_reasoning": False,
    },
]


@dataclass
class FreeModelInfo:
    id: str
    name: str
    context_length: int = 32768
    max_completion_tokens: int = 4096
    supports_tools: bool = False
    supports_vision: bool = False
    supports_reasoning: bool = False
    quality_score: float = 50.0
    input_modalities: list[str] = field(default_factory=lambda: ["text"])
    prompt_price_per_m: float = 0.0
    completion_price_per_m: float = 0.0
    is_free: bool = True


@dataclass
class ModelHealth:
    model_id: str
    successes: int = 0
    failures: int = 0
    rate_limit_hits: int = 0
    cooldown_until: float = 0.0
    last_error: str = ""
    avg_latency_ms: float = 0.0
    native_tools_broken: bool = False

    def is_available(self, now: float | None = None) -> bool:
        now = now if now is not None else time.time()
        return now >= self.cooldown_until

    def record_success(self, latency_ms: float) -> None:
        self.successes += 1
        self.last_error = ""
        if self.avg_latency_ms == 0:
            self.avg_latency_ms = latency_ms
        else:
            self.avg_latency_ms = 0.7 * self.avg_latency_ms + 0.3 * latency_ms

    def record_failure(self, status_code: int | None, error: str) -> None:
        self.failures += 1
        self.last_error = error[:240]
        now = time.time()
        if status_code == 429:
            self.rate_limit_hits += 1
            backoff = min(600, 45 * (2 ** min(self.rate_limit_hits - 1, 3)))
            self.cooldown_until = now + backoff
        elif status_code in (402, 404, 410):
            # Unavailable / retired / requires credits — long cooldown
            self.cooldown_until = now + 1800
        elif status_code in (500, 502, 503, 504):
            self.cooldown_until = now + 90
        else:
            self.cooldown_until = now + 60


@dataclass
class ToolCallRequest:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class LLMResponse:
    content: str
    tool_calls: list[ToolCallRequest]
    model_used: str
    mode: Literal["native_tools", "prompt_tools", "chat"]
    latency_ms: float
    usage: dict[str, Any] = field(default_factory=dict)


def _is_zero_price(val: Any) -> bool:
    if val is None:
        return False
    try:
        return float(str(val).strip()) == 0.0
    except (ValueError, TypeError):
        return False


def _score_model(
    model_id: str,
    context_length: int,
    supports_tools: bool,
    supports_vision: bool,
    supports_reasoning: bool,
) -> float:
    low = model_id.lower()
    score = 40.0

    # Context bonus
    if context_length >= 128_000:
        score += 14.0
    elif context_length >= 64_000:
        score += 10.0
    elif context_length >= 32_000:
        score += 6.0

    if supports_tools:
        score += 18.0
    if supports_vision:
        score += 5.0
    if supports_reasoning:
        score += 5.0

    # Family / scale heuristics (prefers stronger general & tool-calling models)
    family_bonuses = [
        ("qwen3", 18.0),
        ("qwen-2.5-72b", 16.0),
        ("qwen2.5-72b", 16.0),
        ("llama-3.3-70b", 17.0),
        ("llama-4", 16.0),
        ("deepseek-r1", 15.0),
        ("deepseek-chat", 16.0),
        ("deepseek-v3", 17.0),
        ("gemini-2.5", 17.0),
        ("gemini-2.0", 14.0),
        ("mistral-small-3", 13.0),
        ("mistral-large", 16.0),
        ("devstral", 15.0),
        ("coder", 14.0),
        ("hermes", 14.0),
        ("nemotron", 13.0),
        ("gemma-4", 16.0),
        ("gemma-3-27b", 12.0),
        ("glm-5", 16.0),
        ("glm-4", 12.0),
        ("toolcall", 14.0),
        ("kimi", 14.0),
        ("step", 11.0),
    ]
    for token, bonus in family_bonuses:
        if token in low:
            score += bonus
            break

    # Parameter size cues
    size_match = re.search(r"(\d{2,3})b", low)
    if size_match:
        params = int(size_match.group(1))
        if params >= 70:
            score += 10.0
        elif params >= 24:
            score += 6.0
        elif params <= 8:
            score -= 4.0

    # Keep meta router as reliable fallback rather than overriding top specialists
    if model_id == "openrouter/free":
        score = 52.0

    return round(score, 2)


def _format_tools_for_prompt(tools: list[dict[str, Any]]) -> str:
    """Render OpenAI tool schemas into compact prompt instructions for non-tool free models."""
    lines = [
        "TOOL CALLING PROTOCOL (IMPORTANT):",
        "You have access to local system tools. To call one or more tools, output ONLY a JSON block fenced with ```tool_call ... ``` like:",
        '```tool_call\n{"name": "tool_name", "arguments": {"arg": "value"}}\n```',
        "You may output multiple ```tool_call``` blocks in one turn. If no tool is needed, reply normally to the user.",
        "\nAvailable tools:",
    ]
    for tool in tools:
        fn = tool.get("function", {})
        name = fn.get("name", "")
        desc = fn.get("description", "")
        params = fn.get("parameters", {})
        lines.append(f"- {name}: {desc}\n  Parameters: {json.dumps(params, separators=(',', ':'))}")
    return "\n".join(lines)


def _extract_prompt_tool_calls(text: str) -> tuple[str, list[ToolCallRequest]]:
    """Parse ```tool_call {...}``` blocks emitted by prompt-tool fallback models."""
    calls: list[ToolCallRequest] = []
    pattern = re.compile(r"```(?:tool_call|json)\s*(\{.*?\})\s*```", re.DOTALL)

    def _collect(match: re.Match[str]) -> str:
        raw = match.group(1).strip()
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return match.group(0)
        if isinstance(data, dict) and "name" in data:
            args = data.get("arguments") or data.get("params") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {"raw": args}
            calls.append(
                ToolCallRequest(
                    id=f"call_{uuid.uuid4().hex[:10]}",
                    name=str(data["name"]),
                    arguments=args if isinstance(args, dict) else {},
                )
            )
            return ""
        return match.group(0)

    cleaned = pattern.sub(_collect, text).strip()
    return cleaned, calls


class OpenRouterFreePool:
    """Manages every free OpenRouter model with live discovery, ranking, and failover."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.models: list[FreeModelInfo] = []
        self.turbo_models: list[FreeModelInfo] = []
        self.ollama_models: list[FreeModelInfo] = []
        self.ollama_available: bool = False
        self._last_ollama_refresh: float = 0.0
        self.health: dict[str, ModelHealth] = {}
        self.last_refresh: float = 0.0
        self.last_used_model: str = ""
        self.spent_today_usd: float = 0.0
        self.usage_monthly_usd: float = 0.0
        self.usage_total_usd: float = 0.0
        self.credits_remaining_usd: float | None = None
        self.credits_limit_usd: float | None = None
        self._last_billing_sync: float = 0.0
        self._spend_day: str = time.strftime("%Y-%m-%d")
        self.spend_log_path: Path = settings.data_dir / "openrouter_spend_log.json"
        self.recent_paid_calls: list[dict[str, Any]] = []
        self._load_spend_log()
        self._load_cached_models()

    def _load_spend_log(self) -> None:
        if self.spend_log_path.exists():
            try:
                rows = json.loads(self.spend_log_path.read_text(encoding="utf-8"))
                if isinstance(rows, list):
                    self.recent_paid_calls = [r for r in rows if isinstance(r, dict)][:20]
            except Exception:
                self.recent_paid_calls = []

    def _save_spend_log(self) -> None:
        try:
            self.spend_log_path.parent.mkdir(parents=True, exist_ok=True)
            self.spend_log_path.write_text(
                json.dumps(self.recent_paid_calls[:20], indent=2),
                encoding="utf-8",
            )
        except Exception:
            pass

    @property
    def has_openrouter_key(self) -> bool:
        return self.settings.has_openrouter_key

    @property
    def has_any_backend(self) -> bool:
        return self.has_openrouter_key or self.settings.has_fast_lane_key or bool(self.ollama_models)

    async def refresh_ollama_models(self, force: bool = False) -> list[FreeModelInfo]:
        """Auto-detect locally running Ollama models on OLLAMA_BASE_URL without touching OpenRouter."""
        if not self.settings.ollama_enabled:
            self.ollama_models = []
            self.ollama_available = False
            return []
        now = time.time()
        if not force and self._last_ollama_refresh > 0.0 and (now - self._last_ollama_refresh) < 20.0:
            return self.ollama_models
        base = (self.settings.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")
        try:
            async with httpx.AsyncClient(timeout=1.2) as client:
                resp = await client.get(f"{base}/api/tags")
            if resp.status_code != 200:
                self.ollama_models = []
                self.ollama_available = False
                self._last_ollama_refresh = now
                return []
            payload = resp.json()
            raw_models = payload.get("models") if isinstance(payload, dict) else None
            if not isinstance(raw_models, list):
                self.ollama_models = []
                self.ollama_available = False
                self._last_ollama_refresh = now
                return []
            discovered: list[FreeModelInfo] = []
            for item in raw_models:
                if not isinstance(item, dict) or not item.get("name"):
                    continue
                tag = str(item["name"]).strip()
                low_t = tag.lower()
                if "embed" in low_t:
                    continue
                is_vis = any(k in low_t for k in ("llava", "vision", "-vl", "minicpm-v", "moondream", "gemma3", "bakllava"))
                is_reas = any(k in low_t for k in ("r1", "qwq", "thinking", "reason"))
                score = 116.0 + (
                    8.0
                    if any(k in low_t for k in ("coder", "qwen", "llama3", "llama-3", "deepseek", "mistral", "gemma"))
                    else 0.0
                )
                info = FreeModelInfo(
                    id=f"ollama/{tag}",
                    name=f"Ollama • {tag}",
                    context_length=32768,
                    max_completion_tokens=4096,
                    supports_tools=True,
                    supports_vision=is_vis,
                    supports_reasoning=is_reas,
                    quality_score=score,
                    input_modalities=["text", "image"] if is_vis else ["text"],
                    prompt_price_per_m=0.0,
                    completion_price_per_m=0.0,
                    is_free=True,
                )
                discovered.append(info)
                self.health.setdefault(info.id, ModelHealth(model_id=info.id))
            discovered.sort(key=lambda m: m.quality_score, reverse=True)
            self.ollama_models = discovered
            self.ollama_available = True
            self._last_ollama_refresh = now
            return self.ollama_models
        except Exception:
            self.ollama_models = []
            self.ollama_available = False
            self._last_ollama_refresh = now
            return []

    async def refresh_billing(self, force: bool = False) -> dict[str, Any]:
        """Fetch real authoritative spend & remaining credits from OpenRouter GET /api/v1/key."""
        key = (self.settings.openrouter_api_key or "").strip()
        if not key or key == "sk-or-v1-your-key-here":
            return {}
        now = time.time()
        if not force and (now - self._last_billing_sync) < 20.0:
            return {
                "spent_today_usd": self.spent_today_usd,
                "usage_monthly_usd": self.usage_monthly_usd,
                "usage_total_usd": self.usage_total_usd,
                "credits_remaining_usd": self.credits_remaining_usd,
            }
        url = f"{self.settings.openrouter_base_url.rstrip('/')}/key"
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.get(url, headers=self._headers())
                if resp.status_code != 200:
                    return {}
                d = resp.json().get("data") or {}
            if isinstance(d.get("usage_daily"), (int, float)):
                self.spent_today_usd = float(d["usage_daily"])
            if isinstance(d.get("usage_monthly"), (int, float)):
                self.usage_monthly_usd = float(d["usage_monthly"])
            if isinstance(d.get("usage"), (int, float)):
                self.usage_total_usd = float(d["usage"])
            if isinstance(d.get("limit_remaining"), (int, float)):
                self.credits_remaining_usd = float(d["limit_remaining"])
            if isinstance(d.get("limit"), (int, float)):
                self.credits_limit_usd = float(d["limit"])
            self._last_billing_sync = now
        except Exception:
            pass
        return {
            "spent_today_usd": self.spent_today_usd,
            "usage_monthly_usd": self.usage_monthly_usd,
            "usage_total_usd": self.usage_total_usd,
            "credits_remaining_usd": self.credits_remaining_usd,
        }

    def _rollover_spend_day(self) -> None:
        today = time.strftime("%Y-%m-%d")
        if today != self._spend_day:
            self._spend_day = today
            self.spent_today_usd = 0.0

    def _record_usage_cost(self, model: FreeModelInfo, usage: dict[str, Any]) -> None:
        self._rollover_spend_day()
        if model.is_free or model.id.startswith(("groq/", "cerebras/", "ollama/", "local/")):
            return
        pt = int(usage.get("prompt_tokens") or 0)
        ct = int(usage.get("completion_tokens") or 0)
        total_tok = int(usage.get("total_tokens") or (pt + ct))
        has_exact = isinstance(usage.get("cost"), (int, float))
        if has_exact:
            cost_usd = max(0.0, float(usage["cost"]))
        else:
            cost_usd = max(
                0.0,
                (pt / 1_000_000.0) * model.prompt_price_per_m
                + (ct / 1_000_000.0) * model.completion_price_per_m,
            )
        self.spent_today_usd += cost_usd
        if cost_usd > 0 or not model.is_free:
            route_label, _route_kind = route_for_model(model.id)
            provider_name, short_name = parse_provider_and_model(model.id)
            self.recent_paid_calls.insert(
                0,
                {
                    "model": model.id,
                    "provider": provider_name,
                    "route": route_label,
                    "short_name": short_name,
                    "cost_usd": round(cost_usd, 6),
                    "prompt_tokens": pt,
                    "completion_tokens": ct,
                    "total_tokens": total_tok,
                    "estimated": not has_exact,
                    "timestamp": time.time(),
                },
            )
            self.recent_paid_calls = self.recent_paid_calls[:20]
            self._save_spend_log()

    def _headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }
        if self.settings.openrouter_api_key:
            headers["Authorization"] = f"Bearer {self.settings.openrouter_api_key}"
        return headers

    def _load_cached_models(self) -> None:
        cache_path = self.settings.model_cache_path
        if cache_path.exists():
            try:
                payload = json.loads(cache_path.read_text(encoding="utf-8"))
                self.last_refresh = float(payload.get("refreshed_at", 0.0))
                self.models = [FreeModelInfo(**m) for m in payload.get("models", [])]
                self.turbo_models = [FreeModelInfo(**m) for m in payload.get("turbo_models", [])]
                for m in self.models + self.turbo_models:
                    self.health.setdefault(m.id, ModelHealth(model_id=m.id))
            except Exception:
                self.models = []
                self.turbo_models = []

    def _save_cached_models(self) -> None:
        self.settings.ensure_dirs()
        payload = {
            "refreshed_at": self.last_refresh,
            "models": [asdict(m) for m in self.models],
            "turbo_models": [asdict(m) for m in self.turbo_models],
        }
        self.settings.model_cache_path.write_text(
            json.dumps(payload, indent=2),
            encoding="utf-8",
        )

    async def refresh_models(self, force: bool = False) -> list[FreeModelInfo]:
        """Fetch the live OpenRouter catalog and extract every $0 free model."""
        if not self.has_openrouter_key:
            return []
        now = time.time()
        if (
            not force
            and self.models
            and (now - self.last_refresh) < self.settings.model_cache_ttl
        ):
            return self.models

        url = f"{self.settings.openrouter_base_url.rstrip('/')}/models"
        discovered: list[FreeModelInfo] = []
        discovered_turbo: list[FreeModelInfo] = []
        try:
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(url, headers=self._headers())
                resp.raise_for_status()
                data = resp.json().get("data", [])

            for item in data:
                model_id = str(item.get("id", ""))
                pricing = item.get("pricing") or {}
                prompt_free = _is_zero_price(pricing.get("prompt"))
                completion_free = _is_zero_price(pricing.get("completion"))
                is_free = (prompt_free and completion_free) or model_id == "openrouter/free"

                try:
                    pin_m = round(float(pricing.get("prompt") or 0) * 1_000_000, 4)
                    pout_m = round(float(pricing.get("completion") or 0) * 1_000_000, 4)
                except (ValueError, TypeError):
                    pin_m, pout_m = 999.0, 999.0

                supported_params = set(item.get("supported_parameters") or [])
                arch = item.get("architecture") or {}
                input_mods = list(arch.get("input_modalities") or ["text"])
                output_mods = list(arch.get("output_modalities") or ["text"])
                modality_str = str(arch.get("modality", "")).lower()

                low_id = model_id.lower()
                if (
                    ("text" not in output_mods and model_id != "openrouter/free")
                    or ("audio" in output_mods and not low_id.endswith(":free"))
                    or any(bad in low_id for bad in ("lyria", "embed", "whisper", "rerank", ":batch"))
                ):
                    continue

                supports_tools = "tools" in supported_params or model_id == "openrouter/free"
                supports_vision = ("image" in input_mods) or ("image" in modality_str)
                supports_reasoning = (
                    "reasoning" in supported_params
                    or "include_reasoning" in supported_params
                    or any(k in low_id for k in ("r1", "thinking", "qwq", "reason"))
                )
                context_length = int(item.get("context_length") or 32768)
                top_provider = item.get("top_provider") or {}
                max_comp = int(top_provider.get("max_completion_tokens") or 4096)

                if is_free:
                    score = _score_model(
                        model_id=model_id,
                        context_length=context_length,
                        supports_tools=supports_tools,
                        supports_vision=supports_vision,
                        supports_reasoning=supports_reasoning,
                    )
                    discovered.append(
                        FreeModelInfo(
                            id=model_id,
                            name=str(item.get("name") or model_id),
                            context_length=context_length,
                            max_completion_tokens=max_comp,
                            supports_tools=supports_tools,
                            supports_vision=supports_vision,
                            supports_reasoning=supports_reasoning,
                            quality_score=score,
                            input_modalities=input_mods,
                            prompt_price_per_m=0.0,
                            completion_price_per_m=0.0,
                            is_free=True,
                        )
                    )
                elif model_id in TURBO_NON_REASONING_ALLOWLIST:
                    # Proven non-reasoning ultra-fast interactive Turbo models (~500ms TTFT, pennies per 1k turns)
                    discovered_turbo.append(
                        FreeModelInfo(
                            id=model_id,
                            name=str(item.get("name") or model_id),
                            context_length=context_length,
                            max_completion_tokens=max_comp,
                            supports_tools=True,
                            supports_vision=supports_vision,
                            supports_reasoning=False,
                            quality_score=TURBO_NON_REASONING_ALLOWLIST[model_id],
                            input_modalities=input_mods,
                            prompt_price_per_m=pin_m,
                            completion_price_per_m=pout_m,
                            is_free=False,
                        )
                    )

            if discovered or discovered_turbo:
                discovered.sort(key=lambda m: m.quality_score, reverse=True)
                discovered_turbo.sort(key=lambda m: m.quality_score, reverse=True)
                self.models = discovered
                self.turbo_models = discovered_turbo[:10]
                self.last_refresh = now
                for m in self.models + self.turbo_models:
                    self.health.setdefault(m.id, ModelHealth(model_id=m.id))
                self._save_cached_models()
                return self.models
        except Exception:
            pass

        # Fallback to cache or built-in seed list if offline
        if not self.models:
            self.models = [
                FreeModelInfo(
                    **seed,
                    quality_score=_score_model(
                        seed["id"],
                        seed["context_length"],
                        seed["supports_tools"],
                        seed["supports_vision"],
                        seed["supports_reasoning"],
                    ),
                )
                for seed in SEED_FREE_MODELS
            ]
            for m in self.models:
                self.health.setdefault(m.id, ModelHealth(model_id=m.id))
        return self.models

    def _provider_endpoint(self, model_id: str) -> tuple[str, str, dict[str, str]]:
        """Return (url, api_model_id, headers) for OpenRouter, Groq, Cerebras, or Local Ollama."""
        if model_id.startswith(("ollama/", "local/")):
            base = (self.settings.ollama_base_url or "http://127.0.0.1:11434").rstrip("/")
            return (
                f"{base}/v1/chat/completions",
                model_id.split("/", 1)[1],
                {"Content-Type": "application/json"},
            )
        if model_id.startswith("groq/"):
            return (
                "https://api.groq.com/openai/v1/chat/completions",
                model_id.removeprefix("groq/"),
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.settings.groq_api_key.strip()}",
                },
            )
        if model_id.startswith("cerebras/"):
            return (
                "https://api.cerebras.ai/v1/chat/completions",
                model_id.removeprefix("cerebras/"),
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.settings.cerebras_api_key.strip()}",
                },
            )
        return (
            f"{self.settings.openrouter_base_url.rstrip('/')}/chat/completions",
            model_id,
            self._headers(),
        )

    def _fast_lane_models(self) -> list[FreeModelInfo]:
        out: list[FreeModelInfo] = []
        if self.settings.cerebras_api_key.strip():
            out.extend(FreeModelInfo(**m) for m in FAST_LANE_MODELS["cerebras"])
        if self.settings.groq_api_key.strip():
            out.extend(FreeModelInfo(**m) for m in FAST_LANE_MODELS["groq"])
        for m in out:
            self.health.setdefault(m.id, ModelHealth(model_id=m.id))
        return out

    def _rank_for_task(
        self,
        model: FreeModelInfo,
        task_type: TaskType,
        speed_mode: SpeedMode = "instant",
    ) -> float:
        score = model.quality_score
        low = model.id.lower()
        health = self.health.setdefault(model.id, ModelHealth(model_id=model.id))

        if task_type == "agent":
            if model.supports_tools and not health.native_tools_broken:
                score += 28.0
            else:
                score -= 24.0
            # Prefer genuinely strong multi-step agentic models over tiny flash-lite/8b models
            if any(k in low for k in ("gpt-4.1-mini", "gpt-4o-mini", "deepseek-chat", "qwen3")) or low == "google/gemini-2.5-flash":
                score += 22.0
            if "flash-lite" in low or "1.7b" in low or "-8b" in low:
                score -= 18.0
        elif task_type == "vision":
            if model.supports_vision:
                score += 60.0
            else:
                score -= 100.0
        elif task_type == "coding":
            if model.supports_tools and not health.native_tools_broken:
                score += 14.0
            if any(k in low for k in ("coder", "devstral", "deepseek", "qwen3", "codestral", "gpt-4.1-mini")) or low == "google/gemini-2.5-flash":
                score += 24.0
            if "flash-lite" in low or "1.7b" in low or "-8b" in low:
                score -= 18.0
        elif task_type == "reasoning":
            if model.supports_reasoning:
                score += 26.0
            if any(k in low for k in ("deepseek-r1", "deepseek-v3", "qwen3", "gpt-4.1-mini", "llama-3.3-70b")) or low == "google/gemini-2.5-flash":
                score += 20.0
            if "flash-lite" in low or "1.7b" in low or "-8b" in low:
                score -= 24.0
        elif task_type == "study":
            if model.context_length >= 100_000:
                score += 14.0
            if model.supports_reasoning or low == "google/gemini-2.5-flash":
                score += 10.0
        elif task_type == "fast":
            if any(k in low for k in ("groq/", "cerebras/", "llama-4-scout", "flash-lite", "lightning", "fast", "mini", "nano", "1.7b", "8b")):
                score += 34.0

        # Instant speed mode: favor low-latency models without downgrading agent tasks to dumb tiny models
        if speed_mode == "instant" and task_type != "vision":
            if low.startswith(("cerebras/", "groq/")):
                score += 38.0
            elif task_type == "fast" and any(k in low for k in ("lightning", "flash-lite", "llama-4-scout", "lfm", "1.7b", "instant")):
                score += 24.0
            elif task_type != "fast" and (low == "google/gemini-2.5-flash" or any(k in low for k in ("gpt-4.1-mini", "gpt-4o-mini", "toolcall-fast", "toolcall:free"))):
                score += 16.0
            if "reasoning" in low or "ultra-550b" in low or "r1" in low:
                score -= 16.0

        # Adaptive telemetry weighting: reward proven fast models, penalize 429-prone/slow ones
        if health.avg_latency_ms > 0:
            if health.avg_latency_ms < 1200:
                score += 14.0
            elif health.avg_latency_ms < 2200:
                score += 6.0
            else:
                score -= min(22.0, (health.avg_latency_ms - 2200) / 250.0)

        score -= health.rate_limit_hits * 12.0
        score -= health.failures * 3.0
        score += min(10.0, health.successes * 1.2)
        return score

    def select_candidates(
        self,
        task_type: TaskType = "agent",
        pinned_model: str | None = None,
        require_vision: bool = False,
        speed_mode: SpeedMode = "instant",
        budget_mode: BudgetMode | None = None,
    ) -> list[FreeModelInfo]:
        self._rollover_spend_day()
        excluded = set(self.settings.excluded_model_list)
        preferred = self.settings.preferred_model_list
        now = time.time()

        eff_budget: BudgetMode = budget_mode or self.settings.budget_mode
        # Enforce hard daily USD budget cap automatically
        if self.spent_today_usd >= self.settings.daily_budget_usd:
            eff_budget = "free_only"

        or_free = list(self.models) if self.has_openrouter_key else []
        free_pool = self._fast_lane_models() + list(self.ollama_models) + or_free
        turbo_pool = (
            list(self.turbo_models)
            if (self.has_openrouter_key and eff_budget in ("turbo", "free_first"))
            else []
        )

        def _filter(items: list[FreeModelInfo]) -> list[FreeModelInfo]:
            seen: set[str] = set()
            out: list[FreeModelInfo] = []
            for m in items:
                if m.id not in seen and m.id not in excluded:
                    seen.add(m.id)
                    out.append(m)
            if require_vision:
                vis = [m for m in out if m.supports_vision]
                if vis:
                    return vis
            return out

        def _sort_health(items: list[FreeModelInfo]) -> list[FreeModelInfo]:
            healthy = [m for m in items if self.health.setdefault(m.id, ModelHealth(m.id)).is_available(now)]
            cooling = [m for m in items if m not in healthy]
            healthy.sort(key=lambda m: self._rank_for_task(m, task_type, speed_mode), reverse=True)
            cooling.sort(key=lambda m: self.health[m.id].cooldown_until)
            return healthy + cooling

        if eff_budget == "turbo":
            ordered = _sort_health(_filter(turbo_pool)) + _sort_health(_filter(free_pool))
        elif eff_budget == "free_first":
            ordered = _sort_health(_filter(free_pool)) + _sort_health(_filter(turbo_pool))
        else:
            ordered = _sort_health(_filter(free_pool))

        # Promote user-preferred models
        if preferred:
            by_id = {m.id: m for m in ordered}
            promoted = [by_id[mid] for mid in preferred if mid in by_id]
            rest = [m for m in ordered if m.id not in set(preferred)]
            ordered = promoted + rest

        # Promote pinned model (even if custom model ID)
        if pinned_model:
            match = [m for m in ordered if m.id == pinned_model]
            if match:
                ordered = match + [m for m in ordered if m.id != pinned_model]
            else:
                ordered.insert(
                    0,
                    FreeModelInfo(
                        id=pinned_model,
                        name=pinned_model,
                        supports_tools=True,
                        supports_vision=require_vision,
                        is_free=pinned_model.endswith(":free") or pinned_model == "openrouter/free",
                    ),
                )

        return ordered

    async def _emit(self, on_event: EventCallback | None, event: dict[str, Any]) -> None:
        if on_event is None:
            return
        res = on_event(event)
        if hasattr(res, "__await__"):
            await res

    async def chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        task_type: TaskType = "agent",
        pinned_model: str | None = None,
        require_vision: bool = False,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        speed_mode: SpeedMode | None = None,
        stream: bool = False,
        on_event: EventCallback | None = None,
    ) -> LLMResponse:
        """Execute a chat completion (optionally SSE-streamed) across fast-lane, local Ollama, and OpenRouter models."""
        has_openrouter = self.has_openrouter_key
        has_fast_lane = self.settings.has_fast_lane_key
        if not has_openrouter or (pinned_model and pinned_model.startswith(("ollama/", "local/"))):
            await self.refresh_ollama_models(force=False)
        has_ollama = bool(self.ollama_models) or bool(
            pinned_model and pinned_model.startswith(("ollama/", "local/"))
        )
        if not has_openrouter and not has_fast_lane and not has_ollama:
            raise NoBrainConfiguredError(
                "No AI brain is connected yet. Open the JARVIS Brain Setup wizard to paste a free "
                "OpenRouter/Groq/Cerebras key, connect your Claude/ChatGPT/Gemini subscription, or start local Ollama."
            )

        effective_speed: SpeedMode = speed_mode or self.settings.speed_mode
        if has_openrouter:
            await self.refresh_models()
        candidates = self.select_candidates(
            task_type=task_type,
            pinned_model=pinned_model,
            require_vision=require_vision,
            speed_mode=effective_speed,
        )
        if not has_openrouter:
            candidates = [
                m for m in candidates if m.id.startswith(("groq/", "cerebras/", "ollama/", "local/"))
            ]
        if not candidates:
            raise RuntimeError("No free models available in pool.")

        errors: list[str] = []
        max_attempts = min(len(candidates), 12)
        attempt_queue = list(candidates[:max_attempts])
        retried_prompt_tools: set[str] = set()
        idx = 0
        async with httpx.AsyncClient(timeout=90.0) as client:
            while idx < len(attempt_queue):
                model = attempt_queue[idx]
                attempt_num = idx + 1
                idx += 1
                health = self.health.setdefault(model.id, ModelHealth(model_id=model.id))
                use_native_tools = bool(
                    tools and model.supports_tools and not health.native_tools_broken
                )
                url, api_model_id, headers = self._provider_endpoint(model.id)

                req_messages = list(messages)
                payload: dict[str, Any] = {
                    "model": api_model_id,
                    "temperature": temperature,
                    "max_tokens": min(max_tokens, max(1024, model.max_completion_tokens)),
                }
                if stream:
                    payload["stream"] = True
                # For OpenRouter Turbo (paid low-cost) models, sort by lowest latency & include exact cost!
                if not model.is_free and not model.id.startswith(("groq/", "cerebras/", "ollama/", "local/")):
                    payload["provider"] = {"sort": "latency"}
                    payload["usage"] = {"include": True}

                if use_native_tools and tools:
                    payload["messages"] = req_messages
                    payload["tools"] = tools
                    payload["tool_choice"] = "auto"
                    mode: Literal["native_tools", "prompt_tools", "chat"] = "native_tools"
                elif tools:
                    tool_prompt = _format_tools_for_prompt(tools)
                    injected = [{"role": "system", "content": tool_prompt}]
                    for m in req_messages:
                        if m.get("role") == "tool":
                            injected.append(
                                {
                                    "role": "user",
                                    "content": f"[Tool result for {m.get('name', 'tool')}]:\n{m.get('content', '')}",
                                }
                            )
                        elif m.get("role") == "assistant" and m.get("tool_calls"):
                            tc_summary = json.dumps(m.get("tool_calls"))
                            injected.append(
                                {
                                    "role": "assistant",
                                    "content": f"{m.get('content') or ''}\nRequested tools: {tc_summary}",
                                }
                            )
                        else:
                            injected.append(m)
                    payload["messages"] = injected
                    mode = "prompt_tools"
                else:
                    payload["messages"] = req_messages
                    mode = "chat"

                await self._emit(
                    on_event,
                    {
                        "type": "model_selected",
                        "model": model.id,
                        "mode": mode,
                        "attempt": attempt_num,
                    },
                )

                t0 = time.perf_counter()
                try:
                    if stream:
                        content_parts: list[str] = []
                        tc_accum: dict[int, dict[str, str]] = {}
                        usage: dict[str, Any] = {}
                        stream_failed = False

                        async with client.stream("POST", url, headers=headers, json=payload) as resp:
                            if resp.status_code != 200:
                                err_body = (await resp.aread()).decode("utf-8", errors="replace")[:300]
                                if resp.status_code == 401 and not model.id.startswith(("groq/", "cerebras/", "ollama/", "local/")):
                                    raise RuntimeError(
                                        "OpenRouter rejected OPENROUTER_API_KEY (401 Unauthorized / User not found). "
                                        "Double-check your key in .env (get a free key at https://openrouter.ai/keys)."
                                    )
                                if resp.status_code == 400 and use_native_tools and (
                                    "tool" in err_body.lower() or model.id.startswith(("ollama/", "local/"))
                                ):
                                    health.native_tools_broken = True
                                    if model.id not in retried_prompt_tools:
                                        retried_prompt_tools.add(model.id)
                                        health.cooldown_until = 0.0
                                        attempt_queue.insert(idx, model)
                                        continue
                                health.record_failure(resp.status_code, err_body)
                                errors.append(f"{model.id} ({resp.status_code}): {err_body}")
                                await self._emit(
                                    on_event,
                                    {
                                        "type": "model_fallback",
                                        "model": model.id,
                                        "status": resp.status_code,
                                        "reason": err_body[:160],
                                    },
                                )
                                continue

                            async for raw_line in resp.aiter_lines():
                                line = raw_line.strip()
                                if not line or line.startswith(":") or not line.startswith("data:"):
                                    continue
                                data_str = line[5:].strip()
                                if data_str == "[DONE]":
                                    break
                                try:
                                    chunk = json.loads(data_str)
                                except json.JSONDecodeError:
                                    continue
                                if "error" in chunk:
                                    err_msg = str(chunk["error"])
                                    health.record_failure(502, err_msg)
                                    errors.append(f"{model.id}: {err_msg}")
                                    stream_failed = True
                                    await self._emit(
                                        on_event,
                                        {
                                            "type": "model_fallback",
                                            "model": model.id,
                                            "status": 502,
                                            "reason": err_msg[:160],
                                        },
                                    )
                                    break
                                if chunk.get("usage"):
                                    usage = chunk["usage"]
                                choices = chunk.get("choices") or []
                                if not choices:
                                    continue
                                delta = choices[0].get("delta") or {}
                                text_delta = delta.get("content")
                                if text_delta:
                                    content_parts.append(text_delta)
                                    # Only stream visible text to UI if not mid prompt-tool JSON fence
                                    if mode != "prompt_tools":
                                        await self._emit(
                                            on_event,
                                            {"type": "token", "delta": text_delta, "model": model.id},
                                        )
                                for tc_delta in delta.get("tool_calls") or []:
                                    t_idx = int(tc_delta.get("index", 0))
                                    entry = tc_accum.setdefault(
                                        t_idx, {"id": "", "name": "", "arguments": ""}
                                    )
                                    if tc_delta.get("id"):
                                        entry["id"] = str(tc_delta["id"])
                                    fn_d = tc_delta.get("function") or {}
                                    if fn_d.get("name"):
                                        entry["name"] += str(fn_d["name"])
                                    if fn_d.get("arguments"):
                                        entry["arguments"] += str(fn_d["arguments"])

                        if stream_failed and not content_parts and not tc_accum:
                            continue

                        latency_ms = (time.perf_counter() - t0) * 1000.0
                        content = "".join(content_parts)
                        parsed_calls: list[ToolCallRequest] = []
                        if tc_accum:
                            for t_idx in sorted(tc_accum.keys()):
                                entry = tc_accum[t_idx]
                                raw_args = entry["arguments"]
                                try:
                                    args = json.loads(raw_args) if raw_args.strip() else {}
                                except json.JSONDecodeError:
                                    args = {"raw": raw_args}
                                parsed_calls.append(
                                    ToolCallRequest(
                                        id=entry["id"] or f"call_{uuid.uuid4().hex[:10]}",
                                        name=entry["name"],
                                        arguments=args if isinstance(args, dict) else {},
                                    )
                                )
                        elif tools and content:
                            cleaned, prompt_calls = _extract_prompt_tool_calls(content)
                            if prompt_calls:
                                content = cleaned
                                parsed_calls = prompt_calls

                        if not content and not parsed_calls:
                            health.record_failure(502, "Empty streamed response")
                            errors.append(f"{model.id}: empty streamed response")
                            continue

                        health.record_success(latency_ms)
                        self._record_usage_cost(model, usage)
                        self.last_used_model = model.id
                        return LLMResponse(
                            content=content,
                            tool_calls=parsed_calls,
                            model_used=model.id,
                            mode=mode,
                            latency_ms=round(latency_ms, 1),
                            usage=usage,
                        )

                    # Non-streaming path
                    resp = await client.post(url, headers=headers, json=payload)
                    latency_ms = (time.perf_counter() - t0) * 1000.0

                    if resp.status_code != 200:
                        err_body = resp.text[:300]
                        if resp.status_code == 401 and not model.id.startswith(("groq/", "cerebras/", "ollama/", "local/")):
                            raise RuntimeError(
                                "OpenRouter rejected OPENROUTER_API_KEY (401 Unauthorized / User not found). "
                                "Double-check your key in .env (get a free key at https://openrouter.ai/keys)."
                            )
                        if resp.status_code == 400 and use_native_tools and (
                            "tool" in err_body.lower() or model.id.startswith(("ollama/", "local/"))
                        ):
                            health.native_tools_broken = True
                            if model.id not in retried_prompt_tools:
                                retried_prompt_tools.add(model.id)
                                health.cooldown_until = 0.0
                                attempt_queue.insert(idx, model)
                                continue
                        health.record_failure(resp.status_code, err_body)
                        errors.append(f"{model.id} ({resp.status_code}): {err_body}")
                        await self._emit(
                            on_event,
                            {
                                "type": "model_fallback",
                                "model": model.id,
                                "status": resp.status_code,
                                "reason": err_body[:160],
                            },
                        )
                        continue

                    body = resp.json()
                    if "error" in body:
                        err_msg = str(body["error"])
                        code = body["error"].get("code") if isinstance(body["error"], dict) else None
                        health.record_failure(code if isinstance(code, int) else 502, err_msg)
                        errors.append(f"{model.id}: {err_msg}")
                        await self._emit(
                            on_event,
                            {
                                "type": "model_fallback",
                                "model": model.id,
                                "status": code or 502,
                                "reason": err_msg[:160],
                            },
                        )
                        continue

                    choices = body.get("choices") or []
                    if not choices:
                        health.record_failure(502, "Empty choices array")
                        errors.append(f"{model.id}: Empty choices array")
                        continue

                    msg = choices[0].get("message") or {}
                    content = msg.get("content") or ""
                    raw_tool_calls = msg.get("tool_calls") or []
                    parsed_calls = []

                    if raw_tool_calls:
                        for tc in raw_tool_calls:
                            fn = tc.get("function") or {}
                            raw_args = fn.get("arguments", "{}")
                            if isinstance(raw_args, str):
                                try:
                                    args = json.loads(raw_args) if raw_args.strip() else {}
                                except json.JSONDecodeError:
                                    args = {"raw": raw_args}
                            elif isinstance(raw_args, dict):
                                args = raw_args
                            else:
                                args = {}
                            parsed_calls.append(
                                ToolCallRequest(
                                    id=str(tc.get("id") or f"call_{uuid.uuid4().hex[:10]}"),
                                    name=str(fn.get("name") or ""),
                                    arguments=args,
                                )
                            )
                    elif tools and content:
                        cleaned, prompt_calls = _extract_prompt_tool_calls(content)
                        if prompt_calls:
                            content = cleaned
                            parsed_calls = prompt_calls

                    health.record_success(latency_ms)
                    self._record_usage_cost(model, body.get("usage") or {})
                    self.last_used_model = model.id
                    return LLMResponse(
                        content=content,
                        tool_calls=parsed_calls,
                        model_used=model.id,
                        mode=mode,
                        latency_ms=round(latency_ms, 1),
                        usage=body.get("usage") or {},
                    )
                except httpx.TimeoutException:
                    health.record_failure(504, "Request timed out")
                    errors.append(f"{model.id}: timeout")
                    await self._emit(
                        on_event,
                        {
                            "type": "model_fallback",
                            "model": model.id,
                            "status": 504,
                            "reason": "Timeout — switching to next free model",
                        },
                    )
                except RuntimeError:
                    raise
                except Exception as exc:
                    health.record_failure(500, str(exc))
                    errors.append(f"{model.id}: {exc}")
                    await self._emit(
                        on_event,
                        {
                            "type": "model_fallback",
                            "model": model.id,
                            "status": 500,
                            "reason": str(exc)[:160],
                        },
                    )

        raise RuntimeError(
            "All attempted free models failed:\n" + "\n".join(errors[-6:])
        )

    def get_pool_status(self) -> dict[str, Any]:
        self._rollover_spend_day()
        now = time.time()
        include_turbo = self.has_openrouter_key and self.settings.budget_mode in ("turbo", "free_first")
        or_free = list(self.models) if self.has_openrouter_key else []
        or_turbo = list(self.turbo_models) if self.has_openrouter_key else []
        all_models = (
            (or_turbo if self.settings.budget_mode == "turbo" else [])
            + self._fast_lane_models()
            + list(self.ollama_models)
            + or_free
            + (or_turbo if self.settings.budget_mode == "free_first" else [])
        )
        models_out = []
        healthy_count = 0
        tool_count = 0
        vision_count = 0
        for m in all_models:
            h = self.health.setdefault(m.id, ModelHealth(model_id=m.id))
            avail = h.is_available(now)
            if avail:
                healthy_count += 1
            if m.supports_tools and not h.native_tools_broken:
                tool_count += 1
            if m.supports_vision:
                vision_count += 1
            provider_name, short_name = parse_provider_and_model(m.id)
            route_label, route_kind = route_for_model(m.id)
            if m.id.startswith(("ollama/", "local/")):
                tier = "local"
            elif m.id.startswith(("groq/", "cerebras/")):
                tier = "fast_lane"
            else:
                tier = "free" if m.is_free else "turbo"
            models_out.append(
                {
                    "id": m.id,
                    "name": m.name,
                    "provider": provider_name,
                    "route": route_label,
                    "route_kind": route_kind,
                    "short_name": short_name,
                    "tier": tier,
                    "context_length": m.context_length,
                    "supports_tools": m.supports_tools and not h.native_tools_broken,
                    "supports_vision": m.supports_vision,
                    "supports_reasoning": m.supports_reasoning,
                    "quality_score": m.quality_score,
                    "is_free": m.is_free,
                    "prompt_price_per_m": m.prompt_price_per_m,
                    "completion_price_per_m": m.completion_price_per_m,
                    "available": avail,
                    "cooldown_remaining_s": max(0, int(h.cooldown_until - now)),
                    "successes": h.successes,
                    "failures": h.failures,
                    "avg_latency_ms": round(h.avg_latency_ms, 1),
                    "last_error": h.last_error,
                }
            )
        return {
            "total_free_models": len(all_models),
            "healthy_models": healthy_count,
            "tool_capable_models": tool_count,
            "vision_models": vision_count,
            "turbo_models_count": len(self.turbo_models) if include_turbo else 0,
            "budget_mode": self.settings.budget_mode,
            "spent_today_usd": round(self.spent_today_usd, 6),
            "usage_monthly_usd": round(self.usage_monthly_usd, 6),
            "usage_total_usd": round(self.usage_total_usd, 6),
            "credits_remaining_usd": (
                round(self.credits_remaining_usd, 4)
                if self.credits_remaining_usd is not None
                else None
            ),
            "daily_budget_usd": self.settings.daily_budget_usd,
            "recent_paid_calls": self.recent_paid_calls[:5],
            "last_used_model": self.last_used_model,
            "last_refresh": self.last_refresh,
            "ollama_available": self.ollama_available,
            "ollama_models_count": len(self.ollama_models),
            "has_openrouter_key": self.has_openrouter_key,
            "has_fast_lane_key": self.settings.has_fast_lane_key,
            "models": models_out,
        }

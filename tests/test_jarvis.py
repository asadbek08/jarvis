"""Automated tests for Jarvis OS: free-model pool, tools, agent loop, study exports, and API."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis.config import JarvisSettings
from jarvis.core.agent import JarvisAgent
from jarvis.core.memory import MemoryStore
from jarvis.llm.openrouter_pool import (
    FreeModelInfo,
    LLMResponse,
    OpenRouterFreePool,
    ToolCallRequest,
    _extract_prompt_tool_calls,
)
from jarvis.server import create_app
from jarvis.tools import build_default_registry


def make_settings(tmp_path: Path) -> JarvisSettings:
    s = JarvisSettings(
        OPENROUTER_API_KEY="sk-or-test-key",
        JARVIS_DATA_DIR=tmp_path / "data",
        JARVIS_EXECUTION_MODE="autopilot",
        EMAIL_ADDRESS="",
        EMAIL_PASSWORD="",
        TELEGRAM_BOT_TOKEN="",
        TELEGRAM_API_ID="",
        TELEGRAM_API_HASH="",
    )
    s.ensure_dirs()
    return s


@pytest.mark.asyncio
async def test_free_model_discovery_strictly_filters_paid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)

    mock_catalog = {
        "data": [
            {
                "id": "openai/gpt-4o",
                "name": "GPT-4o (paid)",
                "pricing": {"prompt": "0.0000025", "completion": "0.00001"},
                "context_length": 128000,
                "supported_parameters": ["tools"],
                "architecture": {"input_modalities": ["text", "image"]},
            },
            {
                "id": "meta-llama/llama-3.3-70b-instruct:free",
                "name": "Llama 3.3 70B (free)",
                "pricing": {"prompt": "0", "completion": "0"},
                "context_length": 131072,
                "supported_parameters": ["tools"],
                "architecture": {"input_modalities": ["text"]},
            },
            {
                "id": "google/gemma-3-27b-it:free",
                "name": "Gemma 3 27B (free)",
                "pricing": {"prompt": "0.0", "completion": "0.0"},
                "context_length": 96000,
                "supported_parameters": [],
                "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
            },
            {
                "id": "google/lyria-3-clip-preview",
                "name": "Lyria Audio Only",
                "pricing": {"prompt": "0", "completion": "0"},
                "context_length": 64000,
                "supported_parameters": [],
                "architecture": {"input_modalities": ["text"], "output_modalities": ["audio"]},
            },
        ]
    }

    async def fake_get(self, url, **kwargs):
        return httpx.Response(200, json=mock_catalog, request=httpx.Request("GET", url))

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    models = await pool.refresh_models(force=True)
    ids = [m.id for m in models]
    assert "openai/gpt-4o" not in ids
    assert "google/lyria-3-clip-preview" not in ids
    assert "meta-llama/llama-3.3-70b-instruct:free" in ids
    assert "google/gemma-3-27b-it:free" in ids

    vision_ranked = pool.select_candidates(task_type="vision", require_vision=True)
    assert vision_ranked[0].id == "google/gemma-3-27b-it:free"


@pytest.mark.asyncio
async def test_pool_automatic_failover_on_429(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    pool.models = [
        FreeModelInfo(id="model-a:free", name="A", supports_tools=True, quality_score=90),
        FreeModelInfo(id="model-b:free", name="B", supports_tools=False, quality_score=80),
    ]
    pool.last_refresh = 9e12

    calls: list[str] = []

    async def fake_post(self, url, json=None, **kwargs):
        calls.append(json["model"])
        if json["model"] == "model-a:free":
            return httpx.Response(429, text="Rate limit exceeded", request=httpx.Request("POST", url))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "Handled by fallback model B!"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    events: list[dict[str, Any]] = []
    resp = await pool.chat_completion(
        messages=[{"role": "user", "content": "Hello"}],
        on_event=lambda ev: events.append(ev),
    )
    assert resp.model_used == "model-b:free"
    assert resp.content == "Handled by fallback model B!"
    assert calls == ["model-a:free", "model-b:free"]
    assert any(e["type"] == "model_fallback" for e in events)
    assert not pool.health["model-a:free"].is_available()


def test_prompt_tool_call_extraction() -> None:
    raw = 'Let me check.\n```tool_call\n{"name": "run_shell", "arguments": {"command": "echo hi"}}\n```'
    cleaned, calls = _extract_prompt_tool_calls(raw)
    assert cleaned == "Let me check."
    assert len(calls) == 1
    assert calls[0].name == "run_shell"
    assert calls[0].arguments == {"command": "echo hi"}


@pytest.mark.asyncio
async def test_local_tools_and_agent_loop(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    memory = MemoryStore(settings.db_path)
    registry, _, _ = build_default_registry(settings, pool)
    agent = JarvisAgent(settings, pool, registry, memory)

    # Verify shell + python + file tools directly
    sh_res = await registry.execute("run_shell", {"command": "echo jarvis_ok"})
    assert sh_res.ok and "jarvis_ok" in sh_res.output

    py_res = await registry.execute("run_python", {"code": "print(6 * 7)"})
    assert py_res.ok and "42" in py_res.output

    target_file = tmp_path / "hello.txt"
    w_res = await registry.execute("write_file", {"path": str(target_file), "content": "hello world"})
    assert w_res.ok
    r_res = await registry.execute("read_file", {"path": str(target_file)})
    assert r_res.ok and "hello world" in r_res.output

    # Mock multi-step autonomous agent turn: calls run_python then replies
    pool.chat_completion = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(id="c1", name="run_python", arguments={"code": "print(100 + 23)"})
                ],
                model_used="qwen/qwen3-coder:free",
                mode="native_tools",
                latency_ms=120.0,
            ),
            LLMResponse(
                content="The result is 123.",
                tool_calls=[],
                model_used="qwen/qwen3-coder:free",
                mode="native_tools",
                latency_ms=95.0,
            ),
        ]
    )

    turn = await agent.run_turn("Compute 100 + 23 in Python", session_id="t1")
    assert turn.steps_taken == 2
    assert "123" in turn.reply
    assert len(turn.tool_trace) == 1
    assert turn.tool_trace[0]["tool"] == "run_python"
    assert len(memory.recent_audit()) == 1


@pytest.mark.asyncio
async def test_study_generators_mcq_and_flashcards(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    registry, _, _ = build_default_registry(settings, pool)

    pool.chat_completion = AsyncMock(  # type: ignore[method-assign]
        side_effect=[
            LLMResponse(
                content='[{"question":"What is TCP?","options":["A) Connection-oriented","B) Stateless","C) Routing","D) Physical"],"answer":"A","explanation":"TCP uses a 3-way handshake."}]',
                tool_calls=[],
                model_used="deepseek/deepseek-r1:free",
                mode="chat",
                latency_ms=100.0,
            ),
            LLMResponse(
                content='[{"front":"What is deadlock?","back":"Circular wait where processes block forever.","tag":"os"}]',
                tool_calls=[],
                model_used="deepseek/deepseek-r1:free",
                mode="chat",
                latency_ms=100.0,
            ),
        ]
    )

    mcq_res = await registry.execute("generate_mcqs", {"source": "TCP notes", "count": 1, "title": "Net Quiz"})
    assert mcq_res.ok
    assert Path(mcq_res.data["html_path"]).exists()
    assert Path(mcq_res.data["md_path"]).exists()

    fc_res = await registry.execute("generate_flashcards", {"source": "OS notes", "count": 1, "deck_name": "OS Deck"})
    assert fc_res.ok
    assert Path(fc_res.data["html_path"]).exists()
    assert Path(fc_res.data["tsv_path"]).exists()


def test_fastapi_server_endpoints(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r_idx = client.get("/")
        assert r_idx.status_code == 200
        assert "JARVIS OS" in r_idx.text

        r_health = client.get("/api/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"

        r_tel = client.get("/api/telemetry")
        assert r_tel.status_code == 200
        tel = r_tel.json()
        assert "system" in tel and "pool" in tel and "cpu_percent" in tel["system"]

        r_tools = client.get("/api/tools")
        assert r_tools.status_code == 200
        tool_names = {t["name"] for t in r_tools.json()}
        assert {
            "run_shell",
            "run_python",
            "web_search",
            "browser_open",
            "clone_and_launch_github_app",
            "start_background_process",
            "list_running_apps",
            "stop_running_app",
            "email_send",
            "telegram_send",
            "generate_mcqs",
            "generate_flashcards",
        }.issubset(tool_names)

        r_apps = client.get("/api/apps")
        assert r_apps.status_code == 200
        assert isinstance(r_apps.json(), list)

        r_mem = client.post("/api/memory", json={"key": "university_portal", "value": "https://portal.uni.edu"})
        assert r_mem.status_code == 200
        assert client.get("/api/memory").json()["university_portal"] == "https://portal.uni.edu"


@pytest.mark.asyncio
async def test_clone_and_launch_app_lifecycle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify real git clone, auto-detection, live localhost server launch, logs, and clean stop."""
    import subprocess
    from jarvis.tools import app_runner_tools

    # Prevent popping a real browser tab during automated pytest
    monkeypatch.setattr(app_runner_tools, "_open_url_in_browser", lambda url, os_name: None)

    # Create a tiny local git repo simulating a GitHub web app
    origin_repo = tmp_path / "demo-job-agent"
    origin_repo.mkdir()
    (origin_repo / "index.html").write_text("<h1>JobAgent Running</h1>", encoding="utf-8")
    subprocess.run(["git", "init"], cwd=origin_repo, check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "test@jarvis.local"], cwd=origin_repo, check=True)
    subprocess.run(["git", "config", "user.name", "Jarvis Test"], cwd=origin_repo, check=True)
    subprocess.run(["git", "add", "."], cwd=origin_repo, check=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=origin_repo, check=True, capture_output=True)

    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    registry, _, app_manager = build_default_registry(settings, pool)
    app_manager.apps_root = tmp_path / "JarvisApps"

    try:
        res = await registry.execute(
            "clone_and_launch_github_app",
            {"repo_url": str(origin_repo), "app_name": "demo-job-agent"},
        )
        assert res.ok, res.output
        urls = res.data.get("urls") or []
        assert len(urls) == 1 and urls[0].startswith("http://127.0.0.1:")

        # Confirm the launched app is actually serving HTTP live!
        http_resp = httpx.get(urls[0], timeout=5.0)
        assert http_resp.status_code == 200
        assert "JobAgent Running" in http_resp.text

        listed = await registry.execute("list_running_apps", {})
        assert listed.ok and "demo-job-agent" in listed.output and "RUNNING" in listed.output

        stopped = await registry.execute("stop_running_app", {"name": "demo-job-agent"})
        assert stopped.ok and "Stopped" in stopped.output
    finally:
        app_manager.stop_all()


@pytest.mark.asyncio
async def test_smart_tool_filtering_and_instant_ranking(tmp_path: Path) -> None:
    from jarvis.core.agent import _select_tool_categories

    # Pure chat sends 0 tools for maximum speed
    assert _select_tool_categories("Hi Jarvis, how are you?") == set()
    # GitHub app launch selects focused apps+files+system+browser categories
    gh_cats = _select_tool_categories("Clone and launch https://github.com/user/job-agent")
    assert gh_cats is not None and "apps" in gh_cats and "email" not in gh_cats

    # Fast-lane Groq key promotes Groq above OpenRouter free models in instant mode
    s = JarvisSettings(
        OPENROUTER_API_KEY="sk-or-test-key",
        GROQ_API_KEY="gsk_test_key",
        JARVIS_DATA_DIR=tmp_path / "data2",
    )
    pool = OpenRouterFreePool(s)
    pool.models = [
        FreeModelInfo(id="nvidia/nemotron-3-ultra-550b:free", name="Ultra", supports_tools=True, quality_score=100),
        FreeModelInfo(id="nvidia/nemotron-3.5-lightning:free", name="Lightning", supports_tools=True, quality_score=90),
    ]
    cands = pool.select_candidates(task_type="fast", speed_mode="instant")
    assert cands[0].id.startswith("groq/")


@pytest.mark.asyncio
async def test_sse_token_streaming_and_tool_deltas(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    pool.models = [
        FreeModelInfo(id="nvidia/nemotron-3.5-lightning:free", name="Lightning", supports_tools=True, quality_score=95)
    ]
    pool.last_refresh = 9e12

    sse_lines = [
        'data: {"choices":[{"delta":{"content":"Good evening, "}}]}',
        'data: {"choices":[{"delta":{"content":"sir. Systems nominal."}}]}',
        "data: [DONE]",
    ]

    class FakeStreamResp:
        status_code = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def aiter_lines(self):
            for ln in sse_lines:
                yield ln

    monkeypatch.setattr(httpx.AsyncClient, "stream", lambda self, *a, **kw: FakeStreamResp())

    tokens: list[str] = []
    resp = await pool.chat_completion(
        messages=[{"role": "user", "content": "status"}],
        stream=True,
        on_event=lambda ev: tokens.append(ev["delta"]) if ev.get("type") == "token" else None,
    )
    assert resp.content == "Good evening, sir. Systems nominal."
    assert tokens == ["Good evening, ", "sir. Systems nominal."]


def test_turbo_budget_mode_and_daily_cap(tmp_path: Path) -> None:
    s = JarvisSettings(
        OPENROUTER_API_KEY="sk-or-test-key",
        JARVIS_DATA_DIR=tmp_path / "data_budget",
        JARVIS_BUDGET_MODE="turbo",
        JARVIS_DAILY_BUDGET_USD=0.50,
    )
    pool = OpenRouterFreePool(s)
    pool.models = [
        FreeModelInfo(id="nvidia/nemotron-3.5-lightning:free", name="Free", supports_tools=True, is_free=True, quality_score=90)
    ]
    pool.turbo_models = [
        FreeModelInfo(
            id="qwen/qwen3.7-flash",
            name="Qwen 3.7 Flash",
            supports_tools=True,
            is_free=False,
            prompt_price_per_m=0.03,
            completion_price_per_m=0.13,
            quality_score=120,
        )
    ]

    # Under budget -> Turbo model ranked #1
    cands_turbo = pool.select_candidates(task_type="fast", speed_mode="instant", budget_mode="turbo")
    assert cands_turbo[0].id == "qwen/qwen3.7-flash"

    # Once daily cap is reached -> strictly falls back to $0 free models only
    pool.spent_today_usd = 0.55
    cands_capped = pool.select_candidates(task_type="fast", speed_mode="instant", budget_mode="turbo")
    assert all(m.is_free for m in cands_capped)


def test_websocket_cancel_bargein(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json({"type": "cancel"})
            msg = ws.receive_json()
            assert msg["type"] == "cancelled"
            assert msg["was_running"] is False


def test_persistent_visited_sites_and_prompt_injection(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    mem = MemoryStore(settings.db_path)
    mem.record_site("https://didattica.polito.it/pls/static/studente/#/", "Portale della Didattica")
    mem.record_site("https://finance.yahoo.com/quote/NVDA/news/", "NVIDIA News")

    pool = OpenRouterFreePool(settings)
    reg, _, _ = build_default_registry(settings, pool, memory=mem)
    agent = JarvisAgent(settings, pool, reg, mem)
    prompt = agent._build_system_prompt()
    assert "Portale della Didattica: https://didattica.polito.it/pls/static/studente/#/" in prompt
    assert "RECENTLY ACCESSED & LOGGED-IN WEBSITES" in prompt


def test_wake_daemon_double_clap_and_wake_word() -> None:
    import numpy as np
    from jarvis.wake_daemon import DoubleClapDetector, FRAME_SAMPLES, matches_wake_word

    assert matches_wake_word("Hey Jarvis, check my email")
    assert matches_wake_word("Okay Jarvis")
    assert matches_wake_word("Wake up Jarvis")
    assert not matches_wake_word("jarvis")
    assert not matches_wake_word("I was talking about Jarvis earlier")
    assert not matches_wake_word("service")
    assert not matches_wake_word("what is the weather")

    det = DoubleClapDetector()
    quiet = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    # Impulsive clap spike (short burst inside a 30ms frame -> high crest factor)
    clap = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    clap[10:22] = 0.75

    # Sustained sine wave (low crest factor ~1.41) should NOT trigger clap
    sine = (0.5 * np.sin(np.linspace(0, 20 * np.pi, FRAME_SAMPLES))).astype(np.float32)
    assert det.process_frame(sine, 100.0) is None
    assert det.process_frame(quiet, 130.0) is None

    # First clap at t=500ms, decays at 530ms
    assert det.process_frame(clap, 500.0) is None
    assert det.process_frame(quiet, 530.0) == "clap1"

    # Second clap 300ms later -> triggers double_clap!
    assert det.process_frame(clap, 830.0) is None
    assert det.process_frame(quiet, 860.0) == "double_clap"


def test_finger_snap_detector_and_sleep_endpoint(tmp_path: Path) -> None:
    import numpy as np
    from jarvis.wake_daemon import FingerSnapDetector, FRAME_SAMPLES, SAMPLE_RATE

    snap_det = FingerSnapDetector()
    quiet = np.zeros(FRAME_SAMPLES, dtype=np.float32)

    # Low-frequency 300Hz thump/voice should NOT trigger finger snap
    t = np.arange(FRAME_SAMPLES, dtype=np.float32) / SAMPLE_RATE
    low_voice = (0.6 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    assert snap_det.process_frame(low_voice, 100.0) is False
    assert snap_det.process_frame(quiet, 130.0) is False

    # Crisp high-frequency 4500Hz impulsive finger snap (short 15-sample burst) -> triggers True!
    snap_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    snap_frame[20:36] = (0.85 * np.sin(2 * np.pi * 4500 * t[20:36])).astype(np.float32)
    assert snap_det.process_frame(snap_frame, 500.0) is False
    assert snap_det.process_frame(quiet, 530.0) is True

    # Verify /api/sleep, /api/wake, and /api/hud/dismiss are ALL suppressed during calibration!
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r = client.post("/api/sleep")
        assert r.status_code == 200
        assert r.json()["ok"] is True

        r_cal = client.post("/api/sound/calibrating?seconds=60")
        assert r_cal.status_code == 200
        assert client.get("/api/health").json()["sound_calibrating"] is True
        assert client.post("/api/sleep").json().get("suppressed") == "calibrating"
        assert client.post("/api/wake").json().get("suppressed") == "calibrating"
        assert client.post("/api/hud/dismiss").json().get("suppressed") == "calibrating"


def test_face_auth_pin_gate_and_tool_blocking(tmp_path: Path) -> None:
    import numpy as np
    from jarvis.security import FaceAuthManager

    settings = make_settings(tmp_path)
    auth = FaceAuthManager(settings)
    # Before enrollment -> unlocked by default
    assert auth.is_enrolled is False
    assert auth.can_use_tool("run_shell") is True

    # Simulate enrolled owner embedding + PIN while locked
    np.save(str(auth.embedding_path), np.ones(128, dtype=np.float32) / np.sqrt(128.0))
    auth.set_pin("4242", owner_name="Asadbek")
    auth.lock()

    assert auth.is_enrolled is True
    assert auth.is_unlocked is False
    # Zero access for others: ALL tools blocked while locked!
    assert auth.can_use_tool("web_search") is False
    assert auth.can_use_tool("run_shell") is False
    assert auth.can_use_tool("email_send") is False

    # Wrong PIN stays locked; right PIN unlocks full autopilot
    assert auth.verify_pin("0000") is False
    assert auth.is_unlocked is False
    assert auth.verify_pin("4242") is True
    assert auth.is_unlocked is True
    assert auth.can_use_tool("run_shell") is True

    app = create_app(settings=settings)
    with TestClient(app) as client:
        # Locked by default on fresh app -> private endpoints & reset MUST return 403!
        assert client.get("/api/auth/status").json()["unlocked"] is False
        assert client.post("/api/chat", json={"message": "hi"}).status_code == 403
        assert client.get("/api/memory").status_code == 403
        assert client.get("/api/audit").status_code == 403
        assert client.delete("/api/auth/reset").status_code == 403

        # Unlock via valid PIN -> private endpoints open
        assert client.post("/api/auth/verify-pin", json={"pin": "4242"}).json()["matched"] is True
        assert client.get("/api/memory").status_code == 200

        # Opening a new HUD page (GET /) or sleeping (/api/sleep) MUST re-lock immediately!
        assert client.get("/").status_code == 200
        assert client.get("/api/auth/status").json()["unlocked"] is False
        assert client.get("/api/memory").status_code == 403

        assert client.post("/api/auth/verify-pin", json={"pin": "4242"}).json()["matched"] is True
        assert client.post("/api/sleep").status_code == 200
        assert client.get("/api/auth/status").json()["unlocked"] is False
        assert client.post("/api/wake").json()["ok"] is True


@pytest.mark.asyncio
async def test_shutdown_safety_guard_dangling_replay_and_skills(tmp_path: Path) -> None:
    from jarvis.core.skills import SkillManager
    from jarvis.tools.base import ToolRegistry
    from jarvis.tools.system_tools import detect_critical_command, register_system_tools

    # 1. Critical OS power/destructive command guard
    assert detect_critical_command("sudo shutdown -h now") is not None
    assert detect_critical_command("systemctl poweroff") is not None
    assert detect_critical_command("rm -rf /") is not None
    assert detect_critical_command("echo hello") is None

    settings = make_settings(tmp_path)
    reg = ToolRegistry()
    register_system_tools(reg, settings)
    blocked = await reg.execute("run_shell", {"command": "systemctl poweroff"})
    assert blocked.ok is False
    assert "SAFETY LOCK" in blocked.output

    # 2. Dangling unanswered user message (e.g. from OS reboot) is pruned before next turn
    mem = MemoryStore(settings.db_path)
    mem.add_message("s1", "user", "Shut down the computer.")
    pruned = mem.prune_dangling_user_messages("s1")
    assert pruned == 1
    assert mem.get_recent_messages("s1") == []

    # 3. SkillManager progressive disclosure
    skill_dir = settings.data_dir / "skills" / "pdf"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: pdf\ndescription: Extract text and tables from PDF lecture files.\n---\nUse pypdf cleanly.\n",
        encoding="utf-8",
    )
    sm = SkillManager(settings)
    assert len(sm.list_skills()) == 1
    block = sm.build_prompt_block("Please summarize my lecture PDF")
    assert "ACTIVE SKILL: pdf" in block
    assert "Use pypdf cleanly." in block


def test_personal_sound_calibration_and_template_matching(tmp_path: Path) -> None:
    import numpy as np
    from jarvis.audio import SoundProfileManager
    from jarvis.wake_daemon import SAMPLE_RATE

    settings = make_settings(tmp_path)
    sp = SoundProfileManager(settings)
    assert sp.status()["calibrated"] is False

    # 1. Room baseline (quiet noise)
    rng = np.random.default_rng(42)
    quiet = (rng.normal(0, 0.005, SAMPLE_RATE * 2)).astype(np.float32)
    assert sp.enroll_noise(quiet)["ok"] is True

    # 2. Synthetic finger snaps (3 crisp 4800 Hz high-frequency impulses)
    t_snap = np.arange(SAMPLE_RATE * 3, dtype=np.float32) / SAMPLE_RATE
    snap_clip = np.zeros_like(t_snap)
    for pos_s in (0.5, 1.3, 2.1):
        i0 = int(pos_s * SAMPLE_RATE)
        n = 160
        env = np.exp(-np.linspace(0, 6, n)).astype(np.float32)
        snap_clip[i0 : i0 + n] = (0.45 * env * np.sin(2 * np.pi * 4800 * t_snap[:n])).astype(np.float32)

    res_snap = sp.enroll_gesture("snap", snap_clip)
    assert res_snap["ok"] is True
    assert res_snap["samples"] == 3
    assert sp.status()["snap"]["enrolled"] is True

    # 3. Negative noise sample (300 Hz low-frequency desk thump / voice)
    neg_clip = np.zeros_like(t_snap)
    for pos_s in (0.6, 1.6):
        i0 = int(pos_s * SAMPLE_RATE)
        n = 600
        neg_clip[i0 : i0 + n] = (0.5 * np.sin(2 * np.pi * 300 * t_snap[:n])).astype(np.float32)
    assert sp.enroll_negative(neg_clip)["ok"] is True

    # 4. Live test: softer 4800Hz snap matches, while 300Hz low thump is rejected!
    test_snap = snap_clip[int(0.45 * SAMPLE_RATE) : int(0.75 * SAMPLE_RATE)] * 0.75
    t_res = sp.test_clip(test_snap)
    assert t_res["snap_matched"] is True
    assert t_res["detected"] == "snap"

    test_neg = neg_clip[int(0.55 * SAMPLE_RATE) : int(0.85 * SAMPLE_RATE)]
    n_res = sp.test_clip(test_neg)
    assert n_res["snap_matched"] is False

    # 5. High-frequency broadband paper/plastic crinkle (multi-crackle 2.5-7.5 kHz friction)
    # Accumulates into negative prototypes without wiping previous negatives, and is rejected!
    prev_neg_count = sp.status()["negative"]["samples"]
    paper_enroll = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    for pos_s in (0.30, 0.34, 0.39, 0.43, 0.90, 0.95, 1.00):
        i0 = int(pos_s * SAMPLE_RATE)
        burst = rng.normal(0, 0.16, 420).astype(np.float32)
        # High-pass difference filter (simulates bright paper/plastic crinkle hiss)
        hp = np.diff(burst, prepend=0.0).astype(np.float32)
        paper_enroll[i0 : i0 + hp.size] += hp
    res_paper_neg = sp.enroll_negative(paper_enroll)
    assert res_paper_neg["ok"] is True
    assert res_paper_neg["samples"] >= prev_neg_count

    # Fresh unseen paper/plastic crinkle clip -> MUST be rejected (never detected as snap or clap!)
    paper_test = np.zeros(SAMPLE_RATE * 2, dtype=np.float32)
    for pos_s in (0.50, 0.54, 0.58, 0.63, 0.67):
        i0 = int(pos_s * SAMPLE_RATE)
        burst = rng.normal(0, 0.15, 420).astype(np.float32)
        hp = np.diff(burst, prepend=0.0).astype(np.float32)
        paper_test[i0 : i0 + hp.size] += hp
    p_res = sp.test_clip(paper_test)
    assert p_res["snap_matched"] is False
    assert p_res["clap_matched"] is False
    assert p_res["detected"] in ("rejected_noise", "none")

    # Meanwhile the real crisp 4800 Hz finger snap STILL matches cleanly!
    t_res_after = sp.test_clip(test_snap)
    assert t_res_after["snap_matched"] is True
    assert t_res_after["detected"] == "snap"

    # 6. Calibrated live FingerSnapDetector (with 90ms post-snap lookahead):
    #    - Clean crisp snap matches via 3-frame lookahead
    #    - Continuous high-frequency paper/plastic crinkle burst is rejected!
    from jarvis.wake_daemon import FingerSnapDetector, FRAME_SAMPLES

    cal_snap_det = FingerSnapDetector(sound_profile=sp)
    quiet_frame = np.zeros(FRAME_SAMPLES, dtype=np.float32)
    single_snap_stream = np.concatenate([
        np.zeros(FRAME_SAMPLES * 4, dtype=np.float32),
        test_snap,
        np.zeros(FRAME_SAMPLES * 6, dtype=np.float32),
    ])
    triggered_snap = False
    for idx_f, start in enumerate(range(0, len(single_snap_stream) - FRAME_SAMPLES + 1, FRAME_SAMPLES)):
        if cal_snap_det.process_frame(single_snap_stream[start : start + FRAME_SAMPLES], (idx_f + 1) * 30.0):
            triggered_snap = True
    assert triggered_snap is True

    cal_paper_det = FingerSnapDetector(sound_profile=sp)
    triggered_paper = False
    for idx_f, start in enumerate(range(0, len(paper_test) - FRAME_SAMPLES + 1, FRAME_SAMPLES)):
        if cal_paper_det.process_frame(paper_test[start : start + FRAME_SAMPLES], (idx_f + 1) * 30.0):
            triggered_paper = True
    assert cal_paper_det.process_frame(quiet_frame, 5000.0) is False
    assert triggered_paper is False

    # Duller lower-centroid knuckle crack (~2.0 kHz softer transient pop) -> MUST be rejected!
    knuckle = np.zeros(FRAME_SAMPLES * 10, dtype=np.float32)
    kn_n = 160
    kn_env = np.exp(-np.linspace(0, 5, kn_n)).astype(np.float32)
    kn_t = np.arange(kn_n, dtype=np.float32) / SAMPLE_RATE
    knuckle[FRAME_SAMPLES * 4 : FRAME_SAMPLES * 4 + kn_n] = (
        0.19 * kn_env * np.sin(2 * np.pi * 2100 * kn_t)
    ).astype(np.float32)
    cal_knuckle_det = FingerSnapDetector(sound_profile=sp)
    triggered_knuckle = False
    for idx_f, start in enumerate(range(0, len(knuckle) - FRAME_SAMPLES + 1, FRAME_SAMPLES)):
        if cal_knuckle_det.process_frame(knuckle[start : start + FRAME_SAMPLES], (idx_f + 1) * 30.0):
            triggered_knuckle = True
    assert triggered_knuckle is False

    # Calibrated DoubleClapDetector with high 400ms-window min_crest (e.g. 8.0), short max_dur_ms (49ms),
    # and slow gap_min_ms (353ms) MUST still detect natural 240ms double-claps reliably!
    from jarvis.wake_daemon import DoubleClapDetector

    clap_clip = np.zeros(SAMPLE_RATE * 3, dtype=np.float32)
    for pos_s in (0.5, 1.3, 2.1):
        i0 = int(pos_s * SAMPLE_RATE)
        n = 360
        env = np.exp(-np.linspace(0, 4.5, n)).astype(np.float32)
        clap_clip[i0 : i0 + n] = (0.55 * env * np.sin(2 * np.pi * 2400 * t_snap[:n])).astype(np.float32)
    assert sp.enroll_gesture("clap", clap_clip)["ok"] is True
    # Force the exact strict enrollment numbers seen on real hardware
    sp._data["clap"]["min_crest"] = 8.0
    sp._data["clap"]["min_peak"] = 0.34
    sp._data["clap"]["max_dur_ms"] = 49.0
    sp._data["clap"]["gap_min_ms"] = 360.0

    clap_det = DoubleClapDetector(sound_profile=sp)
    dc_stream = np.zeros(FRAME_SAMPLES * 30, dtype=np.float32)
    # Two natural claps 240ms apart (8 frames * 30ms) with realistic ~0.26 peak & 2-frame decay
    for frame_idx in (5, 13):
        i0 = frame_idx * FRAME_SAMPLES
        n = 600
        env = np.exp(-np.linspace(0, 3.8, n)).astype(np.float32)
        dc_stream[i0 : i0 + n] = (0.28 * env * np.sin(2 * np.pi * 2400 * t_snap[:n])).astype(np.float32)

    events_dc = []
    for idx_f, start in enumerate(range(0, len(dc_stream) - FRAME_SAMPLES + 1, FRAME_SAMPLES)):
        ev = clap_det.process_frame(dc_stream[start : start + FRAME_SAMPLES], (idx_f + 1) * 30.0)
        if ev:
            events_dc.append(ev)
    assert "double_clap" in events_dc

    # 7. Shared sound_calibrating.until lock + multi-port wake_daemon detection
    from jarvis.wake_daemon import _find_running_jarvis, _is_backend_calibrating

    settings.port = 19865  # Isolate unit test from any live local JARVIS service on 8765..8774
    app = create_app(settings=settings)
    with TestClient(app) as client:
        assert _is_backend_calibrating(settings) is False
        r_cal = client.post("/api/sound/calibrating?seconds=60")
        assert r_cal.status_code == 200
        assert (settings.data_dir / "sound_calibrating.until").exists()
        # Even from a separate process (no HTTP call to that TestClient), lock file blocks sleep/dismiss!
        assert _is_backend_calibrating(settings) is True
        assert client.post("/api/sleep").json().get("suppressed") == "calibrating"
        assert client.post("/api/hud/dismiss").json().get("suppressed") == "calibrating"
        assert client.post("/api/wake").json().get("suppressed") == "calibrating"
        # Reset lock -> returns False
        assert client.post("/api/sound/calibrating?seconds=0").status_code == 200
        assert _is_backend_calibrating(settings) is False

    # Unrelated server on port N vs JARVIS calibrating on N+1 -> _is_backend_calibrating still detects N+1!
    class MockResp:
        def __init__(self, code: int, body: dict[str, Any]) -> None:
            self.status_code = code
            self._body = body

        def json(self) -> dict[str, Any]:
            return self._body

    def fake_get(url: str, timeout: float = 0.4) -> MockResp:
        if f":{settings.port}/" in url:
            return MockResp(200, {"status": "ok"})  # unrelated non-JARVIS service
        if f":{settings.port + 1}/" in url:
            return MockResp(200, {"status": "ok", "tools_count": 34, "sound_profile": {}, "sound_calibrating": False, "active_hud_clients": 0})
        if f":{settings.port + 2}/" in url:
            return MockResp(200, {"status": "ok", "tools_count": 34, "sound_profile": {}, "sound_calibrating": True, "active_hud_clients": 1})
        raise OSError("closed")

    import jarvis.wake_daemon as wd
    orig_get = wd.httpx.get
    wd.httpx.get = fake_get  # type: ignore[assignment]
    try:
        assert _is_backend_calibrating(settings) is True
        chosen_url, chosen_clients = _find_running_jarvis(settings)
        assert chosen_url == f"http://{settings.host}:{settings.port + 2}"
        assert chosen_clients == 1
    finally:
        wd.httpx.get = orig_get


def test_auto_brain_zero_latency_routing_and_subscription_priority(tmp_path: Path) -> None:
    import time
    from jarvis.llm.brain_router import SubscriptionBrainManager

    settings = make_settings(tmp_path)
    bm = SubscriptionBrainManager(settings)

    t0 = time.perf_counter()
    d_greet = bm.route_task("Hey Jarvis")
    d_stock = bm.route_task("Check NVIDIA stock price right now")
    d_vision = bm.route_task("Analyze my screen and tell me what error is shown")
    d_deep = bm.route_task("Think deeply and prove the optimal time complexity of dynamic programming on trees")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 20.0  # Pure local <0.1ms per classification
    assert d_greet.tier == "reflex" and d_greet.speed_mode == "instant"
    assert d_stock.tier == "action" and d_stock.provider == "openrouter"
    assert d_vision.tier == "vision"
    assert d_deep.tier == "deep" and d_deep.speed_mode == "balanced"

    # Simulate connected Claude & Gemini subscriptions and verify priority & explicit override
    orig_status = bm.status

    def fake_status() -> dict[str, Any]:
        st = orig_status()
        st["providers"]["claude"]["connected"] = True
        st["providers"]["gemini"]["connected"] = True
        st["connected_subscriptions"] = ["claude", "gemini"]
        return st

    bm.status = fake_status  # type: ignore[method-assign]
    d_auto_deep = bm.route_task("Think deeply about distributed consensus architecture tradeoffs")
    assert d_auto_deep.use_subscription_cli is True
    assert d_auto_deep.provider == "claude"

    d_explicit_gemini = bm.route_task("Ask Gemini to design a scalable study roadmap")
    assert d_explicit_gemini.use_subscription_cli is True
    assert d_explicit_gemini.provider == "gemini"


@pytest.mark.asyncio
async def test_deep_gemini_routing_web_prefetch_and_provider_labels(tmp_path: Path) -> None:
    from jarvis.llm.brain_router import SubscriptionBrainManager
    from jarvis.llm.openrouter_pool import parse_provider_and_model

    # 1. Structured provider + short model names
    assert parse_provider_and_model("openai/gpt-4.1-mini") == ("OpenAI", "gpt-4.1-mini")
    assert parse_provider_and_model("google/gemma-4-31b-it:free") == ("Google", "gemma-4-31b-it")
    assert parse_provider_and_model("subscription/gemini") == ("Google (Sub)", "Gemini Pro")

    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    pool.models = [
        FreeModelInfo(
            id="google/gemma-4-31b-it:free",
            name="Gemma 4 31B",
            supports_tools=True,
            is_free=True,
            quality_score=95.0,
        )
    ]
    from jarvis.llm.openrouter_pool import route_for_model

    assert route_for_model("subscription/gemini") == ("Gemini Pro", "subscription")
    assert route_for_model("google/gemma-4-31b-it:free") == ("OpenRouter", "openrouter")
    assert route_for_model("groq/llama-3.3-70b-versatile") == ("Groq", "direct")
    assert route_for_model("ollama/llama3") == ("Local", "local")
    status = pool.get_pool_status()
    assert status["models"][0]["route"] == "OpenRouter"
    assert status["models"][0]["provider"] == "Google"
    assert status["models"][0]["short_name"] == "gemma-4-31b-it"
    assert status["models"][0]["tier"] == "free"

    # 2. Routing with Gemini connected & preferred
    bm = SubscriptionBrainManager(settings)
    bm.set_preferences(brain_mode="deep", preferred_deep_provider="gemini")
    orig_status = bm.status

    def fake_gemini_status() -> dict[str, Any]:
        st = orig_status()
        st["providers"]["gemini"]["connected"] = True
        st["connected_subscriptions"] = ["gemini"]
        return st

    bm.status = fake_gemini_status  # type: ignore[method-assign]

    # Deep mode routes even greetings to Gemini (not hijacked by _SMALLTALK_RE)
    d_hi_deep = bm.route_task("hello", override_mode="deep")
    assert d_hi_deep.use_subscription_cli is True
    assert d_hi_deep.provider == "gemini"
    assert d_hi_deep.needs_web_prefetch is False

    # Hybrid research + strategy routes to Gemini with web pre-fetch in both Deep and Auto modes
    hybrid_q = "Go through online marketing strategies and find out the best models to trade right now in tech stocks"
    for mode in ("deep", "auto"):
        d_hyb = bm.route_task(hybrid_q, override_mode=mode)
        assert d_hyb.use_subscription_cli is True
        assert d_hyb.provider == "gemini"
        assert d_hyb.needs_web_prefetch is True

    # Auto mode routes everyday analytical/comparison prompts to Gemini while keeping quick/local turns right
    d_analyze = bm.route_task("Explain how virtual memory paging works and compare tradeoffs", override_mode="auto")
    assert d_analyze.use_subscription_cli is True
    assert d_analyze.provider == "gemini"

    d_greet_auto = bm.route_task("Hey Jarvis", override_mode="auto")
    assert d_greet_auto.tier == "reflex" and d_greet_auto.provider == "openrouter"

    d_stock_auto = bm.route_task("Check NVIDIA stock price right now", override_mode="auto")
    assert d_stock_auto.tier == "action" and d_stock_auto.provider == "openrouter"

    d_mcq_auto = bm.route_task("Generate 5 MCQs on TCP", override_mode="auto")
    assert d_mcq_auto.tier == "action" and d_mcq_auto.provider == "openrouter"

    # 3. Pinned subscription/gemini invokes ask_subscription_cli and emits deep_brain step events
    registry, _, _ = build_default_registry(settings, pool)
    memory = MemoryStore(settings.db_path)
    agent = JarvisAgent(
        settings=settings,
        llm_pool=pool,
        registry=registry,
        memory=memory,
        brain_manager=bm,
    )
    bm.ask_subscription_cli = AsyncMock(  # type: ignore[method-assign]
        return_value=(True, "Gemini Pro online, sir.", "subscription/gemini")
    )
    events: list[dict[str, Any]] = []
    turn = await agent.run_turn(
        "Briefly explain CAP theorem",
        session_id="sub-pin-test",
        pinned_model="subscription/gemini",
        on_event=lambda ev: events.append(ev),
    )
    assert turn.model_used == "subscription/gemini"
    assert "Gemini Pro" in turn.reply
    bm.ask_subscription_cli.assert_awaited_once()
    assert any(e.get("type") == "tool_call" and e.get("tool") == "deep_brain" for e in events)
    assert any(e.get("type") == "tool_result" and e.get("tool") == "deep_brain" and e.get("ok") is True for e in events)


@pytest.mark.asyncio
async def test_workspace_context_and_agy_stream_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    import json
    from jarvis.llm import brain_router

    # 1. Verify build_local_workspace_context discovers git repos under fake HOME/Projects
    fake_home = tmp_path / "home"
    repo_dir = fake_home / "Projects" / "personal" / "jobagent-studio"
    (repo_dir / ".git").mkdir(parents=True)
    monkeypatch.setattr(Path, "home", lambda: fake_home)
    ctx = brain_router.build_local_workspace_context()
    assert str(repo_dir) in ctx

    # 2. Verify ask_subscription_cli("gemini", ...) parses stream-json tool & token events
    settings = make_settings(tmp_path)
    bm = brain_router.SubscriptionBrainManager(settings)
    bm._provider_status = lambda p: {  # type: ignore[method-assign]
        "id": "gemini",
        "name": "Google Gemini Pro (Antigravity CLI)",
        "binary": "agy",
        "binary_path": "/usr/bin/fake-agy",
        "installed": True,
        "connected": True,
        "login_command": "agy login",
    }

    ndjson_lines = [
        json.dumps({"event": "init", "conversation_id": "conv-1"}) + "\n",
        json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "ACTIVE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "git log -n 3"}},
            },
        }) + "\n",
        json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 2,
                "state": "DONE",
                "step_type": "tool",
                "tool_name": "run_command",
                "tool_info": {"name": "run_command", "parameters": {"CommandLine": "git log -n 3"}, "output": "abc1234 fix"},
            },
        }) + "\n",
        json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "text_delta": "JobAgent ",
            },
        }) + "\n",
        json.dumps({
            "event": "step_update",
            "step_update": {
                "step_index": 3,
                "state": "ACTIVE",
                "step_type": "agent_response",
                "text_delta": "is healthy.",
            },
        }) + "\n",
        json.dumps({
            "event": "result",
            "result": {"status": "SUCCESS", "response": "JobAgent is healthy."},
        }) + "\n",
    ]

    class FakeStdout:
        def __init__(self, items: list[bytes]) -> None:
            self._items = list(items)

        async def readline(self) -> bytes:
            return self._items.pop(0) if self._items else b""

    class FakeStderr:
        async def read(self) -> bytes:
            return b""

    class FakeProc:
        def __init__(self) -> None:
            self.stdout = FakeStdout([ln.encode("utf-8") for ln in ndjson_lines])
            self.stderr = FakeStderr()
            self.returncode = 0

        async def wait(self) -> int:
            return 0

        def kill(self) -> None:
            pass

    captured_cmd: list[str] = []

    async def fake_exec(*cmd: str, **kwargs: Any) -> FakeProc:
        captured_cmd.extend(cmd)
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)

    events: list[dict[str, Any]] = []
    ok, reply, label = await bm.ask_subscription_cli(
        "gemini",
        "Give me an update on jobagent-studio",
        on_event=lambda ev: events.append(ev),
    )
    assert ok is True
    assert reply == "JobAgent is healthy."
    assert label == "subscription/gemini"
    assert "--dangerously-skip-permissions" in captured_cmd
    assert "stream-json" in captured_cmd
    assert any(e["type"] == "tool_call" and e["tool"] == "run_command" for e in events)
    assert any(e["type"] == "tool_result" and e["tool"] == "run_command" and e["ok"] is True for e in events)
    assert "".join(e["delta"] for e in events if e["type"] == "token") == "JobAgent is healthy."


def test_sound_calibrate_and_test_endpoints(tmp_path: Path) -> None:
    import io
    import struct
    import wave

    buf = io.BytesIO()
    sr = 16000
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        samples = [struct.pack("<h", 120 if i % 17 == 0 else -120) for i in range(sr)]
        wf.writeframes(b"".join(samples))
    wav_bytes = buf.getvalue()

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r_cal = client.post(
            "/api/sound/calibrate?kind=noise",
            files={"audio": ("noise.wav", wav_bytes, "audio/wav")},
        )
        assert r_cal.status_code == 200, r_cal.text
        assert r_cal.json()["ok"] is True

        r_test = client.post(
            "/api/sound/test",
            files={"audio": ("test.wav", wav_bytes, "audio/wav")},
        )
        assert r_test.status_code == 200, r_test.text
        assert r_test.json()["ok"] is True


def test_english_only_stt_filter() -> None:
    from jarvis.server import filter_english_only

    assert filter_english_only("А боцо.") == ""
    assert filter_english_only("привет мир") == ""
    assert filter_english_only("你好") == ""
    assert filter_english_only("مرحبا") == ""
    assert filter_english_only("こんにちは") == ""
    assert filter_english_only("123 !?!") == ""
    assert filter_english_only("Hey Jarvis, check NVIDIA stock price today!") == "Hey Jarvis, check NVIDIA stock price today!"
    assert filter_english_only("Don\u2019t stop \u2014 keep going") == "Don't stop - keep going"


def test_email_status_and_browser_auth_endpoints(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        st0 = client.get("/api/email/status").json()
        assert st0["configured"] is False
        assert st0["imap_configured"] is False
        assert st0["browser_authenticated"] is False

        r_mark = client.post("/api/email/mark-browser-auth")
        assert r_mark.status_code == 200
        assert r_mark.json()["status"]["configured"] is True
        assert r_mark.json()["status"]["browser_authenticated"] is True


@pytest.mark.asyncio
async def test_gmail_oauth2_pkce_flow_and_tool_dispatch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import urllib.parse
    from jarvis.tools.gmail_oauth import GmailOAuthManager

    settings = make_settings(tmp_path)
    oauth = GmailOAuthManager(settings)
    assert oauth.status()["client_configured"] is False
    assert oauth.status()["connected"] is False

    fake_client_json = json.dumps({
        "installed": {
            "client_id": "1234567890-test.apps.googleusercontent.com",
            "client_secret": "GOCSPX-testsecret",
        }
    })
    st_cli = oauth.save_client_json(fake_client_json)
    assert st_cli["client_configured"] is True
    assert st_cli["connected"] is False

    auth_url = oauth.start_auth_flow("http://127.0.0.1:8766/api/email/oauth/callback")
    qs = urllib.parse.parse_qs(urllib.parse.urlparse(auth_url).query)
    assert qs["code_challenge_method"] == ["S256"]
    assert "gmail.readonly" in qs["scope"][0]
    assert "gmail.send" in qs["scope"][0]
    state = qs["state"][0]

    class FakeResp:
        def __init__(self, code: int, data: dict[str, Any]) -> None:
            self.status_code = code
            self._data = data
            self.text = json.dumps(data)

        def json(self) -> dict[str, Any]:
            return self._data

    async def fake_post(self, url: str, **kw: Any) -> FakeResp:
        if "oauth2.googleapis.com/token" in url:
            return FakeResp(200, {"access_token": "tok-abc", "refresh_token": "ref-xyz", "expires_in": 3600})
        return FakeResp(200, {"id": "sent-1"})

    async def fake_get(self, url: str, **kw: Any) -> FakeResp:
        if url.endswith("/profile"):
            return FakeResp(200, {"emailAddress": "alice@gmail.com"})
        if url.endswith("/messages"):
            return FakeResp(200, {"messages": [{"id": "m1"}]})
        return FakeResp(200, {
            "id": "m1",
            "snippet": "Exam moved to Monday",
            "payload": {
                "mimeType": "text/plain",
                "headers": [
                    {"name": "From", "value": "prof@uni.edu"},
                    {"name": "Subject", "value": "Schedule Update"},
                ],
                "body": {"data": "RXhhbSBtb3ZlZCB0byBNb25kYXk"},
            },
        })

    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)
    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)

    st_done = await oauth.complete_auth_flow(code="code-123", state=state)
    assert st_done["connected"] is True
    assert st_done["email_address"] == "alice@gmail.com"

    pool = OpenRouterFreePool(settings)
    registry, _, _ = build_default_registry(settings, pool, gmail_oauth=oauth)
    res_list = await registry.execute("email_list_recent", {"limit": 1, "unread_only": True})
    assert res_list.ok and "Schedule Update" in res_list.output and "Exam moved to Monday" in res_list.output
    res_send = await registry.execute("email_send", {"to": "bob@uni.edu", "subject": "Hi", "body": "Hello Bob"})
    assert res_send.ok and "Gmail API" in res_send.output


@pytest.mark.asyncio
async def test_gmail_personal_browser_app_code_validation_and_atom_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jarvis.server as srv
    from jarvis.tools.email_tools import register_email_tools
    from jarvis.tools.base import ToolRegistry

    opened_urls: list[str] = []
    monkeypatch.setattr(
        srv,
        "_open_url_in_personal_browser",
        lambda url, os_name: (opened_urls.append(url), "google-chrome")[1],
    )
    monkeypatch.setattr(srv, "_close_external_profile_browsers", lambda p: 0)

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        # 1. Personal browser helper opens allowlisted Google URLs and rejects arbitrary ones
        r1 = client.post("/api/email/open-normal-browser", json={"target": "apppasswords"})
        assert r1.status_code == 200 and r1.json()["ok"] is True
        r2 = client.post("/api/email/open-normal-browser", json={"target": "gcosc"})
        assert r2.status_code == 200 and r2.json()["ok"] is True
        assert opened_urls == [
            "https://myaccount.google.com/apppasswords",
            "https://g.co/sc",
        ]
        r_bad = client.post("/api/email/open-normal-browser", json={"target": "evil"})
        assert r_bad.status_code == 400

        # 2. Submitting a 10-char regular Gmail password returns clean human guidance (no raw b'[ALERT]')
        r_pw = client.post(
            "/api/email/configure",
            json={"email_address": "user@gmail.com", "email_password": "mypassword"},
        )
        assert r_pw.status_code == 400
        assert "10 characters" in r_pw.json()["detail"]
        assert "16-letter" in r_pw.json()["detail"]

    # 3. Authenticated Gmail Atom browser-session fallback in email_list_recent
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed version="0.3" xmlns="http://purl.org/atom/ns#">
      <title>Gmail - Inbox for user@gmail.com</title>
      <fullcount>2</fullcount>
      <entry>
        <title>Urgent Thesis Deadline</title>
        <summary>Please upload slides before Friday 5pm.</summary>
        <issued>2026-12-19T14:00:00Z</issued>
        <id>tag:gmail.google.com,2004:1999</id>
        <author><name>Dean Office</name><email>dean@uni.edu</email></author>
      </entry>
    </feed>"""

    class FakeAtomResp:
        status = 200
        url = "https://mail.google.com/mail/feed/atom"

        async def text(self) -> str:
            return atom_xml

    class FakeReqCtx:
        async def get(self, url: str, timeout: int = 15000) -> FakeAtomResp:
            return FakeAtomResp()

    class FakeCtx:
        request = FakeReqCtx()

    class FakePage:
        context = FakeCtx()

    class FakeBrowserMgr:
        async def ensure_page(self, visible: bool | None = None) -> FakePage:
            return FakePage()

    mem = MemoryStore(settings.db_path)
    mem.remember("email_browser_auth", "gmail")
    reg = ToolRegistry()
    register_email_tools(reg, settings, browser_manager=FakeBrowserMgr(), memory=mem)
    res = await reg.execute("email_list_recent", {"limit": 5, "unread_only": True})
    assert res.ok is True
    assert "Urgent Thesis Deadline" in res.output
    assert "dean@uni.edu" in res.output


def test_xdg_portal_wayland_screenshot_single_dbus_helper(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import subprocess
    import jarvis.tools.desktop_tools as dt

    # Compile-check the embedded Gio script so syntax regressions are caught even without triggering a desktop popup
    compile(dt._GIO_PORTAL_SCREENSHOT_SCRIPT, "<gio_portal_screenshot>", "exec")
    monkeypatch.setattr(dt, "_find_gi_python", lambda: "/usr/bin/python3")

    fake_portal_src = tmp_path / "portal_tmp.png"
    fake_portal_src.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    dest = tmp_path / "captured.png"

    class FakeProc:
        def __init__(self, rc: int, out: str) -> None:
            self.returncode = rc
            self.stdout = out

    # 1. User clicked Allow (or previously saved Allow default) -> code 0 + file:// URI copied & temp file cleaned up
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: FakeProc(0, f'{{"code": 0, "uri": "{fake_portal_src.as_uri()}", "done": true}}\n'),
    )
    out = dt._capture_via_xdg_portal(dest, timeout=5)
    assert out == dest and dest.exists()
    assert not fake_portal_src.exists()

    # 2. User clicked Deny -> raises clear PermissionError instructing how to switch to Allow permanently
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *a, **kw: FakeProc(0, '{"code": 1, "uri": "", "done": true}\n'),
    )
    with pytest.raises(PermissionError, match="Allow"):
        dt._capture_via_xdg_portal(dest, timeout=5)


@pytest.mark.asyncio
async def test_telegram_and_portal_auto_connect_flows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import jarvis.server as srv
    import jarvis.tools.telegram_tools as tgt
    from jarvis.tools.base import ToolRegistry

    qr_launches: list[str] = []

    async def fake_launch_qr(settings: Any, browser_manager: Any = None) -> dict[str, Any]:
        qr_launches.append("qr_opened")
        return {"ok": True, "method": "fake", "url": tgt.TELEGRAM_WEB_URL}

    monkeypatch.setattr(tgt, "launch_telegram_qr_window", fake_launch_qr)
    monkeypatch.setattr(srv, "_close_external_profile_browsers", lambda p: 0)

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    with TestClient(app) as client:
        st0 = client.get("/api/telegram/status").json()
        assert st0["configured"] is False
        r_open = client.post("/api/telegram/open-auth")
        assert r_open.status_code == 200 and r_open.json()["ok"] is True
        r_mark = client.post("/api/telegram/mark-browser-auth")
        assert r_mark.status_code == 200 and r_mark.json()["status"]["configured"] is True
        assert r_mark.json()["status"]["mode"] == "web"

    # Unauthenticated Telegram Web tool call MUST auto-open QR window (ok=True, connect_service="telegram")
    class FakeUnauthPage:
        url = "https://web.telegram.org/a/"

        async def goto(self, *a: Any, **kw: Any) -> None:
            pass

        async def evaluate(self, script: str, *args: Any) -> Any:
            return "auth_wall"

    class FakeLoggedInPage:
        url = "https://web.telegram.org/a/"

        async def goto(self, *a: Any, **kw: Any) -> None:
            pass

        async def evaluate(self, script: str, *args: Any) -> Any:
            if "auth_wall" in script:
                return "logged_in"
            return [{"title": "CS Study Group", "unread": "3", "ts": "16:30", "preview": "Exam slides uploaded"}]

    class FakeTgBrowserMgr:
        def __init__(self, page: Any) -> None:
            self._p = page

        async def ensure_page(self, visible: bool | None = None) -> Any:
            return self._p

        async def close(self) -> None:
            pass

    mem = MemoryStore(settings.db_path)
    reg1 = ToolRegistry()
    tgt.register_telegram_tools(reg1, settings, browser_manager=FakeTgBrowserMgr(FakeUnauthPage()), memory=mem)
    res_unauth = await reg1.execute("telegram_read_messages", {})
    assert res_unauth.ok is True
    assert res_unauth.data == {"connect_service": "telegram", "auth_launched": True}
    assert len(qr_launches) >= 2

    reg2 = ToolRegistry()
    tgt.register_telegram_tools(reg2, settings, browser_manager=FakeTgBrowserMgr(FakeLoggedInPage()), memory=mem)
    res_ok = await reg2.execute("telegram_read_messages", {})
    assert res_ok.ok is True
    assert "CS Study Group (unread=3" in res_ok.output


def test_cli_usage_limit_parser_and_openrouter_recent_paid_calls(tmp_path: Path) -> None:
    from jarvis.llm.brain_router import SubscriptionBrainManager

    sample_agy = (
        "Gemini Models\tWeekly Limit Remaining\t99%\t2026-12-26T22:12:57Z\n"
        "Gemini Models\tFive Hour Limit Remaining\t96%\t2026-12-20T03:40:33Z\n"
        "Claude and GPT models\tWeekly Limit Remaining\t0%\t2026-12-23T14:03:45Z\n"
        "Claude and GPT models\tFive Hour Limit Remaining\tdisabled\n"
    )
    parsed = SubscriptionBrainManager.parse_agy_usage_text(sample_agy)
    assert parsed["five_hour_pct"] == 96
    assert parsed["weekly_pct"] == 99
    assert parsed["claude_gpt_weekly_pct"] == 0
    assert parsed["summary"] == "5h 96% • Wk 99%"

    # Paid OpenRouter calls are persisted and last 5 are exposed in get_pool_status + /api/telemetry
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    free_m = FreeModelInfo(id="google/gemma-4-26b:free", name="Gemma", is_free=True)
    paid_m1 = FreeModelInfo(id="openai/gpt-4.1-mini", name="GPT-4.1 Mini", is_free=False, prompt_price_per_m=0.4, completion_price_per_m=1.6)
    paid_m2 = FreeModelInfo(id="google/gemini-2.5-flash-lite", name="Flash Lite", is_free=False, prompt_price_per_m=0.1, completion_price_per_m=0.4)

    pool._record_usage_cost(free_m, {"prompt_tokens": 500, "completion_tokens": 100})
    assert pool.get_pool_status()["recent_paid_calls"] == []

    for idx in range(7):
        mdl = paid_m1 if idx % 2 == 0 else paid_m2
        pool._record_usage_cost(mdl, {"cost": 0.001 + idx * 0.0005, "prompt_tokens": 800, "completion_tokens": 200})

    # Reload from disk into a fresh pool instance -> confirms persistence + last-5 slice
    pool2 = OpenRouterFreePool(settings)
    last5 = pool2.get_pool_status()["recent_paid_calls"]
    assert len(last5) == 5
    assert last5[0]["cost_usd"] == pytest.approx(0.004)
    assert last5[0]["short_name"] == "gpt-4.1-mini"
    assert last5[0]["total_tokens"] == 1000

    app = create_app(settings=settings)
    with TestClient(app) as client:
        tel = client.get("/api/telemetry").json()
        assert len(tel["pool"]["recent_paid_calls"]) == 5
        assert "usage_synced_at" in tel["brains"]
        # Unconnected native Claude CLI must NOT show Antigravity's Claude/GPT pool quota
        if not tel["brains"]["providers"]["claude"]["connected"]:
            assert tel["brains"]["providers"]["claude"]["usage"] is None

        # Subscription model selection via /api/brains/config persists across reloads
        r_cfg = client.post(
            "/api/brains/config",
            json={"provider_models": {"gemini": "gemini-4-neon-xhigh"}},
        )
        assert r_cfg.status_code == 200
        g_prov = r_cfg.json()["providers"]["gemini"]
        assert g_prov["selected_model"] == "gemini-4-neon-xhigh"
        assert g_prov["selected_model_label"] == "Gemini Neon (XHigh)"

    bm_reload = SubscriptionBrainManager(settings)
    assert bm_reload.provider_models["gemini"] == "gemini-4-neon-xhigh"

    agy_models_raw = (
        "⠋ Fetching available models...\n"
        "gemini-4-neon-high            Gemini Neon (High)\n"
        "gemini-4-neon-xhigh           Gemini Neon (XHigh)\n"
    )
    parsed_m = SubscriptionBrainManager.parse_agy_models_text(agy_models_raw)
    assert parsed_m[0]["id"] == ""
    assert any(m["id"] == "gemini-4-neon-xhigh" and m["label"] == "Gemini Neon (XHigh)" for m in parsed_m)


@pytest.mark.asyncio
async def test_subscription_model_override_passes_flag_to_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import asyncio
    from jarvis.llm.brain_router import SubscriptionBrainManager

    settings = make_settings(tmp_path)
    bm = SubscriptionBrainManager(settings)
    captured_cmd: list[str] = []

    monkeypatch.setattr(
        bm,
        "_provider_status",
        lambda k: {
            "id": k,
            "name": "Google Gemini Pro (Antigravity CLI)",
            "binary": "agy",
            "binary_path": "/usr/bin/agy",
            "installed": True,
            "connected": True,
        },
    )

    class FakeStdout:
        def __init__(self) -> None:
            self._lines = [b'{"event":"result","result":{"response":"Verified response"}}\n', b""]

        async def readline(self) -> bytes:
            return self._lines.pop(0)

    class FakeStderr:
        async def read(self) -> bytes:
            return b""

    class FakeProc:
        returncode = 0
        stdout = FakeStdout()
        stderr = FakeStderr()

        async def wait(self) -> int:
            return 0

    async def fake_exec(*cmd: str, **kw: Any) -> FakeProc:
        captured_cmd.extend(cmd)
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    ok, reply, _ = await bm.ask_subscription_cli(
        "gemini", "Solve this proof", model_override="gemini-4-neon-xhigh"
    )
    assert ok is True and reply == "Verified response"
    assert "--model" in captured_cmd
    idx = captured_cmd.index("--model")
    assert captured_cmd[idx + 1] == "gemini-4-neon-xhigh"


@pytest.mark.asyncio
async def test_orca_brain_skills_tool_unlock_and_deep_brain_injection(tmp_path: Path) -> None:
    from jarvis.core.agent import _select_tool_categories
    from jarvis.core.skills import SkillManager
    from jarvis.llm.brain_router import SubscriptionBrainManager

    settings = make_settings(tmp_path)
    skill_dir = settings.data_dir / "skills" / "code-review-defect-first"
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: code-review-defect-first\ndescription: Defect-first P0-P3 review of diffs.\n---\n"
        "Inspect git diff and report only concrete P0-P3 regressions.\n",
        encoding="utf-8",
    )
    sm = SkillManager(settings)

    # 1. Skill-driven tool unlock adds files + system categories automatically
    cats = _select_tool_categories("Please do a defect-first pr audit", skill_manager=sm)
    assert cats is not None and "files" in cats and "system" in cats

    # 2. read_skill tool loads full untruncated SKILL.md body
    pool = OpenRouterFreePool(settings)
    registry, _, _ = build_default_registry(settings, pool)
    memory = MemoryStore(settings.db_path)
    memory.remember("preferred_editor", "Orca")
    bm = SubscriptionBrainManager(settings)
    orig_status = bm.status

    def fake_status() -> dict[str, Any]:
        st = orig_status()
        st["providers"]["gemini"]["connected"] = True
        st["connected_subscriptions"] = ["gemini"]
        return st

    bm.status = fake_status  # type: ignore[method-assign]
    agent = JarvisAgent(
        settings=settings,
        llm_pool=pool,
        registry=registry,
        memory=memory,
        skill_manager=sm,
        brain_manager=bm,
    )
    skill_res = await registry.execute("read_skill", {"name": "code-review-defect-first"})
    assert skill_res.ok is True
    assert "concrete P0-P3 regressions" in skill_res.output

    # 3. Deep Subscription Brain receives BOTH matched skills and saved user memory
    captured_ctx: list[str] = []

    async def fake_ask(provider: str, prompt: str, system_context: str = "", **kw: Any) -> tuple[bool, str, str]:
        captured_ctx.append(system_context)
        return True, "No findings.", f"subscription/{provider}"

    bm.ask_subscription_cli = fake_ask  # type: ignore[method-assign]
    turn = await agent.run_turn(
        "Please do a code review of my latest diff",
        session_id="deep-skill-test",
        brain_mode="deep",
    )
    assert turn.reply == "No findings."
    assert captured_ctx
    assert "ACTIVE SKILL: code-review-defect-first" in captured_ctx[0]
    assert "preferred_editor: Orca" in captured_ctx[0]


@pytest.mark.asyncio
async def test_effort_calibration_quota_routing_and_subscription_failover(tmp_path: Path) -> None:
    from jarvis.llm.brain_router import SubscriptionBrainManager, classify_effort

    # 1. Effort calibration
    assert classify_effort("Hi", "reflex") == "low"
    assert classify_effort("Compare REST vs GraphQL tradeoffs", "deep") == "medium"
    assert classify_effort("Think deeply and write a formal proof for Dijkstra", "deep") == "high"

    # 2. Quota-aware candidate selection + task-strength routing
    settings = make_settings(tmp_path)
    bm = SubscriptionBrainManager(settings)
    orig_status = bm.status

    def fake_multi_status() -> dict[str, Any]:
        st = orig_status()
        for p in ("claude", "codex", "gemini"):
            st["providers"][p]["connected"] = True
        st["connected_subscriptions"] = ["claude", "codex", "gemini"]
        return st

    bm.status = fake_multi_status  # type: ignore[method-assign]

    # Codex leads for algorithm/proof prompts in auto mode; Gemini leads for long-context research
    assert bm.pick_subscription_provider("Write a formal proof of dynamic programming complexity") == "codex"
    assert bm.pick_subscription_provider("Summarize all research across these long context docs") == "gemini"

    # Quota-exhausted Claude automatically yields to healthy fallback subscription
    bm._usage_limits["claude"] = {"five_hour_pct": 0, "weekly_pct": 40}
    cands = bm.pick_subscription_candidates("Design a clean web architecture")
    assert cands[0] != "claude" and cands[-1] == "claude"

    # 3. Subscription-to-subscription failover when primary CLI fails
    bm._usage_limits.clear()
    pool = OpenRouterFreePool(settings)
    registry, _, _ = build_default_registry(settings, pool)
    memory = MemoryStore(settings.db_path)
    agent = JarvisAgent(
        settings=settings,
        llm_pool=pool,
        registry=registry,
        memory=memory,
        brain_manager=bm,
    )
    tried: list[str] = []

    async def fake_failover(provider: str, prompt: str, **kw: Any) -> tuple[bool, str, str]:
        tried.append(provider)
        if len(tried) == 1:
            return False, "Quota exceeded on primary", provider
        return True, f"Recovered cleanly on {provider}", f"subscription/{provider}"

    bm.ask_subscription_cli = fake_failover  # type: ignore[method-assign]
    turn = await agent.run_turn(
        "Think deeply about distributed system architecture tradeoffs",
        session_id="sub-failover-test",
        brain_mode="deep",
    )
    assert len(tried) == 2
    assert turn.model_used == f"subscription/{tried[1]}"
    assert "Recovered cleanly" in turn.reply


@pytest.mark.asyncio
async def test_surgical_file_tools_and_parallel_tool_execution(tmp_path: Path) -> None:
    import asyncio
    from jarvis.llm.openrouter_pool import LLMResponse, ToolCallRequest
    from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec
    from jarvis.tools.file_tools import register_file_tools

    # 1. Line-ranged read_file + surgical atomic edit_file
    reg = ToolRegistry()
    register_file_tools(reg)
    f = tmp_path / "sample.py"
    f.write_text("line1 = 1\nline2 = 2\nline3 = 3\nline4 = 4\n", encoding="utf-8")

    r_slice = await reg.execute("read_file", {"path": str(f), "start_line": 2, "end_line": 3})
    assert r_slice.ok is True
    assert "Showing lines 2-3 of 4" in r_slice.output
    assert "2: line2 = 2" in r_slice.output and "line4" not in r_slice.output

    # Atomic failure leaves file untouched
    r_fail = await reg.execute(
        "edit_file",
        {
            "path": str(f),
            "edits": [
                {"target": "line1 = 1", "replacement": "line1 = 10"},
                {"target": "nonexistent", "replacement": "x"},
            ],
        },
    )
    assert r_fail.ok is False
    assert "line1 = 1" in f.read_text(encoding="utf-8")

    # Atomic multi-edit succeeds cleanly
    r_ok = await reg.execute(
        "edit_file",
        {
            "path": str(f),
            "edits": [
                {"target": "line1 = 1", "replacement": "line1 = 10"},
                {"target": "line4 = 4", "replacement": "line4 = 40"},
            ],
        },
    )
    assert r_ok.ok is True
    final_txt = f.read_text(encoding="utf-8")
    assert "line1 = 10" in final_txt and "line4 = 40" in final_txt

    # 2. Parallel low-risk tool execution inside JarvisAgent
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    memory = MemoryStore(settings.db_path)
    in_flight = 0
    max_in_flight = 0

    async def slow_read(tag: str) -> ToolResult:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        await asyncio.sleep(0.05)
        in_flight -= 1
        return ToolResult(ok=True, output=f"ok:{tag}")

    reg.register(
        ToolSpec(
            name="slow_read",
            description="Async read-only probe",
            parameters={"type": "object", "properties": {"tag": {"type": "string"}}},
            handler=slow_read,
            category="memory",
            risk_level="low",
        )
    )
    agent = JarvisAgent(settings=settings, llm_pool=pool, registry=reg, memory=memory, allow_subagents=False)
    calls = 0

    async def fake_completion(*args: Any, **kwargs: Any) -> LLMResponse:
        nonlocal calls
        calls += 1
        if calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(id="c1", name="slow_read", arguments={"tag": "a"}),
                    ToolCallRequest(id="c2", name="slow_read", arguments={"tag": "b"}),
                ],
                model_used="test/model",
                mode="native_tools",
                latency_ms=1.0,
            )
        return LLMResponse(content="Both read.", tool_calls=[], model_used="test/model", mode="chat", latency_ms=1.0)

    pool.chat_completion = fake_completion  # type: ignore[method-assign]
    events: list[dict[str, Any]] = []
    res = await agent.run_turn("Read both items", session_id="par-test", on_event=lambda e: events.append(e))
    assert res.reply == "Both read."
    assert max_in_flight == 2
    assert any(e.get("type") == "tool_call" and e.get("parallel") is True for e in events)


@pytest.mark.asyncio
async def test_subagents_inline_visuals_scheduler_and_orca_routing(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from jarvis.core.scheduler import AutomationScheduler, next_cron_timestamp, register_scheduler_tools
    from jarvis.llm.brain_router import SubscriptionBrainManager
    from jarvis.llm.openrouter_pool import LLMResponse
    from jarvis.server import create_app

    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    registry, _, _ = build_default_registry(settings, pool)
    memory = MemoryStore(settings.db_path)

    # 1. Inline HTML visual creation (Orca-style)
    vis_res = await registry.execute(
        "create_inline_visual",
        {"title": "Latency Chart", "html": "<div><h3>Latency</h3><svg width='100' height='20'></svg></div>"},
    )
    assert vis_res.ok is True
    assert "::jarvis-visual{" in vis_res.output
    assert vis_res.data["kind"] == "visual"
    assert Path(vis_res.data["path"]).exists()
    assert "jarvis-visual-resize" in Path(vis_res.data["path"]).read_text(encoding="utf-8")

    # 2. Parallel subagents delegation
    agent = JarvisAgent(settings=settings, llm_pool=pool, registry=registry, memory=memory)

    async def fake_sub_llm(*args: Any, **kwargs: Any) -> LLMResponse:
        msgs = kwargs.get("messages") or []
        last_user = next((m["content"] for m in reversed(msgs) if m.get("role") == "user"), "")
        return LLMResponse(
            content=f"Completed: {last_user[:40]}",
            tool_calls=[],
            model_used="test/fast",
            mode="chat",
            latency_ms=1.0,
        )

    pool.chat_completion = fake_sub_llm  # type: ignore[method-assign]
    par_res = await registry.execute(
        "run_parallel_subagents",
        {
            "tasks": [
                {"role": "API Scout", "task": "Inspect endpoints", "mode": "research"},
                {"role": "Test Scout", "task": "Inspect pytest suite", "mode": "research"},
            ]
        },
    )
    assert par_res.ok is True
    assert par_res.data["count"] == 2
    assert "API Scout" in par_res.output and "Test Scout" in par_res.output

    # 3. Persistent 5-field cron & timer scheduler
    nxt = next_cron_timestamp("0 9 * * *")
    assert nxt > 0
    fired: list[dict[str, Any]] = []

    async def fake_runner(jid: str, prompt: str) -> dict[str, Any]:
        return {"ok": True, "reply": f"Ran {prompt}", "model": "test/model"}

    sched = AutomationScheduler(settings, runner=fake_runner, on_notify=lambda ev: fired.append(ev))
    register_scheduler_tools(registry, sched)
    add_res = await registry.execute(
        "schedule_automation",
        {"name": "Daily Summary", "prompt": "Summarize git status", "cron_expression": "0 9 * * *"},
    )
    assert add_res.ok is True
    jid = add_res.data["id"]
    run_res = await registry.execute("run_automation_now", {"job_id": jid})
    assert run_res.ok is True
    assert fired and fired[0]["type"] == "schedule_fired" and fired[0]["job_id"] == jid
    cancel_res = await registry.execute("cancel_automation", {"job_id": jid})
    assert cancel_res.ok is True

    # 4. Orca-style primary routing sends coding/git tasks to connected subscription while keeping schedules/visuals/stocks in Action
    bm = SubscriptionBrainManager(settings)
    orig_status = bm.status

    def fake_gemini_conn() -> dict[str, Any]:
        st = orig_status()
        st["providers"]["gemini"]["connected"] = True
        st["connected_subscriptions"] = ["gemini"]
        return st

    bm.status = fake_gemini_conn  # type: ignore[method-assign]
    d_code = bm.route_task("Fix the bug in auth.py", override_mode="auto")
    assert d_code.use_subscription_cli is True and d_code.provider == "gemini"
    d_sched = bm.route_task("Schedule a daily summary every morning at 9am", override_mode="auto")
    assert d_sched.tier == "action" and d_sched.use_subscription_cli is False
    d_vis = bm.route_task("Create a chart comparing CPU usage", override_mode="auto")
    assert d_vis.tier == "action" and d_vis.use_subscription_cli is False

    # 5. Server /api/schedules REST endpoints work end-to-end
    app = create_app(settings=settings)
    with TestClient(app) as client:
        r_create = client.post(
            "/api/schedules",
            json={"name": "Ping", "prompt": "Say ok", "interval_minutes": 30},
        )
        assert r_create.status_code == 200 and r_create.json()["ok"] is True
        sid = r_create.json()["job"]["id"]
        assert any(j["id"] == sid for j in client.get("/api/schedules").json())
        assert client.delete(f"/api/schedules/{sid}").json()["ok"] is True


@pytest.mark.asyncio
async def test_deep_brain_authenticated_tool_bridge_endpoint_and_shim(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from jarvis.server import create_app

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    rt = app.state.runtime
    rt.memory.remember("university_portal_url", "https://didattica.polito.it/pls/static/studente/#/")

    # 1. Bridge shim and 0600 auth file are created automatically
    shim = settings.data_dir / "bin" / "jarvis-tool"
    auth_file = settings.data_dir / ".bridge_auth.json"
    assert shim.exists()
    assert auth_file.exists()

    # 2. /api/internal/tool rejects missing/wrong tokens and executes valid tool calls
    with TestClient(app) as client:
        bad = client.post("/api/internal/tool", json={"tool": "recall_facts", "arguments": {}})
        assert bad.status_code == 403

        good = client.post(
            "/api/internal/tool",
            headers={"X-Jarvis-Bridge-Token": rt.bridge_token},
            json={"tool": "recall_facts", "arguments": {}},
        )
        assert good.status_code == 200
        payload = good.json()
        assert payload["ok"] is True
        assert "didattica.polito.it" in payload["output"]

    # 3. Deep Brain prompt injects bridge instructions + exact saved portal URL
    captured_ctx: list[str] = []
    orig_status = rt.brain_manager.status

    def fake_gemini() -> dict[str, Any]:
        st = orig_status()
        st["providers"]["gemini"]["connected"] = True
        st["connected_subscriptions"] = ["gemini"]
        return st

    rt.brain_manager.status = fake_gemini  # type: ignore[method-assign]

    async def fake_ask(provider: str, prompt: str, system_context: str = "", **kw: Any) -> tuple[bool, str, str]:
        captured_ctx.append(system_context)
        return True, "Checked Portale della Didattica.", f"subscription/{provider}"

    rt.brain_manager.ask_subscription_cli = fake_ask  # type: ignore[method-assign]
    turn = await rt.agent.run_turn("ok tell me when i do have exams?", session_id="exam-bridge-test", brain_mode="auto")
    assert turn.reply == "Checked Portale della Didattica."
    assert captured_ctx
    assert "LIVE AUTHENTICATED JARVIS TOOL BRIDGE" in captured_ctx[0]
    assert "didattica.polito.it" in captured_ctx[0]
    assert "jarvis-tool browser_open" in captured_ctx[0]


def test_persistent_chat_sessions_titles_timing_and_endpoints(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from jarvis.server import create_app

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    rt = app.state.runtime

    with TestClient(app) as client:
        # 1. Create a new session
        r_new = client.post("/api/sessions", json={"title": "New Session"})
        assert r_new.status_code == 200 and r_new.json()["ok"] is True
        sid = r_new.json()["session"]["session_id"]

        # 2. First user message auto-titles the session cleanly (stripping "ok "/"hey jarvis ")
        rt.memory.add_message(sid, "user", "ok tell me when i do have exams?")
        rt.memory.add_message(sid, "assistant", "Your next exam is on Jan 22.", model_used="subscription/gemini")

        # Internal subagent/schedule sessions must be hidden from user session list
        rt.memory.add_message("subagent-abc123", "user", "Internal scout")
        rt.memory.add_message("schedule:job-1", "user", "Cron run")

        sessions = client.get("/api/sessions").json()
        assert len(sessions) == 1
        s0 = sessions[0]
        assert s0["session_id"] == sid
        assert s0["title"] == "Tell me when i do have exams?"
        assert s0["message_count"] == 2
        assert s0["last_active"] > 0
        assert s0["last_model"] == "subscription/gemini"

        # 3. Fetch full message history for resuming the session
        hist = client.get(f"/api/sessions/{sid}/messages").json()
        assert len(hist["messages"]) == 2
        assert hist["messages"][0]["role"] == "user"
        assert hist["messages"][1]["role"] == "assistant"
        assert hist["messages"][0]["created_at"] > 0

        # 4. Rename session
        r_ren = client.patch(f"/api/sessions/{sid}", json={"title": "Polito Exam Schedule"})
        assert r_ren.status_code == 200 and r_ren.json()["session"]["title"] == "Polito Exam Schedule"

        # 5. Delete session
        r_del = client.delete(f"/api/sessions/{sid}")
        assert r_del.status_code == 200 and r_del.json()["ok"] is True
        assert client.get("/api/sessions").json() == []


def test_yamnet_hybrid_audio_verifier_and_live_onnx(tmp_path: Path) -> None:
    import numpy as np
    from jarvis.audio.yamnet_classifier import YamnetAudioClassifier

    # 1. Verify hybrid decision fusion rules across real-world failure modes
    settings = make_settings(tmp_path)
    clf = YamnetAudioClassifier(settings, auto_download=False)
    assert clf.available is False  # tmp_path has no downloaded model -> graceful fallback
    fb = clf.verify_gesture("clap", np.zeros(16000, dtype=np.float32), personal_matched=True, personal_sim=0.8)
    assert fb.accepted is True and fb.reason == "fallback_personal"

    # Inject controlled YAMNet outputs to test hybrid fusion logic deterministically
    def _mock_classify(clap_p: float = 0.0, snap_p: float = 0.0, hands_p: float = 0.0, speech_p: float = 0.0, noise_p: float = 0.0):
        return lambda _audio: {
            "ok": True,
            "scores": None,
            "top_classes": [("Test", max(clap_p, snap_p, speech_p, noise_p))],
            "clap_prob": clap_p,
            "snap_prob": snap_p,
            "hands_prob": hands_p,
            "speech_prob": speech_p,
            "noise_prob": noise_p,
            "silence_prob": 0.1,
        }

    # Knuckle crack (high Crack/Click noise_prob, tiny snap_prob) -> REJECTED even if personal DSP hesitated
    clf.classify = _mock_classify(snap_p=0.02, noise_p=0.52)  # type: ignore[method-assign]
    dec_knuckle = clf.verify_gesture("snap", np.zeros(16000, dtype=np.float32), personal_matched=True, personal_sim=0.88)
    assert dec_knuckle.accepted is False and dec_knuckle.reason == "yamnet_crack_or_noise"

    # Speech near mic -> REJECTED for both clap and snap
    clf.classify = _mock_classify(speech_p=0.78, clap_p=0.03)  # type: ignore[method-assign]
    assert clf.verify_gesture("clap", np.zeros(16000, dtype=np.float32), personal_matched=True, personal_sim=0.8).accepted is False

    # Strong YAMNet Clapping rescues distant/off-axis clap even if personal profile rejected
    clf.classify = _mock_classify(clap_p=0.52, hands_p=0.40)  # type: ignore[method-assign]
    dec_clap = clf.verify_gesture("clap", np.zeros(16000, dtype=np.float32), personal_matched=False, personal_sim=0.4)
    assert dec_clap.accepted is True and dec_clap.reason == "yamnet_strong_clap"

    # Real finger snap (YAMNet Finger snapping + personal match) -> ACCEPTED
    clf.classify = _mock_classify(snap_p=0.31, hands_p=0.22)  # type: ignore[method-assign]
    dec_snap = clf.verify_gesture("snap", np.zeros(16000, dtype=np.float32), personal_matched=True, personal_sim=0.92)
    assert dec_snap.accepted is True

    # Low/soft double-clap (peak=0.09, below personal min_peak) STILL wakes JARVIS when YAMNet confirms Clapping!
    from jarvis.wake_daemon import DoubleClapDetector, FRAME_SAMPLES, SAMPLE_RATE

    clf._session = object()  # Mark available for Stage-1 low-clap sensitivity test
    clf.classify = _mock_classify(clap_p=0.28, hands_p=0.30, speech_p=0.05, noise_p=0.05)  # type: ignore[method-assign]
    low_clap_det = DoubleClapDetector(yamnet=clf)
    low_stream = np.zeros(FRAME_SAMPLES * 28, dtype=np.float32)
    t_arr = np.arange(480, dtype=np.float32) / SAMPLE_RATE
    for f_idx in (5, 13):
        i0 = f_idx * FRAME_SAMPLES
        env = np.exp(-np.linspace(0, 4.5, 480)).astype(np.float32)
        low_stream[i0 : i0 + 480] = (0.09 * env * np.sin(2 * np.pi * 2400 * t_arr)).astype(np.float32)
    low_evs = [
        ev
        for idx_f, st in enumerate(range(0, len(low_stream) - FRAME_SAMPLES + 1, FRAME_SAMPLES))
        if (ev := low_clap_det.process_frame(low_stream[st : st + FRAME_SAMPLES], (idx_f + 1) * 30.0))
    ]
    assert "double_clap" in low_evs

    # 2. If real downloaded YAMNet ONNX exists in ~/.jarvis-os/models, verify real ONNX Runtime execution!
    real_settings = JarvisSettings()
    if (real_settings.data_dir / "models" / "yamnet.onnx").exists():
        real_clf = YamnetAudioClassifier(real_settings, auto_download=False)
        assert real_clf.available is True
        res = real_clf.classify(np.zeros(16000, dtype=np.float32))
        assert res["ok"] is True
        assert res["silence_prob"] >= 0.90


@pytest.mark.asyncio
async def test_preauthored_polito_mcqs_open_study_modal_directly(tmp_path: Path) -> None:
    settings = make_settings(tmp_path)
    pool = OpenRouterFreePool(settings)
    registry, _, _ = build_default_registry(settings, pool)

    res = await registry.execute(
        "generate_mcqs",
        {
            "title": "Computer Architecture — PoliTo Past Exams",
            "scoring": "polito",
            "questions": [
                {
                    "question": "Priority encoding ...",
                    "topic": "Combinational Logic",
                    "source_ref": "Exam 11 May 2026 · Q3",
                    "options": ["A) None of the other answers", "B) Decoder with reversed lines"],
                    "answer": "A",
                    "explanation": "A priority encoder outputs the index of the highest-priority active input.",
                },
                {
                    "question": "Which statements about pipelining are true?",
                    "topic": "Pipelining",
                    "multiple_choice": True,
                    "options": ["A) Increases throughput", "B) Reduces single-instruction latency", "C) May introduce hazards"],
                    "answers": ["A", "C"],
                    "explanation": "Pipelining improves throughput but can introduce data/control hazards.",
                },
            ],
        },
    )
    assert res.ok is True
    assert res.data["kind"] == "mcq"
    assert res.data["count"] == 2
    assert res.data["model"] == "pre-authored"
    assert "::jarvis-study{" in res.output
    html_txt = Path(res.data["html_path"]).read_text(encoding="utf-8")
    assert "PoliTo Scoring" in html_txt
    assert "Multi-Select" in html_txt
    assert "Exam 11 May 2026" in html_txt


@pytest.mark.asyncio
async def test_zero_openrouter_fresh_clone_truthful_pool_and_onboarding_turn(tmp_path: Path) -> None:
    settings = JarvisSettings(
        OPENROUTER_API_KEY="",
        GROQ_API_KEY="",
        CEREBRAS_API_KEY="",
        JARVIS_OLLAMA_ENABLED=False,
        JARVIS_DATA_DIR=tmp_path / "data_empty",
    )
    settings.ensure_dirs()
    app = create_app(settings=settings)
    rt = app.state.runtime

    orig_status = rt.brain_manager.status

    def fake_no_subs() -> dict[str, Any]:
        st = orig_status()
        for k in st["providers"]:
            st["providers"][k]["connected"] = False
        st["connected_subscriptions"] = []
        return st

    rt.brain_manager.status = fake_no_subs  # type: ignore[method-assign]
    assert rt.llm_pool.get_pool_status()["total_free_models"] == 0
    assert rt.llm_pool.has_any_backend is False

    with TestClient(app) as client:
        r_st = client.get("/api/setup/status")
        assert r_st.status_code == 200
        st_json = r_st.json()
        assert st_json["any_brain_ready"] is False
        assert st_json["openrouter_configured"] is False
        assert st_json["ollama_has_models"] is False

    events: list[dict[str, Any]] = []
    turn = await rt.agent.run_turn(
        "Write a Python script",
        session_id="fresh-onboarding",
        on_event=lambda ev: events.append(ev),
    )
    assert turn.model_used == "JARVIS Onboarding"
    assert "Connect AI Brain" in turn.reply
    assert any(ev.get("type") == "setup_required" for ev in events)


@pytest.mark.asyncio
async def test_zero_openrouter_subscription_fallback_for_chat_coding_and_web(tmp_path: Path) -> None:
    from jarvis.llm.brain_router import SubscriptionBrainManager

    settings = JarvisSettings(
        OPENROUTER_API_KEY="",
        GROQ_API_KEY="",
        CEREBRAS_API_KEY="",
        JARVIS_OLLAMA_ENABLED=False,
        JARVIS_DATA_DIR=tmp_path / "data_sub_fb",
    )
    settings.ensure_dirs()
    bm = SubscriptionBrainManager(settings)
    bm.preferred_deep_provider = "openrouter"
    orig_status = bm.status

    def fake_gemini_conn() -> dict[str, Any]:
        st = orig_status()
        for k in st["providers"]:
            st["providers"][k]["connected"] = (k == "gemini")
        st["connected_subscriptions"] = ["gemini"]
        return st

    bm.status = fake_gemini_conn  # type: ignore[method-assign]

    d_hi = bm.route_task("hello", pool_available=False)
    assert d_hi.use_subscription_cli is True and d_hi.provider == "gemini"

    d_code = bm.route_task("Fix the bug in server.py and run pytest", pool_available=False)
    assert d_code.use_subscription_cli is True and d_code.provider == "gemini"

    d_stock = bm.route_task("Check NVIDIA stock price today", pool_available=False)
    assert d_stock.use_subscription_cli is True and d_stock.provider == "gemini"
    assert d_stock.needs_web_prefetch is True

    app = create_app(settings=settings)
    rt = app.state.runtime
    rt.brain_manager.status = fake_gemini_conn  # type: ignore[method-assign]

    called: list[tuple[str, str]] = []

    async def fake_ask(provider: str, prompt: str, **kw: Any) -> tuple[bool, str, str]:
        called.append((provider, prompt))
        return True, "Fixed server.py cleanly.", f"subscription/{provider}"

    rt.brain_manager.ask_subscription_cli = fake_ask  # type: ignore[method-assign]
    turn = await rt.agent.run_turn("Fix the bug in server.py", session_id="no-or-code")
    assert turn.reply == "Fixed server.py cleanly."
    assert called and called[0][0] == "gemini"


@pytest.mark.asyncio
async def test_local_ollama_discovery_and_prompt_tool_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = JarvisSettings(
        OPENROUTER_API_KEY="",
        GROQ_API_KEY="",
        CEREBRAS_API_KEY="",
        JARVIS_OLLAMA_ENABLED=True,
        OLLAMA_BASE_URL="http://127.0.0.1:11434",
        JARVIS_DATA_DIR=tmp_path / "data_ollama",
    )
    settings.ensure_dirs()
    pool = OpenRouterFreePool(settings)

    async def fake_get(self, url, **kwargs):
        assert url.endswith("/api/tags")
        return httpx.Response(
            200,
            json={
                "models": [
                    {"name": "qwen2.5-coder:7b"},
                    {"name": "nomic-embed-text:latest"},
                ]
            },
            request=httpx.Request("GET", url),
        )

    post_calls: list[dict[str, Any]] = []

    async def fake_post(self, url, headers=None, json=None, **kwargs):
        assert url == "http://127.0.0.1:11434/v1/chat/completions"
        post_calls.append(dict(json or {}))
        if json and "tools" in json:
            return httpx.Response(
                400,
                json={"error": "model does not support native tools"},
                request=httpx.Request("POST", url),
            )
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": '```tool_call\n{"name":"recall_facts","arguments":{}}\n```'
                        }
                    }
                ],
                "usage": {"prompt_tokens": 12, "completion_tokens": 10},
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(httpx.AsyncClient, "get", fake_get)
    monkeypatch.setattr(httpx.AsyncClient, "post", fake_post)

    discovered = await pool.refresh_ollama_models(force=True)
    ids = [m.id for m in discovered]
    assert ids == ["ollama/qwen2.5-coder:7b"]
    assert pool.has_any_backend is True
    assert pool.get_pool_status()["ollama_models_count"] == 1

    resp = await pool.chat_completion(
        messages=[{"role": "user", "content": "check facts"}],
        tools=[
            {
                "type": "function",
                "function": {
                    "name": "recall_facts",
                    "description": "Recall saved facts",
                    "parameters": {"type": "object", "properties": {}},
                },
            }
        ],
        stream=False,
    )
    assert resp.model_used == "ollama/qwen2.5-coder:7b"
    assert resp.mode == "prompt_tools"
    assert len(post_calls) == 2
    assert "tools" in post_calls[0]
    assert "tools" not in post_calls[1]
    assert len(resp.tool_calls) == 1 and resp.tool_calls[0].name == "recall_facts"


def test_in_hud_setup_api_keys_hot_reload_and_url_allowlist(tmp_path: Path) -> None:
    real_env = Path(__file__).resolve().parent.parent / ".env"
    real_env_before = real_env.read_bytes() if real_env.exists() else None

    settings = JarvisSettings(
        OPENROUTER_API_KEY="",
        GROQ_API_KEY="",
        CEREBRAS_API_KEY="",
        JARVIS_OLLAMA_ENABLED=False,
        JARVIS_DATA_DIR=tmp_path / "data_setup",
    )
    settings.ensure_dirs()
    app = create_app(settings=settings)
    rt = app.state.runtime

    with TestClient(app) as client:
        r_bad_url = client.post("/api/setup/open-url", json={"url": "https://evil.example.com"})
        assert r_bad_url.status_code == 400

        r_save = client.post(
            "/api/setup/api-keys",
            json={
                "openrouter_api_key": "sk-or-v1-test1234567890abcdef",
                "verify": False,
            },
        )
        assert r_save.status_code == 200
        body = r_save.json()
        assert body["ok"] is True
        assert body["status"]["openrouter_configured"] is True
        assert body["status"]["any_brain_ready"] is True
        assert rt.settings.openrouter_api_key == "sk-or-v1-test1234567890abcdef"

        isolated_env = settings.data_dir / ".env"
        assert isolated_env.exists()
        assert "OPENROUTER_API_KEY=sk-or-v1-test1234567890abcdef" in isolated_env.read_text(encoding="utf-8")

        r_st = client.get("/api/setup/status")
        assert r_st.status_code == 200
        assert r_st.json()["openrouter_configured"] is True
        assert r_st.json()["any_brain_ready"] is True

    real_env_after = real_env.read_bytes() if real_env.exists() else None
    assert real_env_before == real_env_after


@pytest.mark.asyncio
async def test_tactical_jarvis_brevity_prompts_and_speech_cleaner(tmp_path: Path) -> None:
    from jarvis.server import _clean_text_for_speech

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    rt = app.state.runtime

    # 1. Main ReAct prompt enforces tactical brevity (lead with answer, no filler preambles)
    sys_prompt = rt.agent._build_system_prompt("what is my next exam")
    assert "TACTICAL BREVITY" in sys_prompt
    assert "LEAD WITH THE ANSWER IN SENTENCE 1" in sys_prompt

    # 2. Deep Subscription Brain persona_ctx cuts to the chase instead of asking for thorough essays
    captured_ctx: list[str] = []
    orig_status = rt.brain_manager.status

    def fake_gemini() -> dict[str, Any]:
        st = orig_status()
        st["providers"]["gemini"]["connected"] = True
        st["connected_subscriptions"] = ["gemini"]
        return st

    rt.brain_manager.status = fake_gemini  # type: ignore[method-assign]

    async def fake_ask(provider: str, prompt: str, system_context: str = "", **kw: Any) -> tuple[bool, str, str]:
        captured_ctx.append(system_context)
        return True, "No, sir — those two Data Science exams are optional.", f"subscription/{provider}"

    rt.brain_manager.ask_subscription_cli = fake_ask  # type: ignore[method-assign]
    await rt.agent.run_turn("Do I need those two data science exams to graduate?", session_id="brevity-test")
    assert captured_ctx
    assert "TACTICAL BREVITY RULES" in captured_ctx[0]
    assert "Give a thorough" not in captured_ctx[0]

    # 3. Speech cleaner strips ::jarvis-study/visual directives, Markdown tables, and caps long text cleanly
    sample = (
        "No, sir — the two Data Science exams are optional. Passing your two booked exams completes 180 CFU.\n\n"
        "::jarvis-study{file=\"study/quiz.html\" title=\"Quiz\"}\n\n"
        "---\n\n"
        "| Course | Code | CFU |\n| :--- | :--- | :---: |\n| Computer Architecture | 02KTMLM | 8 |\n"
    )
    spoken = _clean_text_for_speech(sample)
    assert "jarvis-study" not in spoken
    assert "02KTMLM" not in spoken
    assert "No, sir" in spoken and "180 CFU." in spoken

    long_prose = "First sharp sentence, sir. " + ("Extra background sentence here. " * 25)
    spoken_long = _clean_text_for_speech(long_prose)
    assert len(spoken_long) <= 380
    assert spoken_long.endswith(".")


@pytest.mark.asyncio
async def test_portal_persistence_directives_and_agy_tool_step_flush(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inspect
    import json
    from jarvis.llm.brain_router import SubscriptionBrainManager

    settings = make_settings(tmp_path)
    app = create_app(settings=settings)
    rt = app.state.runtime

    # 1. Both main ReAct prompt and Deep Brain bridge enforce broad lecture/material matching & fuzzy course names
    sys_prompt = rt.agent._build_system_prompt("download all digital electronics lectures")
    assert "SMART COURSE & MATERIAL MATCHING" in sys_prompt
    assert "Materiale Didattico" in sys_prompt
    assert "video-only" in sys_prompt

    # 2. ask_subscription_cli supports 360s overall ceiling + 150s stall timeout and flushes unfinished tool steps
    sig = inspect.signature(SubscriptionBrainManager.ask_subscription_cli)
    assert sig.parameters["timeout"].default >= 300
    assert "stall_timeout" in sig.parameters

    bm = SubscriptionBrainManager(settings)
    monkeypatch.setattr(
        bm,
        "_provider_status",
        lambda prov: {
            "id": "gemini",
            "name": "Google Gemini Pro (Antigravity CLI)",
            "binary": "agy",
            "binary_path": "/usr/local/bin/agy",
            "installed": True,
            "connected": True,
            "login_command": "agy login",
        },
    )

    lines = [
        json.dumps(
            {
                "event": "step_update",
                "step_update": {
                    "step_type": "tool",
                    "state": "ACTIVE",
                    "step_index": 12,
                    "tool_name": "run_command",
                    "tool_info": {"parameters": {"CommandLine": "echo downloading"}},
                },
            }
        ).encode("utf-8")
        + b"\n",
        json.dumps({"event": "result", "result": {"response": "Downloaded all 17 PDFs, sir."}}).encode("utf-8")
        + b"\n",
    ]

    class FakeStdout:
        def __init__(self, items: list[bytes]) -> None:
            self._items = list(items)

        async def readline(self) -> bytes:
            return self._items.pop(0) if self._items else b""

    class FakeStderr:
        async def read(self) -> bytes:
            return b""

    class FakeProc:
        pid = 999999
        returncode = 0
        stdout = FakeStdout(lines)
        stderr = FakeStderr()

        async def wait(self) -> int:
            return 0

        def kill(self) -> None:
            pass

    async def fake_exec(*args, **kwargs):
        return FakeProc()

    monkeypatch.setattr("asyncio.create_subprocess_exec", fake_exec)
    emitted: list[dict[str, Any]] = []
    ok, reply, label = await bm.ask_subscription_cli(
        "gemini",
        "download lectures",
        on_event=lambda ev: emitted.append(ev),
    )
    assert ok is True
    assert reply == "Downloaded all 17 PDFs, sir."
    assert label == "subscription/gemini"
    assert any(e["type"] == "tool_call" and e["tool"] == "run_command" for e in emitted)
    assert any(e["type"] == "tool_result" and e["tool"] == "run_command" and e["ok"] is True for e in emitted)


@pytest.mark.asyncio
async def test_email_followup_keeps_email_tools_and_blocks_gmail_browser_login(tmp_path: Path) -> None:
    from jarvis.core.agent import _select_tool_categories

    # 1. Short follow-up ("read the last 5") inherits the active 'email' tool category from recent turns
    recent = [
        {"role": "user", "content": "Read my latest 5 unread emails and summarize urgent ones"},
        {"role": "assistant", "content": "You have no unread emails in your inbox."},
    ]
    cats = _select_tool_categories("read the last 5", recent_history=recent)
    assert cats is None or "email" in cats

    # 2. browser_open on mail.google.com refuses to pop up a browser login when IMAP is already authenticated
    settings = JarvisSettings(
        OPENROUTER_API_KEY="sk-or-test-key",
        JARVIS_DATA_DIR=tmp_path / "data_imap_guard",
        EMAIL_ADDRESS="student@gmail.com",
        EMAIL_PASSWORD="abcdefghijklmnop",
    )
    settings.ensure_dirs()
    pool = OpenRouterFreePool(settings)
    reg, _, _ = build_default_registry(settings, pool)
    res = await reg.execute("browser_open", {"url": "https://mail.google.com/mail/u/0/#inbox", "visible": False})
    assert res.ok is False
    assert "email_list_recent" in res.output


def test_universal_github_app_launcher_job_agent_detection_and_configs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from jarvis.tools.app_runner_tools import (
        _bootstrap_starter_configs,
        _detect_python_start,
        _resolve_system_python,
    )

    # 1. Starter configs (.env.example + config/*.example.*) auto-copy without overwriting
    repo = tmp_path / "job-agent"
    (repo / "config").mkdir(parents=True)
    (repo / ".env.example").write_text("OPENROUTER_API_KEY=placeholder\n", encoding="utf-8")
    (repo / "config" / "profile.example.yaml").write_text("name: Demo\n", encoding="utf-8")
    (repo / "config" / "search.yaml").write_text("custom: keep\n", encoding="utf-8")
    (repo / "config" / "search.example.yaml").write_text("custom: overwrite_bad\n", encoding="utf-8")

    created = _bootstrap_starter_configs(repo)
    assert ".env" in created
    assert "config/profile.yaml" in created
    assert "config/search.yaml" not in created
    assert (repo / "config" / "search.yaml").read_text(encoding="utf-8") == "custom: keep\n"

    # 2. Job-Agent-style CLI+UI repo auto-launches `main.py ui --host 127.0.0.1 --port ...`
    (repo / "main.py").write_text("from src.runner import main\n", encoding="utf-8")
    (repo / "ui.sh").write_text('exec "$DIR/.venv/bin/python" -u "$DIR/main.py" ui --host "$HOST" --port "$PORT"\n', encoding="utf-8")
    cmd, port = _detect_python_start(repo, repo / ".venv" / "bin" / "python", 0)
    assert "main.py ui --host 127.0.0.1 --port" in cmd
    assert port >= 8770

    # 3. Frozen desktop app falls back to system Python instead of jarvis-backend executable
    monkeypatch.setattr("sys.frozen", True, raising=False)
    sys_py = _resolve_system_python("linux")
    assert sys_py and "python" in sys_py[0].lower()


def test_yamnet_strict_three_class_and_gui_env_resolution(tmp_path: Path) -> None:
    import numpy as np
    from jarvis.audio.yamnet_classifier import (
        IDX_CLAPPING,
        IDX_FINGER_SNAP,
        IDX_HANDS,
        YamnetAudioClassifier,
    )
    from jarvis.wake_daemon import _resolve_gui_env

    settings = make_settings(tmp_path)
    clf = YamnetAudioClassifier(settings, auto_download=False)

    # Inject a lightweight fake ONNX session to test full 521 -> 3-class (CLAP/SNAP/NOISE) collapse
    class _FakeInput:
        name = "waveform"
        shape = (1, 15600)

    class _FakeSession:
        def __init__(self, probs: np.ndarray) -> None:
            self._probs = probs

        def get_inputs(self):
            return [_FakeInput()]

        def run(self, _out, _feed):
            return [self._probs.reshape(1, -1)]

    # 1. Ping/Glass/Chop noise with accidental weak Hands (0.31) -> strictly NOISE, rejected for clap
    probs_noise = np.zeros(521, dtype=np.float32)
    probs_noise[IDX_HANDS] = 0.31
    probs_noise[476] = 0.35  # Ping
    probs_noise[435] = 0.33  # Glass
    probs_noise[432] = 0.33  # Chop
    clf._session = _FakeSession(probs_noise)
    dec_noise = clf.verify_gesture("clap", np.zeros(16000, dtype=np.float32))
    assert dec_noise.accepted is False
    assert dec_noise.predicted_class == "noise"
    assert dec_noise.reason == "yamnet_noise"
    assert "class=NOISE" in dec_noise.summary()
    assert "Ping" not in dec_noise.summary() and "Glass" not in dec_noise.summary()

    # 2. Loud close-mic clap with Cap gun saturation (0.91) + Clapping (0.68) + Hands (0.84) -> CLAP accepted, Clap > Noise
    probs_loud_clap = np.zeros(521, dtype=np.float32)
    probs_loud_clap[IDX_CLAPPING] = 0.68
    probs_loud_clap[IDX_HANDS] = 0.84
    probs_loud_clap[425] = 0.91  # Cap gun saturation
    probs_loud_clap[421] = 0.74  # Gunshot saturation
    clf._session = _FakeSession(probs_loud_clap)
    dec_loud = clf.verify_gesture("clap", np.zeros(16000, dtype=np.float32))
    assert dec_loud.accepted is True
    assert dec_loud.predicted_class == "clap"
    assert dec_loud.clap_prob > dec_loud.noise_prob
    assert "class=CLAP" in dec_loud.summary()
    assert "Cap gun" not in dec_loud.summary()

    # 3. Clean mutual exclusion between CLAP and SNAP
    probs_snap = np.zeros(521, dtype=np.float32)
    probs_snap[IDX_FINGER_SNAP] = 0.62
    probs_snap[IDX_CLAPPING] = 0.04
    clf._session = _FakeSession(probs_snap)
    assert clf.verify_gesture("snap", np.zeros(16000, dtype=np.float32)).accepted is True
    dec_snap_as_clap = clf.verify_gesture("clap", np.zeros(16000, dtype=np.float32))
    assert dec_snap_as_clap.accepted is False
    assert dec_snap_as_clap.reason == "yamnet_was_snap"
    assert dec_snap_as_clap.predicted_class == "snap"

    clf._session = _FakeSession(probs_loud_clap)
    dec_clap_as_snap = clf.verify_gesture("snap", np.zeros(16000, dtype=np.float32))
    assert dec_clap_as_snap.accepted is False
    assert dec_clap_as_snap.reason == "yamnet_was_clap"
    assert dec_clap_as_snap.predicted_class == "clap"

    # 4. Linux systemd GUI env resolver populates DISPLAY, WAYLAND_DISPLAY, and XDG_RUNTIME_DIR
    gui_env = _resolve_gui_env("linux")
    assert gui_env.get("DISPLAY")
    assert gui_env.get("WAYLAND_DISPLAY")
    assert gui_env.get("XDG_RUNTIME_DIR")







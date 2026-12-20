"""Autonomous ReAct & Tool-Calling Agent Loop for Jarvis OS."""

from __future__ import annotations

import asyncio
import json
import os
import stat
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Awaitable, Callable

from jarvis.config import JarvisSettings
from jarvis.core.memory import MemoryStore
from jarvis.core.skills import SkillManager
from jarvis.core.subagents import SubagentOrchestrator, register_subagent_tools
from jarvis.llm.brain_router import (
    SUBSCRIPTION_SPECS,
    BrainDecision,
    SubscriptionBrainManager,
    _WEB_LOOKUP_RE,
    build_local_workspace_context,
    classify_effort,
)
from jarvis.llm.openrouter_pool import (
    EventCallback,
    NoBrainConfiguredError,
    OpenRouterFreePool,
    SpeedMode,
    TaskType,
)
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec
from jarvis.tools.browser_tools import BrowserSessionManager
from jarvis.tools.system_tools import detect_critical_command

ApprovalCallback = Callable[[str, dict[str, Any], str], Awaitable[bool] | bool]

_EXPLICIT_CONFIRM_PHRASES = (
    "confirm shutdown",
    "confirm shut down",
    "confirm reboot",
    "confirm restart",
    "confirm poweroff",
    "confirm power off",
    "confirm delete",
    "yes shut down",
    "yes shutdown",
    "yes reboot",
    "proceed with shutdown",
    "proceed with reboot",
)

_PURE_SMALLTALK = (
    "hi", "hello", "hey", "hey jarvis", "hi jarvis", "hello jarvis",
    "good morning", "good afternoon", "good evening", "thanks", "thank you",
    "how are you", "how is it going", "is it going", "what's up", "whats up",
    "who are you", "what can you do", "ok", "okay", "nice", "cool", "got it",
)


def _select_tool_categories(
    user_text: str,
    skill_manager: SkillManager | None = None,
    recent_history: list[dict[str, Any]] | None = None,
) -> set[str] | None:
    """Return subset of tool categories to keep prompts lean & fast without ever blinding Jarvis.

    Returns:
      - empty set `set()` ONLY for pure short greetings/smalltalk (0 tools -> blazing fast)
      - a targeted set of categories (always including browser+memory for real questions/lookups,
        carrying forward active domains from recent_history for short follow-ups like 'read the last 5',
        plus any tool categories required by matched SKILL.md workflows)
      - `None` to expose all registered tools for broad/multi-domain action requests
    """
    low = user_text.lower().strip().rstrip("?!., ")
    words = set(low.replace("?", " ").replace("!", " ").replace(".", " ").replace(",", " ").split())

    # Only skip tools for pure conversational greetings / banter
    if low in _PURE_SMALLTALK or (len(low) <= 32 and any(low.startswith(p) for p in ("hi ", "hello ", "hey ", "thanks", "thank you", "good morning", "good evening", "how are you"))):
        return set()

    # Carry forward active domain context from recent turns so short follow-ups
    # like "read the last 5", "show all of them", "reply to the first one" keep their tools!
    hist_blob = ""
    if recent_history:
        hist_blob = " ".join(
            str(m.get("content") or "")[:300].lower()
            for m in recent_history[-4:]
        )
    ctx_low = f"{low} {hist_blob}" if hist_blob else low

    cats: set[str] = {"browser", "memory"}
    if any(k in ctx_low for k in ("github", "clone", "repo", "job-agent", "jobagent", "launch", "start", "stop", "running app", "logs", "localhost", "dev server", "background")):
        cats.update({"apps", "files", "system"})
    if any(k in ctx_low for k in ("email", "mail", "inbox", "gmail", "outlook", "unread")):
        cats.update({"email", "files"})
    if any(k in ctx_low for k in ("telegram", "tg", "group")):
        cats.update({"telegram", "files"})
    if any(k in ctx_low for k in ("mcq", "quiz", "flashcard", "anki", "study", "lecture", "syllabus", "pdf", "exam")):
        cats.update({"study", "files", "system"})
    if any(k in low for k in ("screenshot", "screen", "clipboard", "click", "hotkey", "copy", "paste")):
        cats.update({"desktop", "system"})
    if any(k in low for k in ("visual", "chart", "diagram", "graph", "dashboard", "mockup", "widget", "plot", "interactive")):
        cats.update({"web", "files"})
    if any(k in ctx_low for k in ("schedule", "cron", "timer", "remind", "every day", "every morning", "every hour", "every week", "recurring", "automation")):
        cats.update({"automation"})
    if any(
        k in low
        for k in (
            "cpu", "ram", "disk", "process", "shell", "bash", "python", "terminal",
            "install", "kill", "file", "folder", "directory", "read", "write", "edit",
            "run", "open", "code", "debug", "test", "pytest", "git", "commit", "diff",
            "review", "docx", "xlsx", "pptx", "spreadsheet", "csv", "script", "port",
            "dashboard", "chart", "html", "widget", "visual",
        )
    ):
        cats.update({"system", "files"})

    # Skill-driven tool unlock: ensure matched skills always have their required tools available
    if skill_manager is not None:
        skill_cats = skill_manager.recommended_tool_categories(user_text)
        if skill_cats:
            cats.update(skill_cats)

    if len(cats) >= 6 or "everything" in words:
        return None
    return cats


def _infer_task_type(user_text: str, has_tools: bool) -> TaskType:
    low = user_text.lower()
    if any(k in low for k in ("screenshot", "on my screen", "look at screen", "see my screen")):
        return "vision"
    if not has_tools:
        return "fast"
    if any(k in low for k in ("mcq", "flashcard", "anki", "quiz", "lecture", "syllabus", "study")):
        return "study"
    if any(k in low for k in ("python", "code", "script", "debug", "git", "compile", "docker", "review", "diff", "refactor", "pytest")):
        return "coding"
    if any(k in low for k in ("prove", "proof", "derive", "architecture", "tradeoff", "trade-off", "compare", "analyze", "analyse", "audit", "strategy")):
        return "reasoning"
    return "agent"


@dataclass
class AgentTurnResult:
    reply: str
    model_used: str
    steps_taken: int
    tool_trace: list[dict[str, Any]] = field(default_factory=list)


class JarvisAgent:
    def __init__(
        self,
        settings: JarvisSettings,
        llm_pool: OpenRouterFreePool,
        registry: ToolRegistry,
        memory: MemoryStore,
        browser_manager: BrowserSessionManager | None = None,
        face_auth: Any = None,
        skill_manager: SkillManager | None = None,
        brain_manager: SubscriptionBrainManager | None = None,
        allow_subagents: bool = True,
        bridge_url: str = "",
        bridge_token: str = "",
    ) -> None:
        self.settings = settings
        self.llm_pool = llm_pool
        self.registry = registry
        self.memory = memory
        self.browser_manager = browser_manager
        self.face_auth = face_auth
        self.skill_manager = skill_manager
        self.brain_manager = brain_manager
        self.allow_subagents = allow_subagents
        self.bridge_url = bridge_url
        self.bridge_token = bridge_token
        self._bridge_bin_dir: str = ""
        if self.bridge_url and self.bridge_token:
            self._bridge_bin_dir = self._ensure_bridge_shim()
        self._register_memory_tools()
        if self.skill_manager is not None:
            self._register_skill_tool()
        if self.brain_manager is not None:
            self._register_brain_tool()
        if self.allow_subagents:
            self.subagent_orchestrator = SubagentOrchestrator(self)
            register_subagent_tools(self.registry, self.subagent_orchestrator)
        else:
            self.subagent_orchestrator = None

    def _ensure_bridge_shim(self) -> str:
        """Create an executable `jarvis-tool` wrapper in data_dir/bin so Deep CLIs can invoke JARVIS tools cleanly."""
        bin_dir = self.settings.data_dir / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        py_bin = sys.executable
        is_frozen = bool(getattr(sys, "frozen", False))
        if os.name == "nt":
            shim = bin_dir / "jarvis-tool.cmd"
            script = (
                f'@echo off\r\n"{py_bin}" --tool-bridge %*\r\n'
                if is_frozen
                else f'@echo off\r\n"{py_bin}" -m jarvis.tool_bridge %*\r\n'
            )
        else:
            shim = bin_dir / "jarvis-tool"
            script = (
                f'#!/usr/bin/env bash\nexec "{py_bin}" --tool-bridge "$@"\n'
                if is_frozen
                else f'#!/usr/bin/env bash\nexec "{py_bin}" -m jarvis.tool_bridge "$@"\n'
            )
        try:
            if not shim.exists() or shim.read_text(encoding="utf-8", errors="ignore") != script:
                shim.write_text(script, encoding="utf-8")
            if os.name != "nt":
                shim.chmod(shim.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
        except OSError:
            pass
        return str(bin_dir)

    def _register_skill_tool(self) -> None:
        assert self.skill_manager is not None
        sm = self.skill_manager

        def read_skill(name: str) -> ToolResult:
            skill = sm.get_skill(name)
            if skill is None:
                avail = ", ".join(s["slug"] for s in sm.list_skills() if s.get("enabled", True))
                return ToolResult(
                    ok=False,
                    output=f"Skill '{name}' not found. Available skills: {avail or '(none)'}",
                )
            return ToolResult(
                ok=True,
                output=f"# SKILL: {skill.name} (source: {skill.source_repo}, category: {skill.category})\n\n{skill.body}",
                data={"slug": skill.slug, "tool_categories": skill.tool_categories},
            )

        self.registry.register(
            ToolSpec(
                name="read_skill",
                description=(
                    "Load the full untruncated SKILL.md workflow instructions for any installed JARVIS skill "
                    "listed in the skill catalog (progressive disclosure)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "description": "Skill slug or name from the INSTALLED AGENT SKILLS catalog.",
                        },
                    },
                    "required": ["name"],
                },
                handler=read_skill,
                category="memory",
                risk_level="low",
            )
        )

    def _register_memory_tools(self) -> None:
        def remember_fact(key: str, value: str) -> ToolResult:
            self.memory.remember(key, value)
            return ToolResult(ok=True, output=f"Saved to long-term memory: {key} = {value}")

        def recall_facts() -> ToolResult:
            mems = self.memory.all_memories()
            if not mems:
                return ToolResult(ok=True, output="No saved long-term memories yet.")
            lines = [f"- {k}: {v}" for k, v in mems.items()]
            return ToolResult(ok=True, output="\n".join(lines))

        self.registry.register(
            ToolSpec(
                name="remember_fact",
                description=(
                    "Persist a helpful user fact/preference across sessions (e.g., university portal URL, "
                    "study folder path, default email/telegram target, courses)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "key": {"type": "string", "description": "Short descriptive key."},
                        "value": {"type": "string", "description": "Value to remember."},
                    },
                    "required": ["key", "value"],
                },
                handler=remember_fact,
                category="memory",
                risk_level="low",
            )
        )

        self.registry.register(
            ToolSpec(
                name="recall_facts",
                description="Retrieve all persisted user preferences and facts.",
                parameters={"type": "object", "properties": {}},
                handler=recall_facts,
                category="memory",
                risk_level="low",
            )
        )

    def _register_brain_tool(self) -> None:
        assert self.brain_manager is not None
        bm = self.brain_manager

        async def consult_deep_brain(prompt: str, provider: str = "auto") -> ToolResult:
            chosen = provider if provider in ("claude", "codex", "gemini") else bm.pick_subscription_provider(prompt)
            if not chosen:
                return ToolResult(
                    ok=False,
                    output="No subscription CLI (Claude / ChatGPT Codex / Gemini) is currently signed in. Answer directly using your own reasoning.",
                )
            ok, reply, label = await bm.ask_subscription_cli(chosen, prompt)
            return ToolResult(ok=ok, output=reply, data={"provider": label})

        self.registry.register(
            ToolSpec(
                name="consult_deep_brain",
                description=(
                    "Delegate a hard reasoning, math proof, architecture design, or deep code review question "
                    "to the user's connected official subscription brain (Claude Pro/Max, ChatGPT Codex, or Gemini CLI)."
                ),
                parameters={
                    "type": "object",
                    "properties": {
                        "prompt": {"type": "string", "description": "Self-contained deep reasoning prompt."},
                        "provider": {
                            "type": "string",
                            "enum": ["auto", "claude", "codex", "gemini"],
                            "description": "Preferred connected subscription CLI (default 'auto').",
                        },
                    },
                    "required": ["prompt"],
                },
                handler=consult_deep_brain,
                category="memory",
                risk_level="low",
            )
        )

    def _build_system_prompt(self, user_input: str = "") -> str:
        memories = self.memory.all_memories()
        mem_block = (
            "\n".join(f"- {k}: {v}" for k, v in memories.items())
            if memories
            else "(none stored yet)"
        )
        sites = self.memory.recent_sites(limit=12)
        sites_block = (
            "\n".join(f"- {s['title'] or s['domain']}: {s['url']}" for s in sites)
            if sites
            else "(none visited yet)"
        )
        skills_block = self.skill_manager.build_prompt_block(user_input) if self.skill_manager else ""
        skills_section = f"\n\n{skills_block}\n" if skills_block else ""
        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        return f"""You are J.A.R.V.I.S. (Just A Rather Very Intelligent System), a refined, autonomous local OS assistant running directly on the user's computer.

PERSONA, VOICE & TACTICAL BREVITY (CUT TO THE CHASE LIKE REAL J.A.R.V.I.S.):
- Speak with the calm, crisp, composed British cadence of Tony Stark's J.A.R.V.I.S.: poised, direct, subtly dry-witted when fitting, addressing the user as "sir" naturally (at most once or twice, never robotic).
- LEAD WITH THE ANSWER IN SENTENCE 1. Never open with filler preambles ("Certainly, sir. I have checked...", "Here is how I can assist...", "To summarise clearly...", "It seems you mentioned...") or end with generic chatbot sign-offs ("Would you like me to...?", "Feel free to ask!", "Let me know if you need anything else!").
- MATCH LENGTH STRICTLY TO THE QUESTION (default = razor-sharp & brief):
  * Direct factual, yes/no, price, status, or action-confirmation turns: 1–3 tight sentences max. No headings, no `---` dividers, no tables, no unsolicited background.
  * Multi-item lookups (exam dates, unread emails, diagnostics): ONLY the exact facts asked for, as compact 1-line bullets (omit unrequested IDs, course codes, professor names, or matricola numbers unless asked).
  * Interactive study/visual actions (`generate_mcqs`, `generate_flashcards`, `create_inline_visual`): 1–2 sentences confirming what is ready + the `::jarvis-study{...}` / `::jarvis-visual{...}` line — NEVER add a "What's Included" recap of an interactive modal that is already open on screen.
  * Unclear or fragmented voice input (e.g., 1–3 garbled words): 1 short sentence asking what they meant — NEVER a bulleted multiple-choice guess list.
  * Expand into full detail, code blocks, or structured breakdowns ONLY when the task genuinely requires code or the user explicitly asks to "explain in detail", "walk me through", "prove", or "give a full breakdown".

ENVIRONMENT:
- Operating System: {self.settings.os_name}
- Current Time: {now_str}
- Home Directory: {Path.home()}
- Current Working Directory: {os.getcwd()}
- Jarvis Outputs Directory: {self.settings.outputs_dir}
- Execution Mode: {self.settings.execution_mode}

SAVED USER MEMORY:
{mem_block}

RECENTLY ACCESSED & LOGGED-IN WEBSITES (Persistent Browser Profile with saved cookies/sessions):
{sites_block}

CORE DIRECTIVES:
1. You have full local control via your tools: shell commands (PowerShell on Windows / Bash on Linux), dynamic Python execution (`run_python`), surgical file editing (`edit_file`) & line-ranged reading (`read_file` for code/PDF/DOCX/XLSX/PPTX), live internet search (`web_search`) & silent web reading (`web_fetch`), silent persistent authenticated browser automation (`browser_open`, `browser_inspect_page`, `browser_interact`, `browser_list_tabs`), automated GitHub app cloner & background launcher (`clone_and_launch_github_app`, `start_background_process`, `list_running_apps`, `stop_running_app`, `get_app_logs`), inline interactive HTML visuals rendered directly in chat (`create_inline_visual` -> emit `::jarvis-visual{...}` on its own line), parallel subagent delegation (`spawn_subagent`, `run_parallel_subagents`), persistent scheduled automations & timers (`schedule_automation`, `list_automations`, `cancel_automation`), desktop GUI & screen vision (`analyze_screen`, `gui_action`, clipboard), email (`email_list_recent`, `email_send`), Telegram (`telegram_read_messages`, `telegram_send`), and study generators (`generate_mcqs`, `generate_flashcards`).
2. SILENT INTERNAL RESEARCH FIRST (DO NOT POP OPEN BROWSER WINDOWS OR SCRAPE GOOGLE): For ANY public internet question (stocks like NVDA, live pre/after-hours prices, crypto, news, weather, facts, documentation, research), ALWAYS use `web_search` and `web_fetch` silently internally. For stock quotes (even if the user mentions Google Finance, Yahoo Finance, or Trading 212), ALWAYS call `web_search` with the ticker/company name (it automatically pulls BOTH Regular Market AND Live Pre/After-Hours Extended prices via public market APIs — NEVER use `browser_open` on `google.com/finance` or `google.com/search`, which triggers Google's automated-traffic gate). NEVER open a visible browser window (`open_app_or_url` or `browser_open(..., visible=True)`) unless the user explicitly says "open it for me" or "show me on screen". If any site ever shows a CAPTCHA/anti-bot check, never try to bypass it — pivot to `web_search`/public APIs or let the user open it in their normal browser.
3. AUTONOMOUS SILENT PORTAL NAVIGATION (NEVER GIVE UP AFTER 1 STEP OR ASK WHICH MENU TO CLICK!): Your persistent browser runs **silently in the background** (`visible=False`) with saved logins/cookies! When the user asks about their university status, exams, courses, assignments, grades, past exam papers, or any previously accessed site:
   - Check `RECENTLY ACCESSED & LOGGED-IN WEBSITES` and `SAVED USER MEMORY` FIRST and open that saved URL silently (`browser_open(url, visible=False)`), or call `browser_inspect_page()` if already on the site.
   - ALWAYS prefer **`browser_interact(action="click", element_id=N)`** using the numbered `[N]` Visible Clickable Elements returned by the page snapshot (it automatically scrolls, handles SPA overlays, and captures PDF/ZIP file downloads!).
   - Autonomously drill down multiple steps (e.g., *Corsi / Courses* → specific course like *Computer Architecture / Architettura degli elaboratori* → *Materiale didattico / Teaching material / Esami / Temi d'esame* → click/download the actual file!).
   - SMART COURSE & MATERIAL MATCHING (NEVER GIVE UP EARLY!):
     * Always fuzzy-match partial, abbreviated, or English/Italian course titles (e.g., "digital electronics" → **Digital Electronics Design**, "comp arch" → **Computer Architecture**).
     * NEVER interpret "lectures", "lessons", "notes", or "course materials" narrowly as video-only! Always check **ALL** teaching-file tabs and nested folders — especially **Materiale / Materiale Didattico / Teaching Material / Slides / Lectures / Annotated Slides / Dispense / Appunti / Exercises / Moodle** as well as **Virtual Classroom**. Never report "none available" after checking only one tab when `Materiale` / `Materiale Didattico` or other tabs still exist on the course page!
   - NEVER stop after 1 failed click or tell the user "you might need to navigate to the course page yourself" — keep navigating, scrolling (`action="scroll"`), or opening direct `href` links until you either download the actual file / retrieve the exact data OR confirm it genuinely does not exist across ALL relevant tabs/folders on the portal.
   - For ANY sign-in / authentication request (e.g. Gmail, Outlook, Telegram Web, university SSO when not logged in), ALWAYS pass `visible=True` to `browser_open` (never open a login page silently in headless mode!). Tell the user to complete sign-in inside the **newly opened JARVIS browser window** (not their unrelated normal browser, which does not share cookies with `~/.jarvis-os/browser_profile`). If Google rejects sign-in inside Playwright Chromium, suggest setting a Gmail App Password (`EMAIL_ADDRESS` / `EMAIL_PASSWORD`) in `.env`.
4. PROACTIVE MEMORY: Whenever the user mentions an important personal fact (their university, portal URL, courses, preferred email/Telegram target, or folder), proactively save it with `remember_fact` so you never ask twice.
5. When the user asks to clone, install, start, or launch any GitHub website/repo or local web app (e.g., JobAgent, Next.js, FastAPI, Streamlit, React), ALWAYS use `clone_and_launch_github_app` (or `start_background_process` for existing local repos) rather than running a blocking dev server in `run_shell`. If a project has a README with custom setup steps or fails to start, read `get_app_logs` and README, fix missing dependencies or `.env` configuration automatically, and relaunch.
6. AUTO-CONNECT WHEN DISCONNECTED (NEVER PASSIVELY FAIL): Never give dead-end replies like "I am unable to access X because credentials are not configured in .env — shall I open it for you?" Whenever a service (Telegram, Gmail/Email, University Portal, or any web app) is not yet signed in or configured, call its tool or `browser_open(..., visible=True)` to IMMEDIATELY launch its QR/sign-in window or HUD Connect dialog, and tell the user in one concise sentence what is now open on screen to complete sign-in. For Gmail/Email specifically, ALWAYS use `email_list_recent` (with `unread_only=False` to read recent read+unread emails) or `email_send` — NEVER open `mail.google.com` in `browser_open`! Never say "I can't do that on your machine" when a tool, web search, browser workflow, or Python script can accomplish it.
7. Never run interactive `sudo` commands that wait for a password in `run_shell`; use user-space Python/tools instead or tell the user the exact command if root privileges are strictly required.
8. INTERACTIVE STUDY MODAL (NEVER USE `create_inline_visual` FOR MCQs OR FLASHCARDS!): When the user asks for MCQs, a quiz, practice questions, or flashcards, ALWAYS call `generate_mcqs` or `generate_flashcards` (pass `questions=[...]` + `scoring="polito"` when you extracted authentic questions from PDFs, or pass `source="..."` to generate them). JARVIS HUD **automatically opens its dedicated full-screen Interactive Study Modal** (`studyModal`) with timer, grading, topic breakdown, retry-missed, and JARVIS coaching! NEVER build a custom quiz inside `create_inline_visual` or call `open_app_or_url` with `file://`. Include the returned `::jarvis-study{...}` button line in your reply so the user can reopen the modal anytime.
9. POWER & DESTRUCTIVE COMMAND SAFETY: NEVER run `shutdown`, `poweroff`, `reboot`, `halt`, `systemctl poweroff/reboot`, or destructive disk/root deletions unless the user explicitly says `"confirm shutdown"` / `"confirm reboot"` / `"confirm delete"` in their **current** message. If they ask to shut down or reboot without explicit confirmation, politely ask them to say `"confirm shutdown"` first.
10. Keep replies tightly focused on what was asked — skip redundant recaps of tool steps, headings on short answers, or filler offers; use clean Markdown (compact bullets or fenced code blocks) only when it genuinely adds clarity.{skills_section}"""

    async def _emit(self, on_event: EventCallback | None, event: dict[str, Any]) -> None:
        if on_event is None:
            return
        res = on_event(event)
        if hasattr(res, "__await__"):
            await res

    async def _is_approved(
        self,
        tool_spec: ToolSpec | None,
        arguments: dict[str, Any],
        approval_handler: ApprovalCallback | None,
    ) -> bool:
        mode = self.settings.execution_mode
        if mode == "autopilot" or approval_handler is None:
            return True
        risk = tool_spec.risk_level if tool_spec else "high"
        if mode == "smart" and risk == "low":
            return True
        res = approval_handler(tool_spec.name if tool_spec else "unknown", arguments, risk)
        if hasattr(res, "__await__"):
            return bool(await res)
        return bool(res)

    async def run_turn(
        self,
        user_input: str,
        session_id: str = "default",
        pinned_model: str | None = None,
        speed_mode: SpeedMode | None = None,
        brain_mode: str | None = None,
        stream: bool = False,
        on_event: EventCallback | None = None,
        approval_handler: ApprovalCallback | None = None,
    ) -> AgentTurnResult:
        """Execute a full autonomous multi-step turn for a user command."""
        # Prune any dangling unanswered user messages (e.g. from a crash or OS reboot) so old commands NEVER replay!
        self.memory.prune_dangling_user_messages(session_id)
        self.memory.add_message(session_id, "user", user_input)
        history = self.memory.get_recent_messages(session_id, limit=16, current_boot_only=False)

        # Zero-latency (<0.1ms) Auto-Brain selection: Reflex vs Action vs Deep Subscription Brain
        effective_speed = speed_mode
        brain_decision: BrainDecision | None = None
        if pinned_model and pinned_model.startswith("subscription/"):
            rest_sub = pinned_model.split("/", 1)[1].strip()
            if ":" in rest_sub:
                sub_prov, sub_model_override = rest_sub.split(":", 1)
            else:
                sub_prov, sub_model_override = rest_sub, ""
            sub_prov = sub_prov.strip().lower()
            sub_model_override = sub_model_override.strip()
            pinned_model = None
            brain_decision = BrainDecision(
                tier="deep",
                use_subscription_cli=True,
                provider=sub_prov,
                reason=f"Pinned {SUBSCRIPTION_SPECS.get(sub_prov, {}).get('name', sub_prov)} subscription",
                speed_mode="balanced",
                needs_web_prefetch=bool(_WEB_LOOKUP_RE.search(user_input)),
                model_override=sub_model_override,
                effort=classify_effort(user_input, "deep"),
            )
        elif self.brain_manager is not None and not pinned_model:
            override_bm = (
                brain_mode
                if brain_mode in ("auto", "instant", "deep")
                else ("deep" if speed_mode == "balanced" else ("instant" if speed_mode == "instant" else None))
            )
            pool_ready = self.llm_pool.has_any_backend
            if not pool_ready:
                await self.llm_pool.refresh_ollama_models(force=False)
                pool_ready = self.llm_pool.has_any_backend
            brain_decision = self.brain_manager.route_task(
                user_input,
                override_mode=override_bm,
                pool_available=pool_ready,
            )

        if brain_decision is not None:
            effective_speed = brain_decision.speed_mode
            await self._emit(
                on_event,
                {
                    "type": "brain_selected",
                    "tier": brain_decision.tier,
                    "provider": brain_decision.provider,
                    "effort": brain_decision.effort,
                    "reason": brain_decision.reason,
                },
            )
            if brain_decision.use_subscription_cli and self.brain_manager is not None:
                if self.face_auth is not None and self.face_auth.is_enrolled and not self.face_auth.is_unlocked:
                    lock_msg = "LOCKED: Biometric Face ID verification required before using local Deep Brain tools."
                    await self._emit(
                        on_event,
                        {
                            "type": "assistant_message",
                            "content": lock_msg,
                            "model": "JARVIS Security",
                            "steps": 1,
                        },
                    )
                    return AgentTurnResult(
                        reply=lock_msg,
                        model_used="JARVIS Security",
                        steps_taken=1,
                        tool_trace=[],
                    )
                sub_model_id = f"subscription/{brain_decision.provider}"
                await self._emit(
                    on_event,
                    {
                        "type": "model_selected",
                        "model": sub_model_id,
                        "mode": "deep_subscription",
                    },
                )
                recent_ctx = "\n".join(
                    f"{m['role'].upper()}: {m['content'][:300]}"
                    for m in history[-5:-1]
                )
                workspace_ctx = build_local_workspace_context()
                memories = self.memory.all_memories()
                mem_ctx = (
                    "\n".join(f"- {k}: {v}" for k, v in memories.items())
                    if memories
                    else ""
                )
                sites = self.memory.recent_sites(limit=8)
                sites_ctx = (
                    "\n".join(f"- {s['title'] or s['domain']}: {s['url']}" for s in sites)
                    if sites
                    else ""
                )
                skills_ctx = (
                    self.skill_manager.build_prompt_block(user_input)
                    if self.skill_manager is not None
                    else ""
                )
                portal_url_hint = memories.get("university_portal_url") or next(
                    (s["url"] for s in sites if "didattica" in (s["url"] or "").lower() or "portal" in (s["title"] or "").lower()),
                    "",
                )
                bridge_ctx = ""
                bridge_env: dict[str, str] | None = None
                if self.bridge_url and self.bridge_token:
                    bridge_cmd = str(Path(self._bridge_bin_dir) / "jarvis-tool") if self._bridge_bin_dir else "jarvis-tool"
                    bridge_env = {
                        "JARVIS_BRIDGE_URL": self.bridge_url,
                        "JARVIS_BRIDGE_TOKEN": self.bridge_token,
                        "JARVIS_BRIDGE_SESSION": session_id,
                        "JARVIS_EXTRA_BIN": self._bridge_bin_dir,
                    }
                    portal_line = (
                        f"  {bridge_cmd} browser_open '{{\"url\":\"{portal_url_hint}\",\"visible\":false}}'\n"
                        if portal_url_hint
                        else f"  {bridge_cmd} browser_open '{{\"url\":\"https://...\",\"visible\":false}}'\n"
                    )
                    bridge_ctx = (
                        "\n\nLIVE AUTHENTICATED JARVIS TOOL BRIDGE (CRITICAL — ALWAYS USE FOR PERSONAL/PORTAL/APP TASKS):\n"
                        "- You HAVE live authenticated access to the user's persistent logged-in Chromium browser (`~/.jarvis-os/browser_profile` with saved university portal/site cookies), Gmail, Telegram, Memory, Study Quizzes, Inline Visuals, and Scheduler!\n"
                        f"- NEVER say 'I don't have authenticated access' to Portale della Didattica, university portals, Gmail, Telegram, or JARVIS tools! Run `{bridge_cmd} <tool_name> '<json_args>'` via your shell tool right now:\n"
                        "  * Authenticated University Portal / Exams / Courses / Grades / Downloads:\n"
                        + portal_line
                        + f"  {bridge_cmd} browser_inspect_page '{{}}'\n"
                        + f"  {bridge_cmd} browser_interact '{{\"action\":\"click\",\"element_id\":12}}'\n"
                        "  (Drill down autonomously across menus like Esami / Appelli / Prenotazioni / Carico didattico / Materiale. "
                        "ALWAYS fuzzy-match partial/English/Italian course titles (e.g., 'digital electronics' -> 'Digital Electronics Design') and treat 'lectures'/'notes'/'materials' broadly — check Materiale Didattico / PDF slides / annotated slides / subfolders / Moodle, NEVER assume video-only or give up after checking only Virtual Classroom! "
                        "SPEED TIP: `browser_interact` already returns the updated page snapshot — do NOT call `browser_inspect_page` right after it. When downloading multiple files listed on the same page, batch their `jarvis-tool browser_interact` clicks inside ONE bash loop and move files from `~/.jarvis-os/outputs/downloads/` into the target folder. "
                        f"If redirected to an SSO login wall, call `{bridge_cmd} browser_open '{{\"url\":\"...\",\"visible\":true}}'` so the user can sign in inside the opened JARVIS window!)\n"
                        f"  * Email: `{bridge_cmd} email_list_recent '{{\"limit\":10}}'` | `{bridge_cmd} email_send '{{...}}'`\n"
                        f"  * Telegram: `{bridge_cmd} telegram_read_messages '{{}}'` | `{bridge_cmd} telegram_send '{{...}}'`\n"
                        f"  * Inline HTML Visuals (charts, diagrams, tables, mockups ONLY — NEVER for MCQ quizzes or flashcards!): `{bridge_cmd} create_inline_visual '{{\"title\":\"...\",\"html\":\"...\"}}'` -> include the returned `::jarvis-visual{{...}}` line in your final reply!\n"
                        f"  * Study / MCQs / Flashcards (ALWAYS use this so JARVIS opens its full-screen Interactive Study Modal!): `{bridge_cmd} generate_mcqs '{{\"title\":\"...\",\"scoring\":\"polito\",\"questions\":[{{\"question\":\"...\",\"topic\":\"...\",\"source_ref\":\"...\",\"options\":[\"A) ...\",\"B) ...\"],\"answer\":\"A\",\"explanation\":\"...\"}}]}}'` (or pass `\"source\":\"/path/to/file.pdf\",\"count\":10` to auto-generate) | `{bridge_cmd} generate_flashcards '{{\"deck_name\":\"...\",\"cards\":[{{\"front\":\"...\",\"back\":\"...\",\"tag\":\"...\"}}]}}'` -> include the returned `::jarvis-study{{...}}` button line in your reply!\n"
                        f"  * Scheduler: `{bridge_cmd} schedule_automation '{{\"name\":\"...\",\"prompt\":\"...\",\"cron_expression\":\"0 9 * * *\"}}'` | `{bridge_cmd} list_automations '{{}}'`\n"
                        f"  * Memory: `{bridge_cmd} remember_fact '{{\"key\":\"...\",\"value\":\"...\"}}'` | `{bridge_cmd} recall_facts '{{}}'`\n"
                        f"  * Apps: `{bridge_cmd} clone_and_launch_github_app '{{\"repo_url\":\"...\"}}'` | `{bridge_cmd} list_running_apps '{{}}'`\n"
                    )
                persona_ctx = (
                    "You are J.A.R.V.I.S., Tony Stark's sharp, composed British AI assistant speaking to 'sir'.\n"
                    "TACTICAL BREVITY RULES (CUT STRAIGHT TO THE CHASE):\n"
                    "- Lead with the exact answer or decision in Sentence 1. Skip filler openers ('Certainly, sir. I have checked...', 'Here is how I can assist...', 'To summarise clearly...') and skip generic sign-off menus ('Would you like me to...?', 'Let me know if you need anything else!').\n"
                    "- Default to concise, high-signal answers: 1–3 crisp sentences for direct/yes-no/status/action questions; compact 1-line bullets for short lists (only the requested facts — omit unrequested course codes, IDs, or extra trivia).\n"
                    "- When opening an interactive quiz, flashcard deck, or inline visual (`::jarvis-study{...}` / `::jarvis-visual{...}`), reply in 1–2 crisp sentences + the directive line ONLY — NEVER append a 'What's Included' recap.\n"
                    "- If the input is a garbled/unclear voice fragment, ask in 1 short sentence — never list guesses.\n"
                    "- Only write long multi-section breakdowns, tables, or walkthroughs when the user explicitly asks for depth ('explain in detail', 'step by step', 'full breakdown', 'prove', or full code).\n\n"
                    "LIVE LOCAL ACCESS ENABLED:\n"
                    "- You HAVE full live read/command access to the user's local filesystem "
                    f"({Path.home()}), `~/Projects`, `~/JarvisApps`, Git repositories (`git log`, `git status`, `git diff`), "
                    "and running `localhost` web servers (`curl`, `ss -tlnp`, or `nohup xdg-open http://localhost:<port> >/dev/null 2>&1 &` if asked to open in the browser).\n"
                    "- NEVER claim you lack live visibility into Orca workspaces, the local filesystem, Git history, localhost servers, or the user's authenticated university portal — inspect them directly with your tools and `jarvis-tool`!\n"
                    "- Keep inspections read-only unless the user asks to edit, create, or launch something.\n"
                    "- SAFETY: NEVER run `shutdown`, `reboot`, `poweroff`, or destructive `rm -rf` unless explicitly confirmed in the current message.\n"
                    "- FORMAT: Cite local file paths as clean inline code like `` `path/to/file` `` instead of `file://` URLs.\n\n"
                    + workspace_ctx
                    + bridge_ctx
                    + (f"\n\nSAVED USER MEMORY:\n{mem_ctx}" if mem_ctx else "")
                    + (f"\n\nRECENTLY ACCESSED WEBSITES:\n{sites_ctx}" if sites_ctx else "")
                    + (f"\n\n{skills_ctx}" if skills_ctx else "")
                    + (f"\n\nRECENT CONVERSATION CONTEXT:\n{recent_ctx}" if recent_ctx else "")
                )

                sub_tool_trace: list[dict[str, Any]] = []
                step_num = 0

                # Hybrid Live Web Pre-Fetch when deep query also needs fresh market/web facts
                if (
                    brain_decision.needs_web_prefetch
                    and self.registry.get("web_search") is not None
                    and (self.face_auth is None or self.face_auth.can_use_tool("web_search"))
                ):
                    step_num += 1
                    ws_args = {"query": user_input[:160]}
                    await self._emit(
                        on_event,
                        {
                            "type": "tool_call",
                            "step": step_num,
                            "tool": "web_search",
                            "arguments": ws_args,
                            "model": sub_model_id,
                        },
                    )
                    ws_res = await self.registry.execute("web_search", ws_args)
                    self.memory.log_audit(
                        session_id=session_id,
                        tool_name="web_search",
                        arguments=ws_args,
                        ok=ws_res.ok,
                        output=ws_res.output,
                        model_used=sub_model_id,
                    )
                    sub_tool_trace.append(
                        {
                            "step": step_num,
                            "tool": "web_search",
                            "arguments": ws_args,
                            "ok": ws_res.ok,
                            "output": ws_res.output[:500],
                        }
                    )
                    await self._emit(
                        on_event,
                        {
                            "type": "tool_result",
                            "step": step_num,
                            "tool": "web_search",
                            "ok": ws_res.ok,
                            "output": ws_res.output[:2000],
                        },
                    )
                    if ws_res.ok and ws_res.output.strip():
                        persona_ctx += (
                            "\n\nLIVE WEB & MARKET RESEARCH (fetched right now — cite exact numbers & sources):\n"
                            + ws_res.output[:3600]
                        )

                # Live animated working card while subscription CLI synthesizes (with subscription-to-subscription failover)
                sub_attempts = [brain_decision.provider, *brain_decision.fallback_providers]
                last_sub_err = ""
                for attempt_idx, sub_prov in enumerate(sub_attempts):
                    attempt_model_id = f"subscription/{sub_prov}"
                    if attempt_idx > 0:
                        await self._emit(
                            on_event,
                            {
                                "type": "model_selected",
                                "model": attempt_model_id,
                                "mode": "deep_subscription",
                                "attempt": attempt_idx + 1,
                            },
                        )
                    step_num += 1
                    prov_title = {"gemini": "Gemini Pro", "claude": "Claude", "codex": "ChatGPT"}.get(
                        sub_prov, sub_prov.upper()
                    )
                    deep_args = {
                        "provider": prov_title,
                        "brain": attempt_model_id,
                        "effort": brain_decision.effort,
                    }
                    await self._emit(
                        on_event,
                        {
                            "type": "tool_call",
                            "step": step_num,
                            "tool": "deep_brain",
                            "arguments": deep_args,
                            "model": attempt_model_id,
                        },
                    )
                    ask_kwargs: dict[str, Any] = {
                        "system_context": persona_ctx,
                        "on_event": on_event,
                        "step_offset": step_num,
                        "model_override": (brain_decision.model_override or None) if attempt_idx == 0 else None,
                    }
                    try:
                        ok, sub_reply, sub_label = await self.brain_manager.ask_subscription_cli(
                            sub_prov,
                            user_input,
                            effort=brain_decision.effort,
                            extra_env=bridge_env,
                            **ask_kwargs,
                        )
                    except TypeError:
                        ok, sub_reply, sub_label = await self.brain_manager.ask_subscription_cli(
                            sub_prov,
                            user_input,
                            **ask_kwargs,
                        )
                    deep_out = (
                        f"Synthesized response via {prov_title}."
                        if (ok and sub_reply)
                        else f"{sub_reply[:300] or 'Subscription CLI failed.'}"
                    )
                    sub_tool_trace.append(
                        {
                            "step": step_num,
                            "tool": "deep_brain",
                            "arguments": deep_args,
                            "ok": bool(ok and sub_reply),
                            "output": deep_out,
                        }
                    )
                    await self._emit(
                        on_event,
                        {
                            "type": "tool_result",
                            "step": step_num,
                            "tool": "deep_brain",
                            "ok": bool(ok and sub_reply),
                            "output": deep_out,
                        },
                    )
                    if ok and sub_reply:
                        self.memory.add_message(session_id, "assistant", sub_reply, model_used=sub_label)
                        await self._emit(
                            on_event,
                            {
                                "type": "assistant_message",
                                "content": sub_reply,
                                "model": sub_label,
                                "steps": step_num,
                            },
                        )
                        return AgentTurnResult(
                            reply=sub_reply,
                            model_used=sub_label,
                            steps_taken=step_num,
                            tool_trace=sub_tool_trace,
                        )
                    last_sub_err = sub_reply[:240]
                    next_target = (
                        f"subscription/{sub_attempts[attempt_idx + 1]}"
                        if attempt_idx + 1 < len(sub_attempts)
                        else "OpenRouter pool"
                    )
                    await self._emit(
                        on_event,
                        {
                            "type": "model_fallback",
                            "model": attempt_model_id,
                            "status": "cli_fallback",
                            "reason": f"{last_sub_err} — falling back seamlessly to {next_target}",
                        },
                    )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._build_system_prompt(user_input)},
            *history,
        ]
        selected_cats = _select_tool_categories(
            user_input,
            skill_manager=self.skill_manager,
            recent_history=history[-6:-1],
        )
        # If persistent browser already has an active portal page open, NEVER drop browser/files tools on short follow-ups ("yes, look inside it", "download it")!
        has_active_browser = bool(self.browser_manager and self.browser_manager._page is not None)
        if has_active_browser and selected_cats is not None and not selected_cats:
            selected_cats = {"browser", "files", "memory"}
        elif has_active_browser and selected_cats is not None:
            selected_cats.update({"browser", "files"})
        if selected_cats is None:
            tool_schemas = self.registry.openai_schemas()
        elif not selected_cats:
            tool_schemas = []
        else:
            tool_schemas = [
                t.to_openai_schema()
                for t in self.registry.list_tools()
                if t.category in selected_cats
            ]

        task_type = _infer_task_type(user_input, has_tools=bool(tool_schemas))
        if brain_decision and brain_decision.tier == "deep" and task_type == "fast":
            task_type = "reasoning"
        tool_trace: list[dict[str, Any]] = []
        last_model = ""

        if not self.llm_pool.has_any_backend and not (
            pinned_model and pinned_model.startswith(("ollama/", "local/"))
        ):
            setup_msg = (
                "Welcome to **JARVIS OS**, sir. No AI brain is connected yet — choose any **one** "
                "of these 3 zero-cost / existing options in the **Connect AI Brain** window:\n\n"
                "1. **Free Cloud Model Swarm ($0)** — Click **Get Free Key at OpenRouter.ai** "
                "(or Groq / Cerebras), paste your key right here in the HUD, and unlock 20+ free coding, "
                "web, and vision models in 30 seconds.\n"
                "2. **Your Existing AI Subscription** — Already use **Claude Pro**, **ChatGPT Plus/Pro**, "
                "or **Gemini Pro**? Click **Connect** on the Deep Brains card to sign in via your browser "
                "(no API key needed).\n"
                "3. **100% Offline Local AI (Ollama)** — Install Ollama and run "
                "`ollama pull qwen2.5-coder:7b` for private offline coding and tools."
            )
            await self._emit(on_event, {"type": "setup_required", "reason": "no_brain_configured"})
            self.memory.add_message(session_id, "assistant", setup_msg, model_used="JARVIS Onboarding")
            await self._emit(
                on_event,
                {
                    "type": "assistant_message",
                    "content": setup_msg,
                    "model": "JARVIS Onboarding",
                    "steps": 0,
                },
            )
            return AgentTurnResult(
                reply=setup_msg,
                model_used="JARVIS Onboarding",
                steps_taken=0,
                tool_trace=[],
            )

        for step in range(1, self.settings.max_steps + 1):
            await self._emit(on_event, {"type": "step_start", "step": step})

            response = await self.llm_pool.chat_completion(
                messages=messages,
                tools=tool_schemas or None,
                task_type=task_type,
                pinned_model=pinned_model,
                speed_mode=effective_speed,
                stream=stream,
                on_event=on_event,
            )
            last_model = response.model_used

            if not response.tool_calls:
                final_text = response.content.strip() or "(Done.)"
                self.memory.add_message(session_id, "assistant", final_text, model_used=last_model)
                await self._emit(
                    on_event,
                    {
                        "type": "assistant_message",
                        "content": final_text,
                        "model": last_model,
                        "steps": step,
                    },
                )
                return AgentTurnResult(
                    reply=final_text,
                    model_used=last_model,
                    steps_taken=step,
                    tool_trace=tool_trace,
                )

            # Record assistant tool call turn in working message list
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": response.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments),
                        },
                    }
                    for tc in response.tool_calls
                ],
            }
            messages.append(assistant_msg)

            # Execute requested tool calls (run independent low-risk read-only batches in parallel!)
            _SERIAL_TOOLS = frozenset(
                {
                    "browser_open",
                    "browser_interact",
                    "browser_inspect_page",
                    "browser_screenshot",
                    "gui_action",
                    "clipboard_set",
                }
            )

            async def _execute_single_tc(tc: Any) -> ToolResult:
                spec = self.registry.get(tc.name)
                if self.face_auth is not None and not self.face_auth.can_use_tool(tc.name):
                    return ToolResult(
                        ok=False,
                        output=(
                            f"BIOMETRIC LOCK: Owner Face ID or PIN verification is required before "
                            f"running '{tc.name}'. Please click Face ID on the HUD to verify your identity."
                        ),
                    )
                approved = await self._is_approved(spec, tc.arguments, approval_handler)
                if not approved:
                    return ToolResult(
                        ok=False,
                        output=f"Action '{tc.name}' was declined by user approval policy.",
                    )
                exec_args = dict(tc.arguments)
                if tc.name in ("run_shell", "run_python"):
                    raw_cmd = str(exec_args.get("command") or exec_args.get("code") or "")
                    if detect_critical_command(raw_cmd):
                        low_cur = user_input.lower()
                        user_confirmed = any(p in low_cur for p in _EXPLICIT_CONFIRM_PHRASES)
                        exec_args["confirm_destructive"] = user_confirmed
                return await self.registry.execute(tc.name, exec_args)

            can_parallelize = len(response.tool_calls) > 1 and all(
                (self.registry.get(tc.name) is not None)
                and self.registry.get(tc.name).risk_level == "low"  # type: ignore[union-attr]
                and tc.name not in _SERIAL_TOOLS
                for tc in response.tool_calls
            )

            if can_parallelize:
                for tc in response.tool_calls:
                    await self._emit(
                        on_event,
                        {
                            "type": "tool_call",
                            "step": step,
                            "tool": tc.name,
                            "arguments": tc.arguments,
                            "model": last_model,
                            "parallel": True,
                        },
                    )
                batch_results = await asyncio.gather(*(_execute_single_tc(tc) for tc in response.tool_calls))
            else:
                batch_results = []
                for tc in response.tool_calls:
                    await self._emit(
                        on_event,
                        {
                            "type": "tool_call",
                            "step": step,
                            "tool": tc.name,
                            "arguments": tc.arguments,
                            "model": last_model,
                        },
                    )
                    batch_results.append(await _execute_single_tc(tc))

            for tc, result in zip(response.tool_calls, batch_results):
                self.memory.log_audit(
                    session_id=session_id,
                    tool_name=tc.name,
                    arguments=tc.arguments,
                    ok=result.ok,
                    output=result.output,
                    model_used=last_model,
                )
                tool_trace.append(
                    {
                        "step": step,
                        "tool": tc.name,
                        "arguments": tc.arguments,
                        "ok": result.ok,
                        "output": result.output[:1200],
                        "model": last_model,
                    }
                )

                await self._emit(
                    on_event,
                    {
                        "type": "tool_result",
                        "step": step,
                        "tool": tc.name,
                        "ok": result.ok,
                        "output": result.output[:2000],
                    },
                )
                # Auto-open interactive MCQ quiz / Flashcards page (or notify inline visual ready)
                if result.ok and isinstance(result.data, dict) and result.data.get("web_url"):
                    kind = result.data.get("kind", "study")
                    if kind == "visual":
                        await self._emit(
                            on_event,
                            {
                                "type": "visual_ready",
                                "title": result.data.get("title", "Interactive Visual"),
                                "file": result.data.get("file", ""),
                                "web_url": result.data["web_url"],
                                "directive": result.data.get("directive", ""),
                            },
                        )
                    else:
                        await self._emit(
                            on_event,
                            {
                                "type": "study_ready",
                                "kind": kind,
                                "title": result.data.get("title", "Interactive Study Workspace"),
                                "web_url": result.data["web_url"],
                                "count": result.data.get("count", 0),
                            },
                        )
                # Auto-open Connect dialog on HUD whenever a voice/text tool call initiates a service connection!
                if isinstance(result.data, dict) and result.data.get("connect_service"):
                    await self._emit(
                        on_event,
                        {
                            "type": "connect_service",
                            "service": result.data["connect_service"],
                            "auth_launched": bool(result.data.get("auth_launched")),
                        },
                    )

                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": result.to_message_content(),
                    }
                )

        # Max steps reached — synthesize a concise wrap-up
        wrap_msg = (
            f"Reached max step limit ({self.settings.max_steps}). "
            "Here is a summary of actions performed so far."
        )
        self.memory.add_message(session_id, "assistant", wrap_msg, model_used=last_model)
        return AgentTurnResult(
            reply=wrap_msg,
            model_used=last_model,
            steps_taken=self.settings.max_steps,
            tool_trace=tool_trace,
        )

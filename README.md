<p align="center">
  <img src="jarvis/ui/assets/jarvis-icon-192.png" alt="JARVIS OS" width="84" />
</p>

<h1 align="center">JARVIS OS</h1>

<p align="center">
  Autonomous cross-platform (Linux, macOS &amp; Windows) local OS assistant with a tactical desktop HUD, zero-config multi-brain AI routing (OpenRouter free swarm, existing Claude / ChatGPT / Gemini subscriptions, or 100% offline Ollama), hands-free acoustic wake &amp; local Face ID, persistent browser automation, and interactive study tools.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-06b6d4.svg" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3b82f6.svg" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/platforms-Linux%20%7C%20macOS%20%7C%20Windows-10b981.svg" alt="Platforms" />
</p>

![JARVIS OS Tactical HUD Overview](docs/screenshots/hud-overview.png)

**HUD Walkthrough:** [Watch `docs/demo/onboarding.mp4`](docs/demo/onboarding.mp4) (tactical cockpit, 3-path **Connect Your AI Brain** wizard, grouped model picker with effort slider, palette switching, tools & skills panel, and interactive study quiz modal).

---

## Overview

JARVIS OS combines a local FastAPI + WebSocket control plane with an autonomous ReAct agent loop and a live desktop HUD so you can control your computer, research the web, check email/Telegram/university portals, code in your workspaces, and study interactively — **with or without an OpenRouter API key**:

- **Zero-dead-end AI brain routing:** Runs on **any** combination of:
  1. **Free Cloud Model Swarm ($0):** Dynamic OpenRouter free-model discovery + automatic 429/5xx failover, plus optional ultra-fast free Groq / Cerebras lanes and budget-capped Turbo routing.
  2. **Your Existing AI Subscriptions (no API key required):** 1-click OAuth connection to **Claude Pro/Max** (`claude`), **ChatGPT Plus/Pro** (`codex`), or **Gemini Pro** (`agy`) — with live 5h/weekly quota tracking and an authenticated local `jarvis-tool` bridge so connected subscriptions handle chat, coding, live web prefetch, and portal tasks automatically even when no cloud API key is configured.
  3. **100% Offline Local AI (Ollama):** Auto-detects running Ollama models on `http://127.0.0.1:11434` and falls back seamlessly to prompt-based JSON tool calling if a local model lacks native tool support.
- **Tactical desktop HUD:** Real-time Arc Reactor status core, live hardware telemetry (CPU, RAM, disk, battery, CPU/SSD temperature, thermal fan dB estimate), live OpenRouter spend & credit monitoring, 4 HUD color palettes, grouped model picker with `Low / Medium / High / XHigh` effort scrubbing, and session history.
- **Persistent silent browser automation:** Uses an isolated Playwright Chromium profile (`~/.jarvis-os/browser_profile`) so authenticated sessions (university portals, Gmail/Outlook Web, Telegram Web) persist across runs without storing passwords.
- **Hands-free voice, acoustic wake & local Face ID:** Offline English speech-to-text (NVIDIA Parakeet TDT v2 / faster-whisper), neural British TTS (`en-GB-RyanNeural`), personal 16-band spectral calibration for **Double-Clap** wake and **Finger-Snap** sleep (with OS background wake daemon), and offline 128-D **OpenCV YuNet + SFace** biometric Face ID + backup PIN lock.
- **Interactive study & inline visuals:** Generates full-screen timed **MCQ Quizzes** (with instant grading, topic breakdown, retry-missed, and JARVIS coaching) and **Anki Flashcard Decks** (`.tsv`, `.apkg`, and interactive HTML), plus inline charts, tables, and diagrams rendered directly in chat.
- **Extensible local OS tool suite:** 40+ built-in tools (Bash/PowerShell, Python runner, surgical `read_file`/`edit_file`, live web search, screen vision, GitHub repo cloner & background app manager, Gmail OAuth2/IMAP, Telegram Bot/Telethon/Web, persistent cron scheduler, and parallel subagents) plus drop-in Python plugins in `~/.jarvis-os/plugins/`.

```text
User (Desktop HUD / Hands-Free Voice / Acoustic Wake / CLI / Telegram Remote)
                                      |
                                      v
              FastAPI + WebSocket Control Plane (127.0.0.1:8765)
                                      |
                                      v
                 JarvisAgent (Multi-Step Autonomous ReAct Loop)
                    |-- SQLite Memory, Sessions & Full Audit Log
                    |-- <0.1ms Auto-Brain Router
                    |     |-- OpenRouter Free/Turbo Swarm + Groq / Cerebras Fast-Lanes
                    |     |-- Connected Subscription CLIs (Claude / ChatGPT / Gemini Pro)
                    |     +-- Local Offline Ollama (auto-detected on 127.0.0.1:11434)
                    +-- 40+ Built-in Tools & User Plugins (~/.jarvis-os/plugins/)
                          |-- System & Apps: Shell, Python, GitHub Cloner, Background Runner
                          |-- Files & Code: Surgical edit_file, line-ranged read_file (PDF/DOCX/XLSX)
                          |-- Browser: Silent Persistent Playwright Chromium + Web Search
                          |-- Comms: Gmail OAuth2 / IMAP+SMTP, Telegram Bot / Telethon / Web
                          |-- Study & Visuals: Interactive MCQ Quizzes, Anki Decks, Inline Visuals
                          +-- Security: Offline Face ID (YuNet + SFace) & Acoustic Calibration
```

---

## Tactical Desktop HUD

Launch the desktop HUD anytime with `./install.sh` (first run) or `.venv/bin/jarvis ui`.

### Zero-Config Brain Onboarding Wizard

On a fresh install — or anytime from **Brains -> API Keys & Local AI** — connect a free OpenRouter/Groq/Cerebras key, sign into an existing Claude/ChatGPT/Gemini subscription, or detect local Ollama models right inside the HUD without editing `.env` manually.

![Connect Your AI Brain Onboarding Wizard](docs/screenshots/brain-onboarding.png)

### Grouped Model Picker & Effort Slider

Switch effortlessly across **All / Auto-Pool**, connected **Claude / ChatGPT / Gemini Pro** subscriptions, **OpenRouter**, **Groq / Cerebras**, and **Local Ollama** models, with a smooth scrubbable `Low / Medium / High / XHigh` reasoning-effort slider.

![Grouped Model Picker with Effort Slider](docs/screenshots/model-picker.png)

### Interactive Study Modal (MCQs & Flashcards)

Generate timed practice quizzes or Anki decks directly from lecture PDFs, notes, or any topic and practice inside the built-in full-screen study modal with live grading and coaching.

![Interactive MCQ Study Modal](docs/screenshots/interactive-study.png)

### Armed Local & Web Tools + Open-Source Agent Skills

Inspect every registered tool, load progressive-disclosure `SKILL.md` workflows into `~/.jarvis-os/skills/`, and audit every executed action in real time.

![Tools and Agent Skills Panel](docs/screenshots/tools-skills.png)

---

## 3 Zero-Friction AI Brain Paths

JARVIS works out of the box with **any one** of these paths (or all three combined):

| Brain Path | Cost | API Key Needed? | Best For |
| :--- | :--- | :--- | :--- |
| **OpenRouter Free Swarm** (+ optional Groq / Cerebras) | `$0` free tier (optional budget-capped Turbo) | Free key pasted inside HUD | 20+ free coding, web search & vision models with automatic failover |
| **Existing AI Subscription** (`claude`, `codex`, `agy`) | Uses your existing subscription | **No** (1-click browser OAuth) | Deep reasoning, multi-file workspace coding, authenticated portal workflows |
| **Local Offline AI (Ollama)** | `$0` (100% local) | **No** (auto-detected) | Fully private offline chat, coding, and tool calling (`ollama pull qwen2.5-coder:7b`) |

---

## Quick Start (One Command)

### Prerequisites

- **Python 3.10+** (`python3`, `python3-venv`)
- **Google Chrome** or Chromium (for the desktop HUD app window and Playwright automation)

### Linux / macOS

```bash
git clone https://github.com/asadbek08/jarvis.git
cd jarvis
./install.sh
```

### Windows (PowerShell)

```powershell
git clone https://github.com/asadbek08/jarvis.git
cd jarvis
.\install.ps1
```

The installer creates `.venv`, installs dependencies (automatically falling back to core packages if optional OS audio headers are absent), installs Playwright Chromium, initializes `.env` from `.env.example` without overwriting existing configs, and opens the **JARVIS OS HUD** automatically.

> Pass `--no-launch` (Linux/macOS) or `-NoLaunch` (Windows) to install without opening the HUD immediately.

---

## CLI Reference

```bash
# Launch the Desktop Floating HUD & local API server
jarvis ui
jarvis ui --compact        # Compact always-on-top floating bar
jarvis ui --no-open        # Headless backend only (http://127.0.0.1:8765)

# Interactive terminal setup wizard (OpenRouter optional if using Subscriptions or Ollama)
jarvis setup

# Inspect active models across OpenRouter, Fast-Lanes, Local Ollama, and Subscriptions
jarvis models

# Diagnose setup, connected subscriptions, local Ollama, and optional extras
jarvis doctor

# Interactive terminal chat or one-shot autonomous command
jarvis chat
jarvis run "Read ~/Downloads/lecture4.pdf, generate 10 MCQs, and open the interactive quiz"

# Always-on OS background wake daemon (Double-Clap / 'Hey Jarvis' wake, Finger-Snap sleep)
jarvis wake-daemon --install-autostart
jarvis wake-daemon --status

# Hands-free terminal voice loop or Telegram remote control bridge
jarvis voice
jarvis telegram-bot
```

---

## Extending JARVIS with Plugins & Skills

- **Custom Python Tool Plugins:** Drop any `.py` file into `~/.jarvis-os/plugins/` exposing `register(registry, context)` to add new tools (Notion, Obsidian, Google Calendar, custom scrapers) — loaded automatically on startup.
- **Open-Source `SKILL.md` Workflows:** Place modular `SKILL.md` workflows under `~/.jarvis-os/skills/` (or install them via the HUD Skills manager); JARVIS injects matching skills on demand via progressive disclosure.

---

## Security, Privacy & Safety

- **Local-first data:** Conversations, long-term memories, action audit logs (`~/.jarvis-os/jarvis.db`), browser cookies (`~/.jarvis-os/browser_profile`), and Face ID embeddings stay strictly on your machine and are excluded by `.gitignore`.
- **Biometric lock gate:** When Face ID (offline OpenCV YuNet + SFace 128-D) is enrolled, every new HUD launch starts locked and blocks private tools/endpoints until verified via camera or backup PIN.
- **Destructive command guard:** Critical power/system commands (`shutdown`, `reboot`, `poweroff`, destructive deletions) require explicit confirmation phrases in the current user turn, and `JARVIS_EXECUTION_MODE` can be switched between `autopilot`, `smart`, and `strict` at any time.

---

## Development & Tests

```bash
source .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

---

## License

Released under the [MIT License](LICENSE).

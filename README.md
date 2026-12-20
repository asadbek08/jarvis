<p align="center">
  <img src="jarvis/ui/assets/jarvis-icon-192.png" alt="JARVIS OS" width="84" />
</p>

<h1 align="center">JARVIS OS</h1>

<p align="center">
  <strong>Your free, local Tony Stark–style AI desktop assistant for studying, coding, university portals, Gmail, Telegram, and hands-free voice — zero paid API required.</strong>
</p>

<p align="center">
  <a href="https://github.com/asadbek08/jarvis/releases/latest"><img src="https://img.shields.io/badge/Download-Windows%20%7C%20macOS%20%7C%20Linux-06b6d4?style=for-the-badge&logo=github" alt="Download Desktop App" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-10b981?style=for-the-badge" alt="MIT License" /></a>
  <img src="https://img.shields.io/badge/cost-%240%20Free%20Stack-3b82f6?style=for-the-badge" alt="$0 Free Stack" />
</p>

![JARVIS OS Tactical HUD Overview](docs/screenshots/hud-overview.png)

---

## Easy Install (No Coding Needed)

### Option 1: 1-Click Desktop App (Recommended for Most Students)

Download the native installer for your OS from the **[Latest GitHub Release](https://github.com/asadbek08/jarvis/releases/latest)** — double-click to install and launch (no Python or terminal required):

| Operating System | Download File | Notes |
| :--- | :--- | :--- |
| **Windows 10 / 11** | `JARVIS-OS-*-win-x64.exe` *(Installer or Portable)* | Double-click to install; click *More info -> Run anyway* if Windows SmartScreen prompts for unsigned indie apps |
| **macOS (Apple Silicon)** | `JARVIS-OS-*-mac-arm64.dmg` | Drag **JARVIS OS** to Applications; on first launch right-click -> **Open** |
| **Linux** | `JARVIS-OS-*-linux-x64.AppImage` or `.deb` | `chmod +x JARVIS-OS-*.AppImage && ./JARVIS-OS-*.AppImage` |

### Option 2: 1-Command Source Install (Full Browser + Voice + Study Extras)

Requires **Python 3.10+** and Chrome/Edge/Chromium:

**Windows (PowerShell):**
```powershell
git clone https://github.com/asadbek08/jarvis.git
cd jarvis
powershell -ExecutionPolicy Bypass -File .\install.ps1
```

**Linux / macOS:**
```bash
git clone https://github.com/asadbek08/jarvis.git
cd jarvis
./install.sh
```

The installer sets up `.venv`, installs dependencies + Playwright Chromium, creates `.env` automatically (no text editor needed), and opens the **JARVIS OS HUD** right away.

> Pass `--no-launch` (Linux/macOS) or `-NoLaunch` (Windows) to install without launching immediately.

---

## Built for Students & Developers

- **Turn Lecture PDFs & Past Exams into Interactive Study Modes:** Drop any lecture PDF or topic and JARVIS opens a timed full-screen **MCQ Practice Quiz** (instant grading, explanations, retry-missed, coaching) or builds **Anki Flashcard Decks** (`.apkg`, `.tsv`, and interactive HTML).
- **Silent University Portal, Gmail & Telegram Assistant:** Checks exam dates, bookings, and course materials (automatically downloading lecture PDFs into one folder), triages unread Gmail, and summarizes Telegram chats — keeping logins local in `~/.jarvis-os/browser_profile` with zero password storage.
- **Works Free — Even Without an OpenRouter Key:** Pick **any 1** of 3 AI brain paths right inside the HUD wizard (no `.env` editing):
  1. **Free Cloud Model Swarm ($0):** Paste a free [OpenRouter](https://openrouter.ai/keys) key (plus optional free Groq / Cerebras keys) inside the HUD to unlock 20+ free coding, web search & vision models with automatic failover.
  2. **Your Existing AI Subscription (No API Key):** Already pay for **Claude Pro**, **ChatGPT Plus/Pro**, or **Gemini Pro**? Sign in once via official browser OAuth (`claude`, `codex`, or `agy`) — JARVIS automatically routes chat, coding, web lookups, and portal tasks through it.
  3. **100% Offline Local AI (Ollama):** Install [Ollama](https://ollama.com/download) and run `ollama pull qwen2.5-coder:7b` for completely private, offline coding and tools.
- **Hands-Free Voice, Acoustic Wake & Local Face ID:** Offline English speech-to-text, British neural TTS (`en-GB-RyanNeural`), personal calibration for **Double-Clap** wake & **Finger-Snap** sleep, and offline 128-D **OpenCV YuNet + SFace** biometric lock + backup PIN.

---

## Live HUD Walkthrough

![JARVIS OS Walkthrough Preview](docs/demo/preview.gif)

[Watch full-resolution HD video (`docs/demo/onboarding.mp4`)](docs/demo/onboarding.mp4)

### Zero-Config Brain Onboarding Wizard

Connect a free OpenRouter/Groq/Cerebras key, link your existing Claude/ChatGPT/Gemini subscription, or detect local Ollama models directly inside the HUD — zero terminal or `.env` editing required.

![Connect Your AI Brain Onboarding Wizard](docs/screenshots/brain-onboarding.png)

### Grouped Model Picker & Effort Slider

Switch seamlessly across **Auto-Pool**, **Claude / ChatGPT / Gemini Pro** subscriptions, **OpenRouter**, **Groq / Cerebras**, and **Local Ollama** models, with a smooth scrubbable `Low / Medium / High / XHigh` effort slider.

![Grouped Model Picker with Effort Slider](docs/screenshots/model-picker.png)

### Interactive Study Modal (MCQs & Flashcards)

Practice with live timer, instant grading, explanations, weak-topic breakdown, and AI coaching right inside JARVIS.

![Interactive MCQ Study Modal](docs/screenshots/interactive-study.png)

### 40+ Armed Local & Web Tools + Agent Skills

Inspect every registered tool, load open-source `SKILL.md` workflows from `~/.jarvis-os/skills/`, and audit every action in real time.

![Tools and Agent Skills Panel](docs/screenshots/tools-skills.png)

---

## Architecture

```text
User (Native Desktop App / HUD / Hands-Free Voice / Acoustic Wake / CLI / Telegram)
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

## CLI Reference (For Terminal Users)

```bash
jarvis ui                               # Launch the Desktop Floating HUD
jarvis ui --compact                     # Compact always-on-top command bar
jarvis setup                            # Interactive terminal setup wizard
jarvis doctor                           # Check AI brains, Ollama & optional modules
jarvis models                           # List all active models
jarvis chat                             # Interactive terminal chat
jarvis run "Generate 10 MCQs from ~/Downloads/lecture4.pdf"
jarvis wake-daemon --install-autostart  # Linux systemd Double-Clap / 'Hey Jarvis' wake service
jarvis voice                            # Terminal voice loop
jarvis telegram-bot                     # Remote-control your laptop from Telegram
```

---

## Extending JARVIS with Plugins & Skills

- **Custom Python Tool Plugins:** Drop any `.py` file into `~/.jarvis-os/plugins/` exposing `register(registry, context)` to add new tools (Notion, Obsidian, Google Calendar, custom scrapers) — loaded automatically on startup.
- **Open-Source `SKILL.md` Workflows:** Place modular `SKILL.md` workflows under `~/.jarvis-os/skills/` (or install them from the HUD Skills tab); JARVIS injects matching skills on demand via progressive disclosure.

---

## Security, Privacy & Safety

- **Local-first data:** Conversations, memories, audit logs (`~/.jarvis-os/jarvis.db`), browser cookies (`~/.jarvis-os/browser_profile`), and Face ID embeddings stay strictly on your machine and are excluded by `.gitignore`.
- **Safe default execution mode:** Fresh installs default to `JARVIS_EXECUTION_MODE=smart` (auto-runs safe study/search/read actions and asks before risky shell/send commands); power users can switch to `autopilot` or `strict` anytime.
- **Biometric lock & destructive command guard:** When Face ID is enrolled, every new HUD launch starts locked until verified via camera or backup PIN. Critical power/destructive commands require explicit confirmation in the current message.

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

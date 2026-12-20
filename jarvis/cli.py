"""Rich CLI entrypoint for Jarvis OS."""

from __future__ import annotations

import asyncio
import importlib
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from jarvis.config import load_settings
from jarvis.server import JarvisRuntime, _target_env_file, _upsert_env_vars
from jarvis.ui.launcher import find_available_port, launch_desktop_hud
from jarvis.voice import VoiceEngine
from jarvis.wake_daemon import install_autostart, run_wake_daemon, service_status, uninstall_autostart

app = typer.Typer(help="JARVIS OS — Autonomous local assistant powered by all free OpenRouter models.")
console = Console()


def _make_cli_event_printer():
    def _on_event(ev: dict) -> None:
        etype = ev.get("type")
        if etype == "model_selected":
            console.print(
                f"[dim]⚡ Model: {ev.get('model')} ({ev.get('mode')})[/dim]"
            )
        elif etype == "model_fallback":
            console.print(
                f"[yellow]↻ Failover from {ev.get('model')} ({ev.get('status')}): {ev.get('reason')}[/yellow]"
            )
        elif etype == "tool_call":
            console.print(
                f"[cyan]🔧 [{ev.get('step')}] {ev.get('tool')}[/cyan] [dim]{ev.get('arguments')}[/dim]"
            )
        elif etype == "tool_result":
            icon = "[green]✓[/green]" if ev.get("ok") else "[red]✗[/red]"
            preview = str(ev.get("output", "")).splitlines()[0:3]
            console.print(f"   {icon} [dim]{' | '.join(preview)[:180]}[/dim]")

    return _on_event


@app.command()
def ui(
    compact: bool = typer.Option(False, "--compact", "-c", help="Launch as a compact floating command bar."),
    no_open: bool = typer.Option(False, "--no-open", help="Run server without opening a window."),
    port: Optional[int] = typer.Option(None, "--port", "-p", help="Override local HTTP port."),
) -> None:
    """Launch the Jarvis Desktop Floating HUD & local API server."""
    settings = load_settings()
    if port:
        settings.port = port
    actual_port = find_available_port(settings.host, settings.port)
    if actual_port != settings.port:
        console.print(
            f"[yellow]Port {settings.port} is already in use — using free port {actual_port} instead.[/yellow]"
        )
        settings.port = actual_port
    console.print(
        Panel.fit(
            f"[bold cyan]JARVIS OS HUD[/bold cyan]\n"
            f"URL: [underline]http://{settings.host}:{settings.port}[/underline]\n"
            f"Mode: [yellow]{settings.execution_mode}[/yellow] | OS: [green]{settings.os_name}[/green]",
            border_style="cyan",
        )
    )
    launch_desktop_hud(settings=settings, compact=compact, open_window=not no_open)


@app.command()
def run(
    prompt: str = typer.Argument(..., help="Command for Jarvis to execute autonomously."),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Pin a specific free OpenRouter model."),
    session: str = typer.Option("cli-oneshot", "--session", "-s", help="Session ID."),
) -> None:
    """Run a single autonomous command from the terminal."""

    async def _run() -> None:
        runtime = JarvisRuntime()
        await runtime.startup()
        try:
            res = await runtime.agent.run_turn(
                user_input=prompt,
                session_id=session,
                pinned_model=model,
                on_event=_make_cli_event_printer(),
            )
            console.print(
                Panel(
                    Markdown(res.reply),
                    title=f"JARVIS ({res.model_used} • {res.steps_taken} step(s))",
                    border_style="bright_cyan",
                )
            )
        finally:
            await runtime.shutdown()

    asyncio.run(_run())


@app.command()
def chat(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Pin a specific free model."),
    session: str = typer.Option("cli-chat", "--session", "-s", help="Session ID."),
) -> None:
    """Start an interactive terminal session with Jarvis."""

    async def _loop() -> None:
        runtime = JarvisRuntime()
        await runtime.startup()
        pool = runtime.llm_pool.get_pool_status()
        console.print(
            Panel.fit(
                f"[bold cyan]JARVIS OS Interactive Shell[/bold cyan]\n"
                f"Discovered [green]{pool['total_free_models']}[/green] free OpenRouter models "
                f"([cyan]{pool['tool_capable_models']}[/cyan] tool-capable)\n"
                f"Type 'exit' to quit, '/models' to inspect pool, '/clear' to reset chat.",
                border_style="cyan",
            )
        )
        try:
            while True:
                try:
                    user_in = console.input("[bold bright_cyan]You › [/bold bright_cyan]").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not user_in:
                    continue
                if user_in.lower() in ("exit", "quit", "/exit"):
                    break
                if user_in == "/clear":
                    runtime.memory.clear_session(session)
                    console.print("[dim]Session cleared.[/dim]")
                    continue
                if user_in == "/models":
                    st = runtime.llm_pool.get_pool_status()
                    console.print(
                        f"Healthy: {st['healthy_models']}/{st['total_free_models']} | Last used: {st['last_used_model']}"
                    )
                    continue
                try:
                    res = await runtime.agent.run_turn(
                        user_input=user_in,
                        session_id=session,
                        pinned_model=model,
                        on_event=_make_cli_event_printer(),
                    )
                    console.print(
                        Panel(
                            Markdown(res.reply),
                            title=f"JARVIS ({res.model_used})",
                            border_style="cyan",
                        )
                    )
                except Exception as exc:
                    console.print(f"[red]Error:[/red] {exc}")
        finally:
            await runtime.shutdown()

    asyncio.run(_loop())


@app.command()
def models(
    refresh: bool = typer.Option(True, "--refresh/--cached", help="Fetch live free models from OpenRouter."),
    limit: int = typer.Option(40, "--limit", "-n", help="Max models to display."),
) -> None:
    """List every live $0 free model discovered on OpenRouter."""

    async def _show() -> None:
        runtime = JarvisRuntime()
        await runtime.llm_pool.refresh_models(force=refresh)
        status = runtime.llm_pool.get_pool_status()
        table = Table(
            title=f"OpenRouter Free Models Pool ({status['total_free_models']} total, {status['tool_capable_models']} tool-capable)"
        )
        table.add_column("Model ID", style="cyan")
        table.add_column("Context", justify="right")
        table.add_column("Tools", justify="center")
        table.add_column("Vision", justify="center")
        table.add_column("Reason", justify="center")
        table.add_column("Score", justify="right", style="green")

        for m in status["models"][:limit]:
            table.add_row(
                m["id"],
                f"{m['context_length'] // 1000}k",
                "✓" if m["supports_tools"] else "-",
                "✓" if m["supports_vision"] else "-",
                "✓" if m["supports_reasoning"] else "-",
                str(m["quality_score"]),
            )
        console.print(table)
        await runtime.shutdown()

    asyncio.run(_show())


@app.command()
def voice(
    session: str = typer.Option("voice-session", "--session", "-s"),
    speak_replies: bool = typer.Option(True, "--speak/--silent", help="Read replies aloud via TTS."),
) -> None:
    """Hands-free voice command loop using local microphone + TTS."""

    async def _voice_loop() -> None:
        runtime = JarvisRuntime()
        await runtime.startup()
        engine = VoiceEngine(runtime.settings)
        console.print("[bold cyan]🎙️ Jarvis Voice Mode active. Press Ctrl+C to stop.[/bold cyan]")
        try:
            while True:
                console.print("[dim]Listening...[/dim]")
                try:
                    heard = await asyncio.to_thread(engine.listen_once)
                except Exception as exc:
                    console.print(f"[yellow]Voice notice:[/yellow] {exc}")
                    break
                if not heard:
                    continue
                console.print(f"[bold]Heard:[/bold] {heard}")
                if heard.lower() in ("stop jarvis", "exit", "quit"):
                    break
                res = await runtime.agent.run_turn(
                    user_input=heard,
                    session_id=session,
                    on_event=_make_cli_event_printer(),
                )
                console.print(Panel(Markdown(res.reply), title=f"JARVIS ({res.model_used})"))
                if speak_replies:
                    await engine.speak(res.reply)
        finally:
            await runtime.shutdown()

    asyncio.run(_voice_loop())


@app.command("wake-daemon")
def wake_daemon(
    claps_only: bool = typer.Option(
        False,
        "--claps-only",
        help="Ultra-lightweight mode: listen for Double-Clap only (no local STT model loaded).",
    ),
    compact: bool = typer.Option(False, "--compact", "-c", help="Launch HUD in compact floating bar mode."),
    install: bool = typer.Option(
        False,
        "--install-autostart",
        help="Register JARVIS Wake Daemon to start automatically on OS login.",
    ),
    uninstall: bool = typer.Option(
        False,
        "--uninstall-autostart",
        help="Remove JARVIS Wake Daemon from OS login autostart.",
    ),
    status: bool = typer.Option(
        False,
        "--status",
        help="Check status of the background jarvis-wake systemd service.",
    ),
) -> None:
    """Always-on OS background listener: Double-Clap or say 'Hey Jarvis' to summon the HUD anytime."""
    settings = load_settings()
    if status:
        console.print(service_status())
        return
    if install:
        path = install_autostart(settings, claps_only=claps_only, start_now=True)
        console.print(f"[green]Installed & started OS background wake service:[/green] {path}")
        console.print("[dim]Running silently in background now + auto-starts on every boot. Check with: jarvis wake-daemon --status[/dim]")
        return
    if uninstall:
        removed = uninstall_autostart(settings)
        console.print(
            "[green]Removed JARVIS Wake Daemon from OS autostart.[/green]"
            if removed
            else "[yellow]No autostart entry was installed.[/yellow]"
        )
        return

    console.print(
        Panel.fit(
            f"[bold cyan]JARVIS OS WAKE DAEMON[/bold cyan]\n"
            f"Triggers: [green]Double-Clap (👏 👏)[/green]"
            + ("" if claps_only else " + [cyan]\"Hey Jarvis\" (Local Parakeet v2 EN)[/cyan]")
            + "\nPress Ctrl+C to stop.",
            border_style="cyan",
        )
    )
    try:
        run_wake_daemon(
            settings=settings,
            claps_only=claps_only,
            compact=compact,
            on_status=lambda msg: console.print(f"[cyan][wake][/cyan] {msg}"),
        )
    except KeyboardInterrupt:
        console.print("\n[dim]Wake daemon stopped.[/dim]")


@app.command("telegram-bot")
def telegram_bot() -> None:
    """Control your laptop remotely from Telegram using TELEGRAM_BOT_TOKEN."""

    async def _poll() -> None:
        runtime = JarvisRuntime()
        token = runtime.settings.telegram_bot_token
        allowed_chat = runtime.settings.telegram_chat_id
        if not token:
            console.print("[red]Set TELEGRAM_BOT_TOKEN (and TELEGRAM_CHAT_ID) in .env first.[/red]")
            raise typer.Exit(1)

        await runtime.startup()
        base = f"https://api.telegram.org/bot{token}"
        offset = 0
        console.print("[bold cyan]✈️ Jarvis Telegram Remote Bridge online. Listening for commands...[/bold cyan]")
        try:
            async with httpx.AsyncClient(timeout=40.0) as client:
                while True:
                    resp = await client.get(
                        f"{base}/getUpdates",
                        params={"timeout": 25, "offset": offset},
                    )
                    for upd in resp.json().get("result", []):
                        offset = upd["update_id"] + 1
                        msg = upd.get("message") or {}
                        chat_id = str(msg.get("chat", {}).get("id", ""))
                        text = (msg.get("text") or "").strip()
                        if not text:
                            continue
                        if allowed_chat and chat_id != str(allowed_chat):
                            continue
                        console.print(f"[cyan]Telegram ({chat_id}):[/cyan] {text}")
                        try:
                            res = await runtime.agent.run_turn(
                                user_input=text,
                                session_id=f"tg-{chat_id}",
                                on_event=_make_cli_event_printer(),
                            )
                            reply = f"[{res.model_used}]\n{res.reply}"[:4000]
                        except Exception as exc:
                            reply = f"Error: {exc}"
                        await client.post(
                            f"{base}/sendMessage",
                            json={"chat_id": chat_id, "text": reply},
                        )
        finally:
            await runtime.shutdown()

    asyncio.run(_poll())


@app.command()
def setup() -> None:
    """Interactive terminal setup wizard (OpenRouter is optional if you use Subscriptions or Ollama)."""

    async def _wizard() -> None:
        runtime = JarvisRuntime()
        await runtime.llm_pool.refresh_ollama_models(force=True)
        brains_st = runtime.brain_manager.status()
        conn_subs = list(brains_st.get("connected_subscriptions") or [])

        table = Table(title="JARVIS OS — AI Brain Setup")
        table.add_column("Brain Path", style="cyan")
        table.add_column("Status")
        table.add_column("Notes")
        table.add_row(
            "OpenRouter Cloud Swarm ($0)",
            "[green]Configured[/green]" if runtime.settings.has_openrouter_key else "[yellow]Not Set[/yellow]",
            "20+ free coding/web/vision models — https://openrouter.ai/keys",
        )
        table.add_row(
            "Groq / Cerebras Fast Lanes",
            "[green]Configured[/green]" if runtime.settings.has_fast_lane_key else "[dim]Optional[/dim]",
            "GROQ_API_KEY / CEREBRAS_API_KEY for 300-1500 tok/s free tier",
        )
        table.add_row(
            "Subscription CLIs (No Key)",
            f"[green]{', '.join(conn_subs)}[/green]" if conn_subs else "[dim]None logged in[/dim]",
            "Connect Claude / ChatGPT / Gemini Pro via browser OAuth in the HUD",
        )
        table.add_row(
            "Local Ollama (Offline)",
            f"[green]{len(runtime.llm_pool.ollama_models)} model(s)[/green]"
            if runtime.llm_pool.ollama_models
            else ("[yellow]Running (no models)[/yellow]" if runtime.llm_pool.ollama_available else "[dim]Offline[/dim]"),
            f"{runtime.settings.ollama_base_url} (e.g. ollama pull qwen2.5-coder:7b)",
        )
        console.print(table)

        or_in = typer.prompt(
            "Paste a free OPENROUTER_API_KEY (press Enter to skip if using Subscriptions/Ollama or HUD wizard)",
            default="",
            hide_input=True,
            show_default=False,
        ).strip()
        if or_in:
            _upsert_env_vars(_target_env_file(runtime.settings), {"OPENROUTER_API_KEY": or_in})
            console.print("[green]Saved OPENROUTER_API_KEY to .env![/green]")
        else:
            console.print("[dim]Skipped — you can paste keys or connect Claude/ChatGPT/Gemini right inside the HUD.[/dim]")

        console.print("\n[bold cyan]Run 'jarvis ui' to open the HUD![/bold cyan]")
        await runtime.shutdown()

    asyncio.run(_wizard())


@app.command()
def doctor() -> None:
    """Check Jarvis setup, AI brains (OpenRouter, Subscriptions, Ollama), and optional extras."""

    async def _check() -> None:
        runtime = JarvisRuntime()
        await runtime.llm_pool.refresh_models(force=True)
        await runtime.llm_pool.refresh_ollama_models(force=True)
        st = runtime.llm_pool.get_pool_status()
        brains_st = runtime.brain_manager.status()
        conn_subs = list(brains_st.get("connected_subscriptions") or [])

        table = Table(title="Jarvis OS Diagnostics")
        table.add_column("Component", style="cyan")
        table.add_column("Status")
        table.add_column("Notes")

        table.add_row("OS", runtime.settings.os_name, f"Data dir: {runtime.settings.data_dir}")
        table.add_row(
            "OpenRouter API Key",
            "[green]Configured[/green]" if runtime.settings.has_openrouter_key else "[yellow]Optional / Missing[/yellow]",
            "Paste inside HUD ('Connect AI Brain') or run 'jarvis setup'",
        )
        table.add_row(
            "Subscription Brains",
            f"[green]{', '.join(conn_subs)}[/green]" if conn_subs else "[dim]None connected[/dim]",
            "claude / codex / gemini CLIs work for chat & coding with no API key",
        )
        table.add_row(
            "Local Ollama",
            f"[green]{len(runtime.llm_pool.ollama_models)} model(s)[/green]"
            if runtime.llm_pool.ollama_models
            else ("[yellow]Running (0 models)[/yellow]" if runtime.llm_pool.ollama_available else "[dim]Offline[/dim]"),
            runtime.settings.ollama_base_url,
        )
        table.add_row(
            "Active Model Pool",
            f"[green]{st['total_free_models']} models[/green]" if st["total_free_models"] else "[yellow]0 models[/yellow]",
            f"{st['tool_capable_models']} tool-capable, {st['vision_models']} vision-capable",
        )
        table.add_row(
            "Execution Mode",
            f"[yellow]{runtime.settings.execution_mode}[/yellow]",
            f"{len(runtime.registry.list_tools())} tools registered",
        )
        for mod, label, install in [
            ("playwright", "Playwright Browser", r"pip install '.\[browser]' && playwright install chromium"),
            ("pyautogui", "Desktop GUI Control", r"pip install '.\[desktop]'"),
            ("webview", "Native Floating Window", r"pip install '.\[desktop]'"),
            ("speech_recognition", "Local Voice STT", r"pip install '.\[voice]' (HUD mic works without it)"),
            ("edge_tts", "Neural Voice TTS", r"pip install '.\[voice]'"),
            ("telethon", "Telegram User Client", r"pip install '.\[comms]'"),
            ("genanki", "Anki .apkg Export", r"pip install '.\[comms]' (.tsv + HTML always work)"),
        ]:
            ok = importlib.util.find_spec(mod) is not None
            table.add_row(label, "[green]Installed[/green]" if ok else "[dim]Optional[/dim]", "" if ok else install)

        console.print(table)
        await runtime.shutdown()

    asyncio.run(_check())


if __name__ == "__main__":
    app()

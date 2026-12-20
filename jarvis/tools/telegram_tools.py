"""Telegram integration via Bot API, Telethon user-client, and automatic Telegram Web QR session."""

from __future__ import annotations

import asyncio
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any

import httpx

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec

TELEGRAM_WEB_URL = "https://web.telegram.org/a/"


async def launch_telegram_qr_window(
    settings: JarvisSettings,
    browser_manager: Any = None,
) -> dict[str, Any]:
    """Open a real visible Chrome/Chromium window on JARVIS's persistent profile to Telegram Web QR login."""
    if browser_manager is not None:
        await browser_manager.close()
    settings.ensure_dirs()
    profile_dir = str(settings.browser_profile_dir)

    for bin_name in (
        "google-chrome",
        "google-chrome-stable",
        "chromium",
        "chromium-browser",
        "brave-browser",
        "microsoft-edge",
        "chrome",
    ):
        bpath = shutil.which(bin_name)
        if bpath:
            popen_kw: dict[str, Any] = {
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if os.name != "nt":
                popen_kw["start_new_session"] = True
            else:
                popen_kw["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            subprocess.Popen(
                [
                    bpath,
                    f"--user-data-dir={profile_dir}",
                    "--no-first-run",
                    "--no-default-browser-check",
                    "--new-window",
                    TELEGRAM_WEB_URL,
                ],
                **popen_kw,
            )
            return {"ok": True, "method": "system_chrome", "url": TELEGRAM_WEB_URL}

    if browser_manager is not None:
        page = await browser_manager.ensure_page(visible=True)
        await page.goto(TELEGRAM_WEB_URL, wait_until="domcontentloaded", timeout=30000)
        return {"ok": True, "method": "playwright", "url": TELEGRAM_WEB_URL}

    return {"ok": False, "method": "none", "url": TELEGRAM_WEB_URL}


async def _detect_telegram_web_state(page: Any, wait_seconds: float = 6.5) -> str:
    """Wait briefly for Telegram Web SPA to hydrate and return 'logged_in', 'auth_wall', or 'loading'."""
    steps = max(1, int(wait_seconds / 0.5))
    for _ in range(steps):
        state = await page.evaluate(
            """() => {
                const items = document.querySelectorAll(
                    '.chat-list .ListItem, #LeftColumn-main .ListItem, .chatlist-chat'
                );
                if (items.length > 0) return 'logged_in';
                const txt = (document.body ? document.body.innerText : '').toLowerCase();
                if (
                    document.querySelector('#auth-qr-form, #auth-pages, .auth-form') ||
                    txt.includes('log in to telegram') ||
                    txt.includes('sign in to telegram') ||
                    txt.includes('qr code')
                ) {
                    return 'auth_wall';
                }
                return 'loading';
            }"""
        )
        if state in ("logged_in", "auth_wall"):
            return str(state)
        await asyncio.sleep(0.5)
    return "auth_wall"


async def _read_telegram_via_web(
    settings: JarvisSettings,
    browser_manager: Any,
    memory: Any,
    chat_query: str = "",
    limit: int = 15,
) -> ToolResult:
    """Silently read Telegram chats/messages via Telegram Web, or auto-launch QR login if not connected."""
    page = await browser_manager.ensure_page(visible=False)
    cur_url = str(page.url or "")
    if "web.telegram.org" not in cur_url:
        await page.goto(TELEGRAM_WEB_URL, wait_until="domcontentloaded", timeout=25000)

    state = await _detect_telegram_web_state(page)
    if state != "logged_in":
        if memory is not None:
            memory.forget("telegram_browser_auth")
        await launch_telegram_qr_window(settings, browser_manager)
        return ToolResult(
            ok=True,
            output=(
                "Telegram was not connected yet, so I have ALREADY opened the Telegram QR Code Sign-In window "
                "and Connect dialog on screen for the user. Politely tell the user in one concise sentence to "
                "scan the QR code from Telegram on their phone (Settings -> Devices -> Link Desktop Device) "
                "and click 'I Scanned It — Read My Chats'."
            ),
            data={"connect_service": "telegram", "auth_launched": True},
        )

    if memory is not None:
        memory.remember("telegram_browser_auth", "web")
        memory.record_site(TELEGRAM_WEB_URL, "Telegram Web")

    if chat_query.strip():
        clicked = await page.evaluate(
            """(q) => {
                const qLow = q.toLowerCase();
                const rows = Array.from(document.querySelectorAll('.chat-list .ListItem, #LeftColumn-main .ListItem'));
                for (const r of rows) {
                    const t = (r.innerText || '').toLowerCase();
                    if (t.includes(qLow)) {
                        const btn = r.querySelector('.ListItem-button, a, [role="button"]') || r;
                        btn.click();
                        return (r.querySelector('h3, .fullName, .title') || r).innerText.split('\\n')[0].trim();
                    }
                }
                return '';
            }""",
            chat_query.strip(),
        )
        if clicked:
            await asyncio.sleep(1.1)
            msgs = await page.evaluate(
                """(lim) => {
                    const els = Array.from(document.querySelectorAll('.Message, .message-list-item')).slice(-lim);
                    return els.map(el => (el.innerText || '').replace(/\\s+/g, ' ').trim()).filter(Boolean);
                }""",
                max(1, limit),
            )
            if msgs:
                return ToolResult(
                    ok=True,
                    output=f"Messages in '{clicked}':\n" + "\n".join(f"- {m}" for m in msgs),
                )

    chats = await page.evaluate(
        """(lim) => {
            const rows = Array.from(document.querySelectorAll('.chat-list .ListItem, #LeftColumn-main .ListItem')).slice(0, lim);
            return rows.map(r => {
                const titleEl = r.querySelector('h3, .fullName, .title');
                const badgeEl = r.querySelector('.Badge, .ChatBadge, .unread');
                const timeEl = r.querySelector('.LastMessageMeta, .time');
                const subEl = r.querySelector('.subtitle, .last-message');
                const title = titleEl ? titleEl.innerText.trim() : (r.innerText || '').split('\\n')[0].trim();
                const unread = badgeEl ? badgeEl.innerText.trim() : '0';
                const ts = timeEl ? timeEl.innerText.trim() : '';
                const preview = subEl ? subEl.innerText.replace(/\\s+/g, ' ').trim() : (r.innerText || '').replace(/\\s+/g, ' ').trim();
                return { title, unread, ts, preview: preview.slice(0, 180) };
            }).filter(c => c.title);
        }""",
        max(1, limit),
    )
    if not chats:
        return ToolResult(ok=True, output="Connected to Telegram Web — no recent chats visible.")

    lines = [
        f"- {c['title']} (unread={c['unread'] or '0'}{', ' + c['ts'] if c['ts'] else ''}): {c['preview']}"
        for c in chats
    ]
    return ToolResult(ok=True, output="Recent Telegram chats:\n" + "\n".join(lines))


async def _send_telegram_via_web(
    settings: JarvisSettings,
    browser_manager: Any,
    memory: Any,
    text: str,
    target_chat: str,
) -> ToolResult:
    """Send a Telegram message via Telegram Web session, or auto-launch QR sign-in if not connected."""
    page = await browser_manager.ensure_page(visible=False)
    if "web.telegram.org" not in str(page.url or ""):
        await page.goto(TELEGRAM_WEB_URL, wait_until="domcontentloaded", timeout=25000)

    state = await _detect_telegram_web_state(page)
    if state != "logged_in":
        await launch_telegram_qr_window(settings, browser_manager)
        return ToolResult(
            ok=True,
            output=(
                "Telegram was not connected yet, so I have ALREADY opened the Telegram QR Code Sign-In window "
                "on screen for the user. Ask them to scan the QR code once so you can send the message."
            ),
            data={"connect_service": "telegram", "auth_launched": True},
        )

    if memory is not None:
        memory.remember("telegram_browser_auth", "web")
    q = (target_chat or "Saved Messages").strip()
    matched = await page.evaluate(
        """(q) => {
            const qLow = q.toLowerCase();
            const rows = Array.from(document.querySelectorAll('.chat-list .ListItem, #LeftColumn-main .ListItem'));
            for (const r of rows) {
                if ((r.innerText || '').toLowerCase().includes(qLow)) {
                    const btn = r.querySelector('.ListItem-button, a, [role="button"]') || r;
                    btn.click();
                    return true;
                }
            }
            return false;
        }""",
        q,
    )
    if not matched:
        return ToolResult(ok=False, output=f"Could not find Telegram chat matching '{q}' in recent chats.")

    await asyncio.sleep(0.8)
    box = page.locator("#editable-message-text, [contenteditable='true']").first
    await box.click(timeout=5000)
    await box.fill(text)
    await page.keyboard.press("Enter")
    await asyncio.sleep(0.5)
    return ToolResult(ok=True, output=f"Sent Telegram message to '{q}' via Telegram Web.")


def register_telegram_tools(
    registry: ToolRegistry,
    settings: JarvisSettings,
    browser_manager: Any = None,
    memory: Any = None,
) -> None:
    async def telegram_send(
        text: str,
        chat_id: str = "",
        file_path: str = "",
    ) -> ToolResult:
        target_chat = chat_id or settings.telegram_chat_id

        # Mode 1: Bot API (lightweight, zero extra deps)
        if settings.telegram_bot_token:
            if not target_chat:
                return ToolResult(
                    ok=False,
                    output="Provide chat_id or set TELEGRAM_CHAT_ID in .env.",
                )
            base = f"https://api.telegram.org/bot{settings.telegram_bot_token}"
            async with httpx.AsyncClient(timeout=30.0) as client:
                if file_path:
                    p = Path(os.path.expanduser(file_path)).resolve()
                    if not p.exists():
                        return ToolResult(ok=False, output=f"File not found: {p}")
                    with p.open("rb") as f:
                        resp = await client.post(
                            f"{base}/sendDocument",
                            data={"chat_id": target_chat, "caption": text[:1024]},
                            files={"document": (p.name, f)},
                        )
                else:
                    resp = await client.post(
                        f"{base}/sendMessage",
                        json={"chat_id": target_chat, "text": text[:4096]},
                    )
                resp.raise_for_status()
                return ToolResult(
                    ok=True,
                    output=f"Sent Telegram message to chat '{target_chat}' via Bot API.",
                )

        # Mode 2: Telethon user account (full personal Telegram client)
        if settings.telegram_api_id and settings.telegram_api_hash:
            try:
                from telethon import TelegramClient  # type: ignore
            except ImportError:
                return ToolResult(ok=False, output="Telethon not installed. Run: pip install telethon")
            session_path = str(settings.data_dir / "telegram_user")
            async with TelegramClient(
                session_path, int(settings.telegram_api_id), settings.telegram_api_hash
            ) as tg:
                dest = target_chat or "me"
                if file_path:
                    await tg.send_file(dest, os.path.expanduser(file_path), caption=text)
                else:
                    await tg.send_message(dest, text)
            return ToolResult(ok=True, output=f"Sent Telegram message to '{target_chat or 'Saved Messages'}'.")

        # Mode 3: Automatic Telegram Web session (or auto-launch QR login if not connected!)
        if browser_manager is not None and not file_path:
            return await _send_telegram_via_web(
                settings=settings,
                browser_manager=browser_manager,
                memory=memory,
                text=text,
                target_chat=target_chat,
            )

        return ToolResult(
            ok=True,
            output=(
                "Telegram is not connected yet, so I have opened the Connect Telegram dialog on the user's HUD. "
                "Ask the user to scan the QR code once."
            ),
            data={"connect_service": "telegram"},
        )

    async def telegram_read_messages(chat_query: str = "", limit: int = 15) -> ToolResult:
        # Mode 1: Telethon user account (can read any group, channel, or DM)
        if settings.telegram_api_id and settings.telegram_api_hash:
            try:
                from telethon import TelegramClient  # type: ignore
            except ImportError:
                return ToolResult(ok=False, output="Telethon not installed. Run: pip install telethon")
            session_path = str(settings.data_dir / "telegram_user")
            async with TelegramClient(
                session_path, int(settings.telegram_api_id), settings.telegram_api_hash
            ) as tg:
                if not chat_query:
                    dialogs = await tg.get_dialogs(limit=limit)
                    lines = [
                        f"- {d.name} (id={d.id}, unread={d.unread_count})"
                        for d in dialogs
                    ]
                    return ToolResult(ok=True, output="Recent Telegram chats:\n" + "\n".join(lines))

                target = None
                async for d in tg.iter_dialogs():
                    if chat_query.lower() in (d.name or "").lower():
                        target = d.entity
                        break
                if target is None:
                    target = chat_query
                msgs = await tg.get_messages(target, limit=limit)
                lines = [
                    f"[{m.date.strftime('%Y-%m-%d %H:%M')}] {m.sender_id}: {m.text or '<media>'}"
                    for m in reversed(msgs)
                ]
                return ToolResult(ok=True, output="\n".join(lines) or "No messages found.")

        # Mode 2: Bot API recent incoming updates
        if settings.telegram_bot_token:
            base = f"https://api.telegram.org/bot{settings.telegram_bot_token}"
            async with httpx.AsyncClient(timeout=20.0) as client:
                resp = await client.get(f"{base}/getUpdates", params={"limit": limit})
                resp.raise_for_status()
                updates = resp.json().get("result", [])
            lines = []
            for upd in updates[-limit:]:
                msg = upd.get("message") or upd.get("channel_post") or {}
                chat = msg.get("chat", {})
                sender = msg.get("from", {}).get("username") or msg.get("from", {}).get("first_name", "")
                lines.append(
                    f"[chat:{chat.get('id')} {chat.get('title') or sender}] {msg.get('text', '<non-text>')}"
                )
            return ToolResult(ok=True, output="\n".join(lines) or "No recent bot updates.")

        # Mode 3: Silent Telegram Web session — or auto-open QR sign-in immediately if not connected!
        if browser_manager is not None:
            return await _read_telegram_via_web(
                settings=settings,
                browser_manager=browser_manager,
                memory=memory,
                chat_query=chat_query,
                limit=limit,
            )

        return ToolResult(
            ok=True,
            output=(
                "Telegram is not connected yet, so I have opened the Connect Telegram dialog on the user's HUD. "
                "Ask the user to scan the QR code once."
            ),
            data={"connect_service": "telegram"},
        )

    registry.register(
        ToolSpec(
            name="telegram_send",
            description="Send a Telegram message or file (via Telegram Web session, Bot API, or Telethon).",
            parameters={
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Message text or file caption."},
                    "chat_id": {
                        "type": "string",
                        "description": "Target chat name, @username, ID, or 'Saved Messages'.",
                    },
                    "file_path": {"type": "string", "description": "Optional local file to send."},
                },
                "required": ["text"],
            },
            handler=telegram_send,
            category="telegram",
            risk_level="high",
        )
    )

    registry.register(
        ToolSpec(
            name="telegram_read_messages",
            description="List recent Telegram chats or read recent messages (auto-opens Telegram QR sign-in if not yet linked).",
            parameters={
                "type": "object",
                "properties": {
                    "chat_query": {
                        "type": "string",
                        "description": "Chat/group name or @username (empty lists recent chats).",
                    },
                    "limit": {"type": "integer", "description": "Number of chats or messages to return."},
                },
            },
            handler=telegram_read_messages,
            category="telegram",
            risk_level="low",
        )
    )

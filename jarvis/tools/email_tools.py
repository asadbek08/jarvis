"""IMAP/SMTP Email reading, searching, and sending tools."""

from __future__ import annotations

import email
import imaplib
import mimetypes
import os
import smtplib
from email.header import decode_header
from email.message import EmailMessage
from pathlib import Path
from typing import Any

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec


def _decode_mime_words(value: str | None) -> str:
    if not value:
        return ""
    parts = decode_header(value)
    decoded = []
    for text, charset in parts:
        if isinstance(text, bytes):
            decoded.append(text.decode(charset or "utf-8", errors="replace"))
        else:
            decoded.append(str(text))
    return "".join(decoded)


def _extract_email_body(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            ctype = part.get_content_type()
            disp = str(part.get("Content-Disposition") or "")
            if ctype == "text/plain" and "attachment" not in disp:
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        for part in msg.walk():
            if part.get_content_type() == "text/html":
                payload = part.get_payload(decode=True)
                if payload:
                    return payload.decode(part.get_content_charset() or "utf-8", errors="replace")
        return ""
    payload = msg.get_payload(decode=True)
    if payload:
        return payload.decode(msg.get_content_charset() or "utf-8", errors="replace")
    return str(msg.get_payload() or "")


def _parse_gmail_atom_xml(
    xml_text: str,
    limit: int = 10,
    search_query: str = "",
) -> tuple[int, list[str]]:
    """Parse Gmail's authenticated Atom feed (https://mail.google.com/mail/feed/atom)."""
    import xml.etree.ElementTree as ET

    root = ET.fromstring(xml_text)

    def _local(tag: str) -> str:
        return tag.rsplit("}", 1)[-1] if "}" in tag else tag

    def _child_text(elem: Any, name: str) -> str:
        for ch in elem:
            if _local(ch.tag) == name:
                return (ch.text or "").strip()
        return ""

    fullcount_str = _child_text(root, "fullcount")
    fullcount = int(fullcount_str) if fullcount_str.isdigit() else 0
    q_low = (search_query or "").strip().lower()
    items: list[str] = []

    for idx, ch in enumerate(root):
        if _local(ch.tag) != "entry":
            continue
        subj = _child_text(ch, "title") or "(no subject)"
        summary = _child_text(ch, "summary")
        issued = _child_text(ch, "issued") or _child_text(ch, "modified")
        msg_id = _child_text(ch, "id") or str(idx + 1)
        author_name = ""
        author_email = ""
        for sub in ch:
            if _local(sub.tag) == "author":
                author_name = _child_text(sub, "name")
                author_email = _child_text(sub, "email")
                break
        sender = (
            f"{author_name} <{author_email}>".strip()
            if author_name and author_email
            else (author_email or author_name or "Unknown")
        )
        blob = f"{sender} {subj} {summary}".lower()
        if q_low and q_low not in blob:
            continue
        items.append(
            f"ID: {msg_id}\nFrom: {sender}\nDate: {issued}\nSubject: {subj}\nSnippet:\n{summary[:500]}\n---"
        )
        if len(items) >= max(1, limit):
            break
    return fullcount, items


async def _read_gmail_via_browser_session(
    browser_manager: Any,
    limit: int = 10,
    unread_only: bool = False,
    search_query: str = "",
) -> ToolResult:
    """Read Gmail inbox silently via JARVIS's authenticated persistent browser profile."""
    page = await browser_manager.ensure_page(visible=False)
    resp = await page.context.request.get(
        "https://mail.google.com/mail/feed/atom",
        timeout=15000,
    )
    body_text = await resp.text()
    final_url = str(resp.url or "").lower()
    if (
        resp.status in (401, 403)
        or "accounts.google.com" in final_url
        or "<feed" not in body_text[:600].lower()
    ):
        return ToolResult(
            ok=True,
            output=(
                "Gmail session is not signed in yet (or expired), so I have ALREADY opened the Connect Gmail "
                "dialog on the user's HUD. Politely tell the user in one sentence to finish connecting Gmail there."
            ),
            data={"connect_service": "email"},
        )

    fullcount, items = _parse_gmail_atom_xml(
        body_text, limit=limit, search_query=search_query
    )
    if items:
        header = f"Unread inbox count: {fullcount}\n\n"
        return ToolResult(ok=True, output=header + "\n".join(items))
    if unread_only:
        return ToolResult(
            ok=True,
            output="Connected to Gmail inbox — you currently have 0 unread emails.",
        )

    # User asked for recent emails (including read ones) when unread count is 0
    await page.goto(
        "https://mail.google.com/mail/u/0/h/",
        wait_until="domcontentloaded",
        timeout=20000,
    )
    rows = await page.evaluate(
        """(lim) => {
            const trs = Array.from(document.querySelectorAll('table.th tr, tr.zA')).slice(0, lim);
            return trs.map(tr => tr.innerText.replace(/\\s+/g, ' ').trim()).filter(Boolean);
        }""",
        max(1, limit),
    )
    if rows:
        return ToolResult(ok=True, output="\n---\n".join(rows))
    return ToolResult(
        ok=True,
        output=f"Connected to Gmail inbox ({fullcount} unread emails).",
    )


def register_email_tools(
    registry: ToolRegistry,
    settings: JarvisSettings,
    gmail_oauth: Any = None,
    browser_manager: Any = None,
    memory: Any = None,
) -> None:
    def _has_browser_auth() -> bool:
        if browser_manager is None or memory is None:
            return False
        try:
            return bool(memory.all_memories().get("email_browser_auth"))
        except Exception:
            return False

    def _check_creds() -> str | None:
        if gmail_oauth is not None and gmail_oauth.is_connected:
            return None
        if settings.email_address and settings.email_password:
            return None
        return (
            "Gmail is not connected yet. Ask the user to click 'Inbox triage' on the left sidebar "
            "to paste a 16-letter Google App Code or finish Browser Sign-In."
        )

    async def email_list_recent(
        limit: int = 10,
        folder: str = "INBOX",
        unread_only: bool = False,
        search_query: str = "",
    ) -> ToolResult:
        if gmail_oauth is not None and gmail_oauth.is_connected:
            try:
                out = await gmail_oauth.list_messages(
                    limit=limit,
                    folder=folder,
                    unread_only=unread_only,
                    search_query=search_query,
                )
                return ToolResult(ok=True, output=out)
            except Exception as exc:
                return ToolResult(ok=False, output=f"Gmail API error: {exc}")

        if not (settings.email_address and settings.email_password) and _has_browser_auth():
            try:
                return await _read_gmail_via_browser_session(
                    browser_manager=browser_manager,
                    limit=limit,
                    unread_only=unread_only,
                    search_query=search_query,
                )
            except Exception as exc:
                return ToolResult(ok=False, output=f"Gmail browser session read error: {exc}")

        err = _check_creds()
        if err:
            return ToolResult(
                ok=True,
                output=(
                    "Gmail is not connected yet, so I have ALREADY opened the Connect Gmail dialog on the user's HUD. "
                    "Politely tell the user in one concise sentence to finish connecting Gmail there."
                ),
                data={"connect_service": "email"},
            )

        with imaplib.IMAP4_SSL(settings.email_imap_host, settings.email_imap_port) as imap:
            imap.login(settings.email_address, settings.email_password)
            imap.select(folder, readonly=True)

            criteria = []
            if unread_only:
                criteria.append("UNSEEN")
            if search_query:
                safe_q = search_query.replace('"', "")
                criteria.append(f'TEXT "{safe_q}"')
            query_str = " ".join(criteria) if criteria else "ALL"

            status, data = imap.search(None, query_str)
            if status != "OK" or not data or not data[0]:
                if unread_only and not search_query:
                    return ToolResult(
                        ok=True,
                        output=(
                            "Connected to Gmail (IMAP): 0 unread emails in INBOX. "
                            "Call email_list_recent(limit=5, unread_only=False) if the user wants recent already-read emails."
                        ),
                    )
                return ToolResult(ok=True, output="No emails matched the query.")

            ids = data[0].split()[-limit:][::-1]
            messages_out = []
            for msg_id in ids:
                _, msg_data = imap.fetch(msg_id, "(RFC822)")
                if not msg_data or not isinstance(msg_data[0], tuple):
                    continue
                parsed = email.message_from_bytes(msg_data[0][1])
                subj = _decode_mime_words(parsed.get("Subject"))
                sender = _decode_mime_words(parsed.get("From"))
                date = parsed.get("Date", "")
                body = _extract_email_body(parsed).strip().replace("\r", "")
                snippet = body[:500]
                messages_out.append(
                    f"ID: {msg_id.decode()}\nFrom: {sender}\nDate: {date}\nSubject: {subj}\nSnippet:\n{snippet}\n---"
                )
            return ToolResult(ok=True, output="\n".join(messages_out) or "No emails found.")

    async def email_send(
        to: str,
        subject: str,
        body: str,
        attachment_path: str = "",
    ) -> ToolResult:
        if gmail_oauth is not None and gmail_oauth.is_connected:
            try:
                out = await gmail_oauth.send_message(
                    to=to,
                    subject=subject,
                    body=body,
                    attachment_path=attachment_path,
                )
                return ToolResult(ok=True, output=out)
            except Exception as exc:
                return ToolResult(ok=False, output=f"Gmail API send error: {exc}")

        err = _check_creds()
        if err:
            return ToolResult(
                ok=True,
                output=(
                    "Gmail is not connected yet, so I have ALREADY opened the Connect Gmail dialog on the user's HUD. "
                    "Politely tell the user in one concise sentence to finish connecting Gmail there."
                ),
                data={"connect_service": "email"},
            )

        msg = EmailMessage()
        msg["From"] = settings.email_address
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)

        if attachment_path:
            p = Path(os.path.expanduser(attachment_path)).resolve()
            if not p.exists():
                return ToolResult(ok=False, output=f"Attachment not found: {p}")
            mime, _ = mimetypes.guess_type(str(p))
            maintype, subtype = (mime.split("/", 1) if mime else ("application", "octet-stream"))
            msg.add_attachment(
                p.read_bytes(),
                maintype=maintype,
                subtype=subtype,
                filename=p.name,
            )

        with smtplib.SMTP(settings.email_smtp_host, settings.email_smtp_port, timeout=30) as smtp:
            smtp.ehlo()
            smtp.starttls()
            smtp.login(settings.email_address, settings.email_password)
            smtp.send_message(msg)

        return ToolResult(ok=True, output=f"Email sent to {to} with subject '{subject}'.")

    registry.register(
        ToolSpec(
            name="email_list_recent",
            description="Read or search recent emails via IMAP (supports Gmail, Outlook, university mail).",
            parameters={
                "type": "object",
                "properties": {
                    "limit": {"type": "integer", "description": "Number of emails to fetch (default 10)."},
                    "folder": {"type": "string", "description": "IMAP folder (default INBOX)."},
                    "unread_only": {"type": "boolean", "description": "Only return unread messages."},
                    "search_query": {"type": "string", "description": "Optional search keyword."},
                },
            },
            handler=email_list_recent,
            category="email",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="email_send",
            description="Send an email (optionally with an attachment) via SMTP.",
            parameters={
                "type": "object",
                "properties": {
                    "to": {"type": "string", "description": "Recipient email address(es)."},
                    "subject": {"type": "string", "description": "Email subject line."},
                    "body": {"type": "string", "description": "Plain-text email body."},
                    "attachment_path": {"type": "string", "description": "Optional local file path to attach."},
                },
                "required": ["to", "subject", "body"],
            },
            handler=email_send,
            category="email",
            risk_level="high",
        )
    )

"""Official Google Gmail API OAuth2 (PKCE Authorization Code Flow) manager.

Uses zero extra dependencies (pure httpx + Python stdlib) so users can click
'Sign in with Google' right in their normal already-signed-in browser — no App
Password, no separate Chrome profile, no 2FA new-device challenge, and no scraping.
"""

from __future__ import annotations

import base64
import hashlib
import json
import mimetypes
import os
import secrets
import time
import urllib.parse
from email.message import EmailMessage
from pathlib import Path
from typing import Any

import httpx

from jarvis.config import JarvisSettings

GMAIL_SCOPES = (
    "https://www.googleapis.com/auth/gmail.readonly "
    "https://www.googleapis.com/auth/gmail.send"
)
GOOGLE_AUTH_URL = "https://accounts.google.com/o/oauth2/v2/auth"
GOOGLE_TOKEN_URL = "https://oauth2.googleapis.com/token"
GMAIL_API_BASE = "https://gmail.googleapis.com/gmail/v1/users/me"


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _decode_b64url(data: str) -> str:
    if not data:
        return ""
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8", errors="replace")


def _extract_gmail_body(payload: dict[str, Any]) -> str:
    """Recursively extract plain-text (or fallback HTML) body from a Gmail API message payload."""
    mime = str(payload.get("mimeType") or "")
    body_data = (payload.get("body") or {}).get("data")
    if mime == "text/plain" and body_data:
        return _decode_b64url(body_data)

    parts = payload.get("parts") or []
    html_fallback = ""
    for part in parts:
        p_mime = str(part.get("mimeType") or "")
        if p_mime == "text/plain":
            d = (part.get("body") or {}).get("data")
            if d:
                return _decode_b64url(d)
        elif p_mime == "multipart/alternative" or p_mime.startswith("multipart/"):
            nested = _extract_gmail_body(part)
            if nested:
                return nested
        elif p_mime == "text/html" and not html_fallback:
            d = (part.get("body") or {}).get("data")
            if d:
                html_fallback = _decode_b64url(d)

    if body_data:
        return _decode_b64url(body_data)
    return html_fallback


class GmailOAuthManager:
    """Handles Google Cloud OAuth client config, PKCE sign-in, token refresh, and Gmail REST calls."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self.client_path = settings.data_dir / "gmail_oauth_client.json"
        self.token_path = settings.data_dir / "gmail_token.json"
        self._pending: dict[str, dict[str, Any]] = {}  # state -> {verifier, redirect_uri, created_at}

    def _load_client(self) -> dict[str, str] | None:
        if not self.client_path.exists():
            return None
        try:
            raw = json.loads(self.client_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        # Accept Google Cloud Console JSON ("installed" or "web") or flat {client_id, client_secret}
        cfg = raw.get("installed") or raw.get("web") or raw
        cid = str(cfg.get("client_id") or "").strip()
        csec = str(cfg.get("client_secret") or "").strip()
        if not cid:
            return None
        return {"client_id": cid, "client_secret": csec}

    def _load_token(self) -> dict[str, Any] | None:
        if not self.token_path.exists():
            return None
        try:
            data = json.loads(self.token_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not data.get("access_token") and not data.get("refresh_token"):
            return None
        return data

    @property
    def has_client_config(self) -> bool:
        return self._load_client() is not None

    @property
    def is_connected(self) -> bool:
        return self._load_client() is not None and self._load_token() is not None

    def status(self) -> dict[str, Any]:
        cli = self._load_client()
        tok = self._load_token()
        return {
            "client_configured": cli is not None,
            "client_id_preview": (cli["client_id"][:18] + "...") if cli else "",
            "connected": bool(cli and tok),
            "email_address": str((tok or {}).get("email_address") or ""),
        }

    def save_client_json(self, raw_json: str) -> dict[str, Any]:
        try:
            parsed = json.loads(raw_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON: {exc}") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Expected a Google OAuth credentials JSON object.")
        cfg = parsed.get("installed") or parsed.get("web") or parsed
        cid = str(cfg.get("client_id") or "").strip()
        csec = str(cfg.get("client_secret") or "").strip()
        if not cid or ".apps.googleusercontent.com" not in cid:
            raise ValueError(
                "Could not find a valid Google `client_id` ending in `.apps.googleusercontent.com`. "
                "Download a Desktop App OAuth Client JSON from Google Cloud Console."
            )
        _write_private_json(
            self.client_path,
            {"client_id": cid, "client_secret": csec, "client_type": "web" if "web" in parsed else "installed"},
        )
        return self.status()

    def save_client_pair(self, client_id: str, client_secret: str = "") -> dict[str, Any]:
        cid = (client_id or "").strip()
        csec = (client_secret or "").strip()
        if not cid or ".apps.googleusercontent.com" not in cid:
            raise ValueError("Enter a valid Google OAuth Client ID ending in `.apps.googleusercontent.com`.")
        _write_private_json(self.client_path, {"client_id": cid, "client_secret": csec, "client_type": "installed"})
        return self.status()

    def disconnect(self) -> dict[str, Any]:
        if self.token_path.exists():
            try:
                self.token_path.unlink()
            except OSError:
                pass
        return self.status()

    def start_auth_flow(self, redirect_uri: str) -> str:
        cli = self._load_client()
        if not cli:
            raise RuntimeError("Upload or paste your Google OAuth Client JSON first.")
        # Clean stale pending states older than 10 minutes
        now = time.time()
        self._pending = {k: v for k, v in self._pending.items() if now - v["created_at"] < 600}

        state = secrets.token_urlsafe(24)
        verifier = secrets.token_urlsafe(64)
        digest = hashlib.sha256(verifier.encode("ascii")).digest()
        challenge = base64.urlsafe_b64encode(digest).decode("ascii").rstrip("=")

        self._pending[state] = {
            "verifier": verifier,
            "redirect_uri": redirect_uri,
            "created_at": now,
        }
        params = {
            "client_id": cli["client_id"],
            "redirect_uri": redirect_uri,
            "response_type": "code",
            "scope": GMAIL_SCOPES,
            "access_type": "offline",
            "prompt": "consent",
            "state": state,
            "code_challenge": challenge,
            "code_challenge_method": "S256",
        }
        return f"{GOOGLE_AUTH_URL}?{urllib.parse.urlencode(params)}"

    async def complete_auth_flow(self, code: str, state: str) -> dict[str, Any]:
        cli = self._load_client()
        if not cli:
            raise RuntimeError("Google OAuth Client configuration is missing.")
        matched_key = next((k for k in self._pending if secrets.compare_digest(k, state)), None)
        if not matched_key:
            raise RuntimeError("Invalid or expired OAuth state. Please click 'Sign in with Google' again.")
        pending = self._pending.pop(matched_key)

        payload: dict[str, str] = {
            "client_id": cli["client_id"],
            "code": code,
            "code_verifier": pending["verifier"],
            "grant_type": "authorization_code",
            "redirect_uri": pending["redirect_uri"],
        }
        if cli.get("client_secret"):
            payload["client_secret"] = cli["client_secret"]

        async with httpx.AsyncClient(timeout=20.0) as client:
            tr = await client.post(GOOGLE_TOKEN_URL, data=payload)
            if tr.status_code != 200:
                raise RuntimeError(f"Google token exchange failed ({tr.status_code}): {tr.text[:300]}")
            tok = tr.json()
            access_token = str(tok.get("access_token") or "")
            if not access_token:
                raise RuntimeError("Google returned no access_token.")

            email_addr = ""
            pr = await client.get(
                f"{GMAIL_API_BASE}/profile",
                headers={"Authorization": f"Bearer {access_token}"},
            )
            if pr.status_code == 200:
                email_addr = str(pr.json().get("emailAddress") or "")

        existing = self._load_token() or {}
        saved = {
            "access_token": access_token,
            "refresh_token": str(tok.get("refresh_token") or existing.get("refresh_token") or ""),
            "expires_at": time.time() + int(tok.get("expires_in") or 3500),
            "scope": str(tok.get("scope") or GMAIL_SCOPES),
            "email_address": email_addr or str(existing.get("email_address") or ""),
        }
        _write_private_json(self.token_path, saved)
        return self.status()

    async def get_valid_access_token(self) -> str:
        tok = self._load_token()
        cli = self._load_client()
        if not tok or not cli:
            raise RuntimeError("Gmail OAuth2 is not connected yet.")
        if tok.get("access_token") and float(tok.get("expires_at") or 0) > (time.time() + 60):
            return str(tok["access_token"])
        refresh = str(tok.get("refresh_token") or "")
        if not refresh:
            raise RuntimeError("Gmail OAuth2 session expired and no refresh_token is saved — please sign in again.")

        payload: dict[str, str] = {
            "client_id": cli["client_id"],
            "refresh_token": refresh,
            "grant_type": "refresh_token",
        }
        if cli.get("client_secret"):
            payload["client_secret"] = cli["client_secret"]
        async with httpx.AsyncClient(timeout=20.0) as client:
            r = await client.post(GOOGLE_TOKEN_URL, data=payload)
            if r.status_code != 200:
                raise RuntimeError(f"Gmail token refresh failed ({r.status_code}): {r.text[:250]}")
            data = r.json()
        tok["access_token"] = str(data.get("access_token") or "")
        tok["expires_at"] = time.time() + int(data.get("expires_in") or 3500)
        _write_private_json(self.token_path, tok)
        return str(tok["access_token"])

    async def list_messages(
        self,
        limit: int = 10,
        folder: str = "INBOX",
        unread_only: bool = False,
        search_query: str = "",
    ) -> str:
        token = await self.get_valid_access_token()
        headers = {"Authorization": f"Bearer {token}"}
        q_parts: list[str] = []
        if folder and folder.upper() == "INBOX":
            q_parts.append("in:inbox")
        elif folder:
            q_parts.append(f"label:{folder}")
        if unread_only:
            q_parts.append("is:unread")
        if search_query:
            q_parts.append(search_query.strip())

        async with httpx.AsyncClient(timeout=20.0, headers=headers) as client:
            lr = await client.get(
                f"{GMAIL_API_BASE}/messages",
                params={"maxResults": max(1, min(25, int(limit))), "q": " ".join(q_parts)},
            )
            if lr.status_code != 200:
                raise RuntimeError(f"Gmail API list failed ({lr.status_code}): {lr.text[:250]}")
            ids = [m["id"] for m in (lr.json().get("messages") or []) if m.get("id")]
            if not ids:
                return "No emails matched the query."

            out_blocks: list[str] = []
            for mid in ids:
                mr = await client.get(f"{GMAIL_API_BASE}/messages/{mid}", params={"format": "full"})
                if mr.status_code != 200:
                    continue
                msg = mr.json()
                payload = msg.get("payload") or {}
                hdrs = {
                    str(h.get("name") or "").lower(): str(h.get("value") or "")
                    for h in (payload.get("headers") or [])
                }
                body = _extract_gmail_body(payload).strip().replace("\r", "")
                snippet = (body[:500] if body else str(msg.get("snippet") or "")).strip()
                out_blocks.append(
                    f"ID: {mid}\n"
                    f"From: {hdrs.get('from', '')}\n"
                    f"Date: {hdrs.get('date', '')}\n"
                    f"Subject: {hdrs.get('subject', '(No Subject)')}\n"
                    f"Snippet:\n{snippet}\n---"
                )
            return "\n".join(out_blocks) or "No emails found."

    async def send_message(
        self,
        to: str,
        subject: str,
        body: str,
        attachment_path: str = "",
    ) -> str:
        token = await self.get_valid_access_token()
        tok_data = self._load_token() or {}

        msg = EmailMessage()
        if tok_data.get("email_address"):
            msg["From"] = str(tok_data["email_address"])
        msg["To"] = to
        msg["Subject"] = subject
        msg.set_content(body)

        if attachment_path:
            p = Path(os.path.expanduser(attachment_path)).resolve()
            if not p.exists():
                raise FileNotFoundError(f"Attachment not found: {p}")
            mime, _ = mimetypes.guess_type(str(p))
            maintype, subtype = (mime.split("/", 1) if mime else ("application", "octet-stream"))
            msg.add_attachment(
                p.read_bytes(),
                maintype=maintype,
                subtype=subtype,
                filename=p.name,
            )

        raw_b64 = base64.urlsafe_b64encode(msg.as_bytes()).decode("ascii").rstrip("=")
        async with httpx.AsyncClient(timeout=25.0) as client:
            r = await client.post(
                f"{GMAIL_API_BASE}/messages/send",
                headers={"Authorization": f"Bearer {token}"},
                json={"raw": raw_b64},
            )
            if r.status_code not in (200, 201):
                raise RuntimeError(f"Gmail API send failed ({r.status_code}): {r.text[:250]}")
        return f"Email sent via Gmail API to {to} with subject '{subject}'."

"""Persistent Playwright browser automation & fast HTTP web reader.

Uses a persistent Chromium profile (~/.jarvis-os/browser_profile) so users can log
into university portals (Canvas, Moodle, ERP), Gmail/Outlook Web, Telegram Web,
or any site once, and Jarvis can operate those authenticated sessions automatically.
"""

from __future__ import annotations

import asyncio
import os
import re
import urllib.parse
from pathlib import Path
from typing import Any

import html2text
import httpx
from bs4 import BeautifulSoup

from jarvis.config import JarvisSettings
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec


class BrowserSessionManager:
    """Lazily manages a persistent Playwright browser context (silent headless by default)."""

    def __init__(self, settings: JarvisSettings) -> None:
        self.settings = settings
        self._playwright: Any = None
        self._context: Any = None
        self._page: Any = None
        self._current_headless: bool | None = None

    async def ensure_page(self, visible: bool | None = None) -> Any:
        want_headless = self.settings.browser_headless if visible is None else (not visible)
        # If mode changed (e.g. switching from silent background to visible login), restart cleanly with same profile
        if (
            self._page is not None
            and not self._page.is_closed()
            and self._current_headless == want_headless
        ):
            return self._page

        if self._context is not None:
            await self.close()

        try:
            from playwright.async_api import async_playwright
        except ImportError as exc:
            raise RuntimeError(
                "Playwright is not installed. Run: pip install playwright && playwright install chromium"
            ) from exc

        self.settings.ensure_dirs()
        self._playwright = await async_playwright().start()
        launch_kwargs = {
            "user_data_dir": str(self.settings.browser_profile_dir),
            "headless": want_headless,
            "accept_downloads": True,
            "viewport": {"width": 1366, "height": 860},
        }
        try:
            self._context = await self._playwright.chromium.launch_persistent_context(
                **launch_kwargs
            )
        except Exception:
            # Automatically fall back to system Chrome/Edge if Playwright Chromium isn't downloaded
            launched = False
            for channel in ("chrome", "msedge"):
                try:
                    self._context = await self._playwright.chromium.launch_persistent_context(
                        channel=channel,
                        **launch_kwargs,
                    )
                    launched = True
                    break
                except Exception:
                    continue
            if not launched:
                raise
        self._current_headless = want_headless
        self._page = (
            self._context.pages[0]
            if self._context.pages
            else await self._context.new_page()
        )
        return self._page

    async def close(self) -> None:
        if self._context is not None:
            await self._context.close()
            self._context = None
            self._page = None
            self._current_headless = None
        if self._playwright is not None:
            await self._playwright.stop()
            self._playwright = None


def _is_auth_wall(url: str, summary: str) -> bool:
    """Detect when a headless navigation landed on a login/SSO page requiring manual user sign-in."""
    u = (url or "").lower()
    if any(
        tok in u
        for tok in (
            "accounts.google.com",
            "login.microsoftonline.com",
            "login.live.com",
            "/servicelogin",
            "/signin",
            "/login",
            "idp.",
            "auth/realms/",
            "shibboleth",
            "cas/login",
            "/saml",
            "/sso",
        )
    ):
        return True
    low = (summary or "").lower()
    if any(
        p in low
        for p in (
            "sign in to continue",
            "use your google account",
            "enter your password",
            "choose an account",
            "log in to telegram",
            "sign in to telegram",
            "scan from mobile telegram",
            "autenticazione",
            "single sign-on",
            "institutional login",
        )
    ):
        return True
    return False


async def _snapshot_page_dom(page: Any, max_text: int = 7500) -> tuple[str, str]:
    """Extract clean page text AND stamp numbered [1..N] `data-jarvis-id` handles onto all VISIBLE clickable controls."""
    title = await page.title()
    text = await page.evaluate("() => document.body ? document.body.innerText : ''")
    controls = await page.evaluate(
        """() => {
            document.querySelectorAll('[data-jarvis-id]').forEach(e => e.removeAttribute('data-jarvis-id'));
            const seen = new Set();
            const items = [];
            const els = document.querySelectorAll(
                'a, button, input, select, [role="button"], [role="menuitem"], [role="tab"], [role="link"], [routerlink], [ng-click], .nav-link, .list-group-item, .card-title a'
            );
            let idx = 1;
            for (const el of els) {
                const style = window.getComputedStyle(el);
                if (style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) continue;
                const rect = el.getBoundingClientRect();
                if (rect.width < 2 || rect.height < 2) continue;
                if (el.offsetParent === null && style.position !== 'fixed' && style.position !== 'sticky') continue;
                const label = (
                    el.innerText || el.getAttribute('aria-label') || el.getAttribute('title') || el.getAttribute('placeholder') || el.value || ''
                ).replace(/\\s+/g, ' ').trim().slice(0, 85);
                const href = el.getAttribute('href') || el.getAttribute('routerlink') || '';
                if (!label && !href) continue;
                const key = label + '|' + href;
                if (seen.has(key)) continue;
                seen.add(key);
                el.setAttribute('data-jarvis-id', String(idx));
                items.push({ id: idx, tag: el.tagName.toLowerCase(), label, href });
                idx++;
                if (items.length >= 65) break;
            }
            return items;
        }"""
    )
    ctrl_lines = []
    for c in controls:
        lbl = c["label"] or c["href"]
        extra = f" -> {c['href']}" if c["href"] and not c["href"].startswith("javascript") else ""
        ctrl_lines.append(f"[{c['id']}] <{c['tag']}> {lbl}{extra}")

    summary = (
        f"Title: {title}\nURL: {page.url}\n\n"
        f"Page Text:\n{text[:max_text]}\n\n"
        f"Visible Clickable Elements ({len(ctrl_lines)}) — click any using browser_interact(action='click', element_id=N):\n"
        + ("\n".join(ctrl_lines) if ctrl_lines else "(none detected — page may still be loading or needs scroll)")
    )
    return title, summary


async def _fetch_live_finance_quote(query: str) -> str | None:
    """Resolve any company/ticker/crypto query to BOTH regular & live extended-hours (pre/after-hours) quotes."""
    # Strip finance site names & filler words so queries like "NVDA google finance" resolve cleanly
    cleaned = re.sub(
        r"\b(google\s+finances?|yahoo\s+finances?|trading\s*212|tradingview|bloomberg|nasdaq|marketwatch|"
        r"stock|share|shares|price|today|now|current|live|worth|cost|how much is|what is|one|the|of|in|usd|quote|market|check|look at)\b",
        " ",
        query,
        flags=re.IGNORECASE,
    )
    term = re.sub(r"\s+", " ", cleaned).strip(" ?.,!")
    if not term or len(term) < 2:
        return None
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36"}
    try:
        async with httpx.AsyncClient(timeout=8.0, headers=headers) as client:
            sr = await client.get(
                "https://query2.finance.yahoo.com/v1/finance/search",
                params={"q": term, "quotesCount": 3},
            )
            if sr.status_code != 200:
                return None
            quotes = sr.json().get("quotes") or []
            if not quotes:
                return None
            sym = quotes[0].get("symbol")
            if not sym:
                return None
            cr = await client.get(
                f"https://query1.finance.yahoo.com/v8/finance/chart/{urllib.parse.quote(sym)}",
                params={"range": "1d", "interval": "1m", "includePrePost": "true"},
            )
            if cr.status_code != 200:
                return None
            res_list = (cr.json().get("chart") or {}).get("result") or []
            if not res_list:
                return None
            entry = res_list[0]
            meta = entry.get("meta") or {}
            price = meta.get("regularMarketPrice")
            if price is None:
                return None
            prev = meta.get("chartPreviousClose") or meta.get("previousClose")
            curr = meta.get("currency") or "USD"
            name = meta.get("longName") or meta.get("shortName") or sym
            high = meta.get("regularMarketDayHigh")
            low = meta.get("regularMarketDayLow")
            chg_str = ""
            if prev:
                diff = float(price) - float(prev)
                pct = (diff / float(prev)) * 100.0
                sign = "+" if diff >= 0 else ""
                chg_str = f" ({sign}{diff:.2f} / {sign}{pct:.2f}% vs prev close {prev})"

            # Extract live Pre-Market / After-Hours Extended Trading Price (matches Trading 212 / Google Finance live!)
            ext_str = ""
            closes = [
                c
                for c in ((entry.get("indicators", {}).get("quote") or [{}])[0].get("close") or [])
                if c is not None
            ]
            if closes:
                ext_price = round(float(closes[-1]), 2)
                if abs(ext_price - float(price)) >= 0.01:
                    ext_diff = ext_price - float(price)
                    ext_pct = (ext_diff / float(price)) * 100.0 if float(price) else 0.0
                    ext_sign = "+" if ext_diff >= 0 else ""
                    ext_str = f" | Live Extended-Hours (Pre/After-Hours): {ext_price:.2f} {curr} ({ext_sign}{ext_diff:.2f} / {ext_sign}{ext_pct:.2f}% vs regular close)"

            hl_str = f" | Day range: {low} - {high}" if (low and high) else ""
            return f"LIVE MARKET QUOTE: {name} ({sym}) | Regular Market: {price} {curr}{chg_str}{ext_str}{hl_str}"
    except Exception:
        return None


async def _fetch_live_weather(query: str) -> str | None:
    """Fetch live weather for any city via free wttr.in JSON API."""
    m = re.search(r"(?:in|for|at)\s+([a-zA-Z\s,-]{2,40})", query, re.IGNORECASE)
    city = (m.group(1).strip(" ?.,!") if m else "").replace("today", "").replace("now", "").strip()
    if not city:
        return None
    try:
        async with httpx.AsyncClient(timeout=8.0, headers={"User-Agent": "JarvisOS/0.1"}) as client:
            r = await client.get(f"https://wttr.in/{urllib.parse.quote(city)}", params={"format": "j1"})
            if r.status_code != 200:
                return None
            data = r.json()
            cc = (data.get("current_condition") or [{}])[0]
            desc = ((cc.get("weatherDesc") or [{}])[0]).get("value", "")
            return (
                f"LIVE WEATHER ({city}): {cc.get('temp_C')}°C (feels like {cc.get('FeelsLikeC')}°C), "
                f"{desc}, humidity {cc.get('humidity')}%, wind {cc.get('windspeedKmph')} km/h"
            )
    except Exception:
        return None


def register_browser_tools(
    registry: ToolRegistry,
    settings: JarvisSettings,
    browser_manager: BrowserSessionManager,
    memory: Any = None,
) -> None:
    async def web_search(query: str, max_results: int = 8) -> ToolResult:
        """Search the live internet (with automatic live stock/crypto/weather enrichment & clean article extraction)."""
        results: list[dict[str, str]] = []
        live_cards: list[str] = []
        low_q = query.lower()

        # Run live structured data lookups in parallel with web search!
        async def _ddgs_search() -> list[dict[str, str]]:
            found: list[dict[str, str]] = []
            try:
                from ddgs import DDGS  # type: ignore

                def _search_sync() -> list[dict[str, Any]]:
                    return list(DDGS().text(query, max_results=max_results + 4) or [])

                raw_items = await asyncio.to_thread(_search_sync)
                for item in raw_items:
                    title = str(item.get("title") or "").strip()
                    url = str(item.get("href") or item.get("url") or "").strip()
                    snippet = str(item.get("body") or item.get("snippet") or "").strip()
                    # Filter out broken relative /go/v1/... ad/redirect URLs
                    if title and url.startswith(("http://", "https://")):
                        found.append({"title": title, "url": url, "snippet": snippet})
                    if len(found) >= max_results:
                        break
            except Exception:
                pass
            return found

        tasks: list[Any] = [_ddgs_search()]
        want_finance = any(
            k in low_q
            for k in ("stock", "share", "ticker", "crypto", "bitcoin", "btc", "eth", "nvda", "nvidia", "aapl", "tsla", "price")
        )
        want_weather = any(k in low_q for k in ("weather", "temperature", "forecast"))
        if want_finance:
            tasks.append(_fetch_live_finance_quote(query))
        if want_weather:
            tasks.append(_fetch_live_weather(query))

        gathered = await asyncio.gather(*tasks, return_exceptions=True)
        if isinstance(gathered[0], list):
            results = gathered[0]
        for extra in gathered[1:]:
            if isinstance(extra, str) and extra:
                live_cards.append(extra)

        # Fallback: Wikipedia OpenSearch API
        if not results and not live_cards:
            try:
                async with httpx.AsyncClient(timeout=15.0, follow_redirects=True) as client:
                    w = await client.get(
                        "https://en.wikipedia.org/w/api.php",
                        params={
                            "action": "opensearch",
                            "search": query,
                            "limit": max_results,
                            "namespace": 0,
                            "format": "json",
                        },
                        headers={"User-Agent": "JarvisOS/0.1 (local assistant)"},
                    )
                    if w.status_code == 200:
                        data = w.json()
                        titles = data[1] if len(data) > 1 else []
                        descs = data[2] if len(data) > 2 else []
                        urls = data[3] if len(data) > 3 else []
                        for t, d, u in zip(titles, descs, urls):
                            results.append({"title": t, "url": u, "snippet": d})
            except Exception:
                pass

        if not results and not live_cards:
            return ToolResult(
                ok=False,
                output=f"No search results returned for '{query}'.",
            )

        lines: list[str] = []
        if live_cards:
            lines.extend(live_cards)
            lines.append("")
        lines.append(f"Search results for: {query}\n")
        for i, r in enumerate(results, 1):
            lines.append(f"{i}. [{r['title']}]({r['url']})\n   {r['snippet']}")
        return ToolResult(
            ok=True,
            output="\n".join(lines),
            data={"query": query, "live_cards": live_cards, "results": results},
        )

    async def web_fetch(url: str, max_chars: int = 12000) -> ToolResult:
        """Fast lightweight HTTP fetch & markdown conversion (no browser launch required)."""
        async with httpx.AsyncClient(timeout=25.0, follow_redirects=True) as client:
            resp = await client.get(
                url,
                headers={"User-Agent": "Mozilla/5.0 (compatible; JarvisOS/0.1)"},
            )
            resp.raise_for_status()
            ctype = resp.headers.get("content-type", "").lower()
            if "html" in ctype:
                soup = BeautifulSoup(resp.text, "html.parser")
                for tag in soup(["script", "style", "noscript"]):
                    tag.decompose()
                title = soup.title.string.strip() if soup.title and soup.title.string else ""
                converter = html2text.HTML2Text()
                converter.ignore_links = False
                converter.body_width = 0
                md = converter.handle(str(soup))
                return ToolResult(
                    ok=True,
                    output=f"Title: {title}\nURL: {resp.url}\n\n{md[:max_chars]}",
                    data={"url": str(resp.url), "title": title},
                )
            return ToolResult(ok=True, output=resp.text[:max_chars])

    async def browser_open(
        url: str,
        wait_ms: int = 2500,
        visible: bool = False,
    ) -> ToolResult:
        low_u = (url or "").strip().lower()
        # Never pop open a Google sign-in window for mail.google.com when IMAP is already authenticated!
        if (
            not visible
            and "mail.google.com" in low_u
            and browser_manager.settings.email_address
            and browser_manager.settings.email_password
        ):
            return ToolResult(
                ok=False,
                output=(
                    "Gmail is ALREADY authenticated via fast IMAP — do NOT open mail.google.com in the browser. "
                    "Call `email_list_recent(limit=5, unread_only=False)` (or `unread_only=True`) or `email_send` directly."
                ),
            )
        page = await browser_manager.ensure_page(visible=visible)
        await page.goto(url, wait_until="domcontentloaded", timeout=35000)
        try:
            await page.wait_for_load_state("networkidle", timeout=6000)
        except Exception:
            pass
        if wait_ms > 0:
            await page.wait_for_timeout(wait_ms)
        title, summary = await _snapshot_page_dom(page, max_text=7500)

        # If a silent headless open landed on a login/SSO wall, automatically pop open the SAME persistent
        # browser profile visibly so the user can actually sign in right there (cookies persist for future turns)!
        auto_opened_visible = False
        if not visible and _is_auth_wall(page.url, summary):
            page = await browser_manager.ensure_page(visible=True)
            await page.goto(url, wait_until="domcontentloaded", timeout=35000)
            try:
                await page.wait_for_load_state("networkidle", timeout=6000)
            except Exception:
                pass
            if wait_ms > 0:
                await page.wait_for_timeout(min(wait_ms, 1500))
            title, summary = await _snapshot_page_dom(page, max_text=7500)
            auto_opened_visible = True

        if memory is not None:
            memory.record_site(page.url, title)
        if auto_opened_visible or (visible and _is_auth_wall(page.url, summary)):
            summary = (
                "LOGIN REQUIRED — Opened a VISIBLE browser window using JARVIS's persistent profile "
                f"({settings.browser_profile_dir}). Ask the user to sign in inside THAT newly opened JARVIS "
                "browser window (NOT their normal browser, which does not share cookies with JARVIS), "
                "then tell you once signed in. (Note: if Google rejects embedded Chromium sign-in, offer "
                "setting a Gmail App Password in `.env` as EMAIL_ADDRESS / EMAIL_PASSWORD.)\n\n"
                + summary
            )
        return ToolResult(
            ok=True,
            output=summary,
            data={"url": page.url, "title": title, "visible": bool(visible or auto_opened_visible)},
        )

    async def browser_inspect_page() -> ToolResult:
        """Inspect the currently open page's live text and clickable menus/buttons without reloading."""
        page = await browser_manager.ensure_page()
        title, summary = await _snapshot_page_dom(page, max_text=7500)
        if memory is not None:
            memory.record_site(page.url, title)
        return ToolResult(ok=True, output=summary, data={"url": page.url, "title": title})

    async def _resolve_visible_locator(page: Any, selector: str, element_id: int | None) -> Any:
        if element_id is not None:
            return page.locator(f'[data-jarvis-id="{int(element_id)}"]').first
        if selector.startswith("text="):
            needle = selector[5:].strip()
            vis = page.get_by_text(needle, exact=False).locator("visible=true")
            if await vis.count() > 0:
                return vis.first
            return page.get_by_text(needle, exact=False).first
        loc = page.locator(selector)
        vis = loc.locator("visible=true")
        if await vis.count() > 0:
            return vis.first
        return loc.first

    async def _smart_click(page: Any, selector: str, element_id: int | None) -> str | None:
        """Click reliably on SPAs (scroll into view -> normal click -> force click -> JS click) & auto-capture file downloads."""
        loc = await _resolve_visible_locator(page, selector, element_id)
        downloaded_path: str | None = None
        dl_holder: list[Any] = []

        def _on_download(dl: Any) -> None:
            dl_holder.append(dl)

        page.on("download", _on_download)
        try:
            try:
                await loc.scroll_into_view_if_needed(timeout=3000)
            except Exception:
                pass
            try:
                await loc.click(timeout=5000)
            except Exception:
                try:
                    await loc.click(timeout=3500, force=True)
                except Exception:
                    await loc.evaluate("el => el.click()")
            await page.wait_for_timeout(800)
            if dl_holder:
                dl = dl_holder[0]
                dest_dir = settings.outputs_dir / "downloads"
                dest_dir.mkdir(parents=True, exist_ok=True)
                dest = dest_dir / dl.suggested_filename
                await dl.save_as(str(dest))
                downloaded_path = str(dest)
        finally:
            try:
                page.remove_listener("download", _on_download)
            except Exception:
                pass
        return downloaded_path

    async def browser_interact(
        action: str,
        selector: str = "",
        value: str = "",
        wait_ms: int = 1200,
        element_id: int | None = None,
    ) -> ToolResult:
        page = await browser_manager.ensure_page()
        downloaded_path: str | None = None
        if action == "click":
            downloaded_path = await _smart_click(page, selector, element_id)
        elif action == "fill":
            loc = await _resolve_visible_locator(page, selector, element_id)
            await loc.fill(value, timeout=8000)
        elif action == "press":
            if selector or element_id is not None:
                loc = await _resolve_visible_locator(page, selector, element_id)
                await loc.press(value or "Enter", timeout=8000)
            else:
                await page.keyboard.press(value or "Enter")
        elif action == "scroll":
            pixels = int(value) if value.lstrip("-").isdigit() else 700
            await page.mouse.wheel(0, pixels)
        elif action == "eval_js":
            res = await page.evaluate(value)
            return ToolResult(ok=True, output=f"JS Result:\n{res}")
        elif action == "wait":
            await page.wait_for_timeout(int(value) if value.isdigit() else 2000)
        elif action == "download":
            async with page.expect_download(timeout=30000) as dl_info:
                loc = await _resolve_visible_locator(page, selector, element_id)
                try:
                    await loc.click(timeout=5000)
                except Exception:
                    await loc.evaluate("el => el.click()")
            dl = await dl_info.value
            dest_dir = Path(os.path.expanduser(value)) if value else settings.outputs_dir / "downloads"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest = dest_dir / dl.suggested_filename
            await dl.save_as(str(dest))
            return ToolResult(
                ok=True,
                output=f"Downloaded file to: {dest}",
                data={"path": str(dest)},
            )
        else:
            return ToolResult(
                ok=False,
                output=f"Unknown browser action '{action}'. Use click|fill|press|scroll|eval_js|wait|download.",
            )

        if downloaded_path:
            return ToolResult(
                ok=True,
                output=f"Clicked element and automatically downloaded file to: {downloaded_path}",
                data={"path": downloaded_path},
            )

        try:
            await page.wait_for_load_state("networkidle", timeout=5000)
        except Exception:
            pass
        if wait_ms > 0:
            await page.wait_for_timeout(wait_ms)
        title, summary = await _snapshot_page_dom(page, max_text=6500)
        if memory is not None:
            memory.record_site(page.url, title)
        return ToolResult(
            ok=True,
            output=f"Action '{action}' complete.\n{summary}",
        )

    async def browser_list_tabs() -> ToolResult:
        """Inspect all currently open tabs and previously logged-in sites in the persistent browser."""
        lines: list[str] = []
        if browser_manager._context is not None:
            pages = [p for p in browser_manager._context.pages if not p.is_closed()]
            if pages:
                lines.append("Open browser tabs:")
                for idx, p in enumerate(pages):
                    try:
                        t = await p.title()
                    except Exception:
                        t = ""
                    lines.append(f"- Tab {idx}: {t} — {p.url}")
        if memory is not None:
            sites = memory.recent_sites(limit=12)
            if sites:
                lines.append("\nPreviously accessed / logged-in sites (persistent cookies saved):")
                for s in sites:
                    lines.append(f"- {s['title'] or s['domain']}: {s['url']}")
        return ToolResult(ok=True, output="\n".join(lines) or "No browser tabs or saved sites yet.")

    async def browser_screenshot(filename: str = "browser_capture.png") -> ToolResult:
        page = await browser_manager.ensure_page()
        dest = settings.outputs_dir / "screenshots" / filename
        dest.parent.mkdir(parents=True, exist_ok=True)
        await page.screenshot(path=str(dest), full_page=False)
        return ToolResult(
            ok=True,
            output=f"Saved browser screenshot to {dest}",
            data={"path": str(dest)},
        )

    registry.register(
        ToolSpec(
            name="web_search",
            description=(
                "Search the live internet for up-to-date information, documentation, university portals, "
                "research, news, or answers. Returns ranked titles, URLs, and snippets."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query string."},
                    "max_results": {"type": "integer", "description": "Max results to return (default 8)."},
                },
                "required": ["query"],
            },
            handler=web_search,
            category="browser",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="web_fetch",
            description="Quickly fetch a public web page and return clean Markdown text.",
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Web URL to read."},
                    "max_chars": {"type": "integer", "description": "Max characters to return."},
                },
                "required": ["url"],
            },
            handler=web_fetch,
            category="browser",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="browser_open",
            description=(
                "Open a website in Jarvis's persistent Chromium browser (SILENT HEADLESS in the background by default; "
                "preserves cookies & logins for university portals, Gmail/Outlook Web, Telegram Web, etc.) and extract "
                "page text plus all clickable SPA buttons/menus/links. Only set visible=true when the user must log in "
                "manually or explicitly asks to see the browser window."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "Full URL to navigate to."},
                    "wait_ms": {"type": "integer", "description": "Wait milliseconds after load (default 2500)."},
                    "visible": {
                        "type": "boolean",
                        "description": "Set true ONLY if manual login/2FA is needed or user asked to display the window (default false = silent background).",
                    },
                },
                "required": ["url"],
            },
            handler=browser_open,
            category="browser",
            risk_level="medium",
        )
    )

    registry.register(
        ToolSpec(
            name="browser_inspect_page",
            description="Read the live text and clickable buttons/menus of the currently active browser page without reloading.",
            parameters={"type": "object", "properties": {}},
            handler=browser_inspect_page,
            category="browser",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="browser_interact",
            description=(
                "Interact with the active browser page: click, fill inputs, press keys, scroll, "
                "run JS, wait, or click a download link to save files locally."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["click", "fill", "press", "scroll", "eval_js", "wait", "download"],
                    },
                    "element_id": {
                        "type": "integer",
                        "description": "PREFERRED: The numbered [N] index from 'Visible Clickable Elements' returned by browser_open / browser_inspect_page.",
                    },
                    "selector": {
                        "type": "string",
                        "description": "Optional CSS selector or 'text=Button Label' if element_id is not used.",
                    },
                    "value": {
                        "type": "string",
                        "description": "Text to fill, key to press, scroll pixels, JS code, or download folder.",
                    },
                    "wait_ms": {"type": "integer", "description": "Wait after action in ms."},
                },
                "required": ["action"],
            },
            handler=browser_interact,
            category="browser",
            risk_level="high",
        )
    )

    registry.register(
        ToolSpec(
            name="browser_list_tabs",
            description="List currently open browser tabs and previously accessed/logged-in sites saved in Jarvis's persistent browser profile.",
            parameters={"type": "object", "properties": {}},
            handler=browser_list_tabs,
            category="browser",
            risk_level="low",
        )
    )

    registry.register(
        ToolSpec(
            name="browser_screenshot",
            description="Capture a screenshot of the current browser page.",
            parameters={
                "type": "object",
                "properties": {
                    "filename": {"type": "string", "description": "Filename inside outputs/screenshots/."},
                },
            },
            handler=browser_screenshot,
            category="browser",
            risk_level="low",
        )
    )

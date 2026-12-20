"""Tool suite registration for Jarvis OS."""

from __future__ import annotations

from typing import Any

from jarvis.config import JarvisSettings
from jarvis.llm.openrouter_pool import OpenRouterFreePool
from jarvis.tools.app_runner_tools import ManagedAppManager, register_app_runner_tools
from jarvis.tools.base import ToolRegistry, ToolResult, ToolSpec
from jarvis.tools.browser_tools import BrowserSessionManager, register_browser_tools
from jarvis.tools.desktop_tools import register_desktop_tools
from jarvis.tools.email_tools import register_email_tools
from jarvis.tools.file_tools import register_file_tools
from jarvis.tools.study_tools import register_study_tools
from jarvis.tools.system_tools import register_system_tools
from jarvis.tools.telegram_tools import register_telegram_tools
from jarvis.tools.visual_tools import register_visual_tools


def build_default_registry(
    settings: JarvisSettings,
    llm_pool: OpenRouterFreePool,
    memory: Any = None,
    gmail_oauth: Any = None,
) -> tuple[ToolRegistry, BrowserSessionManager, ManagedAppManager]:
    registry = ToolRegistry()
    browser_manager = BrowserSessionManager(settings)
    app_manager = ManagedAppManager(settings)

    register_system_tools(registry, settings)
    register_file_tools(registry)
    register_browser_tools(registry, settings, browser_manager, memory=memory)
    register_desktop_tools(registry, settings, llm_pool)
    register_email_tools(
        registry,
        settings,
        gmail_oauth=gmail_oauth,
        browser_manager=browser_manager,
        memory=memory,
    )
    register_telegram_tools(
        registry,
        settings,
        browser_manager=browser_manager,
        memory=memory,
    )
    register_study_tools(registry, settings, llm_pool)
    register_app_runner_tools(registry, settings, app_manager)
    register_visual_tools(registry, settings)

    # Load any user-created plugins from ~/.jarvis-os/plugins/
    registry.load_plugins(
        settings.plugins_dir,
        context={
            "settings": settings,
            "llm_pool": llm_pool,
            "browser_manager": browser_manager,
            "app_manager": app_manager,
        },
    )
    return registry, browser_manager, app_manager


__all__ = [
    "ToolRegistry",
    "ToolResult",
    "ToolSpec",
    "BrowserSessionManager",
    "ManagedAppManager",
    "build_default_registry",
]

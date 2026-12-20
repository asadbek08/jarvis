"""Cross-platform PyInstaller builder for JARVIS OS desktop sidecar + app icons.

Outputs:
  - desktop/resources/backend/jarvis-backend(.exe) + _internal/
  - desktop/build/icon.png, desktop/build/icon.ico, desktop/build/icon.icns (when Pillow supports it)
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DESKTOP_DIR = ROOT / "desktop"
BACKEND_OUT = DESKTOP_DIR / "resources" / "backend"
BUILD_ICONS_DIR = DESKTOP_DIR / "build"
WORK_DIR = ROOT / "packaging" / "_build_work"


def generate_icons() -> None:
    """Create platform-native icon files (PNG, ICO, ICNS) from jarvis-icon-512.png."""
    from PIL import Image

    src_png = ROOT / "jarvis" / "ui" / "assets" / "jarvis-icon-512.png"
    if not src_png.exists():
        raise FileNotFoundError(f"Source icon missing: {src_png}")

    BUILD_ICONS_DIR.mkdir(parents=True, exist_ok=True)
    img = Image.open(src_png).convert("RGBA")

    # 1. High-res Linux / Electron PNG (512x512)
    icon_png = BUILD_ICONS_DIR / "icon.png"
    img.resize((512, 512), Image.Resampling.LANCZOS).save(icon_png, format="PNG")

    # 2. Multi-size Windows ICO
    icon_ico = BUILD_ICONS_DIR / "icon.ico"
    img.save(
        icon_ico,
        format="ICO",
        sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
    )

    # 3. macOS ICNS (Pillow supports saving ICNS natively on all OSes!)
    icon_icns = BUILD_ICONS_DIR / "icon.icns"
    try:
        img.resize((512, 512), Image.Resampling.LANCZOS).save(icon_icns, format="ICNS")
    except Exception as exc:
        print(f"[build_backend] Note: ICNS save skipped ({exc}); electron-builder can convert icon.png on macOS.")

    # 4. Tray icon (32x32 PNG)
    tray_png = DESKTOP_DIR / "tray-icon.png"
    img.resize((32, 32), Image.Resampling.LANCZOS).save(tray_png, format="PNG")
    print(f"[build_backend] Generated icons in {BUILD_ICONS_DIR}")


def build_pyinstaller_backend() -> None:
    sep = ";" if os.name == "nt" else ":"
    ui_dir = ROOT / "jarvis" / "ui"
    entry = ROOT / "packaging" / "jarvis_backend.py"

    if BACKEND_OUT.exists():
        shutil.rmtree(BACKEND_OUT)
    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    BACKEND_OUT.parent.mkdir(parents=True, exist_ok=True)

    dist_tmp = WORK_DIR / "dist"
    hidden_imports = [
        "uvicorn.logging",
        "uvicorn.loops",
        "uvicorn.loops.auto",
        "uvicorn.protocols",
        "uvicorn.protocols.http",
        "uvicorn.protocols.http.auto",
        "uvicorn.protocols.websockets",
        "uvicorn.protocols.websockets.auto",
        "uvicorn.lifespan",
        "uvicorn.lifespan.on",
        "fastapi",
        "starlette",
        "pydantic",
        "pydantic_settings",
        "httpx",
        "websockets",
        "multipart",
        "psutil",
        "pypdf",
        "bs4",
        "html2text",
        "ddgs",
        "numpy",
        "onnxruntime",
        "edge_tts",
        "docx",
        "genanki",
        "faster_whisper",
        "ctranslate2",
        "av",
        "tokenizers",
        "huggingface_hub",
        "cv2",
        "sounddevice",
        "playwright",
        "playwright.async_api",
        "jarvis.server",
        "jarvis.tool_bridge",
        "jarvis.wake_daemon",
        "jarvis.audio.sound_profile",
        "jarvis.audio.yamnet_classifier",
        "jarvis.core.agent",
        "jarvis.core.memory",
        "jarvis.core.scheduler",
        "jarvis.core.skills",
        "jarvis.core.subagents",
        "jarvis.llm.brain_router",
        "jarvis.llm.openrouter_pool",
        "jarvis.tools.visual_tools",
    ]

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "jarvis-backend",
        "--distpath",
        str(dist_tmp),
        "--workpath",
        str(WORK_DIR / "build"),
        "--specpath",
        str(WORK_DIR),
        "--add-data",
        f"{ui_dir}{sep}jarvis/ui",
        "--collect-submodules",
        "jarvis",
        "--collect-binaries",
        "onnxruntime",
        "--collect-all",
        "faster_whisper",
        "--collect-binaries",
        "ctranslate2",
        "--collect-binaries",
        "av",
        "--collect-binaries",
        "cv2",
        "--collect-all",
        "playwright",
        # Exclude massive dev/test/GUI libs not needed in headless backend sidecar
        "--exclude-module",
        "pytest",
        "--exclude-module",
        "tkinter",
        "--exclude-module",
        "matplotlib",
    ]
    if importlib.util.find_spec("_sounddevice_data") is not None:
        cmd.extend(["--collect-all", "_sounddevice_data"])
    for mod in hidden_imports:
        cmd.extend(["--hidden-import", mod])
    cmd.append(str(entry))

    print("[build_backend] Running PyInstaller:", " ".join(cmd[:14]), "...")
    subprocess.run(cmd, cwd=str(ROOT), check=True)

    built_dir = dist_tmp / "jarvis-backend"
    if not built_dir.exists():
        raise RuntimeError(f"Expected PyInstaller output at {built_dir}")
    shutil.move(str(built_dir), str(BACKEND_OUT))
    shutil.rmtree(WORK_DIR, ignore_errors=True)
    print(f"[build_backend] Sidecar bundled cleanly into {BACKEND_OUT}")


def main() -> int:
    generate_icons()
    build_pyinstaller_backend()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from hydra_studio.chrome_controller import find_chrome_exe
from hydra_studio.config import APP_DATA_DIR

ROOT = Path(__file__).resolve().parent
ICON_PATH = ROOT / "hydra_studio" / "static" / "hydra.ico"


def ensure_desktop_icon() -> Path:
    if ICON_PATH.exists():
        return ICON_PATH
    try:
        from PIL import Image, ImageDraw
        img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([12, 12, 244, 244], radius=56, fill=(24, 24, 27, 255), outline=(63, 63, 70, 255), width=6)
        # Layered Codex diamond emblem
        d.polygon([(128, 56), (196, 94), (128, 132), (60, 94)], fill=(244, 244, 245, 255))
        d.line([(60, 128), (128, 166), (196, 128)], fill=(161, 161, 170, 255), width=12)
        d.line([(60, 162), (128, 200), (196, 162)], fill=(113, 113, 122, 255), width=12)
        ICON_PATH.parent.mkdir(parents=True, exist_ok=True)
        img.save(ICON_PATH, format="ICO", sizes=[(256, 256), (64, 64), (32, 32), (16, 16)])
    except Exception:
        pass
    return ICON_PATH


def is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.35)
        return s.connect_ex((host, port)) == 0


def launch_standalone_window(url: str) -> None:
    """Opens HYDRA Studio as a native frameless Desktop App window (zero URL bar, zero browser tabs!)."""
    exe = find_chrome_exe()
    app_profile = APP_DATA_DIR / "desktop_shell"
    app_profile.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(
        [
            exe,
            f"--app={url}",
            f"--user-data-dir={app_profile}",
            "--window-size=1340,860",
            "--no-first-run",
            "--no-default-browser-check",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="HYDRA Studio — Standalone Windows Desktop App")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--headless-server", action="store_true", help="Run API/UI server only without opening window")
    args = ap.parse_args()

    ensure_desktop_icon()
    url = f"http://{args.host}:{args.port}"

    # Single-instance guard: if HYDRA engine is already running, just open the Desktop window immediately!
    if is_port_open(args.host, args.port):
        print(f"[HYDRA Desktop] Engine already running at {url} — opening standalone window...", flush=True)
        if not args.headless_server:
            launch_standalone_window(url)
        return

    print("======================================================================", flush=True)
    print("  HYDRA DESKTOP — Standalone Local & Cloud AI Agent (Qwen4-35B-A3B)", flush=True)
    print(f"  App Window : {url}", flush=True)
    print(f"  OpenAI API : {url}/v1/chat/completions", flush=True)
    print(f"  Data Dir   : {APP_DATA_DIR}", flush=True)
    print("======================================================================", flush=True)

    if not args.headless_server:
        def _open_when_ready() -> None:
            for _ in range(40):
                if is_port_open(args.host, args.port):
                    launch_standalone_window(url)
                    return
                time.sleep(0.25)
        threading.Thread(target=_open_when_ready, daemon=True).start()

    import logging
    from logging.handlers import RotatingFileHandler
    log_path = APP_DATA_DIR / "hydra.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # When launched silently via pythonw.exe, redirect stdout/stderr to rotating log so nothing crashes!
    if sys.stdout is None or sys.stderr is None:
        lf = open(log_path, "a", encoding="utf-8", buffering=1)
        sys.stdout = lf
        sys.stderr = lf

    import uvicorn
    uvicorn.run("hydra_studio.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

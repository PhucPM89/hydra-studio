from __future__ import annotations

import argparse
import threading
import time
import webbrowser

import uvicorn


def main() -> None:
    ap = argparse.ArgumentParser(description="HYDRA Studio — Local AI Agent (Qwen4-35B-A3B + Chrome CDP + Web UI)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true", help="Do not auto-open browser UI")
    args = ap.parse_args()

    url = f"http://{args.host}:{args.port}"
    print("======================================================================")
    print(f"  HYDRA STUDIO — Local Qwen4-35B-A3B Agent")
    print(f"  Web UI : {url}")
    print(f"  Engine : HYDRA v11.3 (RX 5500M 4GB + Ryzen 7 5800H, Vega 8 = 0%)")
    print("======================================================================", flush=True)

    if not args.no_browser:
        threading.Thread(
            target=lambda: (time.sleep(1.5), webbrowser.open(url)),
            daemon=True,
        ).start()

    uvicorn.run("hydra_studio.server:app", host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()

"""Run one local worker and open the browser only after startup succeeds."""

from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import uvicorn

HOST = "127.0.0.1"


class LocalServer(uvicorn.Server):
    async def startup(self, sockets=None):
        await super().startup(sockets)
        if self.started:
            url = f"http://{HOST}:{self.config.port}/"
            print(f"弦谱已就绪  {url}    按 Ctrl+C 关闭", flush=True)
            if self.open_browser:
                threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()


def serve(port: int, open_browser: bool) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        else:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            listener.bind((HOST, port))
        except OSError as exc:
            print(
                f"无法使用 {HOST}:{port}，请检查已运行的服务，或用 start.cmd --port {8001 if port != 8001 else 8002} 换端口。"
                f"\n{exc}",
                file=sys.stderr,
            )
            return 1
        config = uvicorn.Config(
            "web.server:app",
            host=HOST,
            port=listener.getsockname()[1],
            proxy_headers=False,
            access_log=False,
            ws="none",
        )
        server = LocalServer(config)
        server.open_browser = open_browser
        try:
            server.run(sockets=[listener])
        except KeyboardInterrupt:
            return 0
        return 0 if server.started else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--open", action="store_true", help="open a browser when ready")
    parser.add_argument("--no-browser", dest="open", action="store_false", help="keep the browser closed")
    parser.set_defaults(open=False)
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("port must be between 0 and 65535")
    raise SystemExit(serve(args.port, args.open))

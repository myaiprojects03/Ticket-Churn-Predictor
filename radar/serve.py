"""Start the local dashboard:  python -m radar.serve"""
from __future__ import annotations

import argparse
import socket
import sys
import threading
import webbrowser


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Start the Ticket Churn Predictor dashboard on this computer.")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true", help="do not open the browser automatically")
    args = ap.parse_args(argv)

    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            print(f"ERROR: port {args.port} is already in use. Close the other Ticket Churn Predictor window, "
                  f"or start with --port {args.port + 1}.", file=sys.stderr)
            return 2

    import uvicorn

    from .config import ConfigError
    from .server import create_app

    try:
        app = create_app(args.config)
    except ConfigError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    url = f"http://localhost:{args.port}"
    print(f"Ticket Churn Predictor is running at {url}  (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

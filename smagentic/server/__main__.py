import argparse
from pathlib import Path

import uvicorn

from smagentic.server.app import create_app


def main() -> None:
    parser = argparse.ArgumentParser(description="smagentic HTTP server")
    parser.add_argument("configs", nargs="+", type=Path, help="Config file paths to load")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--db-path", type=Path, default=None, help="SQLite database path (default: in-memory store)"
    )
    args = parser.parse_args()

    app = create_app(args.configs, db_path=args.db_path)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()

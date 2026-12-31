"""
Try the browser demo on this machine.

Usage:
    python scripts/export_web.py      # first: makes publish/hub_web (the 8-bit weights)
    python scripts/serve_web.py       # then open http://127.0.0.1:8000

Serves web/ like GitHub Pages will, plus publish/hub_web/ at /model/. (web/download.js uses /model/ on
localhost and the Hugging Face copy everywhere else.) Only reachable from this computer.
"""

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "publish" / "hub_web"


class DemoHandler(SimpleHTTPRequestHandler):
    # Browsers refuse JavaScript modules sent with another type, and on Windows
    # Python takes the type for .js from the registry, where it's often wrong.
    extensions_map = {**SimpleHTTPRequestHandler.extensions_map, ".js": "text/javascript"}

    def translate_path(self, path):
        if path.startswith("/model/"):
            name = Path(path.split("?")[0]).name   # the bare file name: no way out of the folder
            return str(MODEL_DIR / name)
        return super().translate_path(path)

    def end_headers(self):
        self.send_header("Cache-Control", "no-cache")   # always pick up edited files
        super().end_headers()


def main():
    parser = argparse.ArgumentParser(description="Serve the browser demo locally.")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    if not (MODEL_DIR / "model-int8.safetensors").exists():
        raise SystemExit("no model files yet: run `python scripts/export_web.py` first")
    handler = partial(DemoHandler, directory=str(PROJECT_ROOT / "web"))
    print(f"open http://127.0.0.1:{args.port}   (Ctrl+C stops it)")
    ThreadingHTTPServer(("127.0.0.1", args.port), handler).serve_forever()


if __name__ == "__main__":
    main()

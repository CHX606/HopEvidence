"""只在本机提供网页、示范问句和实时问答三个入口。"""

import json
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

from .download import DATA, HOME, LOCAL
from .graph import Graph, read_edges
from .learn import Rules, load
from .presentation import ask

ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/style.css": ("style.css", "text/css"),
}
ADDRESS = ("127.0.0.1", 8842)


class Handler(BaseHTTPRequestHandler):
    graph: Graph
    rules: Rules
    examples: bytes

    def respond(self, data: bytes, mime: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", f"{mime}; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'"
        )
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        url = urlsplit(self.path)
        if url.path in ASSETS:
            name, mime = ASSETS[url.path]
            self.respond((HOME / "web" / name).read_bytes(), mime)
        elif url.path == "/examples":
            self.respond(self.examples, "application/json")
        elif url.path == "/ask":
            self.query(parse_qs(url.query).get("q", [""])[0])
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def query(self, question: str) -> None:
        try:
            obj = ask(self.graph, self.rules, question)
        except ValueError as exc:
            self.respond(
                json.dumps({"error": str(exc)}).encode(), "application/json", 400
            )
            return
        self.respond(json.dumps(obj, ensure_ascii=False).encode(), "application/json")


def start(open_browser: bool) -> None:
    Handler.graph = Graph(read_edges(DATA / "kb.txt"))
    Handler.rules = load(LOCAL / "model.json")
    Handler.examples = (LOCAL / "examples.json").read_bytes()
    url = f"http://{ADDRESS[0]}:{ADDRESS[1]}/"
    with ThreadingHTTPServer(ADDRESS, Handler) as httpd:
        print(f"请打开 {url}  按 Ctrl+C 可以结束。", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            print("已停止问答服务。")


if __name__ == "__main__":
    start(True)

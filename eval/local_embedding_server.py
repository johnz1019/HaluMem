import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import re
import time
from typing import Any


def embed_text(text: str, dims: int) -> list[float]:
    vector = [0.0] * dims
    tokens = re.findall(r"[\w']+", str(text).lower())
    for token in tokens:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % dims
        sign = 1.0 if digest[4] & 1 else -1.0
        vector[bucket] += sign

    norm = math.sqrt(sum(value * value for value in vector))
    if norm:
        vector = [value / norm for value in vector]
    return vector


class EmbeddingHandler(BaseHTTPRequestHandler):
    default_dims = 384

    def log_message(self, format: str, *args: Any) -> None:
        return

    def send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/health":
            self.send_json(200, {"status": "ok"})
            return
        if self.path == "/v1/models":
            self.send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "hash-embedding",
                            "object": "model",
                            "created": 0,
                            "owned_by": "local",
                        }
                    ],
                },
            )
            return
        self.send_json(404, {"error": f"not found: {self.path}"})

    def do_POST(self) -> None:
        if self.path != "/v1/embeddings":
            self.send_json(404, {"error": f"not found: {self.path}"})
            return

        try:
            length = int(self.headers.get("Content-Length", "0"))
            request = json.loads(self.rfile.read(length).decode("utf-8") or "{}")
            raw_inputs = request.get("input", [])
            inputs = raw_inputs if isinstance(raw_inputs, list) else [raw_inputs]
            dims = int(request.get("dimensions") or self.default_dims)
            model = request.get("model") or "hash-embedding"
            token_count = sum(len(str(text).split()) for text in inputs)
            self.send_json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "object": "embedding",
                            "index": idx,
                            "embedding": embed_text(str(text), dims),
                        }
                        for idx, text in enumerate(inputs)
                    ],
                    "model": model,
                    "usage": {
                        "prompt_tokens": token_count,
                        "total_tokens": token_count,
                    },
                    "created": int(time.time()),
                },
            )
        except Exception as exc:
            self.send_json(500, {"error": str(exc)})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18000)
    parser.add_argument("--dims", type=int, default=384)
    args = parser.parse_args()

    EmbeddingHandler.default_dims = args.dims
    server = ThreadingHTTPServer((args.host, args.port), EmbeddingHandler)
    print(f"Serving local hash embeddings at http://{args.host}:{args.port}/v1")
    server.serve_forever()


if __name__ == "__main__":
    main()

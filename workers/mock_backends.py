import json
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_handler(worker_name: str):
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8"))
            stream = bool(payload.get("stream", False))
            msg_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            content = f"[{worker_name}] handled {len(payload.get('messages', []))} message(s)."

            if stream:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                for word in content.split(" "):
                    chunk = {
                        "id": msg_id,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": payload.get("model", worker_name),
                        "choices": [{"index": 0, "delta": {"content": word + " "}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                    time.sleep(0.03)
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
                return

            body = {
                "id": msg_id,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": payload.get("model", worker_name),
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            }
            encoded = json.dumps(body).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, fmt, *args):
            return

    return Handler


def serve(port: int, worker_name: str):
    server = ThreadingHTTPServer(("127.0.0.1", port), make_handler(worker_name))
    print(f"Mock {worker_name} listening on http://127.0.0.1:{port}/v1/chat/completions")
    server.serve_forever()


if __name__ == "__main__":
    t1 = threading.Thread(target=serve, args=(8001, "rtx5050-qwen3b"), daemon=True)
    t2 = threading.Thread(target=serve, args=(8002, "npu-fast"), daemon=True)
    t1.start()
    t2.start()
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping mock backends.")

"""Lightweight local HTTP inference server compatible with FantasyWeb."""

import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from typing import Optional

from .predict import OfflineGridPredictor


def create_server(
    host: str = "127.0.0.1",
    port: int = 8081,
    checkpoint_dir: Optional[str] = None,
    device: str = "auto",
    confidence_threshold: float = 0.35,
) -> ThreadingHTTPServer:
    """Creates a threaded HTTP server serving ``GET /health`` and ``POST /predict``."""
    predictor = OfflineGridPredictor(
        checkpoint_dir=checkpoint_dir,
        device=device,
        confidence_threshold=confidence_threshold,
    )

    class PredictHandler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):  # noqa: N802
            if self.path == "/health":
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "device": str(predictor.device),
                        "hasModel": predictor.has_model,
                        "checkpointDir": checkpoint_dir or "",
                    },
                )
                return
            self._send_json(404, {"error": "not found"})

        def do_POST(self):  # noqa: N802
            if self.path != "/predict":
                self._send_json(404, {"error": "not found"})
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length)
                payload = json.loads(raw_body.decode("utf-8"))
                encoded = payload.get("content", "")
                if not encoded:
                    self._send_json(400, {"error": "missing base64 'content' field"})
                    return

                threshold = payload.get("confidenceThreshold")
                image_bytes = base64.b64decode(encoded)
                result = predictor.predict_image(
                    image_bytes,
                    confidence_threshold=(
                        float(threshold) if threshold is not None else None
                    ),
                )
                self._send_json(200, result)
            except Exception as exc:
                self._send_json(500, {"error": str(exc)})

        def log_message(self, format: str, *args) -> None:  # noqa: A002
            print(f"[offline-predict] {self.address_string()} - {format % args}")

    return ThreadingHTTPServer((host, port), PredictHandler)


def run_server(
    host: str = "127.0.0.1",
    port: int = 8081,
    checkpoint_dir: Optional[str] = None,
    device: str = "auto",
    confidence_threshold: float = 0.35,
) -> None:
    server = create_server(
        host=host,
        port=port,
        checkpoint_dir=checkpoint_dir,
        device=device,
        confidence_threshold=confidence_threshold,
    )
    print(f"Fantasy Maps offline prediction server listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()

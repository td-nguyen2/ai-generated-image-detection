import argparse
import json
import math
import time
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from PIL import Image, UnidentifiedImageError
from model import THRESHOLD, image_rgb

FILE_LIMIT = 10 * 1024**2


def serve(scorer, host="127.0.0.1", port=8000):
    lock = Lock()

    class Handler(BaseHTTPRequestHandler):
        def reply(self, status, data, mime=None):
            if mime is None:
                data = json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
                mime = "application/json; charset=utf-8"
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/":
                self.reply(200, Path(__file__).with_name("index.html").read_bytes(),
                           "text/html; charset=utf-8")
            elif path == "/api/v1/health":
                self.reply(200, {"status": "ok", "model_loaded": True,
                                 "model": "resnet18_v1"})
            else:
                self.reply(404, {"error": "Không tìm thấy đường dẫn."})

        def do_POST(self):
            if urlsplit(self.path).path != "/api/v1/predict":
                return self.reply(404, {"error": "Không tìm thấy đường dẫn."})
            try:
                size = int(self.headers.get("Content-Length", "0"))
                ctype = self.headers.get("Content-Type", "")
                if size > FILE_LIMIT + 65536:
                    return self.reply(413, {"error": "Tệp vượt giới hạn 10 MiB."})
                if size <= 0 or self.headers.get_content_type() != "multipart/form-data":
                    raise ValueError("Hãy gửi ảnh bằng multipart/form-data.")
                self.connection.settimeout(15)
                body = self.rfile.read(size)
                if len(body) != size:
                    raise ValueError("Không đọc đủ dữ liệu tải lên.")
                message = BytesParser(policy=policy.default).parsebytes(
                    b"Content-Type: " + ctype.encode("ascii") + b"\r\n\r\n" + body
                )
                parts = [p for p in message.iter_parts()
                         if p.get_param("name", header="content-disposition") == "image"]
                if len(parts) != 1:
                    raise ValueError("Cần đúng một ảnh trong trường image.")
                raw = parts[0].get_payload(decode=True)
                if not raw:
                    raise ValueError("Tệp ảnh rỗng.")
                if len(raw) > FILE_LIMIT:
                    return self.reply(413, {"error": "Tệp vượt giới hạn 10 MiB."})
                im = image_rgb(raw, upload=True)
            except (ValueError, OSError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
                return self.reply(400, {"error": str(exc) if type(exc) is ValueError
                                        else "Tệp không phải ảnh hợp lệ hoặc quá lớn."})
            try:
                with lock:
                    start = time.perf_counter()
                    score = float(scorer(im))
                    elapsed = (time.perf_counter() - start) * 1000
                if not math.isfinite(score) or not 0 <= score <= 1:
                    raise RuntimeError("Invalid score")
            except Exception:
                return self.reply(500, {"error": "Mô hình chưa xử lý được ảnh này."})
            self.reply(200, {"model": "resnet18_v1",
                             "label": "ai_generated" if score >= THRESHOLD else "real",
                             "score_ai": score, "threshold": THRESHOLD,
                             "inference_ms": round(elapsed, 2)})

    return ThreadingHTTPServer((host, port), Handler)


def torch_scorer(checkpoint, device="cpu"):
    import torch
    from model import load_baseline, full_view, tensor224
    detector = load_baseline(checkpoint, device)

    def score(im):
        with torch.inference_mode():
            batch = tensor224(full_view(im)).unsqueeze(0).to(device)
            return detector(batch).softmax(1)[0, 1].item()

    return score


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    with serve(torch_scorer(args.checkpoint), port=args.port) as server:
        print(f"Mở http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


import argparse
import json
from pathlib import Path

import model
import web

ROOT = Path(__file__).resolve().parent


def load_frozen_scorer():
    config = json.loads((ROOT / "final_config.json").read_text(encoding="utf-8"))

    # Bản web tuần 8 chỉ hỗ trợ baseline toàn ảnh; dừng nếu cấu hình khác.
    expected_preprocessing = {
        "exif_transpose": True,
        "color_mode": "RGB",
        "view": "full",
        "resize": [224, 224],
        "interpolation": "Pillow LANCZOS",
        "mean": list(model.MEAN),
        "std": list(model.STD),
    }
    if (
        config["architecture"] != "resnet18"
        or config["checkpoint_arm"] != "locked_baseline"
        or config["checkpoint_file"] != "final_model.pt"
        or config["preprocessing"] != expected_preprocessing
        or config["labels"] != {"real": 0, "ai_generated": 1}
        or config["threshold"] != model.THRESHOLD
        or config["threshold"] != web.THRESHOLD
    ):
        raise RuntimeError("Web không khớp cấu hình đã đóng băng tuần 9.")

    checkpoint = ROOT / config["checkpoint_file"]
    actual = model.digest(checkpoint)
    if actual != config["checkpoint_sha256"] or actual != model.BASE_SHA:
        raise RuntimeError("SHA-256 checkpoint không khớp final_config.json.")

    return config, web.torch_scorer(checkpoint, device="cpu")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    config, scorer = load_frozen_scorer()
    with web.serve(scorer, port=args.port) as server:
        print(f"Mở http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix
)

parser = argparse.ArgumentParser()
parser.add_argument("--manifest", required=True)
parser.add_argument("--predictions", required=True)
parser.add_argument("--split", choices=["validation", "test"], required=True)
parser.add_argument("--threshold", type=float, default=0.5)
parser.add_argument("--output", required=True)
args = parser.parse_args()

if not 0 <= args.threshold <= 1:
    raise ValueError("Threshold phải nằm trong [0, 1]")

manifest = pd.read_csv(
    args.manifest, dtype={"image_id": str}
)
pred = pd.read_csv(
    args.predictions, dtype={"image_id": str}
)

required = {"image_id", "score_ai"}
if not required.issubset(pred.columns):
    raise ValueError("Predictions phải có cột image_id,score_ai")
if pred["image_id"].isna().any() or pred["image_id"].duplicated().any():
    raise ValueError("Predictions có image_id rỗng hoặc trùng")

target = manifest.loc[
    manifest["split"] == args.split, ["image_id", "label"]
].copy()

expected_ids = set(target["image_id"])
given_ids = set(pred["image_id"])

if expected_ids != given_ids:
    raise ValueError(
        f"Thiếu {len(expected_ids - given_ids)} ảnh; "
        f"thừa {len(given_ids - expected_ids)} ảnh"
    )

pred["score_ai"] = pd.to_numeric(pred["score_ai"], errors="raise")
if not np.isfinite(pred["score_ai"]).all():
    raise ValueError("score_ai chứa giá trị không hợp lệ")
if not pred["score_ai"].between(0, 1).all():
    raise ValueError("score_ai phải nằm trong [0, 1]")

merged = target.merge(
    pred[["image_id", "score_ai"]],
    on="image_id",
    validate="one_to_one"
)

y_true = merged["label"].to_numpy()
y_pred = (merged["score_ai"].to_numpy() >= args.threshold).astype(int)
tn, fp, fn, tp = confusion_matrix(
    y_true, y_pred, labels=[0, 1]
).ravel()

result = {
    "split": args.split,
    "n_images": int(len(merged)),
    "positive_class": "AI-generated (label=1)",
    "threshold": args.threshold,
    "accuracy": float(accuracy_score(y_true, y_pred)),
    "precision": float(precision_score(y_true, y_pred, zero_division=0)),
    "recall": float(recall_score(y_true, y_pred, zero_division=0)),
    "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    "confusion_matrix": {
        "tn": int(tn), "fp": int(fp),
        "fn": int(fn), "tp": int(tp)
    }
}

output = Path(args.output)
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(
    json.dumps(result, indent=2, ensure_ascii=False),
    encoding="utf-8"
)
print(json.dumps(result, indent=2, ensure_ascii=False))

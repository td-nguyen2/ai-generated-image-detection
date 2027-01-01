from pathlib import Path
import pandas as pd

ROOT = Path("/kaggle/working/community_forensics_v1")
pool = pd.read_csv(ROOT / "all_candidates.csv", keep_default_na=False)
pool["generator_group"] = pool["model_name"].str.split("/").str[0]

parts = []

def select(frame, n, seed, split):
    if len(frame) < n:
        raise ValueError(f"{split}: cần {n} ảnh, chỉ có {len(frame)}")
    chosen = frame.sample(n=n, random_state=seed).copy()
    chosen["split"] = split
    parts.append(chosen)

real = pool[pool["label"] == 0].sample(n=2000, random_state=42)
for start, end, split in [
    (0, 1400, "train"),
    (1400, 1700, "validation"),
    (1700, 2000, "test"),
]:
    part = real.iloc[start:end].copy()
    part["split"] = split
    parts.append(part)

fake = pool[pool["label"] == 1]

select(
    fake[fake["generator_group"] == "Daniil-plotnikov"],
    300, 43, "test"
)

for seed, name in enumerate(["DeepFloyd", "glide", "BigGAN"], start=44):
    chosen = fake[fake["model_name"] == name].sample(
        n=300, random_state=seed
    )
    for part, split in [
        (chosen.iloc[:255], "train"),
        (chosen.iloc[255:], "validation"),
    ]:
        part = part.copy()
        part["split"] = split
        parts.append(part)

other = fake[
    ~fake["model_name"].isin(["DeepFloyd", "glide", "BigGAN"])
    & (fake["generator_group"] != "Daniil-plotnikov")
].sample(n=800, random_state=47)

for part, split in [
    (other.iloc[:635], "train"),
    (other.iloc[635:], "validation"),
]:
    part = part.copy()
    part["split"] = split
    parts.append(part)

result = pd.concat(parts, ignore_index=True)
result.insert(0, "dataset_id", "OwensLab/CommunityForensics-Small")

counts = pd.crosstab(result["split"], result["label"]).reindex(
    index=["train", "validation", "test"],
    columns=[0, 1],
    fill_value=0
)
assert counts.values.tolist() == [
    [1400, 1400], [300, 300], [300, 300]
]
assert result["image_id"].is_unique
assert set(result.loc[
    (result["split"] == "test") & (result["label"] == 1),
    "generator_group"
]) == {"Daniil-plotnikov"}
assert not (
    (result["split"] != "test")
    & (result["generator_group"] == "Daniil-plotnikov")
    & (result["label"] == 1)
).any()

output = ROOT / "manifest_rebuilt.csv"
result.to_csv(output, index=False)
print("Đã tạo:", output)
print(counts)

from hashlib import sha256
from io import BytesIO
from PIL import Image, ImageOps

BASE_SHA = "bcabd6e5e45fce50bad37ce23b21575163e41bab29a6cd170fc8c06c9d645d9a"
THRESHOLD = 0.50
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
Image.MAX_IMAGE_PIXELS = 25_000_000


def digest(path):
    with open(path, "rb") as handle:
        from hashlib import file_digest
        return file_digest(handle, "sha256").hexdigest()


def network(weights=None):
    from torch import nn
    from torchvision.models import resnet18
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def load_baseline(path, device="cpu"):
    import torch
    if digest(path) != BASE_SHA:
        raise ValueError("Checkpoint không khớp baseline đã khóa tuần 5.")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    if blob["labels"] != {"real": 0, "ai": 1} or blob["epoch"] != 1:
        raise ValueError("Metadata checkpoint baseline không đúng.")
    model = network()
    model.load_state_dict(blob["model_state_dict"], strict=True)
    return model.to(device).eval()


def image_rgb(raw, *, upload=False):
    with Image.open(BytesIO(raw)) as im:
        if upload and (im.format not in {"PNG", "JPEG", "WEBP"}
                       or getattr(im, "n_frames", 1) != 1):
            raise ValueError("Chỉ hỗ trợ một ảnh PNG, JPEG hoặc WebP tĩnh.")
        if im.width * im.height > Image.MAX_IMAGE_PIXELS:
            raise ValueError("Độ phân giải vượt giới hạn.")
        return ImageOps.exif_transpose(im).convert("RGB")


def tensor224(im):
    from torchvision.transforms.functional import to_tensor, normalize
    if im.size != (224, 224) or im.mode != "RGB":
        raise ValueError("Đầu vào tensor phải là RGB 224 × 224.")
    return normalize(to_tensor(im), MEAN, STD)


def full_view(im):
    return im.resize((224, 224), Image.Resampling.LANCZOS)


def center_view(im):
    if min(im.size) < 224:
        raise ValueError("Ảnh gốc nhỏ hơn vùng center crop 224.")
    l, t = (im.width - 224) // 2, (im.height - 224) // 2
    return im.crop((l, t, l + 224, t + 224))

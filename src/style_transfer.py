"""
Derin Özellik Stil Aktarımı ile B2B Gıda Fotoğrafı Optimizasyonu.

Sinirsel Stil Aktarımı'nın (Gatys ve ark., 2015) üretim ölçekli gerçeklemesi;
amatör menü fotoğraflarını profesyonel stüdyo gıda fotoğrafçılığının
renk bilimi, ışık ve doku karakteriyle yeniden işler. VGG-19 sabit bir
özellik çıkarıcı olarak kullanılır; görüntünün kendisi L-BFGS ile optimize edilir.

Hesaplama cihazı seçim önceliği: MPS (Apple Silicon GPU) > CUDA > CPU.
"""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parent.parent
CONTENT_PATH = REPO_ROOT / "data" / "content" / "amateur_pizza.jpg"
STYLE_PATH = REPO_ROOT / "data" / "style" / "professional_style.jpg"
OUTPUT_PATH = REPO_ROOT / "results" / "optimized_menu_pizza.jpg"

NUM_STEPS = 200
STYLE_WEIGHT = 1_000_000
CONTENT_WEIGHT = 1.0

CONTENT_LAYERS = ["conv_4"]
STYLE_LAYERS = ["conv_1", "conv_2", "conv_3", "conv_4", "conv_5"]


def select_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


DEVICE = select_device()
IMAGE_SIZE = 512 if DEVICE.type != "cpu" else 256

print(f"[cihaz] seçilen={DEVICE.type} görüntü_boyutu={IMAGE_SIZE}")

VGG_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE)
VGG_STD = torch.tensor([0.229, 0.224, 0.225], device=DEVICE)

_loader = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
])
_unloader = transforms.ToPILImage()


def load_image(path: Path) -> torch.Tensor:
    image = Image.open(path).convert("RGB")
    return _loader(image).unsqueeze(0).to(DEVICE, torch.float)


def save_image(tensor: torch.Tensor, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = tensor.detach().cpu().clone().squeeze(0).clamp(0, 1)
    _unloader(image).save(path, quality=95)


def gram_matrix(features: torch.Tensor) -> torch.Tensor:
    b, c, h, w = features.size()
    flat = features.view(b * c, h * w)
    return torch.mm(flat, flat.t()).div(b * c * h * w)


class ContentLoss(nn.Module):
    def __init__(self, target: torch.Tensor):
        super().__init__()
        self.target = target.detach()
        self.loss = torch.tensor(0.0, device=DEVICE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.loss = nn.functional.mse_loss(x, self.target)
        return x


class StyleLoss(nn.Module):
    def __init__(self, target_feature: torch.Tensor):
        super().__init__()
        self.target = gram_matrix(target_feature).detach()
        self.loss = torch.tensor(0.0, device=DEVICE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.loss = nn.functional.mse_loss(gram_matrix(x), self.target)
        return x


class Normalization(nn.Module):
    def __init__(self, mean: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.mean = mean.view(-1, 1, 1)
        self.std = std.view(-1, 1, 1)

    def forward(self, img: torch.Tensor) -> torch.Tensor:
        return (img - self.mean) / self.std


def build_model(
    cnn: nn.Module,
    style_img: torch.Tensor,
    content_img: torch.Tensor,
) -> tuple[nn.Sequential, list[StyleLoss], list[ContentLoss]]:
    cnn = copy.deepcopy(cnn)
    model = nn.Sequential(Normalization(VGG_MEAN, VGG_STD).to(DEVICE))
    style_losses: list[StyleLoss] = []
    content_losses: list[ContentLoss] = []

    conv_index = 0
    for layer in cnn.children():
        if isinstance(layer, nn.Conv2d):
            conv_index += 1
            name = f"conv_{conv_index}"
        elif isinstance(layer, nn.ReLU):
            name = f"relu_{conv_index}"
            layer = nn.ReLU(inplace=False)
        elif isinstance(layer, nn.MaxPool2d):
            name = f"pool_{conv_index}"
        elif isinstance(layer, nn.BatchNorm2d):
            name = f"bn_{conv_index}"
        else:
            raise RuntimeError(f"Tanınmayan VGG katmanı: {type(layer).__name__}")

        model.add_module(name, layer)

        if name in CONTENT_LAYERS:
            target = model(content_img).detach()
            content_loss = ContentLoss(target)
            model.add_module(f"content_loss_{conv_index}", content_loss)
            content_losses.append(content_loss)

        if name in STYLE_LAYERS:
            target_feature = model(style_img).detach()
            style_loss = StyleLoss(target_feature)
            model.add_module(f"style_loss_{conv_index}", style_loss)
            style_losses.append(style_loss)

    for i in range(len(model) - 1, -1, -1):
        if isinstance(model[i], (ContentLoss, StyleLoss)):
            break
    return model[: i + 1], style_losses, content_losses


def run() -> None:
    print(f"[g/ç] içerik={CONTENT_PATH.relative_to(REPO_ROOT)}")
    print(f"[g/ç] stil  ={STYLE_PATH.relative_to(REPO_ROOT)}")
    print(f"[g/ç] çıktı ={OUTPUT_PATH.relative_to(REPO_ROOT)}")

    content_img = load_image(CONTENT_PATH)
    style_img = load_image(STYLE_PATH)
    assert content_img.shape == style_img.shape, "İçerik ve stil tensörlerinin şekilleri eşleşmelidir."

    print("[model] önceden eğitilmiş VGG-19 yükleniyor (yalnızca özellik katmanları)...")
    cnn = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features.to(DEVICE).eval()
    for p in cnn.parameters():
        p.requires_grad_(False)

    print("[model] kayıp ağı oluşturuluyor...")
    model, style_losses, content_losses = build_model(cnn, style_img, content_img)

    input_img = content_img.clone().requires_grad_(True)
    model.requires_grad_(False)

    optimizer = optim.LBFGS([input_img])
    step = {"n": 0}

    print(f"[optim] L-BFGS, hedef adım={NUM_STEPS}, stil_ağırlığı={STYLE_WEIGHT}, içerik_ağırlığı={CONTENT_WEIGHT}")
    while step["n"] < NUM_STEPS:

        def closure() -> torch.Tensor:
            with torch.no_grad():
                input_img.clamp_(0, 1)
            optimizer.zero_grad()
            model(input_img)
            style_score = sum(sl.loss for sl in style_losses) * STYLE_WEIGHT
            content_score = sum(cl.loss for cl in content_losses) * CONTENT_WEIGHT
            loss = style_score + content_score
            loss.backward()

            step["n"] += 1
            if step["n"] % 20 == 0 or step["n"] == 1:
                print(
                    f"  adım {step['n']:>4}/{NUM_STEPS}: "
                    f"stil={style_score.item():.4f} içerik={content_score.item():.4f}"
                )
            return loss

        optimizer.step(closure)

    with torch.no_grad():
        input_img.clamp_(0, 1)
    save_image(input_img, OUTPUT_PATH)
    print(f"[bitti] yazıldı: {OUTPUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    run()

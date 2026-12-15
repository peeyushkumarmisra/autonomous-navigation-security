# =====================================================================
# inspection/vision/encoder.py: the contrastive shape encoder (A5)
# =====================================================================
# BIG PICTURE
#   Hand-made HOG is the type-check feature today (unit split 0.86).
#   D20 bets that a small neural network can do better if it is
#   trained to IGNORE what a design looks like and keep what a type
#   looks like. Contrastive learning (SimCLR) does that: two
#   distorted copies of the same machine must land close together,
#   copies of different machines far apart. Whatever the distortions
#   change (position, flip, brightness), the network learns to drop.
#
# WHAT IT DOES
#   - Encoder: 4 conv layers -> 32 numbers (the latent), plus a small
#     head used only during training.
#   - augment(): random shift, flip, brightness and contrast.
#   - nt_xent(): the SimCLR loss.
#   - train_encoder(): trains on TRAIN grey crops only, no labels.
#   - embed(): crops -> latent, in batches, on GPU if there is one.
#   - save() / load().
#
# WHAT IT DOES NOT DO
#   - It never sees a label. Labels only grade it (features.py).
#   - It never sees validation, test or new-unit images in training.
#   - It does not decide anything; detectors live in clusters.py.
#
# PROGRAMMING STYLES
#   Functional core: augment() and nt_xent() are pure tensor maths.
#   Imperative shell: train_encoder() is the only loop with state.
#   Design by contract: crops must be N x S x S floats in 0-1.
# =====================================================================

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from inspection.settings import ENCODER, EncoderConfig


def pick_device() -> torch.device:
    """The GPU (GTX 1650 Ti in the container) if visible, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _block(cin: int, cout: int) -> nn.Sequential:
    # Stride 2 halves the image each time: 64 -> 32 -> 16 -> 8 -> 4.
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, stride=2, padding=1),
        nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
    )


class Encoder(nn.Module):
    def __init__(self, cfg: EncoderConfig = ENCODER) -> None:
        super().__init__()
        self.cfg = cfg
        self.body = nn.Sequential(
            _block(1, 32), _block(32, 64), _block(64, 128),
            _block(128, 128), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(128, cfg.latent),
        )
        self.head = nn.Sequential(
            nn.Linear(cfg.latent, cfg.head), nn.ReLU(inplace=True),
            nn.Linear(cfg.head, cfg.head),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.body(x)


def _check(crops: np.ndarray, size: int) -> np.ndarray:
    if crops.ndim != 3 or crops.shape[1:] != (size, size):
        raise ValueError(f"crops must be N x {size} x {size}")
    if crops.min() < 0 or crops.max() > 1:
        raise ValueError("crops must be scaled to 0-1")
    return crops.astype(np.float32)


def augment(x: torch.Tensor, cfg: EncoderConfig,
            gen: torch.Generator) -> torch.Tensor:
    """One random distortion per image of a batch (B x 1 x S x S)."""
    b, size = x.shape[0], x.shape[-1]

    def uniform(low, high):
        return low + (high - low) * torch.rand(b, generator=gen,
                                               device=x.device)

    # Shift and flip in one move: an affine grid with zeros outside,
    # which is the black background the real images have.
    flip = torch.where(uniform(0, 1) < 0.5, -1.0, 1.0)
    reach = 2 * cfg.shift / size
    theta = torch.zeros(b, 2, 3, device=x.device)
    theta[:, 0, 0] = flip
    theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = uniform(-reach, reach)
    theta[:, 1, 2] = uniform(-reach, reach)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="zeros",
                      align_corners=False)
    # Brightness and contrast: the grey level still carries some of
    # the design's colour, so the encoder is taught to ignore it.
    contrast = uniform(1 - cfg.jitter, 1 + cfg.jitter).view(b, 1, 1, 1)
    bright = uniform(-cfg.jitter, cfg.jitter).view(b, 1, 1, 1) / 2
    return (x * contrast + bright).clamp(0.0, 1.0)


def nt_xent(z1: torch.Tensor, z2: torch.Tensor,
            temperature: float) -> torch.Tensor:
    """SimCLR loss: each view must pick its twin out of the batch."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    similarity = z @ z.T / temperature
    n = z1.shape[0]
    # A view is never its own twin.
    similarity.fill_diagonal_(float("-inf"))
    twin = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)])
    return F.cross_entropy(similarity, twin.to(z.device))


def train_encoder(
    crops: np.ndarray, cfg: EncoderConfig = ENCODER, seed: int = 42,
    device: torch.device | None = None, report=print,
) -> tuple[Encoder, list[float]]:
    """Train on TRAIN crops only. Returns the encoder and its loss
    per epoch, so a run that did not learn can be spotted."""
    device = device or pick_device()
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    data = torch.from_numpy(_check(crops, cfg.crop_size)).unsqueeze(1)
    gen = torch.Generator(device=device).manual_seed(seed)
    order_gen = torch.Generator().manual_seed(seed)
    model = Encoder(cfg).to(device)
    optimiser = torch.optim.Adam(model.parameters(),
                                 lr=cfg.learning_rate)
    history = []
    model.train()
    for epoch in range(cfg.epochs):
        order = torch.randperm(len(data), generator=order_gen)
        total, batches = 0.0, 0
        # The last batch is dropped if it is too small: the loss needs
        # enough other images in a batch to be meaningful.
        for start in range(0, len(data) - cfg.batch // 2 + 1,
                           cfg.batch):
            x = data[order[start:start + cfg.batch]].to(device)
            z1 = model.head(model(augment(x, cfg, gen)))
            z2 = model.head(model(augment(x, cfg, gen)))
            loss = nt_xent(z1, z2, cfg.temperature)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total, batches = total + loss.item(), batches + 1
        history.append(total / max(1, batches))
        report(f"encoder epoch {epoch + 1}/{cfg.epochs} "
               f"loss {history[-1]:.4f}")
    model.eval()
    return model, history


@torch.no_grad()
def embed(model: Encoder, crops: np.ndarray,
          device: torch.device | None = None,
          batch: int = 512) -> np.ndarray:
    """Crops -> latent numbers (N x latent)."""
    device = device or pick_device()
    data = _check(crops, model.cfg.crop_size)
    model = model.to(device).eval()
    out = []
    for start in range(0, len(data), batch):
        x = torch.from_numpy(data[start:start + batch]).unsqueeze(1)
        out.append(model(x.to(device)).cpu().numpy())
    return np.concatenate(out)


def save(model: Encoder, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": model.cfg.__dict__,
                "state": model.state_dict()}, path)
    return path


def load(path: Path) -> Encoder:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    model = Encoder(EncoderConfig(**saved["cfg"]))
    model.load_state_dict(saved["state"])
    return model.eval()

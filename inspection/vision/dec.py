# =====================================================================
# inspection/vision/dec.py: Deep Embedded Clustering (A6)
# =====================================================================
# BIG PICTURE
#   The legacy project clustered images with DEC (ARI 0.51). The plan
#   asks: GMM or DEC, which is the better outlier detector? DEC
#   starts from the encoder's latent space, puts k centres in it,
#   then fine-tunes the encoder so each image sits firmly in one
#   cluster. An image that sits firmly in none (low top soft
#   assignment) is scored as strange.
#   D20 rule: DEC can sharpen clusters that are there; it cannot
#   create class signal that is missing. So its result is reported
#   next to whether the encoder passed the bar in A5.
#
# WHAT IT DOES
#   - soft_assign(): Student-t similarity of each point to each
#     centre (the "q" of the DEC paper).
#   - target(): the sharpened version of q (the "p").
#   - fit_dec(): k-means start, then KL(p || q) fine-tuning, on
#     TRAIN crops only.
#   - score(): 1 - top soft assignment; higher = stranger.
#
# WHAT IT DOES NOT DO
#   No labels anywhere. No threshold (outlier.py).
#
# PROGRAMMING STYLES
#   Functional core: soft_assign() and target() are pure tensor maths.
#   Imperative shell: fit_dec() is the only training loop.
# =====================================================================

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import nn

from inspection.settings import DEC, DecConfig
from inspection.vision import encoder as enc


def soft_assign(z: torch.Tensor, centres: torch.Tensor) -> torch.Tensor:
    """q[i, j]: how much point i belongs to centre j (rows sum to 1)."""
    q = 1.0 / (1.0 + torch.cdist(z, centres) ** 2)
    return q / q.sum(dim=1, keepdim=True)


def target(q: torch.Tensor) -> torch.Tensor:
    """Sharpen q: square it, divide by cluster size, renormalise.
    Confident points pull harder; big clusters cannot swallow all."""
    weight = q ** 2 / q.sum(dim=0)
    return weight / weight.sum(dim=1, keepdim=True)


class DecModel(nn.Module):
    def __init__(self, encoder: enc.Encoder, centres: np.ndarray):
        super().__init__()
        self.encoder = encoder
        self.centres = nn.Parameter(torch.tensor(centres,
                                                 dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return soft_assign(self.encoder(x), self.centres)


def fit_dec(encoder: enc.Encoder, crops: np.ndarray,
            cfg: DecConfig = DEC, seed: int = 42,
            device: torch.device | None = None,
            report=print) -> DecModel:
    """Fit DEC on TRAIN crops. The A5 encoder is copied, not changed."""
    device = device or enc.pick_device()
    torch.manual_seed(seed)
    latent = enc.embed(encoder, crops, device)
    start = KMeans(n_clusters=cfg.clusters, n_init=10,
                   random_state=seed).fit(latent).cluster_centers_
    model = DecModel(copy.deepcopy(encoder), start).to(device)
    data = torch.from_numpy(crops.astype(np.float32)).unsqueeze(1)
    optimiser = torch.optim.Adam(model.parameters(),
                                 lr=cfg.learning_rate)
    order_gen = torch.Generator().manual_seed(seed)
    p_all = None
    for epoch in range(cfg.epochs):
        if epoch % cfg.update_every == 0:
            # Targets are frozen between updates, as in the paper, so
            # the model chases a fixed goal for a few epochs.
            model.eval()
            p_all = target(predict(model, crops, device,
                                   tensor=True)).cpu()
        model.train()
        # BatchNorm statistics stay as the encoder learned them.
        model.encoder.eval()
        order = torch.randperm(len(data), generator=order_gen)
        total = 0.0
        for begin in range(0, len(data), cfg.batch):
            pick = order[begin:begin + cfg.batch]
            q = model(data[pick].to(device))
            loss = F.kl_div(q.log(), p_all[pick].to(device),
                            reduction="batchmean")
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.item() * len(pick)
        report(f"DEC epoch {epoch + 1}/{cfg.epochs} "
               f"KL {total / len(data):.5f}")
    return model.eval()


@torch.no_grad()
def predict(model: DecModel, crops: np.ndarray,
            device: torch.device | None = None, batch: int = 512,
            tensor: bool = False):
    """Soft assignments q for every crop (N x clusters)."""
    device = device or enc.pick_device()
    model = model.to(device).eval()
    out = []
    for begin in range(0, len(crops), batch):
        x = torch.from_numpy(
            crops[begin:begin + batch].astype(np.float32)
        ).unsqueeze(1)
        out.append(model(x.to(device)).cpu())
    q = torch.cat(out)
    return q if tensor else q.numpy()


def score(model: DecModel, crops: np.ndarray,
          device: torch.device | None = None) -> np.ndarray:
    """1 - top soft assignment: 0 = firmly in a cluster."""
    return 1.0 - predict(model, crops, device).max(axis=1)


def save(model: DecModel, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"cfg": model.encoder.cfg.__dict__,
                "state": model.state_dict(),
                "clusters": model.centres.shape[0]}, path)
    return path


def load(path: Path) -> DecModel:
    saved = torch.load(path, map_location="cpu", weights_only=False)
    encoder = enc.Encoder(enc.EncoderConfig(**saved["cfg"]))
    latent = encoder.cfg.latent
    model = DecModel(encoder, np.zeros((saved["clusters"], latent)))
    model.load_state_dict(saved["state"])
    return model.eval()

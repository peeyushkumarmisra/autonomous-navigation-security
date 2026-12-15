# =====================================================================
# inspection/vision/test_encoder.py: the contrastive encoder
# =====================================================================
# BIG PICTURE
#   The encoder is the one learned feature of Project A. These tests
#   check the parts that make it learn the right thing (augmentation
#   and loss) and the parts that make it usable (embed, save, load),
#   with a tiny network so they run on a CPU in seconds.
#
# WHAT IT DOES
#   - augment keeps shape and the 0-1 range, and really changes the
#     image.
#   - nt_xent is low when the two views match and high when they are
#     shuffled.
#   - training returns one loss per epoch; embed gives one latent
#     per crop; save + load give the same numbers.
#
# WHAT IT DOES NOT DO
#   It does not judge how good the features are (test_features.py).
#
# PROGRAMMING STYLES
#   Design by contract: crops outside 0-1 must be refused.
# =====================================================================

import numpy as np
import pytest
import torch

from inspection.vision import encoder as enc


def crops(n: int = 48) -> np.ndarray:
    rng = np.random.default_rng(0)
    out = np.zeros((n, 32, 32), dtype=np.float32)
    for i in range(n):
        top, left = rng.integers(2, 16, 2)
        out[i, top:top + 12, left:left + 6 + i % 8] = 0.5 + i % 5 / 10
    return out


def test_augment_keeps_shape_and_range(tiny):
    x = torch.from_numpy(crops(8)).unsqueeze(1)
    gen = torch.Generator().manual_seed(0)
    y = enc.augment(x, tiny.encoder, gen)
    assert y.shape == x.shape
    assert 0.0 <= float(y.min()) and float(y.max()) <= 1.0
    assert not torch.equal(x, y)


def test_loss_rewards_matching_views():
    z = torch.randn(16, 8, generator=torch.Generator().manual_seed(1))
    matched = enc.nt_xent(z, z, 0.2)
    shuffled = enc.nt_xent(z, z[torch.randperm(16)], 0.2)
    assert matched < shuffled


def test_training_embed_save_load(tiny, tmp_path):
    model, history = enc.train_encoder(
        crops(), tiny.encoder, seed=0, device=torch.device("cpu"),
        report=lambda _: None,
    )
    assert len(history) == tiny.encoder.epochs
    assert all(np.isfinite(history))
    latent = enc.embed(model, crops(), torch.device("cpu"))
    assert latent.shape == (48, tiny.encoder.latent)
    back = enc.load(enc.save(model, tmp_path / "enc.pt"))
    assert np.allclose(enc.embed(back, crops(), torch.device("cpu")),
                       latent, atol=1e-5)


def test_crops_outside_range_are_refused(tiny):
    bad = crops() * 3
    with pytest.raises(ValueError, match="0-1"):
        enc.train_encoder(bad, tiny.encoder, report=lambda _: None)

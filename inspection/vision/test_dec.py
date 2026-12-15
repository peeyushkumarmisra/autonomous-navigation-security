# =====================================================================
# inspection/vision/test_dec.py: Deep Embedded Clustering
# =====================================================================
# BIG PICTURE
#   DEC is graded against the GMMs in A8, so its two formulas and its
#   outlier score must be right, and it must not change the A5
#   encoder it starts from.
#
# WHAT IT DOES
#   - soft_assign: rows sum to 1; a point on a centre belongs to it.
#   - target: sharpens (the top share grows).
#   - fit_dec on tiny crops: scores in [0, 1), the A5 encoder is
#     unchanged, save + load give the same scores.
#
# WHAT IT DOES NOT DO
#   It does not judge cluster quality (A6 report).
#
# PROGRAMMING STYLES
#   Functional core: the two formulas are checked by hand.
# =====================================================================

import numpy as np
import torch

from inspection.vision import dec
from inspection.vision import encoder as enc


def test_soft_assign_rows_sum_to_one():
    z = torch.tensor([[0.0, 0.0], [5.0, 5.0], [2.0, 1.0]])
    centres = torch.tensor([[0.0, 0.0], [5.0, 5.0]])
    q = dec.soft_assign(z, centres)
    assert torch.allclose(q.sum(dim=1), torch.ones(3))
    assert q[0, 0] > 0.9 and q[1, 1] > 0.9


def test_target_sharpens():
    q = torch.tensor([[0.6, 0.4], [0.3, 0.7]])
    p = dec.target(q)
    assert torch.allclose(p.sum(dim=1), torch.ones(2))
    assert (p.max(dim=1).values > q.max(dim=1).values).all()


def test_fit_score_save_load(tiny, tmp_path):
    rng = np.random.default_rng(0)
    crops = rng.uniform(0, 1, (80, 32, 32)).astype(np.float32)
    cpu = torch.device("cpu")
    model, _ = enc.train_encoder(crops, tiny.encoder, device=cpu,
                                 report=lambda _: None)
    before = enc.embed(model, crops, cpu)
    fitted = dec.fit_dec(model, crops, tiny.dec, device=cpu,
                         report=lambda _: None)
    assert np.allclose(enc.embed(model, crops, cpu), before)
    scores = dec.score(fitted, crops, cpu)
    assert scores.shape == (80,)
    assert (scores >= 0).all() and (scores < 1).all()
    back = dec.load(dec.save(fitted, tmp_path / "dec.pt"))
    assert np.allclose(dec.score(back, crops, cpu), scores, atol=1e-5)

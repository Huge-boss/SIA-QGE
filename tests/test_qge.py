import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sia_qge.qge import QGE  # noqa: E402


def _span(n_rgb=4, n_mel=4, ppf=196, v_start=5, q_len=7):
    n_v, n_a = n_rgb * ppf, n_mel * ppf
    q_start = v_start + n_v + n_a + 1  # +1 image_newline
    return {"batch": 0, "v_start": v_start, "n_v": n_v, "n_a": n_a, "n_rgb": n_rgb, "n_mel": n_mel, "n_patches": ppf,
            "q_start": q_start, "q_end": q_start + q_len}


def test_identity_at_init_and_effect_after_training():
    torch.manual_seed(0)
    qge = QGE(64, layers=(0,), inner=32, n_heads=4)
    sp = _span(ppf=4)
    h = torch.randn(1, sp["q_end"] + 3, 64)
    assert torch.equal(qge.enhance(h, 0, [sp]), h)  # up_* zero-initialised -> exact identity
    torch.nn.init.normal_(qge.blocks[0].up_v.weight)
    torch.nn.init.constant_(qge.blocks[0].alpha.bias, 2.0)
    out = qge.enhance(h, 0, [sp])
    v0, a1 = sp["v_start"], sp["v_start"] + sp["n_v"] + sp["n_a"]
    assert not torch.equal(out[:, v0:a1], h[:, v0:a1])            # visual / audio tokens are updated ...
    assert torch.equal(out[:, :v0], h[:, :v0]) and torch.equal(out[:, a1:], h[:, a1:])  # ... text tokens are not


def test_decode_step_is_noop():
    qge = QGE(64, layers=(0,), inner=32, n_heads=4)
    torch.nn.init.normal_(qge.blocks[0].up_v.weight)
    h = torch.randn(1, 1, 64)
    assert torch.equal(qge.enhance(h, 0, [_span(ppf=4)]), h)

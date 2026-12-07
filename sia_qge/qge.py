"""Question-Guided Enhancement (QGE).

QGE lives *inside* the LLM and leaves the token sequence unchanged. After selected decoder layers (default 16 and 20 of
the 28-layer Qwen2-7B) it lets the RGB and Mel frame representations exchange information under the guidance of the
question:

    H~ = H + alpha(q) * Delta_AV(H; q)

For every layer ``l`` in ``layers`` and every sample of the batch:

1.  frame means are computed for the RGB tokens (``V``: ``n_rgb`` vectors) and the Mel tokens (``A``: ``n_mel``
    vectors) of the visual block; the question vector ``q`` is the mean of the layer-``l`` hidden states of the question
    tokens (the text between the visual block and the end of the user turn);
2.  everything is projected to a bottleneck of width ``inner`` (256) and a bidirectional multi-head (8) cross-attention
    is run -- RGB frames attend to ``[q; Mel frames]`` and Mel frames attend to ``[q; RGB frames]`` -- so the question is
    an additional key/value token on both sides;
3.  the outputs are projected back to the LLM width (zero-initialised ``up_*`` projections) and scaled by a
    question-dependent scalar gate ``alpha(q) = sigmoid(Linear(q))`` (bias initialised to -4, i.e. ~0.018);
4.  the resulting frame-level update is broadcast (added) to *all* patch tokens of the corresponding frame.

With the zero-initialised up-projections the module starts as the identity.
"""

from __future__ import annotations

import logging
from typing import Iterable

import torch
import torch.nn as nn

logger = logging.getLogger("sia_qge")

DEFAULT_LAYERS = (16, 20)
DEFAULT_INNER = 256
DEFAULT_HEADS = 8


class QGELayer(nn.Module):
    """One bidirectional, question-conditioned RGB<->Mel cross-attention block (operates on frame means)."""

    def __init__(self, dim: int, inner: int = DEFAULT_INNER, n_heads: int = DEFAULT_HEADS):
        super().__init__()
        self.down_v = nn.Linear(dim, inner, bias=False)
        self.down_a = nn.Linear(dim, inner, bias=False)
        self.down_q = nn.Linear(dim, inner, bias=False)
        self.ln_v = nn.LayerNorm(inner)
        self.ln_a = nn.LayerNorm(inner)
        self.ln_q = nn.LayerNorm(inner)
        self.mha_va = nn.MultiheadAttention(inner, n_heads, batch_first=True, bias=False)  # RGB <- [q; Mel]
        self.mha_av = nn.MultiheadAttention(inner, n_heads, batch_first=True, bias=False)  # Mel <- [q; RGB]
        self.up_v = nn.Linear(inner, dim, bias=False)
        self.up_a = nn.Linear(inner, dim, bias=False)
        self.alpha = nn.Linear(inner, 1, bias=True)  # alpha(q)
        nn.init.zeros_(self.up_v.weight)
        nn.init.zeros_(self.up_a.weight)
        nn.init.zeros_(self.alpha.weight)
        nn.init.constant_(self.alpha.bias, -4.0)

    def forward(self, v_frames: torch.Tensor, a_frames: torch.Tensor, q_vec: torch.Tensor):
        """``v_frames [n_rgb, D]``, ``a_frames [n_mel, D]``, ``q_vec [D]`` -> frame-level updates ``(dV, dA)``."""
        vi = self.ln_v(self.down_v(v_frames)).unsqueeze(0)
        ai = self.ln_a(self.down_a(a_frames)).unsqueeze(0)
        qi = self.ln_q(self.down_q(q_vec.view(1, -1))).unsqueeze(0)  # [1, 1, inner]
        kv_a = torch.cat([qi, ai], dim=1)
        kv_v = torch.cat([qi, vi], dim=1)
        dv, _ = self.mha_va(vi, kv_a, kv_a, need_weights=False)
        da, _ = self.mha_av(ai, kv_v, kv_v, need_weights=False)
        alpha = torch.sigmoid(self.alpha(qi.reshape(1, -1)))  # [1, 1]
        return alpha * self.up_v(dv.squeeze(0)), alpha * self.up_a(da.squeeze(0))


class QGE(nn.Module):
    """A stack of :class:`QGELayer`, one per hooked decoder layer."""

    def __init__(self, dim: int, layers: Iterable[int] = DEFAULT_LAYERS, inner: int = DEFAULT_INNER,
                 n_heads: int = DEFAULT_HEADS):
        super().__init__()
        self.dim, self.inner, self.n_heads = int(dim), int(inner), int(n_heads)
        self.layer_at = [int(i) for i in layers]
        self.blocks = nn.ModuleList([QGELayer(self.dim, self.inner, self.n_heads) for _ in self.layer_at])

    def enhance(self, hidden: torch.Tensor, block_idx: int, spans: list[dict]) -> torch.Tensor:
        """Apply block ``block_idx`` to the hidden states ``[B, L, D]`` (returns a new tensor if anything changed)."""
        block = self.blocks[block_idx]
        wdtype = block.down_v.weight.dtype
        out = hidden
        for sp in spans:
            b = sp["batch"]
            v0, v1 = sp["v_start"], sp["v_start"] + sp["n_v"]
            a0, a1 = v1, v1 + sp["n_a"]
            q0, q1 = sp["q_start"], sp["q_end"]
            if out.shape[1] < a1 or q1 <= q0 or sp["n_v"] <= 0 or sp["n_a"] <= 0:
                continue  # e.g. incremental decoding steps (single new token) -> nothing to do
            n_rgb, n_mel, ppf = sp["n_rgb"], sp["n_mel"], sp["n_patches"]
            seq = out[b]
            v_patch = seq[v0:v1].view(n_rgb, ppf, -1)
            a_patch = seq[a0:a1].view(n_mel, ppf, -1)
            q_vec = seq[q0:q1].mean(dim=0).to(wdtype)
            dv, da = block(v_patch.mean(dim=1).to(wdtype), a_patch.mean(dim=1).to(wdtype), q_vec)
            new_v = v_patch + dv.to(seq.dtype).unsqueeze(1)
            new_a = a_patch + da.to(seq.dtype).unsqueeze(1)
            new_seq = torch.cat([seq[:v0], new_v.reshape(-1, seq.shape[-1]), new_a.reshape(-1, seq.shape[-1]), seq[a1:]], 0)
            if out is hidden:
                out = hidden.clone()
            out[b] = new_seq
        return out


# ----------------------------------------------------------------------------------------------------------------------
# attach / detach / save / load
# ----------------------------------------------------------------------------------------------------------------------
def unwrap(model: nn.Module) -> nn.Module:
    """Return the underlying ``LlavaQwenForCausalLM`` of a (possibly PEFT / DDP wrapped) model."""
    m = model.module if hasattr(model, "module") and not hasattr(model, "get_model") else model
    if hasattr(m, "get_base_model"):
        m = m.get_base_model()
    return m


def _decoder_layers(host) -> nn.ModuleList:
    return host.get_model().layers


def detach_qge(host) -> None:
    for layer in _decoder_layers(host):
        orig = layer.__dict__.pop("_qge_orig_forward", None)
        if orig is not None:
            layer.forward = orig
    host.qge = None


def attach_qge(model: nn.Module, layers: Iterable[int] = DEFAULT_LAYERS, inner: int = DEFAULT_INNER,
               n_heads: int = DEFAULT_HEADS, device=None, dtype=torch.float32) -> QGE:
    """Create a :class:`QGE` module, register it as ``host.qge`` and hook the selected decoder layers.

    The module is kept in fp32 (it only sees frame means, so this is cheap) while the backbone runs in bf16.
    """
    host = unwrap(model)
    dec = _decoder_layers(host)
    layers = [int(i) for i in layers]
    if any(i < 0 or i >= len(dec) for i in layers):
        raise ValueError(f"QGE layers {layers} out of range for a {len(dec)}-layer LLM")
    detach_qge(host)
    host.qge = QGE(host.config.hidden_size, layers, inner, n_heads).to(device=device, dtype=dtype)
    for block_idx, layer_idx in enumerate(layers):
        layer = dec[layer_idx]
        layer._qge_orig_forward = layer.forward

        def _make(orig, bidx):
            def _forward(*args, **kwargs):
                out = orig(*args, **kwargs)
                hidden = out[0] if isinstance(out, tuple) else out
                spans = getattr(host, "qge_spans", None)
                if not spans or host.qge is None:
                    return out
                mixed = host.qge.enhance(hidden, bidx, spans)
                return (mixed,) + tuple(out[1:]) if isinstance(out, tuple) else mixed

            return _forward

        layer.forward = _make(layer._qge_orig_forward, block_idx)
    logger.info("QGE attached: layers=%s inner=%d heads=%d params=%.2fM", layers, inner, n_heads,
                sum(p.numel() for p in host.qge.parameters()) / 1e6)
    return host.qge


def save_qge(model: nn.Module, path: str) -> None:
    host = unwrap(model)
    q = host.qge
    torch.save({"dim": q.dim, "inner": q.inner, "n_heads": q.n_heads, "layers": q.layer_at, "state_dict": q.state_dict()}, path)


def load_qge(model: nn.Module, path: str, device=None) -> QGE:
    ck = torch.load(path, map_location="cpu", weights_only=True)
    q = attach_qge(model, ck["layers"], ck["inner"], ck["n_heads"], device=device)
    q.load_state_dict(ck["state_dict"])
    return q

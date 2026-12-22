from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import ModelConfig, PlasticMemoryLayer, RMSNorm
from .v2_layers import SlidingWindowAttention, V2Config

@dataclass
class BitPlasticMoEConfig(V2Config):

    vocab_size: int = 32768
    d_model: int = 1024
    n_heads: int = 16
    n_layers: int = 20
    chunk_size: int = 32
    window_size: int = 256
    d_ff: int = 1024
    n_routed_experts: int = 16
    top_k: int = 2
    swa_every: int = 4
    swa_dropout: float = 0.0

def weight_quant_158(w: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

    gamma = w.abs().mean().clamp(min=1e-5)
    w_q = (w / gamma).round().clamp(-1.0, 1.0)
    return w_q * gamma, gamma

def activation_quant_int7(x: torch.Tensor) -> torch.Tensor:

    scale = 63.0 / x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
    x_q = (x * scale).round().clamp(-63.0, 63.0) / scale
    return x + (x_q - x).detach()

class BitLinear158(nn.Module):

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.norm = RMSNorm(in_features)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_norm = self.norm(x)
        x_q = activation_quant_int7(x_norm)
        w_dequant, _ = weight_quant_158(self.weight)

        w_ste = self.weight + (w_dequant - self.weight).detach()
        return F.linear(x_q, w_ste)

    @torch.no_grad()
    def export_ternary(self) -> Tuple[torch.Tensor, float]:

        gamma = self.weight.abs().mean().clamp(min=1e-5).item()
        w_q = (self.weight / gamma).round().clamp(-1.0, 1.0).to(torch.int8).contiguous()
        return w_q, gamma

class BitSwiGLUExpert(nn.Module):

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = BitLinear158(d_model, 2 * d_ff)
        self.w_down = BitLinear158(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)

class BitMoE(nn.Module):

    def __init__(self, cfg: BitPlasticMoEConfig):
        super().__init__()
        self.n_routed = cfg.n_routed_experts
        self.top_k = cfg.top_k

        self.router = nn.Linear(cfg.d_model, cfg.n_routed_experts, bias=False)
        self.register_buffer("router_bias", torch.zeros(cfg.n_routed_experts))

        self.shared_expert = BitSwiGLUExpert(cfg.d_model, cfg.d_ff)
        self.experts = nn.ModuleList(
            [BitSwiGLUExpert(cfg.d_model, cfg.d_ff) for _ in range(cfg.n_routed_experts)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        B, T, D = x.shape
        out = self.shared_expert(x)

        logits = self.router(x)
        scores = torch.sigmoid(logits)
        biased_scores = scores + self.router_bias
        topk_idx = biased_scores.topk(self.top_k, dim=-1).indices
        topk_weights = scores.gather(-1, topk_idx)
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        if self.training:
            with torch.no_grad():
                counts = torch.bincount(topk_idx.reshape(-1), minlength=self.n_routed).float()
                avg = counts.mean()

                self.router_bias.add_(0.001 * torch.sign(avg - counts))

        x_flat = x.reshape(-1, D)
        idx_flat = topk_idx.reshape(-1, self.top_k)
        w_flat = topk_weights.reshape(-1, self.top_k)
        routed_out = torch.zeros_like(x_flat)

        for e_id, expert in enumerate(self.experts):
            mask = idx_flat == e_id
            if not mask.any():
                continue
            tok_pos, slot_pos = mask.nonzero(as_tuple=True)
            exp_y = expert(x_flat[tok_pos])
            routed_out.index_add_(0, tok_pos, exp_y * w_flat[tok_pos, slot_pos].unsqueeze(-1))

        return out + routed_out.view(B, T, D)

def count_total_and_active_params(cfg: BitPlasticMoEConfig) -> Tuple[int, int]:

    D, DFF, V, L = cfg.d_model, cfg.d_ff, cfg.vocab_size, cfg.n_layers
    embed_params = V * D

    mixer_per_layer = 5 * D * D + 12 * D

    expert_params = 3 * D * DFF
    router_params = D * cfg.n_routed_experts

    total_experts_per_layer = (1 + cfg.n_routed_experts) * expert_params + router_params
    active_experts_per_layer = (1 + cfg.top_k) * expert_params + router_params

    total_params = embed_params + L * (mixer_per_layer + total_experts_per_layer)
    active_params = embed_params + L * (mixer_per_layer + active_experts_per_layer)
    return total_params, active_params

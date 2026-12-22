from __future__ import annotations

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

@dataclass
class ModelConfig:

    vocab_size: int = 256
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 2
    chunk_size: int = 16
    max_seq_len: int = 8192
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:

        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

class RMSNorm(nn.Module):

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:

        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight

class SwiGLU(nn.Module):

    def __init__(self, d_model: int, mult: float = 8 / 3):
        super().__init__()

        hidden = int(d_model * mult)
        hidden = ((hidden + 31) // 32) * 32
        self.w_gate_up = nn.Linear(d_model, 2 * hidden, bias=False)
        self.w_down = nn.Linear(hidden, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(gate) * up)

class PlasticMemoryLayer(nn.Module):

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.chunk_size = cfg.chunk_size

        self.w_qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)

        self.conv_q = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, padding=0, groups=cfg.d_model)
        self.conv_k = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, padding=0, groups=cfg.d_model)
        self.conv_v = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, padding=0, groups=cfg.d_model)

        self.w_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_alpha = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.w_eta = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.w_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(cfg.head_dim)

        self.W0 = nn.Parameter(torch.zeros(1, cfg.n_heads, cfg.head_dim, cfg.head_dim))

        nn.init.constant_(self.w_alpha.bias, 4.0)
        nn.init.constant_(self.w_eta.bias, -1.0)

    def init_state(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:

        W = self.W0.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1).clone()
        conv_cache = torch.zeros(batch_size, 3 * self.d_model, 3, device=device, dtype=dtype)
        return W, conv_cache

    def _apply_qkv_conv(
        self, qkv: torch.Tensor, conv_cache: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        B, T, D3 = qkv.shape
        x_t = qkv.transpose(1, 2)
        if conv_cache is None:
            conv_cache = torch.zeros(B, D3, 3, device=qkv.device, dtype=qkv.dtype)

        x_padded = torch.cat([conv_cache, x_t], dim=-1)
        new_cache = x_padded[:, :, -3:].detach()
        q_in, k_in, v_in = x_padded.chunk(3, dim=1)
        q = F.silu(self.conv_q(q_in).transpose(1, 2))
        k = F.silu(self.conv_k(k_in).transpose(1, 2))
        v = F.silu(self.conv_v(v_in).transpose(1, 2))
        return q, k, v, new_cache

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_state: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:

        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim

        if state is None:
            W, conv_cache = self.init_state(B, x.device, x.dtype)
        else:
            W, conv_cache = state

        qkv = self.w_qkv(x)
        q, k, v, new_conv_cache = self._apply_qkv_conv(qkv, conv_cache)

        q = q.view(B, T, H, dh).transpose(1, 2)
        k = k.view(B, T, H, dh).transpose(1, 2)
        v = v.view(B, T, H, dh).transpose(1, 2)

        q = F.normalize(q, p=2, dim=-1, eps=1e-6)
        k = F.normalize(k, p=2, dim=-1, eps=1e-6)

        alpha = torch.sigmoid(self.w_alpha(x)).transpose(1, 2)
        eta = torch.sigmoid(self.w_eta(x)).transpose(1, 2)
        gate = F.silu(self.w_gate(x))

        if T == 1:

            q1 = q.squeeze(2)
            k1 = k.squeeze(2)
            v1 = v.squeeze(2)
            a1 = alpha.squeeze(2).unsqueeze(-1).unsqueeze(-1)
            e1 = eta.squeeze(2).unsqueeze(-1)

            W_decayed = a1 * W
            pred = torch.einsum("bhij,bhj->bhi", W_decayed, k1)
            u1 = (v1 - pred) * e1
            W = W_decayed + torch.einsum("bhi,bhj->bhij", u1, k1)
            out = torch.einsum("bhij,bhj->bhi", W, q1).unsqueeze(2)
        else:

            C = self.chunk_size
            outputs: List[torch.Tensor] = []

            for start in range(0, T, C):
                end = min(start + C, T)
                c_len = end - start

                qc = q[:, :, start:end, :]
                kc = k[:, :, start:end, :]
                vc = v[:, :, start:end, :]
                ac = alpha[:, :, start:end]
                ec = eta[:, :, start:end]

                log_a = torch.log(ac.clamp(min=1e-5))
                cum_log_a = torch.cumsum(log_a, dim=-1)
                decay_from_start = torch.exp(cum_log_a)

                causal_mask = torch.tril(
                    torch.ones(c_len, c_len, device=x.device, dtype=torch.bool)
                )
                strict_lower = torch.tril(
                    torch.ones(c_len, c_len, device=x.device, dtype=torch.bool), diagonal=-1
                )
                diff_log_a = cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)
                diff_log_a = diff_log_a.masked_fill(~causal_mask, -1e9)
                D_mat = torch.exp(diff_log_a) * causal_mask

                KK = torch.matmul(kc, kc.transpose(-1, -2))
                L_strict = (KK * D_mat) * ec.unsqueeze(-1) * strict_lower
                eye = torch.eye(c_len, device=x.device, dtype=x.dtype)
                M_tri = eye + L_strict

                pred_base = torch.matmul(kc, W.transpose(-1, -2)) * decay_from_start.unsqueeze(-1)
                rhs = (vc - pred_base) * ec.unsqueeze(-1)

                U = torch.linalg.solve_triangular(M_tri, rhs, upper=False, unitriangular=True)

                QK = torch.matmul(qc, kc.transpose(-1, -2)) * D_mat
                base_read = torch.matmul(qc, W.transpose(-1, -2)) * decay_from_start.unsqueeze(-1)
                oc = base_read + torch.matmul(QK, U)
                outputs.append(oc)

                chunk_decay = decay_from_start[:, :, -1].unsqueeze(-1).unsqueeze(-1)
                decay_to_end = torch.exp(cum_log_a[:, :, -1:] - cum_log_a).unsqueeze(-1)
                W = chunk_decay * W + torch.matmul((U * decay_to_end).transpose(-1, -2), kc)

            out = torch.cat(outputs, dim=2)

        out = self.out_norm(out)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.w_out(out * gate)

        if return_state:
            return out, (W, new_conv_cache)
        return out, None

class PlasticBlock(nn.Module):

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.mem = PlasticMemoryLayer(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_state: bool = False,
    ):
        m_out, new_state = self.mem(self.norm1(x), state=state, return_state=return_state)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_state

class PlasticLM(nn.Module):

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([PlasticBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self):

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            nn.init.constant_(blk.mem.w_alpha.bias, 4.0)
            nn.init.constant_(blk.mem.w_eta.bias, -1.0)

    def init_brain(self, batch_size: int = 1, device: Optional[torch.device] = None):

        device = device or next(self.parameters()).device
        dtype = next(self.parameters()).dtype
        return [blk.mem.init_state(batch_size, device, dtype) for blk in self.blocks]

    def forward(
        self,
        input_ids: torch.Tensor,
        brain_state: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_state: bool = False,
    ):

        x = self.embed(input_ids)
        new_states = []
        for i, blk in enumerate(self.blocks):
            st = brain_state[i] if brain_state is not None else None
            x, new_st = blk(x, state=st, return_state=return_state)
            if return_state:
                new_states.append(new_st)
        logits = self.lm_head(self.norm_f(x))
        if return_state:
            return logits, new_states
        return logits

    @staticmethod
    def save_brain(brain_state: List[Tuple[torch.Tensor, torch.Tensor]], path: str) -> int:

        payload = [
            (W.detach().cpu().to(torch.float16), c.detach().cpu().to(torch.float16))
            for W, c in brain_state
        ]
        torch.save(payload, path)
        return os.path.getsize(path)

    @staticmethod
    def load_brain(
        path: str, device: torch.device, dtype: torch.dtype = torch.float32
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:

        payload = torch.load(path, map_location=device, weights_only=True)
        return [(W.to(device=device, dtype=dtype), c.to(device=device, dtype=dtype)) for W, c in payload]

    def state_bytes(self, batch_size: int = 1, bytes_per_elem: int = 2) -> int:

        dh = self.cfg.head_dim
        w_elems = self.cfg.n_layers * batch_size * self.cfg.n_heads * dh * dh
        conv_elems = self.cfg.n_layers * batch_size * (3 * self.cfg.d_model) * 3
        return (w_elems + conv_elems) * bytes_per_elem

def _apply_rope(x: torch.Tensor, offset: int = 0) -> torch.Tensor:

    B, H, T, dh = x.shape
    half = dh // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=x.device, dtype=x.dtype) / half))
    pos = torch.arange(offset, offset + T, device=x.device, dtype=x.dtype)
    angles = torch.outer(pos, inv_freq)
    cos = angles.cos().unsqueeze(0).unsqueeze(0)
    sin = angles.sin().unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

class CausalSelfAttention(nn.Module):

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.w_qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.w_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_kv: bool = False,
    ):
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        offset = kv_cache[0].shape[2] if kv_cache is not None else 0
        q, k, v = self.w_qkv(x).chunk(3, dim=-1)
        q = _apply_rope(q.view(B, T, H, dh).transpose(1, 2), offset=offset)
        k = _apply_rope(k.view(B, T, H, dh).transpose(1, 2), offset=offset)
        v = v.view(B, T, H, dh).transpose(1, 2)

        if kv_cache is not None:
            k = torch.cat([kv_cache[0], k], dim=2)
            v = torch.cat([kv_cache[1], v], dim=2)

        is_causal = kv_cache is None and T > 1
        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.w_out(out)
        if return_kv:
            return out, (k, v)
        return out, None

class TransformerBlock(nn.Module):

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model)

    def forward(self, x: torch.Tensor, kv_cache=None, return_kv: bool = False):
        a_out, new_kv = self.attn(self.norm1(x), kv_cache=kv_cache, return_kv=return_kv)
        x = x + a_out
        x = x + self.ffn(self.norm2(x))
        return x, new_kv

class BaselineTransformerLM(nn.Module):

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, input_ids: torch.Tensor, kv_caches=None, return_kv: bool = False):
        x = self.embed(input_ids)
        new_kvs = []
        for i, blk in enumerate(self.blocks):
            kv = kv_caches[i] if kv_caches is not None else None
            x, new_kv = blk(x, kv_cache=kv, return_kv=return_kv)
            if return_kv:
                new_kvs.append(new_kv)
        logits = self.lm_head(self.norm_f(x))
        if return_kv:
            return logits, new_kvs
        return logits

    def kv_cache_bytes(self, seq_len: int, batch_size: int = 1, bytes_per_elem: int = 2) -> int:

        return 2 * self.cfg.n_layers * batch_size * self.cfg.n_heads * seq_len * self.cfg.head_dim * bytes_per_elem

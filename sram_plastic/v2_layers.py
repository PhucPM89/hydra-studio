from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import ModelConfig, RMSNorm, SwiGLU, _apply_rope

@dataclass
class V2Config(ModelConfig):

    mlp_mem_mult: int = 2
    window_size: int = 32
    layer_types: Tuple[str, ...] = ("nonlinear", "nonlinear")

def _silu_and_grad(z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

    s = torch.sigmoid(z)
    return z * s, s * (1.0 + z * (1.0 - s))

class NonLinearPlasticMemoryLayer(nn.Module):

    def __init__(self, cfg: V2Config):
        super().__init__()
        self.d_model = cfg.d_model
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.mem_dim = cfg.head_dim * cfg.mlp_mem_mult
        self.chunk_size = cfg.chunk_size

        self.w_qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.conv_q = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, padding=0, groups=cfg.d_model)
        self.conv_k = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, padding=0, groups=cfg.d_model)
        self.conv_v = nn.Conv1d(cfg.d_model, cfg.d_model, kernel_size=4, padding=0, groups=cfg.d_model)

        self.w_gate = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_alpha = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.w_eta = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.w_eta_mlp = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
        self.w_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.out_norm = RMSNorm(cfg.head_dim)

        self.W0_lin = nn.Parameter(torch.zeros(1, cfg.n_heads, cfg.head_dim, cfg.head_dim))
        self.W1_0 = nn.Parameter(torch.randn(1, cfg.n_heads, self.mem_dim, cfg.head_dim) / math.sqrt(cfg.head_dim))
        self.W2_0 = nn.Parameter(torch.zeros(1, cfg.n_heads, cfg.head_dim, self.mem_dim))

        nn.init.constant_(self.w_alpha.bias, 4.0)
        nn.init.constant_(self.w_eta.bias, -1.0)
        nn.init.constant_(self.w_eta_mlp.bias, -1.0)

    def init_state(self, batch_size: int, device: torch.device, dtype: torch.dtype):

        W_lin = self.W0_lin.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1).clone()
        W1 = self.W1_0.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1).clone()
        W2 = self.W2_0.to(device=device, dtype=dtype).expand(batch_size, -1, -1, -1).clone()
        conv_cache = torch.zeros(batch_size, 3 * self.d_model, 3, device=device, dtype=dtype)
        return W_lin, W1, W2, conv_cache

    def _apply_qkv_conv(self, qkv: torch.Tensor, conv_cache: Optional[torch.Tensor]):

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
        state: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None,
        return_state: bool = False,
    ):

        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim

        if state is None:
            W_lin, W1, W2, conv_cache = self.init_state(B, x.device, x.dtype)
        else:
            W_lin, W1, W2, conv_cache = state

        qkv = self.w_qkv(x)
        q, k, v, new_conv_cache = self._apply_qkv_conv(qkv, conv_cache)

        q = F.normalize(q.view(B, T, H, dh).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        k = F.normalize(k.view(B, T, H, dh).transpose(1, 2), p=2, dim=-1, eps=1e-6)
        v = v.view(B, T, H, dh).transpose(1, 2)

        alpha = torch.sigmoid(self.w_alpha(x)).transpose(1, 2)
        eta = torch.sigmoid(self.w_eta(x)).transpose(1, 2)
        eta_mlp = 0.5 * torch.sigmoid(self.w_eta_mlp(x)).transpose(1, 2)
        gate = F.silu(self.w_gate(x))

        if T == 1:

            q1, k1, v1 = q.squeeze(2), k.squeeze(2), v.squeeze(2)
            a1 = alpha.squeeze(2).unsqueeze(-1).unsqueeze(-1)
            e1 = eta.squeeze(2).unsqueeze(-1)
            em = eta_mlp.squeeze(2).unsqueeze(-1)

            W_dec = a1 * W_lin
            pred_lin = torch.einsum("bhij,bhj->bhi", W_dec, k1)
            res_target = v1 - pred_lin
            W_lin = W_dec + torch.einsum("bhi,bhj->bhij", res_target * e1, k1)
            out_lin = torch.einsum("bhij,bhj->bhi", W_lin, q1)

            W1 = a1 * W1
            W2 = a1 * W2
            z1 = torch.einsum("bhmi,bhi->bhm", W1, k1)
            act1, dz1 = _silu_and_grad(z1)
            pred_mlp = torch.einsum("bhim,bhm->bhi", W2, act1)

            err2 = torch.tanh((pred_mlp - res_target.detach()) * em)
            err1 = torch.tanh(torch.einsum("bhi,bhim->bhm", err2, W2) * dz1)

            W1 = W1 - torch.einsum("bhm,bhi->bhmi", err1, k1)
            W2 = W2 - torch.einsum("bhi,bhm->bhim", err2, act1)

            out_mlp = torch.einsum("bhim,bhm->bhi", W2, F.silu(torch.einsum("bhmi,bhi->bhm", W1, q1)))
            out = (out_lin + out_mlp).unsqueeze(2)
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
                emc = eta_mlp[:, :, start:end]

                log_a = torch.log(ac.clamp(min=1e-5))
                cum_log_a = torch.cumsum(log_a, dim=-1)
                decay_from_start = torch.exp(cum_log_a)

                causal_mask = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=torch.bool))
                strict_lower = torch.tril(torch.ones(c_len, c_len, device=x.device, dtype=torch.bool), diagonal=-1)
                diff_log_a = cum_log_a.unsqueeze(-1) - cum_log_a.unsqueeze(-2)
                diff_log_a = diff_log_a.masked_fill(~causal_mask, -1e9)
                D_mat = torch.exp(diff_log_a) * causal_mask

                KK = torch.matmul(kc, kc.transpose(-1, -2))
                M_tri = torch.eye(c_len, device=x.device, dtype=x.dtype) + (KK * D_mat) * ec.unsqueeze(-1) * strict_lower
                pred_lin_base = torch.matmul(kc, W_lin.transpose(-1, -2)) * decay_from_start.unsqueeze(-1)
                res_lin = vc - pred_lin_base
                U_lin = torch.linalg.solve_triangular(M_tri, res_lin * ec.unsqueeze(-1), upper=False, unitriangular=True)

                QK_D = torch.matmul(qc, kc.transpose(-1, -2)) * D_mat
                oc_lin = torch.matmul(qc, W_lin.transpose(-1, -2)) * decay_from_start.unsqueeze(-1) + torch.matmul(QK_D, U_lin)

                pred_lin_causal = pred_lin_base + torch.matmul((KK * D_mat) * strict_lower, U_lin)
                res_target = (vc - pred_lin_causal).detach()

                Z1_k = torch.matmul(kc, W1.transpose(-1, -2)) * decay_from_start.unsqueeze(-1)
                A1_k, dZ1_k = _silu_and_grad(Z1_k)
                V_hat_mlp = torch.matmul(A1_k, W2.transpose(-1, -2)) * decay_from_start.unsqueeze(-1)

                E2 = torch.tanh((V_hat_mlp - res_target) * emc.unsqueeze(-1))
                E1 = torch.tanh(torch.matmul(E2, W2) * dZ1_k)

                Z1_q = torch.matmul(qc, W1.transpose(-1, -2)) * decay_from_start.unsqueeze(-1) - torch.matmul(QK_D, E1)
                A1_q = F.silu(Z1_q)
                AA_D = torch.matmul(A1_q, A1_k.transpose(-1, -2)) * D_mat
                oc_mlp = torch.matmul(A1_q, W2.transpose(-1, -2)) * decay_from_start.unsqueeze(-1) - torch.matmul(AA_D, E2)

                outputs.append(oc_lin + oc_mlp)

                chunk_decay = decay_from_start[:, :, -1].unsqueeze(-1).unsqueeze(-1)
                decay_to_end = torch.exp(cum_log_a[:, :, -1:] - cum_log_a).unsqueeze(-1)
                W_lin = chunk_decay * W_lin + torch.matmul((U_lin * decay_to_end).transpose(-1, -2), kc)
                W1 = chunk_decay * W1 - torch.matmul((E1 * decay_to_end).transpose(-1, -2), kc)
                W2 = chunk_decay * W2 - torch.matmul((E2 * decay_to_end).transpose(-1, -2), A1_k)

            out = torch.cat(outputs, dim=2)

        out = self.out_norm(out)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.w_out(out * gate)

        if return_state:
            return out, (W_lin, W1, W2, new_conv_cache)
        return out, None

class SlidingWindowAttention(nn.Module):

    def __init__(self, cfg: V2Config):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.head_dim
        self.window_size = cfg.window_size
        self.w_qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.w_out = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor, int]] = None,
        return_state: bool = False,
    ):
        B, T, D = x.shape
        H, dh = self.n_heads, self.head_dim
        W_win = self.window_size

        if state is not None:
            k_cache, v_cache, total_seen = state
        else:
            k_cache, v_cache, total_seen = None, None, 0

        q, k, v = self.w_qkv(x).chunk(3, dim=-1)
        q = _apply_rope(q.view(B, T, H, dh).transpose(1, 2), offset=total_seen)
        k = _apply_rope(k.view(B, T, H, dh).transpose(1, 2), offset=total_seen)
        v = v.view(B, T, H, dh).transpose(1, 2)

        if k_cache is not None:
            k_all = torch.cat([k_cache, k], dim=2)
            v_all = torch.cat([v_cache, v], dim=2)
        else:
            k_all, v_all = k, v

        S = k_all.shape[2]
        q_idx = torch.arange(S - T, S, device=x.device).unsqueeze(1)
        k_idx = torch.arange(0, S, device=x.device).unsqueeze(0)
        attn_mask = (k_idx <= q_idx) & (k_idx > q_idx - W_win)

        out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.w_out(out)

        if return_state:
            new_state = (k_all[:, :, -W_win:].detach(), v_all[:, :, -W_win:].detach(), total_seen + T)
            return out, new_state
        return out, None

class V2Block(nn.Module):

    def __init__(self, cfg: V2Config, layer_type: str):
        super().__init__()
        self.layer_type = layer_type
        self.norm1 = RMSNorm(cfg.d_model)
        if layer_type == "nonlinear":
            self.mixer = NonLinearPlasticMemoryLayer(cfg)
        elif layer_type == "swa":
            self.mixer = SlidingWindowAttention(cfg)
        else:
            from .core import PlasticMemoryLayer
            self.mixer = PlasticMemoryLayer(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg.d_model)

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False):
        m_out, new_state = self.mixer(self.norm1(x), state=state, return_state=return_state)
        x = x + m_out
        x = x + self.ffn(self.norm2(x))
        return x, new_state

class PlasticV2LM(nn.Module):

    def __init__(self, cfg: V2Config):
        super().__init__()
        self.cfg = cfg
        assert len(cfg.layer_types) == cfg.n_layers
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.blocks = nn.ModuleList([V2Block(cfg, lt) for lt in cfg.layer_types])
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self):

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, mean=0.0, std=0.02)
        for blk in self.blocks:
            if blk.layer_type == "nonlinear":
                nn.init.constant_(blk.mixer.w_alpha.bias, 4.0)
                nn.init.constant_(blk.mixer.w_eta.bias, -1.0)
                nn.init.constant_(blk.mixer.w_eta_mlp.bias, -1.0)
            elif blk.layer_type == "linear":
                nn.init.constant_(blk.mixer.w_alpha.bias, 4.0)
                nn.init.constant_(blk.mixer.w_eta.bias, -1.0)

    def forward(self, input_ids: torch.Tensor, brain_state=None, return_state: bool = False):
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
    def save_brain(brain_state, path: str) -> int:

        payload = []
        for st in brain_state:
            if len(st) == 3 and isinstance(st[2], int):
                payload.append(("swa", st[0].detach().cpu().to(torch.float16), st[1].detach().cpu().to(torch.float16), st[2]))
            elif len(st) == 4:
                payload.append(("bmlp", *(t.detach().cpu().to(torch.float16) for t in st)))
            else:
                payload.append(("lin", *(t.detach().cpu().to(torch.float16) for t in st)))
        torch.save(payload, path)
        return os.path.getsize(path)

    @staticmethod
    def load_brain(path: str, device: torch.device, dtype: torch.dtype = torch.float32):

        payload = torch.load(path, map_location=device, weights_only=True)
        restored = []
        for item in payload:
            kind = item[0]
            if kind == "swa":
                restored.append((item[1].to(device=device, dtype=dtype), item[2].to(device=device, dtype=dtype), item[3]))
            else:
                restored.append(tuple(t.to(device=device, dtype=dtype) for t in item[1:]))
        return restored

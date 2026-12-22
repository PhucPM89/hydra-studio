from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_corpus import EVAL_SAMPLES
from exp4a_real_qwen_engine import LOCAL_MODEL_DIR, MODEL_ID

ROOT = Path(__file__).resolve().parent

CALIB_TEXTS = [
    (
        "def dijkstra(graph, start):\n"
        "    import heapq\n"
        "    dist = {start: 0}\n"
        "    pq = [(0, start)]\n"
        "    while pq:\n"
        "        d, u = heapq.heappop(pq)\n"
        "        if d > dist.get(u, float('inf')):\n"
        "            continue\n"
        "        for v, w in graph.get(u, []):\n"
        "            nd = d + w\n"
        "            if nd < dist.get(v, float('inf')):\n"
        "                dist[v] = nd\n"
        "                heapq.heappush(pq, (nd, v))\n"
        "    return dist\n"
    ),
    (
        "template<typename T>\n"
        "class RingBuffer {\n"
        "    std::vector<T> buf;\n"
        "    size_t head = 0, tail = 0, cap = 0;\n"
        "public:\n"
        "    explicit RingBuffer(size_t n) : buf(n), cap(n) {}\n"
        "    bool push(const T& val) {\n"
        "        size_t next = (head + 1) % cap;\n"
        "        if (next == tail) return false;\n"
        "        buf[head] = val;\n"
        "        head = next;\n"
        "        return true;\n"
        "    }\n"
        "};\n"
    ),
    (
        "Hệ điều hành quản lý bộ nhớ ảo thông qua bảng trang nhiều cấp và bộ đệm TLB. "
        "Khi tiến trình truy cập một địa chỉ chưa có trong RAM vật lý, CPU phát sinh ngắt "
        "lỗi trang để tải dữ liệu từ ổ cứng NVMe lên bộ nhớ chính. Tối ưu cục bộ không gian "
        "và thời gian giúp giảm mạnh số lần bỏ lỡ bộ đệm và tăng thông lượng hệ thống."
    ),
    (
        "In linear algebra, the singular value decomposition factors a real matrix W into U S V^T. "
        "Low-rank projections capture the dominant energy directions when activations lie near "
        "a structured subspace, enabling fast approximate routing before sparse full-precision evaluation."
    ),
    (
        "class TrieNode:\n"
        "    def __init__(self):\n"
        "        self.children = {}\n"
        "        self.is_end = False\n"
        "def insert_word(root, word):\n"
        "    node = root\n"
        "    for ch in word:\n"
        "        node = node.children.setdefault(ch, TrieNode())\n"
        "    node.is_end = True\n"
    ),
    (
        "Cơ sở dữ liệu quan hệ sử dụng cây B+ để lưu trữ chỉ mục trên đĩa cứng nhằm giảm số lần "
        "đọc trang ngẫu nhiên. Giao dịch tuân thủ tính chất ACID thông qua nhật ký ghi trước WAL "
        "và cơ chế kiểm soát đồng thời đa phiên bản MVCC."
    ),
]


def balanced_coactivation_permutation(Z_abs: torch.Tensor, n_blocks: int) -> torch.Tensor:
    N, F_dim = Z_abs.shape
    blk_sz = F_dim // n_blocks
    feats = F.normalize(Z_abs.T.float(), p=2, dim=1)
    energy = Z_abs.float().pow(2).mean(dim=0)

    gen = torch.Generator().manual_seed(42)
    centers = feats[torch.randperm(F_dim, generator=gen)[:n_blocks]].clone()
    for _ in range(8):
        sims = feats @ centers.T
        assign = sims.argmax(dim=1)
        for b in range(n_blocks):
            m = assign == b
            if m.any():
                centers[b] = F.normalize(feats[m].mean(dim=0), p=2, dim=0)

    sims = feats @ centers.T
    order = torch.argsort(energy, descending=True)
    buckets: List[List[int]] = [[] for _ in range(n_blocks)]
    counts = [0] * n_blocks

    top_prefs = torch.argsort(sims, dim=1, descending=True).numpy()
    for idx in order.tolist():
        placed = False
        for b in top_prefs[idx]:
            if counts[b] < blk_sz:
                buckets[b].append(idx)
                counts[b] += 1
                placed = True
                break
        if not placed:
            for b in range(n_blocks):
                if counts[b] < blk_sz:
                    buckets[b].append(idx)
                    counts[b] += 1
                    break

    perm = [idx for b in range(n_blocks) for idx in buckets[b]]
    return torch.tensor(perm, dtype=torch.long)


def build_svd_router(W_gate_perm: torch.Tensor, X_cal: torch.Tensor, rank: int) -> Tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        Wg = W_gate_perm.float()
        Xc = X_cal.float()
        cov = (Xc.T @ Xc) / max(1, Xc.shape[0])
        evals, evecs = torch.linalg.eigh(cov)
        evals = torch.clamp(evals, min=1e-6)
        S_half = evecs @ torch.diag(evals.sqrt()) @ evecs.T
        S_inv = evecs @ torch.diag(evals.rsqrt()) @ evecs.T
        W_scaled = Wg @ S_half
        U, S, Vh = torch.linalg.svd(W_scaled, full_matrices=False)
        U_r = U[:, :rank] * S[:rank].unsqueeze(0)
        V_r = Vh[:rank, :] @ S_inv
        return U_r.contiguous(), V_r.contiguous()


def evaluate_model_with_policy(
    model,
    tokenizer,
    eval_ids: List[torch.Tensor],
    base_logits: List[torch.Tensor],
    perms: List[torch.Tensor],
    routers: List[Tuple[torch.Tensor, torch.Tensor]],
    n_blocks: int,
    mode: str,
    keep_ratio: float,
) -> Dict[str, float]:
    layers = model.model.layers
    k_blocks = max(1, int(round(n_blocks * keep_ratio)))
    orig_forwards = []
    block_hits = [torch.zeros(n_blocks, dtype=torch.long) for _ in layers]
    energy_recalls: List[float] = []

    if mode != "dense":
        for li, layer in enumerate(layers):
            mlp = layer.mlp
            orig_forwards.append(mlp.forward)
            perm = perms[li]
            inv_perm = torch.argsort(perm)
            U_r, V_r = routers[li]
            F_dim = perm.numel()
            blk_sz = F_dim // n_blocks

            def make_fwd(m, p, inv_p, ur, vr, idx_l):
                def sparse_fwd(x):
                    orig_shape = x.shape
                    x2 = x.reshape(-1, orig_shape[-1])
                    g = F.silu(m.gate_proj(x2))
                    u = m.up_proj(x2)
                    z = g * u

                    if mode == "unpermuted_oracle":
                        zb = z.view(-1, n_blocks, blk_sz)
                        scores = zb.pow(2).sum(dim=-1)
                        topk = scores.topk(k_blocks, dim=-1).indices
                        mask = torch.zeros_like(scores, dtype=z.dtype)
                        mask.scatter_(1, topk, 1.0)
                        z_masked = (zb * mask.unsqueeze(-1)).view_as(z)
                        e_tot = scores.sum().item() + 1e-12
                        e_kept = (scores * mask).sum().item()
                        energy_recalls.append(e_kept / e_tot)
                        for b in topk.reshape(-1).tolist():
                            block_hits[idx_l][b] += 1
                        return m.down_proj(z_masked).view(orig_shape)

                    zp = z[:, p]
                    zb = zp.view(-1, n_blocks, blk_sz)
                    true_scores = zb.pow(2).sum(dim=-1)

                    if mode == "permuted_oracle":
                        topk = true_scores.topk(k_blocks, dim=-1).indices
                    elif mode == "permuted_svd_router":
                        g_approx = F.silu((x2 @ vr.T) @ ur.T)
                        gb = g_approx.view(-1, n_blocks, blk_sz)
                        pred_scores = gb.pow(2).sum(dim=-1)
                        topk = pred_scores.topk(k_blocks, dim=-1).indices
                    else:
                        raise ValueError(mode)

                    mask = torch.zeros_like(true_scores, dtype=z.dtype)
                    mask.scatter_(1, topk, 1.0)
                    e_tot = true_scores.sum().item() + 1e-12
                    e_kept = (true_scores * mask).sum().item()
                    energy_recalls.append(e_kept / e_tot)
                    for b in topk.reshape(-1).tolist():
                        block_hits[idx_l][b] += 1

                    zp_masked = (zb * mask.unsqueeze(-1)).view_as(zp)
                    z_restored = zp_masked[:, inv_p]
                    return m.down_proj(z_restored).view(orig_shape)
                return sparse_fwd

            mlp.forward = make_fwd(mlp, perm, inv_perm, U_r, V_r, li)

    total_nll = 0.0
    total_toks = 0
    top1_agree = 0
    top1_total = 0

    try:
        with torch.no_grad():
            for s_idx, ids in enumerate(eval_ids):
                out = model(ids).logits[0]
                shift_logits = out[:-1, :]
                shift_labels = ids[0, 1:]
                nll = F.cross_entropy(shift_logits, shift_labels, reduction="sum").item()
                total_nll += nll
                total_toks += shift_labels.numel()
                if base_logits:
                    ref_pred = base_logits[s_idx][:-1, :].argmax(dim=-1)
                    cur_pred = shift_logits.argmax(dim=-1)
                    top1_agree += (ref_pred == cur_pred).sum().item()
                    top1_total += ref_pred.numel()
    finally:
        if mode != "dense":
            for layer, orig_f in zip(layers, orig_forwards):
                layer.mlp.forward = orig_f

    ws_ratios = []
    if mode != "dense":
        for h in block_hits:
            s_h = torch.sort(h.float(), descending=True).values
            csum = torch.cumsum(s_h, dim=0)
            tot = s_h.sum().item() + 1e-12
            n90 = int((csum < 0.90 * tot).sum().item()) + 1
            ws_ratios.append(n90 / float(n_blocks))

    return {
        "ppl": math.exp(total_nll / max(1, total_toks)),
        "top1_match_pct": 100.0 * top1_agree / max(1, top1_total) if top1_total else 100.0,
        "energy_recall_pct": 100.0 * float(np.mean(energy_recalls)) if energy_recalls else 100.0,
        "working_set_90pct_blocks": 100.0 * float(np.mean(ws_ratios)) if ws_ratios else 100.0,
    }


def main():
    t0 = time.perf_counter()
    print("=============================================================================")
    print("  GATE 1 — REAL MATH PROOF: Co-Activation Pi-Rewiring + SVD Router (Qwen 1.5B)")
    print("=============================================================================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        cache_dir=str(LOCAL_MODEL_DIR),
        torch_dtype=torch.float32,
    )
    model.eval()

    eval_ids = [tokenizer(s["text"], return_tensors="pt").input_ids for s in EVAL_SAMPLES]
    calib_ids = [tokenizer(t, return_tensors="pt").input_ids for t in CALIB_TEXTS]

    base_logits = []
    with torch.no_grad():
        for ids in eval_ids:
            base_logits.append(model(ids).logits[0].clone())
    dense_res = evaluate_model_with_policy(model, tokenizer, eval_ids, base_logits, [], [], 64, "dense", 1.0)
    print(f"  [Dense 100% Baseline]  PPL = {dense_res['ppl']:.3f} | Top-1 Match = 100.0%", flush=True)

    n_layers = len(model.model.layers)
    n_blocks = 64
    svd_rank = 128

    layer_X: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    layer_Z: List[List[torch.Tensor]] = [[] for _ in range(n_layers)]
    hooks = []

    for li, layer in enumerate(model.model.layers):
        def make_hook(idx_l, mlp):
            def hook(_mod, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1])
                with torch.no_grad():
                    z = F.silu(mlp.gate_proj(x)) * mlp.up_proj(x)
                layer_X[idx_l].append(x.cpu())
                layer_Z[idx_l].append(z.abs().cpu())
            return hook
        hooks.append(layer.mlp.register_forward_hook(make_hook(li, layer.mlp)))

    with torch.no_grad():
        for ids in calib_ids:
            model(ids)
    for h in hooks:
        h.remove()

    print(f"  Calibrated {sum(x.shape[0] for x in layer_X[0])} OOD tokens across {n_layers} layers. Computing Pi-Rewiring + SVD({svd_rank})...", flush=True)

    perms: List[torch.Tensor] = []
    routers: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for li, layer in enumerate(model.model.layers):
        Xc = torch.cat(layer_X[li], dim=0)
        Zc = torch.cat(layer_Z[li], dim=0)
        perm = balanced_coactivation_permutation(Zc, n_blocks)
        Wg_perm = layer.mlp.gate_proj.weight.detach()[perm, :]
        U_r, V_r = build_svd_router(Wg_perm, Xc, svd_rank)
        perms.append(perm)
        routers.append((U_r, V_r))

    print(f"  Surgery finished in {time.perf_counter() - t0:.1f}s. Running real OOD evaluation on eval_corpus.py...\n", flush=True)

    results = {"dense_baseline": dense_res, "grid": []}
    header = f"  {'Mode':<22s} | {'Keep':>5s} | {'PPL':>7s} | {'Top1-Match':>10s} | {'Energy%':>8s} | {'WS90%-Blks':>10s}"
    print(header)
    print("  " + "-" * (len(header) - 2), flush=True)

    for keep in [0.50, 0.35, 0.25]:
        for mode in ["unpermuted_oracle", "permuted_oracle", "permuted_svd_router"]:
            r = evaluate_model_with_policy(model, tokenizer, eval_ids, base_logits, perms, routers, n_blocks, mode, keep)
            row = {"mode": mode, "keep": keep, **r}
            results["grid"].append(row)
            print(
                f"  {mode:<22s} | {int(keep*100):4d}% | {r['ppl']:7.3f} | {r['top1_match_pct']:9.2f}% | "
                f"{r['energy_recall_pct']:7.2f}% | {r['working_set_90pct_blocks']:9.1f}%",
                flush=True,
            )
        print("  " + "-" * (len(header) - 2), flush=True)

    out_path = ROOT / "benchmarks" / "exp6_gate1_spectral_fold.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"  Saved: {out_path} (total {time.perf_counter() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

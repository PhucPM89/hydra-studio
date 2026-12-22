from __future__ import annotations

import os
import time
from typing import Tuple

import torch
import torch.nn.functional as F

from sram_plastic import BaselineTransformerLM, ModelConfig, PlasticLM

PAD_ID = 0
QUERY_SEP = 1
KEY_START, NUM_KEYS = 2, 32
VAL_START, NUM_VALS = 34, 32
NOISE_START, NUM_NOISE = 66, 62
VOCAB_SIZE = 128

def make_recall_batch(
    batch_size: int,
    n_pairs: int = 6,
    n_distractors: int = 16,
    n_queries: int = 6,
    device: torch.device = torch.device("cpu"),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    seq_len = 2 * n_pairs + n_distractors + 3 * n_queries
    seq = torch.zeros(batch_size, seq_len, dtype=torch.long, device=device)
    query_mask = torch.zeros(batch_size, seq_len - 1, dtype=torch.bool, device=device)

    for b in range(batch_size):

        keys = torch.randperm(NUM_KEYS, device=device)[:n_pairs] + KEY_START
        vals = torch.randint(0, NUM_VALS, (n_pairs,), device=device) + VAL_START
        pos = 0
        for i in range(n_pairs):
            seq[b, pos] = keys[i]
            seq[b, pos + 1] = vals[i]
            pos += 2

        noise = torch.randint(0, NUM_NOISE, (n_distractors,), device=device) + NOISE_START
        seq[b, pos : pos + n_distractors] = noise
        pos += n_distractors

        q_idx = torch.randperm(n_pairs, device=device)[:n_queries]
        for qi in q_idx:
            seq[b, pos] = QUERY_SEP
            seq[b, pos + 1] = keys[qi]
            seq[b, pos + 2] = vals[qi]

            query_mask[b, pos + 1] = True
            pos += 3

    return seq[:, :-1], seq[:, 1:], query_mask

def count_params(model: torch.nn.Module) -> int:

    return sum(p.numel() for p in model.parameters())

def train_model(name: str, model: torch.nn.Module, steps: int = 600, lr: float = 6e-3):

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr * 0.1)
    t0 = time.perf_counter()
    print(f"\n--- Huấn luyện {name} ({count_params(model):,} tham số) ---", flush=True)
    for step in range(1, steps + 1):

        d_train = int(torch.randint(4, 25, (1,)).item())
        x, y, qmask = make_recall_batch(batch_size=64, n_pairs=6, n_distractors=d_train, n_queries=6)
        logits = model(x)
        loss = F.cross_entropy(logits[qmask], y[qmask])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        scheduler.step()

        if step in (1, 150, 350, steps):
            with torch.no_grad():
                vx1, vy1, vm1 = make_recall_batch(batch_size=128, n_pairs=6, n_distractors=16, n_queries=6)
                acc_16 = (model(vx1)[vm1].argmax(dim=-1) == vy1[vm1]).float().mean().item() * 100.0
                vx2, vy2, vm2 = make_recall_batch(batch_size=128, n_pairs=6, n_distractors=64, n_queries=6)
                acc_64 = (model(vx2)[vm2].argmax(dim=-1) == vy2[vm2]).float().mean().item() * 100.0
                elapsed = time.perf_counter() - t0
                print(
                    f"  step {step:3d}/{steps} | loss={loss.item():.4f} | "
                    f"recall(16 nhiễu)={acc_16:5.1f}% | ngoại suy(64 nhiễu)={acc_64:5.1f}% | {elapsed:5.1f}s",
                    flush=True,
                )
    return model

@torch.no_grad()
def test_persistent_brain(plastic_model: PlasticLM, brain_path: str):

    print("\n=== CHỨNG MINH B: Não Sống Lưu Đĩa (Lưu/Nạp W_fast, 0 token lịch sử) ===", flush=True)
    plastic_model.eval()
    n_pairs = 6
    n_distractors = 32

    keys = torch.randperm(NUM_KEYS)[:n_pairs] + KEY_START
    vals = torch.randint(0, NUM_VALS, (n_pairs,)) + VAL_START
    doc_tokens = []
    for i in range(n_pairs):
        doc_tokens.extend([keys[i].item(), vals[i].item()])
    noise = (torch.randint(0, NUM_NOISE, (n_distractors,)) + NOISE_START).tolist()
    doc_tokens.extend(noise)
    doc_tensor = torch.tensor([doc_tokens], dtype=torch.long)

    _, learned_brain = plastic_model(doc_tensor, brain_state=None, return_state=True)
    file_bytes = plastic_model.save_brain(learned_brain, brain_path)
    print(f"  1. Đã nạp tài liệu mới {len(doc_tokens)} token ({n_pairs} cặp KV + {n_distractors} nhiễu).")
    print(f"  2. Đã lưu não sống ra `{brain_path}` (chỉ {file_bytes / 1024:.2f} KB trên ổ cứng).")

    del doc_tensor, learned_brain

    reloaded_brain = plastic_model.load_brain(brain_path, device=torch.device("cpu"))
    correct = 0
    for i in range(n_pairs):
        q_tensor = torch.tensor([[QUERY_SEP, keys[i].item()]], dtype=torch.long)
        logits, _ = plastic_model(q_tensor, brain_state=reloaded_brain, return_state=True)
        pred_val = logits[0, -1].argmax().item()
        is_ok = pred_val == vals[i].item()
        correct += int(is_ok)
        status = "ĐÚNG" if is_ok else f"SAI (ra {pred_val})"
        print(f"     Hỏi lạnh Key={keys[i].item():2d} -> Đáp án={vals[i].item():2d} | Model đoán={pred_val:2d} [{status}]")

    print(f"  => Tỷ lệ nhớ lạnh từ file não (0 prompt cũ): {correct}/{n_pairs} ({100*correct/n_pairs:.1f}%)")

@torch.no_grad()
def test_scaling(plastic_model: PlasticLM, trans_model: BaselineTransformerLM):

    print("\n=== CHỨNG MINH C: Scaling Bộ nhớ Trạng thái & Độ trễ (Context 128 -> 4096) ===")
    plastic_model.eval()
    trans_model.eval()

    print(
        f"  {'Context':>8s} | {'Plastic State':>14s} | {'Trans KV-Cache':>15s} | "
        f"{'Plastic ms/tok':>14s} | {'Trans ms/tok':>13s}"
    )
    print("  " + "-" * 76)

    for ctx in (128, 512, 1024, 2048, 4096):
        dummy_prefix = torch.randint(0, VOCAB_SIZE, (1, ctx))
        _, p_state = plastic_model(dummy_prefix, return_state=True)
        _, t_kv = trans_model(dummy_prefix, return_kv=True)

        next_tok = torch.randint(0, VOCAB_SIZE, (1, 1))
        n_iters = 40

        t0 = time.perf_counter()
        st = p_state
        for _ in range(n_iters):
            _, st = plastic_model(next_tok, brain_state=st, return_state=True)
        p_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        t0 = time.perf_counter()
        kv = t_kv
        for _ in range(n_iters):
            _, kv = trans_model(next_tok, kv_caches=kv, return_kv=True)
        t_ms = (time.perf_counter() - t0) * 1000.0 / n_iters

        p_kb = plastic_model.state_bytes(batch_size=1, bytes_per_elem=2) / 1024.0
        t_kb = trans_model.kv_cache_bytes(seq_len=ctx, batch_size=1, bytes_per_elem=2) / 1024.0

        print(
            f"  {ctx:8d} | {p_kb:11.1f} KB | {t_kb:12.1f} KB | "
            f"{p_ms:11.3f} ms | {t_ms:10.3f} ms"
        )

@torch.no_grad()
def verify_chunk_vs_sequential_equivalence(plastic_model: PlasticLM):

    plastic_model.eval()
    x = torch.randint(0, VOCAB_SIZE, (2, 37))
    logits_chunk, state_chunk = plastic_model(x, return_state=True)

    st = None
    step_logits = []
    for t in range(x.shape[1]):
        lt, st = plastic_model(x[:, t : t + 1], brain_state=st, return_state=True)
        step_logits.append(lt)
    logits_seq = torch.cat(step_logits, dim=1)

    max_logit_diff = (logits_chunk - logits_seq).abs().max().item()
    max_w_diff = max(
        (state_chunk[i][0] - st[i][0]).abs().max().item()
        for i in range(len(state_chunk))
    )
    print(f"  [Unit Test] Chunked WY vs Tuần tự O(1): sai_số_logit={max_logit_diff:.2e}, sai_số_W={max_w_diff:.2e}")
    assert max_logit_diff < 1e-4 and max_w_diff < 1e-4, "Công thức Chunked WY lệch so với chạy tuần tự!"

def main():

    torch.manual_seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    cfg = ModelConfig(
        vocab_size=VOCAB_SIZE,
        d_model=128,
        n_heads=4,
        n_layers=2,
        chunk_size=16,
        max_seq_len=8192,
    )

    plastic = PlasticLM(cfg)
    transformer = BaselineTransformerLM(cfg)

    print("=========================================================================")
    print("  SRAM-PLASTIC — Bước 1: Kiểm chứng Nguyên lý (Chạy trên CPU, $0)")
    print("=========================================================================")
    head_kb = (cfg.head_dim * cfg.head_dim * 2) / 1024.0
    print(f"  Kích thước W_fast mỗi head: {cfg.head_dim}x{cfg.head_dim} FP16 = {head_kb:.2f} KB (gọn trong 32 KB L1 Cache!)")
    verify_chunk_vs_sequential_equivalence(plastic)

    train_model("SRAM-PLASTIC (0% Attention — Exact WY Delta)", plastic, steps=600, lr=6e-3)
    train_model("Baseline Transformer (RoPE + Softmax Attention)", transformer, steps=600, lr=6e-3)

    brain_file = os.path.join(os.path.dirname(__file__), "brain_state.pt")
    test_persistent_brain(plastic, brain_file)

    test_scaling(plastic, transformer)

if __name__ == "__main__":
    main()

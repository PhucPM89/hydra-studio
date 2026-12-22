from __future__ import annotations

import os
import time
from typing import Tuple

import torch
import torch.nn.functional as F

from sram_plastic import BaselineTransformerLM, ModelConfig, PlasticLM
from sram_plastic.v2_layers import PlasticV2LM, V2Config

PAD_ID = 0
QUERY_SEP = 1
KEY_START, NUM_KEYS = 2, 32
VAL_START, NUM_VALS = 34, 32
NOISE_START, NUM_NOISE = 66, 62
VOCAB_SIZE = 128

def make_stress_batch(
    batch_size: int,
    n_pairs: int,
    n_distractors: int,
    n_queries: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    seq_len = 2 * n_pairs + n_distractors + 3 * n_queries
    seq = torch.zeros(batch_size, seq_len, dtype=torch.long)
    qmask = torch.zeros(batch_size, seq_len - 1, dtype=torch.bool)

    for b in range(batch_size):
        keys = torch.randperm(NUM_KEYS)[:n_pairs] + KEY_START
        vals = torch.randint(0, NUM_VALS, (n_pairs,)) + VAL_START
        pos = 0
        for i in range(n_pairs):
            seq[b, pos] = keys[i]
            seq[b, pos + 1] = vals[i]
            pos += 2
        seq[b, pos : pos + n_distractors] = torch.randint(0, NUM_NOISE, (n_distractors,)) + NOISE_START
        pos += n_distractors

        q_idx = torch.randperm(n_pairs)[:n_queries]
        for qi in q_idx:
            seq[b, pos] = QUERY_SEP
            seq[b, pos + 1] = keys[qi]
            seq[b, pos + 2] = vals[qi]
            qmask[b, pos + 1] = True
            pos += 3

    return seq[:, :-1], seq[:, 1:], qmask

def count_params(m: torch.nn.Module) -> int:

    return sum(p.numel() for p in m.parameters())

def train_and_eval(name: str, model: torch.nn.Module, steps: int, lr: float):

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.0)

    def lr_lambda(step: int) -> float:
        warmup = 30
        if step < warmup:
            return float(step + 1) / float(warmup)
        progress = float(step - warmup) / float(max(1, steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.14159265)).item())

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    t0 = time.perf_counter()
    print(f"\n--- {name} ({count_params(model):,} params, lr={lr}) ---", flush=True)

    for step in range(1, steps + 1):
        d_noise = int(torch.randint(4, 21, (1,)).item())
        x, y, qm = make_stress_batch(batch_size=64, n_pairs=6, n_distractors=d_noise, n_queries=6)
        logits = model(x)
        loss = F.cross_entropy(logits[qm], y[qm])

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step in (1, steps // 2, steps):
            with torch.no_grad():
                vx1, vy1, vm1 = make_stress_batch(128, n_pairs=6, n_distractors=16, n_queries=6)
                acc_6 = (model(vx1)[vm1].argmax(-1) == vy1[vm1]).float().mean().item() * 100.0
                vx2, vy2, vm2 = make_stress_batch(128, n_pairs=18, n_distractors=16, n_queries=12)
                acc_18 = (model(vx2)[vm2].argmax(-1) == vy2[vm2]).float().mean().item() * 100.0
                vx3, vy3, vm3 = make_stress_batch(128, n_pairs=6, n_distractors=64, n_queries=6)
                acc_64 = (model(vx3)[vm3].argmax(-1) == vy3[vm3]).float().mean().item() * 100.0

                print(
                    f"  step {step:3d}/{steps} | loss={loss.item():.3f} | "
                    f"6-cặp={acc_6:5.1f}% | QUÁ TẢI 18-cặp={acc_18:5.1f}% | "
                    f"64-nhiễu={acc_64:5.1f}% | {time.perf_counter()-t0:4.1f}s",
                    flush=True,
                )
    return acc_6, acc_18, acc_64

@torch.no_grad()
def test_v2_persistent_brain(model: PlasticV2LM, brain_path: str):

    print("\n=== KIỂM CHỨNG NÃO SỐNG PHI TUYẾN (Boosted TTT-MLP Save/Load, 0 prompt cũ) ===", flush=True)
    model.eval()
    n_pairs = 8
    keys = torch.randperm(NUM_KEYS)[:n_pairs] + KEY_START
    vals = torch.randint(0, NUM_VALS, (n_pairs,)) + VAL_START
    doc = []
    for i in range(n_pairs):
        doc.extend([keys[i].item(), vals[i].item()])
    doc.extend((torch.randint(0, NUM_NOISE, (32,)) + NOISE_START).tolist())

    _, brain = model(torch.tensor([doc], dtype=torch.long), return_state=True)
    fbytes = model.save_brain(brain, brain_path)
    del doc, brain

    reloaded = model.load_brain(brain_path, device=torch.device("cpu"))
    ok = 0
    for i in range(n_pairs):
        q = torch.tensor([[QUERY_SEP, keys[i].item()]], dtype=torch.long)
        logits, _ = model(q, brain_state=reloaded, return_state=True)
        pred = logits[0, -1].argmax().item()
        ok += int(pred == vals[i].item())
    print(f"  File não sống v2: `{brain_path}` ({fbytes/1024:.2f} KB trên ổ cứng)")
    print(f"  => Nhớ lạnh 8 cặp (sau 32 nhiễu, 0 prompt cũ): {ok}/{n_pairs} ({100*ok/n_pairs:.1f}%)", flush=True)

def main():
    torch.manual_seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    base_cfg = ModelConfig(vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_layers=2, chunk_size=16)
    mlp_cfg = V2Config(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_layers=2, chunk_size=16,
        mlp_mem_mult=2, window_size=32, layer_types=("nonlinear", "nonlinear"),
    )
    hyb_cfg = V2Config(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_layers=2, chunk_size=16,
        mlp_mem_mult=2, window_size=32, layer_types=("nonlinear", "swa"),
    )

    print("=========================================================================")
    print("  BƯỚC 2.5 — ĐỐI CHỨNG CÔNG BẰNG: LINEAR vs ZERO-INIT TTT-MLP vs TRANSFORMER")
    print("  Train 6 cặp (4-20 nhiễu, 500 bước) -> Test 6 cặp / QUÁ TẢI 18 cặp / 64 nhiễu")
    print("=========================================================================", flush=True)

    m_lin = PlasticLM(base_cfg)
    m_mlp = PlasticV2LM(mlp_cfg)
    m_hyb_lin = PlasticV2LM(V2Config(
        vocab_size=VOCAB_SIZE, d_model=128, n_heads=4, n_layers=2, chunk_size=16,
        window_size=32, layer_types=("linear", "swa"),
    ))
    m_trn = BaselineTransformerLM(base_cfg)

    steps = 500
    res_lin = train_and_eval("[1] SRAM-PLASTIC v1 (Linear W_fast)", m_lin, steps=steps, lr=6e-3)
    res_mlp = train_and_eval("[2] SRAM-PLASTIC v2-MLP (Zero-Init Boosted TTT-MLP)", m_mlp, steps=steps, lr=6e-3)
    res_hyb = train_and_eval("[3] SRAM-PLASTIC v2-Hybrid (Linear W_fast + SWA O(1))", m_hyb_lin, steps=steps, lr=5e-3)
    res_trn = train_and_eval("[4] Baseline Transformer (Fair RoPE, lr=2e-3)", m_trn, steps=steps, lr=2e-3)

    print("\n================ BẢNG TỔNG KẾT STRESS-TEST (d=128, dh=32) ================")
    print(f"  {'Kiến trúc':<54s} | {'6 cặp':>6s} | {'QUÁ TẢI 18':>10s} | {'64 nhiễu':>8s}")
    print("  " + "-" * 88)
    for label, (a1, a2, a3) in [
        ("[1] SRAM-PLASTIC v1 (Linear W_fast)", res_lin),
        ("[2] SRAM-PLASTIC v2-MLP (Zero-Init Boosted TTT-MLP)", res_mlp),
        ("[3] SRAM-PLASTIC v2-Hybrid (Linear W_fast + SWA O(1))", res_hyb),
        ("[4] Baseline Transformer (Fair RoPE)", res_trn),
    ]:
        print(f"  {label:<54s} | {a1:5.1f}% | {a2:9.1f}% | {a3:7.1f}%")

    test_v2_persistent_brain(m_mlp, os.path.join(os.path.dirname(__file__), "brain_v2_mlp.pt"))

if __name__ == "__main__":
    main()

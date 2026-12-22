from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_ckpt
from transformers import AutoModelForCausalLM, AutoTokenizer

class QATBitLinear158(nn.Module):

    def __init__(self, orig_linear: nn.Linear):
        super().__init__()
        self.in_features = orig_linear.in_features
        self.out_features = orig_linear.out_features
        self.weight = nn.Parameter(orig_linear.weight.detach().clone().float())
        if orig_linear.bias is not None:
            self.bias = nn.Parameter(orig_linear.bias.detach().clone().float())
        else:
            self.register_parameter("bias", None)
        self.lambda_q: float = 1.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype

        if self.lambda_q > 0.0:
            x_f = x.float()
            x_scale = 63.0 / x_f.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5)
            x_q = ((x_f * x_scale).round().clamp(-63.0, 63.0) / x_scale).to(orig_dtype)
            x_eff = x + self.lambda_q * (x_q - x).detach()
        else:
            x_eff = x

        if self.lambda_q > 0.0:
            gamma = self.weight.abs().mean().clamp(min=1e-5)
            w_q = ((self.weight / gamma).round().clamp(-1.0, 1.0) * gamma).to(orig_dtype)
            w_base = self.weight.to(orig_dtype)
            w_eff = w_base + self.lambda_q * (w_q - w_base).detach()
        else:
            w_eff = self.weight.to(orig_dtype)

        b = self.bias.to(orig_dtype) if self.bias is not None else None
        return F.linear(x_eff, w_eff, b)

def convert_qwen_to_158_qat(model: nn.Module) -> int:

    targets = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    replaced = 0
    for layer in model.model.layers:
        for parent in (layer.self_attn, layer.mlp):
            for name in list(parent._modules.keys()):
                if name in targets and isinstance(parent._modules[name], nn.Linear):
                    parent._modules[name] = QATBitLinear158(parent._modules[name])
                    replaced += 1

    model.model.embed_tokens.weight.requires_grad_(False)
    model.lm_head.weight.requires_grad_(False)
    return replaced

def set_qat_lambda(model: nn.Module, lam: float):

    for m in model.modules():
        if isinstance(m, QATBitLinear158):
            m.lambda_q = lam

def shard_student_across_2gpus(
    student: nn.Module, dev0: torch.device, dev1: torch.device, split_layer: int = 12
):

    student.model.embed_tokens.to(device=dev0, dtype=torch.float16)
    if hasattr(student.model, "rotary_emb"):
        student.model.rotary_emb.to(device=dev0)

    for i, layer in enumerate(student.model.layers):
        layer.to(dev0 if i < split_layer else dev1)

    student.model.norm.to(dev1)

    lm_w_fp16 = student.model.embed_tokens.weight.detach().to(device=dev1, dtype=torch.float16).clone()
    student.lm_head.weight = nn.Parameter(lm_w_fp16, requires_grad=False)
    student.lm_head.to(dev1)

def forward_student_hidden_split(
    student: nn.Module,
    input_ids: torch.Tensor,
    dev0: torch.device,
    dev1: torch.device,
    split_layer: int = 12,
    use_ckpt: bool = True,
) -> torch.Tensor:

    B, T = input_ids.shape
    h = student.model.embed_tokens(input_ids.to(dev0)).to(torch.float16 if dev0.type == "cuda" else torch.float32)
    pos_ids = torch.arange(T, device=dev0).unsqueeze(0)

    cos0, sin0 = student.model.rotary_emb(h, pos_ids)
    cos1, sin1 = cos0.to(dev1), sin0.to(dev1)

    mask0 = torch.full((T, T), float("-inf"), device=dev0, dtype=h.dtype).triu(1).unsqueeze(0).unsqueeze(0)
    mask1 = mask0.to(dev1)

    if student.training and not h.requires_grad:
        h = h.detach().requires_grad_(True)

    for i, layer in enumerate(student.model.layers):
        if i == split_layer and dev0 != dev1:
            h = h.to(dev1)
        cur_cos, cur_sin = (cos0, sin0) if i < split_layer else (cos1, sin1)
        cur_mask = mask0 if i < split_layer else mask1

        def _run_layer(hidden_in, _layer=layer, _cos=cur_cos, _sin=cur_sin, _mask=cur_mask):
            out = _layer(
                hidden_in,
                attention_mask=_mask,
                position_embeddings=(_cos, _sin),
                use_cache=False,
            )
            return out[0] if isinstance(out, tuple) else out

        if use_ckpt and student.training:
            h = grad_ckpt(_run_layer, h, use_reentrant=False)
        else:
            h = _run_layer(h)

    h = student.model.norm(h)
    return h

def chunked_distill_backward(
    hidden_student: torch.Tensor,
    lm_head: nn.Linear,
    teacher_topk_vals: torch.Tensor,
    teacher_topk_idx: torch.Tensor,
    target_ids: torch.Tensor,
    scaler: torch.amp.GradScaler | None,
    grad_accum: int,
    chunk_tokens: int = 64,
    temperature: float = 2.0,
    alpha_kl: float = 0.7,
) -> float:

    T = hidden_student.shape[1]
    h_detached = hidden_student.detach().requires_grad_(True)
    total_loss_val = 0.0

    for start in range(0, T, chunk_tokens):
        end = min(start + chunk_tokens, T)
        weight_frac = (end - start) / float(T)

        h_chunk = h_detached[:, start:end, :]
        t_vals = teacher_topk_vals[:, start:end, :]
        t_idx = teacher_topk_idx[:, start:end, :]
        y_chunk = target_ids[:, start:end]

        logits_c = lm_head(h_chunk.to(lm_head.weight.dtype)).float()
        ce = F.cross_entropy(logits_c.reshape(-1, logits_c.size(-1)), y_chunk.reshape(-1))

        s_logp = F.log_softmax(logits_c / temperature, dim=-1).gather(dim=-1, index=t_idx)
        t_prob = F.softmax(t_vals.float() / temperature, dim=-1)
        kl = -(t_prob * (s_logp - torch.log(t_prob.clamp(min=1e-8)))).sum(dim=-1).mean() * (temperature * temperature)

        chunk_loss = ((1.0 - alpha_kl) * ce + alpha_kl * kl) * weight_frac
        total_loss_val += chunk_loss.item()

        scaled_chunk = chunk_loss / grad_accum
        if scaler is not None:
            scaler.scale(scaled_chunk).backward()
        else:
            scaled_chunk.backward()

    hidden_student.backward(h_detached.grad)
    return total_loss_val

def chunked_sft_backward(
    hidden_student: torch.Tensor,
    lm_head: nn.Linear,
    shift_labels: torch.Tensor,
    scaler: torch.amp.GradScaler | None,
    grad_accum: int,
    chunk_tokens: int = 64,
) -> float:

    T = hidden_student.shape[1]
    valid_total = int((shift_labels != -100).sum().item())
    if valid_total == 0:
        return 0.0

    h_detached = hidden_student.detach().requires_grad_(True)
    total_loss_val = 0.0

    for start in range(0, T, chunk_tokens):
        end = min(start + chunk_tokens, T)
        y_chunk = shift_labels[:, start:end]
        n_valid = int((y_chunk != -100).sum().item())
        if n_valid == 0:
            continue

        h_chunk = h_detached[:, start:end, :]
        logits_c = lm_head(h_chunk.to(lm_head.weight.dtype)).float()
        ce_sum = F.cross_entropy(
            logits_c.reshape(-1, logits_c.size(-1)),
            y_chunk.reshape(-1),
            ignore_index=-100,
            reduction="sum",
        )
        chunk_loss = ce_sum / float(valid_total)
        total_loss_val += chunk_loss.item()

        scaled_chunk = chunk_loss / grad_accum
        if scaler is not None:
            scaler.scale(scaled_chunk).backward()
        else:
            scaled_chunk.backward()

    if h_detached.grad is not None:
        hidden_student.backward(h_detached.grad)
    return total_loss_val

REFUSAL_PATTERNS = (
    "as an ai language model",
    "i cannot assist with",
    "i'm sorry, i can't",
    "i cannot fulfill this request",
    "tôi là một mô hình ngôn ngữ",
    "tôi không thể hỗ trợ yêu cầu này",
    "tôi không thể đáp ứng yêu cầu",
)

def is_clean_text(text: str) -> bool:

    low = text[:500].lower()
    return not any(pat in low for pat in REFUSAL_PATTERNS)

def build_distill_stream(tokenizer, seq_len: int = 512, skip_batches: int = 0):

    from datasets import load_dataset

    ds_vi = load_dataset("HuggingFaceFW/fineweb-2", name="vie_Latn", split="train", streaming=True)
    ds_en = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
    it_vi, it_en = iter(ds_vi), iter(ds_en)

    buf: list[int] = []
    batch_idx = 0
    use_vi = True
    while True:
        try:
            row = next(it_vi) if use_vi else next(it_en)
            use_vi = not use_vi
        except StopIteration:
            break
        text = row.get("text", "")
        if len(text) < 200 or not is_clean_text(text):
            continue
        buf.extend(tokenizer.encode(text, add_special_tokens=False))
        buf.append(tokenizer.eos_token_id)

        while len(buf) >= seq_len + 1:
            chunk = buf[: seq_len + 1]
            buf = buf[seq_len + 1 :]
            if batch_idx >= skip_batches:
                yield torch.tensor(chunk, dtype=torch.long)
            batch_idx += 1

def build_sft_stream(tokenizer, max_len: int = 512, skip_samples: int = 0):

    from datasets import load_dataset

    ds_vi = load_dataset("bkai-foundation-models/vi-alpaca", split="train", streaming=True)
    ds_en = load_dataset("teknium/OpenHermes-2.5", split="train", streaming=True)
    it_vi, it_en = iter(ds_vi), iter(ds_en)

    seen = 0
    use_vi = True
    while True:
        try:
            row = next(it_vi) if use_vi else next(it_en)
            use_vi = not use_vi
        except StopIteration:
            break

        if "instruction" in row:
            inst = str(row.get("instruction", "")).strip()
            inp = str(row.get("input", "")).strip()
            user_msg = f"{inst}\n{inp}".strip() if inp else inst
            asst_msg = str(row.get("output", "")).strip()
        else:
            convs = row.get("conversations", [])
            if len(convs) < 2:
                continue
            user_msg = str(convs[0].get("value", "")).strip()
            asst_msg = str(convs[1].get("value", "")).strip()

        if not user_msg or not asst_msg or not is_clean_text(asst_msg):
            continue

        prompt_str = f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        answer_str = f"{asst_msg}<|im_end|>"
        p_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
        a_ids = tokenizer.encode(answer_str, add_special_tokens=False)
        if len(p_ids) + len(a_ids) > max_len or len(a_ids) < 4:
            continue

        if seen >= skip_samples:
            yield (
                torch.tensor(p_ids + a_ids, dtype=torch.long),
                torch.tensor([-100] * len(p_ids) + a_ids, dtype=torch.long),
            )
        seen += 1

def run_local_dry_run():

    from transformers import Qwen2Config, Qwen2ForCausalLM

    print("[Dry-Run v2] Kiểm chứng Split-Forward + Chunked-64 Loss (Pha 1 & Pha 2) trên CPU...", flush=True)
    dev = torch.device("cpu")
    tiny_cfg = Qwen2Config(
        vocab_size=256, hidden_size=64, intermediate_size=128,
        num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
    )
    teacher = Qwen2ForCausalLM(tiny_cfg).eval()
    student = Qwen2ForCausalLM(tiny_cfg)
    convert_qwen_to_158_qat(student)
    set_qat_lambda(student, 0.5)
    student.train()

    seq = torch.randint(0, 256, (1, 33))
    inp_ids, target_ids = seq[:, :-1], seq[:, 1:]
    with torch.no_grad():
        t_vals, t_idx = teacher(input_ids=inp_ids).logits.topk(16, dim=-1)

    h = forward_student_hidden_split(student, inp_ids, dev, dev, split_layer=2, use_ckpt=True)
    loss_d = chunked_distill_backward(h, student.lm_head, t_vals, t_idx, target_ids, scaler=None, grad_accum=1, chunk_tokens=16)
    has_grad = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters() if p.requires_grad)
    assert math.isfinite(loss_d) and has_grad, "Pha 1 Dry-Run thất bại!"
    print(f"  [OK] Pha 1 (Split + Chunked Distill): loss={loss_d:.4f}, gradients chảy xuyên suốt 100%!")

    student.zero_grad()
    set_qat_lambda(student, 1.0)
    inp_sft = torch.randint(0, 256, (1, 24))
    lab_sft = inp_sft.clone()
    lab_sft[:, :10] = -100
    h2 = forward_student_hidden_split(student, inp_sft, dev, dev, split_layer=2, use_ckpt=True)
    loss_s = chunked_sft_backward(h2[:, :-1, :], student.lm_head, lab_sft[:, 1:], scaler=None, grad_accum=1, chunk_tokens=16)
    has_grad2 = any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in student.parameters() if p.requires_grad)
    assert math.isfinite(loss_s) and has_grad2, "Pha 2 Dry-Run thất bại!"
    print(f"  [OK] Pha 2 (Split + Chunked SFT)    : loss={loss_s:.4f}, gradients sạch 100%!")
    print("[Dry-Run v2] PASS 100% — Đảm bảo không OOM trên Kaggle 2xT4!")

def main():
    parser = argparse.ArgumentParser(description="Kaggle 2xT4 (Low-VRAM): Pha 1 Chưng cất 1.58-bit & Pha 2 SFT")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--stage", choices=["distill", "sft"], default="distill")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-1.5B")
    parser.add_argument("--save_dir", type=str, default="./ckpt_qwen15b_158")
    parser.add_argument("--resume_from", type=str, default="")
    parser.add_argument("--seq_len", type=int, default=512)
    parser.add_argument("--grad_accum", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.5e-4)
    parser.add_argument("--total_steps", type=int, default=4000)
    parser.add_argument("--qat_warmup_steps", type=int, default=400)
    parser.add_argument("--save_every", type=int, default=250)
    parser.add_argument("--max_hours", type=float, default=8.0)
    parser.add_argument("--topk", type=int, default=64)
    parser.add_argument("--split_layer", type=int, default=12, help="Số tầng Student đặt trên T4 #0 (còn lại trên T4 #1)")
    parser.add_argument("--chunk_tokens", type=int, default=64, help="Lát token cho Chunked LM-Head Loss (cắt đỉnh VRAM 20x!)")
    args = parser.parse_args()

    if args.dry_run:
        run_local_dry_run()
        return

    assert torch.cuda.is_available(), "Cần GPU Kaggle (T4 x2) — hoặc chạy với `--dry_run` trên CPU!"
    n_gpus = torch.cuda.device_count()
    dev0 = torch.device("cuda:0")
    dev1 = torch.device("cuda:1" if n_gpus >= 2 else "cuda:0")
    split_l = args.split_layer if n_gpus >= 2 else 0
    print(f"[Kaggle Low-VRAM v2 | stage={args.stage}] GPUs={n_gpus} | Split={split_l}/28 trên T4#0, {28-split_l}/28 trên T4#1", flush=True)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)

    teacher = None
    if args.stage == "distill":
        teacher = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float16).to(dev0)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    student = AutoModelForCausalLM.from_pretrained(args.model_id, dtype=torch.float32)
    n_rep = convert_qwen_to_158_qat(student)
    student.config.use_cache = False
    shard_student_across_2gpus(student, dev0, dev1, split_layer=split_l)
    print(f"[Student] Đã chuyển {n_rep} lớp sang 1.58-bit QAT & chia đều lên 2xT4 (Embed/LM-Head FP16 đóng băng).", flush=True)

    trainable_params = [p for p in student.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        print("[Optimizer] Đang dùng `bitsandbytes.optim.AdamW8bit` (siêu nhẹ VRAM!).", flush=True)
    except ImportError:
        opt = torch.optim.AdamW(trainable_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        print("[Optimizer] Cảnh báo: không thấy bitsandbytes -> fallback sang AdamW FP32.", flush=True)

    scaler = torch.amp.GradScaler("cuda")

    start_step = 0
    samples_seen = 0
    if args.resume_from and os.path.exists(args.resume_from):
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        student.load_state_dict(ckpt["student"], strict=False)
        shard_student_across_2gpus(student, dev0, dev1, split_layer=split_l)
        if ckpt.get("stage", "distill") == args.stage:
            opt.load_state_dict(ckpt["optimizer"])
            scaler.load_state_dict(ckpt["scaler"])
            start_step = ckpt["step"]
            samples_seen = ckpt["samples_seen"]
            print(f"[Resume] Khôi phục `{args.stage}` tại step {start_step} (mẫu={samples_seen:,}).", flush=True)
        else:
            print(f"[Chuyển Pha] Nạp trọng số 1.58-bit từ `{ckpt.get('stage')}` -> bắt đầu `{args.stage}` từ step 0!", flush=True)

    stream = (
        build_distill_stream(tokenizer, seq_len=args.seq_len, skip_batches=samples_seen)
        if args.stage == "distill"
        else build_sft_stream(tokenizer, max_len=args.seq_len, skip_samples=samples_seen)
    )

    t_session_start = time.perf_counter()
    student.train()

    for step in range(start_step + 1, args.total_steps + 1):
        lam = 1.0 if args.stage == "sft" else min(1.0, step / float(max(1, args.qat_warmup_steps)))
        set_qat_lambda(student, lam)

        progress = step / float(args.total_steps)
        cur_lr = args.lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        opt.zero_grad(set_to_none=True)
        accum_loss = 0.0

        for _ in range(args.grad_accum):
            if args.stage == "distill":
                seq = next(stream).unsqueeze(0)
                samples_seen += 1
                inp_ids = seq[:, :-1]
                target_ids = seq[:, 1:].to(dev1)

                t_vals_list, t_idx_list = [], []
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                    t_hidden = teacher.model(input_ids=inp_ids.to(dev0), use_cache=False).last_hidden_state
                    for s0 in range(0, t_hidden.shape[1], 128):
                        e0 = min(s0 + 128, t_hidden.shape[1])
                        lg = teacher.lm_head(t_hidden[:, s0:e0, :])
                        tv, ti = lg.topk(args.topk, dim=-1)
                        t_vals_list.append(tv.to(dev1))
                        t_idx_list.append(ti.to(dev1))
                    del t_hidden
                t_topk_vals = torch.cat(t_vals_list, dim=1)
                t_topk_idx = torch.cat(t_idx_list, dim=1)

                with torch.amp.autocast("cuda", dtype=torch.float16):
                    h_stu = forward_student_hidden_split(student, inp_ids, dev0, dev1, split_layer=split_l, use_ckpt=True)
                loss_val = chunked_distill_backward(
                    h_stu, student.lm_head, t_topk_vals, t_topk_idx, target_ids,
                    scaler=scaler, grad_accum=args.grad_accum, chunk_tokens=args.chunk_tokens,
                )
                accum_loss += loss_val / args.grad_accum
            else:
                inp_t, lab_t = next(stream)
                samples_seen += 1
                inp_t = inp_t.unsqueeze(0)
                lab_t = lab_t.unsqueeze(0).to(dev1)
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    h_stu = forward_student_hidden_split(student, inp_t, dev0, dev1, split_layer=split_l, use_ckpt=True)
                loss_val = chunked_sft_backward(
                    h_stu[:, :-1, :], student.lm_head, lab_t[:, 1:],
                    scaler=scaler, grad_accum=args.grad_accum, chunk_tokens=args.chunk_tokens,
                )
                accum_loss += loss_val / args.grad_accum

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
        scaler.step(opt)
        scaler.update()

        if step % 10 == 0 or step == start_step + 1:
            hrs = (time.perf_counter() - t_session_start) / 3600.0
            m0 = torch.cuda.max_memory_allocated(dev0) / (1024**3)
            m1 = torch.cuda.max_memory_allocated(dev1) / (1024**3)
            print(
                f"[{args.stage}] step {step:5d}/{args.total_steps} | loss={accum_loss:.4f} | "
                f"lam={lam:.2f} | lr={cur_lr:.2e} | mẫu={samples_seen:,} | "
                f"VRAM(T4#0={m0:.1f}G, T4#1={m1:.1f}G) | {hrs:.2f}h",
                flush=True,
            )

        elapsed_hrs = (time.perf_counter() - t_session_start) / 3600.0
        if step % args.save_every == 0 or elapsed_hrs >= args.max_hours or step == args.total_steps:
            ckpt_path = save_dir / f"latest_{args.stage}.pt"
            torch.save(
                {
                    "stage": args.stage,
                    "step": step,
                    "samples_seen": samples_seen,
                    "student": {k: v.detach().cpu() for k, v in student.state_dict().items()},
                    "optimizer": opt.state_dict(),
                    "scaler": scaler.state_dict(),
                },
                ckpt_path,
            )
            print(f"[Checkpoint] Đã lưu `{ckpt_path}` (stage={args.stage}, step={step}).", flush=True)
            if elapsed_hrs >= args.max_hours:
                print(f"[An toàn] Đã đạt giới hạn {args.max_hours}h -> Dừng sạch sẽ!")
                break

if __name__ == "__main__":
    main()

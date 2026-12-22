from __future__ import annotations

import argparse
import ctypes
import time
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

from chat_local import find_stop_pos, sample_next_token
from exp4a_real_qwen_engine import (
    BIN_Q4,
    BIN_T158,
    DLL_PATH,
    LOCAL_MODEL_DIR,
    MODEL_ID,
    PRUNED_IDS_PATH,
    load_engine_lib,
)

try:
    from .json_constrain import ToolCallConstrainedDecoder
    from .tools import ToolRegistry
except ImportError:
    from json_constrain import ToolCallConstrainedDecoder
    from tools import ToolRegistry


def build_agent_prefix(tools: ToolRegistry) -> str:
    return (
        "Bạn là agent kỹ thuật chạy cục bộ trên máy tính cá nhân. Khi cần tính toán, đọc file hoặc mở web, "
        "hãy gọi công cụ bằng thẻ [[CALL]], đọc kết quả trong [[RESULT]], rồi trả lời ngắn gọn bằng Tiếng Việt.\n"
        + tools.schema_prompt()
        + "\nVí dụ 1:\n"
        "Người dùng: Tính 12345 * 6789 giúp tôi.\n"
        'Trợ lý: Dùng Python:\n[[CALL]]{"tool": "run_python", "args": {"code": "print(12345 * 6789)"}}[[/CALL]]\n'
        "[[RESULT]]83810205[[/RESULT]]\n"
        "Trợ lý: 12345 * 6789 = 83,810,205.\n\n"
        "Ví dụ 2:\n"
        "Người dùng: Mở trang example.com xem tiêu đề là gì.\n"
        'Trợ lý: Mở trình duyệt:\n[[CALL]]{"tool": "browser_open", "args": {"url": "https://example.com"}}[[/CALL]]\n'
        "[[RESULT]]URL: https://example.com/\nTitle: Example Domain\nElements:\n[1] link \"More information...\"[[/RESULT]]\n"
        "Trợ lý: Trang example.com có tiêu đề là \"Example Domain\".\n\n"
    )


class LocalAgent:

    def __init__(
        self,
        bin_path: Path,
        max_ctx: int = 4096,
        temp: float = 0.25,
        headless_browser: bool = False,
    ):
        self.lib = load_engine_lib(DLL_PATH)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, cache_dir=str(LOCAL_MODEL_DIR))
        self.keep_ids = np.load(PRUNED_IDS_PATH)
        self.V_pruned = len(self.keep_ids)
        self.max_ctx = max_ctx
        self.temp = temp

        self.tools = ToolRegistry(headless_browser=headless_browser)
        self.decoder = ToolCallConstrainedDecoder(self.tokenizer, self.keep_ids, self.tools.tool_names)

        t0 = time.perf_counter()
        self.handle = self.lib.qwen_engine_load(str(bin_path).encode("utf-8"), max_ctx)
        assert self.handle, f"Không nạp được Engine C++ từ {bin_path}!"
        self.logits_buf = np.empty(self.V_pruned, dtype=np.float32)
        self.logits_ptr = self.logits_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        load_s = time.perf_counter() - t0

        t_p = time.perf_counter()
        prefix_str = build_agent_prefix(self.tools)
        self.cur_pos = self._prefill(prefix_str, 0)
        self.prefix_pos = self.cur_pos
        print("=========================================================================")
        print(f"  SRAM-PLASTIC LOCAL AGENT (0% GPU!) — {bin_path.name}")
        print(f"  Nạp model: {load_s:.2f}s | Prefill Prefix ({self.cur_pos} tok): {time.perf_counter()-t_p:.2f}s")
        print(f"  Công cụ sẵn sàng: {', '.join(self.tools.tool_names)}")
        print("=========================================================================", flush=True)

    def _prefill(self, text: str, start_pos: int) -> int:
        ids = np.array(self.tokenizer.encode(text, add_special_tokens=False), dtype=np.int32)
        if len(ids) == 0:
            return start_pos
        self.lib.qwen_engine_prefill_tokens(
            self.handle,
            ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            len(ids),
            start_pos,
            self.logits_ptr,
        )
        return start_pos + len(ids)

    def run_task(self, user_goal: str, max_steps: int = 5, max_tokens_per_step: int = 120) -> str:
        self.cur_pos = self.prefix_pos
        chunk = f"Người dùng: {user_goal.strip()}\nTrợ lý:"
        self.cur_pos = self._prefill(chunk, self.cur_pos)

        final_answer = ""
        for step in range(1, max_steps + 1):
            gen_ids = []
            recent = []
            triggered_tool = False

            t_dec = time.perf_counter()
            for _ in range(max_tokens_per_step):
                next_pruned = sample_next_token(
                    self.logits_buf, recent, temperature=self.temp, top_p=0.9
                )
                recent.append(next_pruned)
                next_tid = int(self.keep_ids[next_pruned])
                if next_tid == self.tokenizer.eos_token_id:
                    break
                gen_ids.append(next_tid)
                self.lib.qwen_engine_forward_token(self.handle, next_tid, self.cur_pos, 1, self.logits_ptr)
                self.cur_pos += 1

                text_so_far = self.tokenizer.decode(gen_ids, skip_special_tokens=False)
                if "[[CALL]]" in text_so_far:
                    triggered_tool = True
                    break
                if find_stop_pos(text_so_far, ("\nNgười dùng:", "<|im_end|>", "<|endoftext|>")) != -1:
                    break

            dec_s = max(1e-6, time.perf_counter() - t_dec)
            raw_text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)

            if triggered_tool:
                thought = raw_text.split("[[CALL]]")[0].strip()
                if thought:
                    print(f"  [Bước {step} | Suy nghĩ] {thought}", flush=True)

                call_obj, call_json, self.cur_pos = self.decoder.decode_constrained_tool_call(
                    self.lib, self.handle, self.cur_pos, self.logits_buf
                )
                print(f"  [Bước {step} | Gọi Tool] {call_json}", flush=True)

                tool_out = self.tools.execute(call_obj.get("tool", ""), call_obj.get("args", {}))
                preview = tool_out.replace("\n", " | ")[:160]
                print(f"  [Bước {step} | Kết quả ] {preview}", flush=True)

                obs_chunk = f"\n[[RESULT]]{tool_out}[[/RESULT]]\nTrợ lý:"
                self.cur_pos = self._prefill(obs_chunk, self.cur_pos)
            else:
                stop_at = find_stop_pos(raw_text, ("\nNgười dùng:", "<|im_end|>", "<|endoftext|>"))
                final_answer = (raw_text[:stop_at] if stop_at != -1 else raw_text).strip()
                print(f"\n[Agent Trả Lời] ({len(gen_ids)/dec_s:.1f} tok/s):\n{final_answer}\n", flush=True)
                break

        return final_answer

    def close(self):
        self.tools.close()
        self.lib.qwen_engine_free(self.handle)


def main():
    parser = argparse.ArgumentParser(description="Chạy Local Agent trên Engine C++ AVX2 (0% GPU)")
    parser.add_argument("--mode", choices=["q4", "t158"], default="q4")
    parser.add_argument("--bin", type=str, default="")
    parser.add_argument("--once", type=str, default="", help="Chạy 1 nhiệm vụ duy nhất rồi thoát")
    parser.add_argument("--headless", action="store_true", help="Ẩn cửa sổ trình duyệt khi chạy tool web")
    args = parser.parse_args()

    bin_path = Path(args.bin) if args.bin else (BIN_Q4 if args.mode == "q4" else BIN_T158)
    agent = LocalAgent(bin_path, headless_browser=args.headless)
    try:
        if args.once:
            agent.run_task(args.once)
        else:
            while True:
                try:
                    goal = input("\n[Nhiệm vụ] > ")
                except EOFError:
                    break
                if not goal.strip() or goal.strip().lower() in ("exit", "quit"):
                    break
                agent.run_task(goal)
    finally:
        agent.close()


if __name__ == "__main__":
    main()

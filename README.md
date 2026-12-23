# HYDRA Studio

**Zero-SDK 3-Tier Heterogeneous MoE Inference Engine + Local/Cloud AI Agent IDE** for running **Qwen4-35B-A3B** smoothly on consumer laptops (**AMD Ryzen 7 5800H · 16 GB DDR4 · Radeon RX 5500M 4 GB GDDR6**) with **0% CUDA · 0% ROCm · 0% llama.cpp/Ollama · 0% Vega 8 lag**.

---

## Highlights

### 1. HYDRA v11.4 Inference Engine (`kernels/`)
- **Zero-SDK Direct OpenCL RDNA1 Wave32**: loads `OpenCL.dll` directly via `LoadLibraryA`, isolates the discrete GPU (`CL_DEVICE_HOST_UNIFIED_MEMORY == 0`) so integrated Vega 8 stays at `0%`.
- **3-Tier Exclusive Memory Pool**:
  - **T1 (RX 5500M 4 GB GDDR6 — hard-capped at `~3.09 GiB`)**: Q4_0 Core + Q4_0 LM-Head + 1,860–1,960 hot VQ512 experts + FP16 GQA KV-Cache (**8,192 context**).
  - **T2 (DDR4 RAM — auto-sized below Windows trim threshold)**: warm expert pool with lock-free 8-core Zen 3 AVX2 + F16C kernels.
  - **T3 (NVMe SSD)**: `4x` independent `FILE_FLAG_NO_BUFFERING` handles bypassing Windows Page Cache.
- **Sign8 + VQ512 (2.18 bpw) + 50% Dynamic Sparse `W_down`**: compresses 10,240 experts from `19.08 GiB` down to `8.20 GiB` (`w_cos = 0.9595`).
- **Zero-Bubble GPU-Dispatched `T1_MoE`**: 32-WG/tok GPU Q8 router (`0.34 ms`) + GPU-side `router_top8_build_t1_meta` + 32 KB-safe tiled LDS `gemm_q4_soa_batch_lds`.
- **Tier-Aware Routing (`th = 0.0` default, optional `th = 0.11`)**: exact Top-8 routing by default for lowest perplexity, with optional tail-expert pruning for maximum decode throughput.
- **`.hcart` Neural State Cartridges (`hydra_studio/cartridge.py`, `hydra_cartridge.py`)**: bake an entire codebase ONCE into a single portable `HCART001` file (`30 DeltaNet + 10 FP16-GQA KV`), cold-load from NVMe in **`~78 ms`** and mount into RX 5500M in **`~52 ms`** (`4,490×` faster than re-prefilling `5.7K` tokens, **0% RAG**, exact verbatim code recall).
- **SSD & RAM Prefix State Snapshots (`HYDSNAP2`)**: persists pre-prefilled system+tools KV/DeltaNet state to NVMe (`~24.7s` cold boot vs `45.7s`), restores in `~12 ms` per new thread (`TTFT 0.33–0.65s`).
- **Hybrid Suffix-Ngram + MTP (`blk.40`) Speculative Decoding**: `100%` bit-exact verification batching (`16.56–24.34 tok/s` idle RX 5500M; `~12.4–13.2 tok/s` even while gaming).
- **Lossless fallback preserved**: `kernels/qwen4_moe_hydra.cpp` (`AD-Q4_K_M`, `--mode v7`).

---

## Verified Benchmarks & Physics Gates (RX 5500M 4 GB · Ryzen 7 5800H 16 GB DDR4)

All results below are reproducible via `exp23_hcart_gate.py`, `exp24_vq2_math_gate.py`, and `exp25_public_bench.py`.

### 1. Head-to-Head Engine Comparison (`Qwen4-35B-A3B`, Held-out 235-tok PPL + 6 Self-Verifying Python Coding Tests)

| Engine Configuration | Bits/W | VRAM (RX 5500M) | RAM RSS | Held-out PPL ↓ | Coding Pass | T3 NVMe Miss | Decode Speed | Notes |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `llama-server.exe` (`AD-Q4_K_M`, baseline) | `~4.9` | ~3.9 GiB | ~12+ GiB | — | — | — | `1.15 tok/s` | Baseline before HYDRA |
| **HYDRA v7.3 Lossless** (`AD-Q4_K_M`, 4K ctx) | `~4.9` | `3.25 GiB` | `6.59 GiB` | **`11.21`** | **`5/6`** | — | `6.48 tok/s` | Lossless AD-Q4_K_M reference |
| **HYDRA v12 High-Precision** (`VQ512+Res1b`, `th=0.0`, 8K ctx) | **`3.25`** | **`3.09 GiB`** | **`3.50 GiB`** | **`14.57`** | **`5/6`** (`420t`) | `9.9%` | `4.80 tok/s` | `w_cos=0.9866`, `-1.28` PPL vs v11.4 (`12.19 GiB` experts; best with >=24 GB RAM) |
| **HYDRA v11.4 Exact-Route** (`VQ512+Sp50`, `th=0.0`, 8K ctx) *(Default)* | **`2.19`** | **`3.09 GiB`** | `4.92 GiB` | `15.85` | **`5/6`** (`420t`) | **`2.8%`** | **`16.56 tok/s`** | Sweet spot on 16 GB RAM (`66.9%` in-mem: `T1 67.7% / T2 29.5%`) |
| **HYDRA v11.4 Tail-Pruned** (`VQ512+Sp50`, `th=0.11`, 8K ctx) | **`2.19`** | `3.09 GiB` | `4.71 GiB` | `18.40` | `3/6` (`240t`) | `1.3%` | **`20.3–24.3 tok/s`** | Fastest interactive chat; `+2.55` PPL trade-off |

**Key Systems Finding (16 GB RAM Bandwidth Wall)**: On a 16 GB laptop, `HYDRA v12 (3.25 bpw)` cuts held-out PPL from `15.85 → 14.57` (and `GPU vs CPU` parity `cos = 0.9968`), proving the `VQ512 + 1-bit Residual` math cleanly. However, enlarging the expert store from `8.20 GiB → 12.19 GiB` drops in-memory residency from `66.9% → 40.3%` and raises NVMe `T3` misses `3.5×` (`2.8% → 9.9%`). Therefore HYDRA Studio ships **dual-profile support in a single DLL** (`v11` default for **`16.56 tok/s`** on 16 GB laptops; `v12` opt-in for maximum accuracy / 24–32 GB RAM machines).

**Sparsity Ablation (`th=0.0`)**: On BOTH `v11.4` (`k=512: 16.37` vs **`k=256: 15.85`**) and `v12` (`k=512: 14.96` vs **`k=256: 14.57`**), 50% dynamic output-rotated `W_down` sparsity is a **verified free `1.69×` speedup with zero PPL penalty**.

### 2. `.hcart` Neural State Cartridges — Zero-RAG Codebase Memory (`exp23_hcart_gate.py`)

| Metric (Real `hydra_studio/` Backend, `5,704 tokens`, 0% RAG) | Measured Value |
|---|---|
| One-time Bake (`5,704 tokens` on RX 5500M) | `232.7s` (`24.5 tok/s`) |
| Portable `.hcart` Size (`30 DeltaNet + 10 FP16-GQA KV`) | **`185.69 MiB`** (`62.81 MiB` fixed DeltaNet + `122.55 MiB` GQA KV) |
| Cold Load from NVMe SSD → RAM | **`77.6 ms`** (`~2.4 GB/s`) |
| Mount RAM → RX 5500M VRAM | **`51.8 ms`** (**`4,490×` faster** than re-prefill!) |
| Verbatim Code Recall (Full `.hcart` vs 94% GQA-Evicted) | Full `.hcart`: exact Python lines & SQL schema · DeltaNet-only: loses exact identifiers (proves 10 GQA layers act as the verbatim symbol index while 30 DeltaNet layers hold fixed `62.8 MiB` semantic state) |

```powershell
# CLI: Bake any codebase once -> portable .hcart -> mount in ~52 ms & query with 0% RAG
python hydra_cartridge.py bake ./my-project -o my_project.hcart
python hydra_cartridge.py info my_project.hcart
python hydra_cartridge.py ask my_project.hcart "Explain the auth middleware and exact endpoints"
```

### 3. Next-Gen `HYDRA-VQ2` Quantization Ceiling Probe (`exp24_vq2_math_gate.py`, 15 Real Qwen4-35B Expert Matrices)

| Quantization Scheme | Bits/Weight | 35B Experts Size | `w_cos` ↑ | `y_cos` ↑ | SNR (dB) ↑ | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `VQ512` baseline (current v11.4) | `2.19` | `8.20 GiB` | `0.95950` | `0.95927` | `11.00` | Fits `66.9%` in-mem on 4 GB VRAM + 16 GB RAM |
| `VQ512 + 1.0% Sparse FP16 Outliers` | `2.51` | `9.40 GiB` | `0.96363` | `0.96332` | `11.46` | **Falsified** — Hadamard already Gaussianizes outliers (`+0.46 dB` only) |
| **`VQ512 + 4-bit Radial Gain`** (dense) | `2.69` | `10.08 GiB` | `0.97089` | `0.97099` | `12.41` | Strong dense Pareto point (`+1.41 dB`) |
| **`VQ512 + 1-bit Residual Sign`** (dense) | `3.25` | `12.19 GiB` | **`0.98647`** | **`0.98635`** | **`15.69`** | **HYDRA v12 target**: **`+4.69 dB` SNR**, 100% bit-parallel XOR |
| `VQ512 + 2-bit Residual` (dense) | `4.25` | `15.94 GiB` | `0.99521` | `0.99520` | `20.17` | Near-FP16 ceiling |

### 2. HYDRA IDE — Desktop & Cloud AI Agent (`hydra_studio/`)
- **VS Code-Style 3-Pane Resizable Desktop App** (`hydra_desktop.py`, `HYDRA_Desktop.vbs` silent launcher):
  - **Left**: Activity rail, **nested dropdown Explorer tree** (`▸ 📁` expand/collapse in-place), project-wide `Search`, `Chat History` (SQLite WAL), and **Multi-Project switcher** (`+ Add` with native Windows folder picker).
  - **Center**: Multi-tab code viewer/editor (`Edit` / `Save Ctrl+S`, bug-free single-pass syntax highlighter, line numbers) + embedded **Chrome Live** tab.
  - **Right**: Unified **HYDRA Agent** chat (`Agent` / `Ask` / `Plan`, `Local 35B` / `Cloud`, `Fast` / `Balanced` / `Deep`, `🛡 Ask` approval mode), **live task timer** (`Working · 0.0s → ✓ Worked for X.Xs`), Markdown tables, red/green **unified diff approval**, and risk warnings.
  - **3 Themes**: Dark+, Light+, Midnight (`Ctrl+,` Settings).
- **Native Qwen4 Tool Calling**: XML-inline `<tool_call>` + JSON fallback with `web_search`, `chrome_open`, `chrome_action`, `list_dir`, `read_file`, `grep_search`, `write_file`, `edit_file`, `run_python`, `run_powershell`.
- **Real Chrome CDP Attachment** (`chrome_controller.py`): attaches directly to your running Chrome via `DevToolsActivePort` (keeping logins, cookies, bookmarks intact) with dynamic `readyState` waits and JPEG screenshots.
- **Strict Per-Project Sandbox & Security**:
  - User data isolated in `~/.hydra_studio/` (`history.db`, `config.json`, `snaps/`, `hydra.log`); default workspace in `~/HYDRA_Workspace/`.
  - `resolve_in_sandbox()` blocks path traversal (`../`, external drives) on all file tools & APIs (`403`).
  - `Host` / `Origin` validation blocks DNS rebinding and cross-origin attacks on HTTP and WebSocket.
  - Remote access via **Cloud Tunnel** (`ngrok` / `cloudflared`) protected by rotatable **Bearer API Key**, plus **OpenAI-compatible API** (`/v1/models`, `/v1/chat/completions` with SSE streaming) and **Hybrid Cloud ReAct Tool Calling**.

---

## Repository Structure

```text
hydra-studio/
├── hydra_studio/          # Production Agent IDE backend & frontend
│   ├── config.py          # Persistent user config (~/.hydra_studio/)
│   ├── db.py              # Multi-project SQLite WAL store
│   ├── engine.py          # Streaming HYDRA v11.4 ReAct engine + SSD/RAM snapshots
│   ├── tools.py           # Sandboxed toolset + grep_search + diff + risk detector
│   ├── chrome_controller.py  # Zero-SDK Chrome CDP controller (attaches real Chrome)
│   ├── cloud_bridge.py    # Remote tunnel manager + Cloud OpenAI tool-calling loop
│   ├── server.py          # FastAPI + WebSocket + /v1 OpenAI-compatible API
│   └── static/index.html  # 3-pane resizable VS Code-style UI
├── kernels/               # C++ AVX2/F16C + OpenCL RDNA1 Wave32 engine sources
├── agent/                 # Earlier local agent & CDP utilities
├── tests/test_hydra_prod.py  # Unit, sandbox, auth, API & live 35B E2E tests
├── hydra_desktop.py       # Standalone Desktop App launcher (single-instance)
├── HYDRA_Desktop.vbs      # Silent Windows launcher (no console window)
├── HYDRA_Desktop.bat      # Console launcher
├── build_kernels.bat      # MSVC 2022 build script for engine DLLs
├── chat_30b.py            # CLI chat client (v8 / v7)
└── exp*.py                # Research benchmarks, gates & packagers
```

---

## Quick Start (Windows)

### 1. Install Python dependencies
```powershell
pip install -r requirements.txt
```

### 2. Build engine DLLs (requires Visual Studio 2022 C++ Build Tools)
```powershell
.\build_kernels.bat
```

### 3. Prepare model weights
Model weights are **not** included in this repository (`~53 GB` raw/packed). Place packed HYDRA artifacts under `models/qwen4_hydra_v7/` (`core.bin`, `experts_v8.bin`, `mtp.bin`, `mtp_exps_v8.bin`, `hot.idx`, `manifest.json`, `tokenizer/`) using `qwen4_hydra_packager.py`, `qwen4_pack_mtp.py`, and `kernels/qwen4_pack_v8.cpp`.

### 4. Launch HYDRA IDE
```powershell
# Standalone Desktop window (or double-click HYDRA_Desktop.vbs for silent mode)
python hydra_desktop.py

# Headless server / OpenAI API at http://127.0.0.1:8765/v1
python hydra_desktop.py --headless-server

# Terminal CLI
python chat_30b.py
```

### 5. Run Tests
```powershell
# Fast unit, sandbox, auth & REST API tests (no GPU needed)
python -m pytest -v tests/test_hydra_prod.py

# Full live 35B GPU E2E regression test
$env:HYDRA_E2E='1'; python -m pytest -v tests/test_hydra_prod.py
```

---

## Security Notes
- Local loopback (`127.0.0.1`) runs without login; remote access through a tunnel requires the generated `hydra-...` Bearer API key (rotatable in **Settings → Cloud & API**).
- Remote tool execution for mutating/shell tools (`write_file`, `edit_file`, `run_python`, `run_powershell`) is disabled by default.
- Relative file paths and API file access are strictly locked inside the active project root.

## License
[MIT](LICENSE)

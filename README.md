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
- **Tier-Aware Entropy-Gated Tail Pruning (`th = 0.11`)**: keeps all `T1` VRAM experts and Rank 0–3 intact; prunes only weak `T2/T3` tail experts (`4/4 EXACT`, `cos = 0.984`).
- **SSD & RAM Prefix State Snapshots (`HYDSNAP2`)**: persists pre-prefilled system+tools KV/DeltaNet state to NVMe (`~24.7s` cold boot vs `45.7s`), restores in `~12 ms` per new thread (`TTFT 0.33–0.65s`).
- **Hybrid Suffix-Ngram + MTP (`blk.40`) Speculative Decoding**: `100%` bit-exact verification batching (`~18.86 tok/s` single-token, `20.35–24.34 tok/s` idle RX 5500M; `~12.4–13.2 tok/s` even while gaming).
- **Lossless fallback preserved**: `kernels/qwen4_moe_hydra.cpp` (`AD-Q4_K_M`, `--mode v7`).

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

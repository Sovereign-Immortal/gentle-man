# Learning guide

This project is meant to be read like a notebook. If you **just cloned the repo**, start with **Commands from a fresh clone** below, then the concepts.

---

## Commands from a fresh clone

Assumes you are in the repo root (folder that contains `Cargo.toml` and `data.parquet`).

### 0. Prerequisites / system requirements

**Software**

- [Rust](https://rustup.rs/) (stable) — required for every mode
- **CPU:** no NVIDIA tools needed (`--device cpu`)
- **GPU (optional):** NVIDIA driver **and** CUDA Toolkit **12.6–12.9** (prefer **12.9**). Toolkit **13.x alone** is not enough for Burn 0.18 — see [Install `nvcc`](#install-nvcc-cuda-toolkit-windows)
- Windows CUDA builds often need [MSVC Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (C++ linker)

**Hardware (default tiny models ~0.7–1.1M params with BPE-3000)**

| | CPU modes | GPU modes |
|---|-----------|-----------|
| RAM | ~4 GB free is enough | same host RAM + driver |
| VRAM | — | ~2 GB+ fine; repo was benched on RTX 3050 Laptop **4 GB** |
| Disk | room for `target/` after first compile; data/checkpoints are small | + CUDA Toolkit install |

**Per mode**

| Mode | Requires | Loads |
|------|----------|--------|
| `dump` | `data.parquet` | nothing |
| `bert` | Rust (+ CUDA toolkit if `--device gpu`) | BERT |
| `slm` | same | SLM |
| `bench` | trained checkpoints for the modes you want measured | BERT and/or SLM |
| `rag` | **tokenizer + BERT + SLM** checkpoints | **both** models + index (hot until `quit`) |

Also summarized at the top of [`README.md`](../README.md#system-requirements-models--modes).

**Checkpoint sizes (this repo):** BERT **1.27 MB**, SLM **2.04 MB**, tokenizer ~**0.19 MB**, all ≈ **3.5 MB**. Sample I/O + 3-way compare: [`README.md` sample runs](../README.md#sample-runs-5-prompts--3-modes-cpu--mark-3-bpe).

```bash
rustc --version
cargo --version
```

### 1. Clone / enter the project

```bash
git clone <your-repo-url> gentleman
cd gentleman
```

If you already have the folder:

```bash
cd gentleman
```

### 2. Peek at the data

```bash
cargo run --release -- dump
```

Open `data.txt` in any editor (293 conversations from `data.parquet`).

Optional custom paths:

```bash
cargo run --release -- dump --data data.parquet --out data.txt
```

### 3. Train from scratch (CPU)

```bash
# Reply-matching encoder (also creates checkpoints/tokenizer)
cargo run --release -- bert --device cpu

# Tiny generative SLM
cargo run --release -- slm --device cpu
```

Checkpoints land in:

- `checkpoints/tokenizer/tokenizer.json`
- `checkpoints/bert/`
- `checkpoints/slm/`

### 4. Inference (CPU)

```bash
cargo run --release -- bert --device cpu --infer --user "Hello" --reply "Hi there!"
cargo run --release -- slm --device cpu --infer --prompt "Hello"
```

### 5. Benchmarks (CPU) — all 3 modes

```bash
cargo run --release -- bench --device cpu
```

Prints for **BERT**, **SLM**, and **RAG**:

- **Time** — latency (ms), throughput (jobs/hour)
- **Space** — checkpoint disk MB, estimated parameter count
- **Accuracy** — BERT reply-match; SLM teacher-forced token acc; RAG top-1 retrieval cosine
- **Compute** — estimated FLOPs/job and FLOP/s
- **Cost formulas** — in terms of server price `X` ($/hour):

```text
jobs_per_hour     = 3600 / L
cost_per_job(X)   = X * L / 3600
cost_for_N_jobs   = N * X * L / 3600
cost_per_hour(X)  = X
```

Latest measured numbers also live in [`README.md`](../README.md#benchmarks).

### 6. RAG + boss Briefing seed (CPU, hot REPL)

BERT retrieves similar past chats, writes a **system** note pack plus a closing **`Briefing`** line in the **assistant** turn, then the **same `rag` command automatically runs the SLM** (no separate `slm` step). Use **original `[user]` lines from `data.txt`** — external made-up prompts are out of distribution for this tiny model. Models stay hot at `rag>` until `quit`.

```mermaid
flowchart TD
  load[Load BERT SLM index once]
  prompt[Dataset user line]
  retrieve[Retrieve plus match scores]
  boss[System notes plus Briefing seed]
  pack[Assistant turn starts with Briefing]
  gen[SLM BPE: penalties then T plus top-k]
  again{rag prompt or quit}

  load --> prompt --> retrieve --> boss --> pack --> gen --> again
  again -->|another prompt| prompt
  again -->|quit| endNode[Exit]
```

```bash
cargo run --release -- rag --device cpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
```

Example session after the first answer (still prefer dataset quotes):

```text
rag> Summary of the previous chapter: Alice encounters a Fish-Footman and a Frog-Footman who are delivering an invitation from the Queen to the Duchess for a croquet game.
rag> :k 5
rag> quit
```

Skip the first auto-prompt and go straight to the REPL: `--prompt ""`.

### 7. GPU commands (CUDA Toolkit **12.9** — not 13.5 alone)

You need **both** `--features cuda` (compile Burn’s CUDA backend) **and** `--device gpu` (run on the GPU). Prefer CUDA **12.9** on `CUDA_PATH` / PATH over 13.5 (see [Install `nvcc`](#install-nvcc-cuda-toolkit-windows)).

**If you see `Failed to execute nvcc` / `program not found`:** this Cursor/PowerShell session was opened before PATH was updated. Use the helper script (sets PATH for you):

```powershell
.\scripts\gpu.ps1 bert --device gpu
.\scripts\gpu.ps1 slm --device gpu
.\scripts\gpu.ps1 bert --device gpu --infer --user "Hello" --reply "Hi!"
.\scripts\gpu.ps1 slm --device gpu --infer --prompt "Hello"
.\scripts\gpu.ps1 bench --device gpu
.\scripts\gpu.ps1 rag --device gpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
```

Or fix PATH once in this terminal, then use plain `cargo`:

```powershell
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
$env:CUDA_PATH = $cuda
$env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"
nvcc --version
where.exe nvcc

cargo run --release --features cuda -- bert --device gpu
cargo run --release --features cuda -- slm --device gpu
cargo run --release --features cuda -- bert --device gpu --infer --user "Hello" --reply "Hi!"
cargo run --release --features cuda -- slm --device gpu --infer --prompt "Hello"
cargo run --release --features cuda -- bench --device gpu
cargo run --release --features cuda -- rag --device gpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
```

Project file [`.cargo/config.toml`](../.cargo/config.toml) pins `CUDA_PATH` / `CUDARC_CUDA_VERSION=12090` for the **build**. Runtime still needs `nvrtc*.dll` on PATH (helper script or restart Cursor).

If `--device gpu` is used **without** `--features cuda`, the CLI tells you to rebuild with the feature.

### CLI map (all subcommands)

| Command | CPU | GPU (`--features cuda`) |
|---------|-----|-------------------------|
| `dump` | `cargo run --release -- dump` | (no device) |
| `bert` | `… bert --device cpu` | `… --features cuda -- bert --device gpu` |
| `bert --infer` | `… bert --device cpu --infer --user … --reply …` | `… --features cuda -- bert --device gpu --infer …` |
| `slm` | `… slm --device cpu` | `… --features cuda -- slm --device gpu` |
| `slm --infer` | `… slm --device cpu --infer --prompt …` | `… --features cuda -- slm --device gpu --infer …` |
| `bench` | `… bench --device cpu` | `… --features cuda -- bench --device gpu` |
| `rag` | `… rag --device cpu --prompt …` → hot `rag>` REPL | same + `--features cuda` / `--device gpu` |

Useful flags: `--device cpu\|gpu`, `--data PATH`, `--out PATH`, `--prompt TEXT`, `--top-k N`, `--user`, `--reply`.

---

## Install `nvcc` (CUDA Toolkit) — Windows

### Why it was “missing”

Two different NVIDIA pieces:

| Piece | What you get | Enough for Burn CUDA? |
|-------|----------------|------------------------|
| **Game / Studio driver** | GPU works in games; `nvidia-smi` works | **No** |
| **CUDA Toolkit** | Includes **`nvcc`** (CUDA compiler) + libraries | **Yes** (needed to compile `cudarc` / Burn) |

This machine already had an **RTX 3050** and a driver (`nvidia-smi` worked). Burn still failed because **`nvcc` was not on PATH** — the Toolkit was not installed (or not visible to the build).

### Steps

1. **Confirm the GPU**

   ```bash
   nvidia-smi
   ```

   Note the **CUDA Version** number shown in the top-right of `nvidia-smi` (that is the *driver’s* max supported CUDA). Pick a Toolkit **≤ that**.

2. **Download CUDA Toolkit** (NVIDIA)

   - Site: [https://developer.nvidia.com/cuda-downloads](https://developer.nvidia.com/cuda-downloads)
   - Choose: **Windows → x86_64 → 10/11 → exe (local)**  
   - A safe modern default for many laptops: **CUDA 12.x** if `nvidia-smi` shows 12.x support.

3. **Install**

   - Run the installer.
   - Express install is fine for beginners.
   - Ensure it adds CUDA `bin` to PATH (default usually does), e.g.  
     `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.x\bin`

4. **Restart the terminal** (or reboot) so PATH updates.

5. **Verify `nvcc`**

   ```bash
   nvcc --version
   where nvcc
   ```

   You should see a version banner, not “not recognized”.

6. **Build this project with CUDA**

   ```bash
   cd gentleman
   cargo run --release --features cuda -- bench --device gpu
   ```

### If `nvcc` still fails after install

The installer sometimes **does not** put `nvcc` on PATH for new terminals.

1. Find it (prefer **12.9** for this project; 13.5 alone is not enough for Burn 0.18 — see next section):

   ```text
   C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin\nvcc.exe
   ```

2. **This session only** (PowerShell):

   ```powershell
   $cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
   $env:CUDA_PATH = $cuda
   $env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"
   nvcc --version
   ```

3. **Permanent PATH** (Windows UI):  
   Settings → System → About → Advanced system settings → Environment Variables →  
   **Path** → New → put **12.9 before any 13.5** entries:
   - `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9\bin`
   - (optional) keep `...\CUDA\v13.5\bin` lower in the list  
   Also set `CUDA_PATH` = `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9`  
   Then **restart Cursor / the terminal**.

### Important: CUDA 13.5 vs this project (Burn 0.18)

You may see:

```text
Unsupported cuda toolkit version: `13.5`
```

or at runtime:

```text
Unable to dynamically load the "nvrtc" shared library
```

**Cause:** Burn **0.18** depends on `cudarc` versions that officially support **CUDA 11.4–12.9**, not **13.5**.  
`nvcc` from 13.5 works, but the Rust GPU stack still expects 12.x libraries (e.g. `nvrtc64_12*.dll`). CUDA 13.5 ships `nvrtc64_130_0.dll` instead.

**Fix that works with this repo:** install **CUDA Toolkit 12.6 / 12.8 / 12.9** *alongside* 13.5 (side-by-side is fine), then point PATH / `CUDA_PATH` at **12.x** (12.9 first is what this machine uses):

1. Download archive / older version: [CUDA Toolkit Archive](https://developer.nvidia.com/cuda-toolkit-archive) → pick **12.6**, **12.8**, or **12.9**.
2. Install it.
3. Prefer 12.x on PATH:

   ```powershell
   $cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"  # or v12.6 / v12.8
   $env:CUDA_PATH = $cuda
   $env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"
   nvcc --version
   cargo run --release --features cuda -- bench --device gpu
   ```

4. Update permanent `CUDA_PATH` / Path entries so **12.x `bin` comes before 13.5** (same UI as above). Keeping both toolkits installed is fine.

You can keep 13.5 installed for other software; this project should use **12.x** until Burn/cudarc catch up to 13.5.

### Other build tools

- Toolkit version must also be acceptable to your **driver** (`nvidia-smi`).
- If Rust asks for a linker / `cl.exe`, install [Build Tools for Visual Studio](https://visualstudio.microsoft.com/visual-cpp-build-tools/) with **Desktop development with C++**.

### CPU-only is fine

You can learn everything in this repo on CPU:

```bash
cargo run --release -- bert --device cpu
cargo run --release -- slm --device cpu
cargo run --release -- bench --device cpu
cargo run --release -- rag --device cpu --prompt "Hello"
```

### GPU once Toolkit 12.x is ready

```bash
cargo run --release --features cuda -- bert --device gpu
cargo run --release --features cuda -- slm --device gpu
cargo run --release --features cuda -- bench --device gpu
cargo run --release --features cuda -- rag --device gpu --prompt "Hello"
```

---

## What is in `data.parquet`?

Source: **[`ConicCat/Gutenberg-SFT`](https://huggingface.co/datasets/ConicCat/Gutenberg-SFT)** — public-domain literature turned into chat / SFT-style turns (Alice, Dorian Gray, etc.). Local copy: `data.parquet` (~293 conversations); readable dump via `cargo run --release -- dump` → `data.txt`.

Each row is a conversation:

```text
messages: [
  { "role": "user", "content": "..." },
  { "role": "assistant", "content": "..." },
  ...
]
```

Loaded in [`src/shared/data.rs`](../src/shared/data.rs).

## Model specs (defaults)

| | BERT | SLM |
|---|------|-----|
| Params (est.) | **~0.66 M** | **~1.07 M** |
| Disk | 1.27 MB | 2.04 MB |
| Width | `d_model=128`, `d_ff=256`, **4** heads, **2** layers | same |
| Context | max seq **128** | max seq **256** |
| Vocab | shared **BPE** ≈ **3000** (from-scratch) | same |
| Head / decode | 2-class match on `[CLS]` | next-token; **T=0.9**, **top-k=40** + penalties |

Full tables also in [`README.md`](../README.md#model-specs-defaults-in-srcsharedconfigrs).

## Tokenizer (BPE, not characters)

[`src/shared/tokenizer.rs`](../src/shared/tokenizer.rs) trains **byte-pair encoding** on this corpus only (`vocab_size=3000` in `CommonConfig`). Specials stay atomic; words (with optional leading space) are merged from characters. Old char `tokenizer.json` is rejected (`kind` must be `bpe`) so train rebuilds it.

```mermaid
flowchart LR
  corpus[Corpus]
  words[Word split]
  merges[BPE merges to 3000]
  ids[Token ids]

  corpus --> words --> merges --> ids
```

## Decoding (why we left greedy)

**Greedy** = always take the max logit. Defaults use **temperature + top-k** after repetition / frequency / common-piece penalties (`SlmConfig`; `slm/model.rs`). Pure greedy remains for benches (`temperature ≤ 0` or `top_k ≤ 1`).

```mermaid
flowchart LR
  logits[Last-step logits]
  penalties[Repetition + frequency + common-piece bias]
  sample[Temperature + top-k sample]
  token[Next BPE piece]

  logits --> penalties --> sample --> token
```

**3-way sample outputs:** mark 1 [`README-before-decode-opt.md`](README-before-decode-opt.md) · mark 2 [`README-before-subword.md`](README-before-subword.md) · mark 3 live [`../README.md`](../README.md#sample-runs-5-prompts--3-modes-cpu--mark-3-bpe).

## Encoder vs decoder (BERT vs SLM)

| | BERT track | SLM track |
|---|---|---|
| Architecture | Bidirectional encoder | Causal decoder |
| Sees future tokens? | Yes | No (masked) |
| Task here | Embeddings + reply match | Predict next token |
| Can chat? | No | Yes (poorly, on tiny data) |

## From scratch vs fine-tune

- **Fine-tune:** download a big pretrained net, update it a little on your data.
- **From scratch (this repo):** random weights + your data only.

## Why Burn?

- `Module` / `Config` for models  
- Autodiff + Adam for training  
- Backends: **NdArray (CPU)** vs **Cuda (GPU)**  

## Tokenizer

See **Tokenizer (BPE, not characters)** above — from-scratch subword BPE (~3000), not Hugging Face downloads.

## Training loop

In [`src/bert/train.rs`](../src/bert/train.rs) / [`src/slm/train.rs`](../src/slm/train.rs):

1. **Forward** → logits + loss  
2. **Backward** → `loss.backward()`  
3. **Step** → Adam updates weights  

## RAG + boss (not MoE)

MoE = many experts inside one model, a gate picks who fires.

This repo’s `rag` command:

1. Load tokenizer + BERT + SLM + RAG index **once** (hot session)  
2. BERT **embeds** the prompt and **retrieves** similar past chats  
3. Boss writes a **system** note pack and a closing **`Briefing`** seed  
4. Pack ChatML so the assistant turn **starts with Briefing**; SLM continues automatically  
5. Print Briefing + **new tokens only**, then wait for the next `rag>` prompt  

Think: manager prepares notes + Briefing → writer continues. Prefer dataset quotes as prompts. See `src/rag/pipeline.rs` (`RagSession`).

## Glossary → code

| Concept | Where |
|---|---|
| Chat loading | `shared/data.rs` |
| Positive/negative pairs | `shared/pairs.rs` |
| ChatML formatting | `shared/chat_format.rs` |
| Tokenizer | `shared/tokenizer.rs` |
| Hyperparams | `shared/config.rs` |
| CPU / GPU backends | `backend/cpu.rs`, `backend/gpu.rs` |
| Encoder | `bert/model.rs` |
| Causal LM | `slm/model.rs` |
| RAG index + pipeline | `rag/index.rs`, `rag/pipeline.rs` |
| Dump / bench | `dump.rs`, `bench.rs` |

## Suggested reading order

1. This file (commands + CUDA)  
2. `shared/data.rs` → `pairs.rs` → `chat_format.rs` → `tokenizer.rs`  
3. `backend/cpu.rs` → `gpu.rs`  
4. `bert/model.rs` → `train.rs`  
5. `slm/model.rs` → `train.rs`  
6. `rag/index.rs` → `pipeline.rs`  
7. `main.rs`  
8. [`README.md`](../README.md) — benchmarks and hardware notes
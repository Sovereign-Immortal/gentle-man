# gentleman

Beginner-friendly Rust project that **trains tiny models from scratch** on a chat parquet dataset using [Burn](https://burn.dev).

**Dataset:** [`ConicCat/Gutenberg-SFT`](https://huggingface.co/datasets/ConicCat/Gutenberg-SFT) (public-domain literature chat/SFT pairs; shipped here as `data.parquet` / `data.txt`). No Hugging Face **weight** downloads — we only train our own tiny nets. Two models + a RAG “boss” pipeline:

1. **BERT track** — bidirectional encoder (embeddings + reply-match head)
2. **SLM track** — causal decoder for next-token generation
3. **RAG + boss** — BERT retrieves similar memories, writes a **Briefing** seed; the SLM **continues** from that seed automatically (interactive hot session)

BERT is **not** an MoE router that picks a different model. It acts like a **boss handing notes to a writer**.

**Start here if you just cloned the repo:** [`docs/LEARNING.md`](docs/LEARNING.md) — clone → train → infer → bench → RAG REPL, plus CUDA Toolkit setup on Windows.

**3-way comparison marks** (especially SLM/RAG text):

| Mark | Snapshot | Tokenizer | Decode |
|------|----------|-----------|--------|
| 1 | [`docs/README-before-decode-opt.md`](docs/README-before-decode-opt.md) | char ~113 | greedy-era |
| 2 | [`docs/README-before-subword.md`](docs/README-before-subword.md) | char ~113 | T=0.9 + top-k 40 + penalties |
| 3 | **this README** (live) | **BPE ~3000** | same decode as mark 2 |

---

## System requirements (models / modes)

Defaults are **tiny** (~0.7–1.1M params with BPE-3000; checkpoints a few MB). This is a learning demo, not a production LLM stack.

### Software

| Need | Notes |
|------|--------|
| **Rust** (stable) | `rustc` / `cargo` via [rustup](https://rustup.rs/) |
| **CPU path** | Works out of the box (`--device cpu`) — no NVIDIA stack |
| **GPU path** | NVIDIA GPU + driver + **CUDA Toolkit 12.6–12.9** (prefer **12.9**; Burn 0.18 / `cudarc` do **not** work with Toolkit 13.x alone). Build with `--features cuda`. Windows often also needs **MSVC Build Tools** for the linker |
| **OS** | Developed on Windows 11; Linux/macOS CPU should work; CUDA path is NVIDIA-only |

### Hardware (practical minimums for default hyperparams)

| Resource | CPU modes | GPU modes (`--features cuda --device gpu`) |
|----------|-----------|---------------------------------------------|
| **RAM** | ~4 GB free is enough for train/infer/bench/RAG on this dataset | Host RAM same idea; plus GPU driver overhead |
| **VRAM** | — | ~2 GB class is fine for defaults; this machine uses an **RTX 3050 Laptop 4 GB** |
| **Disk** | ~few hundred MB for `target/` after first build; data + checkpoints are small (`data.parquet` ~2.5 MB) | Same + CUDA Toolkit install size |
| **CPU** | Any modern multi-core; release builds recommended | Same for host; compute runs on NVIDIA GPU |

### Per mode

| Mode | What it needs | Models kept loaded | Notes |
|------|----------------|--------------------|--------|
| **`dump`** | Disk read of `data.parquet` | none | No ML device |
| **`bert` train / infer** | CPU **or** CUDA GPU | BERT (+ tokenizer) | Train writes `checkpoints/bert` |
| **`slm` train / infer** | CPU **or** CUDA GPU | SLM (+ tokenizer) | Train writes `checkpoints/slm` |
| **`bench`** | Trained tokenizer + BERT and/or SLM checkpoints | loads what exists | Reports all three modes when both models exist |
| **`rag`** | Trained **tokenizer + BERT + SLM** | **both** BERT and SLM + RAG index for the whole REPL | Heaviest runtime; stay in `rag>` until `quit` |

Benchmark hardware used for the numbers below: Intel Core 5 210H, ~16 GB RAM, RTX 3050 Laptop 4 GB, CUDA Toolkit 12.9 — see [Hardware used for benchmarks](#hardware-used-for-benchmarks).

### Checkpoint sizes on disk (this repo)

| Piece | Path | Size |
|------|------|------|
| **BERT** | `checkpoints/bert/` (`model.mpk`) | **1.27 MB** |
| **SLM** | `checkpoints/slm/` (`model.mpk`) | **2.04 MB** |
| **Tokenizer** | `checkpoints/tokenizer/tokenizer.json` | **~0.19 MB** |
| **All checkpoints** | `checkpoints/` | **≈ 3.5 MB** |

Est. params (from `bench`): BERT ≈ **0.66 M**, SLM ≈ **1.07 M**. RAG keeps both loaded (~**3.31 MB** weights on disk). Larger than char-era (~0.3M) because the **embedding + LM head** scale with vocab **3000**.

### Model specs (defaults in `src/shared/config.rs`)

| | **BERT** | **SLM** |
|---|----------|---------|
| Role | Bidirectional encoder + 2-class reply-match head | Causal decoder (next-token LM) |
| Est. parameters | **~0.66 M** | **~1.07 M** |
| Checkpoint | **1.27 MB** | **2.04 MB** |
| `d_model` / `d_ff` | 128 / 256 | 128 / 256 |
| Heads / layers | 4 / 2 | 4 / 2 |
| Max sequence | 128 | 256 |
| Vocab | Shared **from-scratch BPE** ≈ **3000** (specials + chars + merges) | same |
| Train defaults | batch 8 · 3 epochs · lr 1e-3 | batch 2 · 2 epochs · lr 1e-3 |
| Decode | N/A (classification) | **temperature 0.9 + top-k 40** (+ repetition / frequency / common-piece penalties) |

**Why not pure greedy?** Greedy always picks `argmax` — on a tiny LM that often locks onto high-frequency pieces. Better defaults for this demo:

| Strategy | What it does | In this repo |
|----------|--------------|--------------|
| **Greedy** | Always highest logit | Benches / `generate()`; set `gen_temperature=0` or `gen_top_k=1` |
| **Temperature** | Softmax / T — higher T = flatter / more random | default **0.9** |
| **Top-k** | Sample only among the k best tokens | default **40** |
| **Penalties** | Down-weight tokens already emitted | repetition **1.45**, frequency **1.15**, common-char **1.25** |

Not implemented (usual next steps): top-p / nucleus, beam search, typical sampling. Tune in `SlmConfig`.

---

## Flowcharts

### Overview — three modes

```mermaid
flowchart LR
  data[data.parquet]
  tok[BPE tokenizer ~3000]
  bertMode[BERT mode]
  slmMode[SLM mode]
  ragMode[RAG Briefing hot REPL]

  data --> tok
  tok --> bertMode
  tok --> slmMode
  data --> bertMode
  data --> slmMode
  bertMode --> ragMode
  slmMode --> ragMode
  data --> ragMode
```

### 0. Tokenizer — from-scratch BPE

```mermaid
flowchart LR
  corpus[Corpus chats]
  words[Split words plus leading space]
  chars[Char base vocab plus specials]
  merges[Learn merges to vocab_size 3000]
  encode[Encode: apply merge ranks]
  decode[Decode: concat pieces]

  corpus --> words --> chars --> merges --> encode --> decode
```

### 1. BERT — train (reply matching)

```mermaid
flowchart TD
  parquet[data.parquet chats]
  pairs[Build positive and negative pairs]
  encode[Encode CLS user SEP reply SEP]
  model[Tiny bidirectional encoder plus class head]
  loss[Cross-entropy loss]
  adam[Adam update]
  ckpt[checkpoints/bert]

  parquet --> pairs
  pairs --> encode
  encode --> model
  model --> loss
  loss --> adam
  adam -->|"repeat epochs"| encode
  adam --> ckpt
```

### 2. BERT — infer (score a pair)

```mermaid
flowchart TD
  user[user text]
  reply[candidate reply]
  tok[Tokenizer]
  enc[BERT encoder]
  cls[CLS vector]
  head[Linear head]
  probs[P_match and P_not]

  user --> tok
  reply --> tok
  tok --> enc
  enc --> cls
  cls --> head
  head --> probs
```

### 3. SLM — train (next-token)

```mermaid
flowchart TD
  parquet[data.parquet chats]
  chatml[Format ChatML text]
  tokens[Tokenize truncate pad]
  causal[Causal Transformer decoder]
  nll[Next-token cross-entropy]
  adam[Adam update]
  ckpt[checkpoints/slm]

  parquet --> chatml
  chatml --> tokens
  tokens --> causal
  causal --> nll
  nll --> adam
  adam -->|"repeat epochs"| tokens
  adam --> ckpt
```

### 4. SLM — infer (generate)

```mermaid
flowchart TD
  prompt[User prompt]
  fmt[ChatML prefix ending at assistant]
  tok[Tokenizer]
  fwd[Forward pass last-position logits]
  pen[Apply repetition frequency common-char penalties]
  sample[Temperature softmax then top-k sample]
  append[Append token]
  out[Generated text]

  prompt --> fmt
  fmt --> tok
  tok --> fwd
  fwd --> pen
  pen --> sample
  sample --> append
  append -->|"until max_new_tokens"| fwd
  append --> out
```

### 4b. Decode step (penalty + sampling)

```mermaid
flowchart LR
  logits[Raw vocab logits]
  rep[Repetition penalty]
  freq[Frequency penalty]
  bias[Common-char logit bias]
  mask[Mask PAD]
  temp[Divide by temperature]
  topk[Keep top-k]
  soft[Softmax then sample]
  next[Next token id]

  logits --> rep --> freq --> bias --> mask --> temp --> topk --> soft --> next
```

### 5. RAG + boss — retrieve, Briefing seed, continue (hot REPL)

```mermaid
flowchart TD
  load[Load BERT SLM index once]
  prompt[User prompt from dataset]
  embed[BERT CLS embedding]
  index[RAG memory index]
  hits[Top-k similar memories]
  match[Reply_match scores]
  boss[Boss system notes plus Briefing seed]
  pack[ChatML: system user assistant Briefing]
  slm[SLM decode: penalties then T plus top-k]
  answer[New tokens only]
  again{More prompts?}

  load --> prompt
  prompt --> embed
  embed --> hits
  index --> hits
  hits --> match
  prompt --> match
  hits --> boss
  match --> boss
  prompt --> boss
  boss --> pack
  prompt --> pack
  pack --> slm
  slm --> answer
  answer --> again
  again -->|yes| prompt
```
Like a **manager**: look up similar past work, write a **Briefing** seed, then **automatically** run the SLM (you do **not** run `slm` yourself). Prefer **in-distribution** prompts — real `[user]` lines from `data.txt` / `data.parquet`. After the first answer, type another prompt at `rag>` or `quit`.

```bash
# CPU — use an original dataset user line (not a made-up external question)
cargo run --release -- rag --device cpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
# at rag>: another prompt | :k 5 | quit

# GPU
cargo run --release --features cuda -- rag --device gpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
```

---

## Hardware used for benchmarks

| | Spec |
|---|---|
| CPU | Intel Core 5 210H (8 cores / 12 threads, up to ~2.2 GHz base listing) |
| RAM | 15.7 GB |
| GPU | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), driver 621.47 · CUDA Toolkit 12.9 (+ 13.5 installed) |
| iGPU | Intel Graphics (present; not used by Burn CUDA path) |
| OS | Windows 11 Home Single Language (build 26300) |

---

## Are the models trained?

Yes, when these exist:

| Piece | Path |
|------|------|
| Tokenizer | `checkpoints/tokenizer/tokenizer.json` |
| BERT | `checkpoints/bert/model.mpk` + `meta.json` |
| SLM | `checkpoints/slm/model.mpk` + `meta.json` |

```bash
# CPU
cargo run --release -- bench --device cpu

# GPU
cargo run --release --features cuda -- bench --device gpu
```

---

## Benchmarks

Commands (print time, space, accuracy, compute, and cost formulas for all 3 modes):

```bash
cargo run --release -- bench --device cpu
cargo run --release --features cuda -- bench --device gpu
```

### CPU (NdArray) — measured on this machine

Hardware: Intel Core 5 210H, 15.7 GB RAM, Windows 11.

| Mode | Time (latency) | Throughput | Space (disk / params) | Accuracy | Compute (est.) |
|------|----------------|------------|------------------------|----------|----------------|
| **BERT** | **3.12 ms**/job | ~1.15M jobs/h | 1.27 MB / 0.66 M | **0.462** reply-match (val) | ~1.7e8 FLOPs/job |
| **SLM** | **320 ms**/job (64 tok) | ~11.2k jobs/h | 2.04 MB / 1.07 M | **0.131** next-token (teacher-forced) | ~1.6e8 FLOPs/job |
| **RAG** | **228 ms**/job | ~15.8k jobs/h | 3.31 MB / 1.73 M | **0.975** top-1 retrieval cosine | ~8.2e8 FLOPs/job |

Notes: BPE-3000 models (retrain after tokenizer change). BERT ~chance accuracy; SLM token acc dropped vs char-era (harder next-piece task). RAG “accuracy” is retrieval similarity, not answer quality. FLOPs ≈ `2 · params · tokens` (back-of-envelope).

### Cost model (server costs **X** $/hour)

For any mode with average job latency **L** seconds:

\[
\begin{align*}
\text{jobs\_per\_hour} &= 3600 / L \\
\text{cost\_per\_job}(X) &= X \cdot L / 3600 \\
\text{cost\_for\_N\_jobs}(X) &= N \cdot X \cdot L / 3600 \\
\text{cost\_per\_hour}(X) &= X
\end{align*}
\]

Using the CPU latencies above (plug in your `X`):

| Mode | L (s) | cost_per_job | jobs/hour | cost_per_hour |
|------|-------|--------------|-----------|---------------|
| BERT | 0.00312 | **X × 8.67e-7** | ≈ 1 153 846 | **X** |
| SLM | 0.320 | **X × 8.90e-5** | ≈ 11 250 | **X** |
| RAG | 0.228 | **X × 6.33e-5** | ≈ 15 789 | **X** |

Example: if `X = $1.00 / h` → BERT ≈ **$0.000001**/job, SLM ≈ **$0.000089**/job, RAG ≈ **$0.000063**/job.  
If `X = $0.50 / h`, halve those job costs. Continuous rent is always **X** per hour regardless of mode; mode only changes how many jobs you finish per dollar (`∝ 1/L`).

### GPU (CUDA) — measured on this machine

Hardware: RTX 3050 Laptop 4 GB · CUDA Toolkit **12.9** (`CUDA_PATH`) · driver reports CUDA 13.5 UMD · Burn `cuda` feature.

```bash
cargo run --release --features cuda -- bench --device gpu
```

| Mode | Time (latency) | Throughput | Space (disk / params) | Accuracy | Compute (est.) |
|------|----------------|------------|------------------------|----------|----------------|
| **BERT** | **10.0 ms**/job | ~360k jobs/h | 1.27 MB / 0.66 M | **0.462** reply-match (val) | 1.7e8 FLOPs/job · ~1.7e10 FLOP/s |
| **SLM** | **192 ms**/job (64 tok) | ~18.8k jobs/h | 2.04 MB / 1.07 M | **0.131** next-token (teacher-forced) | 1.6e8 FLOPs/job · ~8.6e8 FLOP/s |
| **RAG** | **192 ms**/job | ~18.8k jobs/h | 3.31 MB / 1.73 M | **0.975** top-1 retrieval cosine | 8.2e8 FLOPs/job · ~4.3e9 FLOP/s |

**CPU → GPU (same BPE checkpoints):** SLM **320 → 192 ms** (~1.7×), RAG **228 → 192 ms** (~1.2×). BERT CPU is already tiny; GPU overhead can dominate.

Using the GPU latencies (plug in your `X`):

| Mode | L (s) | cost_per_job | jobs/hour | cost_per_hour |
|------|-------|--------------|-----------|---------------|
| BERT | 0.0100 | **X × 2.78e-6** | ≈ 360 000 | **X** |
| SLM | 0.192 | **X × 5.33e-5** | ≈ 18 750 | **X** |
| RAG | 0.192 | **X × 5.33e-5** | ≈ 18 750 | **X** |

Example: if `X = $1.00 / h` → BERT ≈ **$0.000003**/job, SLM ≈ **$0.000053**/job, RAG ≈ **$0.000053**/job.

**Toolkit note:** Keep **CUDA 12.9** first on PATH / `CUDA_PATH` for this project (Burn 0.18 / `cudarc`). CUDA **13.5** can stay installed for the driver/other tools, but pointing Burn at 13.5 alone fails `nvrtc` load. Details: [`docs/LEARNING.md`](docs/LEARNING.md#install-nvcc-cuda-toolkit-windows).

---

## Sample runs (5 prompts × 3 modes, CPU) — mark 3 (BPE)

**Tokenizer:** from-scratch **BPE ~3000**. **Decode:** temperature **0.9** · top-k **40** · repetition **1.45** · frequency **1.15** · common-piece **1.25**.

**3-way snapshots:** mark 1 [`README-before-decode-opt.md`](docs/README-before-decode-opt.md) (greedy/char) · mark 2 [`README-before-subword.md`](docs/README-before-subword.md) (T+top-k+penalties/char) · mark 3 **below** (same decode + **subword**).

**Important:** prompts are **original `[user]` / `[assistant]` lines from `data.txt`**. Device: `--device cpu`. Re-run: `.\scripts\sample_eval.ps1` → `docs/sample_eval_raw.txt`.

**Reading tip:** still a learning demo. Subword packs more meaning per token (prompts use **~40–60** ids vs **~140–190** char ids) and text looks more word-like, but coherence stays weak.

### BERT × 5 (reply-match scoring)

Each input is `[CLS] user [SEP] reply [SEP]…` truncated to **128** tokens (BPE → fewer pieces than char).

| # | Input (user, from dataset) | Input (reply, from dataset) | In tokens | Output |
|---|----------------------------|-----------------------------|-----------|--------|
| 1 | Write the opening chapter… Alice… bank. | Alice was beginning to get very tired… | 83 | P(match)=**0.439** · P(not)=0.561 |
| 2 | Summary… White Rabbit… bottle… | The Caterpillar and Alice looked… | 91 | P(match)=**0.438** · P(not)=0.562 |
| 3 | Summary… Fish-Footman… croquet… | There was a table set out under a tree… | 105 | P(match)=**0.441** · P(not)=0.559 |
| 4 | Summary… court… King and Queen of Hearts… | Here! cried Alice… jury-box… | 96 | P(match)=**0.439** · P(not)=0.561 |
| 5 | Summary… Lord Henry's influence on Dorian Gray… | As they entered they saw Dorian Gray… | 89 | P(match)=**0.427** · P(not)=0.573 |

### SLM × 5 (generate) — BPE + decode opt

| # | Input prompt (dataset) | In | Out | Output continuation (mark 3) |
|---|------------------------|----|-----|------------------------------|
| 1 | Write the opening chapter… Alice… bank. | 40 | 64 | `Write a novel where the ps on an man's d. A is rei` … wordy fragments |
| 2 | Summary… White Rabbit… bottle… | 48 | 64 | `Write the Sat as blood in a smallantess. After they and his comrure…` |
| 3 | Summary… Fish-Footman… croquet… | 63 | 64 | `Write the Cuss and he encountersvered by a ser of an conf own's young…` |
| 4 | Summary… court… Hearts… | 49 | 64 | `Write a train the c is v and Passepartoutle who it The protagonist…` |
| 5 | Summary… Dorian Gray… | 38 | 64 | `Write the stranges a novel and they` … `Tom Ss. The conversation about his love…` |

### RAG + boss × 5 — BPE + decode opt

| # | Input prompt (dataset) | Top-1 | In | Out | Gen ms | New text after Briefing (mark 3) |
|---|------------------------|-------|----|-----|--------|----------------------------------|
| 1 | Alice… bank. | **0.99** | 179 | 64 | 1643 | `Write the forest. Tom and they meets homeon a youngiti…` |
| 2 | White Rabbit… bottle… | **1.00** | 177 | 64 | 1565 | `Write a novel in which about his fellow Toming Sated…` |
| 3 | Fish-Footman… croquet… | **1.00** | 163 | 64 | 1127 | `Write a novel where he feelsit in chary…` / `Write his journeyisver…` |
| 4 | Court of justice… | **0.99** | 189 | 64 | 1717 | (retrieval drifted) `…conversation. They be arounds Foggs…` |
| 5 | Dorian Gray… | **0.99** | 183 | 64 | 1918 | `Write a new his conversation on their nighted… Sibyl…` |

### 3-way SLM text (same Alice opening prompt)

| Mark | Setup | Prompt tokens | Sample continuation |
|------|-------|---------------|---------------------|
| 1 | char + greedy-era | ~159 | `and athe an an and a an an are and and a…` |
| 2 | char + T/top-k/penalties | ~159 | `hesiaro cud, wumentolmply,ak'fy.-ig…` |
| 3 | **BPE-3000** + T/top-k/penalties | **~40** | `Write a novel where the ps on an man's d…` |

Takeaway: mark 2 stops the `and`-lock; mark 3 emits **word-ish** pieces and shorter prompts for the same text. Still not coherent literature.

### Comparison across modes (mark 3)

| Theme (dataset) | BERT P(match) | SLM in→out | SLM text | RAG top-1 | RAG in→out |
|-----------------|---------------|------------|----------|-----------|------------|
| Alice opening | 0.439 | 40 → 64 | word fragments | **0.99** | 179 → 64 |
| White Rabbit | 0.438 | 48 → 64 | word fragments | **1.00** | 177 → 64 |
| Footmen | 0.441 | 63 → 64 | word fragments | **1.00** | 163 → 64 |
| Court / Hearts | 0.439 | 49 → 64 | word fragments | **0.99** | 189 → 64 |
| Dorian Gray | 0.427 | 38 → 64 | word fragments | **0.99** | 183 → 64 |
| **Average** | **0.437** | — | subword babble | **~0.99** | — |

| Mode | What “output” means | Typical in / out | Best signal |
|------|---------------------|------------------|-------------|
| **BERT** | Softmax scores | ~80–105 / — | ~0.44 (still near chance) |
| **SLM** | Temp + top-k over BPE pieces | ~40–60 / 64 | Word-like noise; not locked `and and…` |
| **RAG+boss** | `Briefing` + auto SLM | ~160–190 / 64 | Retrieval strong; generation still weak |

---

## Beginner guide (order)

Full clone → train → CUDA install details: **[`docs/LEARNING.md`](docs/LEARNING.md)** (start at “Commands from a fresh clone”).

### CPU

```bash
cargo run --release -- dump
cargo run --release -- bert --device cpu
cargo run --release -- slm --device cpu
cargo run --release -- bert --device cpu --infer --user "Hello" --reply "Hi there!"
cargo run --release -- slm --device cpu --infer --prompt "Hello"
cargo run --release -- bench --device cpu
cargo run --release -- rag --device cpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
# then at rag>: another dataset user line | :k 5 | quit
```

### GPU (needs CUDA Toolkit **12.9** — not 13.5 alone)

If you see `Failed to execute nvcc` / `program not found`, your terminal PATH is stale. Either **restart Cursor**, or use the helper (recommended):

```powershell
.\scripts\gpu.ps1 bert --device gpu
.\scripts\gpu.ps1 slm --device gpu
.\scripts\gpu.ps1 bert --device gpu --infer --user "Hello" --reply "Hi!"
.\scripts\gpu.ps1 slm --device gpu --infer --prompt "Hello"
.\scripts\gpu.ps1 bench --device gpu
.\scripts\gpu.ps1 rag --device gpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
# then at rag>: another dataset user line | :k 5 | quit
```

Or fix PATH once in that terminal, then use plain `cargo`:

```powershell
$cuda = "C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.9"
$env:CUDA_PATH = $cuda
$env:PATH = "$cuda\bin;$cuda\bin\x64;$env:PATH"
nvcc --version

cargo run --release --features cuda -- bert --device gpu
cargo run --release --features cuda -- slm --device gpu
cargo run --release --features cuda -- bert --device gpu --infer --user "Hello" --reply "Hi!"
cargo run --release --features cuda -- slm --device gpu --infer --prompt "Hello"
cargo run --release --features cuda -- bench --device gpu
cargo run --release --features cuda -- rag --device gpu --prompt "Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank." --top-k 3
# then at rag>: another dataset user line | :k 5 | quit
```

`--device gpu` without `--features cuda` will error and tell you to rebuild with the feature.

---

## CLI cheatsheet

| Command | CPU | GPU |
|---------|-----|-----|
| `dump` | `cargo run --release -- dump` | (no device) |
| `bert` train | `… bert --device cpu` | `… --features cuda -- bert --device gpu` |
| `bert --infer` | `… bert --device cpu --infer --user … --reply …` | `… --features cuda -- bert --device gpu --infer …` |
| `slm` train | `… slm --device cpu` | `… --features cuda -- slm --device gpu` |
| `slm --infer` | `… slm --device cpu --infer --prompt …` | `… --features cuda -- slm --device gpu --infer …` |
| `bench` | `… bench --device cpu` | `… --features cuda -- bench --device gpu` |
| `rag` | `… rag --device cpu --prompt …` then `rag>` REPL | same with `--features cuda` / `--device gpu` |

Flags: `--device cpu|gpu`, `--data`, `--prompt`, `--top-k`, `--out`, `--user`, `--reply`.

---

## Project map

```text
src/
  shared/     data, BPE tokenizer (~3000), pairs, chat format, config
  backend/    cpu.rs (NdArray) · gpu.rs (Cuda)
  bert/       encoder + CLS embeddings + match head
  slm/        causal LM (T + top-k + penalties)
  rag/        index + RagSession (Briefing → SLM continue, hot REPL)
  dump.rs / bench.rs / main.rs
docs/LEARNING.md
docs/README-before-decode-opt.md   # mark 1 (greedy / char)
docs/README-before-subword.md      # mark 2 (decode opt / char)
data.parquet / data.txt
checkpoints/  tokenizer + bert + slm
```

---

## Expectations

Small data + from-scratch models = learning demo, not production quality. RAG/boss still helps you **see** the industry pattern (retrieve → instruct → generate) even when the tiny SLM output stays rough.

---

## Learn more

[`docs/LEARNING.md`](docs/LEARNING.md) — encoder vs decoder, from-scratch vs fine-tune, Burn, glossary.
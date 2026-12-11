# gentleman — baseline *before* subword (mark 2)

> **Snapshot for 3-way comparison.** Char tokenizer (~113) + temperature / top-k / penalties sample tables.  
> Mark 1 (greedy-era): [`README-before-decode-opt.md`](README-before-decode-opt.md)  
> Mark 3 (live subword BPE): [`../README.md`](../README.md)

---

# gentleman

Beginner-friendly Rust project that **trains tiny models from scratch** on a chat parquet dataset using [Burn](https://burn.dev).

**Dataset:** [`ConicCat/Gutenberg-SFT`](https://huggingface.co/datasets/ConicCat/Gutenberg-SFT) (public-domain literature chat/SFT pairs; shipped here as `data.parquet` / `data.txt`). No Hugging Face **weight** downloads — we only train our own tiny nets. Two models + a RAG “boss” pipeline:

1. **BERT track** — bidirectional encoder (embeddings + reply-match head)
2. **SLM track** — causal decoder for next-token generation
3. **RAG + boss** — BERT retrieves similar memories, writes a **Briefing** seed; the SLM **continues** from that seed automatically (interactive hot session)

BERT is **not** an MoE router that picks a different model. It acts like a **boss handing notes to a writer**.

**Start here if you just cloned the repo:** [`docs/LEARNING.md`](docs/LEARNING.md) — clone → train → infer → bench → RAG REPL, plus CUDA Toolkit setup on Windows.

**Decode A/B:** before-opt README snapshot (greedy-era sample outputs) → [`docs/README-before-decode-opt.md`](docs/README-before-decode-opt.md).

---

## System requirements (models / modes)

Defaults are **tiny** (~0.3M params each for BERT and SLM; checkpoints under ~1 MB). This is a learning demo, not a production LLM stack.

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
| **BERT** | `checkpoints/bert/` (`model.mpk`) | **0.57 MB** |
| **SLM** | `checkpoints/slm/` (`model.mpk`) | **0.63 MB** |
| **Tokenizer** | `checkpoints/tokenizer/tokenizer.json` | **~0.003 MB** |
| **All checkpoints** | `checkpoints/` | **≈ 1.20 MB** |

Est. params (from `bench`): BERT ≈ **0.29 M**, SLM ≈ **0.32 M**. RAG keeps both loaded (~**1.19 MB** weights on disk).

### Model specs (defaults in `src/shared/config.rs`)

| | **BERT** | **SLM** |
|---|----------|---------|
| Role | Bidirectional encoder + 2-class reply-match head | Causal decoder (next-token LM) |
| Est. parameters | **~0.29 M** | **~0.32 M** |
| Checkpoint | **0.57 MB** | **0.63 MB** |
| `d_model` / `d_ff` | 128 / 256 | 128 / 256 |
| Heads / layers | 4 / 2 | 4 / 2 |
| Max sequence | 128 | 256 |
| Vocab | Character tokenizer ≈ **113** ids (corpus + specials) | same shared tokenizer |
| Train defaults | batch 8 · 3 epochs · lr 1e-3 | batch 2 · 2 epochs · lr 1e-3 |
| Decode | N/A (classification) | **temperature 0.9 + top-k 40** (+ repetition / frequency / common-char penalties) |

**Why not pure greedy?** Greedy always picks `argmax` — on a tiny char LM that often locks onto high-frequency letters (`a`/`n`/`d`/`e`/space → `and and…`). Better defaults for this demo:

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
  tok[tokenizer]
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
| **BERT** | **8.26 ms**/job | ~436k jobs/h | 0.57 MB / 0.29 M | **0.462** reply-match (val) | 7.5e7 FLOPs/job · ~9.1e9 FLOP/s |
| **SLM** | **389 ms**/job (64 tok) | ~9.3k jobs/h | 0.63 MB / 0.32 M | **0.389** next-token (teacher-forced) | 5.8e7 FLOPs/job · ~1.5e8 FLOP/s |
| **RAG** | **368 ms**/job | ~9.8k jobs/h | 1.19 MB / 0.62 M | **0.986** top-1 retrieval cosine | 3.4e8 FLOPs/job · ~9.3e8 FLOP/s |

Notes: tiny from-scratch nets. BERT ~chance accuracy and weak SLM token accuracy are expected. RAG “accuracy” is retrieval similarity, not answer quality. FLOPs ≈ `2 · params · tokens` (back-of-envelope).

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
| BERT | 0.00826 | **X × 2.29e-6** | ≈ 436 059 | **X** |
| SLM | 0.389 | **X × 1.08e-4** | ≈ 9 254 | **X** |
| RAG | 0.368 | **X × 1.02e-4** | ≈ 9 782 | **X** |

Example: if `X = $1.00 / h` → BERT ≈ **$0.000002**/job, SLM ≈ **$0.000108**/job, RAG ≈ **$0.000102**/job.  
If `X = $0.50 / h`, halve those job costs. Continuous rent is always **X** per hour regardless of mode; mode only changes how many jobs you finish per dollar (`∝ 1/L`).

### GPU (CUDA) — measured on this machine

Hardware: RTX 3050 Laptop 4 GB · CUDA Toolkit **12.9** (`CUDA_PATH`) · driver reports CUDA 13.5 UMD · Burn `cuda` feature.

```bash
cargo run --release --features cuda -- bench --device gpu
```

| Mode | Time (latency) | Throughput | Space (disk / params) | Accuracy | Compute (est.) |
|------|----------------|------------|------------------------|----------|----------------|
| **BERT** | **8.85 ms**/job | ~407k jobs/h | 0.57 MB / 0.29 M | **0.462** reply-match (val) | 7.5e7 FLOPs/job · ~8.5e9 FLOP/s |
| **SLM** | **279 ms**/job (64 tok) | ~12.9k jobs/h | 0.63 MB / 0.32 M | **0.389** next-token (teacher-forced) | 5.8e7 FLOPs/job · ~2.1e8 FLOP/s |
| **RAG** | **206 ms**/job | ~17.5k jobs/h | 1.19 MB / 0.62 M | **0.986** top-1 retrieval cosine | 3.4e8 FLOPs/job · ~1.7e9 FLOP/s |

**CPU → GPU (same checkpoints):** SLM **389 → 279 ms** (~1.4×), RAG **368 → 206 ms** (~1.8×). BERT stays ~8–9 ms — these tiny nets are host/transfer-bound, not compute-bound.

Using the GPU latencies (plug in your `X`):

| Mode | L (s) | cost_per_job | jobs/hour | cost_per_hour |
|------|-------|--------------|-----------|---------------|
| BERT | 0.00885 | **X × 2.46e-6** | ≈ 406 670 | **X** |
| SLM | 0.279 | **X × 7.74e-5** | ≈ 12 917 | **X** |
| RAG | 0.206 | **X × 5.73e-5** | ≈ 17 459 | **X** |

Example: if `X = $1.00 / h` → BERT ≈ **$0.000002**/job, SLM ≈ **$0.000077**/job, RAG ≈ **$0.000057**/job.

**Toolkit note:** Keep **CUDA 12.9** first on PATH / `CUDA_PATH` for this project (Burn 0.18 / `cudarc`). CUDA **13.5** can stay installed for the driver/other tools, but pointing Burn at 13.5 alone fails `nvrtc` load. Details: [`docs/LEARNING.md`](docs/LEARNING.md#install-nvcc-cuda-toolkit-windows).

---

## Sample runs (5 prompts × 3 modes, CPU)

**Decode (after opt):** temperature **0.9** · top-k **40** · repetition **1.45** · frequency **1.15** · common-char **1.25**.  
**Before vs after:** greedy-era sample tables (esp. SLM/RAG text) are frozen in [`docs/README-before-decode-opt.md`](docs/README-before-decode-opt.md#sample-runs-5-prompts--3-modes-cpu).

**Important:** prompts are **original `[user]` / `[assistant]` lines from `data.txt`** (in-distribution). Made-up external questions (“Write the next chapter about…”) are out of domain for this tiny from-scratch model and will look worse. Tokenizer is **character-level**. Device: `--device cpu`. Re-run: `.\scripts\sample_eval.ps1`.

**Reading tip:** still a learning demo — expect weak SLM text and near-chance BERT `P(match)`. RAG’s best signal is **retrieval cosine** (often ~1.0 on exact dataset users).

### BERT × 5 (reply-match scoring)

Each input is `[CLS] user [SEP] reply [SEP]…` truncated to **128** tokens.

| # | Input (user, from dataset) | Input (reply, from dataset) | In tokens | Output |
|---|----------------------------|-----------------------------|-----------|--------|
| 1 | Write the opening chapter of a novel about a young girl named Alice who is feeling bored and tired while sitting with her sister on a bank. | Alice was beginning to get very tired of sitting by her sister on the bank… | 128 | P(match)=**0.421** · P(not)=0.579 |
| 2 | Summary of the previous chapter: Alice, after following the White Rabbit, finds herself in a neat little house where she encounters a bottle labeled with no instructions. | The Caterpillar and Alice looked at each other… languid, sleepy voice. | 128 | P(match)=**0.423** · P(not)=0.577 |
| 3 | Summary of the previous chapter: Alice encounters a Fish-Footman and a Frog-Footman who are delivering an invitation from the Queen to the Duchess for a croquet game. | There was a table set out under a tree… March Hare and the Hatter were having tea… | 128 | P(match)=**0.424** · P(not)=0.576 |
| 4 | Summary of the previous chapter: Alice, who had never been to a court of justice before, finds herself in a peculiar court… The Knave of Hearts is accused of stealing tarts… | Here! cried Alice… tipped over the jury-box… | 128 | P(match)=**0.420** · P(not)=0.580 |
| 5 | Summary of the previous chapter: Lord Henry's influence on Dorian Gray and Basil Hallward is complex and multifaceted. | As they entered they saw Dorian Gray… Schumann's Forest Scenes… | 128 | P(match)=**0.420** · P(not)=0.580 |

### SLM × 5 (generate) — *after* decode opt

Same **dataset user lines** as prompts. Output = **temperature 0.9 + top-k 40** after penalties (**64** new tokens). Sampling is stochastic — re-runs differ. Raw log: `docs/sample_eval_raw.txt`.

| # | Input prompt (dataset) | In | Out | Output continuation (after) |
|---|------------------------|----|-----|------------------------------|
| 1 | Write the opening chapter… Alice… sister on a bank. | 159 | 64 | `hesiaro cud, wumentolmply,ak'fy.-ig` / `Rfoxrbbtwigh'snvaJ` / `Suv.jucrs` |
| 2 | Summary… Alice… White Rabbit… bottle… | 190 | 64 | ` an'somep, fthungrily,"Ad-v.buskwdboceckzolmwithfr.Hat,y` / `BS:Cjg'` |
| 3 | Summary… Fish-Footman… croquet… | 186 | 64 | `SPoft peyfsealin.mr,-hlwdg` / `A, Movichujat.ôg'sck"fbrkywDrncHurv'p` |
| 4 | Summary… court… King and Queen of Hearts… | 189 | 64 | `Shenvitcof, y. rilupowhasmb` / `,g:imuck'st-Nyadqwbexplrckwgofrivand` |
| 5 | Summary… Lord Henry's influence on Dorian Gray… | 138 | 64 | `Sar oles, wupkbyinduximscofth-Mrv-.gqudtwm` / `z,mply'bf cevenga_0B.` |

### RAG + boss × 5 — *after* decode opt

Same five **dataset** prompts. Boss seed = **`Briefing`**. SLM uses the same decode path. Top-1 retrieval still **1.000** on these exact users.

| # | Input prompt (dataset) | Top-1 | In | Out | Gen ms | New text after Briefing (after) |
|---|------------------------|-------|----|-----|--------|----------------------------------|
| 1 | Write the opening chapter… Alice… bank. | **1.000** | 192 | 64 | 901 | `istlem-harg. ben'shupotyd, wymfvick.,â` / `_lubancorg` / `Sliolep AMry-H` |
| 2 | Summary… White Rabbit… bottle… | **1.000** | 192 | 64 | 905 | `qs agedipuck."forlrthy, Doch,` / `x-indmutsowwmlf S,'pevy.8k-pavdhy'` |
| 3 | Summary… Fish-Footman… croquet… | **1.000** | 192 | 64 | 897 | `ogrituren Hly.me, SPhacks-ply'bgwadu,Wongsowlfichvk` / `æstmpç` / `xbfAr` |
| 4 | Summary… court of justice… | **1.000** | 192 | 64 | 864 | `mous pring, bley.whzy'sthavexSuafcwifrbldms."Tok,'pong` / `--MofrvHp` |
| 5 | Summary… Dorian Gray… | **1.000** | 192 | 64 | 876 | `lochisput. Itea dgom,, fsinvyry'bapedrkluf."vckowbexhTG-2utSjing` |

### Before vs after (SLM / RAG text)

Frozen **before** tables (greedy-era `and and…` loops): [`docs/README-before-decode-opt.md`](docs/README-before-decode-opt.md#sample-runs-5-prompts--3-modes-cpu).

| # | Theme | Before (greedy-style) | After (T + top-k + penalties) |
|---|-------|------------------------|-------------------------------|
| 1 | Alice opening | `and athe an an and a an an are and and a…` | `hesiaro cud, wumentolmply…` (no `and`-loop) |
| 2 | White Rabbit | `and ang the an are an and a…` | ` an'somep, fthungrily,"Ad-v…` |
| 3 | Footmen | `Sus are and and are are an and…` | `SPoft peyfsealin.mr…` |
| 4 | Court | babble / `and`-heavy | `Shenvitcof, y. rilupowhasmb…` |
| 5 | Dorian | `Sand and an a are an and athe…` | `Sar oles, wupkbyinduxims…` |

Takeaway: decode opt **breaks the locked `and/an/are` loop**; text is still nonsense (tiny char LM + little data) but **more diverse**.

### Comparison across modes (same dataset lines)

| Theme (dataset) | BERT P(match) | SLM in→out | SLM text | RAG top-1 | RAG in→out | Notes |
|-----------------|---------------|------------|----------|-----------|------------|-------|
| Alice opening chapter | 0.421 | 159 → 64 | diverse gibberish | **1.000** | 192 → 64 | Exact user retrieve |
| White Rabbit / bottle | 0.423 | 190 → 64 | diverse gibberish | **1.000** | 192 → 64 | Exact user retrieve |
| Fish/Frog Footman | 0.424 | 186 → 64 | diverse gibberish | **1.000** | 192 → 64 | Exact user retrieve |
| Court / Hearts | 0.420 | 189 → 64 | diverse gibberish | **1.000** | 192 → 64 | Exact user retrieve |
| Dorian Gray | 0.420 | 138 → 64 | diverse gibberish | **1.000** | 192 → 64 | Exact user retrieve |
| **Average** | **0.422** | — | no `and`-lock | **1.000** | **192 → 64** | Prefer dataset quotes; external prompts are unfair |

| Mode | What “output” means | Typical in / out | Best signal |
|------|---------------------|------------------|-------------|
| **BERT** | Softmax scores | 128 / — | ~0.42 (still near chance) |
| **SLM** | Temp + top-k continuation (+ penalties) | ~140–190 / 64 | Still weak; less locked `and and…` than pure greedy |
| **RAG+boss** | `Briefing` seed + auto SLM (same decode) | 192 / 64 | Top-1 **1.0** on these exact users; generation still weak |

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
  shared/     data, tokenizer, pairs, chat format, config
  backend/    cpu.rs (NdArray) · gpu.rs (Cuda)
  bert/       encoder + CLS embeddings + match head
  slm/        causal LM
  rag/        index + RagSession (Briefing → SLM continue, hot REPL)
  dump.rs / bench.rs / main.rs
docs/LEARNING.md
data.parquet / data.txt
checkpoints/
```

---

## Expectations

Small data + from-scratch models = learning demo, not production quality. RAG/boss still helps you **see** the industry pattern (retrieve → instruct → generate) even when the tiny SLM output stays rough.

---

## Learn more

[`docs/LEARNING.md`](docs/LEARNING.md) — encoder vs decoder, from-scratch vs fine-tune, Burn, glossary.
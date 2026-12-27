# Ling-3.3-flash (EXL3 2.5 bpw (`mul1`) + Official DSpark, 256K Context + Vision) on 2x NVIDIA DGX Spark

**[Live Telemetry Dossier (`20261226-082329-logic`)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261226-082329-logic/)** | **[10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/)** | **[Hugging Face Weights (`178.12 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1)** | **[TensorFold CUDA PR #12050](https://github.com/ashhart/TensorFold/pull/12050)** | **[Official Lossless Baseline](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)**

Run the **550B-parameter (`inclusionAI/Ling-3.3-flash`, hybrid KDA + MLA + BailingCSAIndexer + 512-expert MoE + Qwen3-MoE-ViT vision)** model paired with the official **BF16 DSpark drafter** (`inclusionAI/Ling-3.3-flash-dspark`, 3-layer MLA SWA-2048 + 128E top-4 MoE + rank-256 Markov head, `block_size=5`) across two **NVIDIA DGX Spark (GB10 SM12.1, 2x 128 GB unified)** nodes over **dual-rail 200 GbE ConnectX-7 RoCE RDMA** using **TensorFold native CUDA** ([PR #12050](https://github.com/ashhart/TensorFold/pull/12050), stacked on [PR #11920](https://github.com/ashhart/TensorFold/pull/11920)).

## At a Glance (`20261226-082329-logic` on 2x NVIDIA DGX Spark)

| Metric | Verified Result | Details |
|---|---:|---|
| **Checkpoint & Pinned Weight SHA** | **`178.12 GiB`** | [`BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1) @ `9df8bfde36be` (`178.08 GiB` weights, universal FP8 backbone) |
| **Official Drafter** | **BF16 DSpark** | [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (clean weights `5f452e1905d3`, config `209b980dcb8f`, `block_size=5`) |
| **Engine PR & Commit** | **PR `#12050` (`f4116db4ef`)** | [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold) `pr/ling33-cuda-dspark-quant` (measured run commit `b73f0d4996`) |
| **Cluster Residency / Free RAM** | **`101.52 GiB` / Rank (`9.5` / `13 GiB` free)** | `262,144`-token context (`3.02 GiB` KV per stream), Qwen3-MoE-ViT vision tower, DSpark drafter, TP=2 RoCE RDMA |
| **Speculative Decode** | **`33.0 tok/s` (`2.23x`)** | vs `14.8 tok/s` plain (`37.7` code, `36.1` structured), **`4/4` EXACT** greedy parity, `3.18 tok/rnd`, `56%` accept, `96.4 ms/rnd` |
| **Cold Prefill (`4.1K / 16.4K / 32.8K`)** | **`550.3 / 411.7 / 335.7 tok/s (4.1K / 16.4K / 32.8K)`** | 4,140 tok: 550.3 tok/s (7.52s); 16,428 tok: 411.7 tok/s (39.90s); 32,814 tok: 335.7 tok/s (97.74s) |
| **Logic Gate (Thinking Off / On)** | **`10/10 (100.0%) @ 38.4 tok/s` / `10/10 (100.0%) @ 30.0 tok/s (0 leaks)`** | Zero truncations, zero `<think>` leaks |
| **MMLU-57 / GSM8K-50 (Thinking Off)** | **`51/57 (89.5%) @ 31.0 tok/s` / `48/50 (96.0%) @ 39.1 tok/s`** | Official lossless FP8 + DSpark baseline: `51/57` MMLU, `50/50` GSM8K |
| **Built-in Vision (`Qwen3-MoE-ViT`)** | **`6/6 (100.0%) @ 26.7 tok/s (10.0s)`** | Native multimodal image inputs |
| **Structured / Tools / Agentic** | **`18/18` (`12/12` parity) / `5/5` / PASS** | Hermes multi-turn agentic: PASS (314.4s, 6 replies, 4/4 modules, 0 repeats, T1 347.1 tok/s) |

## Official Lossless vs 2.5 bpw Comparison

| Configuration | Hardware | Context | Spec Decode | Plain Decode | Prefill (4K / 16K / 32K) | Logic (Off / On) | MMLU | GSM8K | Vision | Struct / Tools |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| [Official FP8 + DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/) | 2x M5 Ultra 512 GB | 1M | 35.1 tok/s (`3.55x`) | 9.9 tok/s | 194 / 192 / 191 tok/s | 10/10 / 10/10 | 51/57 | 50/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 33.0 tok/s (`2.23x`) | 14.8 tok/s | 550 / 412 / 336 tok/s | 10/10 / 10/10 | 51/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks) | 2x DGX Spark 128 GB | 256K | 30.6 tok/s (`2.22x`) | 13.8 tok/s | 179 / 149 / 157 tok/s | 10/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 47.0 tok/s (`3.09x`) | 15.2 tok/s | 998 / 1,015 / 975 tok/s | 9/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 48.6 tok/s (`3.47x`) | 14.0 tok/s | 740 / 743 / 722 tok/s | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |

## Quantization and Architecture Notes

Routed MoE experts (layers 4..71, 512 experts/layer, 546B routed weights) are quantized from the official lossless FP8 checkpoint (`inclusionAI/Ling-3.3-flash` @ `dc830a57e4d0`) to EXL3 2.5 bpw (`mul1` codebook, `K=2.5`). Dense layers 0..3, KDA/MLA/CSA attention projections, BailingCSAIndexer weights, and shared experts are preserved verbatim in official FP8 E4M3 block-128; embeddings, `lm_head`, and the Qwen3-MoE-ViT vision tower remain lossless BF16. Because Metal natively dequantizes FP8 block-128 backbone tensors to BF16 at load (`TF_LING_BACKBONE=bf16`), this single 178.12 GiB universal checkpoint serves both 2x NVIDIA DGX Spark (CUDA SM12.1) and 1x Apple M5 Ultra 512 GB (Metal 4 NAX).

On 2x NVIDIA DGX Spark (128 GB unified memory per node), `--context 262144` keeps Rank 0 at ~`9.5 GiB` free RAM and Rank 1 at ~`13 GiB` free RAM with zero OOM pressure across all qualification benchmarks.

## Quick Start

### 1. Download Pinned Weights (`178.12 GiB`) and Official DSpark Drafter on Both Nodes

```bash
hf download BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1 \
  --revision 9df8bfde36be90fb848caa194cc0f3ae4c53f1cf \
  --local-dir ~/models/Ling-3.3-flash-EXL3-2.5bpw-mul1

# Download official DSpark clean weights and config
hf download inclusionAI/Ling-3.3-flash-dspark \
  --revision 5f452e1905d30e78829b2fb0b3bdd9ad461c80db \
  --local-dir ~/models/Ling-3.3-flash-dspark
hf download inclusionAI/Ling-3.3-flash-dspark config.json \
  --revision 209b980dcb8f \
  --local-dir ~/models/Ling-3.3-flash-dspark
```

### 2. Build TensorFold Native CUDA SM12.1 (`Zig 0.17.0` + CUDA 13) on Rank 0 and Sync to Rank 1

```bash
git clone --branch pr/ling33-cuda-dspark-quant --single-branch \
  https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold
git checkout f4116db4ef
zig build native -Dnvcc="$(command -v nvcc)" -Dsm=121 -Doptimize=ReleaseFast
mkdir -p ~/bin && cp zig-out/native/bin/tensorfold-native ~/bin/tensorfold-native
scp ~/bin/tensorfold-native 10.0.0.30:~/bin/tensorfold-native
```

### 3. Launch Both Ranks Over 200 GbE RoCE RDMA (`0.0.0.0:8888`)

Set `MASTER_IP`, `WORKER_SSH`, `NCCL_IFACE`, and `ROCE_HCAS` in [serve_2xspark.sh](serve_2xspark.sh) (or override via environment variables) to match your QSFP link, then launch from Rank 0:

```bash
git clone https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks.git
cd ling-33-flash-exl3-2p5bpw-2x-dgx-sparks
TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh up 8888
TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh status 8888
```

### 4. Query the Server (OpenAI-Compatible API)

```bash
curl -sS http://<rank0-ip>:8888/v1/chat/completions \
  -H "Authorization: Bearer apikey" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Ling-3.3-flash-EXL3-2.5bpw-fp8bb",
    "messages": [{"role": "user", "content": "Explain how DSpark speculative decoding pairs with hybrid KDA+MLA MoE inference in 3 bullets."}],
    "max_tokens": 512
  }'
```

## Qualification Results (`recipe-harness`)

### 10-question logic gate (Thinking Off vs Thinking On)

Live interactive results (side-by-side Before/After replies and full Chain of Thought): [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/) | [Run `20261226-082329-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261226-082329-logic/)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **38.4 tok/s** | 7,031 completion tokens | 182.9s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **30.0 tok/s** | 13,069 completion tokens | 36,541 reasoning chars | 435.7s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 34.4 tok/s, 21.11s, 726 tok) | **PASS** (`3`, 24.4 tok/s, 171.07s, 4,182 tok, 16,062c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 40.9 tok/s, 13.84s, 566 tok) | **PASS** (`C`, 28.6 tok/s, 14.09s, 403 tok, 1,410c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 37.3 tok/s, 18.79s, 701 tok) | **PASS** (`Bob`, 34.8 tok/s, 38.42s, 1,339 tok, 2,649c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 38.8 tok/s, 19.72s, 765 tok) | **PASS** (`Delta`, 31.8 tok/s, 18.53s, 589 tok, 1,171c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 42.0 tok/s, 8.13s, 342 tok) | **PASS** (`25`, 33.1 tok/s, 11.30s, 374 tok, 556c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 40.5 tok/s, 9.75s, 395 tok) | **PASS** (`23`, 34.8 tok/s, 15.85s, 551 tok, 847c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 43.7 tok/s, 10.44s, 456 tok) | **PASS** (`68`, 37.2 tok/s, 21.13s, 787 tok, 1,357c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 32.9 tok/s, 20.39s, 671 tok) | **PASS** (`21`, 32.3 tok/s, 105.49s, 3,405 tok, 9,966c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 40.5 tok/s, 48.98s, 1,982 tok) | **PASS** (`58`, 36.4 tok/s, 25.07s, 912 tok, 1,186c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 36.4 tok/s, 11.72s, 427 tok) | **PASS** (`100`, 35.7 tok/s, 14.78s, 527 tok, 1,337c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/dedup-invariant/) |

### speculative decoding (drafted vs undrafted)

- **Speculative Decoding**: Drafted **33.0 tok/s** vs Undrafted **14.8 tok/s** (**2.23x** speedup) | Greedy parity **4/4** exact | Engine **3.18 tok/round**, 56% accepted

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 26.9 | 14.9 | **1.81x** | 0.25s | **EXACT** (`aae24ee7bba6`) |
| `code` | 37.7 | 14.5 | **2.60x** | 0.28s | **EXACT** (`ff2561a74992`) |
| `structured` | 36.1 | 14.5 | **2.49x** | 0.30s | **EXACT** (`91a070a451a0`) |
| `list` | 31.4 | 15.1 | **2.08x** | 0.30s | **EXACT** (`76fbffe42ea0`) |

### built-in vision check

- **Built-in Vision Check**: **6/6 (100.0%)** | **26.7 tok/s** | 267 completion tokens | 10.0s total

| # | Case | Dimension | Expected | Result |
|---:|---|---|---|---|
| 1 | `color-shape` | Color and shape recognition | `red circle` | **PASS** (`red circle`, 21.8 tok/s, 1.37s, 30 tok) |
| 2 | `ocr-code` | Verbatim alphanumeric OCR | `CODE-4829` | **PASS** (`CODE-4829`, 21.7 tok/s, 1.20s, 26 tok) |
| 3 | `object-count` | Visual object counting | `5` | **PASS** (`5`, 16.1 tok/s, 0.93s, 15 tok) |
| 4 | `spatial-layout` | Spatial localization (left vs right) | `triangle` | **PASS** (`triangle`, 31.1 tok/s, 1.61s, 50 tok) |
| 5 | `multi-image-compare` | Multi-image OCR + arithmetic | `164` | **PASS** (`164`, 30.0 tok/s, 2.10s, 63 tok) |
| 6 | `chart-bar-max` | Chart / bar height comparison | `B` | **PASS** (`B`, 29.7 tok/s, 2.80s, 83 tok) |

### checks

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 24047 tokens; turn1 13198 tok @ 347.1 tok/s (38.027s), warm cache 0.0% (avg ttft 55.27s), 314.4 s |
| gsm8k | gsm8k (thinking off): 48/50 (96.0%); 0 errors, 0 cut, 39.1 tok/s (280s) |
| mmlu | mmlu (thinking off): 51/57 (89.5%, 57 subj x 1); 0 errors, 2 cut, 31.0 tok/s (530s) |
| prefill | 4140 tokens 550.3 tok/s (7.523 s), 16428 tokens 411.7 tok/s (39.898 s), 32814 tokens 335.7 tok/s (97.735 s) |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## WebGL2 GPU Demos, Torchlight Depths & 3D Voxel Suites

All five core WebGL2 GPU shaders (`demo-suite`), the self-playing 3D isometric game (`torchlight-depths`), and all three 3D voxel scenes (`voxel`, `voxel-coral`, `voxel-demo94`) were measured in both Thinking Off (`direct`) and Thinking On (`thinking`) modes and published to [`recipes.c21r.com`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/).

| Suite / Scene | Run | First-Shot Pass | Rendered | Notes & Live Link |
|---|---|---:|---:|---|
| `black-hole-lensing` | [`20261227-021623-demo-suite`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261227-021623-demo-suite/) | **1/2** | **1/2** | Direct PASS (32.3 tok/s, `zfight=0px`), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/black-hole-lensing.direct.scene.html) |
| `fractal-golden-cathedral` | `20261227-021623-demo-suite` | 0/2 | **1/2** | Thinking rendered (45.1 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/fractal-golden-cathedral.thinking.scene.html) |
| `gpu-curl-particles` | `20261227-021623-demo-suite` | 0/2 | **2/2** | Both modes rendered (62.1 tok/s avg), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/gpu-curl-particles.thinking.scene.html) |
| `chrome-glass-kinetics` | `20261227-021623-demo-suite` | 0/2 | **1/2** | Thinking rendered (35.2 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/chrome-glass-kinetics.thinking.scene.html) |
| `navier-stokes-cymatics` | `20261227-021623-demo-suite` | 0/2 | **1/2** | Thinking rendered (30.4 tok/s), [Live Demo](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/navier-stokes-cymatics.thinking.scene.html) |
| `torchlight-depths` | [`20261227-065719-torchlight-depths`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261227-065719-torchlight-depths/) | 0/2 | **2/2** | Direct 60.2 FPS (dist 16.82, 53.9 tok/s avg), [Play Live](https://recipes.c21r.com/demos/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/torchlight-depths.direct.scene.html) |
| `terraced-aqueduct-glasshouse` | [`20261227-084717-voxel`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261227-084717-voxel/) | 0/2 | **2/2** | Both modes `zfight=0px`, thinking `dup=0` (32.9 tok/s avg), [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/terraced-aqueduct-glasshouse.thinking.scene.html) |
| `sunken-coral-metro` | [`20261227-093142-voxel-coral`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261227-093142-voxel-coral/) | 0/2 | **2/2** | Thinking `zfight=0px`, `cop=0`, `dup=0` (54.8 tok/s avg), [3D Scene](https://recipes.c21r.com/voxel/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/sunken-coral-metro.thinking.scene.html) |
| `second-voxelity-94` | [`20261227-101855-voxel-demo94`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261227-101855-voxel-demo94/) | 0/2 | 0/2 | 33.2 tok/s avg (render error direct, length limit thinking) |

## Related Links

- **Live Target Dossier:** https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/
- **Ling-3.3-flash Family Hub & Live Demos:** https://recipes.c21r.com/models/ling-3-3-flash/ | [WebGL2 Demos](https://recipes.c21r.com/modalities/demos/) | [3D Voxels](https://recipes.c21r.com/modalities/voxel/) | [3D Games](https://recipes.c21r.com/modalities/games/)
- **Universal Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1
- **Single-Node Apple M5 Ultra 512 GB Recipe:** https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra
- **2x DGX Spark FITQ 2.0 2.5 bpw (`fq2p5`) Recipe:** https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks
- **Official Lossless FP8 Reports:** [Plain](https://recipes.c21r.com/target/ling-33-flash-fp8-2x-m5-ultra-rdma/) | [With DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)

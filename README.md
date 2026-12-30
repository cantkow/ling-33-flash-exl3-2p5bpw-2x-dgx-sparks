# Ling-3.3-flash (EXL3 2.5 bpw (`mul1`) + Official DSpark, 256K Context + Vision) on 2x and 4x NVIDIA DGX Spark

**[2x Spark Dense4 Live Dossier (`20261230-160927-logic`)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-160927-logic/)** | **[4x Spark Live Dossier (`20261228-020819-logic`)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/20261228-020819-logic/)** | **[2x Spark FP8-Backbone Dossier (`20261228-034442-logic`)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261228-034442-logic/)** | **[HF Dense4 Weights (`171.26 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw)** | **[HF FP8-Backbone Weights (`178.12 GiB`)](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1)** | **[Official Lossless Baseline](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)**

Run the **550B-parameter (`inclusionAI/Ling-3.3-flash`, hybrid KDA + MLA + BailingCSAIndexer + 512-expert MoE + Qwen3-MoE-ViT vision)** model paired with the official **BF16 DSpark drafter** (`inclusionAI/Ling-3.3-flash-dspark`, 3-layer MLA SWA-2048 + 128E top-4 MoE + rank-256 Markov head, `block_size=5`) across **2x or 4x NVIDIA DGX Spark (GB10 SM12.1, 128 GB unified per node)** over **dual-rail 200 GbE ConnectX-7 RoCE RDMA** using **TensorFold native CUDA** ([`feat/ling33-cuda-4xspark-perf`](https://github.com/cantkow/TensorFold/tree/feat/ling33-cuda-4xspark-perf) @ `a461b5467a`, built on [PR #12050](https://github.com/ashhart/TensorFold/pull/12050)).

## At a Glance (Engine Commit `a461b5467a`)

| Metric | 4x DGX Spark (`TP=4/EP=4`, `16 GiB` Cache) | 2x DGX Spark (`TP=2`, `0 GiB` Cache) |
|---|---|---|
| **Live Dossier** | [`20261228-020819-logic`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/20261228-020819-logic/) | [`20261228-034442-logic`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261228-034442-logic/) |
| **Checkpoint & Pinned SHA** | [`BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1) @ `9df8bfde36be` (`178.12 GiB`) | Same universal checkpoint (`178.12 GiB`) |
| **Official Drafter** | [`inclusionAI/Ling-3.3-flash-dspark`](https://huggingface.co/inclusionAI/Ling-3.3-flash-dspark) (`5f452e1905d3`, config `209b980dcb8f`, `block_size=5`) | Same official BF16 DSpark drafter |
| **Cluster Residency / Free RAM** | **`54.61 GiB` / Rank (`53` to `59 GiB` free)**, `222.6s` load, `16 GiB` prompt cache | **`101.54 GiB` / Rank (`11 GiB` free)**, `352.4s` load, `0 GiB` prompt cache |
| **Speculative Decode (DSpark)** | **`46.4 tok/s` (`2.39x`)** vs `19.4` plain (`53.3` struct, `51.6` code; unloaded `48.7` vs `22.0`), **`4/4` EXACT** | **`29.8 tok/s` (`2.10x`)** vs `14.2` plain (`35.0` struct, `34.5` code; baseline `33.0` vs `14.8`), **`4/4` EXACT** |
| **Cold Prefill (`4.1K / 16.4K / 32.8K`)** | **`732.3 / 851.6 / 855.5 tok/s`** (`5.66s / 19.30s / 38.36s`) | **`544.6 / 470.0 / 445.7 tok/s`** (`7.61s / 34.95s / 73.62s`; +32.8% at 32K vs baseline `335.7`) |
| **Hermes Multi-Turn Agentic** | **PASS (`36.4s`)**, `88.3%` warm cache, `3.73s` avg TTFT, T1 `746.1 tok/s` | **PASS (`276.6s`)**, `0.0%` cache, `48.94s` avg TTFT, T1 `414.0 tok/s` (down from `314.4s`) |
| **Logic Gate (Thinking Off / On)** | **`9/10` (`43.2 tok/s`) / `10/10` (`39.8 tok/s`, `0` leaks)** | **`10/10` (`33.6 tok/s`) / `10/10` (`27.5 tok/s`, `0` leaks)** |
| **MMLU-57 / GSM8K-50 (Thinking Off)** | **`49/57 (86.0%)` @ `45.5` / `49/50 (98.0%)` @ `47.1 tok/s`** | **`52/57 (91.2%)` @ `27.7` / `48/50 (96.0%)` @ `36.1 tok/s`** |
| **Built-in Vision (`Qwen3-MoE-ViT`)** | **`6/6 (100.0%)` @ `31.6 tok/s` (`8.5s`)** | **`6/6 (100.0%)` @ `25.9 tok/s` (`14.7s`)** |
| **Structured / Tools** | **`18/18` (`12/12` parity) / `5/5`** | **`18/18` (`12/12` parity) / `5/5`** |

Notes on `a461b5467a`: On 4x DGX Spark, EXL3 routed MoE automatically switches to Expert Parallelism (`EP=4`, 128 uncut experts per rank) with Tensor Core CSA MMA prefill (`855.5 tok/s` at 32K), fused KDA/MLP projections, graphed DSpark RoCE, and `16 GiB` prompt cache (`36.4s` Hermes agentic). On 2x DGX Spark, Tensor Core CSA MMA raises 16K/32K cold prefill from `411.7 / 335.7` to `470.0 / 445.7 tok/s` and cuts Hermes agentic latency from `314.4s` to `276.6s`; during `20261228-034442-logic`, concurrent LAN traffic on port 8888 added queuing delay to the `code` speculative phase (`13.29s` TTFT).

## Official Lossless vs 2.5 bpw Comparison

| Configuration | Hardware | Context | Spec Decode | Plain Decode | Prefill (4K / 16K / 32K) | Agentic | Logic (Off / On) | MMLU | GSM8K | Vision | Struct / Tools |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| [Official FP8 + DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/) | 2x M5 Ultra 512 GB | 1M | 35.1 tok/s (`3.55x`) | 9.9 tok/s | 194 / 192 / 191 tok/s | 139.9s | 10/10 / 10/10 | 51/57 | 50/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark (4x)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-4x-dgx-spark-roce/) | 4x DGX Spark 128 GB | 256K | **50.4 tok/s (`2.28x`)** | **22.1 tok/s** | 787 / 779 / 762 tok/s | **34.3s** | 10/10 / 10/10 | 51/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark (4x)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/) | 4x DGX Spark 128 GB | 256K | 46.4 tok/s (`2.39x`) | 19.4 tok/s | 732 / **852 / 856 tok/s** | 36.4s | 9/10 / 10/10 | 49/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dspark-2x-dgx-spark-roce/) | 2x DGX Spark 128 GB | 256K | 35.8 tok/s (`2.27x`) | 15.8 tok/s | 599 / 481 / 386 tok/s | 259.8s | 10/10 / 10/10 | 50/57 | **50/50** | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-160927-logic/) | 2x DGX Spark 128 GB | 256K | **37.6 tok/s (`1.99x`)** | **18.9 tok/s** | 535 / 454 / 420 tok/s | 283.5s | 10/10 / 10/10 | 51/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-152246-logic/) | 2x DGX Spark 128 GB | 256K | 31.5 tok/s (`1.71x`) | 18.4 tok/s | 523 / 483 / 457 tok/s | 321.2s | 9/10 / 10/10 | 51/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark (2x)](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/) | 2x DGX Spark 128 GB | 256K | 29.8 tok/s (`2.10x`) | 14.2 tok/s | 545 / 470 / 446 tok/s | 276.6s | 10/10 / 10/10 | **52/57** | 48/50 | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-133516-logic/) | 1x M5 Ultra 512 GB | 1M | **53.2 tok/s (`2.30x`)** | **23.1 tok/s** | **1,020 / 1,054 / 1,019 tok/s** | **29.9s** | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + 4 bpw Dense + DSpark](https://recipes.c21r.com/target/ling-33-flash-fitq2-2p5bpw-dense4bpw-dspark-m5-ultra-512/20261230-135047-logic/) | 1x M5 Ultra 512 GB | 1M | 45.1 tok/s (`2.22x`) | 20.3 tok/s | 671 / 681 / 667 tok/s | 41.4s | 10/10 / 10/10 | 50/57 | **50/50** | 6/6 | 18/18 / 5/5 |
| [EXL3 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 47.0 tok/s (`3.09x`) | 15.2 tok/s | 998 / 1,015 / 975 tok/s | 31.7s | 9/10 / 10/10 | 50/57 | 48/50 | 6/6 | 18/18 / 5/5 |
| [FITQ 2.0 2.5 bpw + DSpark](https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-m5-ultra) | 1x M5 Ultra 512 GB | 1M | 48.6 tok/s (`3.47x`) | 14.0 tok/s | 740 / 743 / 722 tok/s | 37.3s | 10/10 / 10/10 | 50/57 | 49/50 | 6/6 | 18/18 / 5/5 |

## Dense 4.0 bpw Backbone Variant on 2x DGX Spark (`20261230-160927-logic`)

Quantizing the `621` dense/attention/shared projections to EXL3 4.0 bpw (`mul1`) drops 2x DGX Spark residency from `101.54` to **`97.68 GiB` per rank** (`272.5s` load, `2.8 GiB` spare after the `12.2 GiB` OS reserve) and lifts 2x Spark decode to **`37.6 tok/s` speculative (`1.99x`, `41.1` list, `39.7` code, `37.4` struct, `32.1` prose, `4/4` EXACT, `3.11 tok/rnd`, `56%` accept, `82.8 ms/rnd`)** and **`18.9 tok/s` plain (+33.1% vs `14.2`)**, with `534.6 / 453.7 / 420.1 tok/s` cold prefill (4K/16K/32K), **`10/10` logic off (`40.2 tok/s`) / `10/10` on (`37.0 tok/s`, `0` leaks)**, **`51/57` MMLU (`34.4 tok/s`)**, **`49/50` GSM8K (`42.6 tok/s`)**, `283.5s` Hermes agentic (`411.7 tok/s` T1), **`6/6` vision (`31.3 tok/s`)**, `18/18` structured (`12/12` parity), and `5/5` tools.

- **Live Dossier & Logic Gate:** [`20261230-160927-logic`](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/20261230-160927-logic/) | [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/)
- **Pinned Weights:** [`BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw`](https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw) @ `d312456a8629be566fd4ba0fae84ca1387d8c9fe` (`171.26 GiB`)
- **Engine Branch:** [`cantkow/TensorFold`](https://github.com/cantkow/TensorFold/tree/feat/ling33-dense4-cuda) `feat/ling33-dense4-cuda` (`f829d19029`)

```bash
hf download BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw \
  --revision d312456a8629be566fd4ba0fae84ca1387d8c9fe \
  --local-dir ~/models/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw

git clone --branch feat/ling33-dense4-cuda --single-branch \
  https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold && git checkout f829d19029
zig build native -Dnvcc=/usr/local/cuda/bin/nvcc -Dsm=121 -Doptimize=ReleaseFast

MODEL="$HOME/models/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw" \
NAME="Ling-3.3-flash-EXL3-2.5bpw-dense4bpw" \
TENSORFOLD_API_KEY="apikey" ./serve_2xspark.sh up 8888
```

## Quantization and Architecture Notes

Routed MoE experts (layers 4..71, 512 experts/layer, 546B routed weights) are quantized from the official lossless FP8 checkpoint (`inclusionAI/Ling-3.3-flash` @ `dc830a57e4d0`) to EXL3 2.5 bpw (`mul1` codebook, `K=2.5`). Dense layers 0..3, KDA/MLA/CSA attention projections, BailingCSAIndexer weights, and shared experts are preserved verbatim in official FP8 E4M3 block-128; embeddings, `lm_head`, and the Qwen3-MoE-ViT vision tower remain lossless BF16. Because Metal natively dequantizes FP8 block-128 backbone tensors to BF16 at load (`TF_LING_BACKBONE=bf16`), this single 178.12 GiB universal checkpoint serves 2x DGX Spark, 4x DGX Spark, and 1x Apple M5 Ultra 512 GB.

- **2x DGX Spark (`TP=2`):** `--context 262144 --prompt-cache-gib 0` keeps each node at ~`101.54 GiB` residency and ~`11 GiB` free RAM.
- **4x DGX Spark (`TP=4/EP=4`):** `--context 262144 --prompt-cache-gib 16` drops residency to `54.61 GiB` per node with `53` to `59 GiB` free RAM per node, enabling a 16 GiB prompt cache (`88.3%` warm cache hit rate on Hermes multi-turn agentic) and zero throughput drop from 16K to 32K prefill (`855.5 tok/s`).

## Quick Start

### 1. Download Pinned Weights (`178.12 GiB`) and Official DSpark Drafter (All Nodes or Shared NFS)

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

### 2. Build TensorFold Native CUDA SM12.1 (`Zig 0.17.0` + CUDA 13) on Rank 0 and Sync to Workers

```bash
git clone --branch feat/ling33-cuda-4xspark-perf --single-branch \
  https://github.com/cantkow/TensorFold.git ~/TensorFold
cd ~/TensorFold
git checkout a461b5467a
zig build native -Dnvcc="$(command -v nvcc)" -Dsm=121 -Doptimize=ReleaseFast
mkdir -p ~/bin && cp zig-out/native/bin/tensorfold-native ~/bin/tensorfold-native
# Sync to worker nodes (10.0.0.30 for 2x; add 10.0.0.40 10.0.0.50 for 4x)
for h in 10.0.0.30 10.0.0.40 10.0.0.50; do
  scp ~/bin/tensorfold-native "$h":~/bin/tensorfold-native
done
```

### 3. Launch Over 200 GbE RoCE RDMA (`0.0.0.0:8888`)

Set `MASTER_IP`, `WORKER_SSH` (or `WORKERS_SSH`), `NCCL_IFACE`, and `ROCE_HCAS` to match your QSFP fabric, then launch from Rank 0:

```bash
git clone https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-2x-dgx-sparks.git
cd ling-33-flash-exl3-2p5bpw-2x-dgx-sparks

# 4x DGX Spark (TP=4/EP=4, 16 GiB prompt cache):
TENSORFOLD_API_KEY="apikey" ./serve_4xspark.sh up 8888
TENSORFOLD_API_KEY="apikey" ./serve_4xspark.sh status 8888

# Or 2x DGX Spark (TP=2, 0 GiB prompt cache):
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

## Qualification Results: 4x DGX Spark (`20261228-020819-logic`)

Live interactive results: [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/) | [Run `20261228-020819-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/20261228-020819-logic/)

### 10-question logic gate (4x Spark, Thinking Off vs Thinking On)

- **Thinking Off** (`max_tokens=16,384`): **9/10 (90.0%)** | **43.2 tok/s** | 8,072 completion tokens | 187.1s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **39.8 tok/s** | 9,960 completion tokens | 26,583 reasoning chars | 250.3s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 40.6 tok/s, 87.80s, 3,563 tok) | **PASS** (`3`, 37.3 tok/s, 53.74s, 2,002 tok, 7,386c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 27.4 tok/s, 18.60s, 510 tok) | **PASS** (`C`, 44.0 tok/s, 11.98s, 527 tok, 1,595c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 29.9 tok/s, 17.07s, 511 tok) | **PASS** (`Bob`, 48.8 tok/s, 28.74s, 1,403 tok, 3,257c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 52.4 tok/s, 13.88s, 727 tok) | **PASS** (`Delta`, 42.5 tok/s, 12.46s, 529 tok, 1,138c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 58.1 tok/s, 6.20s, 360 tok) | **PASS** (`25`, 42.4 tok/s, 8.36s, 354 tok, 664c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 57.3 tok/s, 7.02s, 402 tok) | **PASS** (`23`, 47.9 tok/s, 11.86s, 568 tok, 874c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 59.5 tok/s, 5.90s, 351 tok) | **PASS** (`68`, 47.6 tok/s, 20.77s, 989 tok, 1,835c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **FAIL** (`7`, 51.0 tok/s, 13.69s, 698 tok) | **PASS** (`21`, 35.1 tok/s, 55.39s, 1,944 tok, 6,528c think) | thinking fixes | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 58.0 tok/s, 8.31s, 482 tok) | **PASS** (`58`, 36.9 tok/s, 30.50s, 1,124 tok, 1,956c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 54.3 tok/s, 8.61s, 468 tok) | **PASS** (`100`, 31.5 tok/s, 16.53s, 520 tok, 1,350c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/dedup-invariant/) |

### speculative decoding and checks (4x Spark)

- **Speculative Decoding**: Drafted **46.4 tok/s** vs Undrafted **19.4 tok/s** (**2.39x** speedup) | Greedy parity **4/4** exact | Engine **3.12 tok/round**, 57% accepted, **67.3 ms/round** (fresh unloaded speculative check: **48.7 tok/s** vs **22.0 tok/s** plain, `64.1 ms/round`)

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 38.9 | 19.5 | **1.99x** | 0.12s | **EXACT** (`96fae274758c`) |
| `code` | 51.6 | 19.7 | **2.62x** | 0.09s | **EXACT** (`ff2561a74992`) |
| `structured` | 53.3 | 20.8 | **2.56x** | 0.09s | **EXACT** (`804787d2e9d3`) |
| `list` | 41.7 | 17.8 | **2.34x** | 4.30s | **EXACT** (`782f0d82e071`) |

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 24014 tokens; turn1 13165 tok @ 746.1 tok/s (17.645s), warm cache 88.3% (avg ttft 3.73s), 36.4 s |
| gsm8k | gsm8k (thinking off): 49/50 (98.0%); 0 errors, 0 cut, 47.1 tok/s (242s) |
| mmlu | mmlu (thinking off): 49/57 (86.0%, 57 subj x 1); 0 errors, 2 cut, 45.5 tok/s (364s) |
| prefill | 4144 tokens 732.3 tok/s (5.659 s), 16431 tokens 851.6 tok/s (19.295 s), 32813 tokens 855.5 tok/s (38.355 s) |
| vision | 6/6 (100.0%), 31.6 tok/s, 268 completion tokens, 8.5s total |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## Qualification Results: 2x DGX Spark (`20261228-034442-logic`)

Live interactive results: [10-Question Logic Gate](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/) | [Run `20261228-034442-logic` Dossier](https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/20261228-034442-logic/)

### 10-question logic gate (2x Spark, Thinking Off vs Thinking On)

- **Thinking Off** (`max_tokens=16,384`): **10/10 (100.0%)** | **33.6 tok/s** | 11,927 completion tokens | 354.9s total | 0 truncated
- **Thinking On** (`max_tokens=50,176`): **10/10 (100.0%)** | **27.5 tok/s** | 8,875 completion tokens | 23,186 reasoning chars | 323.2s total | 0 truncated | 0 `<think>` leaks

| # | Question | Dimension | Ground Truth | Thinking Off | Thinking On | Delta | Trace |
|---:|---|---|---:|---|---|---|---|
| 1 | `river-capacity` | Premise faithfulness (anti-memorization) | `3` | **PASS** (`3`, 30.7 tok/s, 129.44s, 3,980 tok) | **PASS** (`3`, 21.8 tok/s, 92.54s, 2,019 tok, 8,147c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/river-capacity/) |
| 2 | `syllogism` | Formal quantifier and syllogistic logic | `C` | **PASS** (`C`, 27.2 tok/s, 23.64s, 644 tok) | **PASS** (`C`, 28.0 tok/s, 16.51s, 463 tok, 1,578c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/syllogism/) |
| 3 | `knights-knaves` | Self-referential truth-table deduction | `Bob` | **PASS** (`Bob`, 35.0 tok/s, 20.05s, 701 tok) | **PASS** (`Bob`, 32.8 tok/s, 40.99s, 1,343 tok, 2,798c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/knights-knaves/) |
| 4 | `scheduling-csp` | Constraint satisfaction and ordering | `Delta` | **PASS** (`Delta`, 38.7 tok/s, 19.14s, 740 tok) | **PASS** (`Delta`, 31.9 tok/s, 13.77s, 440 tok, 996c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/scheduling-csp/) |
| 5 | `bayes-base-rate` | Conditional probability (base-rate Bayes) | `25` | **PASS** (`25`, 43.4 tok/s, 8.22s, 357 tok) | **PASS** (`25`, 33.8 tok/s, 13.87s, 469 tok, 883c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/bayes-base-rate/) |
| 6 | `state-tracking` | Sequential state tracking and mutation | `23` | **PASS** (`23`, 40.0 tok/s, 9.87s, 395 tok) | **PASS** (`23`, 41.0 tok/s, 17.30s, 710 tok, 877c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/state-tracking/) |
| 7 | `code-trace` | Algorithmic control-flow simulation | `68` | **PASS** (`68`, 45.4 tok/s, 8.95s, 406 tok) | **PASS** (`68`, 41.1 tok/s, 17.91s, 736 tok, 1,204c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/code-trace/) |
| 8 | `adversarial-pigeonhole` | Adversarial worst-case combinatorics | `21` | **PASS** (`21`, 34.6 tok/s, 39.95s, 1,381 tok) | **PASS** (`21`, 28.2 tok/s, 44.06s, 1,244 tok, 4,081c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/adversarial-pigeonhole/) |
| 9 | `modular-crt` | Modular arithmetic (staggered schedules) | `58` | **PASS** (`58`, 42.6 tok/s, 67.20s, 2,863 tok) | **PASS** (`58`, 25.4 tok/s, 35.09s, 893 tok, 1,161c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/modular-crt/) |
| 10 | `dedup-invariant` | Non-linear ratio conservation invariant | `100` | **PASS** (`100`, 16.2 tok/s, 28.44s, 460 tok) | **PASS** (`100`, 17.9 tok/s, 31.16s, 558 tok, 1,461c think) | both pass | [Before/After](https://recipes.c21r.com/logic/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/dedup-invariant/) |

### speculative decoding and checks (2x Spark)

- **Speculative Decoding**: Drafted **29.8 tok/s** vs Undrafted **14.2 tok/s** (**2.10x** speedup) | Greedy parity **4/4** exact | Engine **3.03 tok/round**, 53% accepted, **101.7 ms/round**

| Domain | Drafted (tok/s) | Undrafted (tok/s) | Speedup | TTFT | Parity (SHA) |
|---|---:|---:|---:|---:|---|
| `prose` | 21.9 | 14.0 | **1.56x** | 0.31s | **EXACT** (`9956a87c7640`) |
| `code` | 34.5 | 13.9 | **2.48x** | 13.29s | **EXACT** (`ff2561a74992`) |
| `structured` | 35.0 | 14.6 | **2.40x** | 0.37s | **EXACT** (`11a3241225d4`) |
| `list` | 27.6 | 14.2 | **1.94x** | 0.31s | **EXACT** (`6ad02b25e886`) |

| Check | Result |
|---|---|
| agentic-hermes | right; 6 replies, 4/4 trail modules read, 0 repeat reads, longest identical run 1, peak prompt 24034 tokens; turn1 13185 tok @ 414.0 tok/s (31.846s), warm cache 0.0% (avg ttft 48.94s), 276.6 s |
| gsm8k | gsm8k (thinking off): 48/50 (96.0%); 0 errors, 0 cut, 36.1 tok/s (313s) |
| mmlu | mmlu (thinking off): 52/57 (91.2%, 57 subj x 1); 0 errors, 2 cut, 27.7 tok/s (581s) |
| prefill | 4142 tokens 544.6 tok/s (7.606 s), 16429 tokens 470.0 tok/s (34.954 s), 32813 tokens 445.7 tok/s (73.62 s) |
| vision | 6/6 (100.0%), 25.9 tok/s, 382 completion tokens, 14.7s total |
| structured | 18/18 obey, drafted == plain 12/12; a bad regex -> 400 |
| tools | 5/5 tool cases right |

## WebGL2 GPU Demos, Torchlight Depths & 3D Voxel Suites (2x Spark)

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

- **Live 2x Spark Dense4 Target Dossier:** https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dense4bpw-dspark-2x-dgx-spark-roce/
- **Live 4x Spark Target Dossier:** https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-4x-dgx-spark-roce/
- **Live 2x Spark Target Dossier (FP8 Backbone):** https://recipes.c21r.com/target/ling-33-flash-exl3-2p5bpw-dspark-2x-dgx-spark-roce/
- **Ling-3.3-flash Family Hub & Live Demos:** https://recipes.c21r.com/models/ling-3-3-flash/ | [WebGL2 Demos](https://recipes.c21r.com/modalities/demos/) | [3D Voxels](https://recipes.c21r.com/modalities/voxel/) | [3D Games](https://recipes.c21r.com/modalities/games/)
- **Dense4 Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-dense4bpw
- **Universal FP8-Backbone Weights (Hugging Face):** https://huggingface.co/BobClawblaw/Ling-3.3-flash-EXL3-2.5bpw-mul1
- **Single-Node Apple M5 Ultra 512 GB Recipe:** https://github.com/cantkow/ling-33-flash-exl3-2p5bpw-m5-ultra
- **2x/4x DGX Spark FITQ 2.0 2.5 bpw (`fq2p5`) Recipe:** https://github.com/cantkow/ling-33-flash-fitq2-2p5bpw-2x-dgx-sparks
- **Official Lossless FP8 Reports:** [Plain](https://recipes.c21r.com/target/ling-33-flash-fp8-2x-m5-ultra-rdma/) | [With DSpark](https://recipes.c21r.com/target/ling-33-flash-fp8-dspark-2x-m5-ultra-rdma/)

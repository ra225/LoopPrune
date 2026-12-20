# LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-4b44ce.svg)](https://openreview.net/forum?id=KSdT4wLb1i)
[![OpenReview](https://img.shields.io/badge/OpenReview-Paper-b31b1b.svg)](https://openreview.net/forum?id=KSdT4wLb1i)
[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-ee4c2c.svg)](https://pytorch.org/)

**LoopPrune** (*NeurIPS 2026*).

## Overview

Conventional structured pruning methods treat Large Language Models (LLMs) as static sequential execution graphs—removing a layer permanently sacrifices both its parameters and a non-linear reasoning step. **LoopPrune** breaks this coupling through **Depth-Parameter Decoupling**, reframing compression as a dynamic execution path optimization problem:

* **Reusable Pre-trained Primitives:** Decouples an *L*-layer LLM into 2*L* fine-grained modules `[A_0, F_0, A_1, F_1, ..., A_{L-1}, F_{L-1}]` (Attention / Linear Attention and FFN).
* **Loop-Based Chromosome Encoding:** Each gene `c_i ∈ {0, 1, ..., K}` controls whether module `i` is skipped (`0`), executed once (`1`), or iterated (`>=2`). Consecutive identical loop values form a **Coherent Loop Block** executed together as a unit, decoupling effective depth from unique parameter count.
* **Hybrid Evolutionary Search:** Combines Multi-Tier Population Initialization (Elite Pool Transfer, Structural Priors, Wanda-Guided Sampling, Constrained Random) with Top-20 truncation selection, Two-point crossover, Block-Aware & Performance-Aware mutation, and periodic Local Search.
* **Lightweight RMSNorm Recalibration:** Freezes all Attention and FFN weights and fine-tunes only normalization affine parameters (~0.003% of total parameters) in FP32 with AMP to realign activation distributions induced by skipping and looping.

## Repository Structure

```text
LoopPrune/
├── end-to-end/
│   ├── genetic_pruning.py           # DecoupledLlamaModel, chromosome decoding, and GeneticPruner (EA + Local Search)
│   ├── main_genetic.py              # Main CLI entry point for evolutionary search
│   └── finetune_rmsnorm_genetic.py  # Lightweight RMSNorm recalibration script
├── eval/
│   └── eval_genetic_pruned_ppl.py   # Perplexity evaluation script (WikiText-2 / C4)
├── requirements.txt                 # Python dependencies
└── run.sh                           # Example launch script for evolutionary search
```

## Installation

```bash
git clone [https://github.com/ra225/LoopPrune.git](https://github.com/ra225/LoopPrune.git)
cd LoopPrune

conda create --name loopprune python=3.10 -y
conda activate loopprune
pip install -r requirements.txt
```

> **Note:** The default `requirements.txt` (`transformers==4.44.2`) is verified for LLaMA-2, LLaMA-3.1, and Qwen2.5. To run newer architectures such as Qwen3 or Qwen3.5 (Gated DeltaNet), please upgrade `transformers` (and `torch` / model-specific dependencies if needed) to a version that supports them.

If accessing gated Hugging Face models (e.g., LLaMA-2 / LLaMA-3.1), export your token before running:

```bash
export HF_TOKEN="your_huggingface_token"
```

## Usage

### 1. Evolutionary Architecture Search

Search for an optimal skip/loop execution path under a target unique-parameter budget (`--max_param_ratio`):

```bash
python end-to-end/main_genetic.py \
    --model meta-llama/Llama-2-13b-hf \
    --population_size 100 \
    --max_generations 100 \
    --mutation_rate 0.05 \
    --crossover_rate 1.0 \
    --crossover_type twopoint \
    --selection_method top20 \
    --max_param_ratio 0.5 \
    --max_loop_count 2 \
    --use_elite_pool false \
    --eval_samples 15 \
    --calibration_samples 128 \
    --ctx_len 1024 \
    --device cuda:0 \
    --seed 42 \
    --output_dir outputs/llama2-13b-ratio0.5
```

* **Elite Pool Transfer:** To warm-start from historical elites, set `--use_elite_pool true --elite_seed_pool_path /path/to/elite_pool.json` (supports proportional index mapping across different model depths and range patterns such as `elite_seed_pool_qwen25_14b_{50-90}.json`).
* **Checkpointing & Resuming:** Checkpoints are saved every `--checkpoint_interval` generations and can be resumed via `--resume_from <checkpoint_path>`.
* **Shell Script Example:** See `run.sh` for a full reference command.

The search outputs `pruning_info.json`, `model_config.json`, `model_weights.pt`, and tokenizer files in `--output_dir`.

### 2. Lightweight RMSNorm Recalibration

After search completes, freeze all Attention and FFN weights and recalibrate only the normalization layers:

```bash
python end-to-end/finetune_rmsnorm_genetic.py \
    --pruned_model_dir outputs/llama2-13b-ratio0.5 \
    --base_model_path meta-llama/Llama-2-13b-hf \
    --output_dir outputs/llama2-13b-ratio0.5-ft \
    --dataset wikitext2 \
    --train_nsamples 1024 \
    --val_nsamples 128 \
    --seqlen 2048 \
    --epochs 3 \
    --learning_rate 1e-4 \
    --weight_decay 0.01 \
    --warmup_steps 100 \
    --device cuda:0
```

* All `RMSNorm` / `LayerNorm` modules (including retained block norms, final model `norm`, and internal block norms) are cast to **FP32** for numerical stability while frozen weights run in **FP16** under `torch.amp.autocast`.
* Looped modules share their underlying weights and normalization parameters across iterations via `DecoupledLlamaModel.module_dict`.
* The script saves the best validation checkpoint to `<output_dir>/model_weights.pt` along with `finetune_info.json`.

### 3. Perplexity Evaluation

Evaluate WikiText-2 or C4 perplexity of a searched architecture:

```bash
python eval/eval_genetic_pruned_ppl.py \
    --model outputs/llama2-13b-ratio0.5 \
    --dataset wikitext2 \
    --ctx_len 2048 \
    --dtype float16
```

## Main Results

### WikiText-2 Perplexity (↓, `seqlen=2048`)

| Model | Dense (100%) | 90% Retention | 80% Retention | 70% Retention | 50% Retention |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LLaMA2-7B** | 5.50 | 5.62 | 6.71 | 8.25 | 13.84 |
| **LLaMA2-13B** | 4.90 | 5.01 | 5.64 | 6.59 | 10.03 |
| **LLaMA3.1-8B** | 6.22 | 6.83 | 7.39 | 9.64 | 22.98 |
| **Qwen2.5-7B** | 6.86 | 7.64 | 8.71 | 11.12 | 25.04 |
| **Qwen2.5-14B** | 5.32 | 6.15 | 7.11 | 9.60 | 16.94 |
| **Qwen3-8B** | 9.71 | 10.64 | 12.19 | 15.44 | 32.06 |
| **Qwen3.5-9B** | 8.62 | 9.25 | 10.02 | 12.43 | 23.24 |
| **Qwen3.5-27B** | 6.86 | 7.09 | 7.42 | 8.41 | 15.43 |
| **LLaMA2-70B** | 3.32 | 3.56 | 4.19 | 4.94 | 7.40 |

### Efficiency Highlights

* **RMSNorm Recalibration vs. LoRA (LLaMA2-13B):** Achieves larger perplexity reduction (e.g., **41.9%** vs. 22.0% at 50% retention) with **100–600× fewer trainable parameters** (~0.003% vs. 0.89–1.41%) and **4.5–5.5× faster fine-tuning** (~0.6h vs. 2.7–3.3h).
* **Inference Speedup (LLaMA2-70B, FP16):** At 50% retention, LoopPrune cuts peak VRAM from **151.9 GB to 77.5 GB** and achieves a **1.54×** end-to-end speedup (27.58 vs. 17.92 tok/s at BS=1; 405.6 vs. 248.5 tok/s at BS=16).


## Citation

```bibtex
@inproceedings{
wang2026loopprune,
title={LoopPrune: Evolutionary Module Selection with Iterative Execution for Efficient Large Language Model Compression},
author={Shang Wang},
booktitle={The Fortieth Annual Conference on Neural Information Processing Systems},
year={2026},
url={[https://openreview.net/forum?id=KSdT4wLb1i](https://openreview.net/forum?id=KSdT4wLb1i)}
}
```

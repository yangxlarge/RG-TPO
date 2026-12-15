# RG-TPO: 1-Parameter Redescending Self-Gauged Tsallis Preference Optimization

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-green.svg)](https://www.python.org/)
[![PyTorch 2.6+](https://img.shields.io/badge/PyTorch-2.6%2B-orange.svg)](https://pytorch.org/)

Standalone PyTorch / Accelerate / DeepSpeed implementation of **RG-TPO (1-Parameter Redescending Self-Gauged Tsallis Preference Optimization)** — a **reference-free**, **KL-free**, **sigmoid-free**, $C^\infty$-smooth offline preference alignment objective for Large Language Models, together with a strictly controlled apples-to-apples benchmark suite comparing **Original DPO**, **SimPO**, **AlphaPO**, and **RG-TPO**.

> Full mathematical derivation, 5 formal theorems, related-work audit, and locked experimental contract: see [`docs/DESIGN.md`](docs/DESIGN.md).

---

## 1. Method Overview (`RG-TPO`)

Standard offline LLM preference optimization methods remain trapped in one or both legacy assumptions:
1. **KL / Shannon Log-Link Pathology**: DPO (KL-regularized RL) and SimPO / ORPO / AlphaPO (Shannon MaxEnt RL) all operate in unbounded log-probability space $\log p_\theta(y_t \mid h_t) \in (-\infty, 0]$. Pushing down a loser token $y_{l,t}$ injects logit gradient $p_t - e_{y_{l,t}}$ whose norm stays $\ge 1$ even after $p_t(y_{l,t}) \to 0$, driving the **Softmax Squeezing Effect** (entropy collapse) and **Likelihood Displacement**.
2. **Convex Noise-Amplification Barrier**: Any convex, monotonically non-increasing contrastive loss (including $-\log\sigma(\cdot)$ in DPO, SimPO, ORPO, AlphaPO) must satisfy $w_{\text{flipped}} / w_{\text{clean}} \ge 1$, devoting strictly more gradient energy to mislabeled/ambiguous pairs (~20%–35% of real LLM preference datasets) than to clean climbing pairs.
3. **Reference-Free Zero-Entropy Collapse**: Removing $\pi_{\text{ref}}$ saves ~45%–50% VRAM and compute (mirroring KL-free GRPO), but naive probability-space objectives (e.g. SimPER) starve hard off-policy winners and collapse to deterministic zero-entropy memorization under multi-epoch AdamW.

**RG-TPO** resolves all three from Tsallis-2 proper-scoring geometry in a **single-hyperparameter ($\tau = 0.50$)** closed-form objective requiring **zero $\pi_{\text{ref}}$**, **zero KL**, **zero $-\log\sigma$**, and **zero hard clipping**:

$$\mathcal{L}_{\mathrm{RG\text{-}TPO}}(\theta) = \frac{1}{2}\!\left[\; c_0\,\tau\!\left(1 - \tanh\!\left(\frac{\tilde{m}_\theta}{\tau} - \frac{1}{2}\right)\right) + \frac{1}{|y_w|}\sum_{t=1}^{|y_w|}\!\left(-\log p_\theta(y_{w,t}\mid h_{w,t}) + \frac{\eta(\tau)}{2}\big(\|p_\theta(\cdot\mid h_{w,t})\|_2^2 - 1\big)\right) \;\right]$$

where:
- **Arithmetic Mean Token Probability** (not SimPER's geometric mean):
  $$\bar{p}_i = \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} p_\theta(y_{i,t}\mid h_{i,t}), \qquad i \in \{w, l\}$$
- **Unbiased Pairwise Self-Gauge & Vincze–Le Cam Margin**:
  $$s_{\mathrm{pair}} = \max\!\left(\tfrac{1}{2}\operatorname{sg}(\bar{p}_w + \bar{p}_l),\; \epsilon_0\right), \qquad \tilde{m}_\theta = \frac{\bar{p}_w - \bar{p}_l}{s_{\mathrm{pair}}} = 2\tanh\!\left(\frac{1}{2}\log\frac{\bar{p}_w}{\bar{p}_l}\right) \in (-2, +2)$$
- **Exact Theory-Locked Constants** (zero extra free hyperparameters):
  $$c_0 = \cosh^2\!\left(\tfrac{1}{2}\right) \approx 1.27154 \;\;(\text{guarantees } w_p(0) \equiv 1.000), \qquad \eta(\tau) = 1 + \frac{\tau}{4} \;\;(= 1.125 \text{ at } \tau = 0.50)$$

### Key Theoretical Properties (Verified in `tests/test_rg_tpo.py`)
1. **Exact Token-Level Anti-Squeezing**: Loser logit gradient carries factor $\frac{p_\theta(y_{l,t})}{s_{\mathrm{pair}}} \to 0$ as $p_\theta(y_{l,t}) \to 0$ while focusing maximum contrast energy $p_t(1-p_t)$ on uncertain decision-fork tokens ($p_t \approx 0.5$).
2. **Homoscedastic Across Prompt Difficulty**: Dividing by $s_{\mathrm{pair}}$ eliminates the $20\times$ scale gap between easy QA ($\bar{p} \approx 0.8$) and hard coding/reasoning ($\bar{p} \approx 0.05$).
3. **AdamW-Proof Interior Entropy Equilibrium Without $\pi_{\mathrm{ref}}$**: The $\eta$-strongly convex Tsallis-2 Winner Manifold Anchor delivers full $99.8\%$ learning gradient on hard off-policy winners ($p_1 = 0.05$) while locking onto an exact interior equilibrium $p_1^* \in [0.943, 0.962]$ (at $\tau = 0.50$), preventing zero-entropy memorization over long horizons without polluting low-probability vocabulary tokens.
4. **Redescending Noise Immunity + Off-Policy Curriculum**: Boosts clean climbing pairs ($\tilde{m} = +\frac{1}{2}\tau$) by `+27%`, suppresses flipped/contradicted pairs by **`5.53×`** ($\tilde{m} = -\tau$) to **`37.6×`** ($\tilde{m} = -2\tau$), and smoothly self-stops once aligned ($\tilde{m} \ge 2\tau$).
5. **Memory-Efficient Exact Chunked LM-Head**: `rg_tpo/modeling.py` projects only valid response tokens in chunks (`chunk_size = 512`), cutting peak logit VRAM by **`~16×`** with bit-for-bit gradient equivalence (`< 1e-5`) to full-logit softmax.

---

## 2. Locked Apples-to-Apples Experimental Contract

| Component | Locked Specification |
| :--- | :--- |
| **Track 1 (Self-Generated Offline Primary)** | Base: `meta-llama/Meta-Llama-3-8B-Instruct` · Data: `princeton-nlp/llama3-ultrafeedback-armorm` (~60K pairs) |
| **Track 2 (Cross-Model Off-Policy Primary)** | Base: `princeton-nlp/Llama-3-Base-8B-SFT` · Data: `HuggingFaceH4/ultrafeedback_binarized` (~61K pairs) |
| **Methods (4-Way Matrix)** | `Original DPO` · `SimPO` · `AlphaPO` · **`RG-TPO (Ours, τ=0.50)`** |
| **Shared Training Protocol** | 100% Pure Offline · Global Batch `128` · `max_length=2048` · `max_prompt_length=1800` · `bf16` + `fp32` exact loss · `AdamW` · `cosine` + `10% warmup` · Main `1 epoch` + Long-Horizon Stress `3–5 epochs` |
| **Evaluation Suite** | **Primary Judge**: AlpacaEval 2 (LC Win Rate) + Arena-Hard v2.0 (2× position-swapped `DeepSeek-V4.1-Flash-1214`)<br>**Independent RM Probe**: `Skywork-Reward-V2-Qwen3-8B` (dense trajectory curves, 0 API cost)<br>**Objective Guardrails**: `IFEval` + `GSM8K` + `MMLU` + `TruthfulQA` |

---

## 3. Repository Structure

```text
RG-TPO/
├── rg_tpo/
│   ├── __init__.py                   # Public exports
│   ├── losses.py                     # Exact float32 unified losses (rg_tpo, dpo, simpo, alphapo) & telemetry
│   ├── modeling.py                   # Memory-efficient exact Chunked LM-Head projection & SequenceStats
│   └── data.py                       # Audited pre-tokenized JSONL dataset & [winner; loser] collator
├── train_preference.py               # Unified multi-GPU Accelerate + DeepSpeed ZeRO-2/3 trainer
├── scripts/
│   ├── download_assets.py            # ModelScope/HF-mirror SHA-256 verified downloader & symlink manager
│   ├── prepare_data.py               # Dataset auditor, chat-template tokenizer, disjoint val_500 splitter
│   ├── eval_generate_vllm.py         # Deterministic vLLM completion generator
│   ├── eval_judge_openai.py          # 2x position-swapped OpenAI-compatible Judge + LC Win Rate regression
│   ├── eval_skywork_rm.py            # Independent Skywork-Reward-V2-Qwen3-8B paired WR & t-test evaluator
│   ├── ds_zero2_bf16.json            # DeepSpeed ZeRO-2 BF16 config (recommended for 8B on 80-140GB GPUs)
│   ├── ds_zero3_bf16.json            # DeepSpeed ZeRO-3 BF16 config
│   ├── launch_track1_rg_tpo.sh       # Track 1 RG-TPO launcher
│   ├── launch_track1_baselines.sh    # Track 1 DPO / SimPO / AlphaPO unified launcher
│   ├── launch_track2_rg_tpo.sh       # Track 2 RG-TPO launcher
│   └── launch_track2_baselines.sh    # Track 2 DPO / SimPO / AlphaPO unified launcher
├── tests/
│   ├── test_rg_tpo.py                # 12 mathematical, gradient, anti-squeezing & chunked-equivalence invariants
│   └── toy_xray_benchmark.py         # 400-step noisy softmax dynamics X-Ray (DPO vs SimPO vs AlphaPO vs SimPER vs RG-TPO)
├── docs/
│   └── DESIGN.md                     # Complete theoretical derivation, theorems & experiment protocol
├── requirements.txt
└── LICENSE
```

---

## 4. Quickstart

### 1. Verify All 12 Mathematical Invariants & Toy Softmax X-Ray (< 5s)
```bash
python3 tests/test_rg_tpo.py
python3 tests/toy_xray_benchmark.py
```

### 2. Download Shared Models & Datasets (Clean Directory Management)
```bash
python3 scripts/download_assets.py \
  --models_root /mnt/workspace/pretrained_models \
  --datasets_root /mnt/workspace/dataset \
  --project_dir .
```

### 3. Preprocess & Audit Offline Datasets
```bash
# Track 1: Llama-3-8B-Instruct + llama3-ultrafeedback-armorm
python3 scripts/prepare_data.py \
  --raw_dataset_dir data/raw/track1_llama3_ultrafeedback_armorm \
  --tokenizer_path models/llama3_8b_instruct \
  --output_dir data/processed/track1_llama3_instruct_armorm

# Track 2: Llama-3-Base-8B-SFT + ultrafeedback_binarized
python3 scripts/prepare_data.py \
  --raw_dataset_dir data/raw/track2_ultrafeedback_binarized \
  --tokenizer_path models/llama3_8b_sft \
  --output_dir data/processed/track2_llama3_base_ultrafeedback
```

### 4. Launch Strictly Controlled Multi-GPU Training
```bash
# Track 1: RG-TPO (Ours, single hyperparameter tau=0.50, zero reference model)
NUM_GPUS=4 TAU=0.50 LR=8e-7 bash scripts/launch_track1_rg_tpo.sh

# Track 1: Baselines (Original DPO, SimPO, AlphaPO)
NUM_GPUS=4 METHOD=dpo     LR=5e-7 bash scripts/launch_track1_baselines.sh
NUM_GPUS=4 METHOD=simpo   LR=1e-6 bash scripts/launch_track1_baselines.sh
NUM_GPUS=4 METHOD=alphapo LR=1e-6 bash scripts/launch_track1_baselines.sh
```

### 5. Unified Evaluation (vLLM + Skywork-Reward-V2 + DeepSeek-V4.1-Flash-1214 Judge)
```bash
# Generate completions on held-out val_500 (or AlpacaEval 2 / Arena-Hard v2.0)
python3 scripts/eval_generate_vllm.py \
  --model_path outputs/<run>/final \
  --prompts_file data/processed/track1_llama3_instruct_armorm/val_500_prompts.jsonl \
  --output_jsonl eval_results/<run>/val500_gens.jsonl

# Independent RM curve scoring (0 API cost)
python3 scripts/eval_skywork_rm.py \
  --rm_model_path models/skywork_rm_v2_qwen3_8b \
  --generations_jsonl eval_results/<run>/val500_gens.jsonl \
  --base_scores_jsonl eval_results/base/rm_scores.jsonl \
  --output_dir eval_results/<run>/skywork_rm

# Double-blind 2x position-swapped Judge with LC Win Rate
python3 scripts/eval_judge_openai.py \
  --candidate_jsonl eval_results/<run>/val500_gens.jsonl \
  --baseline_jsonl eval_results/base/val500_gens.jsonl \
  --base_url http://127.0.0.1:8000/v1 \
  --judge_model DeepSeek-V4.1-Flash-1214 \
  --output_dir eval_results/<run>/judge_ds41
```

---

## License

Released under the [MIT License](LICENSE).

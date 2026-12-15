# RG-TPO: Complete Mathematical Derivation, Novelty Audit & Experimental Contract

## 1. Lineage from Diffusion / Flow Matching Alignment to KL-Free LLMs

RG-TPO distills four universal first-principles discoveries validated across long-horizon offline alignment (`SNC-PO v3`, `FL-MPO`, `CUBO-A`, `RG-IPO`) and translates them rigorously from continuous Gaussian score fields to discrete autoregressive Softmax policies $\pi_\theta(y \mid x) = \prod_{t=1}^{|y|} p_\theta(y_t \mid h_t)$ **without a reference model $\pi_{\mathrm{ref}}$, without KL divergence, and without Bradley-Terry $-\log\sigma(\cdot)$**:

| Universal Principle | Diffusion / FM Lineage (`CUBO-A` / `FL-MPO` / `RG-IPO`) | Discrete KL-Free LLM Counterpart (`RG-TPO`) |
| :--- | :--- | :--- |
| **1. Strip illegal concave loser term** | Removing reversed-Jensen $-\|\delta_l\|^2$ from Diffusion-DPO ELBO | Removing unbounded $-\log p_\theta(y_{l,t})$ (norm $\ge 1$ as $p \to 0$) and anti-entropy $-\mathcal{H}_2(p_{l,t})$ that drive Softmax Squeezing |
| **2. Unbiased pairwise variance gauge** | $s_{\mathrm{pair}} = \max(\frac{1}{2}\operatorname{sg}(\|e_w\|^2+\|e_l\|^2), \epsilon_0)$ fixes 60× timestep heteroscedasticity | $s_{\mathrm{pair}} = \max(\frac{1}{2}\operatorname{sg}(\bar{p}_w+\bar{p}_l), \epsilon_0)$ fixes 20× prompt-difficulty heteroscedasticity without $\pi_{\mathrm{ref}}$ |
| **3. Break convex noise-amplification barrier** | Redescending $\operatorname{sech}^2(\tilde{m}/\tau - \frac{1}{2})$ suppresses flipped pairs (`5.53×`) and self-stops | Identical $\tau$-invariant shifted $\operatorname{sech}^2$ bell over bounded Vincze–Le Cam margin $\tilde{m}_\theta \in (-2, +2)$ |
| **4. Asymmetric winner manifold anchor + finite equilibrium** | Strictly convex Winner-ELBO + quartic $\tilde{k}^2$ barrier | $\eta$-strongly convex Critical Tsallis-2 Winner Anchor $-\log p_t(y_{w,t}) + \frac{\eta(\tau)}{2}(\|p_t\|_2^2 - 1)$ with AdamW-proof interior equilibrium $p_1^* \in [0.943, 0.962]$ |

---

## 2. Related Work & Strict Novelty Boundary

| Method | Reference-Free (Zero $\pi_{\mathrm{ref}}$ / KL) | Sigmoid-Free | Token-Level Anti-Squeezing | Noise-Suppressing Redescending | Interior Entropy Equilibrium (No $\pi_{\mathrm{ref}}$) | Single Hyperparameter |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Original DPO** (NeurIPS'23) | No | No | No | No | Via $\pi_{\mathrm{ref}}$ KL only | 1 ($\beta$) |
| **IPO** (AISTATS'24) | No | Yes (MSE) | No | No (2-sided) | Via $\pi_{\mathrm{ref}}$ KL only | 1 ($\beta$) |
| **ORPO** (EMNLP'24) | Yes | No | No | No | No (raw NLL) | 1 ($\lambda$) |
| **SimPO** (NeurIPS'24) | Yes | No | No | No | No | 2 ($\beta, \gamma$) |
| **SimPER** (ICLR'25) | Yes | Yes | No (seq-level $g_\theta$) | No (amplifies flips!) | No ($g_w \to 1$) | 0 |
| **AlphaPO** (ICML'25) | Yes | No | No (seq-level $r_\alpha$) | No | No | 3 ($\alpha, \beta, \gamma$) |
| **Hölder-DPO / $\chi$PO** (2025) | No | Partial | No | Hölder only | Via $\pi_{\mathrm{ref}}$ only | 2+ |
| **RG-TPO (Ours)** | **Yes** | **Yes** | **Yes (exact $O(p_{l,t})$)** | **Yes (`5.53×–37.6×`)** | **Yes (Tsallis-2 $p_1^*$)** | **1 ($\tau = 0.50$)** |

---

## 3. First-Principles Derivation

### 3.1 Tsallis-2 Proper Scoring Decomposition & Identification of the Anti-Entropy Poison
Consider the Tsallis-2 (Gini-Simpson) entropy $\mathcal{H}_2(p_t) = \frac{1}{2}(1 - \|p_t\|_2^2)$ over $\Delta^{V-1}$. Its unique strictly proper scoring rule is the negative half-Brier score:
$$S_2(p_t, y_t) = -\frac{1}{2}\|e_{y_t} - p_t\|_2^2 = p_t(y_t) + \mathcal{H}_2(p_t) - 1$$
Subtracting $S_2(p_{l,t}, y_{l,t})$ from $S_2(p_{w,t}, y_{w,t})$ yields:
$$S_2(w) - S_2(l) = \big(p_{w,t}(y_{w,t}) - p_{l,t}(y_{l,t})\big) + \mathcal{H}_2(p_{w,t}) - \mathcal{H}_2(p_{l,t})$$
Minimizing the negative difference introduces $-\frac{1}{2}\|p_{l,t}\|_2^2$ on the loser — a strictly concave anti-entropy term that drives the loser distribution into a 1-hot spike. Stripping this illegal term leaves the pure token-probability contrast $\bar{p}_w - \bar{p}_l$, where $\bar{p}_i = \frac{1}{|y_i|}\sum_{t=1}^{|y_i|} p_\theta(y_{i,t} \mid h_{i,t})$.

### 3.2 Self-Gauged Vincze–Le Cam Margin
Normalizing by the stopped-gradient pairwise scale $s_{\mathrm{pair}} = \max(\frac{1}{2}\operatorname{sg}(\bar{p}_w + \bar{p}_l), \epsilon_0)$ produces:
$$\tilde{m}_\theta(x, y_w, y_l) = \frac{\bar{p}_w - \bar{p}_l}{s_{\mathrm{pair}}} = 2\tanh\!\left(\frac{1}{2}\log\frac{\bar{p}_w}{\bar{p}_l}\right) \in (-2, +2)$$
- Near ties ($\bar{p}_w \approx \bar{p}_l$), $\tilde{m}_\theta = \log(\bar{p}_w/\bar{p}_l) + O((\log\frac{\bar{p}_w}{\bar{p}_l})^3)$, preserving exact log-ratio geometry locally;
- Globally strictly bounded in $(-2, +2)$ with exact tie zero $\tilde{m}_\theta(y, y) \equiv 0$;
- Under differentiation, $\nabla_{z_{l,t}}(-\tilde{m}_\theta) = \frac{1}{|y_l|}\frac{p_\theta(y_{l,t})}{s_{\mathrm{pair}}}(p_{l,t} - e_{y_{l,t}})$, vanishing linearly as $p_\theta(y_{l,t}) \to 0$.

### 3.3 Critical Tsallis-2 Winner Manifold Anchor
To prevent hard off-policy winner starvation (where $p_t(y_{w,t}) \ll 1$) while guaranteeing an interior entropy equilibrium under multi-epoch scale-invariant AdamW without $\pi_{\mathrm{ref}}$, we pair the contrast with:
$$\mathcal{A}_{\mathrm{win}}(\theta) = \frac{1}{|y_w|}\sum_{t=1}^{|y_w|} \left(-\log p_\theta(y_{w,t} \mid h_{w,t}) + \frac{\eta(\tau)}{2}\big(\|p_\theta(\cdot \mid h_{w,t})\|_2^2 - 1\big)\right), \qquad \eta(\tau) = 1 + \frac{\tau}{4}$$
Its exact descent direction on the winner logit $z_{y_{w,t}}$ is:
$$-\frac{\partial \mathcal{A}_{\mathrm{win}}}{\partial z_{y_{w,t}}} = (1 - p_1) - \eta\, p_1\big(p_1 - \|p_t\|_2^2\big)$$
- At $\eta = 1$, the first-order $(1 - p_1)$ tail cancels identically to $(1 - p_1)^2(1 + p_1) \le -\nabla_{z_1} \le (1 - p_1)^2(1 + 2p_1)$.
- At $\eta(\tau) = 1 + \frac{\tau}{4} = 1.125$ ($\tau = 0.50$), the anchor is $1.125$-strongly convex on $\Delta^{V-1}$ with a unique interior attractor $p_1^* \in [0.9428, 0.9620]$ across all vocabulary branching factors $K \in [2, \infty)$, reversing sign for $p_1 > p_1^*$ so AdamW cannot collapse entropy to zero.

### 3.4 Unified 1-Parameter Objective
Combining with the $\tau$-invariant shifted Redescending Bell potential $\Phi_\tau(\tilde{m}) = c_0\tau(1 - \tanh(\tilde{m}/\tau - \frac{1}{2}))$ ($c_0 = \cosh^2(\frac{1}{2}) \approx 1.27154$):
$$\mathcal{L}_{\mathrm{RG\text{-}TPO}}(\theta) = \frac{1}{2}\Big[\,\Phi_\tau(\tilde{m}_\theta) + \mathcal{A}_{\mathrm{win}}(\theta)\,\Big]$$

---

## 4. Formal Theorems (All Verified Numerically in `tests/test_rg_tpo.py`)

1. **Theorem 1 (Token-Level Anti-Squeezing & Fork Focus)**: $\|\nabla_{z_{l,t}} \Phi_\tau\|_2 = O(p_\theta(y_{l,t}) / s_{\mathrm{pair}}) \to 0$ as $p_\theta(y_{l,t}) \to 0$, and self-logit update $\propto p_t(1-p_t)/s_{\mathrm{pair}}$ peaks at uncertain fork tokens $p_t \approx 0.5$ while staying homoscedastic across 10×–20× prompt-difficulty shifts.
2. **Theorem 2 (AdamW-Proof Interior Entropy Equilibrium Without $\pi_{\mathrm{ref}}$)**: $\mathcal{A}_{\mathrm{win}}$ is $\eta$-strongly convex on $\Delta^{V-1}$, preserves $99.8\%$ of SFT gradient on hard winners ($p_1 = 0.05$), locks onto $p_1^* \in [0.943, 0.962]$ at $\tau = 0.50$, and applies $<10^{-6}$ gradient to $10^{-5}$-probability garbage vocab tokens.
3. **Theorem 3 (Tie Gauge Calibration & Anti-Displacement)**: $w_p(0) \equiv 1.000$ identically for all $\tau > 0$; winner-to-loser gradient ratio at tie is $\approx 1.72:1$ at $p=0.5$, preventing shared-representation likelihood displacement.
4. **Theorem 4 (Breaking the Convex Noise-Amplification Barrier)**: $w_p(+\frac{1}{2}\tau) / w_p(-\tau) = 5.53\times$, $w_p(+\frac{1}{2}\tau) / w_p(-2\tau) = 37.60\times$, and $w_p(+3\tau) = 0.034$ (smooth self-stopping).
5. **Theorem 5 (Length Invariance & Shared-Prefix Cancellation)**: Intensive length averaging eliminates verbosity bias; identical prefixes cancel identically in $\bar{p}_w - \bar{p}_l$.

---

## 5. Locked Benchmark & Evaluation Contract

- **Track 1 (Self-Generated Offline Primary)**: `meta-llama/Meta-Llama-3-8B-Instruct` + `princeton-nlp/llama3-ultrafeedback-armorm` (~60K pairs, 500 prompt-disjoint held-out validation split).
- **Track 2 (Cross-Model Off-Policy Primary)**: `princeton-nlp/Llama-3-Base-8B-SFT` + `HuggingFaceH4/ultrafeedback_binarized` (~61K pairs, 500 prompt-disjoint held-out validation split).
- **4-Way Matrix**: `Original DPO` (`beta=0.01/0.1`), `SimPO` (`beta=2.5/2.0, gamma/beta=0.55/0.50`), `AlphaPO` (`beta=2.5/2.0, gamma/beta=0.55/0.50, alpha=0.01`), `RG-TPO` (`tau=0.50`).
- **Evaluation**:
  1. **Primary Judge**: AlpacaEval 2 (LC Win Rate) + Arena-Hard v2.0 scored by 2× position-swapped `DeepSeek-V4.1-Flash-1214` (`temperature=0.0`, parse error monitored `< 1%`).
  2. **Independent RM Trajectory**: `Skywork-Reward-V2-Qwen3-8B` (heterogenous family, zero API cost) over `val_500` & AlpacaEval 2 across `0 -> 1 -> 3 -> 5 epochs`.
  3. **Objective Deterministic Guardrails**: `IFEval`, `GSM8K`, `MMLU`, `TruthfulQA` via `lm-evaluation-harness`.

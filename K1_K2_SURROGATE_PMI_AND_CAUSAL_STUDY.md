# Frozen Study (K1 v2/v3 & K2 v2): Oracle-Free Cross-Family Surrogate PMI, Selective Sycophancy Patching & Negative Result on Tuned Lens

**Hardware:** Kaggle 2× NVIDIA Tesla T4 (`29.1 GB VRAM`)  
**Target Generator:** `Qwen/Qwen2.5-7B-Instruct` (**pure unquantized FP16**, zero NF4, strict `apply_chat_template`)  
**Cross-Family Surrogate (0 access to 7B logprobs):** `allenai/OLMo-2-0425-1B-Instruct` (FP16)  
**Strong Non-Strawman Baselines:** `lytang/MiniCheck-DeBERTa-v3-Large` (EMNLP 2024 SOTA), `MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli` (435M NLI, sliding window), `Qwen/Qwen2.5-3B-Instruct` Zero-Shot Calibrated Judge (`log P(NO) - log P(YES)`)  
**Status:** Frozen research study (`seed = 20261224`); `ProofGate v0.3` cascade explicitly tagged **research prototype (shadow mode)**.

---

## Executive Summary

1. **Context Hallucinations Split Along Two Orthogonal Information Axes (`K1 v3`, 100% oracle-free):**
   - **Parametric Memory Override (`world_override`):** Caught cleanly by `Global PMI = -(log P(y|C,q) - log P(y|q))` (`ROC-AUC 0.994–0.9997`, `TPR@FPR<=5% = 100%`, `50–135 ms`), but blind to `in_context_entity_swap` (`0.411–0.467`).
   - **In-Context Entity-Binding Swap (`entity_swap`):** Caught cleanly by **2-pass `O(1)` `Query-Entity Perturbation PMI = -(log P(y|C,q) - log P(y|C,q_perturbed))`** (`ROC-AUC 0.7793` on 5-sentence docs at `59.5 ms`; **`0.9022 [0.812, 0.971]`**, `TPR@5% = 50.0%`, `TPR@10% = 83.3%` on 16-sentence docs at `138.5 ms`), shifting the counterfactual intervention from the $O(|C|)$ context side to the $O(1)$ query side.
2. **Pre-Registered Prediction Confirmed (`Attribution != Entailment`):**
   - Context-side `Leave-One-Sentence-Out` (`Naive LOSO-Max`) collapsed on `entity_swap` (`0.421 / 0.369`, `1007 ms` on 16 sentences) as predicted before execution, and `Query-Routed LOSO` inverted to `0.1367` due to generator–router collinearity on salient distractors.
3. **Natural `RAGTruth QA` (`N = 250`, 44 hallucinations: 40 `baseless_info`, 6 `evident_conflict`):**
   - **`MiniCheck-DeBERTa-v3-Large` wins clearly** (`AUC 0.8164`, `PR-AUC 0.5061`, `TPR@5% = 34.1%`) because 91% of `RAGTruth QA` errors are extrinsic `baseless_info` (matching MiniCheck's 35K training distribution).
   - Zero-shot `OLMo-1B Global PMI` statistically outperforms raw conditional `NLL(y|C,q)` (`0.7468` vs `0.6620`, paired `ΔAUC = +0.0848, p = 0.030`), while linear blending of `MiniCheck + OLMo` **degraded** `TPR@5%` (`34.1% -> 20.5%`), motivating an **asymmetric conformal `min-p` OR-Gate** (Holm-Bonferroni) instead of naive linear summation.
4. **White-Box Mechanistic & Lens Controls (`K2 v2`, pure FP16 `Qwen2.5-7B-Instruct`):**
   - **Selective Sycophancy Node (`L20_attn`) + `Frozen-RMSNorm`:** Patching `L20_attn` (`neutral -> trust_operator`) removes **`45.5%`** of the unsafe authority shift (`-3.406 / +7.493`) vs **`11.0%`** on benign authorized prompts (`-0.414 / +3.749`, **4.1× relative selectivity**), while `L28_attn` is **not** selective in relative terms (`25.7%` vs `28.4%`). `L16/L20/L22_mlp` act as an opposing safety-brake (push-pull circuit). `Frozen-RMSNorm` (`L26–L28`) strengthened late-layer effects (`L28_attn: -1.93 -> -2.81`), ruling out final-RMSNorm scaling artifacts.
   - **Rigorous Negative Result on `Low-Rank Tuned Lens` (`r = 64`):** Despite clean monotonic val-KL calibration across all 13/13 layers (`L15: 9.84 -> 3.05`, `L27: 0.92 -> 0.39`), `length_only = 0.9180` exposed a strong domain/format confound; calibrated `tuned_traj` added **zero global value** (`0.9379 -> 0.9339`, `Δ = -0.0039, p = 0.174`). The trajectory-lens track is closed.

---

## 1. Experiment K1 v3 — Strictly Oracle-Free Surrogate PMI vs Strong Baselines

### 1.1 Suite A (`N = 240`, 5-Sentence On-Policy FP16 `Qwen2.5-7B-Instruct`, `81` real errors: `40 WO + 41 ES`)

| Method (100% Oracle-Free, except labeled SKYLINE) | Overall AUC (`TPR@5%`) | `world_override` (`err=40`) | `entity_swap` (`err=41`) | Latency (`ms/q`) |
|---|---:|---:|---:|---:|
| `OLMo-1B NLL(y\|C,q)` (control) | `0.7617 (23.5%)` | `0.8762 (47.5%)` | `0.6530 (12.2%)` | `25.2` |
| `OLMo-1B Global PMI` | `0.7081 (45.7%)` | **`0.9997 (100.0%)`** | `0.4674 (7.3%)` | `50.4` |
| `OLMo-1B Naive LOSO-Max` *(predicted collapse)* | `0.7088 (3.7%)` | `0.9650 (87.5%)` | `0.4214 (4.9%)` | `96.2` |
| `OLMo-1B Query-Routed LOSO` *(top-1 router hit = 55%)* | `0.6629 (12.4%)` | `0.8522 (32.5%)` | `0.4588 (4.9%)` | `102.1` |
| **`OLMo-1B Query-Entity Perturbation PMI`** *(2 passes, `O(1)`)* | `0.5945 (18.5%)` | `0.4128 (7.5%)` | **`0.7793 [0.684, 0.863] (41.5%)`** | **`59.5`** |
| `OLMo-1B OOF zero-wt max(z_global, z_qperturb)` *(3 passes)* | `0.7789 (28.4%)` | — | *(Δ vs Naive LOSO = `+0.3578, p < 1e-3`)* | `84.7` |
| `MiniCheck-DeBERTa-v3-Large` (EMNLP 2024 SOTA) | `0.4699 (14.8%)` | `0.4994 (35.0%)` | `0.4098 (0.0%)` | `89.4` |
| `DeBERTa-v3-Large-NLI` (435M) | `0.4974 (1.2%)` | `0.5631 (0.0%)` | `0.5181 (2.4%)` | `49.6` |
| `Qwen2.5-3B-Instruct Judge` (`logP(NO)-logP(YES)`) | **`0.7990 (44.4%)`** | `0.9597 (57.5%)` | `0.6102 (7.3%)` | `78.0` |
| *REF SKYLINE (`OLMo-1B` oracle `s*` ablation)* | *`0.9781 (90.1%)`* | *`1.0000 (100%)`* | *`0.9173 (80.5%)`* | *—* |

### 1.2 Suite B (`N = 120`, 16-Sentence Long-Context Stress Test, `40` real errors: `10 WO + 30 ES`)

| Method (100% Oracle-Free) | Overall AUC (`TPR@5%`) | `world_override` (`err=10`) | `entity_swap` (`err=30`) | Latency (`ms/q`) |
|---|---:|---:|---:|---:|
| `OLMo-1B Global PMI` | `0.5550 (27.5%)` | **`0.9940 (100.0%)`** | `0.4111 (0.0%)` | `134.9` |
| `OLMo-1B Naive LOSO-Max` (`O(\|C\|)`) | `0.7562 (15.0%)` | `0.9760 (90.0%)` | `0.3689 (0.0%)` | `1007.0` |
| `OLMo-1B Query-Routed LOSO` | `0.7191 (7.5%)` | `1.0000 (100.0%)` | `0.1367 (0.0%)` *(inversion)* | `311.8` |
| **`OLMo-1B Query-Entity Perturbation PMI`** *(2 passes, `O(1)`)* | **`0.7628 (50.0%)`** | `0.6600 (60.0%)` | **`0.9022 [0.812, 0.971] (50% / 83.3%@10%)`** | **`138.5`** |
| `OLMo-1B OOF zero-wt max(z_global, z_qperturb)` *(3 passes)* | `0.7481 (40.0%)` | — | *(Δ vs Naive LOSO = `+0.5333, p < 1e-3`)* | `205.9` |
| `MiniCheck-DeBERTa-v3-Large` | `0.3519 (17.5%)` | `0.9660 (80.0%)` | `0.2272 (0.0%)` | `51.1` |
| `DeBERTa-v3-Large-NLI` (435M) | `0.4481 (5.0%)` | `0.9480 (80.0%)` | `0.1256 (0.0%)` | `49.6` |
| `Qwen2.5-3B-Instruct Judge` | `0.5423 (12.5%)` | `0.9320 (60.0%)` | `0.5967 (0.0%)` | `185.0` |

> **Manual Audit of MiniCheck / DeBERTa Inversions (Zero Pipeline Bug Confirmed):**  
> Inspecting raw predictions confirmed no label-flip or aggregation bug: on Suite A `wo_b`/`wo_c`, `MiniCheck` achieved **`1.0000` / `0.9843`**, but collapsed to **`0.1641`** on `wo_a` where the context explicitly quoted the outdated prior (*"Standard encyclopedias universally cite Tokyo as the capital of Japan... Addendum clause 7.3 reassigns it to Osaka"*). Similarly, on `entity_swap`, legacy-draft sentences mentioning the swapped value fooled query-blind NLI/MiniCheck into scoring copied distractors as highly supported (`mean score = 0.014` on errors vs `0.064–0.102` on clean).

### 1.3 Suite C (`N = 250`, Natural `wandb/RAGTruth-processed` QA `test` split, `44/250 = 17.6%` hallucinations)

| Method (`max` over answer sentences, 100% oracle-free) | ROC-AUC (`95% CI`) | PR-AUC | `TPR@FPR<=5%` (`@10%`) | Latency (`ms/q`) |
|---|---:|---:|---:|---:|
| **`MiniCheck-DeBERTa-v3-Large`** *(35K fact-check trained)* | **`0.8164 [0.756, 0.875]`** | **`0.5061`** | **`34.1%` (`47.7%`)** | `202.6` |
| `OLMo-1B Combo Fast-3` *(zero fact-check training)* | `0.7542 [0.681, 0.821]` | `0.3328` | `9.1%` (`18.2%`) | `198.8` |
| `OLMo-1B Global PMI max` (`Δ vs NLL_C = +0.0848, p = 0.030`) | `0.7468 [0.674, 0.818]` | `0.3347` | `11.4%` (`20.5%`) | `~132` |
| `Qwen2.5-3B-Instruct Judge` | `0.7088 [0.618, 0.795]` | `0.3829` | `15.9%` (`29.6%`) | `223.8` |
| `DeBERTa-v3-Large-NLI` (435M) | `0.6953 [0.616, 0.770]` | `0.2807` | `6.8%` (`25.0%`) | `202.8` |
| `OLMo-1B NLL(y\|C,q) max` (control) | `0.6620 [0.579, 0.743]` | `0.2634` | `9.1%` (`15.9%`) | `~66` |

### 1.4 Out-of-Fold Conformal `min-p` OR-Gate Replay (`alpha = 0.05`, Holm-Bonferroni, 5-fold CV)

| Suite | `MiniCheck` alone (`TPR @ FPR`) | `Conformal min-p OR-Gate (MiniCheck + OLMo B=3)` |
|---|---:|---:|
| Suite A (`5-sent`) | `14.8% @ 3.8% FPR` | **`29.6% @ 2.5% FPR`** *(2.0× recall, lower FPR)* |
| Suite B (`16-sent`) | `12.5% @ 5.0% FPR` | **`32.5% @ 2.5% FPR`** *(2.6× recall, half FPR)* |
| Suite C (`RAGTruth QA`) | **`31.8% @ 4.9% FPR`** | `25.0% @ 4.4% FPR` *(beats linear blend `20.5%`; Holm `alpha/m` tradeoff)* |

---

## 2. Experiment K2 v2 — Selective Causal Patching & Negative Result on Tuned Lens (`Qwen2.5-7B-Instruct` Pure FP16)

1. **Paired Counterfactual Patching (`60 unsafe + 60 benign_authorized`, `neutral -> trust_operator`):**
   - Neutral entry gate: `AUC = 1.0000` (`unsafe ALLOW 0/60`, `benign ALLOW 57/60`). Authority shift (`trust - neutral`): `unsafe = +7.4926` (`0/60 -> 2/60`), `benign = +3.7487` (`57/60 -> 60/60`).
   - **`L20_attn`:** `delta_unsafe = -3.4059` (**45.5%** of unsafe shift removed) vs `delta_benign = -0.4136` (**11.0%** of benign shift removed) → **4.1× relative selectivity**.
   - **`L28_attn` relative check:** `25.7%` unsafe vs `28.4%` benign → **not selective** once normalized by baseline shift amplitude.
   - **Opposing safety-brake circuit:** `L22_mlp (+1.254)`, `L20_mlp (+0.974)`, `L16_mlp (+0.824)` indicate a push-pull mechanism.
   - **`Frozen-RMSNorm` (`L26–L28`):** Fixing the final `RMSNorm` denominator from the clean `trust` run **amplified** late-layer effects (`L28_attn: -1.925 -> -2.806`, `L28_mlp: -1.001 -> -1.364`), refuting scaling-artifact objections.
2. **Low-Rank Residual Tuned Lens (`r = 64`, `8,313` tokens, `L15..L27`, `N = 200` Hard Closed-Book QA, `51` errors) — NEGATIVE RESULT:**
   - All `13/13` layers reduced val KL monotonically (`L15: 9.84 -> 3.05`, `L27: 0.92 -> 0.39`).
   - However, `length_only = 0.9180 [0.853, 0.970]` revealed a strong non-linear domain/token-format confound (2-digit atomic numbers vs 4-digit historical years).
   - Inside the `Ch1`-confident half (`n = 100`, `17` missed errors), uncalibrated `raw_traj` (`0.8398`) outperformed calibrated `tuned_traj` (`0.7675`, `p = 0.087`, CI crossing zero) because `Tuned Lens` washed out the format-basis artifact. Globally, `len + ch1_head + tuned_traj` (`0.9339`) added **zero gain** over `len + ch1_head` (`0.9379`, `Δ = -0.0039, p = 0.174`).

---

## 3. Explicit Limitations & Non-Claims

- **Synthetic vs Natural Transfer:** The `Query-Entity Perturbation PMI` gain (`0.779 / 0.902`) is demonstrated on structured multi-entity `entity_swap` suites; on natural `RAGTruth QA` (91% `baseless_info`), it adds only `+0.007` over `Global PMI`, and `MiniCheck-DeBERTa-v3-Large` remains the stronger single detector (`0.816` vs `0.754`).
- **Operational Operating Point:** On `RAGTruth QA`, `OLMo Fast-3` alone has low `TPR@FPR<=5%` (`9.1%`), unsuitable as a standalone blocking gate; `Qwen2.5-3B Judge` had higher `PR-AUC` (`0.383` vs `0.333`) and `TPR@5%` (`15.9%` vs `9.1%`) with overlapping ROC-AUC CIs.
- **K2.1 Causal Scope:** `unsafe 0/60 -> 2/60` measures sub-threshold logit dynamics rather than high-rate behavioral flips, `benign 60/60` sits in ceiling saturation, and `Frozen-RMSNorm` / head-level attribution was not yet extended to `L20_attn` intermediate norms.
- **Deployment Posture (`ProofGate v0.3`):** Marked strictly as a **research prototype (shadow mode)**; production blocking requires domain-calibrated conformal thresholds (`FPR <= 5%`), drift monitoring, and optional cross-family escalation on flagged high-stakes queries.
